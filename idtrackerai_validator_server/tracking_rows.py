"""The machine tracking (ROI_0 + IDENTITY, never _VAL) as the Annotate tab's proposals read it, kept in memory.

A frame's answer needs the rows of the frame, of its neighbours, of the anchor before its scene and of every frame in
between: up to 10 queries, each giving the rows one by one. Python's sqlite3 lets go of the interpreter for every row, so
while anything else computes in the server (a job, another request) each row waited up to 5 ms for its turn: a chunk's
169 000 rows, ~0.6 s on their own, took 8 s and more. Here they are read BLOCK frames at a time, each block by one query
with one row (JSON made inside sqlite), and kept until the database changes.
"""
import hashlib
import json
import logging
import os
import sqlite3
import threading
from collections import OrderedDict

from idtrackerai_validator_server import lab_paths

logger = logging.getLogger(__name__)

BLOCK = 500           # frames read at once (~15 ms for 12 flies)
MAX_BLOCKS = 100      # kept in memory (~1.5 MB each for 12 flies)
WHOLE = 2000          # a range longer than this (a whole chunk) is read as asked and not kept
# in_frame_index, x, y, fragment, modified, area, local_identity, identity
IN_FRAME, X, Y, FRAGMENT, MODIFIED, AREA, LOCAL, IDENTITY = range(8)

_ROWS = ("SELECT r.frame_number, r.in_frame_index, r.x, r.y, r.fragment, r.modified, r.area, i.local_identity, i.identity "
         "FROM ROI_0 r LEFT JOIN IDENTITY i ON i.frame_number = r.frame_number AND i.in_frame_index = r.in_frame_index "
         "WHERE r.frame_number BETWEEN ? AND ? ORDER BY r.frame_number, r.in_frame_index")
_TIMES = "SELECT frame_number, frame_time FROM STORE_INDEX WHERE frame_number BETWEEN ? AND ?"

_lock = threading.Lock()
_blocks = OrderedDict()    # (dbfile, stamp, block) -> (rows, times)
_reading = {}              # the same key -> Lock: each block is read once
_exact = None


def stamp(dbfile):
    """Changes whenever the database file is written"""
    st = os.stat(dbfile)
    return st.st_mtime_ns, st.st_size


def _json_is_exact(con):
    """sqlite before 3.42 writes 15 digits of a number in JSON: not the number that is stored"""
    global _exact
    if _exact is None:
        values = [1032.9843613298337, 0.1 + 0.2, 2 / 3, 1e-7 / 3, 12345678.901234567, 5.0]
        try:
            _exact = json.loads(con.execute(f"SELECT json_array({', '.join('?' * len(values))})", values).fetchone()[0]) == values
        except sqlite3.Error:
            _exact = False
        if not _exact:
            logger.warning("sqlite %s does not write numbers exactly in JSON: rows are read one by one", sqlite3.sqlite_version)
    return _exact


def _as_json(con, query, args, n):
    cols = ", ".join(f"c{i}" for i in range(n))
    return con.execute(f"WITH q({cols}) AS ({query}) SELECT json_group_array(json_array({cols})) FROM q", args).fetchone()[0]


def all_rows(con, query, args, n):
    """The n columns of every row of a query, read in one step"""
    return json.loads(_as_json(con, query, args, n)) if _json_is_exact(con) else con.execute(query, args).fetchall()


def _text(con, query, args, n):
    """The same as bytes to hash"""
    return (_as_json(con, query, args, n) if _json_is_exact(con) else json.dumps(con.execute(query, args).fetchall())).encode()


def _read(dbfile, first, last):
    """({frame: [row]} in in_frame_index order, {frame: frame_time}) of a range"""
    rows, times = {}, {}
    con = sqlite3.connect(f"file:{dbfile}?mode=ro", uri=True, timeout=30)
    try:
        for fn, *values in all_rows(con, _ROWS, (first, last), 9):
            rows.setdefault(fn, []).append(tuple(values))
        try:
            for fn, t in all_rows(con, _TIMES, (first, last), 2):
                times.setdefault(fn, t)
        except sqlite3.Error as error:
            logger.warning("No times in %s: %s", dbfile, error)
    finally:
        con.close()
    return rows, times


def _block(dbfile, k, now):
    key = (dbfile, now, k)
    with _lock:
        hit = _blocks.get(key)
        if hit is not None:
            _blocks.move_to_end(key)
            return hit
        reading = _reading.setdefault(key, threading.Lock())
    with reading:
        with _lock:
            hit = _blocks.get(key)
        if hit is None:
            hit = _read(dbfile, k * BLOCK, (k + 1) * BLOCK - 1)
            with _lock:
                _blocks[key] = hit
                for old in [q for q in _blocks if q[0] == dbfile and q[1] != now]:
                    del _blocks[old]
                while len(_blocks) > MAX_BLOCKS:
                    _blocks.popitem(last=False)
                _reading.pop(key, None)
    return hit


def rows_between(dbfile, first, last):
    """{frame: [row tuple (IN_FRAME ... IDENTITY)]} of the frames of [first, last] that have rows"""
    first, last = int(first), int(last)
    if last - first >= WHOLE:
        return _read(dbfile, first, last)[0]
    now, out = stamp(dbfile), {}
    for k in range(max(0, first) // BLOCK, last // BLOCK + 1):
        rows = _block(dbfile, k, now)[0]
        if k * BLOCK >= first and (k + 1) * BLOCK - 1 <= last:
            out.update(rows)
        else:
            for fn in range(max(first, k * BLOCK), min(last, (k + 1) * BLOCK - 1) + 1):
                if fn in rows:
                    out[fn] = rows[fn]
    return out


def rows_of(dbfile, frames):
    """{frame: [row tuple]} of some frames"""
    now, out = stamp(dbfile), {}
    for fn in frames:
        rows = _block(dbfile, fn // BLOCK, now)[0].get(fn)
        if rows is not None:
            out[fn] = rows
    return out


def frame_time(dbfile, frame_number):
    """STORE_INDEX's frame_time (ms), None without"""
    return _block(dbfile, frame_number // BLOCK, stamp(dbfile))[1].get(frame_number)


def content_hash(dbfile, chunk, chunksize):
    """Hash of what the proposals of a chunk are made from in the database: its machine rows, frame times and links. The
    database's file time also changes when the validated tables or the metadata are written: then this stays."""
    first, last = chunk * chunksize, (chunk + 1) * chunksize - 1
    con = sqlite3.connect(f"file:{dbfile}?mode=ro", uri=True, timeout=30)
    h = hashlib.sha1()
    try:
        have = {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
        if {"ROI_0", "IDENTITY"} <= have:
            h.update(_text(con, _ROWS, (first, last), 9))
        if "STORE_INDEX" in have:
            h.update(_text(con, _TIMES, (first, last), 2))
        if "CONCATENATION" in have:
            h.update(_text(con, "SELECT local_identity, identity FROM CONCATENATION WHERE chunk = ?", (chunk,), 2))
        if "LANDMARKS" in have:
            h.update(_text(con, "SELECT shape, specification FROM LANDMARKS", (), 2))
        if "METADATA" in have:
            h.update(_text(con, "SELECT field, value FROM METADATA WHERE field IN ('date_time', 'frame_width', 'frame_height', "
                                "'chunksize', 'idtrackerai_conf') ORDER BY field", (), 2))
    finally:
        con.close()
    return h.hexdigest()[:16]


# ---- is the tracking of a chunk still the one something was made from? ---------------------------------------------

_hashes = {}        # dbfile -> (stamp, {chunk: content_hash})
_hash_locks = {}    # (dbfile, chunk) -> Lock
_checking = {}      # dbfile -> Thread going through its chunks


def _hash_path(dbfile):
    return os.path.join(lab_paths.CONTINUITY_CACHE_DIR, f"{os.path.splitext(os.path.basename(dbfile))[0]}.content.json")


def _known(dbfile):
    """(stamp of now, {chunk: hash} known for it: in memory, else as the last server left them)"""
    now = stamp(dbfile)
    with _lock:
        hit = _hashes.get(dbfile)
        if hit is not None and hit[0] == now:
            return now, hit[1]
    found = {}
    try:
        with open(_hash_path(dbfile)) as handle:
            kept = json.load(handle)
        if kept["dbfile"] == dbfile and tuple(kept["stamp"]) == now:
            found = {int(c): h for c, h in kept["chunks"].items()}
    except (OSError, ValueError, KeyError, TypeError):
        pass
    with _lock:
        hit = _hashes.get(dbfile)
        if hit is None or hit[0] != now:
            _hashes[dbfile] = hit = (now, found)
        return now, hit[1]


def known_hash(dbfile, chunk):
    """content_hash of the chunk in the database as it is now, or None when it has not been worked out yet"""
    return _known(dbfile)[1].get(chunk)


def known_hashes(dbfile, chunk):
    """(stamp, {chunk: hash}) as note_hashes takes it, the hash when it is known"""
    now, hashes = _known(dbfile)
    return now, {chunk: hashes[chunk]} if chunk in hashes else {}


def note_hashes(dbfile, when, found):
    """{chunk: hash} worked out elsewhere (a worker process) for the database's stamp `when`"""
    now, hashes = _known(dbfile)
    if tuple(when) == now:
        with _lock:
            hashes.update(found)


def chunk_hash(dbfile, chunk, chunksize):
    """content_hash of the chunk in the database as it is now, worked out once (~0.5 s for 12 flies, nearly all of it in
    sqlite: the other threads go on)"""
    with _lock:
        lock = _hash_locks.setdefault((dbfile, chunk), threading.Lock())
    with lock:
        while True:
            now, hashes = _known(dbfile)
            if chunk in hashes:
                return hashes[chunk]
            value = content_hash(dbfile, chunk, chunksize)
            if stamp(dbfile) == now:        # else written meanwhile: again
                with _lock:
                    hashes[chunk] = value
                return value


def keep_hashes(dbfile):
    """The hashes known, written for the next server"""
    now, hashes = _known(dbfile)
    with _lock:
        chunks = {str(c): h for c, h in hashes.items()}
    path = _hash_path(dbfile)
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        tmp = f"{path}.{os.getpid()}.{threading.get_ident()}.part"
        with open(tmp, "w") as handle:
            json.dump({"dbfile": dbfile, "stamp": list(now), "chunks": chunks}, handle)
        os.replace(tmp, path)
    except OSError as error:
        logger.warning("Could not keep %s: %s", path, error)


def check_chunks(dbfile, chunks, chunksize):
    """Work out the hashes of these chunks, in this order, in a thread of its own (one per database: while it runs the
    call does nothing). -> how many are not known yet"""
    _, hashes = _known(dbfile)
    missing = [c for c in chunks if c not in hashes]
    if not missing:
        return 0

    def work():
        try:
            for c in missing:
                chunk_hash(dbfile, c, chunksize)
            keep_hashes(dbfile)
        except Exception:
            logger.exception("Could not check the tracking in %s", dbfile)
    with _lock:
        thread = _checking.get(dbfile)
        if thread is None or not thread.is_alive():
            _checking[dbfile] = thread = threading.Thread(target=work, name="check-tracking", daemon=True)
            thread.start()
    return len(missing)
