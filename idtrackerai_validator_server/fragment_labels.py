"""
Labels of whole idtrackerai fragments given without a box, kept in the sidecar (validator_annotations.db):

    fragment_batches (id, t, author, kind, note, params, n, undone)
    fragment_labels  (id, batch, chunk, fragment, first_frame, last_frame, label, priority, margin, reason, author, t)

kind / priority: `solver` 1 (the fragment solver, solver.py), `swap` 2 (swap completion, below), `decision` 3 (a
person's answer in the Decisions queue). The label of a fragment is the one of its rows in a batch not undone with
the highest priority, then the latest; label NULL = cleared. A box a person saved always wins over them: flyhostel's
integrate-human-annotations (validator_annotations.select_fragment_labels, flyhostel >= the commit of this branch)
reads them below the boxes, and the proposals of the Annotate tab show them on unsaved frames only for fragments no
saved box labels. first_frame / last_frame: the fragment's frames in the chunk when it was labelled; the
integration leaves a label out when the fragment has rows outside them since (split by a NEW-FRAGMENT tag). Every
batch can be undone (its rows stop counting); nothing else is ever deleted.

Swap completion (`complete_swaps`): a person labelled fragment A as fly X where idtrackerai had it as Y; the one
unlabelled fragment B of the same chunk idtrackerai gave X at the same time (the other half of an exchange: 38 of the
145 fragments idtrackerai named wrong in FlyHostel3_18X_2026-11-23, 48 / 233 in FlyHostel3_12X_2026-12-04) gets Y,
when no other fragment has Y then. Run per chunk after a relabel / save; it also withdraws (clears) the completions
whose reason is gone.
"""
import json
import logging
import threading
import time
from collections import Counter

from idtrackerai_validator_server import tracking_rows

logger = logging.getLogger(__name__)

PRIORITY = {"solver": 1, "swap": 2, "decision": 3}
KINDS = tuple(PRIORITY)

SCHEMA = """
    CREATE TABLE IF NOT EXISTS fragment_batches (id INTEGER PRIMARY KEY, t REAL, author TEXT, kind TEXT, note TEXT,
                                                 params TEXT, n INTEGER, undone REAL);
    CREATE TABLE IF NOT EXISTS fragment_labels (id INTEGER PRIMARY KEY, batch INTEGER, chunk INTEGER, fragment INTEGER,
                                                first_frame INTEGER, last_frame INTEGER, label TEXT, priority INTEGER,
                                                margin REAL, reason TEXT, author TEXT, t REAL);
    CREATE INDEX IF NOT EXISTS fragment_labels_chunk ON fragment_labels (chunk, fragment);
    CREATE INDEX IF NOT EXISTS fragment_labels_batch ON fragment_labels (batch);
"""


def has_tables(con):
    return {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")} >= {"fragment_labels", "fragment_batches"}


def effective(con, chunk=None, kinds=None):
    """{(chunk, fragment): {label, priority, kind, batch, margin, reason, first_frame, last_frame, t, author}} of
    the fragments whose label is set (cleared ones left out), optionally of one chunk / some kinds"""
    if not has_tables(con):
        return {}
    where, args = "WHERE b.undone IS NULL", []
    if chunk is not None:
        where += " AND l.chunk = ?"
        args.append(int(chunk))
    if kinds:
        where += f" AND b.kind IN ({','.join('?' * len(kinds))})"
        args += list(kinds)
    rows = con.execute(
        "SELECT l.chunk, l.fragment, l.label, l.priority, b.kind, l.batch, l.margin, l.reason, l.first_frame, "
        "l.last_frame, l.t, l.author, l.id FROM fragment_labels l JOIN fragment_batches b ON b.id = l.batch "
        f"{where} ORDER BY l.chunk, l.fragment, l.priority DESC, l.t DESC, l.id DESC", args).fetchall()
    out, seen = {}, set()
    for c, f, label, priority, kind, batch, margin, reason, first, last, t, author, _ in rows:
        if (c, f) in seen:
            continue
        seen.add((c, f))
        if label is None or label == "":
            continue
        out[(c, f)] = {"label": str(label), "priority": priority, "kind": kind, "batch": batch, "margin": margin,
                       "reason": reason, "first_frame": first, "last_frame": last, "t": t, "author": author}
    return out


def chunk_signature(con, chunks):
    """{chunk: [(fragment, label, batch)]} of the effective labels of these chunks, for the pre-download's sigs"""
    out = {}
    for (c, f), v in effective(con).items():
        if c in chunks:
            out.setdefault(c, []).append((f, v["label"], v["batch"]))
    return out


def write_batch(con, kind, author, decisions, note="", params=None, now=None):
    """A batch of decisions [{chunk, fragment, first_frame, last_frame, label (None = clear), margin, reason}]; those
    giving the label the fragment has already (from this kind or a higher one) are left out. -> (batch id or None, n)"""
    if kind not in PRIORITY:
        raise ValueError(f"kind is one of {KINDS}")
    now = time.time() if now is None else now
    current = effective(con)
    todo = []
    for d in decisions:
        key = (int(d["chunk"]), int(d["fragment"]))
        label = None if d.get("label") in (None, "") else str(d["label"])
        have = current.get(key)
        if have is not None and have["priority"] > PRIORITY[kind]:
            continue      # a higher kind decided it
        if (have["label"] if have else None) == label:
            continue
        if label is None and have is None:
            continue
        todo.append((key, label, d))
    if not todo:
        return None, 0
    cur = con.execute("INSERT INTO fragment_batches (t, author, kind, note, params, n) VALUES (?, ?, ?, ?, ?, ?)",
                      (now, author, kind, note, json.dumps(params) if params is not None else None, len(todo)))
    batch = cur.lastrowid
    con.executemany(
        "INSERT INTO fragment_labels (batch, chunk, fragment, first_frame, last_frame, label, priority, margin, reason, "
        "author, t) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        [(batch, key[0], key[1], int(d["first_frame"]), int(d["last_frame"]), label, PRIORITY[kind], d.get("margin"),
          d.get("reason"), author, now) for key, label, d in todo])
    return batch, len(todo)


def undo_batch(con, batch, now=None):
    """The batch's labels stop counting. -> {batch, kind, n} or raises KeyError (no batch) / ValueError (undone)"""
    row = con.execute("SELECT kind, n, undone FROM fragment_batches WHERE id = ?", (int(batch),)).fetchone()
    if row is None:
        raise KeyError(batch)
    if row[2] is not None:
        raise ValueError("undone already")
    con.execute("UPDATE fragment_batches SET undone = ? WHERE id = ?", (time.time() if now is None else now, int(batch)))
    return {"batch": int(batch), "kind": row[0], "n": row[1]}


def batch_status(con, batches, person=None):
    """Is each batch's effect still in force? {batch id: {status, in_force, rows, why}} of these (not undone)
    batches. A row of a batch is in force when it sets a label, it is the one `effective` takes for its fragment
    (no later batch of its kind or a higher one withdrew / replaced it) and no box a person saved labels the fragment
    (a box always wins). status: `in_force` (k rows in force) / `resolved` (none: withdrawn, replaced, overridden by
    saved boxes, or a batch that only clears earlier labels) / `undone`. why: what resolved the other rows, in words.
    person(chunk) -> {fragments a saved box labels} (None: not looked at)."""
    ids = [int(b) for b in batches]
    if not ids or not has_tables(con):
        return {}
    marks = ",".join("?" * len(ids))
    undone = {bid: u for bid, u in con.execute(f"SELECT id, undone FROM fragment_batches WHERE id IN ({marks})", ids)}
    own = con.execute(f"SELECT id, batch, chunk, fragment, label, reason FROM fragment_labels WHERE batch IN ({marks})",
                      ids).fetchall()
    keys = sorted({(c, f) for _, _, c, f, _, _ in own})
    # every row of those fragments in a batch not undone, in `effective`'s order: the first one is what counts
    winner = {}
    for c, f in keys:
        top = con.execute(
            "SELECT l.id, l.batch, l.label, l.reason, b.kind FROM fragment_labels l JOIN fragment_batches b "
            "ON b.id = l.batch WHERE b.undone IS NULL AND l.chunk = ? AND l.fragment = ? "
            "ORDER BY l.priority DESC, l.t DESC, l.id DESC LIMIT 1", (c, f)).fetchone()
        winner[(c, f)] = top
    persons = {}
    out = {bid: {"status": "undone" if undone.get(bid) is not None else "in_force", "in_force": 0, "rows": 0, "why": []}
           for bid in ids if bid in undone}
    for rid, bid, c, f, label, reason in own:
        st = out[bid]
        st["rows"] += 1
        if st["status"] == "undone":
            continue
        if person is not None and c not in persons:
            persons[c] = set(person(c) or ())
        boxed = f in persons.get(c, ())
        top = winner.get((c, f))
        what = None
        if label is None or label == "":
            what = f"fragment {f}: label withdrawn" + (f" ({reason})" if reason else "")
        elif top is None or top[0] != rid:
            if top is not None and (top[2] is None or top[2] == ""):
                what = f"fragment {f}: withdrawn by batch {top[1]}" + (f" ({top[3]})" if top[3] else "")
            elif top is not None:
                what = f"fragment {f}: replaced by batch {top[1]} ({top[4]}, label {top[2]})"
        if boxed:
            what = f"fragment {f}: overridden by saved boxes" + (f"; {what.split(': ', 1)[1]}" if what else "")
        if what is None:
            st["in_force"] += 1
        else:
            st["why"].append(what)
    for st in out.values():
        if st["status"] != "undone" and st["in_force"] == 0:
            st["status"] = "resolved"
    return out


def list_batches(con, limit=10, kinds=None, person=None):
    """The last batches, newest first, each with batch_status's `status`, `in_force` and `why` (person: see there)"""
    if not has_tables(con):
        return []
    where, args = "", []
    if kinds:
        where, args = f"WHERE kind IN ({','.join('?' * len(kinds))})", list(kinds)
    out = []
    for bid, t, author, kind, note, params, n, undone in con.execute(
            f"SELECT id, t, author, kind, note, params, n, undone FROM fragment_batches {where} ORDER BY id DESC LIMIT ?",
            (*args, int(limit))):
        chunks = [c for (c,) in con.execute("SELECT DISTINCT chunk FROM fragment_labels WHERE batch = ? ORDER BY chunk", (bid,))]
        out.append({"id": bid, "t": t, "author": author, "kind": kind, "note": note,
                    "params": json.loads(params) if params else None, "n": n, "undone": undone, "chunks": chunks})
    status = batch_status(con, [b["id"] for b in out], person)
    for b in out:
        st = status.get(b["id"], {})
        b.update(status=st.get("status"), in_force=st.get("in_force"), why=st.get("why", []))
    return out


# --- the fragments of a chunk ------------------------------------------------------------------------------

_frag_cache = {}      # (dbfile, chunk) -> (stamp, fragments, frames)
_frag_lock = threading.Lock()


def chunk_fragments(dbfile, chunk, chunksize):
    """{fragment: {first, last, n, lid (idtrackerai's local identity, the most common non-zero one, else 0),
    start (x, y), end (x, y), area (median)}} of a chunk's machine rows (ROI_0 + IDENTITY), cached per database stamp"""
    return _chunk(dbfile, chunk, chunksize)[0]


def chunk_frames(dbfile, chunk, chunksize):
    """{frame: (rows, rows with a fragment and a local identity)} of a chunk's tracked frames (cached as chunk_fragments)"""
    return _chunk(dbfile, chunk, chunksize)[1]


def _chunk(dbfile, chunk, chunksize):
    now = tracking_rows.stamp(dbfile)
    key = (dbfile, int(chunk))
    with _frag_lock:
        hit = _frag_cache.get(key)
    if hit and hit[0] == now:
        return hit[1], hit[2]
    lo = int(chunk) * chunksize
    rows = tracking_rows.rows_between(dbfile, lo, lo + chunksize - 1)
    acc, frames = {}, {}
    for fn in sorted(rows):
        frames[fn] = (len(rows[fn]), sum(1 for r in rows[fn] if r[tracking_rows.FRAGMENT] is not None and r[tracking_rows.LOCAL]))
        for r in rows[fn]:
            frag = r[tracking_rows.FRAGMENT]
            if frag is None:
                continue
            a = acc.get(frag)
            if a is None:
                a = acc[frag] = {"first": fn, "last": fn, "n": 0, "lids": Counter(), "start": (r[tracking_rows.X], r[tracking_rows.Y]),
                                 "areas": []}
            a["last"] = fn
            a["n"] += 1
            a["end"] = (r[tracking_rows.X], r[tracking_rows.Y])
            lid = r[tracking_rows.LOCAL]
            if lid:
                a["lids"][int(lid)] += 1
            if r[tracking_rows.AREA] is not None and len(a["areas"]) < 50:
                a["areas"].append(r[tracking_rows.AREA])
    out = {}
    for frag, a in acc.items():
        areas = sorted(a["areas"])
        out[int(frag)] = {"first": a["first"], "last": a["last"], "n": a["n"],
                          "lid": a["lids"].most_common(1)[0][0] if a["lids"] else 0,
                          "start": a["start"], "end": a["end"], "area": areas[len(areas) // 2] if areas else None}
    with _frag_lock:
        _frag_cache[key] = (now, out, frames)
        if len(_frag_cache) > 64:
            _frag_cache.pop(next(iter(_frag_cache)))
    return out, frames


QUIET_MARGIN = 2     # frames around a scene where no fragment may start or end


def quiet_scene(dbfile, chunksize, n_animals, start, length, unsure=(), margin=QUIET_MARGIN):
    """Why a scene needs no person (a str), else None.

    No idtrackerai fragment starts or ends in [start - margin, end + margin], but at the first / last tracked frame of
    its chunk(s), and every frame of it has the N flies with a fragment and a local identity: a fly's identity cannot
    change inside a fragment (1 impure fragment of 3,652 / 4,066 in the two experiments measured, both split by people).
    A scene holding a chunk boundary is quiet only when that boundary is not in `unsure` (box_annotations.unsure_boundaries:
    every fly on both sides, each linked to a clearly nearest one), the link the integration makes there by position.
    On FlyHostel3_12X_2026-12-04 / FlyHostel3_18X_2026-11-23 almost every such scene is the 7 frames scene_qc.csv puts
    around a chunk start ("between chunks")."""
    end = start + length - 1
    chunks = range(start // chunksize, end // chunksize + 1)
    if len(chunks) > 2:
        return None
    crossing = len(chunks) == 2
    if crossing and chunks[1] * chunksize in set(unsure):
        return None
    lo, hi = start - margin, end + margin
    for chunk in chunks:
        frags, frames = _chunk(dbfile, chunk, chunksize)
        if not frames:
            return None
        first_tracked, last_tracked = min(frames), max(frames)
        for f in frags.values():
            if (f["first"] > first_tracked and lo <= f["first"] <= hi) or (f["last"] < last_tracked and lo <= f["last"] <= hi):
                return None
        a, b = max(start, chunk * chunksize), min(end, (chunk + 1) * chunksize - 1)
        if a < first_tracked or b > last_tracked:
            return None
        for fn in range(a, b + 1):
            count, good = frames.get(fn, (0, 0))
            if count != n_animals or good != n_animals:
                return None
    return "sure chunk boundary, no fragment starts or ends" if crossing else "no fragment starts or ends"


def _overlap(a, b):
    return a["first"] <= b["last"] and b["first"] <= a["last"]


def person_labels(labels):
    """{fragment: label} of chunk_fragment_labels' plain stretches (the last label a saved frame gives), and the
    fragments split by NEW-FRAGMENT tags (left to people)"""
    out, split = {}, set()
    for key, given in labels.items():
        frag, _, start = str(key).partition("@")
        if start:
            split.add(int(frag))
            continue
        if given:
            out[int(frag)] = str(given[-1][1])
    return out, split


SWAP_MIN_FRAMES = 3     # fragments this short get no swap completion (flyhostel's SHORT_FRAGMENT leaves them out too)


def plan_swaps(frags, person, split, auto):
    """Swap completions of a chunk: {B: (Y, A, X)}. frags: chunk_fragments; person: {fragment: label} saved boxes;
    split: fragments split by tags; auto: {fragment: label} of the other kinds (solver, decision) of the chunk."""
    def label_of(f):
        if f in person:
            return person[f]
        if f in auto:
            return auto[f]
        lid = frags[f]["lid"]
        return str(lid) if lid else None

    out = {}
    for a, x in sorted(person.items()):
        fa = frags.get(a)
        if fa is None or not fa["lid"] or str(fa["lid"]) == x:
            continue
        y = str(fa["lid"])
        candidates = [b for b, fb in frags.items()
                      if b != a and str(fb["lid"]) == x and _overlap(fa, fb)
                      and b not in person and b not in split and b not in auto]
        if len(candidates) != 1:
            continue
        b = candidates[0]
        fb = frags[b]
        if fb.get("n", fb["last"] - fb["first"] + 1) <= SWAP_MIN_FRAMES:
            continue     # mostly a second detection of a fly another row holds: two names on one fly
        busy = any(c not in (a, b) and _overlap(fb, fc) and label_of(c) == y for c, fc in frags.items())
        if busy or b in out:
            continue
        out[b] = (y, a, x)
    return out


def complete_swaps(con, dbfile, chunk, chunksize, labels, author, now=None):
    """Writes the chunk's swap completions (a `swap` batch, see the module's docstring) and clears the ones whose
    reason is gone. labels: chunk_fragment_labels of the chunk. -> (batch or None, n)"""
    frags = chunk_fragments(dbfile, chunk, chunksize)
    person, split = person_labels(labels)
    current = effective(con, chunk)
    auto = {f: v["label"] for (c, f), v in current.items() if v["kind"] != "swap"}
    planned = plan_swaps(frags, person, split, auto)
    decisions = []
    for b, (y, a, x) in planned.items():
        fb = frags[b]
        decisions.append({"chunk": chunk, "fragment": b, "first_frame": fb["first"], "last_frame": fb["last"], "label": y,
                          "reason": f"exchange with fragment {a}: labelled {x} where idtrackerai had {y}"})
    for (c, f), v in current.items():
        if v["kind"] == "swap" and f not in planned:
            fb = frags.get(f, {"first": v["first_frame"], "last": v["last_frame"]})
            decisions.append({"chunk": c, "fragment": f, "first_frame": fb["first"], "last_frame": fb["last"], "label": None,
                              "reason": "the exchange it completed is gone"})
    if not decisions:
        return None, 0
    return write_batch(con, "swap", author, decisions, note=f"swap completion, chunk {chunk}", now=now)
