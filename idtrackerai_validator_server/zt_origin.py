"""
zt_origin.py  —  when frame_time 0 is: the one origin of every ZT and clock of the server.

imgstore's frame_time (STORE_INDEX / index.db, ms) counts from the experiment start in the folder name
(YYYY-MM-DD_HH-MM-SS), not from the recording's creation (METADATA date_time = created_utc): flyhostel's
`get_frame_time_origin`, which falls back to created_utc floored to the hour only when the folder name is ≥ 1 h
away from created_utc − first frame_time (a renamed folder). The pose's t, the leg events and flyhostel's ZT
ranges (integrate-human-annotations --start-zt / --end-zt, get_chunk_range_from_zt) count from it.

Until v1.32.0 the server floored METADATA date_time to the hour instead (Group viewer ZT, Annotate tab clock,
lasting swaps, Ethograms): the same for recordings created in the folder's hour, 1 h late for
FlyHostel1_3X_2025-04-01_16-00-00 and FlyHostel4_3X_2025-03-25_16-00-00 (created at 17:00 in a 16:00 folder,
first frame_time 3617 / 3605 s).

- `frame_time_origin(dbfile)`: that datetime (UTC, naive), cached per database stamp; flyhostel's own function when
  installed, else the same rule here (also for a minimal bundle, whose database lacks the first frames);
- `clock_origin_s(dbfile)`: seconds since 00:00 of its day: clock (the Annotate tab's) = it + frame_time / 1000;
- `zt_offset_s(dbfile, reference_hour)`: seconds to add to frame_time / 1000 to get the ZT in s, counted from the
  last ZT0 at or before the origin (flyhostel's -get_zt0_ms / 1000 = load_meta_info's t_after_ref; Ethograms,
  Leg movements, Leg events);
- `viewer_offset_s(dbfile, reference_hour)`: the Group viewer's: clock origin − reference_hour, not wrapped to the
  day before when the folder starts before ZT0 (as it always was).
"""
import datetime
import logging
import os
import re
import sqlite3
import threading
from contextlib import closing

from idtrackerai_validator_server.compat import HAS_FLYHOSTEL

logger = logging.getLogger(__name__)

_DATETIME_DIR = re.compile(r"\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2}")
_cache = {}
_lock = threading.Lock()


def _stamp(dbfile):
    try:
        st = os.stat(dbfile)
        return st.st_mtime_ns, st.st_size
    except OSError:
        return None


def _recording_start(dbfile):
    """(created_utc as a naive UTC datetime, frame_time ms of the recording's first frame), read only. A minimal
    bundle's database (exchange_bundle.cut_database) keeps only the scene frames: there the first frame's time is
    extrapolated back from the first frame kept at the nominal framerate (recordings run up to ~0.3 % slower: a few
    minutes off after a day, far within the hour the rule allows)."""
    with closing(sqlite3.connect(f"file:{dbfile}?mode=ro", uri=True, timeout=30)) as conn:
        created = float(conn.execute("SELECT value FROM METADATA WHERE field = 'date_time'").fetchone()[0])
        frame, first = conn.execute(
            "SELECT frame_number, frame_time FROM STORE_INDEX WHERE frame_number = (SELECT MIN(frame_number) FROM STORE_INDEX)"
        ).fetchone()
        if frame and _is_bundle(dbfile):
            framerate = float(conn.execute("SELECT value FROM METADATA WHERE field = 'framerate'").fetchone()[0])
            first = first - frame / framerate * 1000
    return datetime.datetime.utcfromtimestamp(created), float(first)


def _is_bundle(dbfile):
    return os.path.exists(os.path.join(os.path.dirname(dbfile), "bundle.json"))


def _folder_start(basedir):
    matches = [p for p in os.path.normpath(basedir).split(os.sep) if _DATETIME_DIR.fullmatch(p)]
    if len(matches) != 1:
        raise ValueError(f"No single YYYY-MM-DD_HH-MM-SS folder in {basedir}")
    return datetime.datetime.strptime(matches[0], "%Y-%m-%d_%H-%M-%S")


def _origin_copy(basedir, dbfile):
    """flyhostel's get_frame_time_origin without flyhostel (same rule), the database opened read only"""
    folder = _folder_start(basedir)
    created, first = _recording_start(dbfile)
    if abs((created - datetime.timedelta(milliseconds=first) - folder).total_seconds()) < 3600:
        return folder
    return created.replace(minute=0, second=0, microsecond=0)


def _floored(dbfile):
    """What the server used until v1.32.0: date_time floored to the hour"""
    created, _ = _recording_start(dbfile)
    return created.replace(minute=0, second=0, microsecond=0)


def frame_time_origin(dbfile):
    """datetime (UTC) at which frame_time = 0 of the experiment of `dbfile` (its folder is the basedir)"""
    dbfile = os.path.abspath(dbfile)
    key = (dbfile, _stamp(dbfile))
    with _lock:
        hit = _cache.get(key)
    if hit is not None:
        return hit
    basedir = os.path.dirname(dbfile)
    try:
        if HAS_FLYHOSTEL and not _is_bundle(dbfile):
            from flyhostel.utils.utils import get_frame_time_origin
            origin = get_frame_time_origin(basedir, dbfile=dbfile)
        else:
            origin = _origin_copy(basedir, dbfile)
    except ValueError as error:          # no dated folder in the path: the old rule
        logger.warning("Origin of %s from date_time floored to the hour: %s", dbfile, error)
        origin = _floored(dbfile)
    with _lock:
        _cache[key] = origin
    return origin


def clock_origin_s(dbfile):
    """Seconds since 00:00 of the origin's day at frame_time 0"""
    o = frame_time_origin(dbfile)
    return o.hour * 3600 + o.minute * 60 + o.second + o.microsecond / 1e6


def zt_offset_s(dbfile, reference_hour):
    """frame_time / 1000 + this = seconds since the last ZT0 (reference_hour, UTC) at or before the origin"""
    origin = frame_time_origin(dbfile)
    zt0 = datetime.datetime.combine(origin.date(), datetime.time()) + datetime.timedelta(hours=float(reference_hour))
    if zt0 > origin:
        zt0 -= datetime.timedelta(days=1)
    return (origin - zt0).total_seconds()


def viewer_offset_s(dbfile, reference_hour):
    """The Group viewer's ZT offset (s): clock origin − ZT0, negative when the folder starts before ZT0"""
    return clock_origin_s(dbfile) - float(reference_hour) * 3600


def moved(dbfile):
    """True when the origin is not date_time floored to the hour, the rule until v1.32.0: what was computed from
    frame times then (clocks, ZT) is off by the difference here. Keys of caches holding clocks add the origin only
    then, so they stay valid for every other experiment."""
    dbfile = os.path.abspath(dbfile)
    key = ("moved", dbfile, _stamp(dbfile))
    with _lock:
        if key in _cache:
            return _cache[key]
    try:
        value = frame_time_origin(dbfile) != _floored(dbfile)
    except (sqlite3.Error, OSError, TypeError, ValueError):
        value = False
    with _lock:
        _cache[key] = value
    return value
