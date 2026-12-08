"""lasting_swaps.py: the search for lasting identity swaps in the validated tables of one experiment (ROI_0_VAL +
IDENTITY_VAL), the method of the swap scan of 2026-12 (bot item 57, ~/flyhostel_backups/swap_scan_2026-12/REPORT.md:
18 lasting swaps in 15 of 312 experiments), run in the app after "Write validated tables" and by the button "Search for
lasting swaps" of the Annotate tab's integration checks.

How (scan.py + closing.py of the scan, same constants):
1. Followed tracks: every fly's place is followed by position whatever identity the table gives it. When identities jump
   (a step longer than the chunk's jump threshold, swaps.detect_block's: `jump_bl` body lengths, at least `step_factor` x the
   99th percentile one-frame step), the jumping ones (and those not seen) are matched to the places the flies were last
   at (linear_sum_assignment); when another matching than "every identity stays with its fly" is clearly shorter
   (<= RATIO of it, each move <= max(near, 15 % of the jump)), the identities changed flies there: an event. Flies unseen
   for more than STALE_S may be anywhere. Two identities on one blob (< DUP_PX apart): the one that came there is left out
   (and counted as a double identity).
2. The map identity -> fly is kept, so an event is closed when all its identities are back on the flies they had before
   it; exchanges undone within FLICKER_S are flickers. `steady`: in the frames around it (up to 12 before / after), is the
   exchanged reading the better one? Under 0.5 the event is contradicted (`likely: false`, group "unlikely") and the others
   are closed again without it.
3. Suspects: events not undone for at least MIN_LASTS_S (in the scan of 2026-12 every one over 10 s lasted to the end of the
   table). `score` = jump score x holds (0.8 when a fly was unseen, 0.5 unknown); of the scan's candidates over 10 min,
   16 of 17 with a score >= LIKELY_SCORE were real.

Misses (REPORT.md): swaps without a jump (flies fighting / tumbling / flying through each other), swaps while two identities
are on one fly or several flies are unlabelled for > ~2 s, mistakes there from the first frame of the table, and which side
of a swap is right. Calibrated on FlyHostel4_12X_2026-11-15 before its fix: 7 of its 8 known lasting swaps.

Read only: the database is opened with sqlite's mode=ro (immutable when in WAL mode without a -wal file; a WAL database
being written is refused) in a child process (`python -m idtrackerai_validator_server.lasting_swaps request.json`, nice 19,
ionice idle, JSON lines on stdout). The result is kept in $QC_CACHE_DIR/lasting_swaps/<flat>.json with the database's
stamp (mtime, size); suspects also become a review set `lasting_<flat>` (review_sets.py, renderer swap_correction, render
kind "suspect": left the tables now, right the same with the identities exchanged back from the jump on), its verdicts kept
when the search runs again. Nothing is written beside the experiment.

Routes: GET /api/annotate/lasting_swaps (the loaded experiment: `validated`, `result` or null, `outdated`, running `job`),
POST /api/annotate/lasting_swaps {"experiment"} starts the search (202; 409 while one runs or another experiment is loaded,
400 without validated tables or with one fly). start_search() is also called by box_annotations when Write validated tables
succeeded."""
import heapq
import json
import logging
import os
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time

import numpy as np

from idtrackerai_validator_server import lab_paths
from idtrackerai_validator_server.experiments import to_flat

logger = logging.getLogger(__name__)

VERSION = 1                       # bump when what is found changes: kept results are made again
CACHE_DIR = os.path.join(lab_paths.QC_CACHE_DIR, "lasting_swaps")
STALE_S, RATIO, DUP_PX, FLICKER_S = 2.0, 0.6, 1.0, 2.0
MIN_LASTS_S = 60.0                # a suspect: not undone for at least this long
LIKELY_SCORE = 0.55
DOUBLE_MIN_S = 2.0                # double identities listed (longer than this)
ROWS_BEFORE_S, ROWS_AFTER_S = 20.0, 12.0      # rows written for the review clip (correction_clip's MAX_BEFORE_S / MAX_AFTER_S)
SET_PREFIX = "lasting_"

_lock = threading.Lock()
_running = {}                     # flat -> job


# ---- reading the database, read only --------------------------------------------------------------------------------

def _wal(path):
    with open(path, "rb") as handle:
        return handle.read(20)[18] == 2


def connect_ro(path):
    """sqlite connection that cannot write: mode=ro; a WAL database without -wal file opened immutable (mode=ro alone would
    make a -shm next to it); a WAL database with a -wal file (being written) is refused"""
    extra = ""
    if _wal(path):
        if os.path.exists(path + "-wal"):
            raise RuntimeError("the database is being written (it has a -wal file): try again later")
        extra = "&immutable=1"
    con = sqlite3.connect(f"file:{path}?mode=ro{extra}", uri=True, timeout=30)
    con.execute("PRAGMA temp_store=MEMORY")
    return con


def stamp(path):
    st = os.stat(path)
    return [st.st_mtime, st.st_size]


def _read(con, f0, f1):
    """rows of ROI_0_VAL (frame, in_frame_index, x, y) of [f0, f1] and their IDENTITY_VAL identity (0 when none)"""
    r = np.array(con.execute("SELECT frame_number, in_frame_index, x, y FROM ROI_0_VAL WHERE frame_number BETWEEN ? AND ?",
                             (f0, f1)).fetchall(), float)
    i = np.array(con.execute("SELECT frame_number, in_frame_index, identity FROM IDENTITY_VAL WHERE frame_number BETWEEN ? AND ?",
                             (f0, f1)).fetchall(), float)
    if not len(r):
        return r.reshape(0, 4), np.zeros(0, np.int64)
    out = np.zeros(len(r))
    if len(i):
        i = i[~np.isnan(i[:, :2]).any(1)]
        rk, ik = [np.nan_to_num(a[:, 0] * 1024 + a[:, 1]).astype(np.int64) for a in (r, i)]
        o = np.argsort(ik, kind="stable")
        ik = ik[o]
        p = np.searchsorted(ik, rk)
        ok = p < len(ik)
        ok[ok] = ik[p[ok]] == rk[ok]
        out[ok] = np.nan_to_num(i[o][p[ok], 2])
    return r, out.astype(np.int64)


def _meta(con):
    meta = dict(con.execute("SELECT field, value FROM METADATA WHERE field IN ('framerate', 'chunksize', 'pixels_per_cm')").fetchall())
    return float(meta["framerate"]), int(float(meta["chunksize"]))


_validated = {}                   # path -> (stamp, bool)


def has_validated(path):
    """ROI_0_VAL and IDENTITY_VAL are in the database (cached per mtime / size: asked with every /api/annotate/scenes)"""
    try:
        now = stamp(path)
    except OSError:
        return False
    hit = _validated.get(path)
    if hit and hit[0] == now:
        return hit[1]
    _validated[path] = (now, _has_validated(path))
    return _validated[path][1]


def _has_validated(path):
    try:
        con = connect_ro(path)
    except (OSError, RuntimeError, sqlite3.Error):
        return False
    try:
        names = {n for (n,) in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        return {"ROI_0_VAL", "IDENTITY_VAL"} <= names
    except sqlite3.Error:
        return False
    finally:
        con.close()


# ---- 1. followed tracks (scan.py's Tracks) --------------------------------------------------------------------------

class Tracks:
    """identity -> fly by position, over the whole table"""

    def __init__(self, n, fr, body, near_bl):
        self.n, self.fr, self.body, self.near = n, fr, body, near_bl * body
        self.map = np.arange(n)
        self.pos = np.full((n, 2), np.nan)
        self.seen = np.full(n, -10 ** 12)                  # of the flies
        self.events, self.lost = [], 0
        self.forced = set()

    def chunk(self, P, f0, jump):
        T, n = len(P), self.n
        here = ~np.isnan(P[:, :, 0])
        idx = np.where(here, np.arange(T)[:, None], -1)
        idx = np.maximum.accumulate(idx, 0)
        prev = np.vstack([np.full(n, -1), idx[:-1]])
        cols = np.arange(n)
        own = P[np.maximum(prev, 0), cols]
        first = prev < 0
        d = np.hypot(*(P - own).transpose(2, 0, 1))
        d[first | ~here] = np.nan
        with np.errstate(invalid="ignore"):
            J = d >= jump
        J[first & here] = True                             # first time seen in the chunk: compared with the carry

        def sync(t):                                       # places of the flies as of the frames before t
            for a in range(n):
                k = prev[t, a] if t < T else idx[T - 1, a]
                if k >= 0 and (a not in self.forced) and f0 + k > self.seen[self.map[a]]:
                    self.pos[self.map[a]] = P[k, a]
                    self.seen[self.map[a]] = f0 + k
        pending = sorted(set(np.flatnonzero(J.any(1)).tolist()))
        heapq.heapify(pending)
        done = -1
        for a in list(self.forced):
            k = np.flatnonzero(here[:, a])
            if len(k):
                heapq.heappush(pending, int(k[0]))
        while pending:
            t = heapq.heappop(pending)
            if t == done:
                continue
            done = t
            sync(t)
            mov = []
            for a in [a for a in range(n) if here[t, a]]:
                k = self.map[a]
                if np.isnan(self.pos[k, 0]):
                    self.pos[k] = P[t, a]
                    self.seen[k] = f0 + t
                    self.forced.discard(a)
                    continue
                if np.hypot(*(P[t, a] - self.pos[k])) >= jump:
                    mov.append(a)
                elif a in self.forced:
                    self.forced.discard(a)
                    self.pos[k] = P[t, a]
                    self.seen[k] = f0 + t
            if mov:
                absent = [a for a in range(n) if not here[t, a] and not np.isnan(self.pos[self.map[a], 0])]
                self.lost += sum(f0 + t - self.seen[self.map[a]] > STALE_S * self.fr for a in mov)
                if len(mov) + len(absent) >= 2:
                    self.solve(t, f0, P, mov, absent, jump)
                for a in mov:
                    k = self.map[a]
                    self.pos[k] = P[t, a]
                    self.seen[k] = f0 + t
                    self.forced.discard(a)
                for a in list(self.forced):
                    k = np.flatnonzero(here[t + 1:, a])
                    if len(k):
                        heapq.heappush(pending, int(k[0]) + t + 1)
        sync(T)

    def solve(self, t, f0, P, mov, absent, jump):
        """mov: identities away from their fly's last place, absent: not there. Flies unseen for longer than STALE_S may be
        anywhere: going to such a fly costs little, but only counts when another identity took this one's own place."""
        from scipy.optimize import linear_sum_assignment
        who = mov + absent
        fl = [int(self.map[a]) for a in who]
        f = f0 + t
        m = len(mov)
        new = np.array([P[t, a] for a in mov])
        D = np.hypot(*(new[:, None] - self.pos[fl][None]).transpose(2, 0, 1))
        gaps = f - self.seen[fl]
        stale = gaps > STALE_S * self.fr
        E = np.where(stale[None], np.minimum(D, self.near / 2), D)
        C = E.copy()
        C[:, m:] += 0.1 * self.body                        # a fly not seen is a worse answer than one seen
        r, c = linear_sum_assignment(C)
        to = {int(i): int(j) for i, j in zip(r, c)}
        src = {j: i for i, j in to.items()}
        seen, comps = set(), []
        for s in range(m):
            if s in seen or to[s] == s:
                continue
            i = s                                          # back to the start of the chain
            while i in src and src[i] != s:
                i = src[i]
            comp = [i]
            seen.add(i)
            j = to[i]
            while j < m and j not in comp:
                comp.append(j)
                seen.add(j)
                j = to[j]
            comps.append((comp, j))
        for comp, end in comps:
            fresh = [i for i in comp if not stale[to[i]]]  # moves onto the place of a fly just seen there
            if not fresh:
                continue
            if any(stale[to[i]] and D[i, to[i]] > self.near and src.get(i) not in fresh for i in comp):
                continue
            if any(D[i, to[i]] > max(self.near, 0.15 * (D[i, i] if not stale[i] else 0)) for i in fresh):
                continue
            so = sum(D[i, i] for i in comp if not stale[i])
            sa = sum(D[i, to[i]] for i in fresh)
            nso = sum(not stale[i] for i in comp)
            if not nso or sa > RATIO * so:
                continue
            closed = end in comp
            newmap = {who[i]: fl[to[i]] for i in comp}
            if not closed:                                 # the absent identity gets the fly left over
                newmap[who[end]] = (set(fl[i] for i in comp + [end]) - set(newmap.values())).pop()
                self.forced.add(who[end])
            gap = int(max([gaps[to[i]] for i in fresh] + [gaps[i] for i in comp if not stale[i]]))
            for a, k in newmap.items():
                self.map[a] = k
            size = min(1.0, so / nso / (2 * jump))
            close = 1 - sa / so
            score = close * size * (1.0 if gap <= 2 else float(np.exp(-gap / self.fr))) * (1.0 if closed else 0.8)
            i0 = fresh[0]
            self.events.append(dict(
                frame=int(f), ids=sorted(a + 1 for a in newmap), complete=bool(closed),
                stale=int(max([0] + [gaps[j] for j in set(comp) | {to[i] for i in comp} if stale[j]])),
                moves={str(a + 1): int(k) + 1 for a, k in newmap.items()}, d_own=round(float(so / nso), 1),
                d_alt=round(float(sa / len(fresh)), 1),
                apart=round(float(np.hypot(*(self.pos[fl[i0]] - self.pos[fl[to[i0]]]))), 1), gap=gap,
                score=round(float(score), 3), n_movers=m, missing=len(absent)))


# ---- 2. which events last (closing.py) ------------------------------------------------------------------------------

def close(ev, nid, last, fr):
    """Replay the map identity -> fly from the events; flips undone within FLICKER_S taken out first (nearest pairs first),
    then every event closed by the first later one that puts its identities back."""
    m = list(range(1, nid + 1))
    if ev and "src" not in ev[0]:                          # whose fly each identity took, independent of the map
        for e in ev:
            inv = {f: i + 1 for i, f in enumerate(m)}
            e["src"] = {int(k): inv[v] for k, v in e["moves"].items()}
            for k, v in e["moves"].items():
                m[int(k) - 1] = v
        m = list(range(1, nid + 1))
    for e in ev:
        e["m0"] = m[:]
        for k, j in e["src"].items():
            m[k - 1] = e["m0"][j - 1]
        e["m1"] = m[:]
        e["flicker"], e["returns"], e["closed_at"] = False, [], None
    L = ev[:]
    while True:
        P = []
        for k, e in enumerate(L):
            for q in L[k + 1:]:
                if q["frame"] - e["frame"] > FLICKER_S * fr:
                    break
                if set(q["ids"]) & set(e["ids"]):
                    if q["ids"] == e["ids"] and all(q["m1"][i - 1] == e["m0"][i - 1] for i in e["ids"]):
                        P.append((q["frame"] - e["frame"], k, e, q))
                    break
        if not P:
            break
        _, _, e, q = min(P, key=lambda t: t[:2])
        e["flicker"] = q["flicker"] = True
        e["end"], e["lasts"], q["end"], q["lasts"] = q["frame"], q["frame"] - e["frame"], q["frame"], 0
        L = [x for x in L if x is not e and x is not q]
    open_ = []
    for e in L:
        still = []
        for o in open_:
            if all(e["m1"][i - 1] == o["m0"][i - 1] for i in o["ids"]):
                o["closed_at"] = e["frame"]
                e["returns"].append(o["frame"])
            else:
                still.append(o)
        open_ = still
        if not e["returns"]:
            open_.append(e)
    for e in L:
        e["end"] = e["closed_at"] if e["closed_at"] is not None else last
        e["lasts"] = 0 if e["returns"] else e["end"] - e["frame"]
    return ev


def steady(con, e, n=12):
    """Positions up to n frames before against up to n frames after the event: share of the comparisons in which the exchange
    is the better reading, and the median distances (own place, exchanged place)"""
    f, g = e["frame"], max(1, e["gap"])
    a, b = f - g - n, f + n
    ident = {(x, i): k for x, i, k in con.execute(
        "SELECT frame_number, in_frame_index, identity FROM IDENTITY_VAL WHERE frame_number BETWEEN ? AND ?", (a, b))}
    P = {}
    for x, i, u, v in con.execute("SELECT frame_number, in_frame_index, x, y FROM ROI_0_VAL WHERE frame_number BETWEEN ? AND ?", (a, b)):
        if u is not None and ident.get((x, i)):
            P[int(x), int(ident[x, i])] = np.array([u, v])
    inv = {e["m0"][i - 1]: i for i in e["ids"]}            # fly -> identity that was on it before
    src = {i: inv.get(e["m1"][i - 1]) for i in e["ids"]}    # identity now -> identity whose place it took
    S = []
    for k0 in (1, 3, 6):
        for k1 in (1, 3, 6, 10):
            p = [(i, src[i]) for i in e["ids"] if (f + k1, i) in P and (f - g - k0 + 1, i) in P and src[i]
                 and (f - g - k0 + 1, src[i]) in P]
            if not p:
                continue
            own = min(np.hypot(*(P[f + k1, i] - P[f - g - k0 + 1, i])) for i, j in p)
            alt = min(np.hypot(*(P[f + k1, i] - P[f - g - k0 + 1, j])) for i, j in p)
            S.append((own, alt))
    if not S:
        return None, None, None
    S = np.array(S)
    return round(float((S[:, 1] < .7 * S[:, 0]).mean()), 2), round(float(np.median(S[:, 0])), 1), round(float(np.median(S[:, 1])), 1)


def checked_close(con, ev, nid, last, fr):
    """close(), with the events taken out that the frames around them contradict (steady() under 0.5; not judged after a fly
    unseen for seconds); their absence changes the map, so the others are closed again"""
    L = ev
    while True:
        close(L, nid, last, fr)
        bad = []
        for e in L:
            if e["flicker"] or "holds" in e:
                continue
            e["holds"], e["own_px"], e["exchanged_px"] = steady(con, e)
            if not e["stale"] and e["holds"] is not None and e["holds"] < .5:
                bad.append(e)
        if not bad:
            return ev
        for e in bad:
            e["contradicted"] = True
        L = [e for e in L if not e.get("contradicted")]


# ---- the search -----------------------------------------------------------------------------------------------------

def search(dbfile, n_animals, progress=lambda p: None, rows_dir=None):
    """The lasting swaps of the validated tables of `dbfile` (read only). With rows_dir, the rows around each suspect
    (frame_number,identity,x,y, now / exchanged back) are written there for its review clip."""
    from idtrackerai_validator_server import swaps
    t0 = time.time()
    before = stamp(dbfile)
    con = connect_ro(dbfile)
    try:
        fr, cs = _meta(con)
        params = swaps.params_with()
        body = params["body_mm"] * swaps._pixels_per_cm(con) / 10
        first, last = swaps._tracked_range(con, "ROI_0_VAL")
        if first is None:
            raise RuntimeError("ROI_0_VAL has no rows")
        chunks = list(range(first // cs, last // cs + 1))
        prev, carry, tr, nid, dups = None, {}, None, int(n_animals), {}
        counts = dict(rows=0, without_identity=0, frames_identity_twice=0, frames=0, frames_flies_missing=0, empty_chunks=0)
        for k, c in enumerate(chunks):
            a, b = max(first, c * cs), min(last, (c + 1) * cs - 1)
            r, key = _read(con, a, b)
            progress((k + 1) / len(chunks) * 0.95)
            if not len(r):
                counts["empty_chunks"] += 1
                prev, carry = None, {}
                continue
            fn = r[:, 0].astype(np.int64)
            if prev != c - 1:
                carry = {}
            _, carry, jump = swaps.detect_block(fn, key, r[:, 2], r[:, 3], a, b, fr, body, params, carry)
            prev = c
            if tr is None:
                nid = max(int(n_animals), int(key.max()))
                tr = Tracks(nid, fr, body, params["near_bl"])
            ok = (key > 0) & (key <= nid)
            T = b - a + 1
            P = np.full((T, nid, 2), np.nan)
            cnt = np.zeros((T, nid), int)
            np.add.at(cnt, (fn[ok] - a, key[ok] - 1), 1)
            P[fn[ok] - a, key[ok] - 1] = r[ok, 2:4]
            counts["rows"] += len(r)
            counts["without_identity"] += int((key == 0).sum())
            counts["frames_identity_twice"] += int((cnt > 1).any(1).sum())
            counts["frames"] += T
            counts["frames_flies_missing"] += int(((cnt > 0).sum(1) < n_animals).sum())
            j = jump or params["jump_bl"] * body
            # two identities on one blob: the one that jumped there (or came later) is the guest, not followed
            P2 = P.copy()
            P2[cnt > 1] = np.nan
            for u in range(nid):
                for v in range(u + 1, nid):
                    with np.errstate(invalid="ignore"):
                        s = np.hypot(*(P[:, u] - P[:, v]).T) < DUP_PX
                    hit = np.flatnonzero(s)
                    if not len(hit):
                        continue
                    for run in np.split(hit, np.flatnonzero(np.diff(hit) > 1) + 1):
                        k0, D = run[0], []
                        for w in (u, v):
                            h = np.flatnonzero(~np.isnan(P2[:k0, w, 0]))
                            p0 = P2[h[-1], w] if len(h) else tr.pos[tr.map[w]]
                            D.append(np.hypot(*(P[k0, w] - p0)) if not np.isnan(p0).any() else 1e9)
                        P2[run, u if D[0] > D[1] else v] = np.nan
                        dups.setdefault((u + 1, v + 1), []).append([int(a + k0), int(a + run[-1]), len(run)])
            tr.chunk(P2, a, j)
        events = tr.events if tr is not None else []
        checked_close(con, events, nid, last, fr)
        suspects, brief = [], 0
        for e in events:
            if e["flicker"]:
                brief += e.get("lasts", 0) > 0
                continue
            if e["returns"] and not e["lasts"]:
                continue
            if e["lasts"] < MIN_LASTS_S * fr:
                brief += 1
                continue
            hold = e.get("holds")
            score = round(e["score"] * (.8 if e["stale"] else hold if hold is not None else .5), 3)
            contradicted = bool(e.get("contradicted"))
            inv = {e["m0"][i - 1]: i for i in e["ids"]}
            back = {i: inv.get(e["m1"][i - 1]) for i in e["ids"]}      # identity now -> the one that was on its fly
            suspects.append({
                "id": f"{e['frame']}_{'-'.join(map(str, e['ids']))}", "frame": e["frame"], "end": int(e["end"]),
                "flies": e["ids"], "frames": int(e["lasts"]), "lasts_s": round(e["lasts"] / fr, 1),
                "ends": "end of table" if e["closed_at"] is None else "exchanged back",
                "score": score, "jump_score": e["score"], "holds": hold, "own_px": e.get("own_px"),
                "exchanged_px": e.get("exchanged_px"), "jump_px": e["d_own"], "to_place_px": e["d_alt"], "gap_frames": e["gap"],
                "unseen_frames": e["stale"], "complete": e["complete"], "at_chunk_start": e["frame"] % cs == 0,
                "chunk": e["frame"] // cs, "likely": not contradicted,
                "group": "unlikely" if contradicted else "likely" if score >= LIKELY_SCORE else "possible",
                "back": {str(k): v for k, v in back.items() if v is not None}})
        order = {"likely": 0, "possible": 1, "unlikely": 2}
        suspects.sort(key=lambda s: (order[s["group"]], -s["frames"]))
        doubles = []
        for (u, v), runs in dups.items():
            merged = []
            for s, e_, n in runs:
                if merged and s - merged[-1][1] <= fr:
                    merged[-1][1] = e_
                    merged[-1][2] += n
                else:
                    merged.append([s, e_, n])
            doubles += [{"flies": [u, v], "frame": s, "end": e_, "frames": n, "seconds": round(n / fr, 1)}
                        for s, e_, n in merged if n >= DOUBLE_MIN_S * fr]
        doubles.sort(key=lambda d: -d["frames"])
        if rows_dir and suspects:
            os.makedirs(rows_dir, exist_ok=True)
            for s in suspects:
                write_rows(con, s, fr, os.path.join(rows_dir, s["id"]))
    finally:
        con.close()
    if stamp(dbfile) != before:
        raise RuntimeError("the database changed while it was searched: search again")
    progress(1.0)
    return {"version": VERSION, "stamp": before, "framerate": fr, "chunksize": cs, "n_animals": int(n_animals), "nid": nid,
            "body_px": round(body, 1), "first": first, "last": last, "hours": round((last - first) / fr / 3600, 2),
            "counts": counts, "suspects": suspects, "n_suspects": len(suspects),
            "n_likely": sum(s["group"] == "likely" for s in suspects), "brief": brief, "reappeared_after_2s": int(tr.lost) if tr else 0,
            "doubles": doubles[:50], "n_doubles": len(doubles), "seconds": round(time.time() - t0, 1),
            "min_lasts_s": MIN_LASTS_S, "likely_score": LIKELY_SCORE}


def write_rows(con, s, fr, base):
    """<base>_before.csv: rows of the tables now around the jump; <base>_after.csv: the same with the identities exchanged
    back from the jump on (each fly keeps the identity it had before it)"""
    f = s["frame"]
    a, b = int(f - ROWS_BEFORE_S * fr), int(f + ROWS_AFTER_S * fr)
    r, key = _read(con, a, b)
    back = {int(k): v for k, v in s["back"].items()}
    with open(base + "_before.csv", "w") as h1, open(base + "_after.csv", "w") as h2:
        h1.write("frame_number,identity,x,y\n")
        h2.write("frame_number,identity,x,y\n")
        for (g, _, x, y), i in zip(r, key):
            if i <= 0 or x != x:
                continue
            h1.write(f"{int(g)},{i},{x:.2f},{y:.2f}\n")
            h2.write(f"{int(g)},{back.get(int(i), i) if g >= f else i},{x:.2f},{y:.2f}\n")


# ---- the child process ----------------------------------------------------------------------------------------------

def child_main(path):
    """python -m idtrackerai_validator_server.lasting_swaps request.json: {dbfile, n_animals, out, rows_dir}; JSON lines
    {"progress"} then {"done": true} (result in `out`) or {"error"}"""
    try:
        os.nice(19)
    except OSError:
        pass
    try:
        import psutil
        psutil.Process().ionice(psutil.IOPRIO_CLASS_IDLE)
    except Exception:
        pass
    with open(path) as handle:
        req = json.load(handle)
    last = [-1.0]

    def progress(p):
        if p - last[0] >= .01 or p >= 1:
            last[0] = p
            print(json.dumps({"progress": round(p, 3)}), flush=True)
    try:
        result = search(req["dbfile"], req["n_animals"], progress, req.get("rows_dir"))
        with open(req["out"] + ".tmp", "w") as handle:
            json.dump(result, handle)
        os.replace(req["out"] + ".tmp", req["out"])
        print(json.dumps({"done": True}), flush=True)
    except Exception as error:
        print(json.dumps({"error": str(error)}), flush=True)
        raise


# ---- kept results ---------------------------------------------------------------------------------------------------

def cache_path(flat):
    return os.path.join(CACHE_DIR, flat + ".json")


def kept(flat):
    try:
        with open(cache_path(flat)) as handle:
            return json.load(handle)
    except (OSError, ValueError):
        return None


def set_id(flat):
    return SET_PREFIX + flat


def state_of(experiment, dbfile):
    """What the panel shows: validated, result (kept, with `outdated`: why it may not be of these tables), running job"""
    flat = to_flat(experiment)
    result = kept(flat)
    outdated = None
    if result is not None:
        try:
            now = stamp(dbfile)
        except OSError:
            now = None
        if result.get("version") != VERSION:
            outdated = "searched with an older version"
        elif now is None or [round(x, 3) for x in now] != [round(x, 3) for x in result["stamp"]]:
            outdated = "the database was written since"
    with _lock:
        job = _running.get(flat)
    job = job.to_dict() if job is not None and job.status == "running" else None
    return {"validated": has_validated(dbfile), "result": result, "outdated": outdated, "job": job,
            "min_lasts_s": MIN_LASTS_S}


def _clock_zt(result, dbfile, experiment):
    """clock (s since 00:00 of the first day, the Annotate tab's) and ZT (h; ZT0 at the flies' reference_hour when they
    share one) of each suspect and double"""
    items = result["suspects"] + result["doubles"]
    frames = sorted({x["frame"] for x in items} | {x["end"] for x in items})
    clocks, ref = {}, None
    try:
        import io
        import pandas as pd
        con = connect_ro(dbfile)
        try:
            # box_annotations._clock: STORE_INDEX frame_time (ms) from the o'clock hour the recording started in
            start = int(float(con.execute("SELECT value FROM METADATA WHERE field='date_time'").fetchone()[0]))
            hour = (start - start % 3600) % 86400
            for k in range(0, len(frames), 900):
                part = frames[k:k + 900]
                clocks.update({int(f): hour + t / 1000 for f, t in con.execute(
                    f"SELECT frame_number, frame_time FROM STORE_INDEX WHERE frame_number IN ({','.join('?' * len(part))})", part)
                    if t is not None})
            row = con.execute("SELECT value FROM METADATA WHERE field='ethoscope_metadata'").fetchone()
        finally:
            con.close()
        if row and row[0]:
            hours = pd.read_csv(io.StringIO(row[0]), index_col=0)["reference_hour"].dropna().unique()
            ref = float(hours[0]) if len(hours) == 1 else None
    except Exception as error:
        logger.info("No reference hour of %s: %s", experiment, error)
    result["reference_hour"] = ref
    for x in items:
        for k, f in (("clock", x["frame"]), ("clock_end", x["end"])):
            x[k] = clocks.get(f)
        x["zt"] = None if x["clock"] is None or ref is None else round(x["clock"] / 3600 - ref, 3)
        x["zt_end"] = None if x["clock_end"] is None or ref is None else round(x["clock_end"] / 3600 - ref, 3)


def make_review_set(experiment, result, rows_dir, info):
    """The suspects as review set lasting_<flat> (verdicts of an earlier search kept by item id); its id"""
    from idtrackerai_validator_server import review_sets
    flat = to_flat(experiment)
    work = tempfile.mkdtemp(prefix="lasting_set_")
    try:
        os.makedirs(os.path.join(work, "rows"))
        items = []
        for s in result["suspects"]:
            for side in ("before", "after"):
                shutil.copy2(os.path.join(rows_dir, f"{s['id']}_{side}.csv"), os.path.join(work, "rows", f"{s['id']}_{side}.csv"))
            flies = ", ".join(map(str, s["flies"]))
            when = f"ZT {s['zt']:.2f}" if s.get("zt") is not None else f"frame {s['frame']}"
            how_long = (f"{s['lasts_s'] / 3600:.1f} h" if s["lasts_s"] >= 3600 else f"{s['lasts_s'] / 60:.0f} min") + \
                       (" (to the end of the table)" if s["ends"] == "end of table" else " (then exchanged back)")
            back = ", ".join(f"{k} → {v}" for k, v in s["back"].items() if str(k) != str(v))
            what = (f"identities {flies} seem to change flies at frame {s['frame']:,}: each jumps onto the place another "
                    f"had ({s['jump_px']:.0f} px jump, {s['to_place_px']:.0f} px from that place)")
            items.append({
                "id": s["id"], "title": f"Flies {flies} at {when}", "group": s["group"], "experiment": flat, "frame": s["frame"],
                "summary": f"identities {flies}, {how_long}, score {s['score']:.2f}",
                "facts": [["Flies", flies], ["From", f"frame {s['frame']:,}" + (f", ZT {s['zt']:.2f}" if s.get("zt") is not None else "")],
                          ["Lasts", how_long], ["Score", f"{s['score']:.2f} (jump {s['jump_score']:.2f}, frames around it "
                                                          f"{'-' if s['holds'] is None else s['holds']})"],
                          ["Exchanged back", back or "-"]] + ([["Note", "the frames around it do not confirm the exchange"]]
                                                               if not s["likely"] else []),
                "alarm": s["group"] == "likely", "images": [],
                "render": {"kind": "suspect", "flies": s["flies"], "what": what, "how_long": how_long,
                           "correction": "none: only a suspect. Right: the identities exchanged back from the jump on, "
                                         "so each fly keeps the identity it had before it",
                           "before": f"rows/{s['id']}_before.csv", "after": f"rows/{s['id']}_after.csv"}})
        groups = [g for g in ({"id": "likely", "title": "Likely swaps", "description": f"score >= {LIKELY_SCORE}"},
                              {"id": "possible", "title": "Possible swaps", "description": f"score < {LIKELY_SCORE}"},
                              {"id": "unlikely", "title": "Unlikely", "description": "the frames around the jump do not confirm it"})
                  if any(x["group"] == g["id"] for x in items)]
        s = {"format": review_sets.FORMAT, "version": review_sets.VERSION, "id": set_id(flat),
             "title": f"Lasting swaps? {review_sets.short_name(flat)} ({len(items)})", "renderer": "swap_correction",
             "description": "Places where the validated tables' identities seem to change flies and stay so for at least "
                            f"{MIN_LASTS_S:.0f} s (search for lasting swaps, {time.strftime('%Y-%m-%d %H:%M')}). Left the "
                            "tables now, right the same identities exchanged back from the jump on. Nothing is corrected.",
             "question": "Do the validated tables keep each identity on its fly here?",
             "ok_means": "no swap: the left side (the tables now) follows the flies",
             "not_ok_means": "a swap: the identities change flies (the right side follows them), or doubtful",
             "groups": groups, "experiments": {flat: info}, "items": items, "source": "lasting_swaps"}
        with open(os.path.join(work, "set.json"), "w") as handle:
            json.dump(s, handle, indent=1)
        review_sets.import_set(work, replace=True)
        return s["id"]
    finally:
        shutil.rmtree(work, ignore_errors=True)


def run_child(req, job):
    from idtrackerai_validator_server.conflict_video import child_env
    from idtrackerai_validator_server.oscompat import end_tree, new_session
    from idtrackerai_validator_server.processes import Tail
    path = os.path.join(req["work"], "request.json")
    with open(path, "w") as handle:
        json.dump(req, handle)
    process = subprocess.Popen([sys.executable, *(["-s"] if sys.flags.no_user_site else []), "-m",
                                "idtrackerai_validator_server.lasting_swaps", path], stdin=subprocess.DEVNULL,
                               stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=child_env(), cwd=req["work"], **new_session())
    tail, error, done = Tail(process.stderr), None, False
    try:
        for line in process.stdout:
            try:
                said = json.loads(line)
            except ValueError:
                continue
            if "progress" in said:
                job.update(0, progress=min(0.97, said["progress"]))
            elif said.get("done"):
                done = True
            elif "error" in said:
                error = said["error"]
        code = process.wait()
    finally:
        end_tree(process, 5)
        process.stdout.close()
    if not done:
        raise RuntimeError(error or f"the search ended with exit code {code}: {tail.text()}")


def start_search(state, why="asked"):
    """Start the search on the experiment of `state` (experiment, dbfile, n_animals, chunksize, framerate optional) as a job;
    (job, created). The running one when there is one."""
    from idtrackerai_validator_server.jobs import start_job
    experiment, dbfile = state["experiment"], state["dbfile"]
    flat = to_flat(experiment)
    with _lock:
        job = _running.get(flat)
        if job is not None and job.status == "running":
            return job, False

        def work(job):
            job.update(0, status="running")
            os.makedirs(CACHE_DIR, exist_ok=True)
            tmp = tempfile.mkdtemp(prefix=f".work-{flat}-", dir=CACHE_DIR)
            try:
                req = {"dbfile": dbfile, "n_animals": int(state["n_animals"]), "out": os.path.join(tmp, "result.json"),
                       "rows_dir": os.path.join(tmp, "rows"), "work": tmp}
                run_child(req, job)
                with open(req["out"]) as handle:
                    result = json.load(handle)
                _clock_zt(result, dbfile, experiment)
                result.update(experiment=flat, searched_at=time.time(), why=why, set=None)
                if result["suspects"]:
                    info = {"chunksize": result["chunksize"], "framerate": result["framerate"], "n_animals": int(state["n_animals"]),
                            "files": []}
                    result["set"] = make_review_set(experiment, result, req["rows_dir"], info)
                with open(cache_path(flat) + ".tmp", "w") as handle:
                    json.dump(result, handle)
                os.replace(cache_path(flat) + ".tmp", cache_path(flat))
                job.result = {"experiment": flat, "n_suspects": result["n_suspects"], "n_likely": result["n_likely"],
                              "set": result["set"], "seconds": result["seconds"]}
                job.update(0, status="done", progress=1.0)
            except Exception as error:
                job.update(0, status="failed", error=str(error))
                raise
            finally:
                shutil.rmtree(tmp, ignore_errors=True)
                with _lock:
                    if _running.get(flat) is job:
                        del _running[flat]

        job = start_job(f"Search for lasting swaps in {flat}", [flat], work)
        _running[flat] = job
        return job, True


def register_lasting_swaps(app, get_state):
    from flask import jsonify, request

    @app.route("/api/annotate/lasting_swaps", methods=["GET"])
    def lasting_swaps_get():
        state = get_state()
        if state is None:
            return jsonify({"error": "load an experiment with a tracking database"}), 400
        return jsonify({"experiment": to_flat(state["experiment"]), **state_of(state["experiment"], state["dbfile"])})

    @app.route("/api/annotate/lasting_swaps", methods=["POST"])
    def lasting_swaps_post():
        state = get_state()
        if state is None:
            return jsonify({"error": "load an experiment with a tracking database"}), 400
        body = request.get_json(silent=True) or {}
        if body.get("experiment") and to_flat(body["experiment"]) != to_flat(state["experiment"]):
            return jsonify({"error": f"{to_flat(state['experiment'])} is loaded, not {body['experiment']}"}), 409
        if int(state["n_animals"]) < 2:
            return jsonify({"error": "one fly: no identities to exchange"}), 400
        if not has_validated(state["dbfile"]):
            return jsonify({"error": "no validated tables (ROI_0_VAL, IDENTITY_VAL): write them first"}), 400
        job, created = start_search(state, "asked")
        return jsonify({"job": job.to_dict(), "created": created}), 202 if created else 409


if __name__ == "__main__":
    child_main(sys.argv[1])
