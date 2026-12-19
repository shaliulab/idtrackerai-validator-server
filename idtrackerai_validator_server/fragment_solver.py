"""
The fragment solver: identities of idtrackerai's fragments followed by motion through a chunk, one decision per fragment
(annotate_load_review_2026-12-19.md, item 1; harness `solve.py`, setting e200).

Per chunk, in time order:
    * seeds: the fragments at the chunk's first tracked frame, with the label a person / an earlier decision gave them,
      else idtrackerai's local identity; `lidmap` = idtrackerai's local identity -> the seed's label;
    * events: the fragments starting later, grouped by start frame. The flies whose fragment ended before are free;
      a fragment a person (or a decision) labelled takes its fly; the others are matched to the free flies by distance
      (last position, or the position of the fragment it rode along with, `host`), gated at GATE0 + GATE_PER x frames
      unseen, with a "not a fly" column at DUMMY; Hungarian. margin = how much worse the best matching is when the pair
      is forbidden;
    * elimination: one fragment left without fly, one free fly left, fly-sized (0.5-1.6 x the chunk's median area),
      longer than TINY frames, within ELIM px: that fly;
    * a decision is `auto` (written as a fragment label) only when idtrackerai agrees (lidmap; a local identity no seed
      had stands for itself) and margin >= M_AGREE, or idtrackerai has no say (local identity 0) and margin >= M_NONE or
      by elimination; when
      idtrackerai disagrees it is never auto: `ask` (the Decisions queue). Fragments of TINY frames or fewer do not move
      their fly's last position.

Measured on the validated FlyHostel3_12X_2026-12-04 / FlyHostel3_18X_2026-11-23 against what people saved (asks answered
right, as the harness does): 1227 / 962 auto, 132 / 68 of them fixing idtrackerai, 3 / 5 wrong (770 / 6637 rows; the 18X
ones at chunk 144 frame 2043921, chunk 190 2683184-389 and the impure fragment 57 of chunk 193), 285 / 160 asks.

`solve_chunk` decides; `run` writes the autos that change something (label != idtrackerai's local identity) as one
`solver` batch of fragment_labels (priority 1: below swap completion, decisions and every box a person saved), with
the margin; never a fragment a person labelled, never one split by a NEW-FRAGMENT tag.
"""
import json
import logging
import os
import time

import numpy as np
from scipy.optimize import linear_sum_assignment

from idtrackerai_validator_server import fragment_labels, lab_paths, tracking_rows
from idtrackerai_validator_server.experiments import to_flat

logger = logging.getLogger(__name__)

BIG = 1e6
GATE0 = 40.0          # px
GATE_PER = 12.0       # px per frame unseen
DUMMY = 120.0         # cost of "not a fly / unknown" (3 x GATE0)
HOST_PX = 60.0        # a fragment ending within this of another alive the next frame rides along with it
TINY = 3              # frames: a fragment this short does not move its fly
M_AGREE = 25.0        # margin (px) for an auto decision idtrackerai agrees with
M_NONE = 60.0         # ... when idtrackerai has no say
ELIM = 200.0          # px, elimination
AREA = (0.5, 1.6)     # fly-sized for elimination, x the chunk's median area
SETTING = {"gate0": GATE0, "gate_per": GATE_PER, "dummy": DUMMY, "tiny": TINY, "m_agree": M_AGREE, "m_none": M_NONE,
           "m_dis": None, "elim": ELIM, "name": "e200"}


def _positions(rows):
    """{fragment: {frame: (x, y)}} and {frame: [(fragment, x, y)]} of a chunk's rows"""
    pos, by_frame = {}, {}
    for fn, rs in rows.items():
        for r in rs:
            frag = r[tracking_rows.FRAGMENT]
            if frag is None:
                continue
            frag = int(frag)
            pos.setdefault(frag, {})[fn] = (r[tracking_rows.X], r[tracking_rows.Y])
            by_frame.setdefault(fn, []).append((frag, r[tracking_rows.X], r[tracking_rows.Y]))
    return pos, by_frame


def solve_chunk(dbfile, chunk, chunksize, known=None, split=()):
    """Decisions of a chunk: [{fragment, first, last, n, lid, kind (seed | known | auto | ask | nolink | nofree),
    label (auto / known / seed: the fly), guess (idtrackerai's, as the integration has it without decision), margin,
    dist, elimination, candidates [(label, px)] (ask: the free flies by distance)}].
    known: {fragment: label} a person or a decision gave (they are not decided again); split: fragments split by
    NEW-FRAGMENT tags (never decided)."""
    known = {int(k): int(v) for k, v in (known or {}).items()}
    frags = fragment_labels.chunk_fragments(dbfile, chunk, chunksize)
    if not frags:
        return []
    lo = chunk * chunksize
    pos, by_frame = _positions(tracking_rows.rows_between(dbfile, lo, lo + chunksize - 1))
    first_frame = {f: min(p) for f, p in pos.items()}
    areas = [v["area"] for v in frags.values() if v["area"]]
    median_area = float(np.median(areas)) if areas else None

    def host_of(fe, x, y, own):
        best, best_d = None, HOST_PX
        for frag, hx, hy in by_frame.get(fe + 1, []):
            if frag == own or first_frame.get(frag, fe + 1) > fe:
                continue
            d = float(np.hypot(hx - x, hy - y))
            if d <= best_d:
                best, best_d = frag, d
        return best

    def where(h, t):
        p = pos[h]
        if t in p:
            return p[t]
        frames = sorted(p)
        return p[frames[-1]] if t > frames[-1] else p[frames[0]]

    c0 = min(v["first"] for v in frags.values())
    out, last, lidmap = [], {}, {}

    def entry(f, kind, label=None, **kw):
        v = frags[f]
        return {"fragment": f, "first": v["first"], "last": v["last"], "n": v["n"], "lid": v["lid"], "kind": kind,
                "x": round(float(v["start"][0]), 1), "y": round(float(v["start"][1]), 1),
                "label": label, "guess": lidmap.get(v["lid"], v["lid"]) if v["lid"] else None, "margin": None, "dist": None,
                "elimination": False, "candidates": None,
                "fly_sized": bool(median_area and v["area"] and AREA[0] * median_area <= v["area"] <= AREA[1] * median_area),
                **kw}

    def cand(g, dist):
        fe, x, y, _ = last[g]
        return {"label": int(g), "px": round(float(dist), 1), "frame": int(fe), "x": round(float(x), 1), "y": round(float(y), 1)}

    def moved(g, f):
        v = frags[f]
        last[g] = (v["last"], v["end"][0], v["end"][1], host_of(v["last"], v["end"][0], v["end"][1], f))

    for f in sorted(f for f, v in frags.items() if v["first"] == c0):
        v = frags[f]
        label = known.get(f, v["lid"] or None)
        if label is None:
            out.append(entry(f, "seed"))
            continue
        if v["lid"]:
            lidmap[v["lid"]] = label
        out.append(entry(f, "seed", label))
        moved(label, f)

    starts = {}
    for f, v in frags.items():
        if v["first"] > c0:
            starts.setdefault(v["first"], []).append(f)
    for s in sorted(starts):
        group = sorted(starts[s])
        decided = {}
        for f in group:
            if f in known:
                decided[f] = entry(f, "known", known[f])
        todo = [f for f in group if f not in decided and f not in split]
        for f in group:
            if f in split and f not in decided:
                decided[f] = entry(f, "split")
        taken = {d["label"] for d in decided.values() if d["label"] is not None}
        free = [g for g, v in last.items() if v[0] < s and g not in taken]
        if todo and not free:
            for f in todo:
                decided[f] = entry(f, "nofree")
        elif todo:
            nb, nf = len(todo), len(free)
            C = np.full((nb, nf), BIG)
            for i, f in enumerate(todo):
                sx, sy = frags[f]["start"]
                for j, g in enumerate(free):
                    fe, x, y, h = last[g]
                    gap = s - fe
                    dist = float(np.hypot(sx - x, sy - y))
                    if h is not None:
                        hx, hy = where(h, s - 1)
                        dh = float(np.hypot(sx - hx, sy - hy))
                        if dh < dist:
                            dist, gap = dh, 1
                    if dist <= GATE0 + GATE_PER * gap:
                        C[i, j] = dist
            D = np.full((nb, nb), BIG)
            np.fill_diagonal(D, DUMMY)
            CC = np.hstack([C, D])
            ri, ci = linear_sum_assignment(CC)
            base = CC[ri, ci].sum()
            for i, j in zip(ri, ci):
                f = todo[i]
                order = sorted((C[i, k], free[k]) for k in range(nf) if C[i, k] < BIG)
                candidates = [cand(g, c) for c, g in order[:3]]
                said = lidmap.get(frags[f]["lid"], frags[f]["lid"]) if frags[f]["lid"] else None
                if said in last and said not in {c["label"] for c in candidates}:      # idtrackerai's fly, out of the gate
                    fe, x, y, _ = last[said]
                    sx, sy = frags[f]["start"]
                    candidates.append(cand(said, float(np.hypot(sx - x, sy - y))))
                if j >= nf:
                    decided[f] = entry(f, "nolink", candidates=candidates)
                    continue
                C2 = CC.copy()
                C2[i, j] = BIG
                r2, c2 = linear_sum_assignment(C2)
                margin = float(C2[r2, c2].sum() - base)
                g = free[j]
                lid = frags[f]["lid"]
                lid_label = lidmap.get(lid, lid) if lid else None    # a local identity no seed had: idtrackerai says that one
                if lid_label is None:
                    sure = margin >= M_NONE
                elif lid_label == g:
                    sure = margin >= M_AGREE
                else:
                    sure = False      # idtrackerai disagrees: never auto
                decided[f] = entry(f, "auto" if sure else "ask", g if sure else None, margin=min(margin, BIG),
                                   dist=float(CC[i, j]), candidates=candidates, proposed=int(g))
            # elimination: one fragment without fly, one free fly left
            nolink = [f for f in todo if decided[f]["kind"] == "nolink"]
            used = {d.get("proposed") for d in decided.values()} | taken
            left = [g for g in free if g not in used]
            if len(nolink) == 1 and len(left) == 1 and median_area:
                f, g = nolink[0], left[0]
                v = frags[f]
                fe, x, y, h = last[g]
                dist = float(np.hypot(v["start"][0] - x, v["start"][1] - y))
                if h is not None:
                    hx, hy = where(h, s - 1)
                    dist = min(dist, float(np.hypot(v["start"][0] - hx, v["start"][1] - hy)))
                lid_label = lidmap.get(v["lid"], v["lid"]) if v["lid"] else None
                if (lid_label is None or lid_label == g) and dist <= ELIM and v["n"] > TINY \
                        and v["area"] and AREA[0] * median_area <= v["area"] <= AREA[1] * median_area:
                    decided[f] = entry(f, "auto", g, dist=dist, elimination=True, candidates=[cand(g, dist)])
        for f in group:
            d = decided[f]
            out.append(d)
            # the fly it moves: the decision, else (asks not answered) what the integration will make of it
            g = d["label"] if d["kind"] in ("auto", "known") else d["guess"]
            if g is None:
                continue
            v = frags[f]
            if v["n"] > TINY or g not in last or last[g][0] < v["first"] - 47:
                moved(g, f)
    return out


def chunk_known(con, dbfile, chunk, chunksize, sidecar):
    """What the solver takes as given in a chunk: {fragment: label} of the boxes people saved, decisions and swap
    completions; the fragments split by NEW-FRAGMENT tags"""
    from idtrackerai_validator_server import box_annotations as ba
    labels, _ = ba.chunk_fragment_labels(con, dbfile, chunk, chunksize, sidecar)
    person, split = fragment_labels.person_labels(labels)
    known = {f: int(lab) for f, lab in person.items() if str(lab).isdigit()}
    for (_, f), v in fragment_labels.effective(con, chunk, kinds=("decision", "swap")).items():
        if f not in known and str(v["label"]).isdigit():
            known[f] = int(v["label"])
    return known, split, set(person)


def changes(decisions, person):
    """The auto decisions worth a fragment label: not on a fragment a person labelled, and other than idtrackerai's
    local identity (what the integration gives a fragment without label), of more than TINY frames (shorter ones: a few
    frames at most, and a fifth of the wrong ones in the replay of 2026-12-19)"""
    return [d for d in decisions if d["kind"] == "auto" and d["fragment"] not in person and d["label"] != d["lid"]
            and d["n"] > TINY]


def summary(decisions):
    kinds = {}
    for d in decisions:
        kinds[d["kind"]] = kinds.get(d["kind"], 0) + 1
    return kinds


# --- the last run of an experiment, and the Decisions queue ---------------------------------------------------

def cache_path(dbfile):
    return os.path.join(lab_paths.CONTINUITY_CACHE_DIR, to_flat(os.path.splitext(os.path.basename(dbfile))[0]) + ".solver.json")


def _db_stamp(dbfile):
    st = os.stat(dbfile)
    return [st.st_mtime_ns, st.st_size]


def read_cache(dbfile):
    """{"t", "setting", "batch", "chunks": {chunk: {"asks": [...], "counts": {...}}}, "skipped": {"chunk:fragment":
    {by, at}}, "db"}; the chunks (not the skipped) are dropped when the database was written since (new tracking)"""
    try:
        with open(cache_path(dbfile)) as handle:
            cache = json.load(handle)
    except (OSError, ValueError):
        return {"chunks": {}, "skipped": {}}
    if cache.get("db") != _db_stamp(dbfile):
        cache = {"chunks": {}, "skipped": cache.get("skipped") or {}}
    return cache


def write_cache(dbfile, cache):
    cache["db"] = _db_stamp(dbfile)
    path = cache_path(dbfile)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.{os.getpid()}.tmp"
    with open(tmp, "w") as handle:
        json.dump(cache, handle)
    os.replace(tmp, path)


ASK_KINDS = ("ask", "nolink")


def chunk_entry(decisions):
    """What the cache keeps of a chunk's decisions: the asks and the fragments without fly that a free fly could be
    (nolink with candidates), both of more than TINY frames (shorter ones change a name for at most TINY frames, which
    the integration's short gap filling covers) and fly-sized (AREA x the chunk's median area: two flies in one blob, or
    a speck, is not "which fly"), and the counts per kind"""
    asks = [d for d in decisions if d["n"] > TINY and d.get("fly_sized", True)
            and (d["kind"] == "ask" or (d["kind"] == "nolink" and d["candidates"]))]
    return {"asks": asks, "counts": summary(decisions), "t": time.time()}


def solver_desired(decisions, person):
    """{fragment: decision} the solver wants as fragment labels in a chunk (changes)"""
    return {d["fragment"]: d for d in changes(decisions, person)}


def label_decisions(chunk, decisions, person, current_solver):
    """fragment_labels decisions of a chunk: the solver's changes, and clears of its earlier labels it no longer wants.
    current_solver: {fragment: entry} of the chunk's effective solver labels"""
    want = solver_desired(decisions, person)
    out = []
    for f, d in want.items():
        why = "elimination" if d["elimination"] else f"motion, margin {d['margin']:.0f} px" if d["margin"] is not None else "motion"
        out.append({"chunk": chunk, "fragment": f, "first_frame": d["first"], "last_frame": d["last"], "label": str(d["label"]),
                    "margin": None if d["elimination"] else d["margin"], "reason": why})
    for f, v in current_solver.items():
        if f not in want:
            out.append({"chunk": chunk, "fragment": f, "first_frame": v["first_frame"], "last_frame": v["last_frame"],
                        "label": None, "reason": "no longer decided by motion"})
    return out
