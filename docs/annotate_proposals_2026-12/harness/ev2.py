"""Evaluation v2 (2026-12 study): RunV2 + split of merged blobs (A) and uncertainty flags (B).
Scoring generalises evallib.score to split rows: a split row proposes two flies (label, x, y); the row is right when
the person's label of the row is one of them (or the person left it unlabelled), the other half must match a box the
person drew where nothing was detected (as ghosts)."""
import json, sys, time
import numpy as np, pandas as pd
from evallib import Exp, S, C, GHOST_OK_PX
import methods as M


def score2(gt, res):
    g_rows, g_ghosts, _ = gt
    splits = res.get("splits", {})
    rows = [lab for lab, _, _ in res["rows"]]
    ghosts = [(lab, x, y) for lab, x, y, _ in res["ghosts"]]
    errs = []
    for j, g in enumerate(g_rows):
        if j in splits:
            labs = [s[0] for s in splits[j]]
            if g is not None and g not in labs:
                errs.append(("wrong_label", j))
            for lab, x, y in splits[j]:
                if lab != g:
                    ghosts.append((lab, x, y))
            continue
        p = rows[j]
        if g is None:
            if p is not None:
                errs.append(("extra_label", j))
        elif p is None:
            errs.append(("unlabelled", j))
        elif p != g:
            errs.append(("wrong_label", j))
    pg = {lab: (x, y) for lab, x, y in ghosts}
    gl = set()
    for lab, cx, cy, w, h in g_ghosts:
        gl.add(lab)
        if lab in pg and np.hypot(pg[lab][0] - cx, pg[lab][1] - cy) <= max(GHOST_OK_PX, 0.5 * max(w, h)):
            continue
        errs.append(("missing_fly" if lab not in pg else "ghost_misplaced", lab))
    for lab in pg:
        if lab not in gl:
            errs.append(("extra_ghost", lab))
    return errs


class V2(C.RunV2):
    """the repo's RunV2 on the harness' rows (with fragments and areas)"""
    exp = None

    def step(self, fn, rows):
        full = self.exp.full(fn)
        return C.RunV2.step(self, fn, [(r[2], r[3], int(r[7]), int(r[4]), r[5]) for r in full])


class Split(C.RunV2):
    """RunV2 + merged blobs split in two (geometric: along the line from the blob centroid to the lost fly's last
    position)."""
    exp = None
    MERGE_RATIO = 1.6     # blob area / median area of the frame
    NEAR_PX = 80          # the lost fly's last position at most this far from the blob centroid
    HALF_K = 0.67         # half separation = HALF_K * sqrt(median area)
    MOVE = True           # the lost fly's position follows its half
    MOVE_A = False        # the matched fly's position = its half (else the centroid, as v2)
    MAX_UNSEEN = None     # frames: a fly lost longer is not split in

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.med = None

    def step(self, fn, rows):
        full = self.exp.full(fn)
        rows = [(r[2], r[3], int(r[7]), int(r[4]), r[5]) for r in full]
        before = {lab: list(v) for lab, v in self.last.items()}
        res = C.RunV2.step(self, fn, rows)
        return self.split(fn, rows, res, before)

    def split(self, fn, rows, res, before):
        areas = np.array([r[4] for r in rows], float)
        if len(areas) >= 3:
            self.med = float(np.median(areas))
        res["splits"] = {}
        if self.med is None or not res["ghosts"]:
            return res
        half = self.HALF_K * np.sqrt(self.med)
        ghosts = list(res["ghosts"])
        used = set()
        cands = []
        for i, r in enumerate(rows):
            lab_a = res["rows"][i][0]
            if lab_a is None or r[4] < self.MERGE_RATIO * self.med:
                continue
            for k, (lab_b, x, y, seen) in enumerate(ghosts):
                if self.MAX_UNSEEN is not None and seen is not None and fn - seen > self.MAX_UNSEEN:
                    continue
                d = np.hypot(x - r[0], y - r[1])
                if d <= self.NEAR_PX:
                    cands.append((d, i, k))
        cands.sort()
        for d, i, k in cands:
            if i in res["splits"] or k in used:
                continue
            used.add(k)
            r = rows[i]
            lab_a = res["rows"][i][0]
            lab_b, gx, gy, seen = ghosts[k]
            u = np.array([gx - r[0], gy - r[1]])
            if np.hypot(*u) < 3:
                pa = before.get(lab_a)
                u = np.array([r[0] - pa[0], r[1] - pa[1]]) * -1 if pa else np.array([1.0, 0.0])
                if np.hypot(*u) < 1e-6:
                    u = np.array([1.0, 0.0])
            u = u / np.hypot(*u)
            xb, yb = r[0] + half * u[0], r[1] + half * u[1]
            xa, ya = r[0] - half * u[0], r[1] - half * u[1]
            res["splits"][i] = [(lab_a, xa, ya), (lab_b, xb, yb)]
            if self.MOVE:
                self.last[lab_b] = [xb, yb, self.last[lab_b][2], False]
            if self.MOVE_A:
                self.last[lab_a][0], self.last[lab_a][1] = xa, ya
        res["ghosts"] = [g for k, g in enumerate(ghosts) if k not in used]
        res["rows"] = [(lab, (note + "; merged with fly %d" % res["splits"][i][1][0]) if i in res["splits"] else note,
                        "medium" if i in res["splits"] else conf) for i, (lab, note, conf) in enumerate(res["rows"])]
        return res


def variant(name, base=Split, **kw):
    return type(name, (base,), kw)


def gt_run(exp, fn, cls):
    run = cls(exp.dbfile, fn, "saved", C._box_positions(exp.boxes[fn], exp.rows(fn) or []), exp.notches, exp.n)
    M.set_frags(run, exp, fn, exp.gt(fn)[0])
    return run


def full_stretches(exp):
    sv = np.array(exp.saved)
    for a, b, members in exp.stretches:
        k = np.searchsorted(sv, b + 1) - np.searchsorted(sv, a)
        if k == b - a + 1 and a // exp.cs == b // exp.cs:
            yield a, b, members


def evaluate(flat, name, cls, keep=None):
    """step + cold (fix each wrong frame, restart from it). Returns summary and per-frame records."""
    exp = Exp(flat)
    cls.exp = exp
    recs = []
    for f in exp.saved:
        if exp.rows(f) is None:
            continue
        run, kind = M.make_run(exp, f, f, run_cls=cls)
        if run is None:
            pr, _ = M.tracking_pred(exp, f)
            res = {"rows": [(p, "", None) for p in pr], "ghosts": [], "flags": []}
        else:
            run.extend(f, exp.chunk_rows(f // exp.cs))
            res = run.results[f]
        e = score2(exp.gt(f), res)
        recs.append(dict(proto="step", f=f, errs=json.dumps(e), n_err=len(e), n_split=len(res.get("splits", {}))))
    sims = []
    for a, b, members in full_stretches(exp):
        run, _ = M.make_run(exp, a, a, run_cls=cls)
        if run is not None:
            run.extend(a - 1, exp.chunk_rows(a // exp.cs))
        edits, ok = 0, True
        for f in range(a, b + 1):
            r = exp.rows(f)
            if r is None:
                continue
            if run is None:
                pr, _ = M.tracking_pred(exp, f)
                res = {"rows": [(p, "", None) for p in pr], "ghosts": [], "flags": []}
            else:
                res = run.step(f, r)
            e = score2(exp.gt(f), res)
            recs.append(dict(proto="cold", f=f, a=a, errs=json.dumps(e), n_err=len(e), n_split=len(res.get("splits", {}))))
            if e:
                edits += len(e); ok = False; run = gt_run(exp, f, cls)
        sims.append((edits, ok))
    st = np.array([r["n_err"] for r in recs if r["proto"] == "step"])
    out = dict(exp=flat, variant=name, frames=len(st), step_ok=100 * (st == 0).mean(), step_edits=int(st.sum()),
               stretches=len(sims), cold_allok=100 * np.mean([o for _, o in sims]), cold_edits=int(sum(e for e, _ in sims)))
    kinds = {}
    for r in recs:
        for k, _ in json.loads(r["errs"]):
            kinds[r["proto"] + ":" + k] = kinds.get(r["proto"] + ":" + k, 0) + 1
    out.update(kinds)
    out["splits_step"] = int(sum(r["n_split"] for r in recs if r["proto"] == "step"))
    if keep:
        pd.DataFrame(recs).assign(exp=flat, variant=name).to_parquet(f"{S}/work/recs_{name}_{flat}.parquet")
    return out


if __name__ == "__main__":
    flat, spec = sys.argv[1], json.loads(sys.argv[2])
    name = spec.pop("name")
    keep = spec.pop("keep", False)
    cls = V2 if name == "v2" else variant(name, **spec)
    t = time.time()
    r = evaluate(flat, name, cls, keep)
    with open(f"{S}/work/ev2.jsonl", "a") as h:
        h.write(json.dumps(r, default=float) + "\n")
    print(name, flat, f"{time.time() - t:.0f}s", flush=True)
