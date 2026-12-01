"""B: jump between flagged frames. Per fully saved stretch, simulated session: the proposal runs from the anchor
before the stretch; a flagged frame is looked at (its errors are edits, the run restarts from the person's frame), an
unflagged frame is accepted as proposed (its errors stay: residual). Features of every frame are logged."""
import json, sys, time
import numpy as np, pandas as pd
from evallib import Exp, S, C
import methods as M
import ev2

FEATS = ["relabel", "min_margin", "min_margin_noid", "min_pair", "reappeared", "new", "unlabelled", "notch_row",
         "merged", "split", "ghost_new", "ghosts_away", "max_unseen", "frag_change", "nrows_change", "max_jump"]


def make_cls(base):
    class Flag(base):
        def step(self, fn, rows_):
            full = self.exp.full(fn)
            rows = [(r[2], r[3], int(r[7]), int(r[4]), r[5]) for r in full]
            before = {lab: list(v) for lab, v in self.last.items()}
            prev_frag = dict(self.frag)
            res = C.RunV2.step(self, fn, rows)
            if hasattr(self, "split"):
                res = self.split(fn, rows, res, before)
            else:
                res["splits"] = {}
            # features
            F = dict.fromkeys(FEATS, 0.0)
            P = np.array([(r[0], r[1]) for r in rows], float).reshape(-1, 2)
            L = [lab for lab in before]
            Q = np.array([before[lab][:2] for lab in L], float).reshape(-1, 2)
            F["min_margin"] = F["min_margin_noid"] = 999.0
            if len(P) and len(Q) >= 2:
                D = np.hypot(P[:, None, 0] - Q[None, :, 0], P[:, None, 1] - Q[None, :, 1])
                Ds = np.sort(D, axis=1)
                marg = Ds[:, 1] - Ds[:, 0]
                near = Ds[:, 0] < self.GATE
                if near.any():
                    F["min_margin"] = float(marg[near].min())
                noid = np.array([r[2] == 0 for r in rows]) & near
                if noid.any():
                    F["min_margin_noid"] = float(marg[noid].min())
            pos = [(r[0], r[1]) for r, (lab, _, _) in zip(rows, res["rows"]) if lab is not None]
            pos += [(x, y) for _, x, y, _ in res["ghosts"]]
            for h in res["splits"].values():
                pos += [(x, y) for _, x, y in h]
            if len(pos) >= 2:
                A = np.array(pos)
                d = np.hypot(A[:, None, 0] - A[None, :, 0], A[:, None, 1] - A[None, :, 1]); np.fill_diagonal(d, 1e9)
                F["min_pair"] = float(d.min())
            else:
                F["min_pair"] = 999.0
            for i, (lab, note, conf) in enumerate(res["rows"]):
                lid = rows[i][2]
                if lab is None:
                    F["unlabelled"] += 1; continue
                if lid and lid != lab:
                    F["relabel"] += 1
                if "reappeared" in note: F["reappeared"] += 1
                if note.startswith("no fly of the anchor"): F["new"] += 1
                if note.startswith("at a notch"): F["notch_row"] += 1
                b = before.get(lab)
                if b is not None:
                    F["max_jump"] = max(F["max_jump"], float(np.hypot(rows[i][0] - b[0], rows[i][1] - b[1])))
                    if b[3] and prev_frag.get(lab) is not None and rows[i][3] >= 0 and prev_frag.get(lab) != rows[i][3]:
                        F["frag_change"] += 1
            if self.med is None and len(rows) >= 3:
                pass
            areas = np.array([r[4] for r in rows], float)
            med = getattr(self, "med", None) or (float(np.median(areas)) if len(areas) else None)
            if med:
                F["merged"] = float((areas >= 1.6 * med).sum())
            F["split"] = float(len(res["splits"]))
            for lab, x, y, seen in res["ghosts"]:
                if before.get(lab) and before[lab][3]:
                    F["ghost_new"] += 1
                if not C._near_notch(self.notches, x, y):
                    F["ghosts_away"] += 1
                if seen is not None:
                    F["max_unseen"] = max(F["max_unseen"], fn - seen)
            for lab, _, _ in [h[1] for h in res["splits"].values()]:
                if before.get(lab) and before[lab][3]:
                    F["ghost_new"] += 1
            F["nrows_change"] = float(self._nrows is not None and self._nrows != len(rows))
            self._nrows = len(rows)
            res["feat"] = F
            return res
    Flag.med = None
    Flag._nrows = None
    return Flag


# rule: list of (feature, op, threshold); flagged if any holds
def flagged(F, rule):
    for feat, op, t in rule:
        v = F[feat]
        if (op == ">" and v > t) or (op == "<" and v < t):
            return True
    return False


def row_counts(gt, res):
    """(labelled rows proposed, of them right) of a frame; splits: both halves count, right if position ok"""
    e = ev2.score2(gt, res)
    bad_rows = {j for k, j in e if k in ("wrong_label", "extra_label")}
    n = sum(1 for lab, _, _ in res["rows"] if lab is not None)
    return n, n - len(bad_rows & {j for j, (lab, _, _) in enumerate(res["rows"]) if lab is not None}), e


def simulate(exp, cls, rules, first_look=True):
    out = []
    for a, b, members in ev2.full_stretches(exp):
        for rname, rule in rules.items():
            run, _ = M.make_run(exp, a, a, run_cls=cls)
            if run is None:
                continue
            run.extend(a - 1, exp.chunk_rows(a // exp.cs))
            look = edits = resid = auto = auto_ok = nrow = nrow_ok = nfr = 0
            for f in range(a, b + 1):
                r = exp.rows(f)
                if r is None:
                    continue
                nfr += 1
                res = run.step(f, r)
                g = exp.gt(f)
                n, nok, e = row_counts(g, res)
                if (first_look and f == a) or flagged(res["feat"], rule):
                    look += 1
                    if e:
                        edits += len(e)
                        run = ev2.gt_run(exp, f, cls)
                else:
                    auto += 1; auto_ok += not e; resid += len(e); nrow += n; nrow_ok += nok
            out.append(dict(exp=exp.flat, a=a, rule=rname, frames=nfr, look=look, edits=edits, auto=auto, auto_ok=auto_ok,
                            resid=resid, nrow=nrow, nrow_ok=nrow_ok))
    return out


def log_features(exp, cls):
    """step protocol features + errors (for learned flags / threshold curves)"""
    recs = []
    for f in exp.saved:
        if exp.rows(f) is None:
            continue
        run, _ = M.make_run(exp, f, f, run_cls=cls)
        if run is None:
            continue
        run.extend(f, exp.chunk_rows(f // exp.cs))
        res = run.results[f]
        e = ev2.score2(exp.gt(f), res)
        recs.append(dict(exp=exp.flat, f=f, n_err=len(e), dist=f - run.anchor, **res["feat"]))
    return recs


RULES = {
    "none": [],
    "all": [("min_pair", "<", 1e9)],
    "notes": [("relabel", ">", 0), ("reappeared", ">", 0), ("new", ">", 0), ("unlabelled", ">", 0), ("split", ">", 0),
              ("ghost_new", ">", 0), ("min_margin", "<", C.AMBIGUOUS_PX)],
    "structural": [("frag_change", ">", 0), ("nrows_change", ">", 0), ("ghost_new", ">", 0), ("reappeared", ">", 0),
                   ("new", ">", 0), ("unlabelled", ">", 0)],
}
for m in (10, 20, 30):
    RULES[f"struct+margin{m}"] = RULES["structural"] + [("min_margin_noid", "<", m)]
    RULES[f"struct+margin{m}+relabel"] = RULES["structural"] + [("min_margin_noid", "<", m), ("relabel", ">", 0)]
for p in (40, 60):
    RULES[f"struct+pair{p}"] = RULES["structural"] + [("min_pair", "<", p)]
RULES["struct+margin20+jump40"] = RULES["struct+margin20"] + [("max_jump", ">", 40)]
RULES["struct+margin20+split"] = RULES["struct+margin20"] + [("split", ">", 0)]
RULES["notes+struct"] = RULES["notes"] + RULES["structural"]

if __name__ == "__main__":
    flat, base = sys.argv[1], sys.argv[2]
    exp = Exp(flat)
    cls = make_cls(ev2.V2 if base == "v2" else ev2.variant("split"))
    cls.exp = exp
    t = time.time()
    pd.DataFrame(log_features(exp, cls)).to_parquet(f"{S}/work/featB_{base}_{flat}.parquet")
    pd.DataFrame(simulate(exp, cls, RULES)).to_parquet(f"{S}/work/simB_{base}_{flat}.parquet")
    print(flat, base, f"{time.time() - t:.0f}s", flush=True)
