"""The repo's RunV2(split=True) and its `uncertain` reasons replayed with the harness: must reproduce ev2 'split'
and evB 'split / struct+margin20'."""
import sys, json, numpy as np, pandas as pd
from evallib import Exp, S, C
import methods as M, ev2, evB

class RepoSplit(C.RunV2):
    exp = None
    def __init__(self, *a, **k):
        super().__init__(*a, split=True, **k)
    def step(self, fn, rows_):
        full = self.exp.full(fn)
        res = C.RunV2.step(self, fn, [(r[2], r[3], int(r[7]), int(r[4]), r[5]) for r in full])
        res = dict(res); res["splits"] = dict(res["splits"]); res["feat"] = {"u": float(bool(res["uncertain"]))}
        return res

flat = sys.argv[1]
r = ev2.evaluate(flat, "repo_split", RepoSplit)
exp = Exp(flat); RepoSplit.exp = exp
sim = pd.DataFrame(evB.simulate(exp, RepoSplit, {"repo_uncertain": [("u", ">", 0)]}))
r.update(sim_look=int(sim.look.sum()), sim_edits=int(sim.edits.sum()), sim_resid=int(sim.resid.sum()))
open(f"{S}/work/repo_check.jsonl", "a").write(json.dumps(r, default=float) + "\n"); print(r)
