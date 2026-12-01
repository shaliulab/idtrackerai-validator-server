"""evB with residual error kinds and the repo's own flags (uncertain), for a few rules."""
import sys, json, time, collections
import numpy as np, pandas as pd
from evallib import Exp, S, C
import methods as M, ev2, evB

RULES = {k: evB.RULES[k] for k in ("none", "all", "structural", "struct+margin20", "struct+margin20+split", "struct+pair40", "struct+pair60")}


def simulate(exp, cls, rules):
    out = []
    for a, b, members in ev2.full_stretches(exp):
        for rname, rule in rules.items():
            run, _ = M.make_run(exp, a, a, run_cls=cls)
            if run is None:
                continue
            run.extend(a - 1, exp.chunk_rows(a // exp.cs))
            kinds = collections.Counter(); look = edits = auto = auto_ok = nrow = nrow_ok = nfr = 0
            looked = []
            for f in range(a, b + 1):
                r = exp.rows(f)
                if r is None:
                    continue
                nfr += 1
                res = run.step(f, r)
                n, nok, e = evB.row_counts(exp.gt(f), res)
                if f == a or evB.flagged(res["feat"], rule):
                    look += 1; looked.append(f)
                    if e:
                        edits += len(e); run = ev2.gt_run(exp, f, cls)
                else:
                    auto += 1; auto_ok += not e; nrow += n; nrow_ok += nok
                    kinds.update(k for k, _ in e)
            out.append(dict(exp=exp.flat, a=a, b=b, rule=rname, frames=nfr, look=look, edits=edits, auto=auto, auto_ok=auto_ok,
                            resid=sum(kinds.values()), nrow=nrow, nrow_ok=nrow_ok, kinds=json.dumps(kinds),
                            gaps=json.dumps(np.diff(looked).tolist())))
    return out


if __name__ == "__main__":
    flat, base = sys.argv[1], sys.argv[2]
    exp = Exp(flat)
    cls = evB.make_cls(ev2.V2 if base == "v2" else ev2.variant("split"))
    cls.exp = exp
    t = time.time()
    pd.DataFrame(simulate(exp, cls, RULES)).to_parquet(f"{S}/work/simB2_{base}_{flat}.parquet")
    print(flat, base, f"{time.time() - t:.0f}s", flush=True)
