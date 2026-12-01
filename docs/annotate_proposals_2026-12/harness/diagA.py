"""v2 step protocol: every ghost-related error with geometry."""
import sys, json, numpy as np, pandas as pd
from evallib import Exp, score, S
import methods as M
from repo_v2_eval import RV2
flat = sys.argv[1]
exp = Exp(flat); out = []
for f in exp.saved:
    if exp.rows(f) is None: continue
    run, kind = M.make_run(exp, f, f, run_cls=RV2)
    if run is None: continue
    run.extend(f, exp.chunk_rows(f // exp.cs)); res = run.results[f]
    pr, pg = M.result_to_pred(res); g = exp.gt(f)
    errs = score(g, pr, pg)
    full = exp.full(f); areas = full[:, 5]; med = np.median(areas)
    gg = {lab: (cx, cy, w, h) for lab, cx, cy, w, h in g[1]}
    pgd = {lab: (x, y, seen) for lab, x, y, seen in res["ghosts"]}
    for k, lab in errs:
        if k not in ("missing_fly", "ghost_misplaced", "extra_ghost"): continue
        if k == "extra_ghost":
            x, y, seen = pgd[lab]; ref = (x, y)
        else:
            ref = gg[lab][:2]
        d = np.hypot(full[:, 2] - ref[0], full[:, 3] - ref[1]); j = int(d.argmin())
        rec = dict(exp=flat, f=f, kind=k, lab=lab, near_d=float(d[j]), near_area_rel=float(areas[j] / med), near_lab_gt=g[0][j],
                   near_lab_pred=pr[j], n_rows=len(full), n_gt_ghosts=len(g[1]))
        if k != "missing_fly" or lab in pgd:
            if lab in pgd:
                x, y, seen = pgd[lab]; rec.update(pred_x=x, pred_y=y, unseen=f - seen if seen is not None else None)
        if k != "extra_ghost":
            rec.update(gx=ref[0], gy=ref[1], gw=gg[lab][2], gh=gg[lab][3])
            if lab in pgd: rec["pred_d"] = float(np.hypot(pgd[lab][0] - ref[0], pgd[lab][1] - ref[1]))
            # where was the fly last in the run? label's pred row?
            if lab in pr:
                jj = pr.index(lab); rec["pred_row_d"] = float(np.hypot(full[jj, 2] - ref[0], full[jj, 3] - ref[1]))
        out.append(rec)
pd.DataFrame(out).to_parquet(f"{S}/work/diagA_{flat}.parquet"); print(flat, len(out))
