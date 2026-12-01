import glob, sys, json, collections, numpy as np, pandas as pd
pd.set_option("display.width", 250)
rows = []
for p in glob.glob("../work/simB2_*.parquet"):
    base = p.split("simB2_")[1].split("_")[0]
    rows.append(pd.read_parquet(p).assign(base=base))
d = pd.concat(rows); d["is12"] = d.exp.str.contains("_12X_")
d["clean"] = d.resid == 0
def agg(g):
    k = collections.Counter()
    for s in g.kinds: k.update(json.loads(s))
    gaps = [x for s in g.gaps for x in json.loads(s)]
    return pd.Series(dict(stretches=len(g), frames=g.frames.sum(), look=g.look.sum(), look_pct=100 * g.look.sum() / g.frames.sum(),
        edits=g.edits.sum(), work=g.look.sum() + g.edits.sum(), resid=g.resid.sum(), resid_per100auto=100 * g.resid.sum() / max(1, g.auto.sum()),
        auto_frame_prec=100 * g.auto_ok.sum() / max(1, g.auto.sum()), auto_id_prec=100 * g.nrow_ok.sum() / max(1, g.nrow.sum()),
        stretch_clean=100 * g.clean.mean(), median_jump=np.median(gaps) if gaps else np.nan,
        r_id=k["wrong_label"] + k["unlabelled"] + k["extra_label"], r_ghost=k["missing_fly"] + k["ghost_misplaced"] + k["extra_ghost"]))
by = sys.argv[1:] or ["is12", "base", "rule"]
print(d.groupby(by).apply(agg).round(2).to_string())
