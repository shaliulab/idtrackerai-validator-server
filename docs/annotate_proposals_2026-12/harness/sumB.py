import glob, sys, pandas as pd
pd.set_option("display.width", 250)
rows = []
for p in glob.glob("../work/simB_*.parquet"):
    base = p.split("simB_")[1].split("_")[0]
    rows.append(pd.read_parquet(p).assign(base=base))
d = pd.concat(rows); d["is12"] = d.exp.str.contains("_12X_")
d["stretch_ok"] = d.resid == 0
g = d.groupby(["is12", "base", "rule"]).agg(stretches=("a", "size"), frames=("frames", "sum"), look=("look", "sum"), edits=("edits", "sum"),
    auto=("auto", "sum"), auto_ok=("auto_ok", "sum"), resid=("resid", "sum"), nrow=("nrow", "sum"), nrow_ok=("nrow_ok", "sum"), sok=("stretch_ok", "mean"))
g["look%"] = 100 * g.look / g.frames
g["auto_frame_prec%"] = 100 * g.auto_ok / g.auto
g["auto_id_prec%"] = 100 * g.nrow_ok / g.nrow
g["stretch_clean%"] = 100 * g.sok
g["work"] = g.look + g.edits
print(g[["stretches", "frames", "look", "look%", "edits", "resid", "auto_frame_prec%", "auto_id_prec%", "stretch_clean%"]].round(2).sort_values(["is12", "base", "look"]).to_string())
