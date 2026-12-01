import pandas as pd, sys
v = pd.read_json("ev2.jsonl", lines=True).fillna(0)
v["is12"] = v.exp.str.contains("_12X_")
v["allok_n"] = v.cold_allok * v.stretches / 100; v["stepok_n"] = v.step_ok * v.frames / 100
cols = [c for c in v.columns if ":" in c]
g = v.groupby(["is12", "variant"])[["frames", "step_edits", "cold_edits", "stretches", "allok_n", "stepok_n", "splits_step"] + cols].sum()
g["step_ok%"] = g.stepok_n / g.frames * 100; g["cold_ok%"] = g.allok_n / g.stretches * 100
pd.set_option("display.width", 250)
show = ["step_ok%", "step_edits", "cold_ok%", "cold_edits", "splits_step"] + [c for c in cols if c.startswith(sys.argv[1] if len(sys.argv) > 1 else "step")]
print(g[show].round(1).to_string())
