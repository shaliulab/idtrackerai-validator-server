"""Original scene_qc vs scene_qc_fast on the scenes of the machine-qc index (nframes = last - first + 1).
Usage: compare_sceneqc.py EXPERIMENT FOLDER N_JOBS [N_SAMPLE]"""
import os, sys, time, math, json
import joblib, pandas as pd, numpy as np
from flyhostel.utils import get_chunksize, get_number_of_animals, get_id_prefix
from flyhostel.data.human_validation.utils import load_tracking_data
from flyhostel.data.human_validation import scene_qc as SQ
exp, folder, n_jobs = sys.argv[1], sys.argv[2], int(sys.argv[3]); n_sample=int(sys.argv[4]) if len(sys.argv)>4 else None
os.chdir(folder); n=get_number_of_animals(exp); cs=get_chunksize(exp)
td=load_tracking_data(exp, folder=folder, n_jobs=1, cache=True)
fn=td["frame_number"].values; assert (np.diff(fn)>=0).all()
idx=pd.read_csv(os.path.join(folder, exp+"_machine-qc-index-0.002-s.csv"))
cols=["local_identity", "frame_number", "x","y", "in_frame_index", "fragment"]
scenes=[]
for _, r in idx.iterrows():
    s=int(r["frame_number"]); e=int(r["last_frame_number"]); L=e-max(s,0)+1
    a=np.searchsorted(fn, s, "left"); b=np.searchsorted(fn, s+L, "right")
    sc=td.iloc[a:b][cols].copy(); sc.columns=["id", "frame_number", "centroid_x", "centroid_y", "in_frame_index", "fragment"]
    scenes.append(sc)
if n_sample: scenes=scenes[::max(1,len(scenes)//n_sample)][:n_sample]
def run(fun, batch, **kw):
    return [fun(s.copy(), n, chunksize=cs, **kw) for s in batch]
batches=[scenes[i:i+50] for i in range(0, len(scenes), 50)]
out={}
for name, fun, kw in [("original", SQ.scene_qc, {}), ("fast_np", SQ.scene_qc_fast, {"xp": np}), ("fast_cp", SQ.scene_qc_fast, {"xp": SQ.cp})]:
    t=time.time(); res=sum(joblib.Parallel(n_jobs=n_jobs)(joblib.delayed(run)(fun, b, **kw) for b in batches), [])
    out[name]=res; print(name, len(res), "scenes", round(time.time()-t,1), "s", flush=True)
def same(a, b):
    if isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b): return True
    return a==b and type(a)==type(b) or (a==b and {type(a), type(b)} <= {int, float, bool, np.bool_, np.float64, np.int64})
for name in ["fast_np", "fast_cp"]:
    diffs={}
    for i, (a, b) in enumerate(zip(out["original"], out[name])):
        for k in a:
            if not same(a[k], b[k]):
                diffs.setdefault(k, []).append((i, a[k], b[k]))
    print(name, "differences:", {k: len(v) for k, v in diffs.items()}, {k: v[:3] for k, v in diffs.items()})
# what scene_qc.csv would hold
for name in ["original", "fast_np"]:
    pd.DataFrame(out[name]).to_csv(f"/tmp/claude-1000/sceneqc_{exp}_{name}.csv")
