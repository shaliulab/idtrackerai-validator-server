"""Stage timing of auto-annotate-qc (scene_qc.annotate_scene_quality), same calls. Scenes from the
machine-qc-index csv (nframes = last - first + 1, what the videos give), so no movies are needed.
Usage: profile_sceneqc.py EXPERIMENT FOLDER N_JOBS [N_SCENES]"""
import os, sys, time, json, glob, logging
import joblib, pandas as pd, numpy as np
from flyhostel.utils import get_chunksize, get_number_of_animals, get_id_prefix
from flyhostel.data.human_validation.utils import load_tracking_data
from flyhostel.data.human_validation import scene_qc as SQ
experiment, folder, n_jobs = sys.argv[1], sys.argv[2], int(sys.argv[3])
n_sample = int(sys.argv[4]) if len(sys.argv) > 4 else None
times = {}
def tick(name, t0):
    times[name] = round(time.time() - t0, 2); print(f"{name}: {times[name]} s", flush=True); return time.time()
os.chdir(folder); t = time.time()
n = get_number_of_animals(experiment); chunksize = get_chunksize(experiment)
td = load_tracking_data(experiment, folder=folder, n_jobs=1, cache=True); t = tick("load_feather+nan_frames", t)
td["id"] = get_id_prefix(experiment) + "|" + td["identity"].astype(str).str.zfill(2); t = tick("id_strings", t)
idx = pd.read_csv(os.path.join(folder, experiment + "_machine-qc-index-0.002-s.csv"))
kwargs = []
for _, row in idx.iterrows():
    s = int(row["frame_number"]); L = int(row["last_frame_number"]) - s + 1
    scene = td.loc[(td["frame_number"] >= s) & (td["frame_number"] <= s + L),
                   ["local_identity", "frame_number", "x", "y", "in_frame_index", "fragment"]]
    scene.columns = ["id", "frame_number", "centroid_x", "centroid_y", "in_frame_index", "fragment"]
    kwargs.append(dict(scene=scene, scene_start=s, number_of_animals=n, chunksize=chunksize))
t = tick(f"slice_per_scene({len(kwargs)})", t)
sel = kwargs if n_sample is None else kwargs[:: max(1, len(kwargs) // n_sample)][:n_sample]
t1 = time.time()
for k in sel[:20]:
    SQ.scene_qc(k["scene"].copy(), k["number_of_animals"], chunksize=k["chunksize"])
t = tick("scene_qc_serial_20", t1)
def batch(b):
    return pd.DataFrame([dict(SQ.scene_qc(**{kk: v for kk, v in k.items() if kk != "scene_start"}), scene_start=k["scene_start"]) for k in b])
bs = [sel[j:j + 50] for j in range(0, len(sel), 50)]
qc = pd.concat(joblib.Parallel(n_jobs=n_jobs)(joblib.delayed(batch)(b) for b in bs)); t = tick(f"scene_qc_parallel({len(sel)} scenes)", t)
times["n_scenes"] = len(kwargs); times["n_sample"] = len(sel)
json.dump(times, open(os.path.join(folder, "times_sceneqc.json"), "w"), indent=1)
