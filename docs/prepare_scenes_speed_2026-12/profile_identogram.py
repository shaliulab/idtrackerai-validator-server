"""Stage-by-stage timing of make-identogram (flyhostel.data.human_validation.main.annotate_for_validation),
same calls, same order. Usage: profile_identogram.py EXPERIMENT FOLDER N_JOBS [N_VIDEOS] [--cache]"""
import os, sys, time, sqlite3, json, logging
import joblib, pandas as pd, numpy as np
from flyhostel.utils.utils import (get_framerate, get_basedir, get_first_frame, get_last_frame,
                                   get_number_of_animals, get_dbfile, get_chunksize)
from flyhostel.data.human_validation import utils as U
from flyhostel.data.human_validation.qc import analyze_experiment, generate_consecutive_windows
from flyhostel.data.human_validation.video import generate_validation_video
from flyhostel.data.human_validation.set_0_identity import set_0_identity_to_negative
from flyhostel.data.pose.ethogram.utils import annotate_bouts, annotate_bout_duration

experiment, folder, n_jobs = sys.argv[1], sys.argv[2], int(sys.argv[3])
n_videos = int(sys.argv[4]) if len(sys.argv) > 4 and not sys.argv[4].startswith("--") else None
cache = "--cache" in sys.argv
times = {}
def tick(name, t0):
    times[name] = round(time.time() - t0, 2); print(f"{name}: {times[name]} s", flush=True); return time.time()

os.makedirs(os.path.join(folder, "logs"), exist_ok=True); os.chdir(folder)
t = time.time()
basedir = get_basedir(experiment); n = get_number_of_animals(experiment); dbfile = get_dbfile(basedir)
chunksize = get_chunksize(experiment); framerate = get_framerate(experiment)
fmin = get_first_frame(dbfile); fmax = get_last_frame(dbfile)
t = tick("metadata", t)
feather = os.path.join(folder, experiment + "_tracking_data.feather")
if cache and os.path.exists(feather):
    df = pd.read_feather(feather); df = df.loc[(df.frame_number >= fmin) & (df.frame_number < fmax)]
    t = tick("read_feather", t)
else:
    with sqlite3.connect(dbfile) as conn:
        identity = U.load_identity(conn, fmin, fmax); t = tick("sql_IDENTITY", t)
        roi0 = U.load_roi0(conn, U.TRACKING_FIELDS, fmin, fmax); t = tick("sql_ROI_0", t)
        si = U.load_store_index(conn, fmin, fmax); t = tick("sql_STORE_INDEX", t)
    si["t"] = si["frame_time"] / 1000
    df = identity.merge(roi0, on=["frame_number", "in_frame_index"]).sort_values(["frame_number", "fragment"])
    df["chunk"] = df["frame_number"] // chunksize; df["frame_idx"] = df["frame_number"] % chunksize
    df = df.merge(si[["frame_number", "t"]], on=["frame_number"]); t = tick("merge", t)
    print("rows", len(df), "frames with lid 0:", df.loc[df.local_identity == 0, "frame_number"].nunique())
    df = set_0_identity_to_negative(df.copy(), field=U.FIELD, n_jobs=n_jobs); t = tick("set_0_identity_to_negative", t)
    df.reset_index(drop=True).to_feather(feather); t = tick("write_feather", t)
df = U.annotate_nan_frames(df, fmin, fmax, chunksize); t = tick("annotate_nan_frames", t)
df["t_round"] = df["t"].copy()
print("rows", len(df))
d2 = df.copy(); d2.sort_values(["chunk", "frame_number"], inplace=True); t = tick("qc_copy_sort", t)
w = generate_consecutive_windows(d2); t = tick("qc_generate_windows", t); del w, d2
qc = analyze_experiment(df.copy(), number_of_animals=n, chunksize=chunksize, n_jobs=n_jobs); t = tick("qc_total(incl windows)", t)
qc["chunk"] = qc["frame_number"] // chunksize
rle = annotate_bout_duration(annotate_bouts(qc.copy(), variable="qc"), fps=framerate).query("bout_in==1")\
    .rename({"bout_out": "length", "qc": "status"}, axis=1)
fail = rle.loc[rle["status"] == False].copy(); fail["last_frame_number"] = fail["frame_number"] + fail["length"] + 2
fail["frame_number"] -= 2; fail.to_csv(os.path.join(folder, experiment + "_machine-qc-index-0.002-s.csv"))
t = tick("bouts+csv", t)
print("scenes", len(fail))
data = []
for i, r in fail.iterrows():
    td = df.loc[(df["frame_number"] >= r["frame_number"]) & (df["frame_number"] <= r["last_frame_number"])]
    data.append({"qc_result": r, "tracking_data": td})
t = tick("slice_per_scene", t)
movies = os.path.join(folder, "movies"); os.makedirs(movies, exist_ok=True)
sel = data if n_videos is None else data[:: max(1, len(data) // n_videos)][:n_videos]
nfr = sum(int(d["qc_result"]["last_frame_number"] - d["qc_result"]["frame_number"] + 1) for d in sel)
kw = dict(chunksize=chunksize, framerate=framerate, number_of_animals=n)
joblib.Parallel(n_jobs=n_jobs)(joblib.delayed(generate_validation_video)(experiment, **d, output_folder=movies,
                format=".mp4", field=U.FIELD, **kw) for d in sel)
t = tick(f"videos({len(sel)} of {len(data)} scenes, {nfr} frames)", t)
times["n_scenes"] = len(data); times["n_videos"] = len(sel); times["video_frames"] = nfr
times["all_scene_frames"] = int(sum(d["qc_result"]["last_frame_number"] - d["qc_result"]["frame_number"] + 1 for d in data))
json.dump(times, open(os.path.join(folder, "times_identogram.json"), "w"), indent=1)
