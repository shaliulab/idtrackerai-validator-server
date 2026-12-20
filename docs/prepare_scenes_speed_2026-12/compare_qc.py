import sys, time, os, pandas as pd, numpy as np
from flyhostel.utils.utils import get_first_frame, get_last_frame, get_dbfile, get_basedir, get_chunksize, get_number_of_animals
from flyhostel.data.human_validation.utils import load_tracking_data
from flyhostel.data.human_validation.qc import analyze_experiment, analyze_experiment_vectorized
exp, folder = sys.argv[1], sys.argv[2]; os.chdir(folder)
n=get_number_of_animals(exp); cs=get_chunksize(exp)
t=time.time(); df=load_tracking_data(exp, folder, n_jobs=1, cache=True); print("load", round(time.time()-t,1), "chunksize", repr(cs), flush=True)
df["t_round"]=df["t"].copy()
t=time.time(); new=analyze_experiment_vectorized(df.copy(), n, cs); print("vectorized", round(time.time()-t,2), flush=True)
t=time.time(); old=analyze_experiment(df.copy(), number_of_animals=n, chunksize=cs, n_jobs=10); print("original", round(time.time()-t,1), flush=True)
old=old.reset_index(drop=True)
print(old.dtypes.to_dict()); print(new.dtypes.to_dict())
pd.testing.assert_frame_equal(old, new, check_dtype=False)
print("IDENTICAL rows", len(old), "qc fail", int((~old.qc).sum()), {c: int(old[c].sum()) for c in old.columns if c!="frame_number"})
