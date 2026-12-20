import sys, time, os, pandas as pd, numpy as np, cProfile, pstats
from flyhostel.utils.utils import get_chunksize, get_number_of_animals
from flyhostel.data.human_validation.utils import load_tracking_data
from flyhostel.data.human_validation.qc import analyze_experiment_vectorized
exp, folder = sys.argv[1], sys.argv[2]; os.chdir(folder)
n=get_number_of_animals(exp); cs=get_chunksize(exp)
t=time.time(); f=pd.read_feather(exp+"_tracking_data.feather"); print("read_feather", round(time.time()-t,1), f.shape, flush=True)
t=time.time(); df=load_tracking_data(exp, folder, n_jobs=1, cache=True); print("load_tracking_data", round(time.time()-t,1), flush=True)
cProfile.run("analyze_experiment_vectorized(df, n, cs)", "/tmp/claude-1000/vec.prof")
pstats.Stats("/tmp/claude-1000/vec.prof").sort_stats("cumtime").print_stats(15)
