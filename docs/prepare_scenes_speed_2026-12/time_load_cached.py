import sys, time, os, pandas as pd, numpy as np, cProfile, pstats
from flyhostel.data.human_validation.utils import load_tracking_data
exp, folder = sys.argv[1], sys.argv[2]; os.chdir(folder)
cProfile.run("df=load_tracking_data(exp, folder, n_jobs=1, cache=True)", "/tmp/claude-1000/load.prof")
pstats.Stats("/tmp/claude-1000/load.prof").sort_stats("tottime").print_stats(12)
