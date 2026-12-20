import sys, time, os, sqlite3, pandas as pd, numpy as np
from flyhostel.utils.utils import get_first_frame, get_last_frame, get_dbfile, get_basedir, get_chunksize
from flyhostel.data.human_validation import utils as U
from flyhostel.data.human_validation.set_0_identity import set_0_identity_to_negative, set_0_identity_to_negative_vectorized
exp, folder = sys.argv[1], sys.argv[2]; os.makedirs(os.path.join(folder,"logs"), exist_ok=True); os.chdir(folder)
dbfile=get_dbfile(get_basedir(exp)); fmin=get_first_frame(dbfile); fmax=get_last_frame(dbfile); cs=get_chunksize(dbfile=dbfile)
with sqlite3.connect(dbfile) as conn:
    t=time.time(); identity=U.load_identity(conn, fmin, fmax); roi0=U.load_roi0(conn, U.TRACKING_FIELDS, fmin, fmax); si=U.load_store_index(conn, fmin, fmax); print("sql", round(time.time()-t,1), flush=True)
si["t"]=si["frame_time"]/1000
t=time.time()
old=identity.merge(roi0, on=["frame_number","in_frame_index"]).sort_values(["frame_number","fragment"])
old["chunk"]=old["frame_number"]//cs; old["frame_idx"]=old["frame_number"]%cs
old=old.merge(si[["frame_number","t"]], on=["frame_number"]); print("merge original", round(time.time()-t,1), flush=True)
t=time.time()
aligned = len(identity)==len(roi0) and np.array_equal(identity["frame_number"].values, roi0["frame_number"].values) and np.array_equal(identity["in_frame_index"].values, roi0["in_frame_index"].values)
assert aligned
new=pd.concat([identity, roi0.drop(columns=["frame_number","in_frame_index"])], axis=1).sort_values(["frame_number","fragment"])
new["chunk"]=new["frame_number"]//cs; new["frame_idx"]=new["frame_number"]%cs
tt=si.set_index("frame_number")["t"]
pos=np.searchsorted(si["frame_number"].values, new["frame_number"].values)
assert si["frame_number"].is_monotonic_increasing and si["frame_number"].is_unique
keep=(pos < len(si)) & (si["frame_number"].values[np.minimum(pos, len(si)-1)]==new["frame_number"].values)
new=new.loc[keep].copy(); new["t"]=si["t"].values[pos[keep]]; new=new.reset_index(drop=True)
print("merge positional", round(time.time()-t,1), flush=True)
pd.testing.assert_frame_equal(old.reset_index(drop=True), new); print("LOAD IDENTICAL", len(old), flush=True)
t=time.time(); a=set_0_identity_to_negative(old.copy(), field=U.FIELD, n_jobs=10); print("set0 original", round(time.time()-t,1), flush=True)
t=time.time(); b=set_0_identity_to_negative_vectorized(old.copy(), field=U.FIELD); print("set0 vectorized", round(time.time()-t,1), flush=True)
pd.testing.assert_frame_equal(a.reset_index(drop=True), b.reset_index(drop=True)); print("SET0 IDENTICAL", list(a.columns), int((a.local_identity<0).sum()))
