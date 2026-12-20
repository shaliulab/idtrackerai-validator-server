"""Is IDENTITY row-aligned with ROI_0 (same frame_number, in_frame_index in rowid order)? and time of raw reads"""
import sqlite3, time, numpy as np, sys
db=sys.argv[1]
con=sqlite3.connect(f"file:{db}?mode=ro", uri=True)
t=time.time()
a=np.array(con.execute("SELECT frame_number, in_frame_index FROM IDENTITY ORDER BY id").fetchall(), dtype=np.int64); t1=time.time()-t
t=time.time()
b=np.array(con.execute("SELECT frame_number, in_frame_index FROM ROI_0 ORDER BY id").fetchall(), dtype=np.int64); t2=time.time()-t
print("rows", len(a), len(b), "read s", round(t1,1), round(t2,1))
if len(a)==len(b): print("aligned:", bool((a==b).all()))
print("identity sorted by frame:", bool((np.diff(a[:,0])>=0).all()))
k=a[:,0]*1000+a[:,1]; print("unique keys identity:", len(np.unique(k))==len(k))
