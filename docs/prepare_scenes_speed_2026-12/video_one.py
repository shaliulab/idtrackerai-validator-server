import time, sys, pandas as pd, numpy as np, cv2
from imgstore.interface import VideoCapture
from idtrackerai_validator_server.backend import draw_frame, annotate_frame
exp=sys.argv[1]; base=sys.argv[2]
idx=pd.read_csv(sys.argv[3])
rows=idx.iloc[::max(1,len(idx)//8)].head(8)
for _,r in rows.iterrows():
    f0=int(r.frame_number); f1=int(r.last_frame_number)
    t=time.time(); cap=VideoCapture(base+"/metadata.yaml", 50); t_open=time.time()-t
    t=time.time(); cap.set(1,f0); t_seek=time.time()-t
    t=time.time(); n=0; tr=0; te=0
    vw=None
    while True:
        a=time.time(); ret,frame=cap.read(); tr+=time.time()-a
        if not ret or cap.frame_number>f1: break
        a=time.time()
        if vw is None:
            vw=cv2.VideoWriter("/tmp/claude-1000/x.mp4", cv2.VideoWriter_fourcc(*"mp4v"), 47, (frame.shape[1],frame.shape[0]), True)
        if frame.ndim==2: frame=cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
        vw.write(frame); te+=time.time()-a; n+=1
    vw.release(); cap.release()
    print(f"f0={f0} frame_idx={f0%14100} n={n} open={t_open:.2f} seek={t_seek:.2f} read={tr:.2f} encode={te:.2f} shape={frame.shape}", flush=True)
