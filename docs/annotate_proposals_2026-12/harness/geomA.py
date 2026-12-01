import sys, numpy as np, pandas as pd
from evallib import Exp
out=[]
for flat in sys.argv[1:]:
    e=Exp(flat)
    for f in e.saved:
        full=e.full(f)
        if full is None: continue
        g=e.gt(f); med=np.median(full[:,5])
        for lab,cx,cy,w,h in g[1]:
            d=np.hypot(full[:,2]-cx, full[:,3]-cy); j=int(d.argmin())
            if d[j]>100: continue
            rel=full[j,5]/med
            # person's box of the row
            rb=None
            for b in e.boxes[f]:
                if b['label'].isdigit() and int(b['label'])==g[0][j]: rb=b
            rd=np.hypot((rb['x0']+rb['x1'])/2-full[j,2],(rb['y0']+rb['y1'])/2-full[j,3]) if rb else np.nan
            pair=np.hypot((rb['x0']+rb['x1'])/2-cx,(rb['y0']+rb['y1'])/2-cy) if rb else np.nan
            out.append(dict(exp=flat,f=f,rel=rel,gd=d[j],rd=rd,pair=pair,area=full[j,5],med=med,w=w,h=h,rowlab=g[0][j]))
d=pd.DataFrame(out); d.to_parquet('../work/geomA.parquet')
d['merged']=d.rel>1.6
print(d.groupby('merged')[['gd','rd','pair','w','h','med']].describe().T.round(1))
print('rowlab None among merged', d[d.merged].rowlab.isna().mean())
