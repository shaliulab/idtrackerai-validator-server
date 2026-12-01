import glob, pickle, numpy as np, pandas as pd, cv2
from evallib import S
PAD, MIN_BOX = 4, 50
def box_c(cx, cy, w, h):
    w, h = max(w, MIN_BOX), max(h, MIN_BOX); return (cx - w/2, cy - h/2, cx + w/2, cy + h/2)
def bbox(pts):
    x0, y0 = pts.min(0); x1, y1 = pts.max(0) + 1
    return box_c((x0 + x1)/2, (y0 + y1)/2, x1 - x0 + 2*PAD, y1 - y0 + 2*PAD)
def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    i = ix*iy; return i / ((a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - i)
out = []
for p in glob.glob(f"{S}/work/splitA_*.pkl"):
    flat = p.split("splitA_")[1][:-4]
    d = pickle.load(open(p, "rb"))
    for e in d["ev"]:
        cs = d["cont"].get(e["f"])
        if not cs: continue
        polys = [c.astype(np.float32).reshape(-1, 1, 2) for c in cs]
        k = int(np.argmax([cv2.pointPolygonTest(q, (float(e["x"]), float(e["y"])), True) for q in polys]))
        c = cs[k].astype(np.int32)
        # single-fly size: blobs holding none of the merged; approx: median of blobs with area < 1.4 * median
        areas = np.array([cv2.contourArea(q) for q in polys]); med = np.median(areas)
        sing = [cv2.boundingRect(q.astype(np.int32)) for q, a in zip(polys, areas) if 0.5*med < a < 1.4*med]
        fw = np.median([w for _, _, w, _ in sing]) + 2*PAD if sing else 60; fh = np.median([h for _, _, _, h in sing]) + 2*PAD if sing else 60
        x0, y0, w, h = cv2.boundingRect(c)
        m = np.zeros((h, w), np.uint8); cv2.drawContours(m, [c - [x0, y0]], -1, 1, -1)
        yy, xx = np.nonzero(m); P = np.c_[xx + x0, yy + y0].astype(np.float32)
        (la, xa, ya), (lb, xb, yb) = e["halves"]
        mu = P.mean(0); U, s_, Vt = np.linalg.svd(P - mu, full_matrices=False); ax = Vt[0]
        proj = (P - mu) @ ax; H = [P[proj < 0], P[proj >= 0]]
        if min(len(h_) for h_ in H) < 5: continue
        cen = [h_.mean(0) for h_ in H]
        # label: B to the half nearer the geometric B
        jb = int(np.argmin([np.hypot(*(c_ - [xb, yb])) for c_ in cen])); ja = 1 - jb
        crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.5)
        lab0 = (proj >= 0).astype(np.int32).reshape(-1, 1)
        _, kl, kc = cv2.kmeans(P, 2, lab0, crit, 1, cv2.KMEANS_USE_INITIAL_LABELS)
        K = [P[kl.ravel() == 0], P[kl.ravel() == 1]]
        kb = int(np.argmin([np.hypot(*(c_ - [xb, yb])) for c_ in kc])); ka = 1 - kb
        cand = {
            "v2": {la: bbox(P), lb: box_c(e["ghost_b"][0], e["ghost_b"][1], fw, fh)} if "ghost_b" in e else None,
            "geom": {la: box_c(xa, ya, fw, fh), lb: box_c(xb, yb, fw, fh)},
            "pca": {la: bbox(H[ja]), lb: bbox(H[jb])},
            "pca_c": {la: box_c(*cen[ja], fw, fh), lb: box_c(*cen[jb], fw, fh)},
            "kmeans": {la: bbox(K[ka]), lb: bbox(K[kb])},
            "kmeans_c": {la: box_c(*kc[ka], fw, fh), lb: box_c(*kc[kb], fw, fh)},
            "whole": {la: bbox(P), lb: bbox(P)},
        }
        for name, bx in cand.items():
            if bx is None: continue
            for lab, b in bx.items():
                pb = e["person"].get(lab)
                if pb is None:
                    out.append(dict(exp=flat, f=e["f"], method=name, lab=lab, has_person=False)); continue
                pbb = (pb["x0"], pb["y0"], pb["x1"], pb["y1"])
                pc = ((pbb[0]+pbb[2])/2, (pbb[1]+pbb[3])/2)
                out.append(dict(exp=flat, f=e["f"], method=name, lab=lab, has_person=True, role="A" if lab == la else "B",
                                d=float(np.hypot((b[0]+b[2])/2 - pc[0], (b[1]+b[3])/2 - pc[1])), iou=iou(b, pbb),
                                tol=max(40, 0.5*max(pbb[2]-pbb[0], pbb[3]-pbb[1])), ratio=float(len(P)/med)))
d = pd.DataFrame(out); d.to_parquet(f"{S}/work/geoA2.parquet")
h = d[d.has_person]
print("events", h.groupby("method").f.size()//2, "no person box", (~d.has_person).groupby(d.method).mean().round(3).to_dict())
print(h.groupby("method").agg(d_med=("d", "median"), d_p90=("d", lambda s: s.quantile(.9)), within_tol=("d", lambda s: 0), iou_med=("iou", "median"),
      iou50=("iou", lambda s: (s >= .5).mean()), iou30=("iou", lambda s: (s >= .3).mean())).round(3))
print(h.assign(ok=h.d <= h.tol).groupby(["method"]).ok.mean().round(3))
