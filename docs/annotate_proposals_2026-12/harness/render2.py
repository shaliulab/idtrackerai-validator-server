"""Example images: person / v2 / v2 + split, crops around a split event where v2 was wrong and the split right."""
import pickle, json, sys, os, cv2, numpy as np
from evallib import Exp, C, S
import methods as M, ev2
from extract import basedir_of
from idtrackerai_validator_server.lite_store import LiteVideoCapture
from idtrackerai_validator_server import box_annotations as BA
OUT = sys.argv[1]; os.makedirs(OUT, exist_ok=True)
picks = {"FlyHostel1_12X_2026-11-11_17-00-00": 1, "FlyHostel4_12X_2026-11-15_17-00-00": 2, "FlyHostel3_12X_2026-11-10_17-00-00": 1}
def put(im, t, x, y, col):
    cv2.putText(im, t, (int(x), int(y)), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 4); cv2.putText(im, t, (int(x), int(y)), cv2.FONT_HERSHEY_SIMPLEX, 0.8, col, 2)
def rect(im, b, lab, col):
    cv2.rectangle(im, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), col, 2); put(im, str(lab), b[0] + 2, b[1] - 4, col)
for flat, n in picks.items():
    d = pickle.load(open(f"{S}/work/splitA_{flat}.pkl", "rb"))
    e = Exp(flat); cap = LiteVideoCapture(f"/flyhostel_data/videos/{basedir_of(flat)}/metadata.yaml")
    V2 = ev2.V2; V2.exp = e; SP = ev2.variant("split"); SP.exp = e
    done = 0; rng = np.random.default_rng(3); evs = list(d["ev"]); rng.shuffle(evs)
    for ev in evs:
        f = ev["f"]; cs = d["cont"].get(f)
        if not cs: continue
        res = {}
        for name, cls in (("v2", V2), ("split", SP)):
            run, _ = M.make_run(e, f, f, run_cls=cls); run.extend(f, e.chunk_rows(f // e.cs)); res[name] = run.results[f]
        g = e.gt(f)
        e1, e2 = ev2.score2(g, res["v2"]), ev2.score2(g, res["split"])
        if not e1 or e2: continue
        img, _ = cap.get_image(f); img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR) if img.ndim == 2 else img
        H, W = img.shape[:2]
        full = e.full(f); rows = [{"x": r[2], "y": r[3], "local_identity": int(r[7])} for r in full]
        base = BA.propose(rows, cs, W, H)
        sizes = [(b["x1"] - b["x0"], b["y1"] - b["y0"]) for b in base]; fw, fh = np.median([s[0] for s in sizes]), np.median([s[1] for s in sizes])
        cx, cy = ev["x"], ev["y"]; R = 130; x0, y0 = int(max(0, cx - R)), int(max(0, cy - R))
        def crop(draw):
            im = img.copy(); draw(im); c = im[y0:y0 + 2 * R, x0:x0 + 2 * R]; return cv2.resize(c, (420, 420), interpolation=cv2.INTER_CUBIC)
        def person(im):
            for b in e.boxes[f]: rect(im, (b["x0"], b["y0"], b["x1"], b["y1"]), b["label"], (0, 200, 0))
        def prop(r, split):
            def draw(im):
                sp = r.get("splits", {})
                for i, (lab, _, _) in enumerate(r["rows"]):
                    if lab is None: continue
                    if i in sp and split:
                        for l2, a, b_, c_, d_ in BA.split_boxes(full[i, 2], full[i, 3], cs, sp[i], fw, fh, W, H): rect(im, (a, b_, c_, d_), l2, (255, 160, 0))
                    else:
                        b = base[i]; rect(im, (b["x0"], b["y0"], b["x1"], b["y1"]), lab, (255, 160, 0))
                for lab, x, y, _ in r["ghosts"]: rect(im, (x - fw / 2, y - fh / 2, x + fw / 2, y + fh / 2), lab, (0, 180, 255))
            return draw
        panels = [("person (saved)", crop(person)), ("v2", crop(prop(res["v2"], False))), ("v2 + split", crop(prop(res["split"], True)))]
        tiles = []
        for t, p in panels:
            cv2.rectangle(p, (0, 0), (420, 30), (0, 0, 0), -1); put(p, t, 8, 22, (255, 255, 255)); tiles.append(p)
        cv2.imwrite(f"{OUT}/{flat}_{f}.jpg", np.hstack(tiles), [cv2.IMWRITE_JPEG_QUALITY, 85])
        print(flat, f, e1, flush=True)
        done += 1
        if done >= n: break
