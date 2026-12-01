"""split events of the step protocol (variant split) with the person's boxes, then segmentation of those frames:
contours of the merged blob -> pixel-based halves (PCA / k-means) and boxes."""
import sys, json, sqlite3, numpy as np, pandas as pd, cv2
from evallib import Exp, S
import methods as M, ev2
sys.path.insert(0, ev2.C.__file__.rsplit("/idtrackerai_validator_server", 1)[0])
from idtrackerai_validator_server.lite_store import LiteVideoCapture
from idtrackerai_validator_server.backend import process_frame
from extract import basedir_of
flat = sys.argv[1]
exp = Exp(flat); cls = ev2.variant("split"); cls.exp = exp
ev = []
for f in exp.saved:
    if exp.rows(f) is None: continue
    run, kind = M.make_run(exp, f, f, run_cls=cls)
    if run is None: continue
    run.extend(f, exp.chunk_rows(f // exp.cs)); res = run.results[f]
    if not res["splits"]: continue
    boxes = {int(b["label"]): b for b in exp.boxes[f] if b["label"].isdigit()}
    g = exp.gt(f)
    for i, halves in res["splits"].items():
        r = exp.full(f)[i]
        ev.append(dict(f=f, i=i, x=r[2], y=r[3], area=r[5], gt_row=g[0][i], halves=halves,
                       person={lab: boxes.get(lab) for lab, _, _ in halves},
                       others=[(lab, x, y, s) for lab, x, y, s in res["ghosts"]]))
print(flat, len(ev), flush=True)
con = sqlite3.connect(f"file:{exp.dbfile}?mode=ro", uri=True)
config = json.loads(con.execute("SELECT value FROM METADATA WHERE field='idtrackerai_conf'").fetchone()[0].rstrip("\n"))
cap = LiteVideoCapture(f"/flyhostel_data/videos/{basedir_of(flat)}/metadata.yaml")
cont = {}
for f in sorted({e["f"] for e in ev}):
    img, _ = cap.get_image(f)
    if img.ndim == 3: img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    cont[f] = [np.asarray(c).reshape(-1, 2) for c in process_frame(img, dict(config))]
import pickle
pickle.dump(dict(ev=ev, cont=cont), open(f"{S}/work/splitA_{flat}.pkl", "wb"))
print(flat, "segmented", len(cont), flush=True)
