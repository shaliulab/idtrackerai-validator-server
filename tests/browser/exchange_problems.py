"""Drive exchange, problems of the publisher's integration sent to an annotator (exchange_problems.py), end to end
on two SCRATCH servers sharing a scratch rclone remote (a local folder remote is fine):

    python tests/browser/exchange_problems.py PUB_BASE ANN_BASE EXPERIMENT OUTDIR --zt START END [--phone]

Before: PUB published EXPERIMENT (minimal or full), ANN downloaded it, PUB integrated with a fragment carrying two
identities and pressed Send problems (POST /api/exchange/send_problems). Then, printing PASS / FAIL lines:
1. ANN pulls: its Annotate tab lists the publisher's problems, marked as theirs with the times;
2. a row opens its frame (in a minimal bundle too); the annotator gives the fragment's box the majority identity
   (label keys, Enter saves) and ticks "looked at";
3. ANN uploads, PUB imports (newest wins) and integrates the ZT range again: one identity per fragment;
4. PUB sends the new list, ANN pulls: the old list is gone (marks too), "nothing left to fix".
Screenshots in OUTDIR. Refuses servers whose experiment folder is under /flyhostel_data."""
import base64
import json
import os
import sys
import time
import urllib.request

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from idtrackerai_validator_server.pe_record import Chrome  # noqa: E402

PHONE = "--phone" in sys.argv
argv = sys.argv[1:]
ZT = None
if "--zt" in argv:
    i = argv.index("--zt")
    ZT = (float(argv[i + 1]), float(argv[i + 2]))
    del argv[i:i + 3]
args = [a for a in argv if not a.startswith("--")]
PUB, ANN, EXP, OUT = args[0].rstrip("/"), args[1].rstrip("/"), args[2], os.path.abspath(args[3])
os.makedirs(OUT, exist_ok=True)
VIEW = (390, 844) if PHONE else (1600, 1000)
PANEL = "document.querySelector('[data-panel=last-integration]')"
results = []


def check(name, ok, detail=""):
    results.append(bool(ok))
    print(("PASS " if ok else "FAIL ") + name + (f": {detail}" if detail else ""), flush=True)


def call(base, path, body=None, method=None):
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(base + path, data=data, method=method or ("POST" if body is not None else "GET"),
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=600) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as error:
        return error.code, json.loads(error.read() or b"{}")


def job(base, path, body):
    status, out = call(base, path, body)
    if status not in (200, 202):
        raise RuntimeError(f"{path}: {status} {out}")
    j = out.get("job") or out
    while True:
        _, j = call(base, f"/api/jobs/{j['id']}")
        if j["status"] not in ("running", "pending"):
            break
        time.sleep(2)
    if j["status"] != "done":
        raise RuntimeError(f"{path}: job {j['status']} {j.get('error')} {j.get('result')}")
    return j


def pull(base):
    j = job(base, "/api/exchange/pull", {"experiment": EXP})
    _, applied = call(base, "/api/exchange/apply", {"job_id": j["id"], "prefer": "newest"})
    return j["result"], applied


class Page:
    def __init__(self, base):
        self.base = base
        self.c = Chrome(OUT, viewport=VIEW)
        self.c.open_page(VIEW)
        if PHONE:
            self.c.send("Emulation.setDeviceMetricsOverride", {"width": 390, "height": 844, "deviceScaleFactor": 3, "mobile": True})
            self.c.send("Emulation.setTouchEmulationEnabled", {"enabled": True, "maxTouchPoints": 5})
        self.c.send("Page.addScriptToEvaluateOnNewDocument", {"source":
            "if (location.protocol.startsWith('http')) { for (const k of ['fh-annotate-queue-open', 'fh-console-open', 'fh-annotate-predownload-open']) localStorage.setItem(k, 'false'); }"})

    def js(self, code):
        return self.c.evaluate(code, await_promise=True)

    def wait(self, code, what="", timeout=120):
        t0 = time.time()
        while time.time() - t0 < timeout:
            v = self.js(code)
            if v:
                return v
            time.sleep(0.25)
        raise TimeoutError(what or code)

    def open(self, frame):
        self.c.send("Page.navigate", {"url": f"{self.base}/?tab=annotate&experiment={EXP}&frame={frame}"})
        time.sleep(0.5)
        self.ready(frame)
        self.wait(f"!!{PANEL}", "panel")

    def ready(self, frame):
        self.wait(f"(() => {{ const s = document.querySelector('section.bx-view'); return s && s.dataset.frame === '{frame}' "
                  "&& s.dataset.ready === '1'; })()", f"frame {frame}")

    def key(self, key, code=None):
        self.js("document.activeElement?.blur(); window.dispatchEvent(new KeyboardEvent('keydown', "
                f"{{key: {json.dumps(key)}, code: {json.dumps(code or key)}, bubbles: true}})); true")

    def shot(self, name, panel=False):
        params = {"format": "png"}
        if panel:
            r = self.js(f"(() => {{ {PANEL}.scrollIntoView(); const r = {PANEL}.getBoundingClientRect(); "
                        "return [r.x + window.scrollX, r.y + window.scrollY, r.width, r.height]; })()")
            params["clip"] = {"x": r[0], "y": r[1], "width": r[2], "height": r[3], "scale": 2}
        data = self.c.send("Page.captureScreenshot", params)
        path = os.path.join(OUT, name + ("_phone" if PHONE else "") + ".png")
        with open(path, "wb") as handle:
            handle.write(base64.b64decode(data["data"]))
        print("screenshot", path, flush=True)

    def close(self):
        self.c.close()


def main():
    for base in (PUB, ANN):
        _, cur = call(base, "/api/current_experiment")
        if cur.get("realpath") and cur["realpath"].startswith("/flyhostel_data"):
            sys.exit(f"refused: {base} serves {cur['realpath']}")
    _, local = call(ANN, f"/api/exchange/local?experiment={EXP}")
    check("the annotator's copy", (local.get("exchange") or {}).get("role") == "annotator", local.get("exchange"))

    # 1. pull: the publisher's list
    result, _ = pull(ANN)
    _, info = call(ANN, "/api/annotate/scenes")
    sent = info.get("problems_from")
    check("pull brings the problems", sent and sent["n_items"] > 0, result.get("refreshed"))
    conflict = info["checks"]["fragment_conflicts"][0]
    others = [i for i in conflict["identities"] if not i["majority"]]
    majority = next(i for i in conflict["identities"] if i["majority"])["local_identity"]
    first = min(i["first_frame"] for i in others)
    key = f"conflict:{conflict['chunk']}:{conflict['fragment']}"

    p = Page(ANN)
    try:
        start = info["scenes"][0]["start"] if info["scenes"] else first
        p.open(start)
        p.js(f"{PANEL}.open = true; true")
        summary = p.js(f"{PANEL}.querySelector('summary').textContent")
        check("panel marked as the publisher's", "From the publisher's integration" in summary and "0 of" in summary, summary)
        row = f"{PANEL}.querySelector('[data-conflict=\"{conflict['chunk']}-{conflict['fragment']}\"]')"
        check("conflict row listed", p.js(f"!!{row}"))
        check("no search / send buttons on the copy", p.js(f"!{PANEL}.querySelector('[data-action=lasting-search], [data-action=send-problems]')"))
        p.shot("annotator_panel", panel=True)
        p.shot("annotator_tab")

        # 2. click: its frame (inside the bundle), fix, mark
        p.js(f"{row}.click(); true")
        p.ready(first)
        check("row opens its frame", True, first)
        frame = call(ANN, f"/api/annotate/frame/{first}")[1]
        rows = [m for m in frame["machine"] if m.get("fragment") == conflict["fragment"]]
        target = None
        for i, b in enumerate(frame["boxes"]):
            if rows and b["x0"] <= rows[0]["x"] <= b["x1"] and b["y0"] <= rows[0]["y"] <= b["y1"]:
                target = (i, b["label"])
        check("box of the fragment found", target is not None, target)
        p.shot("annotator_conflict_frame")
        p.js(f"document.querySelectorAll('.sl-side table tbody tr')[{target[0]}].click(); true")
        time.sleep(0.3)
        label = str(majority)
        if len(label) == 1:
            p.key(label, f"Digit{label}")
        else:
            p.js(f"[...document.querySelectorAll('.bx-labels button')].find((b) => b.textContent.trim() === '{label}').click(); true")
        time.sleep(0.5)
        p.key("Enter")
        p.wait(f"(async () => {{ const r = await fetch('/api/annotate/frame/{first}'); const d = await r.json(); "
               f"return d.saved && d.boxes[{target[0]}].label === '{label}'; }})()", "fix saved", 60)
        check("fix saved by the annotator", True, f"box {target[0]}: {target[1]} -> {label}")
        p.js(f"{PANEL}.open = true; {PANEL}.querySelector('[data-seen=\"{key}\"]').click(); true")
        p.wait(f"{PANEL}.querySelector('summary').textContent.includes('1 of')", "looked at")
        seen = call(ANN, "/api/annotate/scenes")[1]["problems_from"]["seen"]
        check("looked at kept on the server", key in seen, seen)
        p.shot("annotator_panel_looked_at", panel=True)
        p.shot("annotator_fixed")

        # 3. upload, import, integrate again
        up = job(ANN, "/api/exchange/upload", {"experiment": EXP})
        check("upload", up["result"]["frames"] > 0, up["result"])
        _, meta = call(PUB, f"/api/exchange/experiments?refresh=1")
        me = call(ANN, "/api/exchange/status")[1]["annotator_effective"]
        annotator = next(a for e in meta["experiments"] if e["experiment"] == EXP for a in e["annotators"] if a["name"] == me)
        check("upload says how many were looked at", (annotator.get("problems") or {}).get("seen") == 1, annotator.get("problems"))
        imp = job(PUB, "/api/exchange/import", {"experiment": EXP, "annotator": annotator["name"]})
        check("import plan takes the fix", first in imp["result"]["take_frames"] or imp["result"]["n_conflicts"] > 0,
              {k: imp["result"][k] for k in ("take", "n_conflicts")})
        _, applied = call(PUB, "/api/exchange/apply", {"job_id": imp["id"], "prefer": "remote"})
        check("applied", applied.get("taken", 0) + applied.get("conflicts_remote", 0) > 0, applied)
        body = {"mode": "integrate"}
        if ZT:
            body.update(start_zt=ZT[0], end_zt=ZT[1])
        t0 = time.time()
        integ = job(PUB, "/api/annotate/integrate", body)
        checks = integ["result"]["checks"]
        check("integrated again: one identity per fragment", checks and checks["ok"], f"{time.time() - t0:.0f} s, {checks and checks['n_fragment_conflicts']}")

        # 4. new list replaces the old one
        old = sent["sent_at"]
        job(PUB, "/api/exchange/send_problems", {"experiment": EXP})
        pull(ANN)
        info = call(ANN, "/api/annotate/scenes")[1]
        now = info["problems_from"]
        check("new list replaced the old one", now["sent_at"] > old and not now["seen"]
              and not info["checks"]["fragment_conflicts"], {k: now[k] for k in ("n_items", "kinds")})
        p.open(start)
        p.js(f"{PANEL}.open = true; true")
        summary = p.js(f"{PANEL}.querySelector('summary').textContent")
        check("panel: nothing left to fix" if now["n_items"] == 0 else "panel: the new list", "From the publisher's" in summary, summary)
        p.shot("annotator_panel_round2", panel=True)
    finally:
        p.close()
    print(f"{sum(results)} of {len(results)} passed", flush=True)
    sys.exit(0 if all(results) else 1)


if __name__ == "__main__":
    main()
