"""Integrate is per experiment (box_annotations: one integration per experiment): headless Chrome, a private server on
SCRATCH COPIES of two experiments, a fake integrate-human-annotations that runs until it is stopped (nothing written).

    python tests/browser/annotate_integrate_two.py VIDEOS EXPERIMENT_A FRAME_A EXPERIMENT_B FRAME_B WORKDIR [--phone]

VIDEOS: a folder laid out as $FLYHOSTEL_VIDEOS holding the copies (refused under /flyhostel_data). FRAME_A / FRAME_B:
tracked frames; a box is saved there first (Integrate needs a saved frame). $FLYHOSTEL_VALIDATION_ENV is set to a fake
env in WORKDIR. Checks, printing PASS / FAIL:
1. tab 1 integrates A: Stop in place of Integrate, Write validated tables grayed out;
2. tab 1 loads B (validation queue's Open, no page reload): Integrate and Write validated tables as usual, a note
   names A's integration with a link;
3. tab 1 integrates B: Stop; a second integration of B is refused (409);
4. tab 2 opens A: Stop (A's own), the note names B; tab 2's Stop stops A only: B's job and process go on, tab 1 still
   shows Stop, tab 2 Integrate; the note's link in tab 1 is gone once A's job ended... (B's tab lists nothing);
5. tab 1 stops B. Screenshots in WORKDIR."""
import base64
import json
import os
import stat
import sys
import time
import urllib.request

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from idtrackerai_validator_server.experiments import to_flat, to_relpath  # noqa: E402

PHONE = "--phone" in sys.argv
args = [a for a in sys.argv[1:] if not a.startswith("--")]
VIDEOS, EXP_A, FRAME_A, EXP_B, FRAME_B, WORK = (os.path.abspath(args[0]), args[1], int(args[2]), args[3], int(args[4]),
                                                os.path.abspath(args[5]))
if os.path.realpath(VIDEOS).startswith("/flyhostel_data"):
    sys.exit("refused: VIDEOS is under /flyhostel_data (use a scratch copy)")
os.makedirs(WORK, exist_ok=True)
os.environ["FLYHOSTEL_VIDEOS"] = VIDEOS
for var, sub in (("CONTINUITY_CACHE_DIR", "continuity"), ("ANNOTATE_PACK_CACHE", "pack"), ("QC_CACHE_DIR", "qc"),
                 ("LABEL_CHECK_CACHE", "label_check")):
    os.environ[var] = os.path.join(WORK, sub)
REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
os.environ["PYTHONPATH"] = REPO + os.pathsep + os.environ.get("PYTHONPATH", "")

# the fake validation env: runs until stopped, writes nothing
FAKE_ENV = os.path.join(WORK, "fake_validation_env")
os.makedirs(os.path.join(FAKE_ENV, "bin"), exist_ok=True)
for name in ("integrate-human-annotations", "save-human-annotations"):
    path = os.path.join(FAKE_ENV, "bin", name)
    with open(path, "w") as handle:
        handle.write("#!/bin/sh\necho \"@@STAGE fake $(basename $0) $*\"\ntrap 'exit 143' TERM\n"
                     "i=0; while [ $i -lt 6000 ]; do sleep 0.1; i=$((i+1)); done\n")
    os.chmod(path, os.stat(path).st_mode | stat.S_IEXEC)
os.environ["FLYHOSTEL_VALIDATION_ENV"] = FAKE_ENV

from idtrackerai_validator_server.pe_record import Chrome, private_server  # noqa: E402

VIEW = (390, 844) if PHONE else (1600, 1000)
results = []
STOP = "[...document.querySelectorAll('button.btn-danger')].find((b) => b.textContent.includes('Stop'))"
INTEGRATE = "document.querySelector('button[data-action=integrate]')"
WRITE = "[...document.querySelectorAll('button')].find((b) => b.textContent.startsWith('Write validated tables'))"
NOTE = "document.querySelector('[data-integrating-elsewhere]')"
CONFIRM_YES = "window.__asked = []; window.confirm = (q) => { window.__asked.push(q); return true; }; true"


def check(name, ok, detail=""):
    results.append(bool(ok))
    print(("PASS " if ok else "FAIL ") + name + (f": {detail}" if detail else ""), flush=True)


def call(base, path, body=None, view=None):
    req = urllib.request.Request(base + path, data=json.dumps(body).encode() if body is not None else None,
                                 headers={"Content-Type": "application/json", **({"X-Validator-View": view} if view else {})})
    with urllib.request.urlopen(req, timeout=300) as r:
        return json.loads(r.read())


class Tab:
    """One page of the browser, its own DevTools session (as two_views.py)"""

    def __init__(self, c, base, target=None):
        self.c, self.base = c, base
        if target is None:
            target = next(t for t in c.send("Target.getTargets", session=False)["targetInfos"] if t["type"] == "page")["targetId"]
        self.sid = c.send("Target.attachToTarget", {"targetId": target, "flatten": True}, session=False)["sessionId"]
        self.send("Page.enable")
        self.send("Runtime.enable")
        if PHONE:
            self.send("Emulation.setDeviceMetricsOverride", {"width": 390, "height": 844, "deviceScaleFactor": 3, "mobile": True})
            self.send("Emulation.setTouchEmulationEnabled", {"enabled": True, "maxTouchPoints": 5})
        else:
            self.send("Emulation.setDeviceMetricsOverride", {"width": VIEW[0], "height": VIEW[1], "deviceScaleFactor": 1, "mobile": False})
        self.send("Page.addScriptToEvaluateOnNewDocument", {"source":
            "if (location.protocol.startsWith('http')) { localStorage.setItem('fh-console-open', 'false'); "
            "window.addEventListener('beforeunload', (e) => e.stopImmediatePropagation(), true); }"})

    @classmethod
    def new(cls, c, base):
        return cls(c, base, c.send("Target.createTarget", {"url": "about:blank"}, session=False)["targetId"])

    def send(self, method, params=None, timeout=60):
        self.c.session = self.sid
        return self.c.send(method, params, timeout=timeout)

    def js(self, code):
        self.c.session = self.sid
        return self.c.evaluate(code, await_promise=True)

    def wait(self, js, what="", timeout=180):
        t0 = time.time()
        while time.time() - t0 < timeout:
            v = self.js(js)
            if v:
                return v
            time.sleep(0.25)
        raise TimeoutError(what or js)

    def go(self, experiment, frame):
        self.send("Page.navigate", {"url": f"{self.base}/?tab=annotate&experiment={to_flat(experiment)}&frame={frame}"})
        time.sleep(0.5)
        self.ready(experiment, frame)

    def ready(self, experiment, frame):
        self.wait(f"(() => {{ const s = document.querySelector('section.bx-view'); return s && s.dataset.frame === '{frame}' "
                  "&& s.dataset.ready === '1'; })()", f"{to_flat(experiment)} frame {frame}")
        self.wait(f"!!({STOP}) || (!!{INTEGRATE} && !{INTEGRATE}.disabled)", "integration buttons")
        time.sleep(1)

    def view_id(self):
        return self.js("sessionStorage.getItem('fh-view-id')")

    def post(self, path, body):
        """POST through the page with its view id: [status, answer]"""
        return self.js(f"fetch({json.dumps(path)}, {{method: 'POST', headers: {{'Content-Type': 'application/json', "
                       f"'X-Validator-View': {json.dumps(self.view_id())}}}, body: {json.dumps(json.dumps(body))}}})"
                       ".then(async (r) => [r.status, await r.json()])")

    def integrate(self):
        """Integrate: through the label check (its Integrate / Integrate anyway when it asks) until Stop shows"""
        self.js(f"{INTEGRATE}.click(); true")
        t0 = time.time()
        while time.time() - t0 < 300:
            if self.js(f"!!({STOP})"):
                return
            self.js("document.querySelector('[data-action=label-check-integrate]')?.click(); true")
            time.sleep(0.5)
        raise TimeoutError("integration did not start")

    def shot(self, name):
        self.send("Page.bringToFront")
        time.sleep(0.6)
        data = self.send("Page.captureScreenshot", {"format": "png"})
        path = os.path.join(WORK, name + ("_phone" if PHONE else "_desktop") + ".png")
        with open(path, "wb") as handle:
            handle.write(base64.b64decode(data["data"]))
        print("screenshot", path, flush=True)

    def toolbar_shot(self, name):
        """the integration buttons and the note, 2x"""
        self.send("Page.bringToFront")
        r = self.js(f"(() => {{ const b = {WRITE}; b.scrollIntoView({{block: 'center'}}); const t = b.parentElement.getBoundingClientRect();"
                    " return [t.x + window.scrollX, t.y + window.scrollY, t.width, t.height]; })()")
        time.sleep(0.4)
        data = self.send("Page.captureScreenshot", {"format": "png", "clip": {"x": r[0], "y": r[1], "width": r[2], "height": r[3], "scale": 2}})
        path = os.path.join(WORK, name + ("_phone" if PHONE else "_desktop") + ".png")
        with open(path, "wb") as handle:
            handle.write(base64.b64decode(data["data"]))
        print("screenshot", path, flush=True)

    def state(self):
        return self.js(f"({{stop: !!({STOP}), integrate: !!{INTEGRATE}, write_disabled: !!{WRITE}?.disabled, "
                       f"note: {NOTE}?.dataset.integratingElsewhere ?? null}})")


def save_frame(base, experiment, frame, view):
    """a saved frame (Integrate needs one): the box of the first tracked row"""
    call(base, "/api/load", {"experiment": to_flat(experiment)}, view)
    data = call(base, f"/api/annotate/frame/{frame}?proposal=tracking", view=view)
    boxes = [dict(b, label=b.get("label") or "") for b in data.get("boxes", []) if b.get("label")]
    seen, keep = set(), []
    for b in boxes:
        if b["label"].isdigit() and b["label"] not in seen:
            seen.add(b["label"])
            keep.append({k: b[k] for k in ("x0", "y0", "x1", "y1", "label")})
    if not keep:
        keep = [{"x0": 100, "y0": 100, "x1": 160, "y1": 160, "label": "1"}]
    call(base, f"/api/annotate/frame/{frame}", {"boxes": keep, "experiment": to_flat(experiment)}, view)


def running_jobs(base):
    return {j["title"]: j for j in call(base, "/api/jobs")["jobs"] if j["status"] == "running"}


def main():
    a, b = to_relpath(EXP_A), to_relpath(EXP_B)
    fa, fb = to_flat(a), to_flat(b)
    for rel in (a, b):
        sidecar = os.path.realpath(os.path.join(VIDEOS, rel, "flyhostel", "validation"))
        if sidecar.startswith("/flyhostel_data"):
            sys.exit(f"refused: {sidecar} resolves under /flyhostel_data")
    with private_server(a, WORK) as base:
        save_frame(base, a, FRAME_A, "setup-a")
        save_frame(base, b, FRAME_B, "setup-b")
        c = Chrome(WORK, viewport=VIEW)
        t1 = t2 = None
        try:
            t1 = Tab(c, base)
            t1.go(a, FRAME_A)
            check("tab 1 on A: Integrate, no note", t1.state() == {"stop": False, "integrate": True, "write_disabled": False, "note": None},
                  t1.state())
            # 1. A integrates
            t1.js(CONFIRM_YES)
            t1.integrate()
            s = t1.state()
            check("tab 1, A integrating: Stop, Write grayed out", s["stop"] and not s["integrate"] and s["write_disabled"], s)
            check("A's job runs on the server", f"Integrate the boxes of {fa}" in running_jobs(base))
            t1.shot("integrate_two_1_A_running")
            t1.toolbar_shot("integrate_two_1_A_running_toolbar")

            # 2. tab 1 loads B without reload (validation queue's Open)
            t1.js("window.__noReload = 1; true")
            t1.wait(f"[...document.querySelectorAll('tr')].some((r) => r.textContent.includes({json.dumps(fb)}) && [...r.querySelectorAll('button')].some((x) => x.textContent.trim() === 'Open'))",
                    "B in the validation queue")
            t1.js(f"[...[...document.querySelectorAll('tr')].find((r) => r.textContent.includes({json.dumps(fb)}))"
                  ".querySelectorAll('button')].find((x) => x.textContent.trim() === 'Open').click(); true")
            t1.wait(f"fetch('/api/current_experiment', {{headers: {{'X-Validator-View': sessionStorage.getItem('fh-view-id')}}}})"
                    f".then((r) => r.json()).then((d) => d.experiment === {json.dumps(b)})", "B loaded in tab 1", 120)
            t1.wait(f"!!{NOTE}", "note of A's integration", 60)
            check("loaded without a page reload", t1.js("window.__noReload === 1"))
            s = t1.state()
            check("tab 1 on B while A integrates: Integrate and Write as usual",
                  not s["stop"] and s["integrate"] and not s["write_disabled"], s)
            check("the note names A's integration", s["note"] == fa, s["note"])
            check("the note links to A", t1.js(f"{NOTE}.querySelector('a')?.textContent") == fa)
            t1.shot("integrate_two_2_B_while_A")
            t1.toolbar_shot("integrate_two_2_B_while_A_toolbar")

            # 3. B integrates too; a second run of B is refused
            t1.integrate()
            s = t1.state()
            check("tab 1, B integrating: Stop", s["stop"] and not s["integrate"], s)
            jobs = running_jobs(base)
            check("both jobs run", f"Integrate the boxes of {fa}" in jobs and f"Integrate the boxes of {fb}" in jobs, list(jobs))
            status, answer = t1.post("/api/annotate/integrate", {"experiment": fb, "range": "annotated"})
            check("a second integration of B: 409", status == 409, f"{status} {answer.get('error')}")
            status, answer = t1.post("/api/annotate/integrate/stop", {"experiment": fa})
            check("tab 1 (on B) cannot stop A: 409", status == 409 and f"Integrate the boxes of {fa}" in running_jobs(base),
                  f"{status} {answer}")
            t1.shot("integrate_two_3_B_running")

            # 4. tab 2 on A: its own Stop; it stops A only
            t2 = Tab.new(c, base)
            t2.go(a, FRAME_A)
            t2.wait(f"!!{NOTE}", "note of B's integration in tab 2", 60)
            s = t2.state()
            check("tab 2 on A: Stop (A's own), the note names B", s["stop"] and s["note"] == fb, s)
            check("two view ids", t1.view_id() != t2.view_id())
            t2.shot("integrate_two_4_tab2_A")
            t2.toolbar_shot("integrate_two_4_tab2_A_toolbar")
            t2.js(CONFIRM_YES)
            t2.js(f"({STOP}).click(); true")
            t2.wait(f"!({STOP}) && !!{INTEGRATE}", "A stopped in tab 2", 60)
            asked = t2.js("window.__asked")
            check("Stop asked about A by name", asked and (fa in asked[0] or a in asked[0]), asked)
            time.sleep(2)
            jobs = running_jobs(base)
            check("A's job ended, B's goes on", f"Integrate the boxes of {fa}" not in jobs and f"Integrate the boxes of {fb}" in jobs, list(jobs))
            s = t2.state()
            check("tab 2 on A after its Stop: Integrate, note still names B", s["integrate"] and not s["stop"] and s["note"] == fb, s)
            s = t1.state()
            check("tab 1 on B still shows Stop", s["stop"] and not s["integrate"], s)
            t1.wait(f"!{NOTE}", "tab 1's note of A gone once A's job ended", 30)
            check("tab 1's note of A gone once A's job ended", True)
            t2.shot("integrate_two_5_tab2_A_stopped")
            t1.shot("integrate_two_5_tab1_B_still_running")
            t1.toolbar_shot("integrate_two_5_tab1_B_still_running_toolbar")

            # 5. tab 1 stops B
            t1.js(CONFIRM_YES)
            t1.js(f"({STOP}).click(); true")
            t1.wait(f"!({STOP}) && !!{INTEGRATE}", "B stopped in tab 1", 60)
            time.sleep(2)
            check("nothing runs any more", not [k for k in running_jobs(base) if k.startswith("Integrate")], list(running_jobs(base)))
        finally:
            c.close()
    print(f"{sum(results)} of {len(results)} checks passed", flush=True)
    sys.exit(0 if results and all(results) else 1)


if __name__ == "__main__":
    main()
