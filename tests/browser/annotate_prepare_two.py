"""Prepare scenes is per experiment: headless Chrome, a private server on SCRATCH COPIES of two experiments, the real
make-identogram / auto-annotate-qc of $FLYHOSTEL_VALIDATION_ENV.

    FLYHOSTEL_VALIDATION_ENV=<env with make-identogram / auto-annotate-qc> \
        python tests/browser/annotate_prepare_two.py VIDEOS EXPERIMENT_A EXPERIMENT_B WORKDIR [--phone] [--no-sequential]

VIDEOS: a folder laid out as $FLYHOSTEL_VIDEOS holding the copies (refused under /flyhostel_data). Their
flyhostel/validation folders are written: the outputs of Prepare scenes (scene_qc.csv, the machine-QC csv, the tracking
export, movies/, logs/) are removed before each run. Run it with the python of the env to test. Checks, printing
PASS / FAIL:
1. tab 1 on A presses Prepare scenes: its button shows "Preparing scenes…", grayed out;
2. tab 2 on B (while A prepares): Prepare scenes enabled, a note names A; pressed, B's job runs alongside A's (both
   jobs running at the same time, each running one of its steps); tab 2's button grayed, tab 1's still; a second
   Prepare of A is refused (409); the scenes answer of each names the other as preparing elsewhere;
3. both jobs end done; each tab's button then reads "Prepare scenes again" and lists the scenes;
4. without --no-sequential: each experiment prepared again alone (through the API); every output file (scene_qc.csv,
   machine-QC csv, tracking feather, movies/*) identical, byte for byte, to the run at the same time.
Screenshots and file hashes in WORKDIR."""
import base64
import glob
import hashlib
import json
import os
import shutil
import sys
import time
import urllib.error
import urllib.request

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from idtrackerai_validator_server.experiments import to_flat, to_relpath  # noqa: E402

PHONE = "--phone" in sys.argv
SEQUENTIAL = "--no-sequential" not in sys.argv
args = [a for a in sys.argv[1:] if not a.startswith("--")]
VIDEOS, EXP_A, EXP_B, WORK = os.path.abspath(args[0]), args[1], args[2], os.path.abspath(args[3])
if os.path.realpath(VIDEOS).startswith("/flyhostel_data"):
    sys.exit("refused: VIDEOS is under /flyhostel_data (use a scratch copy)")
if not os.environ.get("FLYHOSTEL_VALIDATION_ENV"):
    sys.exit("set FLYHOSTEL_VALIDATION_ENV to the env with make-identogram / auto-annotate-qc to test")
os.makedirs(WORK, exist_ok=True)
os.environ["FLYHOSTEL_VIDEOS"] = VIDEOS
for var, sub in (("CONTINUITY_CACHE_DIR", "continuity"), ("ANNOTATE_PACK_CACHE", "pack"), ("QC_CACHE_DIR", "qc"),
                 ("LABEL_CHECK_CACHE", "label_check"), ("SCENE_SCORER_DIR", "scorer")):
    os.environ[var] = os.path.join(WORK, sub)
REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
os.environ["PYTHONPATH"] = REPO + os.pathsep + os.environ.get("PYTHONPATH", "")

from idtrackerai_validator_server.pe_record import Chrome, private_server  # noqa: E402

VIEW = (390, 844) if PHONE else (1600, 1000)
results = []
BUTTON = "document.querySelector('button[data-action=annotate-prepare]')"
NOTE = "document.querySelector('[data-preparing-elsewhere]')"


def check(name, ok, detail=""):
    results.append(bool(ok))
    print(("PASS " if ok else "FAIL ") + name + (f": {detail}" if detail else ""), flush=True)


def call(base, path, body=None, view=None):
    req = urllib.request.Request(base + path, data=json.dumps(body).encode() if body is not None else None,
                                 headers={"Content-Type": "application/json", **({"X-Validator-View": view} if view else {})})
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.loads(r.read())


def folder_of(experiment):
    folder = os.path.join(VIDEOS, to_relpath(experiment), "flyhostel", "validation")
    if os.path.realpath(folder).startswith("/flyhostel_data"):
        sys.exit(f"refused: {folder} resolves under /flyhostel_data")
    return folder


def clean(experiment):
    """the outputs of Prepare scenes removed (scratch copy): each run starts from the database alone"""
    folder = folder_of(experiment)
    for path in (glob.glob(os.path.join(folder, "scene_qc.csv")) + glob.glob(os.path.join(folder, "*_machine-qc-index-*.csv"))
                 + glob.glob(os.path.join(folder, "*_tracking_data.feather"))):
        os.remove(path)
    for sub in ("movies", "logs"):
        shutil.rmtree(os.path.join(folder, sub), ignore_errors=True)


def outputs(experiment):
    """{relative path: sha256} of what Prepare scenes writes"""
    folder = folder_of(experiment)
    paths = (glob.glob(os.path.join(folder, "scene_qc.csv")) + glob.glob(os.path.join(folder, "*_machine-qc-index-*.csv"))
             + glob.glob(os.path.join(folder, "*_tracking_data.feather"))
             + [p for p in glob.glob(os.path.join(folder, "movies", "**"), recursive=True) if os.path.isfile(p)])
    out = {}
    for path in sorted(paths):
        digest = hashlib.sha256()
        with open(path, "rb") as handle:
            for block in iter(lambda: handle.read(1 << 20), b""):
                digest.update(block)
        out[os.path.relpath(path, folder)] = digest.hexdigest()
    return out


class Tab:
    """One page of the browser, its own DevTools session (as annotate_integrate_two.py)"""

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
            "localStorage.setItem('fh-annotate-queue-open', 'false'); window.confirm = () => true; "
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
        self.send("Page.bringToFront")     # a page in the background draws nothing (headless Chrome throttles it)
        self.send("Page.navigate", {"url": f"{self.base}/?tab=annotate&experiment={to_flat(experiment)}&frame={frame}"})
        time.sleep(0.5)
        # a frame of the experiment on screen (its first scene's once its job ended and the scenes are listed)
        self.wait("(() => { const s = document.querySelector('section.bx-view'); return s && s.dataset.ready === '1'; })()",
                  f"{to_flat(experiment)} frame")
        self.wait(f"document.querySelector('.app-bar, header')?.textContent.includes({json.dumps(to_relpath(experiment))}) "
                  f"|| document.body.textContent.includes({json.dumps(to_relpath(experiment))})", f"{to_flat(experiment)} loaded")
        self.wait(f"!!{BUTTON}", "Prepare scenes button")
        time.sleep(1.5)     # the scenes' answer

    def view_id(self):
        return self.js("sessionStorage.getItem('fh-view-id')")

    def post(self, path, body):
        """POST through the page with its view id: [status, answer]"""
        return self.js(f"fetch({json.dumps(path)}, {{method: 'POST', headers: {{'Content-Type': 'application/json', "
                       f"'X-Validator-View': {json.dumps(self.view_id())}}}, body: {json.dumps(json.dumps(body))}}})"
                       ".then(async (r) => [r.status, await r.json()])")

    def button(self):
        return self.js(f"(() => {{ const b = {BUTTON}; return b && {{text: b.textContent.trim(), disabled: b.disabled, "
                       f"preparing: b.dataset.preparing, note: {NOTE}?.dataset.preparingElsewhere ?? null}}; }})()")

    def shot(self, name):
        self.send("Page.bringToFront")
        time.sleep(0.6)
        data = self.send("Page.captureScreenshot", {"format": "png"})
        path = os.path.join(WORK, name + ("_phone" if PHONE else "_desktop") + ".png")
        with open(path, "wb") as handle:
            handle.write(base64.b64decode(data["data"]))
        print("screenshot", path, flush=True)

    def toolbar_shot(self, name):
        """the Prepare scenes button and what is beside it, 2x"""
        self.send("Page.bringToFront")
        r = self.js(f"(() => {{ const b = {BUTTON}; b.scrollIntoView({{block: 'center'}}); const t = b.parentElement.getBoundingClientRect();"
                    " return [t.x + window.scrollX, t.y + window.scrollY, t.width, t.height]; })()")
        time.sleep(0.4)
        data = self.send("Page.captureScreenshot", {"format": "png", "clip": {"x": r[0], "y": r[1], "width": r[2], "height": r[3], "scale": 2}})
        path = os.path.join(WORK, name + ("_phone" if PHONE else "_desktop") + ".png")
        with open(path, "wb") as handle:
            handle.write(base64.b64decode(data["data"]))
        print("screenshot", path, flush=True)


def job_of(base, flat, before):
    for _ in range(80):
        job = next((j for j in call(base, "/api/jobs")["jobs"]
                    if j["id"] not in before and j["title"] == f"Prepare the scenes of {flat}"), None)
        if job:
            return job
        time.sleep(0.25)
    raise TimeoutError(f"no Prepare job of {flat}")


def wait_job(base, job_id, timeout=4 * 3600):
    t0 = time.time()
    while time.time() - t0 < timeout:
        job = call(base, f"/api/jobs/{job_id}")
        if job["status"] != "running":
            return job
        time.sleep(2)
    raise TimeoutError(job_id)


def first_frame(base, view):
    r = call(base, "/api/frame_range", view=view)
    return r["min_frame"] if r.get("min_frame") is not None else r["recording_min"]


def main():
    a, b = to_relpath(EXP_A), to_relpath(EXP_B)
    fa, fb = to_flat(a), to_flat(b)
    for experiment in (a, b):
        clean(experiment)
    hashes = {}
    with private_server(a, WORK) as base:
        call(base, "/api/load", {"experiment": fb}, "setup-b")
        frame_b = first_frame(base, "setup-b")
        call(base, "/api/load", {"experiment": fa}, "setup-a")
        frame_a = first_frame(base, "setup-a")
        c = Chrome(WORK, viewport=VIEW)
        try:
            tab1 = Tab(c, base)
            tab1.go(a, frame_a)
            state = tab1.button()
            check("A: Prepare scenes enabled before", state and not state["disabled"], state)
            before = {j["id"] for j in call(base, "/api/jobs")["jobs"]}
            t_a = time.time()
            tab1.js(f"{BUTTON}.click(); true")
            job_a = job_of(base, fa, before)
            tab1.wait(f"{BUTTON}.disabled", "A's button grayed")
            state = tab1.button()
            check("1. A preparing: its button grayed, Preparing scenes…",
                  state["disabled"] and state["text"] == "Preparing scenes…" and state["preparing"] == job_a["id"], state)
            tab1.toolbar_shot("prepare_two_1_A_preparing")

            tab2 = Tab.new(c, base)
            tab2.go(b, frame_b)
            state = tab2.button()
            check("2. B while A prepares: Prepare scenes enabled", not state["disabled"] and state["text"] == "Prepare scenes", state)
            check("2. B names A as preparing elsewhere", state["note"] == fa, state)
            tab2.shot("prepare_two_2_B_enabled_while_A_runs")
            tab2.toolbar_shot("prepare_two_2_B_enabled_while_A_runs_toolbar")
            before = {j["id"] for j in call(base, "/api/jobs")["jobs"]}
            t_b = time.time()
            tab2.js(f"{BUTTON}.click(); true")
            job_b = job_of(base, fb, before)
            tab2.wait(f"{BUTTON}.disabled", "B's button grayed")
            state = tab2.button()
            check("2. B preparing: its button grayed", state["disabled"] and state["preparing"] == job_b["id"], state)
            ja, jb = call(base, f"/api/jobs/{job_a['id']}"), call(base, f"/api/jobs/{job_b['id']}")
            both = ja["status"] == "running" and jb["status"] == "running"
            check("2. both jobs running at the same time", both,
                  f"A {ja['status']} {[i['status'] for i in ja['items']]}, B {jb['status']} {[i['status'] for i in jb['items']]}")
            check("2. A's button still grayed in tab 1", tab1.button()["disabled"], tab1.button())
            status, answer = tab1.post("/api/annotate/prepare", {"experiment": fa, "force": True})
            check("2. a second Prepare of A refused (409, its job)", status == 409 and answer.get("job", {}).get("id") == job_a["id"],
                  f"{status} {answer.get('error')}")
            scenes_a = call(base, "/api/annotate/scenes", view=tab1.view_id())
            scenes_b = call(base, "/api/annotate/scenes", view=tab2.view_id())
            check("2. scenes answers: own job and the other's",
                  (scenes_a["preparing"] or {}).get("id") == job_a["id"] and (scenes_b["preparing"] or {}).get("id") == job_b["id"]
                  and [e["experiment"] for e in scenes_a["preparing_elsewhere"]] == [fb]
                  and [e["experiment"] for e in scenes_b["preparing_elsewhere"]] == [fa],
                  f"A elsewhere {[e['experiment'] for e in scenes_a['preparing_elsewhere']]}, B elsewhere {[e['experiment'] for e in scenes_b['preparing_elsewhere']]}")
            time.sleep(3)
            ja, jb = call(base, f"/api/jobs/{job_a['id']}"), call(base, f"/api/jobs/{job_b['id']}")
            print("A items", [(i["name"], i["status"], i.get("stage")) for i in ja["items"]],
                  "B items", [(i["name"], i["status"], i.get("stage")) for i in jb["items"]], flush=True)
            tab2.shot("prepare_two_3_B_preparing")
            tab1.go(a, frame_a)      # opened again: tab 1's note now names B too (read with the scenes)
            state = tab1.button()
            if call(base, f"/api/jobs/{job_a['id']}")["status"] == "running":
                check("2. tab 1 after a reload: A grayed (its running job), B named", state["disabled"] and state["note"] == fb, state)
            else:
                check("2. tab 1 after a reload (A done meanwhile): A enabled, B named", not state["disabled"] and state["note"] == fb, state)
            tab1.shot("prepare_two_3_A_preparing_B_named")

            done_a = done_b = None
            while done_a is None or done_b is None:
                ja, jb = call(base, f"/api/jobs/{job_a['id']}"), call(base, f"/api/jobs/{job_b['id']}")
                if done_a is None and ja["status"] != "running":
                    done_a = (ja, time.time() - t_a)
                if done_b is None and jb["status"] != "running":
                    done_b = (jb, time.time() - t_b)
                time.sleep(2)
            for name, (job, took) in (("A", done_a), ("B", done_b)):
                check(f"3. {name}'s job done", job["status"] == "done",
                      f"{took:.0f} s, {job['result'].get('scenes') if job.get('result') else None} scenes, {job.get('error')}")
            for tab, experiment in ((tab1, a), (tab2, b)):
                tab.wait(f"!{BUTTON}.disabled", "button enabled again", timeout=60)
                state = tab.button()
                check(f"3. {to_flat(experiment)}: Prepare scenes again, enabled", state["text"] == "Prepare scenes again" and not state["disabled"], state)
            tab2.shot("prepare_two_4_B_done")
            tab1.shot("prepare_two_4_A_done")
            for experiment, (job, took) in ((a, done_a), (b, done_b)):
                hashes[("concurrent", to_flat(experiment))] = {"files": outputs(experiment), "seconds": round(took),
                                                                "scenes": job["result"].get("scenes")}
        finally:
            c.close()

        if SEQUENTIAL:
            for experiment in (a, b):
                clean(experiment)
                view = "sequential-" + to_flat(experiment)
                call(base, "/api/load", {"experiment": to_flat(experiment)}, view)
                t0 = time.time()
                job = call(base, "/api/annotate/prepare", {"experiment": to_flat(experiment)}, view)
                job = wait_job(base, job["id"])
                hashes[("alone", to_flat(experiment))] = {"files": outputs(experiment), "seconds": round(time.time() - t0),
                                                          "scenes": (job.get("result") or {}).get("scenes")}
                check(f"4. {to_flat(experiment)} prepared alone: done", job["status"] == "done",
                      f"{time.time() - t0:.0f} s, {(job.get('result') or {}).get('scenes')} scenes")
            for experiment in (a, b):
                flat = to_flat(experiment)
                together, alone = hashes[("concurrent", flat)], hashes[("alone", flat)]
                differ = sorted(k for k in set(together["files"]) | set(alone["files"])
                                if together["files"].get(k) != alone["files"].get(k))
                check(f"4. {flat}: outputs at the same time = alone", together["files"] and not differ,
                      f"{len(together['files'])} files compared, {len(differ)} differ {differ[:5]}; "
                      f"{together['scenes']} / {alone['scenes']} scenes; {together['seconds']} s together, {alone['seconds']} s alone")
    with open(os.path.join(WORK, "prepare_two_hashes.json"), "w") as handle:
        json.dump({f"{k[0]}:{k[1]}": v for k, v in hashes.items()}, handle, indent=1)
    print(f"{sum(results)} / {len(results)} PASS", flush=True)
    sys.exit(0 if all(results) else 1)


if __name__ == "__main__":
    main()
