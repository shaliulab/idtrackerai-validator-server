"""Annotate tab in headless Chrome: Prepare scenes end to end on a SCRATCH COPY of an experiment.

    FLYHOSTEL_VALIDATION_ENV=<env with make-identogram / auto-annotate-qc> \
        python tests/browser/annotate_prepare.py VIDEOS EXPERIMENT WORKDIR [--phone]

VIDEOS: a folder laid out as $FLYHOSTEL_VIDEOS holding the copy (refused under /flyhostel_data). Its
flyhostel/validation folder is written (scene_qc.csv, the scenes' csv / manifests, the tracking export; an existing
scene_qc.csv is made again through "Prepare scenes again"). Caches and screenshots in WORKDIR. Run it with the python of
the env to test (the private server is started with it). Checks, printing PASS / FAIL lines and the times:
1. the Prepare scenes button starts the job, which ends done (time from the click);
2. make-identogram got --no-videos (unless PREPARE_VIDEOS=1) and wrote no mp4 but for the scenes reaching outside the
   recording; with PREPARE_VIDEOS=1 one mp4 per scene;
3. /api/annotate/scenes then lists scene_qc.csv's scenes, as many as the job counted;
4. the scene list of the tab shows them (first row = first scene; time from the job's end), and the first opens."""
import glob
import json
import os
import sys
import time
import urllib.request

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from idtrackerai_validator_server.experiments import to_flat, to_relpath  # noqa: E402

PHONE = "--phone" in sys.argv
args = [a for a in sys.argv[1:] if not a.startswith("--")]
VIDEOS, EXP, WORK = os.path.abspath(args[0]), args[1], os.path.abspath(args[2])
if os.path.realpath(VIDEOS).startswith("/flyhostel_data"):
    sys.exit("refused: VIDEOS is under /flyhostel_data (use a scratch copy)")
os.makedirs(WORK, exist_ok=True)
os.environ["FLYHOSTEL_VIDEOS"] = VIDEOS
for var, sub in (("CONTINUITY_CACHE_DIR", "continuity"), ("ANNOTATE_PACK_CACHE", "pack"), ("QC_CACHE_DIR", "qc"),
                 ("LABEL_CHECK_CACHE", "label_check"), ("SCENE_SCORER_DIR", "scorer")):
    os.environ[var] = os.path.join(WORK, sub)
REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
os.environ["PYTHONPATH"] = REPO + os.pathsep + os.environ.get("PYTHONPATH", "")

from idtrackerai_validator_server.pe_record import Chrome, private_server  # noqa: E402

FLAT = to_flat(EXP)
FOLDER = os.path.join(VIDEOS, to_relpath(EXP), "flyhostel", "validation")
if os.path.realpath(FOLDER).startswith("/flyhostel_data"):
    sys.exit("refused: the validation folder resolves under /flyhostel_data")
VIDEOS_KEPT = os.environ.get("PREPARE_VIDEOS", "0") == "1"
VIEW = (390, 844) if PHONE else (1600, 1000)
results = []
SETUP = """(() => { window.confirm = () => true; window.addEventListener('beforeunload', (e) => e.stopImmediatePropagation(), true);
  if (location.protocol.startsWith('http')) { for (const k of ['fh-annotate-queue-open', 'fh-console-open']) localStorage.setItem(k, 'false'); } })()"""


def check(name, ok, detail=""):
    results.append(bool(ok))
    print(("PASS " if ok else "FAIL ") + name + (f": {detail}" if detail else ""), flush=True)


def get(base, path):
    with urllib.request.urlopen(base + path, timeout=600) as r:
        return json.loads(r.read())


def main():
    with private_server(to_relpath(EXP), WORK) as base:
        c = Chrome(WORK, viewport=VIEW)
        c.open_page(VIEW)
        if PHONE:
            c.send("Emulation.setDeviceMetricsOverride", {"width": 390, "height": 844, "deviceScaleFactor": 2, "mobile": True})
            c.send("Emulation.setTouchEmulationEnabled", {"enabled": True, "maxTouchPoints": 5})
        c.send("Page.addScriptToEvaluateOnNewDocument", {"source": SETUP})

        def js(code):
            return c.evaluate(code, await_promise=True)

        def wait(code, what, timeout=600):
            t0 = time.time()
            while time.time() - t0 < timeout:
                v = js(code)
                if v:
                    return v
                time.sleep(0.5)
            raise TimeoutError(what)

        def shot(name):
            import base64
            data = c.send("Page.captureScreenshot", {"format": "png"})
            path = os.path.join(WORK, name + ("_phone" if PHONE else "_desktop") + ".png")
            with open(path, "wb") as handle:
                handle.write(base64.b64decode(data["data"]))
            print("screenshot", path, flush=True)

        button = ("[...document.querySelectorAll('button')].find((b) => /^Prepare scenes( again)?$/.test(b.textContent.trim()) "
                  "&& !b.disabled)")
        try:
            frame = get(base, "/api/frame_range")["min_frame"]   # the link opens the tab with a frame
            c.send("Page.navigate", {"url": f"{base}/?tab=annotate&experiment={FLAT}&frame={frame}"})
            wait(f"!!({button})", "Prepare scenes button", timeout=120)
            shot("prepare_before")
            jobs_before = {j["id"] for j in get(base, "/api/jobs")["jobs"]}
            t0 = time.time()
            js(f"(() => {{ const b = {button}; b.scrollIntoView({{block: 'center'}}); b.click(); return true; }})()")
            job = None
            while job is None and time.time() - t0 < 60:
                job = next((j for j in get(base, "/api/jobs")["jobs"]
                            if j["id"] not in jobs_before and j["title"] == f"Prepare the scenes of {FLAT}"), None)
                time.sleep(0.5)
            check("the button started the job", job is not None)
            while job["status"] == "running":
                time.sleep(2)
                job = get(base, f"/api/jobs/{job['id']}")
            t_job = time.time() - t0
            steps = (job.get("result") or {}).get("steps", [])
            for step in steps:
                print(f"  {step['command']}: exit {step['exit_code']}", flush=True)
            check("job done", job["status"] == "done", f"{job['status']} {job.get('error') or ''} in {t_job:.0f} s")
            make = next((s for s in steps if "make-identogram" in s["command"]), None)
            mp4 = glob.glob(os.path.join(FOLDER, "movies", "*.mp4"))
            csvs = glob.glob(os.path.join(FOLDER, "movies", "*.mp4.csv"))
            if VIDEOS_KEPT:
                check("PREPARE_VIDEOS=1: make-identogram made the videos", make and "--no-videos" not in make["command"]
                      and len(mp4) == len(csvs), f"{len(mp4)} mp4 for {len(csvs)} scenes")
            else:
                check("make-identogram --no-videos", make and "--no-videos" in make["command"])
                check("no mp4 but for scenes reaching outside the recording", len(mp4) <= 2 and len(csvs) > 0,
                      f"{len(mp4)} mp4 for {len(csvs)} scenes")
            info = get(base, "/api/annotate/scenes")
            n = job["result"].get("scenes")
            check("/api/annotate/scenes lists scene_qc.csv's scenes", (info.get("source") or {}).get("kind") == "scene_qc"
                  and n and len(info["scenes"]) >= n, f"source {info.get('source')}, {len(info['scenes'])} scenes listed, job counted {n}")
            t1 = time.time()
            first = info["scenes"][0]["start"]
            rows = wait("(() => { const r = document.querySelectorAll('table.bx-scenes tbody tr'); "
                        "return r.length ? [r.length, r[0].children[1].textContent] : null; })()", "scene rows", timeout=120)
            t_list = time.time() - t1
            check("the tab lists the scenes", rows and rows[1].replace(",", "").replace(".", "").replace("\u202f", "")
                  .replace(" ", "") == str(first), f"{rows[0]} rows shown, first {rows[1]} (API {first}), {t_list:.1f} s after the job")
            js("(() => { document.querySelector('table.bx-scenes tbody tr').click(); return true; })()")
            wait("(() => { const s = document.querySelector('section.bx-view'); return s && s.dataset.ready === '1' "
                 "&& Number(s.dataset.frame) >= 0; })()", "first scene opens", timeout=300)
            check("the first scene opens", True, js("document.querySelector('section.bx-view').dataset.frame"))
            shot("prepare_after")
            print(f"TIMES job {t_job:.1f} s, scenes listed {t_list:.1f} s after it", flush=True)
        finally:
            c.close()
    print("ALL PASS" if all(results) else "SOME FAILED", flush=True)
    sys.exit(0 if all(results) else 1)


if __name__ == "__main__":
    main()
