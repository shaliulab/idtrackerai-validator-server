"""Drive exchange tab with an experiment whose manifest Drive does not answer for (the annotator's report of
2026-12-16: one slow `rclone cat …/manifest.json` timed out after 60 s and failed the whole tab). Self-contained:
a scratch $FLYHOSTEL_VIDEOS with a synthetic experiment (tests/test_conflict_video.make_experiment) that is an
annotator's copy, a fake Drive (local folder, real rclone behind a wrapper that hangs on the slow manifest), a
scratch server started with PYTHON (e.g. a venv with the release installed with pip, not editable), headless Chrome:

    python tests/browser/exchange_listing.py OUTDIR [--python PYTHON] [--phone]

PASS / FAIL lines:
1. the listing shows every experiment: the slow one as a row with its error and Retry, the others with their
   problems ("3 to fix" / "none sent"); the loaded experiment's card says its manifest was not read;
2. Drive answers again: Retry reads the row (no reload);
3. Check for updates of the loaded copy works and brings the publisher's problems list.
Screenshots in OUTDIR. Never touches a real Drive remote or $FLYHOSTEL_VIDEOS."""
import base64
import json
import os
import shutil
import socket
import sqlite3
import subprocess
import sys
import tempfile
import time
import urllib.request

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
sys.path.insert(0, ROOT)
from idtrackerai_validator_server.pe_record import Chrome  # noqa: E402
from tests import test_exchange_listing as fixture  # noqa: E402
from tests.test_conflict_video import make_experiment, EXPERIMENT, FLAT  # noqa: E402

argv = sys.argv[1:]
PHONE = "--phone" in argv
PYTHON = sys.executable
if "--python" in argv:
    PYTHON = argv[argv.index("--python") + 1]
    del argv[argv.index("--python"):argv.index("--python") + 2]
OUT = os.path.abspath([a for a in argv if not a.startswith("--")][0])
os.makedirs(OUT, exist_ok=True)
VIEW = (390, 844) if PHONE else (1600, 1000)
results = []


def check(name, ok, detail=""):
    results.append(bool(ok))
    print(("PASS " if ok else "FAIL ") + name + (f": {detail}" if detail else ""), flush=True)


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def call(base, path, body=None):
    req = urllib.request.Request(base + path, data=None if body is None else json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as r:
        return json.loads(r.read())


def main():
    work = tempfile.mkdtemp(prefix="xc_listing_browser_")
    videos, drive = os.path.join(work, "videos"), os.path.join(work, "drive")
    basedir = os.path.join(videos, EXPERIMENT)
    db = make_experiment(basedir)
    with sqlite3.connect(db) as con:        # what the server reads at start that the unit test's recording lacks
        con.executemany("INSERT INTO METADATA VALUES (?, ?)", [
            ("idtrackerai_conf", json.dumps({"_number_of_animals": {"value": 3}})), ("framerate", "10"),
            ("chunksize", "300"), ("ethoscope_metadata", "identity,reference_hour\n1,12\n2,12\n3,12\n")])
    with open(os.path.join(basedir, "bundle.json"), "w") as handle:     # a minimal bundle, as the annotator's copy
        json.dump({"format": 1, "kind": "minimal", "experiment": FLAT, "created_at": time.time(), "n_scenes": 1,
                   "frames": 600, "first_frame": 0, "has_contours": False}, handle)
    with open(os.path.join(videos, "index.txt"), "w") as handle:
        handle.write(f"./{EXPERIMENT}/{FLAT}.db\n")
    # the fake Drive: the fixture's experiments, plus the loaded one published with a problems list
    lister = fixture.Listing("test_cat_json")
    lister.drive = drive
    for flat, problems in ((fixture.WITH, fixture.problems_doc(3)), (fixture.WITHOUT, None), (fixture.SLOW, None),
                           (FLAT, fixture.problems_doc(2))):
        lister.publish(flat, problems)
    wrapper = os.path.join(work, "rclone")
    with open(wrapper, "w") as handle:
        handle.write(fixture.WRAPPER % shutil.which("rclone"))
    os.chmod(wrapper, 0o755)
    with open(os.path.join(basedir, "flyhostel", "validation", "exchange.json"), "w") as handle:
        json.dump({"role": "annotator", "experiment": FLAT, "kind": "minimal", "downloaded_at": time.time() - 3600,
                   "published_at": 0, "publisher": "antonio", "base_rowid": 0, "pulled_rowid": 0}, handle)
    # an rclone remote of its own (an alias of the folder), as the annotator's Drive remote: the tab lists only
    # a remote that rclone knows
    rclone_config = os.path.join(work, "rclone.conf")
    with open(rclone_config, "w") as handle:
        handle.write(f"[fakedrive]\ntype = alias\nremote = {drive}\n")
    config = os.path.join(work, "exchange.json")
    with open(config, "w") as handle:
        json.dump({"remote": "fakedrive:", "annotator": "manasvi"}, handle)
    port = free_port()
    env = dict(os.environ, FLYHOSTEL_VIDEOS=videos, VALIDATOR_EXPERIMENT=EXPERIMENT, BACKEND_PORT=str(port),
               RCLONE=wrapper, RCLONE_CONFIG=rclone_config, EXCHANGE_CONFIG=config, EXCHANGE_CACHE=os.path.join(work, "cache"),
               EXCHANGE_READ_TIMEOUT_S="2", SLOW_PATTERN=f"{fixture.SLOW}/manifest", SLOW_SECONDS="600",
               SLOW_COUNT=os.path.join(work, "count"), VALIDATOR_NO_BROWSER="1")
    for k in ("VALIDATOR_USERNAME", "VALIDATOR_PASSWORD", "VALIDATOR_CERTFILE", "VALIDATOR_KEYFILE"):
        env.pop(k, None)
    app = subprocess.check_output([PYTHON, "-s", "-c", "import importlib.util as u; print(u.find_spec('idtrackerai_validator_server.app').origin)"],
                                  env=env, cwd=work, text=True).strip()
    print("server:", app, flush=True)
    server = subprocess.Popen([PYTHON, "-s", app, "--port", str(port), "--host", "127.0.0.1"], env=env, cwd=work, stdout=open(os.path.join(OUT, "server.log"), "w"),
                              stderr=subprocess.STDOUT)
    base = f"http://127.0.0.1:{port}"
    chrome = None
    try:
        for _ in range(120):
            try:
                call(base, "/api/health")
                break
            except Exception:
                time.sleep(1)
        chrome = Chrome(OUT, viewport=VIEW)
        chrome.open_page(VIEW)
        if PHONE:
            chrome.send("Emulation.setDeviceMetricsOverride", {"width": 390, "height": 844, "deviceScaleFactor": 3, "mobile": True})
        chrome.send("Page.addScriptToEvaluateOnNewDocument", {"source": "localStorage.setItem('fh-console-open', 'true');"})

        def js(code):
            return chrome.evaluate(code, await_promise=True)

        def wait(code, what, timeout=120):
            t0 = time.time()
            while time.time() - t0 < timeout:
                value = js(code)
                if value:
                    return value
                time.sleep(0.25)
            raise TimeoutError(what)

        def shot(name):
            data = chrome.send("Page.captureScreenshot", {"format": "png", "captureBeyondViewport": True,
                                                          "clip": {"x": 0, "y": 0, "width": VIEW[0], "scale": 1,
                                                                   "height": js("document.documentElement.scrollHeight")}})
            path = os.path.join(OUT, name + ("_phone" if PHONE else "") + ".png")
            with open(path, "wb") as handle:
                handle.write(base64.b64decode(data["data"]))
            print("screenshot", path, flush=True)

        chrome.send("Page.navigate", {"url": f"{base}/?tab=annotate&experiment={FLAT}"})
        wait("!!document.querySelector('button.tab')", "tabs")
        js("[...document.querySelectorAll('button.tab')].find((b) => b.textContent.trim().startsWith('Drive exchange')).click(); true")
        started = time.time()
        wait(f"!!document.querySelector('tr[data-xc-row=\"{fixture.WITH}\"]')", "listing", timeout=200)
        rows = js("[...document.querySelectorAll('tr[data-xc-row]')].map((r) => [r.dataset.xcRow, r.dataset.xcError || '', "
                  "r.querySelector('[data-xc-problems-n]')?.dataset.xcProblemsN ?? '', r.textContent])")
        by = {r[0]: r for r in rows}
        print(f"listed in {time.time() - started:.1f} s", flush=True)
        check("every experiment listed", set(by) == {fixture.WITH, fixture.WITHOUT, fixture.SLOW, FLAT}, sorted(by))
        check("slow experiment: its own error row", by.get(fixture.SLOW, [None, ""])[1] == "timeout"
              and "did not answer" in by[fixture.SLOW][3], by.get(fixture.SLOW))
        check("problems sent: 3 to fix", by.get(fixture.WITH, [0, 0, ""])[2] == "3")
        check("no problems sent: none sent, not an error", by.get(fixture.WITHOUT, [0, "x", ""])[1:3] == ["", "none"])
        check("header counts the experiments not read", js("document.querySelector('[data-xc-failed]')?.dataset.xcFailed") == "1")
        shot("listing_with_slow_experiment")

        # Drive answers again: Retry
        # the server's wrapper reads SLOW_PATTERN from its env: the wrapper itself is changed
        with open(wrapper) as handle:
            text = handle.read()
        with open(wrapper, "w") as handle:
            handle.write(text.replace('case "$*" in', 'SLOW_PATTERN=nothing-is-slow-now\ncase "$*" in', 1))
        js(f"document.querySelector('tr[data-xc-row=\"{fixture.SLOW}\"] [data-action=xc-retry]').click(); true")
        wait(f"(() => {{ const r = document.querySelector('tr[data-xc-row=\"{fixture.SLOW}\"]'); return r && !r.dataset.xcError; }})()",
             "retry", timeout=60)
        check("Retry reads the experiment once Drive answers",
              js(f"document.querySelector('tr[data-xc-row=\"{fixture.SLOW}\"] [data-xc-problems-n]')?.dataset.xcProblemsN") == "none")
        check("no experiment left unread", not js("!!document.querySelector('[data-xc-failed]')"))

        # Check for updates of the loaded copy brings the problems list (job: wait for the merge plan)
        js("[...document.querySelectorAll('button')].find((b) => b.textContent.includes('Check for updates')).click(); true")
        wait("[...document.querySelectorAll('button')].some((b) => b.textContent.includes('Apply: take'))", "merge plan", timeout=120)
        local = call(base, f"/api/exchange/local?experiment={FLAT}")
        check("Check for updates brings the publisher's problems", (local.get("problems") or {}).get("n_items") == 2,
              local.get("problems"))
        shot("after_check_for_updates")
    finally:
        if chrome:
            chrome.close()
        server.terminate()
        server.wait(20)
        shutil.rmtree(work, ignore_errors=True)
    print(f"{sum(results)} of {len(results)} passed", flush=True)
    sys.exit(0 if all(results) else 1)


if __name__ == "__main__":
    main()
