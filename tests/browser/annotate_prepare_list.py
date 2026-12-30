"""The Annotate tab's Prepare scenes card (every group experiment without scenes, one button each) and the tab's order:
headless Chrome, a private server on a SCRATCH COPY of one experiment.

    python tests/browser/annotate_prepare_list.py VIDEOS EXPERIMENT WORKDIR [--phone]

VIDEOS: a folder laid out as $FLYHOSTEL_VIDEOS holding the copy (refused under /flyhostel_data). Placeholder experiments
(databases of one byte, unreadable: they stay listed; VALIDATED's holds empty validated tables) and index.txt are written in it, and EXPERIMENT's
scene_qc.csv is removed. make-identogram / auto-annotate-qc are fakes made in WORKDIR, waiting for a file `release` in
the validation folder. Checks, printing PASS / FAIL:
1. the frame is on screen while the list is still being read (its answer held back LIST_DELAY_S);
2. order: toolbar and frame first, then Prepare scenes, the validation queue (and the pre-download once there are scenes);
3. one enabled button per group experiment without scenes; no experiment of one animal, none with scenes, none validated;
4. two started from the card: only their buttons grayed, both jobs run at once, the loaded one's toolbar button is grayed too;
5. one ends: it leaves the list without a page reload, the other stays preparing; one that fails says so and can start again;
6. the loaded one ends: its scenes are listed in the tab;
7. the page does not scroll sideways. Screenshots in WORKDIR."""
import json
import os
import shutil
import sqlite3
import stat
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from idtrackerai_validator_server.experiments import VALIDATED_TABLES, to_flat, to_relpath  # noqa: E402

PHONE = "--phone" in sys.argv
args = [a for a in sys.argv[1:] if not a.startswith("--")]
if len(args) != 3:
    sys.exit(__doc__)
VIDEOS, EXPERIMENT, WORK = os.path.abspath(args[0]), args[1], os.path.abspath(args[2])
if os.path.realpath(VIDEOS).startswith("/flyhostel_data"):
    sys.exit("refused: VIDEOS is under /flyhostel_data (use a scratch copy)")
os.makedirs(WORK, exist_ok=True)
FAKE_ENV = os.path.join(WORK, "fake_env")
os.environ.update(FLYHOSTEL_VIDEOS=VIDEOS, FLYHOSTEL_VALIDATION_ENV=FAKE_ENV)
for var, sub in (("CONTINUITY_CACHE_DIR", "continuity"), ("ANNOTATE_PACK_CACHE", "pack"), ("QC_CACHE_DIR", "qc"),
                 ("LABEL_CHECK_CACHE", "label_check"), ("SCENE_SCORER_DIR", "scorer")):
    os.environ[var] = os.path.join(WORK, sub)
os.environ["ANNOTATE_QUEUE_FILE"] = os.path.join(WORK, "queue.json")
REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
os.environ["PYTHONPATH"] = REPO + os.pathsep + os.environ.get("PYTHONPATH", "")

from idtrackerai_validator_server.pe_record import Chrome, private_server  # noqa: E402
import base64  # noqa: E402

LIST_DELAY_S = 8
VIEW = (390, 844) if PHONE else (1600, 1000)
LOADED = to_flat(EXPERIMENT)
OTHER, FAILS = "FlyHostel8_12X_2026-12-28_12-00-00", "FlyHostel8_18X_2026-12-29_12-00-00"
PREPARED, SINGLE = "FlyHostel8_3X_2026-12-27_12-00-00", "FlyHostel8_1X_2026-12-26_12-00-00"
VALIDATED = "FlyHostel8_6X_2026-12-25_12-00-00"
MORE = [f"FlyHostel{1 + i % 4}_{(2, 3, 4, 6, 8)[i % 5]}X_2026-0{1 + i % 9}-{10 + i % 18}_{10 + i % 9}-00-00" for i in range(60)]
FAKE_IDENTOGRAM = """#!/bin/sh
[ "$1" = "--help" ] && { echo "--no-videos"; exit 0; }
folder=""
while [ $# -gt 0 ]; do [ "$1" = "--folder" ] && folder="$2"; shift; done
echo "Loading:  50%|##   | 1/2"
i=0
while [ ! -e "$folder/release" ] && [ $i -lt 2400 ]; do sleep 0.05; i=$((i+1)); done
"""
FAKE_QC = """#!/bin/sh
folder=""
while [ $# -gt 0 ]; do [ "$1" = "--folder" ] && folder="$2"; shift; done
[ -e "$folder/fail" ] && { rm "$folder/fail"; echo "ValueError: made to fail"; exit 3; }
printf 'scene_start,length,pass,maintains_id\\nFRAME,5,False,False\\n' > "$folder/scene_qc.csv"
"""
results = []


def check(name, ok, detail=""):
    results.append(bool(ok))
    print(("PASS " if ok else "FAIL ") + name + (f": {detail}" if detail != "" else ""), flush=True)


def folder_of(experiment):
    return os.path.join(VIDEOS, to_relpath(experiment), "flyhostel", "validation")


def touch(experiment, name):
    os.makedirs(folder_of(experiment), exist_ok=True)
    open(os.path.join(folder_of(experiment), name), "w").close()


def setup(frame):
    for experiment in [OTHER, FAILS, PREPARED, SINGLE] + MORE:
        shutil.rmtree(folder_of(experiment), ignore_errors=True)
        os.makedirs(os.path.join(VIDEOS, to_relpath(experiment)), exist_ok=True)
        path = os.path.join(VIDEOS, to_relpath(experiment), experiment + ".db")
        if not os.path.exists(path):
            with open(path, "w") as handle:
                handle.write("x")
    os.makedirs(os.path.join(VIDEOS, to_relpath(VALIDATED)), exist_ok=True)
    con = sqlite3.connect(os.path.join(VIDEOS, to_relpath(VALIDATED), VALIDATED + ".db"))
    for table in VALIDATED_TABLES:
        con.execute(f"CREATE TABLE IF NOT EXISTS {table} (id INTEGER)")
    con.commit()
    con.close()
    shutil.rmtree(folder_of(LOADED), ignore_errors=True)
    touch(PREPARED, "scene_qc.csv")
    touch(FAILS, "fail")
    with open(os.path.join(VIDEOS, "index.txt"), "w") as handle:
        for experiment in [LOADED, OTHER, FAILS, PREPARED, SINGLE, VALIDATED] + MORE:
            handle.write(f"./{to_relpath(experiment)}/{experiment}.db\n")
    os.makedirs(os.path.join(FAKE_ENV, "bin"), exist_ok=True)
    for name, text in (("make-identogram", FAKE_IDENTOGRAM), ("auto-annotate-qc", FAKE_QC.replace("FRAME", str(frame)))):
        path = os.path.join(FAKE_ENV, "bin", name)
        with open(path, "w") as handle:
            handle.write(text)
        os.chmod(path, os.stat(path).st_mode | stat.S_IEXEC)


def main():
    import glob
    chunks = sorted(int(os.path.basename(p)[:6]) for p in glob.glob(os.path.join(VIDEOS, to_relpath(LOADED), "[0-9]" * 6 + ".mp4")))
    with open(os.path.join(VIDEOS, to_relpath(LOADED), "metadata.yaml")) as handle:
        chunksize = next(int(float(line.split(":")[1])) for line in handle if line.strip().startswith("chunksize:"))
    frame = chunks[0] * chunksize + 1000
    setup(frame)
    with private_server(to_relpath(LOADED), WORK) as base:
        c = Chrome(WORK, viewport=VIEW)
        try:
            c.open_page(viewport=VIEW)
            c.send("Emulation.setDeviceMetricsOverride", {"width": VIEW[0], "height": VIEW[1],
                                                          "deviceScaleFactor": 2 if PHONE else 1, "mobile": PHONE})
            c.send("Page.addScriptToEvaluateOnNewDocument", {"source": """
              if (location.protocol.startsWith('http')) {
                localStorage.setItem('fh-console-open', 'false');
                window.confirm = () => true; window.__lists = 0;
                const open = XMLHttpRequest.prototype.open, send = XMLHttpRequest.prototype.send;
                XMLHttpRequest.prototype.open = function (m, url, ...r) { this.__url = url; return open.call(this, m, url, ...r); };
                XMLHttpRequest.prototype.send = function (...a) {
                  if (String(this.__url).includes('/annotate/unprepared') && window.__lists++ === 0)
                    setTimeout(() => send.apply(this, a), %d); else send.apply(this, a); };
              }""" % (LIST_DELAY_S * 1000)})

            def js(code):
                return c.evaluate(code, await_promise=True)

            def wait(code, what, timeout=25):
                t0 = time.time()
                while time.time() - t0 < timeout:
                    v = js(code)
                    if v:
                        return v
                    time.sleep(0.2)
                raise TimeoutError(what)

            def shot(name):
                time.sleep(0.5)
                path = os.path.join(WORK, f"prepare_list_{name}_{'phone' if PHONE else 'desktop'}.png")
                with open(path, "wb") as handle:
                    handle.write(base64.b64decode(c.send("Page.captureScreenshot", {"format": "png"})["data"]))
                print("screenshot", path, flush=True)

            def rows():
                """{experiment: button disabled}"""
                return dict(js("[...document.querySelectorAll('[data-prepare-row]')].map((r) => "
                               "[r.dataset.prepareRow, r.querySelector('[data-action=prepare-one]').disabled])"))

            def row(experiment):
                return f"document.querySelector('[data-prepare-row={experiment}]')"

            def press(experiment):
                js(f"{row(experiment)}.querySelector('[data-action=prepare-one]').click(); true")

            toolbar = "document.querySelector('button[data-action=annotate-prepare]')"
            c.send("Page.navigate", {"url": f"{base}/?tab=annotate&experiment={LOADED}&frame={frame}"})
            wait("document.querySelector('section.bx-view')?.dataset.ready === '1'", "the frame")
            check("1. the frame is on screen while the list is read", js("document.querySelector('.ps')?.dataset.prepareList === ''"),
                  js("document.querySelector('.ps .ov-count')?.textContent"))
            tops = js("[...['section.bx-view', '.ps', '.vq']].map((s) => document.querySelector(s).getBoundingClientRect().top + window.scrollY)")
            check("2. frame, Prepare scenes, validation queue from top to bottom",
                  tops == sorted(tops) and js(f"{toolbar}.getBoundingClientRect().top + window.scrollY") < tops[0], tops)
            if not PHONE:
                check("2. the frame's buttons are above the console", js(
                    "document.querySelector('.sl-main').getBoundingClientRect().bottom + 26 <= window.innerHeight"),
                    js("document.querySelector('.sl-main').getBoundingClientRect().bottom"))
            shot("1_top")

            wait("document.querySelector('.ps')?.dataset.prepareList > 0", "the list")
            js("document.querySelector('.ps').scrollIntoView(); true")
            listed = rows()
            check("3. every group experiment neither prepared nor validated, and only those", set(listed) == {LOADED, OTHER, FAILS, *MORE},
                  f"{len(listed)} listed")
            check("3. every button enabled", not any(listed.values()))
            shot("2_list")

            press(OTHER)
            press(LOADED)
            press(FAILS)
            busy = {OTHER, LOADED, FAILS}
            wait(f"document.querySelectorAll('[data-prepare-row][data-preparing=\"1\"]').length === 3 && {toolbar}.disabled", "three preparing")
            time.sleep(5)      # the list read again meanwhile
            now = rows()
            check("4. only the buttons pressed are grayed", {e for e, d in now.items() if d} == busy)
            check("4. all their jobs run at once", js("fetch('/api/jobs').then((r) => r.json()).then((d) => d.jobs.filter((j) => "
                                                      "j.status === 'running' && j.items[0].status === 'running').length)") == 3)
            check("4. toolbar button of the loaded one grayed, the others named beside it",
                  js(f"{toolbar}.disabled") and set(js("document.querySelector('[data-preparing-elsewhere]').dataset.preparingElsewhere").split(",")) == {OTHER, FAILS})
            check("4. each row says how far its job is", all(
                "make-identogram 50 %" in js(f"{row(e)}.textContent") for e in busy), js(f"{row(OTHER)}.textContent"))
            shot("3_preparing")

            js("window.__samePage = true")
            touch(OTHER, "release")
            touch(FAILS, "release")
            wait(f"!{row(OTHER)}", "the finished one gone")
            wait(f"{row(FAILS)}.textContent.includes('failed')", "the failed one")
            now = rows()
            check("5. the finished one left the list, no reload", OTHER not in now and js("window.__samePage === true"))
            check("5. the loaded one still prepares", now[LOADED])
            check("5. the failed one says why and can start again", not now[FAILS] and "exit code 3" in js(f"{row(FAILS)}.textContent"),
                  js(f"{row(FAILS)}.textContent"))
            shot("4_one_done_one_failed")
            press(FAILS)
            wait(f"!{row(FAILS)}", "the failed one prepared the second time")
            check("5. started again: done", True)

            touch(LOADED, "release")
            wait(f"!{row(LOADED)}", "the loaded one gone")
            wait(f"{toolbar}.textContent.trim() === 'Prepare scenes again' && !{toolbar}.disabled", "its scenes listed in the tab")
            check("6. the loaded one: its scenes are in the tab", True)
            wait("!!document.querySelector('.bx-pre')", "pre-download card")
            tops = js("['section.bx-view', '.ps', '.vq', '.bx-pre'].map((s) => document.querySelector(s).getBoundingClientRect().top + window.scrollY)")
            check("2. with the pre-download last", tops == sorted(tops), tops)
            check("7. no sideways scroll", js("document.documentElement.scrollWidth <= window.innerWidth"))
            js("window.scrollTo(0, document.documentElement.scrollHeight); true")
            check("7. the last card can be scrolled above the console", js(
                "document.querySelector('.bx-pre').getBoundingClientRect().bottom <= window.innerHeight"))
            shot("5_bottom")
        finally:
            for experiment in (OTHER, FAILS, LOADED):
                touch(experiment, "release")
            c.close()
    print(json.dumps({"pass": sum(results), "of": len(results)}), flush=True)
    sys.exit(0 if all(results) else 1)


if __name__ == "__main__":
    main()
