"""Leg movements tab, the "body" label (leg_annotations.body_movement: still / jolt / moves_away) in headless Chrome, desktop then
phone (iPhone 14 size, touch). Self-contained: starts a scratch server of this checkout on 127.0.0.1 with the fixture
tests/data/leg_movements copied into WORKDIR and a scratch leg_annotations.db made there in the schema of v1.39.0 (before
body_movement, with one old review), so the migration runs on start. Never the real leg_annotations.db.

    python tests/browser/leg_body.py WORKDIR

Checks: the old review is kept, its body empty; the form has the body group with its three buttons and the hint about the shaded
window; the keys s / j / m (desktop) or taps (phone) set still / jolt / moves away, the same one again clears it, each saved (read
back through /api/legs/events) and shown in the table's body column; a reload reads it back; the export has the column; the keys
line names s / j / m and folds / unfolds (fh-legs-keys); no sideways overflow on the phone. Screenshots in WORKDIR (leg_body_*.png);
PASS / FAIL lines, exit 1 on a failure. The server's frontend is idtrackerai_validator_server/frontend of this checkout."""
import csv
import io
import json
import os
import shutil
import socket
import sqlite3
import subprocess
import sys
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)
from review_sets import DESKTOP, PHONE, Page, check, get, FAILED  # noqa: E402
from flight import post  # noqa: E402
from idtrackerai_validator_server.pe_record import Chrome  # noqa: E402

DATA = os.path.join(ROOT, "tests", "data", "leg_movements")
OLD_SCHEMA = """
CREATE TABLE leg_annotations (
    fly TEXT NOT NULL, start REAL NOT NULL, end REAL NOT NULL, event INTEGER, leg TEXT,
    verdict TEXT CHECK (verdict IS NULL OR verdict IN ('middle','groom','walk','posture','pose_error','other','unsure')),
    which_leg TEXT CHECK (which_leg IS NULL OR which_leg IN ('left','right','both')),
    notes TEXT, reviewer TEXT, reviewed_at TEXT NOT NULL,
    touches TEXT CHECK (touches IS NULL OR touches IN ('yes','graze','no','no_partner')),
    touched_by_partner TEXT CHECK (touched_by_partner IS NULL OR touched_by_partner IN ('yes','no')),
    PRIMARY KEY (fly, start, end))
"""
LABEL = {"still": "still", "jolt": "jolt", "moves_away": "moves away"}
KEYS = {"still": ("s", "KeyS", 83), "jolt": ("j", "KeyJ", 74), "moves_away": ("m", "KeyM", 77)}


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def key(e):
    return f"{e['fly']}|{e['start']}|{e['end']}"


def queue(base):
    return json.loads(get(base, "/api/legs/events?sample=20&seed=1&which=all"))


def scratch(workdir):
    data = os.path.join(workdir, "leg_movements")
    shutil.rmtree(data, ignore_errors=True)
    shutil.copytree(DATA, data)
    db = os.path.join(workdir, "leg_annotations.db")
    if os.path.exists(db):
        os.remove(db)
    first = sorted(os.listdir(os.path.join(data, "events")))[0]
    fly = first[:-4]
    with open(os.path.join(data, "events", first)) as fh:
        row = next(csv.DictReader(fh))
    with sqlite3.connect(db) as c:
        c.execute(OLD_SCHEMA)
        c.execute("INSERT INTO leg_annotations (fly, start, end, event, leg, verdict, touches, notes, reviewer, reviewed_at) "
                  "VALUES (?,?,?,?,?,?,?,?,?,?)", (fly, round(float(row["start"]), 3), round(float(row["end"]), 3),
                                                   int(row["event"]), row["leg"], "middle", "no", "old review", "before",
                                                   "2026-12-01T10:00:00"))
    return data, db, (fly, round(float(row["start"]), 3), round(float(row["end"]), 3))


def body_cell(page, k):
    # the body column: the header's index
    return page.js(f"""(() => {{
        const ths = Array.from(document.querySelectorAll('[data-legs-table] thead th'));
        const i = ths.findIndex((t) => t.textContent.trim().startsWith('body'));
        const row = document.querySelector('[data-legs-row="{k}"]');
        return row && i >= 0 ? row.children[i].textContent : null; }})()""")


def toggle_keys(page):
    if page.phone:
        page.tap("[data-action=legs-keys-toggle]")
    else:     # at the bottom of the tab, under the console bar at this window size: a click by script
        page.js("document.querySelector('[data-action=legs-keys-toggle]').click(); true")
        time.sleep(0.3)


def one(page, base, out, old):
    tag = "phone" if page.phone else "desktop"
    page.open("/?tab=leg_movements")
    page.js("localStorage.setItem('fh-legs-source', '\"sample\"'); localStorage.setItem('fh-legs-which', '\"all\"');"
            "localStorage.setItem('fh-legs-sample', '20'); localStorage.setItem('fh-legs-seed', '1');"
            "localStorage.setItem('fh-legs-sort', 'null'); localStorage.setItem('fh-legs-advance', 'false');"
            "localStorage.setItem('fh-legs-blind', 'false'); localStorage.setItem('fh-legs-keys', 'true');"
            "localStorage.setItem('fh-console-open', 'false'); true")
    page.open("/?tab=leg_movements")
    page.wait("document.querySelectorAll('[data-legs-table] tbody tr').length > 0", 60, "queue listed")
    old_key = f"{old[0]}|{old[1]}|{old[2]}"
    check(f"{tag}: the old review is listed, body empty", body_cell(page, old_key) == "", body_cell(page, old_key))
    rows = queue(base)
    target = next(r for r in rows if not r["verdict"] and key(r) != old_key)
    k = key(target)
    page.js(f"document.querySelector('[data-legs-row=\"{k}\"]').scrollIntoView({{block: 'center'}}); true")
    if page.phone:
        page.tap(f"[data-legs-row=\"{k}\"] td:nth-child(3)")
    else:     # the desktop's table box is a few rows high: a click by script (the row's own handler)
        page.js(f"document.querySelector('[data-legs-row=\"{k}\"] td:nth-child(3)').click(); true")
    page.wait(f"document.querySelector('[data-legs-event]')?.dataset.legsEvent === {json.dumps(k)}", 20, "row opened")
    buttons = page.js("Array.from(document.querySelectorAll('[data-legs-body] button')).map((b) => b.textContent)")
    check(f"{tag}: body group with still / jolt / moves away", buttons == ["sstill", "jjolt", "mmoves away"], buttons)
    hint = page.js("document.querySelector('[data-legs-body-hint]')?.textContent || ''")
    check(f"{tag}: hint about the shaded window", "shaded window" in hint and "note" in hint, hint)
    for value in ("still", "jolt", "moves_away"):
        if page.phone:
            page.tap(f"[data-action=legs-body-{value}]")
        else:
            page.key(*KEYS[value])
        time.sleep(0.8)
        saved = next(r for r in queue(base) if key(r) == k)
        check(f"{tag}: {value} saved", saved["body_movement"] == value, saved["body_movement"])
        check(f"{tag}: {value} shown pressed and in the table",
              page.js("document.querySelector('[data-legs-body]').dataset.legsBody") == value
              and body_cell(page, k) == LABEL[value], body_cell(page, k))
    # the same one again clears it
    if page.phone:
        page.tap("[data-action=legs-body-moves_away]")
    else:
        page.key(*KEYS["moves_away"])
    time.sleep(0.8)
    check(f"{tag}: the same again clears it", next(r for r in queue(base) if key(r) == k)["body_movement"] is None)
    if page.phone:
        page.tap("[data-action=legs-body-jolt]")
    else:
        page.key(*KEYS["jolt"])
    time.sleep(0.8)
    page.js("document.querySelector('[data-legs-body]').scrollIntoView({block: 'center'}); true")
    time.sleep(0.4)
    page.shot(os.path.join(out, f"leg_body_{tag}.png"))
    # read back after a reload
    page.open("/?tab=leg_movements")
    page.wait("document.querySelectorAll('[data-legs-table] tbody tr').length > 0", 60, "queue listed again")
    check(f"{tag}: read back after a reload", body_cell(page, k) == "jolt", body_cell(page, k))
    # export
    export = list(csv.DictReader(io.StringIO(get(base, "/api/legs/export").decode())))
    row = next((r for r in export if r["fly"] == target["fly"] and abs(float(r["start"]) - target["start"]) < 1e-3), None)
    check(f"{tag}: export has body_movement", row is not None and row.get("body_movement") == "jolt", row and row.get("body_movement"))
    # keys line names s / j / m, and folds
    keys = page.js("document.querySelector('[data-legs-keys]').textContent")
    check(f"{tag}: keys line names s / j / m", "s/j/m body" in keys, keys[:200])
    toggle_keys(page)
    folded = page.js("document.querySelector('[data-legs-keys]').dataset.legsKeys")
    check(f"{tag}: keys line folds", folded == "hidden" and "s/j/m" not in page.js("document.querySelector('[data-legs-keys]').textContent"))
    page.js("document.querySelector('[data-legs-keys]').scrollIntoView({block: 'end'}); true")
    page.shot(os.path.join(out, f"leg_body_{tag}_keys_folded.png"))
    toggle_keys(page)
    check(f"{tag}: keys line unfolds", page.js("document.querySelector('[data-legs-keys]').dataset.legsKeys") == "shown")
    if page.phone:
        width = page.js("[document.documentElement.scrollWidth, window.innerWidth]")
        check("phone: no sideways overflow", width[0] <= width[1] + 1, width)
    post(base, "/api/legs/annotate", {"fly": target["fly"], "event": target["event"], "start": target["start"],
                                      "end": target["end"], "leg": target["leg"]})      # all empty: deleted
    check(f"{tag}: cleared", next(r for r in queue(base) if key(r) == k)["reviewed_at"] is None)


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    workdir = os.path.abspath(sys.argv[1])
    os.makedirs(workdir, exist_ok=True)
    if os.path.realpath(workdir).startswith("/flyhostel_data"):
        sys.exit("refused: WORKDIR under /flyhostel_data")
    data, db, old = scratch(workdir)
    videos = os.path.join(workdir, "videos")
    os.makedirs(videos, exist_ok=True)
    open(os.path.join(videos, "index.txt"), "w").close()
    home = os.path.join(workdir, "home")
    os.makedirs(home, exist_ok=True)
    port = free_port()
    env = {k: v for k, v in os.environ.items() if not k.startswith(("VALIDATOR_", "LEG_", "FLIGHT_"))}
    env.update(HOME=home, FLYHOSTEL_VIDEOS=videos, LEG_MOVEMENTS_DIR=data, LEG_ANNOTATIONS_DB=db,
               LEG_GUI_PREDICTIONS=os.path.join(data, "model", "gui_predictions.csv"),
               FLIGHT_ANNOTATIONS_DB=os.path.join(workdir, "flight_annotations.db"), CLIP_ENCODE_WORKERS="0",
               BACKEND_PORT=str(port), PYTHONUNBUFFERED="1", PYTHONPATH=ROOT)
    code = ("import idtrackerai_validator_server as p; print('package', p.__file__); "
            "from idtrackerai_validator_server.app import app; "
            f"app.run(host='127.0.0.1', port={port}, threaded=True, debug=False, use_reloader=False)")
    server = subprocess.Popen([sys.executable, "-c", code], cwd=workdir, env=env,
                              stdout=open(os.path.join(workdir, "server.log"), "wb"), stderr=subprocess.STDOUT,
                              start_new_session=True)
    base = f"http://127.0.0.1:{port}"
    chrome = None
    try:
        for _ in range(240):
            try:
                urllib.request.urlopen(base + "/api/legs/flies", timeout=2)
                break
            except OSError:
                if server.poll() is not None:
                    sys.exit("server exited, see server.log")
                time.sleep(0.5)
        database = json.loads(get(base, "/api/legs/flies"))["database"]
        check("the server uses the scratch leg_annotations.db", os.path.realpath(database) == os.path.realpath(db), database)
        if FAILED:
            sys.exit(1)
        with sqlite3.connect(db) as c:
            columns = [r[1] for r in c.execute("PRAGMA table_info(leg_annotations)")]
            kept = c.execute("SELECT notes, body_movement FROM leg_annotations").fetchall()
        check("migration: body_movement added, old row kept with NULL", "body_movement" in columns and kept == [("old review", None)],
              kept)
        chrome = Chrome(workdir)
        chrome.open_page()
        for size, phone in ((DESKTOP, False), (PHONE, True)):
            page = Page(chrome, base, size, phone)
            try:
                one(page, base, workdir, old)
            except (TimeoutError, StopIteration) as error:
                check(f"{'phone' if phone else 'desktop'}: {error!r}", False)
                page.shot(os.path.join(workdir, f"leg_body_{'phone' if phone else 'desktop'}_failed.png"))
    finally:
        if chrome:
            chrome.close()
        server.terminate()
        server.wait(10)
    print("FAILED: " + ", ".join(FAILED) if FAILED else "ALL PASSED", flush=True)
    sys.exit(1 if FAILED else 0)


if __name__ == "__main__":
    main()
