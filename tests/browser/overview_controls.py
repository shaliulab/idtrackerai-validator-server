"""Headless Chrome: the Metadata overview tab's toolbar is usable at once while a slow /api/overview loads.

    python tests/browser/overview_controls.py WORKDIR [--delay S] [--devices desktop,phone]

Everything happens in WORKDIR (refused under /flyhostel_data): HOME, $FLYHOSTEL_VIDEOS with N synthetic
databases, $FLYHOSTEL_METADATA, the googleapi config, the DEG projects and a fake download_metadata_sheets.
For each device a scratch server is started whose `overview._read_experiment` sleeps `--delay` s per
database (8 at a time) and whose load average reads 4 per core, as a busy machine. Checked: the toolbar is
there right after clicking the tab, Download metadata sheets and Rebuild index are enabled and their jobs
end while the table is still loading, the controls working on the table are grayed out with a tooltip,
"Loading metadata… N s" counts, the phase and "slow: server busy" show, then the table arrives and the
grayed controls work. Screenshots <device>-1-loading.png, -2-slow.png, -3-ready.png in WORKDIR.
Needs the client built into idtrackerai_validator_server/frontend. Prints PASS / FAIL; exit 1 on failure.
"""
import argparse
import base64
import json
import os
import shutil
import socket
import sqlite3
import stat
import subprocess
import sys
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, REPO)

from idtrackerai_validator_server.pe_record import Chrome  # noqa: E402

DEVICES = {"desktop": ((1440, 900), 1, False), "phone": ((390, 844), 2, True)}
N_DATABASES = 24
failures = []


def check(name, ok, detail=""):
    print(("PASS " if ok else "FAIL ") + name + (f": {detail}" if detail and not ok else ""), flush=True)
    if not ok:
        failures.append(name)


def free_port():
    with socket.socket() as s:
        s.bind(("", 0))
        return s.getsockname()[1]


def make_root(root):
    lines = []
    genotypes = ["CS", "w1118", "OK107>dTrpA1", "R23E10>Kir"]
    for i in range(N_DATABASES):
        hostel, size = 1 + i % 4, [1, 2, 3, 6][i % 4]
        date = f"2026-11-{1 + i:02d}_17-00-00"
        rel = f"FlyHostel{hostel}/{size}X/{date}"
        name = f"FlyHostel{hostel}_{size}X_{date}.db"
        os.makedirs(os.path.join(root, rel))
        rows = "\n".join(f"{k},{k + 1},{genotypes[(i + k) % 4]},{'FM'[k % 2]},LD" for k in range(size))
        with sqlite3.connect(os.path.join(root, rel, name)) as conn:
            conn.execute("CREATE TABLE METADATA (field TEXT, value TEXT)")
            conn.executemany("INSERT INTO METADATA VALUES (?, ?)", [
                ("chunks", "50,200"), ("chunksize", "45000"), ("framerate", "150"),
                ("ethoscope_metadata", ",identity,genotype,sex,light_cycle\n" + rows + "\n")])
        lines.append(f"./{rel}/{name}")
    with open(os.path.join(root, "index.txt"), "w") as fh:
        fh.write("\n".join(lines) + "\n")


def start_server(workdir, delay):
    home, root = os.path.join(workdir, "home"), os.path.join(workdir, "videos")
    meta, deg, tools = (os.path.join(workdir, d) for d in ("metadata", "deg", "tools"))
    for path in (home, root, meta, deg, tools):
        shutil.rmtree(path, ignore_errors=True)
        os.makedirs(path)
    make_root(root)
    config = os.path.join(workdir, "googleapi.yaml")
    with open(config, "w") as fh:
        fh.write("SHEETS: []\n")
    fake = os.path.join(tools, "download_metadata_sheets")
    with open(fake, "w") as fh:     # googleapi's tool: --output DIR, prints "Saved <file>.csv"
        fh.write('#!/bin/sh\nsleep 1\necho "sheet" > "$2/ethoscope&flyhostel_metadata9 - Test.csv"\n'
                 'echo "Saved ethoscope&flyhostel_metadata9 - Test.csv"\n')
    os.chmod(fake, os.stat(fake).st_mode | stat.S_IXUSR)
    port = free_port()
    env = {k: v for k, v in os.environ.items() if not k.startswith(("VALIDATOR_", "USE_VAL"))}
    env.update(HOME=home, FLYHOSTEL_VIDEOS=root, FLYHOSTEL_METADATA=meta, GOOGLEAPI_CONFIG=config,
               DEG_PROJECTS=deg, DOWNLOAD_FLYHOSTEL_METADATA=os.path.join(tools, "download_flyhostel_metadata"),
               BACKEND_PORT=str(port), PYTHONUNBUFFERED="1", PYTHONPATH=REPO)
    # the slow load: every database read takes `delay` s; the load average is 4 per core (a busy server)
    code = ("import os, time, sys; import idtrackerai_validator_server as p; print('package', p.__file__, sys.prefix); "
            "from idtrackerai_validator_server import overview as o; read = o._read_experiment; "
            f"o._read_experiment = lambda root, rel: (time.sleep({delay}), read(root, rel))[1]; "
            "o.load_average = lambda: [4.0 * os.cpu_count(), 3.0 * os.cpu_count(), 2.0 * os.cpu_count()]; "
            "from idtrackerai_validator_server.app import app; "
            f"app.run(host='127.0.0.1', port={port}, threaded=True, debug=False, use_reloader=False)")
    log = open(os.path.join(workdir, "server.log"), "ab")
    server = subprocess.Popen([sys.executable, "-c", code], cwd=workdir, env=env, stdout=log,
                              stderr=subprocess.STDOUT, start_new_session=True)
    base = f"http://127.0.0.1:{port}"
    for _ in range(240):
        try:
            urllib.request.urlopen(base + "/api/features", timeout=2)
            return server, base, root
        except OSError:
            if server.poll() is not None:
                sys.exit("server exited, see server.log")
            time.sleep(0.5)
    sys.exit("server did not answer")


def run(workdir, device, delay):
    (width, height), scale, mobile = DEVICES[device]
    server, base, root = start_server(workdir, delay)
    chrome = None
    try:
        chrome = Chrome(workdir, viewport=(width, height))
        chrome.open_page(viewport=(width, height))
        chrome.send("Emulation.setDeviceMetricsOverride", {"width": width, "height": height,
                                                           "deviceScaleFactor": scale, "mobile": mobile})
        if mobile:
            chrome.send("Emulation.setTouchEmulationEnabled", {"enabled": True, "maxTouchPoints": 5})
        ev = chrome.evaluate

        def wait(expr, timeout=20):
            deadline = time.time() + timeout
            while time.time() < deadline:
                value = ev(expr)
                if value:
                    return value
                time.sleep(0.2)
            return None

        def shot(name):
            data = chrome.send("Page.captureScreenshot", {"format": "png"})["data"]
            with open(os.path.join(workdir, f"{device}-{name}.png"), "wb") as fh:
                fh.write(base64.b64decode(data))

        def job(title):
            jobs = json.loads(urllib.request.urlopen(base + "/api/jobs", timeout=5).read())
            jobs = jobs.get("jobs", jobs) if isinstance(jobs, dict) else jobs
            return next((j for j in jobs if j.get("title") == title), None)

        chrome.send("Page.navigate", {"url": base + "/"})
        check(f"{device}: app loads", bool(wait("!!document.querySelector('.tab-panel')", 40)))
        clicked = time.time()
        wait("""(() => { const b = [...document.querySelectorAll('button.tab')].find(x => /Metadata overview/.test(x.textContent));
                   if (b && !b.disabled) { b.click(); return true; } return false; })()""", 20)
        toolbar = wait("!!document.querySelector('[data-action=ov-download-sheets]')", 5)
        check(f"{device}: toolbar shown at once", bool(toolbar) and time.time() - clicked < 3,
              f"{time.time() - clicked:.1f} s")
        state = json.loads(ev("""JSON.stringify({
            ready: document.querySelector('[data-ov-ready]')?.dataset.ovReady,
            sheets: document.querySelector('[data-action=ov-download-sheets]')?.disabled,
            reindex: document.querySelector('[data-action=ov-reindex]')?.disabled,
            refresh: document.querySelector('[data-action=ov-refresh]')?.disabled,
            needs: [...document.querySelectorAll('[data-ov-needs-data]')].map(e => [e.tagName, e.disabled, e.title]),
            loading: document.querySelector('[data-ov-loading=table]')?.textContent || null})"""))
        check(f"{device}: table not there yet", state["ready"] == "no", state)
        check(f"{device}: Download metadata sheets and Rebuild index enabled",
              state["sheets"] is False and state["reindex"] is False, state)
        check(f"{device}: Refresh disabled while loading", state["refresh"] is True, state)
        check(f"{device}: table controls grayed out with a tooltip",
              len(state["needs"]) >= 6 and all(d and "Available once" in t for _, d, t in state["needs"]), state["needs"])
        check(f"{device}: loading text", bool(state["loading"]) and "Loading metadata…" in state["loading"], state)
        time.sleep(1.5)
        shot("1-loading")

        # both server jobs run to the end while the table still loads
        ev("document.querySelector('[data-action=ov-download-sheets]').click()")
        sheets = None
        for _ in range(60):
            sheets = job("Download metadata sheets")
            if sheets and sheets["status"] != "running":
                break
            time.sleep(0.25)
        ready = ev("document.querySelector('[data-ov-ready]').dataset.ovReady")
        check(f"{device}: Download metadata sheets done before the table", bool(sheets) and sheets["status"] == "done"
              and ready == "no", f"{sheets} ready={ready}")
        check(f"{device}: sheet CSV written", os.listdir(os.path.join(workdir, "metadata"))
              == ["ethoscope&flyhostel_metadata9 - Test.csv"], os.listdir(os.path.join(workdir, "metadata")))
        with open(os.path.join(root, "index.txt"), "w") as fh:      # stale index: Rebuild index makes it whole again
            fh.write("")
        ev("document.querySelector('[data-action=ov-reindex]').click()")
        reindex = None
        for _ in range(60):
            reindex = job("Rebuild index.txt")
            if reindex and reindex["status"] != "running":
                break
            time.sleep(0.25)
        ready = ev("document.querySelector('[data-ov-ready]').dataset.ovReady")
        with open(os.path.join(root, "index.txt")) as fh:
            listed = len([line for line in fh if line.strip()])
        check(f"{device}: Rebuild index done before the table", bool(reindex) and reindex["status"] == "done"
              and ready == "no" and listed == N_DATABASES, f"{reindex} ready={ready} listed={listed}")

        slow = wait("document.querySelector('[data-ov-slow]')?.dataset.ovSlow", 25)
        text = ev("document.querySelector('[data-ov-loading=table]')?.textContent")
        check(f"{device}: slow: server busy shown", bool(slow) and slow.startswith("slow: server busy (load "),
              f"{slow} | {text}")
        seconds = int(ev("document.querySelector('[data-ov-loading=table]')?.dataset.ovSeconds || -1"))
        check(f"{device}: seconds counted", seconds >= 10 and f"{seconds} s" in (text or ""), text)
        check(f"{device}: phase shown", bool(text) and ("databases" in text or "DEG" in text or "sheets" in text
                                                         or "nights" in text), text)
        if mobile:
            check(f"{device}: no sideways page scroll", bool(ev("document.documentElement.scrollWidth <= window.innerWidth + 1")),
                  ev("document.documentElement.scrollWidth"))
        shot("2-slow")

        arrived = wait("document.querySelector('[data-ov-ready]')?.dataset.ovReady === 'yes'", 120)
        took = time.time() - clicked
        check(f"{device}: table arrives", bool(arrived), f"after {took:.0f} s")
        state = json.loads(ev("""JSON.stringify({
            needs: [...document.querySelectorAll('[data-ov-needs-data]')].map(e => e.disabled),
            rows: document.querySelectorAll('.ov-table tbody tr').length,
            loading: !!document.querySelector('[data-ov-loading]'),
            refresh: document.querySelector('[data-action=ov-refresh]')?.disabled})"""))
        check(f"{device}: table controls enabled", state["needs"] and not any(state["needs"]), state)
        check(f"{device}: experiments listed", state["rows"] >= N_DATABASES, state)
        check(f"{device}: loading line gone, Refresh enabled", not state["loading"] and state["refresh"] is False, state)
        ev("""(() => { const i = document.querySelector('input[placeholder^="Search experiments"]');
                 const set = Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value').set;
                 set.call(i, 'FlyHostel2'); i.dispatchEvent(new Event('input', {bubbles: true})); })()""")
        rows = wait("(n => n > 0 && n < %d ? n : 0)(document.querySelectorAll('.ov-table tbody tr').length)"
                    % N_DATABASES, 5)
        check(f"{device}: search works once loaded", bool(rows), rows)
        ev("""(() => { const i = document.querySelector('input[placeholder^="Search experiments"]');
                 const set = Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value').set;
                 set.call(i, ''); i.dispatchEvent(new Event('input', {bubbles: true})); })()""")
        time.sleep(0.5)
        if mobile:
            check(f"{device}: no sideways page scroll once loaded",
                  bool(ev("document.documentElement.scrollWidth <= window.innerWidth + 1")))
        ev("window.scrollTo(0, 0)")
        shot("3-ready")
    finally:
        if chrome:
            chrome.close()
        try:
            os.killpg(server.pid, 15)
        except ProcessLookupError:
            pass
        server.wait(10)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("workdir")
    parser.add_argument("--delay", type=float, default=5.0, help="seconds per database read (8 at a time)")
    parser.add_argument("--devices", default="desktop,phone")
    args = parser.parse_args()
    workdir = os.path.abspath(args.workdir)
    if os.path.realpath(workdir).startswith("/flyhostel_data"):
        sys.exit("WORKDIR must not be under /flyhostel_data")
    os.makedirs(workdir, exist_ok=True)
    for device in args.devices.split(","):
        run(workdir, device, args.delay)
    print("FAILED: " + ", ".join(failures) if failures else "ALL PASS")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
