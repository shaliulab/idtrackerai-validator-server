"""Headless Chrome, desktop then phone: the Data collector's "Send to VSC" on a scratch server.

    python tests/browser/vsc_send.py WORKDIR

Everything happens in WORKDIR: HOME (so the VSC settings and the sent list are scratch ones),
$FLYHOSTEL_VIDEOS with two synthetic experiments of one date (FlyHostelN are links, as here), and the
"VSC": first a host whose ssh answers as a closed VSC firewall does (a wrapper of ssh in PATH; no
real host is contacted), then `localhost` (the real ssh and rsync of this computer) with a folder of
WORKDIR as the VSC folder. The real VSC is never contacted. Needs the client built into
idtrackerai_validator_server/frontend and `ssh localhost` working without a prompt.
Prints PASS / FAIL per step and saves screenshots; exit 1 on any failure.
"""
import base64
import json
import os
import shutil
import socket
import subprocess
import sys
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))

from idtrackerai_validator_server.pe_record import Chrome  # noqa: E402

DESKTOP, PHONE = (1400, 950), (390, 844)
DATE = "2026-12-04"
EXPS = [f"FlyHostel2/6X/{DATE}_15-00-00", f"FlyHostel3/6X/{DATE}_15-00-00"]
failures = []


def check(name, ok, detail=""):
    print(("PASS " if ok else "FAIL ") + name + (f": {detail}" if detail and not ok else ""))
    if not ok:
        failures.append(name)


def free_port():
    with socket.socket() as s:
        s.bind(("", 0))
        return s.getsockname()[1]


def main(workdir):
    workdir = os.path.abspath(workdir)
    if os.path.realpath(workdir).startswith("/flyhostel_data"):
        sys.exit("WORKDIR must not be under /flyhostel_data")
    home, root, vsc, bin_ = (os.path.join(workdir, n) for n in ("home", "videos", "vsc_videos", "bin"))
    for path in (home, root, vsc, bin_, os.path.join(workdir, "drives")):
        shutil.rmtree(path, ignore_errors=True)
        os.makedirs(path)
    open(os.path.join(root, "index.txt"), "w").close()
    # no metadata sheets (the date listing reads the googleapi config)
    os.makedirs(os.path.join(home, ".config", "googleapi"))
    with open(os.path.join(home, ".config", "googleapi", "config.yaml"), "w") as fh:
        fh.write("SHEETS: []\n")
    for exp in EXPS:
        hostel = exp.split("/")[0]
        drive = os.path.join(workdir, "drives", hostel)
        os.makedirs(drive, exist_ok=True)
        if not os.path.islink(os.path.join(root, hostel)):
            os.symlink(drive, os.path.join(root, hostel))
        folder = os.path.join(root, exp)
        os.makedirs(os.path.join(folder, "idtrackerai"))
        with open(os.path.join(folder, "metadata.yaml"), "w") as fh:
            fh.write("chunksize: 45000\nframerate: 150\ncreated_utc: '2026-12-04T14:00:00'\n")
        for chunk in range(3):
            with open(os.path.join(folder, f"{chunk:06d}.mp4"), "wb") as fh:
                fh.write(os.urandom(200_000))
        with open(os.path.join(folder, "idtrackerai", "x.npy"), "w") as fh:
            fh.write("blobs")
    # ssh to the host "vsc-closed" fails as the VSC firewall does; everything else is the real ssh
    real_ssh = shutil.which("ssh")
    with open(os.path.join(bin_, "ssh"), "w") as fh:
        fh.write(f"""#!/bin/bash
for a in "$@"; do case "$a" in vsc-closed|*@vsc-closed)
  sleep 1; echo "ssh: connect to host vsc-closed port 22: Connection timed out" >&2; exit 255;; esac; done
exec {real_ssh} "$@"
""")
    os.chmod(os.path.join(bin_, "ssh"), 0o755)

    port = free_port()
    env = {k: v for k, v in os.environ.items() if not k.startswith(("VALIDATOR_", "VSC_"))}
    env.update(HOME=home, FLYHOSTEL_VIDEOS=root, BACKEND_PORT=str(port), PYTHONUNBUFFERED="1",
               PATH=bin_ + os.pathsep + os.environ["PATH"], VSC_HOST="vsc-closed",
               COLLECTOR_REMOTE_HOST="nowhere.invalid", PYTHONPATH=os.path.dirname(os.path.dirname(HERE)))
    code = ("from idtrackerai_validator_server.app import app; "
            f"app.run(host='127.0.0.1', port={port}, threaded=True, debug=False, use_reloader=False)")
    log = open(os.path.join(workdir, "server.log"), "wb")
    server = subprocess.Popen([sys.executable, "-c", code], cwd=workdir, env=env, stdout=log,
                              stderr=subprocess.STDOUT, start_new_session=True)
    base = f"http://127.0.0.1:{port}"
    chrome = None
    try:
        for _ in range(120):
            try:
                urllib.request.urlopen(base + "/api/collector/vsc", timeout=2)
                break
            except OSError:
                if server.poll() is not None:
                    sys.exit("server exited, see server.log")
                time.sleep(0.5)
        chrome = Chrome(workdir, viewport=DESKTOP)
        chrome.open_page(viewport=DESKTOP)
        ev = chrome.evaluate

        def wait(expr, timeout=30):
            deadline = time.time() + timeout
            while time.time() < deadline:
                value = ev(expr)
                if value:
                    return value
                time.sleep(0.2)
            return None

        def shot(name):
            data = chrome.send("Page.captureScreenshot", {"format": "png", "captureBeyondViewport": False})["data"]
            with open(os.path.join(workdir, name + ".png"), "wb") as fh:
                fh.write(base64.b64decode(data))

        def open_tab(size):
            chrome.send("Emulation.setDeviceMetricsOverride", {"width": size[0], "height": size[1],
                                                               "deviceScaleFactor": 1 if size == DESKTOP else 2,
                                                               "mobile": size == PHONE})
            chrome.send("Page.navigate", {"url": base + "/?tab=data_collector"})
            wait("!!document.querySelector('.tab-panel')", 40)
            ok = wait("""(() => { const b = [...document.querySelectorAll('button.tab')].find(x => /Data collector/.test(x.textContent));
                           if (b && !b.disabled && !b.classList.contains('active')) b.click();
                           return document.querySelectorAll('[data-vsc-row]').length >= 2; })()""", 40)
            ev("window.confirm = () => true")
            return ok

        def set_field(name, value):
            ev(f"""(() => {{ const i = document.querySelector('[data-vsc-field={name}]');
                     const set = Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value').set;
                     set.call(i, {json.dumps(value)}); i.dispatchEvent(new Event('input', {{bubbles: true}})); }})()""")

        def scroll_panel():
            ev("document.querySelector('[data-vsc-panel]').scrollIntoView({block: 'start'}); window.scrollBy(0, -60)")

        check("desktop: panel and a VSC column per experiment", bool(open_tab(DESKTOP)))
        # 1. firewall closed: send one experiment
        ev(f"document.querySelector('[data-vsc-row=\"{EXPS[0]}\"] [data-action=vsc-send]').click()")
        error = wait("document.querySelector('[data-vsc-error]')?.textContent")
        check("closed firewall: plain message", bool(error) and "cv3 is not unlocked at the VSC firewall" in error
              and "firewall.vscentrum.be" in error and "press Send again" in error, error)
        command = wait("document.querySelector('[data-vsc-command]')?.textContent")
        check("closed firewall: pull command for the VSC",
              bool(command) and f"cv3:{root}/./{EXPS[0]}/" in command and command.startswith("rsync -avhR"), command)
        check("nothing written on the 'VSC'", not os.listdir(vsc))
        scroll_panel()
        shot("1-desktop-firewall")

        # 2. settings: localhost and a folder of WORKDIR, then the check
        ev("document.querySelector('[data-action=vsc-settings]').click()")
        wait("!!document.querySelector('[data-vsc-settings]')")
        set_field("host", "localhost")
        set_field("videos", vsc)
        ev("document.querySelector('[data-action=vsc-save]').click()")
        wait("!document.querySelector('[data-vsc-settings]')")
        with open(os.path.join(home, ".config", "idtrackerai-validator", "vsc.json")) as fh:
            saved = json.load(fh)
        check("settings saved", saved["host"] == "localhost" and saved["videos"] == vsc, saved)
        ev("document.querySelector('[data-action=vsc-check]').click()")
        state = wait("(s => s === 'ok' || s === 'firewall' || s === 'auth' || s === 'other' || s === 'videos' ? s : null)"
                     "(document.querySelector('[data-vsc-connection]')?.getAttribute('data-vsc-connection'))")
        check("check connection: connected", state == "ok", state)

        # 3. send the whole date
        ev("document.querySelector('[data-action=vsc-send-date]').click()")
        done = wait(f"document.querySelectorAll('[data-vsc-sent=done]').length === {len(EXPS)}", 60)
        check("both experiments sent (✓ in the VSC column)", bool(done))
        same = all(open(os.path.join(root, e, f"{c:06d}.mp4"), "rb").read()
                   == open(os.path.join(vsc, e, f"{c:06d}.mp4"), "rb").read() for e in EXPS for c in range(3))
        check("files on the 'VSC' in FlyHostelN/NX/<date>/, identical", same)
        check("FlyHostelN arrived as folders, not links",
              all(os.path.isdir(os.path.join(vsc, e.split("/")[0])) and not os.path.islink(os.path.join(vsc, e.split("/")[0]))
                  for e in EXPS))
        scroll_panel()
        shot("2-desktop-sent")

        # 4. phone
        check("phone: panel and VSC column", bool(open_tab(PHONE)))
        check("phone: no sideways page scroll", bool(ev("document.documentElement.scrollWidth <= window.innerWidth + 1")),
              ev("document.documentElement.scrollWidth"))
        ev("document.querySelector('[data-action=vsc-pull-command]').click()")
        command = wait("document.querySelector('[data-vsc-command]')?.textContent")
        check("phone: Command for the VSC uses the VSC folder", bool(command) and command.endswith(f"{vsc}/")
              and all(f"/./{e}/" in command for e in EXPS), command)
        check("phone: still no sideways page scroll", bool(ev("document.documentElement.scrollWidth <= window.innerWidth + 1")))
        scroll_panel()
        shot("3-phone-command")
        ev(f"document.querySelector('[data-vsc-row=\"{EXPS[0]}\"]').scrollIntoView({{block: 'center'}})")
        shot("4-phone-row")
    finally:
        if chrome:
            chrome.close()
        server.terminate()
        server.wait(10)
    print("FAILED: " + ", ".join(failures) if failures else "ALL PASS")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:2]))
