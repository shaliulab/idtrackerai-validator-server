"""Headless Chrome, desktop then phone: the Data collector's "Send to VSC" on a scratch server.

    python tests/browser/vsc_send.py WORKDIR

Everything happens in WORKDIR: HOME (so the VSC settings and the sent list are scratch ones),
$FLYHOSTEL_VIDEOS with two synthetic experiments of one date (FlyHostelN are links, as here), and the
"VSC" (a wrapper of ssh in PATH): first `vsc-closed`, whose ssh answers as a closed VSC firewall does,
then `vsc-2fa`, played by `localhost` (the real ssh and rsync of this computer) with a folder of
WORKDIR as the VSC folder, which refuses every login but a ControlMaster one, and that one only after
printing an approval link and waiting for WORKDIR/fake/approved (on the phone it also asks for
Enter): Connect to VSC, the link on the page, connected until, sends through it, Stop of a send (slowed down by
an rsync wrapper in PATH: partial file kept, still connected, sending again finishes), Disconnect, Cancel. The real VSC is never contacted. Needs the client built into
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
LINK = "https://vsc-auth.example.test/device?code=TOKEN123"
DATE = "2026-12-04"
EXPS = [f"FlyHostel2/6X/{DATE}_15-00-00", f"FlyHostel3/6X/{DATE}_15-00-00"]
failures = []


def check(name, ok, detail=""):
    print(("PASS " if ok else "FAIL ") + name + (f": {detail}" if detail and not ok else ""))
    if not ok:
        failures.append(name)


def control_dir(home):
    """Where the server under test keeps its connection (as vsc_connect.control_dir with HOME = home)."""
    folder = os.path.join(home, ".cache", "idtrackerai-validator", "vsc-ssh")
    if len(os.path.join(folder, "x" * 40)) > 100 or " " in folder:
        import tempfile
        folder = os.path.join(tempfile.gettempdir(), f"fh-vsc-{os.getuid()}")
    return folder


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
    # ssh to the host "vsc-closed" fails as the VSC firewall does; "vsc-2fa" is localhost with a
    # two-factor login (see the docstring); everything else is the real ssh
    real_ssh = shutil.which("ssh")
    fake = os.path.join(workdir, "fake")
    shutil.rmtree(fake, ignore_errors=True)
    os.makedirs(fake)
    with open(os.path.join(fake, "mode"), "w") as fh:
        fh.write("link")
    real_rsync = shutil.which("rsync")
    with open(os.path.join(bin_, "rsync"), "w") as fh:
        fh.write(f"#!/bin/bash\n[ -e {fake}/slow ] && exec {real_rsync} --bwlimit=400 \"$@\"\nexec {real_rsync} \"$@\"\n")
    os.chmod(os.path.join(bin_, "rsync"), 0o755)
    with open(os.path.join(bin_, "ssh"), "w") as fh:
        fh.write(f"""#!/bin/bash
D={fake}
REAL={real_ssh}
args=(); master=0; ctl=0; tfa=0
for a in "$@"; do
  case "$a" in
    vsc-closed|*@vsc-closed) sleep 1; echo "ssh: connect to host vsc-closed port 22: Connection timed out" >&2; exit 255;;
    vsc-2fa|*@vsc-2fa) a=localhost; tfa=1;;
    -M) master=1;; -O) ctl=1;;
  esac
  args+=("$a")
done
[ $tfa = 0 ] && exec $REAL "$@"
if [ $master = 1 ]; then
  printf '(vsc12345@vsc-2fa) Authenticate at {LINK} within 5 minutes.\r\n' > /dev/tty
  if [ "$(cat $D/mode)" = enter ]; then printf 'Press ENTER once you approved it: ' > /dev/tty; read -r line < /dev/tty; fi
  while [ ! -e $D/approved ]; do sleep 0.1; done
  exec $REAL "${{args[@]}}"
fi
if [ $ctl = 0 ]; then
  cp=$(printf '%s\n' "${{args[@]}}" | sed -n 's/^ControlPath=//p' | head -1)
  if [ -z "$cp" ] || ! $REAL -O check -o "ControlPath=$cp" localhost 2>/dev/null; then
    echo "vsc12345@vsc-2fa: Permission denied (publickey,keyboard-interactive)." >&2; exit 255
  fi
fi
exec $REAL "${{args[@]}}"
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

        # the firewall is closed for Connect to VSC too
        ev("document.querySelector('[data-vsc-problem] .vsc-close')?.click()")
        ev("document.querySelector('[data-action=vsc-connect]').click()")
        failed = wait("document.querySelector('[data-vsc-connect-failed]')?.textContent", 40)
        check("closed firewall: Connect to VSC says so", bool(failed) and "firewall.vscentrum.be" in failed
              and "Connect to VSC again" in failed, failed)

        # 2. settings: the two-factor "VSC", a folder of WORKDIR
        ev("document.querySelector('[data-action=vsc-settings]').click()")
        wait("!!document.querySelector('[data-vsc-settings]')")
        set_field("host", "vsc-2fa")
        set_field("videos", vsc)
        set_field("persist_hours", "6")
        ev("document.querySelector('[data-action=vsc-save]').click()")
        wait("!document.querySelector('[data-vsc-settings]')")
        with open(os.path.join(home, ".config", "idtrackerai-validator", "vsc.json")) as fh:
            saved = json.load(fh)
        check("settings saved", saved["host"] == "vsc-2fa" and saved["videos"] == vsc and saved["persist_hours"] == "6", saved)
        # without a connection a send cannot log in: it says to connect
        ev(f"document.querySelector('[data-vsc-row=\"{EXPS[0]}\"] [data-action=vsc-send]').click()")
        error = wait("document.querySelector('[data-vsc-problem=auth] [data-vsc-error]')?.textContent", 40)
        check("not connected: the send asks to Connect to VSC", bool(error) and "Connect to VSC" in error, error)
        check("not connected: pull command still offered", bool(ev("!!document.querySelector('[data-vsc-command]')")))
        ev("document.querySelector('[data-action=vsc-connect-problem]').click()")
        href = wait("document.querySelector('[data-vsc-link]')?.getAttribute('href')", 30)
        check("Connect to VSC: the approval link is on the page", href == LINK, href)
        check("the link opens in a new tab", ev("document.querySelector('[data-vsc-link]').target") == "_blank")
        scroll_panel()
        shot("2-desktop-approve")
        with open(os.path.join(fake, "approved"), "w") as fh:
            fh.write("yes")
        until = wait("document.querySelector('[data-vsc-connected]')?.textContent", 30)
        check("approved: connected until HH:MM", bool(until) and "until" in until, until)
        check("approved: the link is gone", not ev("!!document.querySelector('[data-vsc-login]')"))
        os.unlink(os.path.join(fake, "approved"))      # from now on only the connection gets in

        # 3. send the whole date through the connection
        ev("document.querySelector('[data-vsc-problem] .vsc-close')?.click()")
        ev("document.querySelector('[data-action=vsc-send-date]').click()")
        done = wait(f"document.querySelectorAll('[data-vsc-sent=done]').length === {len(EXPS)}", 60)
        check("both experiments sent through the connection (✓ in the VSC column)", bool(done),
              ev("document.querySelector('[data-vsc-error]')?.textContent"))
        same = all(open(os.path.join(root, e, f"{c:06d}.mp4"), "rb").read()
                   == open(os.path.join(vsc, e, f"{c:06d}.mp4"), "rb").read() for e in EXPS for c in range(3))
        check("files on the 'VSC' in FlyHostelN/NX/<date>/, identical", same)
        check("FlyHostelN arrived as folders, not links",
              all(os.path.isdir(os.path.join(vsc, e.split("/")[0])) and not os.path.islink(os.path.join(vsc, e.split("/")[0]))
                  for e in EXPS))
        scroll_panel()
        shot("3-desktop-sent")

        # 3b. Stop a send: rsync slowed down (the rsync wrapper adds --bwlimit while WORKDIR/fake/slow exists)
        for e in EXPS:
            with open(os.path.join(root, e, "big.bin"), "wb") as fh:
                fh.write(os.urandom(8_000_000))
        open(os.path.join(fake, "slow"), "w").close()
        ev("document.querySelector('[data-action=vsc-send-date]').click()")
        check("Stop shown while the send runs", bool(wait("!!document.querySelector('[data-action=vsc-send-stop]')", 30)))
        target = os.path.join(vsc, EXPS[0])
        deadline = time.time() + 30
        while time.time() < deadline and not any(n.startswith(".big.bin.") for n in os.listdir(target)):
            time.sleep(0.1)
        time.sleep(1)
        scroll_panel()
        shot("3b-desktop-sending")
        ev("document.querySelector('[data-action=vsc-send-stop]').click()")
        gone = wait("!document.querySelector('[data-action=vsc-send-stop]') && "
                    f"document.querySelectorAll('[data-vsc-sent=stopped]').length === {len(EXPS)}", 30)
        check("Stop: the send ends, both experiments marked stopped (■)", bool(gone),
              ev("[...document.querySelectorAll('[data-vsc-sent]')].map(x => x.dataset.vscSent).join(',')"))
        partial = os.path.join(target, ".rsync-partial", "big.bin")
        check("Stop: the partial file is kept on the 'VSC' for the next send",
              os.path.isfile(partial) and 0 < os.path.getsize(partial) < 8_000_000,
              os.listdir(target))
        check("Stop: the next experiment was not started", not os.path.exists(os.path.join(vsc, EXPS[1], "big.bin"))
              and not os.path.isdir(os.path.join(vsc, EXPS[1], ".rsync-partial")))
        check("Stop: still connected (the master connection stays)", bool(ev("!!document.querySelector('[data-vsc-connected]')")))
        alive = subprocess.run(["pgrep", "-f", f"rsync.*{root}"], capture_output=True).stdout.decode().split()
        check("Stop: no rsync left", not alive, alive)
        scroll_panel()
        shot("3c-desktop-stopped")
        os.unlink(os.path.join(fake, "slow"))
        ev("document.querySelector('[data-action=vsc-send-date]').click()")
        done = wait(f"document.querySelectorAll('[data-vsc-sent=done]').length === {len(EXPS)}", 60)
        check("sending again finishes both (through the same connection)", bool(done) and all(
            open(os.path.join(root, e, "big.bin"), "rb").read() == open(os.path.join(vsc, e, "big.bin"), "rb").read() for e in EXPS))
        ev("document.querySelector('[data-action=vsc-disconnect]').click()")
        check("Disconnect: Connect to VSC again", bool(wait("!!document.querySelector('[data-action=vsc-connect]')", 20)))

        # 4. phone: a login asking for Enter after the link
        with open(os.path.join(fake, "mode"), "w") as fh:
            fh.write("enter")
        check("phone: panel and VSC column", bool(open_tab(PHONE)))
        check("phone: no sideways page scroll", bool(ev("document.documentElement.scrollWidth <= window.innerWidth + 1")),
              ev("document.documentElement.scrollWidth"))
        ev("document.querySelector('[data-action=vsc-connect]').click()")
        prompt = wait("document.querySelector('[data-vsc-prompt-text]')?.textContent", 30)
        check("phone: link and ssh's question shown", prompt == "Press ENTER once you approved it:"
              and ev("document.querySelector('[data-vsc-link]')?.getAttribute('href')") == LINK, prompt)
        check("phone: still no sideways page scroll", bool(ev("document.documentElement.scrollWidth <= window.innerWidth + 1")),
              ev("document.documentElement.scrollWidth"))
        check("phone: link is a big tap target", (ev("document.querySelector('[data-vsc-link]').getBoundingClientRect().height") or 0) >= 40)
        ev("document.querySelector('[data-vsc-login]').scrollIntoView({block: 'start'}); window.scrollBy(0, -60)")
        shot("4-phone-approve")
        ev("document.querySelector('[data-action=vsc-answer]').click()")
        check("phone: Press Enter answers", bool(wait("!document.querySelector('[data-vsc-prompt]')", 20)))
        with open(os.path.join(fake, "approved"), "w") as fh:
            fh.write("yes")
        check("phone: connected", bool(wait("!!document.querySelector('[data-vsc-connected]')", 30)))
        os.unlink(os.path.join(fake, "approved"))
        with open(os.path.join(root, EXPS[0], "new.txt"), "w") as fh:
            fh.write("new")
        ev(f"document.querySelector('[data-vsc-row=\"{EXPS[0]}\"] [data-action=vsc-send]').click()")
        deadline = time.time() + 40
        while time.time() < deadline and not os.path.exists(os.path.join(vsc, EXPS[0], "new.txt")):
            time.sleep(0.3)
        check("phone: the new file reached the 'VSC'", os.path.exists(os.path.join(vsc, EXPS[0], "new.txt")))
        scroll_panel()
        shot("5-phone-connected")
        ev("document.querySelector('[data-action=vsc-pull-command]').click()")
        command = wait("document.querySelector('[data-vsc-command]')?.textContent")
        check("phone: Command for the VSC uses the VSC folder", bool(command) and command.endswith(f"{vsc}/")
              and all(f"/./{e}/" in command for e in EXPS), command)
        # Cancel a login being made
        ev("document.querySelector('[data-action=vsc-disconnect]').click()")
        wait("!!document.querySelector('[data-action=vsc-connect]')", 20)
        ev("document.querySelector('[data-action=vsc-connect]').click()")
        wait("!!document.querySelector('[data-vsc-link]')", 30)
        ev("document.querySelector('[data-action=vsc-connect-cancel]').click()")
        check("phone: Cancel ends the login", bool(wait("!document.querySelector('[data-vsc-login]') && "
                                                        "!!document.querySelector('[data-action=vsc-connect]')", 20)))
    finally:
        subprocess.run([real_ssh, "-O", "exit", "-o", "ControlPath=" + os.path.join(control_dir(home), "%C"), "localhost"],
                       capture_output=True)
        if chrome:
            chrome.close()
        server.terminate()
        server.wait(10)
    print("FAILED: " + ", ".join(failures) if failures else "ALL PASS")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:2]))
