"""How to use → Updates on a SCRATCH server installed with pip (not a git checkout): the copyable command and the
"Install … with pip and restart" button, in headless Chrome.

    python tests/browser/update_pip.py BASE GITHUB_CONFIG NEW_TAG OUTDIR [--fail-tag TAG] [--phone]

BASE: the scratch server (a fresh env with an older release installed by pip, started with VALIDATOR_UPDATE_API /
_WEB / _REPO pointing at tests/mock_github.py, which serves GITHUB_CONFIG). Refused when the server is a git
install, runs from the live env or checkout, or is not on a loopback address (only those may update).
Steps, printing PASS / FAIL lines, screenshots in OUTDIR:
1. latest = the running version: "Up to date" (update_uptodate);
2. GITHUB_CONFIG's latest set to NEW_TAG: Check for updates shows the release, the button, and the pip command as
   one block with a Copy button: the server's own python -m pip install --upgrade, no advice ("restart") inside it;
   the restart advice is not in any command (update_before);
3. --fail-tag: a release pip cannot install here (e.g. one without prebuilt web interface while only an old
   Node.js is on PATH): the button ends "Rolled back", pip's reason shown, the same server still answering, the
   installed version unchanged (update_pip_failed);
4. Copy says Copied and the clipboard holds the command; the button (confirm accepted) starts the update: the steps and pip's output are shown
   (update_running), the server restarts, the page reloads by itself and runs NEW_TAG (update_after): /api/health
   and the app bar's version say so, the panel says Updated."""
import base64
import json
import os
import sys
import time
import urllib.parse
import urllib.request

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from idtrackerai_validator_server.pe_record import Chrome  # noqa: E402

PHONE = "--phone" in sys.argv
argv = sys.argv[1:]
FAIL_TAG = None
if "--fail-tag" in argv:
    i = argv.index("--fail-tag")
    FAIL_TAG = argv[i + 1]
    del argv[i:i + 2]
args = [a for a in argv if not a.startswith("--")]
BASE, CONFIG, NEW_TAG, OUT = args[0].rstrip("/"), os.path.abspath(args[1]), args[2], os.path.abspath(args[3])
os.makedirs(OUT, exist_ok=True)
VIEW = (390, 844) if PHONE else (1400, 1000)
results = []


def check(name, ok, detail=""):
    results.append(bool(ok))
    print(("PASS " if ok else "FAIL ") + name + (f": {detail}" if detail else ""), flush=True)


def get(path, timeout=60):
    with urllib.request.urlopen(BASE + path, timeout=timeout) as r:
        return json.loads(r.read())


def set_latest(tag):
    with open(CONFIG, encoding="utf-8") as f:
        cfg = json.load(f)
    cfg["latest"] = tag
    with open(CONFIG + ".tmp", "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=1)
    os.replace(CONFIG + ".tmp", CONFIG)


class Page:
    def __init__(self, c):
        self.c = c

    def js(self, code):
        return self.c.evaluate(code, await_promise=True)

    def wait(self, js, what="", timeout=120):
        t0 = time.time()
        while time.time() - t0 < timeout:
            try:
                v = self.js(js)
            except Exception:   # noqa: BLE001 — the page is reloading
                v = None
            if v:
                return v
            time.sleep(0.3)
        raise TimeoutError(what or js)

    def shot(self, name):
        data = self.c.send("Page.captureScreenshot", {"format": "png", "captureBeyondViewport": False})
        path = os.path.join(OUT, name + ("_phone" if PHONE else "_desktop") + ".png")
        with open(path, "wb") as handle:
            handle.write(base64.b64decode(data["data"]))
        print("screenshot", path, flush=True)

    def open_updates(self):
        self.c.send("Page.navigate", {"url": BASE + "/"})
        self.wait("!!document.querySelector('.app-title')", "the app")
        time.sleep(1)
        self.js("window.dispatchEvent(new KeyboardEvent('keydown', {key: '9', code: 'Digit9', ctrlKey: true, bubbles: true})); true")
        self.wait("!!document.querySelector('[data-action=update-check]')", "the Updates section")
        self.js("window.confirm = () => true; document.getElementById('help-updates').scrollIntoView({block: 'start'}); true")
        time.sleep(0.5)

    def press_check(self, state):
        self.js("document.querySelector('[data-action=update-check]').click(); true")
        self.wait(f"document.querySelector('[data-update-check]')?.dataset.updateCheck === '{state}'", state)
        time.sleep(0.5)
        self.js("document.querySelector('.upd').scrollIntoView({block: 'start'}); true")
        time.sleep(0.3)


def main():
    health = get("/api/health")
    check_ = get("/api/update/check")
    install = check_.get("install") or {}
    live = ("idtrackerai-viewer" in (install.get("python") or "") or "opt/idtrackerai-validator-server" in (install.get("root") or ""))
    if install.get("kind") != "pip" or live or not urllib.parse.urlparse(BASE).hostname in ("127.0.0.1", "localhost", "::1"):
        sys.exit("refused: {} is not a scratch pip install on a loopback address ({})".format(BASE, install))
    old = health["version"]
    print("running", old, "pid", health["pid"], "python", install.get("python"), flush=True)

    c = Chrome(OUT, viewport=VIEW)
    c.open_page(VIEW)
    try:
        c.send("Browser.grantPermissions", {"origin": BASE, "permissions": ["clipboardReadWrite", "clipboardSanitizedWrite"]},
               session=False)
    except Exception as error:   # noqa: BLE001
        print("clipboard permission not granted:", error)
    if PHONE:
        c.send("Emulation.setDeviceMetricsOverride", {"width": 390, "height": 844, "deviceScaleFactor": 2, "mobile": True})
    p = Page(c)
    try:
        set_latest("v" + old)
        p.open_updates()
        p.press_check("up_to_date")
        check("up to date when the latest release is the running one", "Up to date" in p.js("document.querySelector('.upd').innerText"))
        p.shot("update_uptodate")

        set_latest(NEW_TAG)
        p.press_check("update_available")
        commands = p.js("[...document.querySelectorAll('[data-update-command]')].map((e) => e.dataset.updateCommand)")
        button = p.js("document.querySelector('[data-action=update-apply]')?.innerText || ''")
        check("one command shown", len(commands) == 1, commands)
        check("it is the server's own python -m pip install --upgrade of the release",
              commands and commands[0].startswith(install["python"]) and " -m pip install --upgrade " in commands[0]
              and NEW_TAG + ".tar.gz" in commands[0], commands)
        check("no advice inside the command", commands and all("restart" not in c.lower() and "then" not in c.lower() for c in commands))
        check("the command shown is the one /api/update/check gives", commands == check_and_cmds())
        check("Copy button next to it", p.js("!!document.querySelector('[data-update-command] [data-action=update-copy]')"))
        check("the install button", button.strip().startswith("Install " + NEW_TAG.lstrip("v") + " with pip"), button)
        p.shot("update_before")

        # a real click (a user gesture: the clipboard refuses a script's click), on a focused page
        c.send("Emulation.setFocusEmulationEnabled", {"enabled": True})
        x, y = p.js("(() => { const r = document.querySelector('[data-action=update-copy]').getBoundingClientRect();"
                    " return [r.left + r.width / 2, r.top + r.height / 2]; })()")
        for kind in ("mousePressed", "mouseReleased"):
            c.send("Input.dispatchMouseEvent", {"type": kind, "x": x, "y": y, "button": "left", "clickCount": 1})
        copied = p.wait("(() => { const t = document.querySelector('[data-action=update-copy]').innerText.trim();"
                        " return t !== 'Copy' ? t : null; })()", "Copy reacts", timeout=5)
        check("Copy copies the command", copied == "Copied", copied)
        try:
            pasted = p.js("navigator.clipboard.readText()")
            check("the clipboard holds exactly the command", pasted == commands[0], pasted)
        except Exception as error:   # noqa: BLE001
            print("clipboard not readable here:", error)

        if FAIL_TAG:
            fail_first(p, health, install)
            set_latest(NEW_TAG)
            p.press_check("update_available")
            # the state was update_available already: wait for the answer of this check, not the last one
            p.wait("(document.querySelector('[data-action=update-apply]')?.innerText || '').includes("
                   f"'Install {NEW_TAG.lstrip('v')} ')", "the check names " + NEW_TAG)

        p.js("document.querySelector('[data-action=update-apply]').click(); true")
        p.wait("document.querySelector('[data-update-state]')?.dataset.updateState === 'running'", "running")
        p.wait("(document.querySelector('.upd-log')?.innerText || '').includes('pip install')", "pip's output in the log", timeout=300)
        time.sleep(2)
        p.js("document.querySelector('.upd-progress').scrollIntoView({block: 'start'}); true")
        p.shot("update_running")
        log = p.js("document.querySelector('.upd-log')?.innerText || ''")
        check("the log shows exactly the command shown", ("$ " + commands[0]) in log)

        # the page reloads by itself once the new version answers
        t0 = time.time()
        while time.time() - t0 < 900:
            try:
                h = get("/api/health", timeout=5)
                if h["version"] == NEW_TAG.lstrip("v"):
                    break
            except Exception:   # noqa: BLE001 — restarting
                pass
            time.sleep(2)
        h = get("/api/health")
        check("the new version answers /api/health", h["version"] == NEW_TAG.lstrip("v") and h["pid"] != health["pid"], h)
        status = get("/api/update/status")["status"]
        check("the update ended done", status and status["state"] == "done", status and status.get("message"))
        p.wait("(document.querySelector('.app-version')?.innerText || '').includes('{}')".format(NEW_TAG.lstrip("v")),
               "the page reloaded with the new version", timeout=120)
        check("the page reloaded and runs " + NEW_TAG, True)
        p.open_updates()
        p.wait("document.querySelector('[data-update-state]')?.dataset.updateState === 'done'", "Updated in the panel")
        p.press_check("up_to_date")
        p.js("document.querySelector('.upd').scrollIntoView({block: 'start'}); true")
        check("Updated and up to date afterwards", "Updated from " + old in p.js("document.querySelector('.upd').innerText"))
        p.shot("update_after")
        over = p.js("document.documentElement.scrollWidth - document.documentElement.clientWidth")
        check("no sideways scroll", over <= 0, over)
    finally:
        c.close()
    print("{} of {} checks passed".format(sum(results), len(results)))
    sys.exit(0 if all(results) else 1)


def installed_version(python):
    import subprocess
    return subprocess.run([python, "-c", "import importlib.metadata as m; print(m.version('idtrackerai_validator_server'))"],
                          capture_output=True, text=True, cwd="/").stdout.strip()


def fail_first(p, health, install):
    set_latest(FAIL_TAG)
    p.press_check("update_available")
    before = installed_version(install["python"])
    p.js("document.querySelector('[data-action=update-apply]').click(); true")
    p.wait("document.querySelector('[data-update-state]')?.dataset.updateState === 'running'", "running")
    p.wait("['rolled_back', 'rollback_failed', 'failed', 'done'].includes("
           "document.querySelector('[data-update-state]')?.dataset.updateState)", "the failed update ends", timeout=900)
    time.sleep(1)
    status = get("/api/update/status")["status"]
    check("a release pip cannot install ends rolled back, the server not restarted",
          status["state"] == "rolled_back" and "not restarted" in status["message"], status["message"])
    check("pip's reason is shown", "pip install exited" in p.js("document.querySelector('.upd-progress').innerText"),
          status["message"])
    check("the same server still answers", get("/api/health") == health)
    check("the installed version is unchanged", installed_version(install["python"]) == before, before)
    p.js("document.querySelector('.upd-progress').scrollIntoView({block: 'start'}); true")
    time.sleep(0.5)
    p.shot("update_pip_failed")


def check_and_cmds():
    return get("/api/update/check")["commands"]


if __name__ == "__main__":
    main()
