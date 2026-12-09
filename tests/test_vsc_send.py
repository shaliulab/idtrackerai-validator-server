"""The Data collector's "Send to VSC" (vsc_send.py): python -m unittest tests.test_vsc_send

Everything happens in a temporary folder: the real rsync runs with a fake ssh that runs the "VSC"
command here (with $FLYHOSTEL_VIDEOS of the fake VSC), or one that fails as the VSC firewall does
(no answer) or as a refused key does. Nothing reaches a real host."""
import json
import os
import shutil
import tempfile
import textwrap
import time
import unittest
from unittest import mock

from flask import Flask

from idtrackerai_validator_server import vsc_connect, vsc_send

EXPERIMENT = "FlyHostel1/4X/2026-12-04_15-00-00"
OTHER = "FlyHostel3/6X/2026-12-04_15-00-00"


def write(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as handle:
        handle.write(text)


def read(path):
    with open(path) as handle:
        return handle.read()


def slow_send(test, root, size=3_000_000, bwlimit=200):
    """A big file in EXPERIMENT and rsync limited to `bwlimit` KB/s (~15 s): a send that is still
    running when Stop is pressed."""
    write(os.path.join(root, EXPERIMENT, "big.bin"), "x" * size)
    real = vsc_send.push_arguments
    patcher = mock.patch.object(vsc_send, "push_arguments",
                                lambda *a, **k: [f"--bwlimit={bwlimit}", *real(*a, **k)])
    patcher.start()
    test.addCleanup(patcher.stop)          # (stopping twice is fine)
    return patcher


def rsyncs_of(folder):
    """pids of rsync / ssh processes whose command line names `folder`"""
    import psutil
    out = []
    for p in psutil.process_iter(["pid", "cmdline", "name"]):
        try:
            if any(folder in part for part in (p.info["cmdline"] or [])) and p.info["name"] in ("rsync", "ssh", "bash"):
                out.append(p.info["pid"])
        except Exception:      # noqa: BLE001
            pass
    return out


def stop_and_check(test, job, root, vsc):
    """Stop a running send of [EXPERIMENT, OTHER] while EXPERIMENT is sent: both stopped, the partial
    file kept for the next send, the lock released, no rsync left; sending again finishes it."""
    deadline = time.time() + 20
    while job.items[0]["progress"] < 0.05 and time.time() < deadline:
        time.sleep(0.05)
    test.assertEqual(job.status, "running", job.to_dict())
    test.assertGreater(job.items[0]["progress"], 0)
    test.assertTrue(vsc_send.stop_send())
    test.assertTrue(vsc_send.stopping())
    started = time.time()
    while job.status == "running" and time.time() - started < 15:
        time.sleep(0.05)
    test.assertLess(time.time() - started, 12)
    test.assertEqual(job.status, "done", job.to_dict())
    test.assertEqual([i["status"] for i in job.items], ["stopped", "stopped"])
    test.assertEqual(job.result["stopped"], [EXPERIMENT, OTHER])
    test.assertEqual(job.result["failed"], [])
    test.assertEqual(vsc_send.sent()[EXPERIMENT]["status"], "stopped")
    test.assertEqual(vsc_send.sent()[OTHER]["error"], "stopped before it started")
    test.assertFalse(os.path.exists(os.path.join(vsc, OTHER)))           # never started
    partial = os.path.join(vsc, EXPERIMENT, ".rsync-partial", "big.bin")
    test.assertTrue(os.path.isfile(partial), os.listdir(os.path.join(vsc, EXPERIMENT)))
    test.assertGreater(os.path.getsize(partial), 0)
    test.assertFalse(os.path.exists(os.path.join(vsc, EXPERIMENT, "big.bin")))
    test.assertFalse(vsc_send._lock.locked())
    test.assertFalse(vsc_send.stopping())
    test.assertFalse(vsc_send.stop_send())                                # nothing runs
    time.sleep(0.3)
    test.assertEqual(rsyncs_of(os.path.join(root, EXPERIMENT)), [])
    return os.path.getsize(partial)


@unittest.skipIf(os.name == "nt" or shutil.which("rsync") is None, "needs rsync")
class VscSend(unittest.TestCase):

    def setUp(self):
        self.tmp = os.path.realpath(tempfile.mkdtemp(prefix="test_vsc_"))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.root, self.vsc, self.bin = self.path("videos"), self.path("vsc", "videos"), self.path("bin")
        for folder in (self.root, self.vsc, self.bin, self.path("drive1"), self.path("drive3")):
            os.makedirs(folder)
        # FlyHostelN are links to other drives here, as on cv3
        os.symlink(self.path("drive1"), os.path.join(self.root, "FlyHostel1"))
        os.symlink(self.path("drive3"), os.path.join(self.root, "FlyHostel3"))
        for experiment in (EXPERIMENT, OTHER):
            folder = os.path.join(self.root, experiment)
            write(os.path.join(folder, "metadata.yaml"), "chunksize: 45000\n")
            write(os.path.join(folder, "000000.mp4"), "video" * 1000)
            write(os.path.join(folder, "idtrackerai", "session_000000", "x.npy"), "blobs")
        self.ssh("ok")
        self.patch(os.environ, "PATH", self.bin + os.pathsep + os.environ["PATH"])
        self.patch(os.environ, "FLYHOSTEL_VIDEOS", self.root)
        self.patch(vsc_send, "CONFIG_FILE", self.path("config", "vsc.json"))
        self.patch(vsc_send, "SENT_FILE", self.path("cache", "vsc_sent.json"))
        self.patch(vsc_send, "DEFAULTS", {"host": "login", "user": "", "videos": "", "pull_host": "cv3",
                                          "persist_hours": "8"})
        self.patch(vsc_connect, "CONTROL_DIR", self.path("ctl"))
        vsc_send._last_check.clear()

    def path(self, *parts):
        return os.path.join(self.tmp, *parts)

    def patch(self, where, name, value):
        patcher = mock.patch.dict(where, {name: value}) if where is os.environ else mock.patch.object(where, name, value)
        patcher.start()
        self.addCleanup(patcher.stop)

    def ssh(self, kind):
        """The fake ssh: `ok` runs the command here as the VSC (its $FLYHOSTEL_VIDEOS set), `firewall`
        never connects, `denied` is refused."""
        body = {
            "ok": f'export FLYHOSTEL_VIDEOS={self.vsc}\nwhile [ "$1" = -o ] || [ "$1" = -l ]; do shift 2; done\nshift\nexec bash -c "$*"\n',
            "firewall": 'echo "ssh: connect to host login.hpc.kuleuven.be port 22: Connection timed out" >&2\nexit 255\n',
            "denied": 'echo "vsc12345@login.hpc.kuleuven.be: Permission denied (publickey)." >&2\nexit 255\n',
        }[kind]
        target = self.path("bin", "ssh")
        write(target, "#!/bin/bash\n" + body)
        os.chmod(target, 0o755)

    def wait(self, job):
        deadline = time.time() + 30
        while job.status == "running" and time.time() < deadline:
            time.sleep(0.05)
        return job

    # ---- check --------------------------------------------------------------------------------

    def test_check_resolves_videos(self):
        result = vsc_send.check()
        self.assertTrue(result["ok"], result)
        self.assertEqual(result["videos"], self.vsc)
        self.assertEqual(result["videos_env"], self.vsc)
        self.assertTrue(result["rsync"].startswith("rsync"))

    def test_check_configured_folder_missing(self):
        vsc_send.save_settings({"videos": self.path("vsc", "nothing")})
        result = vsc_send.check()
        self.assertFalse(result["ok"])
        self.assertEqual(result["kind"], "videos")

    def test_check_firewall(self):
        self.ssh("firewall")
        result = vsc_send.check()
        self.assertFalse(result["ok"])
        self.assertEqual(result["kind"], "firewall")
        self.assertIn("cv3 is not unlocked at the VSC firewall: open https://firewall.vscentrum.be/", result["error"])
        self.assertIn("then press Send again", result["error"])

    def test_check_denied(self):
        self.ssh("denied")
        result = vsc_send.check()
        self.assertEqual(result["kind"], "auth")
        self.assertIn("Connect to VSC", result["error"])

    def test_settings_refuse_shell(self):
        for values in ({"host": "login; rm -rf /"}, {"videos": "relative/path"}, {"videos": "/a/$(x)"},
                       {"user": "a b"}, {"videos": "/a/../b"}, {"pull_host": "cv3 x"}, {"persist_hours": "0"},
                       {"persist_hours": "25"}, {"persist_hours": "8; x"}):
            with self.assertRaises(ValueError, msg=values):
                vsc_send.save_settings(values)
        saved = vsc_send.save_settings({"user": "vsc1", "videos": "/scratch/leuven/x/videos/"})
        self.assertEqual(saved["videos"], "/scratch/leuven/x/videos")
        self.assertEqual(vsc_send.destination(saved), "vsc1@login")
        self.assertEqual(json.loads(read(vsc_send.CONFIG_FILE))["user"], "vsc1")

    # ---- send ---------------------------------------------------------------------------------

    def test_send_layout_and_skip(self):
        job = self.wait(vsc_send.start_send([EXPERIMENT, OTHER], self.root))
        self.assertEqual(job.status, "done", job.to_dict())
        for experiment in (EXPERIMENT, OTHER):
            there = os.path.join(self.vsc, experiment)
            self.assertEqual(read(os.path.join(there, "000000.mp4")), "video" * 1000)
            self.assertEqual(read(os.path.join(there, "idtrackerai", "session_000000", "x.npy")), "blobs")
        # FlyHostelN arrives as a folder, not as the link it is here
        self.assertFalse(os.path.islink(os.path.join(self.vsc, "FlyHostel1")))
        self.assertTrue(os.path.isdir(os.path.join(self.vsc, "FlyHostel1")))
        self.assertEqual(sorted(os.listdir(self.vsc)), ["FlyHostel1", "FlyHostel3"])
        self.assertEqual(vsc_send.sent()[EXPERIMENT]["status"], "done")
        # a file already there (same size and time) is not sent again
        there = os.path.join(self.vsc, EXPERIMENT, "000000.mp4")
        stat = os.stat(there)
        write(there, "VIDEO" * 1000)
        os.utime(there, ns=(stat.st_atime_ns, stat.st_mtime_ns))
        write(os.path.join(self.root, EXPERIMENT, "001.txt"), "new")
        job = self.wait(vsc_send.start_send([EXPERIMENT], self.root))
        self.assertEqual(job.status, "done", job.to_dict())
        self.assertEqual(read(there), "VIDEO" * 1000)
        self.assertEqual(read(os.path.join(self.vsc, EXPERIMENT, "001.txt")), "new")

    def test_send_refused_by_firewall(self):
        self.ssh("firewall")
        with self.assertRaises(vsc_send.SendRefused) as caught:
            vsc_send.start_send([EXPERIMENT, OTHER], self.root)
        error = caught.exception
        self.assertEqual(error.status, 409)
        self.assertEqual(error.fields["kind"], "firewall")
        self.assertIn("firewall.vscentrum.be", str(error))
        command = error.fields["command"]
        self.assertIn(f"cv3:{self.root}/./{EXPERIMENT}/", command)
        self.assertIn(f"cv3:{self.root}/./{OTHER}/", command)
        self.assertTrue(command.startswith("rsync -avhR "))
        self.assertTrue(command.endswith('"$FLYHOSTEL_VIDEOS"/'))
        self.assertFalse(os.listdir(self.vsc))
        # the lock was given back
        self.ssh("ok")
        self.assertEqual(self.wait(vsc_send.start_send([EXPERIMENT], self.root)).status, "done")

    def test_send_refuses_bad_experiments(self):
        for experiments in ([], ["FlyHostel1/4X/2026-12-05_15-00-00"], ["../etc"], [f"{EXPERIMENT}/arenas/1"]):
            with self.assertRaises(ValueError, msg=experiments):
                vsc_send.start_send(experiments, self.root)
        with self.assertRaises(vsc_send.SendRefused):
            vsc_send.start_send([EXPERIMENT], self.root, busy=lambda: {EXPERIMENT})

    def test_pull_command_with_folder(self):
        vsc_send.save_settings({"videos": "/data/leuven/videos", "pull_host": "cv3.lab"})
        command = vsc_send.pull_command([EXPERIMENT], self.root)
        self.assertEqual(command, f"rsync -avhR --partial-dir=.rsync-partial -e ssh cv3.lab:{self.root}/./{EXPERIMENT}/ "
                                  "/data/leuven/videos/")

    def test_failed_send_is_reported(self):
        # connection check passes, then rsync cannot reach the VSC (firewall closed meanwhile)
        real = vsc_send.check
        self.patch(vsc_send, "check", lambda config=None: real(config))
        vsc_send.check()
        self.ssh("ok")

        def failing(arguments, on_progress=None, stop=None):
            raise RuntimeError("rsync exited with 255: ssh: connect to host login port 22: Connection timed out")
        self.patch(vsc_send, "run_rsync", failing)
        job = self.wait(vsc_send.start_send([EXPERIMENT], self.root))
        self.assertEqual(job.status, "failed")
        self.assertIn("firewall", job.items[0]["error"])
        self.assertIn(f"/./{EXPERIMENT}/", job.result["command"])
        self.assertEqual(vsc_send.sent()[EXPERIMENT]["status"], "failed")

    def test_stop(self):
        slow = slow_send(self, self.root)
        job = vsc_send.start_send([EXPERIMENT, OTHER], self.root)
        stop_and_check(self, job, self.root, self.vsc)
        # sending again (full speed) goes on from the partial file and finishes both
        slow.stop()
        job = self.wait(vsc_send.start_send([EXPERIMENT, OTHER], self.root))
        self.assertEqual(job.status, "done", job.to_dict())
        self.assertEqual(read(os.path.join(self.vsc, EXPERIMENT, "big.bin")), "x" * 3_000_000)
        self.assertFalse(os.path.exists(os.path.join(self.vsc, EXPERIMENT, ".rsync-partial", "big.bin")))
        self.assertEqual(vsc_send.sent()[OTHER]["status"], "done")

    # ---- routes -------------------------------------------------------------------------------

    def test_routes(self):
        app = Flask(__name__)
        vsc_send.register_vsc_send(app)
        client = app.test_client()
        state = client.get("/api/collector/vsc").get_json()
        self.assertEqual(state["destination"], "login")
        self.assertIsNone(state["check"])
        self.assertTrue(state["can_edit"])
        state = client.post("/api/collector/vsc/check").get_json()
        self.assertTrue(state["check"]["ok"])
        self.assertEqual(client.post("/api/collector/vsc/settings", json={"host": "a b"}).status_code, 400)
        self.assertEqual(client.post("/api/collector/vsc/settings", json={"user": "vsc9"}).get_json()["destination"],
                         "vsc9@login")
        answer = client.post("/api/collector/vsc/command", json={"experiments": [EXPERIMENT]}).get_json()
        self.assertIn(f"/./{EXPERIMENT}/", answer["command"])
        self.ssh("firewall")
        response = client.post("/api/collector/vsc/send", json={"experiments": [EXPERIMENT]})
        self.assertEqual(response.status_code, 409)
        body = response.get_json()
        self.assertEqual(body["kind"], "firewall")
        self.assertIn(EXPERIMENT, body["command"])
        self.ssh("ok")
        response = client.post("/api/collector/vsc/send", json={"experiments": [EXPERIMENT]})
        self.assertEqual(response.status_code, 202, response.get_json())
        from idtrackerai_validator_server import jobs
        job = self.wait(jobs._jobs[response.get_json()["id"]])
        self.assertEqual(job.status, "done", job.to_dict())
        self.assertTrue(os.path.isfile(os.path.join(self.vsc, EXPERIMENT, "000000.mp4")))
        self.assertEqual(client.get("/api/collector/vsc").get_json()["sent"][EXPERIMENT]["status"], "done")


REAL_SSH = shutil.which("ssh")
LINK = "https://vsc-auth.example.test/device?code=TOKEN123"


def _localhost_ssh():
    if os.name == "nt" or not REAL_SSH or not shutil.which("rsync"):
        return False
    try:
        import subprocess
        return subprocess.run([REAL_SSH, "-o", "BatchMode=yes", "-o", "ConnectTimeout=3", "localhost", "true"],
                              capture_output=True, timeout=10, stdin=subprocess.DEVNULL).returncode == 0
    except Exception:          # noqa: BLE001
        return False


FAKE_2FA = r"""#!/bin/bash
# The VSC with two-factor logins, played by localhost: a ControlMaster login (-M) prints the
# approval link (as keyboard-interactive does, on the terminal), waits for $D/approved (and, mode
# enter, for Enter), then is the real ssh; any other login is refused unless it goes through that
# master's socket. Mode firewall: no answer.
D={fake}
REAL={real}
args=(); master=0; ctl=0
for a in "$@"; do
  case "$a" in vsc-2fa|*@vsc-2fa) a=localhost;; -M) master=1;; -O) ctl=1;; esac
  args+=("$a")
done
mode=$(cat $D/mode)
if [ $master = 1 ]; then
  if [ "$mode" = firewall ]; then sleep 0.5; echo "ssh: connect to host vsc-2fa port 22: Connection timed out" >&2; exit 255; fi
  printf '(vsc12345@vsc-2fa) Authenticate at {link} within 5 minutes.\r\n' > /dev/tty
  if [ "$mode" = enter ]; then
    printf 'Press ENTER once you approved it: ' > /dev/tty
    read -r line < /dev/tty
    echo "answered:$line" > $D/answer
  fi
  while [ ! -e $D/approved ]; do sleep 0.1; done
  if [ "$(cat $D/approved)" = no ]; then echo "vsc12345@vsc-2fa: Permission denied (keyboard-interactive)." >&2; exit 255; fi
  exec $REAL "${{args[@]}}"
fi
if [ $ctl = 0 ]; then
  cp=$(printf '%s\n' "${{args[@]}}" | sed -n 's/^ControlPath=//p' | head -1)
  if [ -z "$cp" ] || ! $REAL -O check -o "ControlPath=$cp" localhost 2>/dev/null; then
    echo "vsc12345@vsc-2fa: Permission denied (publickey,keyboard-interactive)." >&2; exit 255
  fi
fi
exec $REAL "${{args[@]}}"
"""


@unittest.skipUnless(_localhost_ssh(), "needs rsync and ssh to localhost without a password")
class VscConnect(unittest.TestCase):
    """Connect to VSC (vsc_connect.py) with a fake two-factor VSC: the link reaches the page, the
    connection is made once approved, checks and sends go through it, cancel / timeout / refusal /
    firewall end it."""

    def setUp(self):
        self.tmp = os.path.realpath(tempfile.mkdtemp(prefix="test_vscc_"))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.root, self.vsc, self.fake = self.path("videos"), self.path("vsc", "videos"), self.path("fake")
        for folder in (self.root, self.vsc, self.fake, self.path("bin")):
            os.makedirs(folder)
        write(os.path.join(self.root, EXPERIMENT, "000000.mp4"), "video" * 1000)
        write(self.path("bin", "ssh"), FAKE_2FA.format(fake=self.fake, real=REAL_SSH, link=LINK))
        os.chmod(self.path("bin", "ssh"), 0o755)
        self.mode("link")
        for where, name, value in ((os.environ, "PATH", self.path("bin") + os.pathsep + os.environ["PATH"]),
                                   (os.environ, "FLYHOSTEL_VIDEOS", self.root),
                                   (vsc_send, "CONFIG_FILE", self.path("config", "vsc.json")),
                                   (vsc_send, "SENT_FILE", self.path("cache", "vsc_sent.json")),
                                   (vsc_send, "DEFAULTS", {"host": "vsc-2fa", "user": "", "videos": self.vsc,
                                                           "pull_host": "cv3", "persist_hours": "8"}),
                                   (vsc_connect, "CONTROL_DIR", self.path("ctl")),
                                   (vsc_connect, "CONTROL_EXPLICIT", True)):
            patcher = mock.patch.dict(where, {name: value}) if where is os.environ else mock.patch.object(where, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        vsc_send._last_check.clear()
        vsc_connect._alive_cache.clear()
        vsc_connect.CONNECTION.reset()
        self.addCleanup(self.end)

    def end(self):
        vsc_connect.disconnect(vsc_send.settings())
        vsc_connect.CONNECTION.reset()

    def path(self, *parts):
        return os.path.join(self.tmp, *parts)

    def mode(self, mode):
        write(os.path.join(self.fake, "mode"), mode)

    def approve(self, answer="yes"):
        write(os.path.join(self.fake, "approved"), answer)

    def status(self):
        vsc_connect._alive_cache.clear()
        return vsc_connect.status(vsc_send.settings())

    def until(self, test, seconds=20):
        deadline = time.time() + seconds
        while time.time() < deadline:
            state = self.status()
            if test(state):
                return state
            time.sleep(0.1)
        self.fail(f"not reached: {self.status()}")

    def test_link_then_send(self):
        self.assertEqual(self.status()["state"], "idle")
        self.assertEqual(vsc_send.check()["kind"], "auth")          # BatchMode alone cannot log in
        self.assertTrue(vsc_connect.CONNECTION.start(vsc_send.settings()))
        state = self.until(lambda s: s.get("links"))
        self.assertEqual(state["state"], "connecting")
        self.assertEqual(state["links"], [LINK])
        self.assertIsNone(state["prompt"])
        self.assertEqual(oct(os.stat(self.path("ctl")).st_mode & 0o777), "0o700")
        self.approve()
        state = self.until(lambda s: s["state"] != "connecting")
        self.assertEqual(state["state"], "connected", state)
        self.assertAlmostEqual(state["until"], time.time() + 8 * 3600, delta=60)
        self.assertNotIn("links", {k for k, v in state.items() if v})       # nothing of the login kept
        # checks and sends go through the connection: no new approval
        self.assertTrue(vsc_send.check()["ok"])
        os.unlink(os.path.join(self.fake, "approved"))
        job = vsc_send.start_send([EXPERIMENT], self.root)
        deadline = time.time() + 30
        while job.status == "running" and time.time() < deadline:
            time.sleep(0.05)
        self.assertEqual(job.status, "done", job.to_dict())
        self.assertEqual(read(os.path.join(self.vsc, EXPERIMENT, "000000.mp4")), "video" * 1000)
        # connecting again reuses it
        self.assertFalse(vsc_connect.CONNECTION.start(vsc_send.settings()))
        self.assertEqual(self.status()["state"], "connected")
        vsc_connect.disconnect(vsc_send.settings())
        self.assertEqual(self.status()["state"], "idle")
        self.assertEqual(vsc_send.check()["kind"], "auth")

    def test_stop_keeps_connection(self):
        """Stop (POST /send/stop) ends the send's rsync and its ssh, never the Connect to VSC master: sends go on through it"""
        write(os.path.join(self.root, OTHER, "000000.mp4"), "other")
        app = Flask(__name__)
        vsc_send.register_vsc_send(app)
        client = app.test_client()
        self.assertEqual(client.post("/api/collector/vsc/send/stop").status_code, 409)       # nothing runs
        client.post("/api/collector/vsc/connect")
        self.until(lambda s: s.get("links"))
        self.approve()
        self.assertEqual(self.until(lambda s: s["state"] != "connecting")["state"], "connected")
        socket = os.path.join(self.path("ctl"), vsc_connect.socket_name(vsc_send.destination(vsc_send.settings())))
        import subprocess

        def master_alive():
            return subprocess.run([REAL_SSH, "-O", "check", "-o", f"ControlPath={socket}", "localhost"],
                                  capture_output=True, stdin=subprocess.DEVNULL).returncode == 0
        self.assertTrue(master_alive())
        slow = slow_send(self, self.root)
        response = client.post("/api/collector/vsc/send", json={"experiments": [EXPERIMENT, OTHER]})
        self.assertEqual(response.status_code, 202, response.get_json())
        from idtrackerai_validator_server import jobs
        job = jobs._jobs[response.get_json()["id"]]
        deadline = time.time() + 20
        while job.items[0]["progress"] < 0.05 and time.time() < deadline:
            time.sleep(0.05)
        self.assertEqual(client.get("/api/collector/vsc").get_json()["sending"], sorted([EXPERIMENT, OTHER]))
        body = client.post("/api/collector/vsc/send/stop").get_json()
        self.assertTrue(body["stopping"])
        size = stop_and_check(self, job, self.root, self.vsc)
        self.assertFalse(client.get("/api/collector/vsc").get_json()["stopping"])
        # the master connection is still there: the next send goes through it without a new approval
        self.assertTrue(master_alive())
        self.assertEqual(self.status()["state"], "connected")
        os.unlink(os.path.join(self.fake, "approved"))
        slow.stop()
        job = vsc_send.start_send([EXPERIMENT, OTHER], self.root)
        deadline = time.time() + 30
        while job.status == "running" and time.time() < deadline:
            time.sleep(0.05)
        self.assertEqual(job.status, "done", job.to_dict())
        self.assertGreater(size, 0)
        self.assertEqual(read(os.path.join(self.vsc, EXPERIMENT, "big.bin")), "x" * 3_000_000)
        self.assertEqual(read(os.path.join(self.vsc, OTHER, "000000.mp4")), "other")

    def test_enter_prompt(self):
        self.mode("enter")
        vsc_connect.CONNECTION.start(vsc_send.settings())
        state = self.until(lambda s: s.get("prompt"))
        self.assertEqual(state["prompt"], "Press ENTER once you approved it:")
        self.assertFalse(state["prompt_secret"])
        self.assertEqual(state["links"], [LINK])
        vsc_connect.CONNECTION.respond("")
        self.until(lambda s: not s.get("prompt"))
        self.approve()
        self.assertEqual(self.until(lambda s: s["state"] != "connecting")["state"], "connected")
        self.assertEqual(read(os.path.join(self.fake, "answer")).strip(), "answered:")

    def test_refused(self):
        vsc_connect.CONNECTION.start(vsc_send.settings())
        self.until(lambda s: s.get("links"))
        self.approve("no")
        state = self.until(lambda s: s["state"] != "connecting")
        self.assertEqual((state["state"], state["kind"]), ("failed", "auth"))
        self.assertIn("Connect to VSC", state["error"])

    def test_firewall(self):
        self.mode("firewall")
        vsc_connect.CONNECTION.start(vsc_send.settings())
        state = self.until(lambda s: s["state"] != "connecting")
        self.assertEqual((state["state"], state["kind"]), ("failed", "firewall"))
        self.assertIn("firewall.vscentrum.be", state["error"])
        self.assertEqual(state["links"], [])

    def test_timeout_and_cancel(self):
        with mock.patch.object(vsc_connect, "APPROVE_TIMEOUT_S", 2):
            vsc_connect.CONNECTION.start(vsc_send.settings())
            state = self.until(lambda s: s["state"] != "connecting")
        self.assertEqual((state["state"], state["kind"]), ("failed", "timeout"))
        vsc_connect.CONNECTION.start(vsc_send.settings())
        self.until(lambda s: s.get("links"))
        proc = vsc_connect.CONNECTION.proc
        self.assertTrue(vsc_connect.CONNECTION.cancel())
        self.assertIsNotNone(proc.poll())
        self.approve()
        time.sleep(0.5)
        self.assertEqual(self.status()["state"], "cancelled")

    def test_control_dir(self):
        folder = vsc_connect.control_dir()
        self.assertEqual(folder, self.path("ctl"))
        self.assertEqual(oct(os.stat(folder).st_mode & 0o777), "0o700")
        os.makedirs(self.path("open"), mode=0o755)
        with mock.patch.object(vsc_connect, "CONTROL_DIR", self.path("open")):
            vsc_connect.control_dir()
        self.assertEqual(oct(os.stat(self.path("open")).st_mode & 0o777), "0o700")
        path = vsc_connect.control_path(vsc_send.settings())
        self.assertEqual(os.path.basename(path), vsc_connect.socket_name("vsc-2fa"))
        self.assertEqual(len(os.path.basename(path)), 16)

    def test_default_paths_are_short(self):
        """lab_paths' default on cv3 (XDG_RUNTIME_DIR=/run/user/1000) and without XDG_RUNTIME_DIR with a long
        HOME: the socket path plus ssh's temporary suffix fits (v1.23.0's ~/.cache/... did not)."""
        import subprocess
        import sys
        code = "from idtrackerai_validator_server import lab_paths as l; print(l.VSC_CONTROL_DIR)"
        base = {k: v for k, v in os.environ.items() if k not in ("VSC_CONTROL_DIR", "XDG_RUNTIME_DIR")}
        long_home = self.path("h" * 120)
        for extra, expected in (({"XDG_RUNTIME_DIR": "/run/user/1000"}, "/run/user/1000/idtv-vsc"),
                                ({"HOME": long_home}, f"/tmp/idtv-vsc-{os.getuid()}")):
            out = subprocess.run([sys.executable, "-c", code], env=dict(base, **extra), capture_output=True,
                                 text=True, check=True).stdout.strip()
            self.assertEqual(out, expected)
            socket = os.path.join(out, vsc_connect.socket_name("login"))
            self.assertLessEqual(len(socket) + vsc_connect.SSH_TEMP_SUFFIX, vsc_connect.SOCKET_MAX)
            self.assertLessEqual(len(socket) + 17, 104)          # macOS's sun_path, ssh's ".<16 random>"
        old = os.path.join("/home/vibflysleep/.cache/idtrackerai-validator/vsc-ssh", "5" * 40)   # v1.23.0 on cv3
        self.assertGreater(len(old) + 17, 104)

    def test_too_long(self):
        long = self.path("x" * 80)
        with mock.patch.object(vsc_connect, "CONTROL_DIR", long):
            with self.assertRaises(vsc_connect.Unavailable) as caught:
                vsc_connect.control_dir()
            self.assertIn("VSC_CONTROL_DIR", str(caught.exception))
            self.assertIn("too long", str(caught.exception))
            self.assertEqual(vsc_connect.mux_options(vsc_send.settings()), [])     # sends: plain ssh
            self.assertFalse(vsc_connect.CONNECTION.start(vsc_send.settings()))
            state = self.status()
            self.assertEqual((state["state"], state["kind"]), ("failed", "unavailable"))
            self.assertIn("VSC_CONTROL_DIR", state["error"])
            self.assertFalse(os.path.exists(long))
            # the default (not set by $VSC_CONTROL_DIR) falls back to the short folder
            with mock.patch.multiple(vsc_connect, CONTROL_EXPLICIT=False, CONTROL_FALLBACK=self.path("fb")):
                self.assertEqual(vsc_connect.control_dir(), self.path("fb"))
                with mock.patch.object(vsc_connect, "CONTROL_DIR", "/proc/no-such/idtv-vsc"):
                    self.assertEqual(vsc_connect.control_dir(), self.path("fb"))   # not writable

    def test_not_a_private_folder(self):
        os.makedirs(self.path("real"))
        os.symlink(self.path("real"), self.path("link"))
        with mock.patch.object(vsc_connect, "CONTROL_DIR", self.path("link")):
            with self.assertRaises(vsc_connect.Unavailable):
                vsc_connect.control_dir()

    def test_windows(self):
        with mock.patch.object(vsc_connect.os, "name", "nt"):
            with self.assertRaises(vsc_connect.Unavailable):
                vsc_connect.control_dir()
            self.assertEqual(vsc_connect.mux_options(vsc_send.settings()), [])
            self.assertFalse(vsc_connect.CONNECTION.start(vsc_send.settings()))
            state = self.status()
        self.assertEqual((state["state"], state["kind"]), ("failed", "unavailable"))
        self.assertIn("Windows", state["error"])

    def test_routes(self):
        app = Flask(__name__)
        vsc_send.register_vsc_send(app)
        client = app.test_client()
        self.assertEqual(client.get("/api/collector/vsc").get_json()["connection"]["state"], "idle")
        client.post("/api/collector/vsc/connect")
        state = self.until(lambda s: s.get("links"))
        body = client.get("/api/collector/vsc").get_json()["connection"]
        self.assertEqual(body["links"], [LINK])
        self.assertEqual(client.post("/api/collector/vsc/connect/respond", json={"text": ""}).status_code, 200)
        body = client.post("/api/collector/vsc/connect/cancel").get_json()["connection"]
        self.assertEqual(body["state"], "cancelled")
        self.assertEqual(client.post("/api/collector/vsc/connect/respond", json={"text": ""}).status_code, 409)
        client.post("/api/collector/vsc/connect")
        self.until(lambda s: s.get("links"))
        self.approve()
        self.until(lambda s: s["state"] == "connected")
        self.assertEqual(client.post("/api/collector/vsc/check").get_json()["check"]["ok"], True)
        self.assertEqual(client.post("/api/collector/vsc/disconnect").get_json()["connection"]["state"], "idle")
        with mock.patch("idtrackerai_validator_server.pipeline_csv.may_edit", lambda: (False, "not from here")):
            app = Flask(__name__)
            vsc_send.register_vsc_send(app)
            client = app.test_client()
            self.assertEqual(client.post("/api/collector/vsc/connect").status_code, 403)
            self.assertEqual(client.post("/api/collector/vsc/disconnect").status_code, 403)
            self.assertNotIn("links", client.get("/api/collector/vsc").get_json()["connection"])


if __name__ == "__main__":
    unittest.main()
