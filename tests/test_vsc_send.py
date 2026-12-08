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

from idtrackerai_validator_server import vsc_send

EXPERIMENT = "FlyHostel1/4X/2026-12-04_15-00-00"
OTHER = "FlyHostel3/6X/2026-12-04_15-00-00"


def write(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as handle:
        handle.write(text)


def read(path):
    with open(path) as handle:
        return handle.read()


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
        self.patch(vsc_send, "DEFAULTS", {"host": "login", "user": "", "videos": "", "pull_host": "cv3"})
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

    def test_settings_refuse_shell(self):
        for values in ({"host": "login; rm -rf /"}, {"videos": "relative/path"}, {"videos": "/a/$(x)"},
                       {"user": "a b"}, {"videos": "/a/../b"}, {"pull_host": "cv3 x"}):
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

        def failing(arguments, on_progress=None):
            raise RuntimeError("rsync exited with 255: ssh: connect to host login port 22: Connection timed out")
        self.patch(vsc_send, "run_rsync", failing)
        job = self.wait(vsc_send.start_send([EXPERIMENT], self.root))
        self.assertEqual(job.status, "failed")
        self.assertIn("firewall", job.items[0]["error"])
        self.assertIn(f"/./{EXPERIMENT}/", job.result["command"])
        self.assertEqual(vsc_send.sent()[EXPERIMENT]["status"], "failed")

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


if __name__ == "__main__":
    unittest.main()
