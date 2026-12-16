"""updater.PipUpdate on a real venv: the Update button of a plain pip install.

A throw-away venv gets a stand-in `idtrackerai_validator_server` 1.0.0 (requiring tinydep==1.0); the "release"
2.0.0 (requiring tinydep>=2) is a GitHub-style tag archive served by a local http server
($VALIDATOR_UPDATE_WEB pointed at it), and pip runs offline (PIP_NO_INDEX, PIP_FIND_LINKS). The restart and
health check are stubbed (the real ones: tests/browser/update_pip.py). Checked: the command run is the one
shown, the new version is installed; pip failing and the health check failing both put back 1.0.0, its files
(console script included) and tinydep 1.0.

    python -m unittest tests.test_pip_update        (needs network once, for setuptools / wheel wheels)
"""
import functools
import http.server
import json
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import threading
import unittest
from unittest import mock

from idtrackerai_validator_server import lab_paths, updater

REPO = "lab/validator"


def write(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write(text)


def make_source(folder, name, version, requires=(), module=None, script=False):
    module = module or name
    write(os.path.join(folder, module, "__init__.py"), "VERSION = {!r}\n".format(version))
    entry = ("entry_points={{'console_scripts': ['fake-validator={}:VERSION.__str__']}},".format(module)
             if script else "")
    write(os.path.join(folder, "setup.py"),
          "from setuptools import setup\nsetup(name={!r}, version={!r}, packages=[{!r}], install_requires={!r}, {})\n"
          .format(name, version, module, list(requires), entry))
    return folder


class PipUpdateTest(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp(prefix="pip_update_")
        cls.links = os.path.join(cls.tmp, "links")
        cls.web = os.path.join(cls.tmp, "web")
        os.makedirs(cls.links)
        build = os.path.join(cls.tmp, "build")
        # build backend for the sdist pip builds from the archive, offline
        got = subprocess.run([sys.executable, "-m", "pip", "download", "--no-deps", "-d", cls.links,
                              "setuptools<70", "wheel"], capture_output=True, text=True)
        if got.returncode != 0:
            shutil.rmtree(cls.tmp)
            raise unittest.SkipTest("cannot fetch setuptools / wheel: " + got.stderr[-300:])

        def wheel(src):
            subprocess.run([sys.executable, "-m", "pip", "wheel", "--no-deps", "--no-build-isolation", "-w", cls.links,
                            src], check=True, capture_output=True)

        for version in ("1.0", "2.0"):
            wheel(make_source(os.path.join(build, "tinydep" + version), "tinydep", version))
        wheel(make_source(os.path.join(build, "app1"), "idtrackerai_validator_server", "1.0.0",
                          ["tinydep==1.0"], script=True))
        # the release: GitHub's archive of the tag (top folder <repo>-<version>/)
        src = make_source(os.path.join(build, "validator-2.0.0"), "idtrackerai_validator_server", "2.0.0",
                          ["tinydep>=2"], script=True)
        archive = os.path.join(cls.web, REPO, "archive", "refs", "tags", "v2.0.0.tar.gz")
        os.makedirs(os.path.dirname(archive))
        with tarfile.open(archive, "w:gz") as t:
            t.add(src, arcname="validator-2.0.0")

        class Quiet(http.server.SimpleHTTPRequestHandler):
            def log_message(self, *args):
                pass

        handler = functools.partial(Quiet, directory=cls.web)
        cls.httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
        threading.Thread(target=cls.httpd.serve_forever, daemon=True).start()

        cls.venv = os.path.join(cls.tmp, "venv")
        subprocess.run([sys.executable, "-m", "venv", cls.venv], check=True)
        cls.python = os.path.join(cls.venv, "bin", "python")

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def setUp(self):
        # the venv must import only what is installed in it: other tests of a run put the checkout in
        # PYTHONPATH (test_ethogram_movie), which its python would read before its own site-packages
        saved = mock.patch.dict(os.environ)
        saved.start()
        self.addCleanup(saved.stop)
        os.environ.pop("PYTHONPATH", None)
        self.env = {"PIP_NO_INDEX": "1", "PIP_FIND_LINKS": self.links, "PIP_DISABLE_PIP_VERSION_CHECK": "1"}
        subprocess.run([self.python, "-m", "pip", "install", "-q", "--force-reinstall", "idtrackerai_validator_server==1.0.0",
                        "tinydep==1.0"], check=True, env=dict(os.environ, **self.env))
        self.update_dir = tempfile.mkdtemp(dir=self.tmp)
        patches = [mock.patch.dict(os.environ, self.env),
                   mock.patch.object(lab_paths, "UPDATE_WEB", "http://127.0.0.1:{}".format(self.httpd.server_port)),
                   mock.patch.object(lab_paths, "UPDATE_REPO", REPO),
                   mock.patch.object(updater, "UPDATE_DIR", self.update_dir),
                   mock.patch.object(updater, "STATUS_FILE", os.path.join(self.update_dir, "status.json")),
                   mock.patch.object(updater, "LOG_FILE", os.path.join(self.update_dir, "update.log"))]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)

    def plan(self, tag="v2.0.0", version="2.0.0"):
        return {"id": "t", "kind": "pip", "install": {"kind": "pip", "python": self.python, "no_user_site": False,
                                                      "service": None},
                "from": {"version": "1.0.0", "commit": None, "tag": "v1.0.0"}, "to": {"version": version, "tag": tag},
                "server": {"pid": None, "argv": [], "cwd": self.tmp, "port": 1}}

    def versions(self):
        out = subprocess.run([self.python, "-c", "import importlib.metadata as m, json; print(json.dumps("
                              "[m.version('idtrackerai_validator_server'), m.version('tinydep')]))"],
                             capture_output=True, text=True, check=True, cwd=self.tmp)
        return tuple(json.loads(out.stdout))

    def script(self):
        return os.path.join(self.venv, "bin", "fake-validator")

    def module_text(self):
        out = subprocess.run([self.python, "-c", "import idtrackerai_validator_server as v; print(open(v.__file__).read())"],
                             capture_output=True, text=True, check=True, cwd=self.tmp)   # not this checkout's package
        return out.stdout

    def run_plan(self, plan, health_ok=True):
        update = updater.PipUpdate(plan)
        restart = mock.patch.object(updater.PipUpdate, "restart")
        if health_ok:
            health = mock.patch.object(updater.PipUpdate, "check_health",
                                       return_value={"version": plan["to"]["version"], "pid": 2})
        else:
            health = mock.patch.object(updater.PipUpdate, "check_health",
                                       side_effect=updater.UpdateError("did not answer"))
        old_health = mock.patch.object(updater, "health", return_value={"version": "1.0.0", "pid": 3})
        with restart as r, health, old_health:
            code = update.run()
        return code, update.status.data, r

    def test_success(self):
        code, status, restart = self.run_plan(self.plan())
        self.assertEqual(code, 0, status)
        self.assertEqual(status["state"], "done")
        self.assertEqual(self.versions(), ("2.0.0", "2.0"))
        self.assertIn("VERSION = '2.0.0'", self.module_text())
        log = "\n".join(status["log"])
        # the command run is the one the panel shows
        self.assertIn("$ " + updater.commands(self.plan()["install"], {"tag": "v2.0.0"})[0], log)
        self.assertIn("Successfully installed", log)
        restart.assert_called_once()

    def test_pip_fails(self):
        code, status, restart = self.run_plan(self.plan(tag="v4.0.0", version="4.0.0"))   # no such archive
        self.assertEqual(code, 1)
        self.assertEqual(status["state"], "rolled_back", status["message"])
        self.assertIn("the server was not restarted", status["message"])
        self.assertIn("404", status["message"])          # pip's reason, not only "exited with 1"
        self.assertEqual([s["state"] for s in status["steps"] if s["name"].startswith("pip install")], ["failed"])
        self.assertEqual(self.versions(), ("1.0.0", "1.0"))
        self.assertIn("VERSION = '1.0.0'", self.module_text())
        self.assertTrue(os.path.isfile(self.script()))
        restart.assert_not_called()

    def test_health_fails(self):
        code, status, restart = self.run_plan(self.plan(), health_ok=False)
        self.assertEqual(code, 1)
        self.assertEqual(status["state"], "rolled_back", status)
        self.assertIn("Rolled back to 1.0.0 and restarted", status["message"])
        self.assertEqual(self.versions(), ("1.0.0", "1.0"))
        self.assertIn("VERSION = '1.0.0'", self.module_text())
        self.assertTrue(os.path.isfile(self.script()))
        self.assertEqual(restart.call_count, 2)     # the new version, then the old one again


if __name__ == "__main__":
    unittest.main()
