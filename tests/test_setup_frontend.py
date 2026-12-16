"""setup.py's web interface for installs from a source archive: the release's prebuilt asset instead of npm, and
a clear refusal when npm would need a newer Node.js (an annotator's pip install of v1.36.0 failed under Node 12
with "SyntaxError: Unexpected reserved word").

    python -m unittest tests.test_setup_frontend
"""
import http.server
import io
import json
import os
import runpy
import stat
import tarfile
import tempfile
import threading
import unittest
from unittest import mock

from tests.mock_github import handler_for

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))


def load_setup():
    """setup.py's globals, as its functions see them (run_path returns a copy)."""
    with mock.patch("setuptools.setup"):
        return runpy.run_path(os.path.join(REPO_ROOT, "setup.py"))["frontend_from_release"].__globals__


def frontend_tarball(path, marker):
    with tarfile.open(path, "w:gz") as t:
        for name, text in (("./index.html", "<html>{}</html>".format(marker)), ("./static/js/main.x.js", "1")):
            data = text.encode()
            info = tarfile.TarInfo(name)
            info.size = len(data)
            t.addfile(info, io.BytesIO(data))


class SetupFrontend(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ns = load_setup()

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        t = self.tmp.name
        self.good = os.path.join(t, "idtrackerai-validator-frontend-2.0.0-abc1234.tar.gz")
        self.other = os.path.join(t, "idtrackerai-validator-frontend-2.0.0-fff0000.tar.gz")
        frontend_tarball(self.good, "abc")
        frontend_tarball(self.other, "fff")
        evil = os.path.join(t, "idtrackerai-validator-frontend-3.0.0-abc1234.tar.gz")
        with tarfile.open(evil, "w:gz") as tar:
            info = tarfile.TarInfo("../outside.txt")
            info.size = 1
            tar.addfile(info, io.BytesIO(b"x"))
        self.config = os.path.join(t, "github.json")
        with open(self.config, "w") as f:
            json.dump({"repo": "lab/validator", "latest": "v2.0.0", "releases": [
                {"tag": "v2.0.0", "assets": [self.other, self.good]},
                {"tag": "v2.1.0", "assets": []},
                {"tag": "v3.0.0", "assets": [evil]}]}, f)
        self.httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler_for(self.config))
        self.httpd.RequestHandlerClass.log_message = lambda *a: None
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()
        self.addCleanup(self.httpd.server_close)
        self.addCleanup(self.httpd.shutdown)
        base = "http://127.0.0.1:{}".format(self.httpd.server_port)
        self.src = os.path.join(t, "src")       # an unpacked source archive: no .git
        os.makedirs(self.src)
        g = self.ns
        self.patch = mock.patch.dict(g, {"HERE": __import__("pathlib").Path(self.src),
                                         "FRONTEND_DST": __import__("pathlib").Path(self.src, "frontend"),
                                         "UPDATE_API": base, "UPDATE_WEB": base, "UPDATE_REPO": "lab/validator"})
        self.patch.start()
        self.addCleanup(self.patch.stop)

    def index(self):
        with open(os.path.join(self.src, "frontend", "index.html")) as f:
            return f.read()

    def test_pick(self):
        pick = self.ns["pick_frontend_asset"]
        assets = [{"name": os.path.basename(p)} for p in (self.other, self.good)] + [
            {"name": "idtrackerai-validator-windows-2.0.0-abc1234.zip"}]
        self.assertEqual(pick(assets, "2.0.0", "abc1234" + "0" * 33)["name"], os.path.basename(self.good))
        self.assertEqual(pick(assets, "2.0.0")["name"], os.path.basename(self.other))
        self.assertIsNone(pick(assets, "1.0.0"))

    def test_asset_of_the_archive_commit(self):
        with open(os.path.join(self.src, "ARCHIVE_COMMIT"), "w") as f:
            f.write("abc1234" + "0" * 33 + "\n")
        self.assertTrue(self.ns["frontend_from_release"]("2.0.0"))
        self.assertIn("abc", self.index())
        # a commit no asset has: the release's asset anyway
        with open(os.path.join(self.src, "ARCHIVE_COMMIT"), "w") as f:
            f.write("$Format:%H$\n")
        self.assertTrue(self.ns["frontend_from_release"]("2.0.0"))
        self.assertIn("fff", self.index())
        self.assertTrue(os.path.isfile(os.path.join(self.src, "frontend", "CLIENT_COMMIT")))

    def test_web_pages_when_the_api_fails(self):
        with mock.patch.dict(self.ns, {"UPDATE_API": "http://127.0.0.1:9/none"}):
            self.assertTrue(self.ns["frontend_from_release"]("2.0.0"))

    def test_no_asset_no_release_checkout_unsafe(self):
        self.assertFalse(self.ns["frontend_from_release"]("2.1.0"))     # release without asset
        self.assertFalse(self.ns["frontend_from_release"]("9.9.9"))     # no such release
        self.assertFalse(self.ns["frontend_from_release"]("3.0.0"))     # member outside the folder: refused
        self.assertFalse(os.path.exists(os.path.join(self.tmp.name, "outside.txt")))
        os.makedirs(os.path.join(self.src, ".git"))
        self.assertFalse(self.ns["frontend_from_release"]("2.0.0"))     # a checkout builds its own
        self.assertFalse(os.path.exists(os.path.join(self.src, "frontend")))

    def fake_node(self, version):
        folder = os.path.join(self.tmp.name, "node-" + version)
        os.makedirs(folder)
        for name, text in (("node", "echo {}".format(version)), ("npm", "echo npm should not run >&2; exit 3")):
            path = os.path.join(folder, name)
            with open(path, "w") as f:
                f.write("#!/bin/sh\n" + text + "\n")
            os.chmod(path, os.stat(path).st_mode | stat.S_IEXEC)
        return folder

    def build(self, path):
        build = self.ns["BuildWithFrontend"]
        fake = mock.Mock()
        fake.distribution.get_version.return_value = "2.1.0"     # no asset: npm
        with mock.patch.dict(os.environ, {"PATH": path}):
            build.run(fake)

    def test_old_node_refused_clearly(self):
        with self.assertRaises(SystemExit) as error:
            self.build(self.fake_node("v12.22.9") + os.pathsep + "/usr/bin:/bin")
        self.assertIn("needs Node.js >= 18.0 (found v12.22", str(error.exception))
        self.assertIn("conda install -c conda-forge nodejs=20", str(error.exception))

    def test_no_npm_refused_clearly(self):
        with self.assertRaises(SystemExit) as error:
            self.build(os.path.join(self.tmp.name, "empty"))
        self.assertIn("needs Node.js >= 18.0 (npm not found)", str(error.exception))

    def test_node_version(self):
        version, node = self.ns["node_version"](os.path.join(self.fake_node("v20.11.1"), "npm"))
        self.assertEqual(version, (20, 11))


if __name__ == "__main__":
    unittest.main()
