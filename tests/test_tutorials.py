"""Tutorial videos of the How to use tab (tutorials.py): download once from the release asset, size and
sha256 checked, served with Range requests, and a clear state when the video cannot be had.

A small stand-in file and a local http server replace the 25 MB video and GitHub.

python -m unittest tests.test_tutorials
"""
import functools
import hashlib
import http.server
import os
import tempfile
import threading
import time
import unittest
from unittest import mock

from flask import Flask

from idtrackerai_validator_server import lab_paths, tutorials


class _Quiet(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *args):
        pass


class Tutorials(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.served = os.path.join(self.tmp.name, "served")
        self.cache = os.path.join(self.tmp.name, "cache")
        os.makedirs(self.served)
        self.data = os.urandom(3 * tutorials.CHUNK + 1234)      # a few blocks, not a multiple of one
        with open(os.path.join(self.served, "demo.mp4"), "wb") as handle:
            handle.write(self.data)
        handler = functools.partial(_Quiet, directory=self.served)
        self.httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()
        self.base = "http://127.0.0.1:{}".format(self.httpd.server_address[1])
        self.tutorial = {"id": "demo", "title": "Demo", "description": "", "file": "demo.mp4",
                         "bytes": len(self.data), "sha256": hashlib.sha256(self.data).hexdigest(),
                         "seconds": 60, "chapters": [[0, "Start"], [30, "Middle"]]}
        self.patches = [mock.patch.object(tutorials, "TUTORIALS", [self.tutorial]),
                        mock.patch.object(tutorials, "BY_ID", {"demo": self.tutorial}),
                        mock.patch.object(tutorials, "_downloads", {}),
                        mock.patch.object(lab_paths, "TUTORIALS_DIR", self.cache),
                        mock.patch.object(lab_paths, "TUTORIALS_URL", self.base)]
        for patch in self.patches:
            patch.start()
        app = Flask(__name__)
        tutorials.register_tutorials(app)
        self.client = app.test_client()

    def tearDown(self):
        for patch in self.patches:
            patch.stop()
        self.httpd.shutdown()
        self.httpd.server_close()
        self.tmp.cleanup()

    def _wait(self, state=("done", "failed")):
        for _ in range(200):
            entry = self.client.get("/api/tutorials").get_json()["tutorials"][0]
            if entry["available"] or (entry["download"] and entry["download"]["state"] in state):
                return entry
            time.sleep(0.05)
        self.fail("the download did not end")

    def test_download_then_serve(self):
        first = self.client.get("/api/tutorials").get_json()
        self.assertEqual(first["tutorials"][0]["chapters"][1], {"t": 30, "title": "Middle"})
        self.assertEqual(self.client.get("/api/tutorials/demo.mp4").status_code in (200, 404), True)
        entry = self._wait()
        self.assertTrue(entry["available"], entry)
        self.assertEqual(entry["url"], "/api/tutorials/demo.mp4")
        self.assertFalse(os.path.exists(os.path.join(self.cache, "demo.mp4.part")))
        whole = self.client.get("/api/tutorials/demo.mp4")
        self.assertEqual(whole.status_code, 200)
        self.assertEqual(whole.mimetype, "video/mp4")
        self.assertEqual(whole.data, self.data)
        part = self.client.get("/api/tutorials/demo.mp4", headers={"Range": "bytes=100-199"})
        self.assertEqual(part.status_code, 206)
        self.assertEqual(part.data, self.data[100:200])
        # already here: nothing more to do
        self.assertEqual(self.client.post("/api/tutorials/demo/download").status_code, 200)

    def test_missing_asset_fails_once_then_retries(self):
        os.remove(os.path.join(self.served, "demo.mp4"))    # no release asset (yet): HTTP 404
        entry = self._wait()
        self.assertFalse(entry["available"])
        self.assertIsNone(entry["url"])
        self.assertEqual(entry["download"]["state"], "failed")
        self.assertIn("404", entry["download"]["error"])
        self.assertEqual(self.client.get("/api/tutorials/demo.mp4").status_code, 404)
        # listing again does not retry in this run; the button does
        self.assertEqual(self.client.get("/api/tutorials").get_json()["tutorials"][0]["download"]["state"], "failed")
        with open(os.path.join(self.served, "demo.mp4"), "wb") as handle:
            handle.write(self.data)
        self.assertEqual(self.client.post("/api/tutorials/demo/download").status_code, 202)
        self.assertTrue(self._wait()["available"])

    def test_wrong_content_is_refused(self):
        with open(os.path.join(self.served, "demo.mp4"), "r+b") as handle:
            handle.write(b"X")                                 # same size, other bytes
        entry = self._wait()
        self.assertFalse(entry["available"])
        self.assertIn("sha256", entry["download"]["error"])
        self.assertEqual(os.listdir(self.cache), [])           # no .part left, nothing renamed

    def test_unreachable_server(self):
        self.httpd.shutdown()
        self.httpd.server_close()
        entry = self._wait()
        self.assertEqual(entry["download"]["state"], "failed")
        self.assertFalse(entry["available"])

    def test_file_copied_by_hand(self):
        os.makedirs(self.cache)
        with open(os.path.join(self.cache, "demo.mp4"), "wb") as handle:
            handle.write(b"any video")
        entry = self.client.get("/api/tutorials").get_json()["tutorials"][0]
        self.assertTrue(entry["available"])
        self.assertIsNone(entry["download"])
        self.assertEqual(self.client.get("/api/tutorials/demo.mp4").data, b"any video")

    def test_default_source_is_the_release_tag(self):
        with mock.patch.object(lab_paths, "TUTORIALS_URL", ""):
            url = tutorials.source_url(self.tutorial)
        self.assertEqual(url, "{}/{}/releases/download/{}/demo.mp4".format(
            lab_paths.UPDATE_WEB, lab_paths.UPDATE_REPO, tutorials.TUTORIALS_TAG))

    def test_unknown_tutorial(self):
        self.assertEqual(self.client.get("/api/tutorials/nope.mp4").status_code, 404)
        self.assertEqual(self.client.post("/api/tutorials/nope/download").status_code, 404)


if __name__ == "__main__":
    unittest.main()
