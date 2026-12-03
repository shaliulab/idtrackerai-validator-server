"""Children writing more than a pipe holds (64 KB) to stderr while the server feeds their stdin or
reads their stdout: python -m unittest tests.test_chatty_children

The three places feeding frames to ffmpeg (pre-download, minimal bundle, PE burst video) and the
metadata download, with a child saying 300 KB before it reads anything. Read only at the end, as
before 2026-12-03, each of them waited for ever."""
import os
import shutil
import sqlite3
import sys
import tempfile
import textwrap
import threading
import unittest
from unittest import mock

import numpy as np

from idtrackerai_validator_server import annotate_pack, exchange_bundle, lab_paths
from tests.test_annotate_pack import CHUNKSIZE, H, HAS_FFMPEG, W, make_store

try:
    from idtrackerai_validator_server import metadata_sync, pe_composition
except ImportError:         # needs flyhostel
    metadata_sync = pe_composition = None


class Base(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="test_chatty_")
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)

    def script(self, name, text):
        path = os.path.join(self.tmp, name)
        with open(path, "w") as handle:
            handle.write(textwrap.dedent(text))
        os.chmod(path, 0o755)
        return path

    def within(self, seconds, function, *args):
        """function(*args), failing instead of hanging."""
        out = {}

        def run():
            try:
                out["result"] = function(*args)
            except Exception as error:
                out["error"] = error
        thread = threading.Thread(target=run, daemon=True)
        thread.start()
        thread.join(seconds)
        self.assertFalse(thread.is_alive(), f"still waiting after {seconds} s")
        if "error" in out:
            raise out["error"]
        return out["result"]


@unittest.skipIf(os.name == "nt" or not HAS_FFMPEG, "needs ffmpeg with libx264")
class Encoders(Base):

    def setUp(self):
        super().setUp()
        noise = "head -c 300000 /dev/zero | tr '\\0' '\\n' >&2; echo 'the cause' >&2; yes 'more' | head -c 300000 >&2"
        self.chatty = self.script("chatty", f"#!/bin/bash\n{noise}\nexec {shutil.which(lab_paths.FFMPEG)} \"$@\"\n")
        self.failing = self.script("failing", f"#!/bin/bash\n{noise}\ncat > /dev/null\necho 'the end' >&2\nexit 1\n")
        self.store = os.path.join(self.tmp, "store")
        os.makedirs(self.store)

    def check(self, encode):
        """encode(ffmpeg) works with the chatty one and says why with the failing one."""
        self.within(60, encode, self.chatty)
        with self.assertRaisesRegex(RuntimeError, r"(?s)ffmpeg failed.*the cause.*more lines.*the end$"):
            self.within(60, encode, self.failing)

    def test_pre_download(self):
        make_store(self.store)
        frames = list(range(60, 100))

        def encode(ffmpeg):
            annotate_pack.build_chunk({
                "basedir": self.store, "out": self.tmp, "chunk": 1, "frames": frames,
                "frame_idx": [fn - CHUNKSIZE for fn in frames], "stamp": ["test"], "config": None, "ffmpeg": ffmpeg,
                "width": W, "height": H, "framerate": 10.0, "extension": ".mp4"})
        self.check(encode)

    def test_bundle(self):
        make_store(self.store)
        flat = "FlyHostel1_2X_2026-01-01_10-00-00"
        with sqlite3.connect(os.path.join(self.store, flat + ".db")) as con:
            con.execute("CREATE TABLE ROI_0 (frame_number INTEGER, x REAL)")

        def encode(ffmpeg):
            with mock.patch.object(exchange_bundle, "FFMPEG", ffmpeg):
                out = tempfile.mkdtemp(dir=self.tmp)
                exchange_bundle.export(self.store, out)
                self.assertTrue(os.path.getsize(os.path.join(out, "000000.mp4")))
        with mock.patch.object(exchange_bundle, "to_flat", lambda _: flat), \
                mock.patch.object(exchange_bundle, "get_number_of_animals", lambda _: 2), \
                mock.patch.object(exchange_bundle, "HAS_IDTRACKERAI", False), \
                mock.patch.object(exchange_bundle, "scene_list",
                                  lambda *a: ([{"start": 10, "length": 20, "reason": "test"}], {"kind": "test"})):
            self.check(encode)

    @unittest.skipIf(pe_composition is None, "needs flyhostel")
    def test_burst_video(self):
        class Plot:
            def __init__(self, trace, kind, width, height, segments=None):
                self.image = np.zeros((height, width, 3), np.uint8)

            def frame(self, t):
                return self.image

        def encode(ffmpeg):
            with mock.patch.object(pe_composition, "_ffmpeg", lambda: ffmpeg):
                pe_composition.render({"trace": {"fps": 30, "start_frame": 0}, "pose": None, "clip": None},
                                      os.path.join(self.tmp, "burst.mp4"), panel=64)
        with mock.patch.object(pe_composition, "TracePlot", Plot), \
                mock.patch.object(pe_composition, "read_clip", lambda _: [np.zeros((50, 50, 3), np.uint8)] * 30):
            self.check(encode)


@unittest.skipIf(metadata_sync is None, "needs flyhostel")
class MetadataDownload(Base):

    def test_stderr_before_stdin(self):
        script = self.script("batch.py", """\
            import sys
            sys.stderr.write("the cause\\n" * 30000)
            sys.stdin.read()
            sys.exit(3)
            """)
        experiments = [f"FlyHostel1/4X/2026-01-01_10-{i // 60:02d}-{i % 60:02d}" for i in range(2000)]   # > 64 KB of stdin
        job = mock.Mock(workdir=None)
        self.addCleanup(lambda: shutil.rmtree(job.workdir, ignore_errors=True))
        with mock.patch.object(metadata_sync, "BATCH_PYTHON", sys.executable), \
                mock.patch.object(metadata_sync, "BATCH_SCRIPT", script), \
                self.assertRaisesRegex(RuntimeError, r"(?s)exit 3\).*the cause"):
            self.within(60, metadata_sync.predownload, experiments, job)


if __name__ == "__main__":
    unittest.main()
