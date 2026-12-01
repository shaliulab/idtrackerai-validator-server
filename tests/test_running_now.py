"""Data collector's Running now (GET /api/collector/running) and the process listings behind it.

psutil keeps the Process objects of process_iter between calls and process_iter(attrs) sets
their `.info` in place, so a listing made with other attrs in another thread (the crop /
preprocess status polls: pid, cmdline, create_time) replaced the dicts running_tools was
reading: KeyError 'ppid' in data_collector._outermost (live server, 2026-12-01).

python -m unittest tests.test_running_now
"""
import os
import subprocess
import sys
import tempfile
import threading
import time
import unittest

import psutil

from idtrackerai_validator_server import data_collector, oscompat


def _fake_tool(folder, name, args, parent_wrapper=True):
    """A process whose argv[0] is `name` (a python script named so) running in folder; with
    parent_wrapper, started under `sh -c` as the app's runs are."""
    script = os.path.join(folder, name)
    with open(script, "w") as handle:
        handle.write(f"#!{sys.executable}\nimport time\ntime.sleep(60)\n")
    os.chmod(script, 0o755)
    cmd = [script] + args
    if parent_wrapper:
        cmd = ["sh", "-c", " ".join(cmd) + "; echo done"]
    return subprocess.Popen(cmd, cwd=folder, **oscompat.new_session())


class Snapshots(unittest.TestCase):

    def test_info_not_shared_between_listings(self):
        """The old way fails (psutil's shared .info), process_iter keeps its own."""
        mine = [p for p in psutil.process_iter(["pid", "ppid", "cmdline"]) if p.pid == os.getpid()]
        list(psutil.process_iter(["pid", "cmdline", "create_time"]))
        if psutil.version_info >= (5, 9):
            self.assertNotIn("ppid", mine[0].info, "psutil no longer shares .info: the test is moot")

        mine = [p for p in oscompat.process_iter(["pid", "ppid", "cmdline"]) if p.pid == os.getpid()]
        list(psutil.process_iter(["pid", "cmdline", "create_time"]))
        list(oscompat.process_iter(["pid", "name"]))
        self.assertEqual(mine[0].info["ppid"], os.getppid())
        self.assertEqual(mine[0].cwd(), os.getcwd())  # delegated to the Process

    def test_vanished_process_skipped(self):
        child = subprocess.Popen([sys.executable, "-c", "pass"])
        child.wait()
        pids = {p.pid for p in oscompat.process_iter(["pid", "ppid"])}
        self.assertNotIn(child.pid, pids)

    def test_outermost(self):
        P = oscompat.ProcessSnapshot
        a = P(None, {"pid": 1, "ppid": 0})
        b = P(None, {"pid": 2, "ppid": 1})
        c = P(None, {"pid": 3})  # ppid missing (access denied, or an old dict)
        d = P(None, {"pid": 4, "ppid": None})
        for p, pid in zip((a, b, c, d), (1, 2, 3, 4)):
            object.__setattr__(p, "process", type("X", (), {"pid": pid})())
        self.assertEqual([p.pid for p in oscompat.outermost([a, b, c, d])], [1, 3, 4])
        # a cycle (pid reuse): everything rather than nothing
        x = P(type("X", (), {"pid": 5})(), {"pid": 5, "ppid": 6})
        y = P(type("X", (), {"pid": 6})(), {"pid": 6, "ppid": 5})
        self.assertEqual([p.pid for p in oscompat.outermost([x, y])], [5, 6])
        self.assertEqual(oscompat.outermost([]), [])


class RunningTools(unittest.TestCase):

    def setUp(self):
        self.root = tempfile.mkdtemp()
        self.folder = os.path.join(self.root, "FlyHostel9", "1X", "2026-12-01_17-00-00")
        os.makedirs(self.folder)
        open(os.path.join(self.folder, "metadata.yaml"), "w").close()
        self.children = []

    def tearDown(self):
        for child in self.children:
            try:
                oscompat.kill_tree(child.pid)
            except (ProcessLookupError, PermissionError):
                pass
            child.wait()
        subprocess.call(["rm", "-rf", self.root])

    def _wait_for(self, tool, n=1):
        for _ in range(100):
            runs = [r for r in data_collector.running_tools(self.root) if r["tool"] == tool]
            if len(runs) >= n:
                return runs
            time.sleep(0.05)
        self.fail(f"{tool} not listed")

    def test_listed_with_wrapper(self):
        crop = _fake_tool(self.folder, "imgstore-crop-arenas", ["--input", "metadata.yaml"])
        pre = _fake_tool(self.folder, "preprocess-sample",
                         ["--store-path", os.path.join(self.folder, "metadata.yaml"),
                          "--start-chunk", "50", "--end-chunk", "60"])
        self.children += [crop, pre]
        runs = {r["tool"]: r for r in self._wait_for("crop_arenas") + self._wait_for("preprocess_sample")}
        self.assertEqual(runs["crop_arenas"]["experiment"], "FlyHostel9/1X/2026-12-01_17-00-00")
        self.assertEqual(runs["crop_arenas"]["pid"], crop.pid)  # the sh wrapper, outermost
        self.assertEqual(runs["preprocess_sample"]["start_chunk"], 50)
        self.assertEqual(runs["preprocess_sample"]["end_chunk"], 60)
        self.assertEqual(runs["preprocess_sample"]["experiment"], "FlyHostel9/1X/2026-12-01_17-00-00")

    def test_concurrent_listings(self):
        """The failing case: other threads listing processes with other attrs while Running now
        reads its own (the status polls of the tab)."""
        self.children.append(_fake_tool(self.folder, "preprocess-sample",
                                        ["--store-path", os.path.join(self.folder, "metadata.yaml")]))
        self.children.append(_fake_tool(self.folder, "imgstore-crop-arenas", ["--input", "metadata.yaml"]))
        self._wait_for("crop_arenas")
        stop, errors = threading.Event(), []

        def poll():
            while not stop.is_set():
                data_collector.preprocess_process(self.folder)
                data_collector.crop_process(self.folder)
                list(psutil.process_iter(["pid", "name"]))  # anyone else using psutil's own

        threads = [threading.Thread(target=poll) for _ in range(3)]
        for t in threads:
            t.start()
        try:
            for _ in range(15):
                try:
                    runs = data_collector.running_tools(self.root)
                    data_collector.external_crops(self.root)
                except KeyError as error:
                    errors.append(error)
                    continue
                self.assertEqual({r["tool"] for r in runs}, {"crop_arenas", "preprocess_sample"})
        finally:
            stop.set()
            for t in threads:
                t.join()
        self.assertEqual(errors, [])

    def test_external_crops_outermost(self):
        crop = _fake_tool(self.folder, "imgstore-crop-arenas", ["--input", "metadata.yaml"])
        self.children.append(crop)
        self._wait_for("crop_arenas")
        jobs = data_collector.external_crops(self.root)
        self.assertEqual([j["pid"] for j in jobs], [crop.pid])


if __name__ == "__main__":
    unittest.main()
