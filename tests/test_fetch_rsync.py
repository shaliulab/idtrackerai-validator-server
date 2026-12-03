"""The Data collector's fetch and the Ethoscope tab's download (processes.run_rsync), into folders
reached through symbolic links and with an rsync that fails, writes a lot or hangs:
python -m unittest tests.test_fetch_rsync

Everything happens in a temporary folder: the real rsync runs with a fake ssh, which runs the
"remote" command here. $TEST_RSYNC (executables separated by ":") repeats the tests of the copies
with other versions of rsync besides the installed one."""
import functools
import os
import shutil
import sys
import tempfile
import textwrap
import time
import unittest
from unittest import mock

import psutil

from idtrackerai_validator_server import data_collector, ethoscope, processes

EXPERIMENT = "FlyHostel1/4X/2026-01-01_10-00-00"
RSYNCS = [shutil.which("rsync")] + [p for p in os.environ.get("TEST_RSYNC", "").split(":") if p]


class FakeJob:
    def __init__(self):
        self.progress = []

    def update(self, index, **fields):
        self.progress.append(fields["progress"])


def write(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as handle:
        handle.write(text)


def read(path):
    with open(path) as handle:
        return handle.read()


def executable(path, text):
    write(path, textwrap.dedent(text))
    os.chmod(path, 0o755)


def alive(pid):
    try:
        return psutil.Process(pid).status() != psutil.STATUS_ZOMBIE
    except psutil.NoSuchProcess:
        return False


@unittest.skipIf(os.name == "nt" or RSYNCS[0] is None, "needs rsync")
class Base(unittest.TestCase):

    def setUp(self):
        self.tmp = os.path.realpath(tempfile.mkdtemp(prefix="test_fetch_"))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.remote, self.root = self.path("remote"), self.path("videos")
        self.drive, self.bin = self.path("drive", "FlyHostel1"), self.path("bin")
        for folder in (self.remote, self.root, self.drive, self.bin):
            os.makedirs(folder)
        self.link = os.path.join(self.root, "FlyHostel1")
        os.symlink(self.drive, self.link)
        # ssh [-o X]... host command...
        executable(self.path("bin", "ssh"), """\
            #!/bin/bash
            while [ "$1" = -o ]; do shift 2; done
            shift
            exec bash -c "$*"
            """)
        self.patch(os.environ, "PATH", self.bin + os.pathsep + os.environ["PATH"])
        for module in (data_collector, ethoscope):
            self.patch(module, "REMOTE_HOST", "nowhere.invalid")
        self.patch(data_collector, "REMOTE_ROOT", self.remote)
        self.job = FakeJob()

    def path(self, *parts):
        return os.path.join(self.tmp, *parts)

    def patch(self, where, name, value):
        patcher = mock.patch.dict(where, {name: value}) if where is os.environ else mock.patch.object(where, name, value)
        patcher.start()
        self.addCleanup(patcher.stop)

    def use_rsync(self, path):
        target = self.path("bin", "rsync")
        if os.path.lexists(target):
            os.unlink(target)
        os.symlink(path, target)

    def fake_rsync(self, code):
        """An rsync written in python; `pids` (a file) lists itself and the child it started."""
        executable(self.path("bin", "rsync"), f"#!{sys.executable}\n" + textwrap.dedent("""\
            import os, signal, subprocess, sys, time
            def child(code="import time; time.sleep(120)"):
                p = subprocess.Popen([sys.executable, "-c", code])
                with open(%r, "w") as handle:
                    handle.write(f"{os.getpid()} {p.pid}")
                return p
            """ % self.path("pids")) + textwrap.dedent(code))

    def fetch(self, files, experiment=EXPERIMENT):
        data_collector.fetch(self.job, 0, experiment, files, self.root)

    def assert_children_gone(self):
        pids = [int(p) for p in read(self.path("pids")).split()]
        self.assertEqual(len(pids), 2)
        deadline = time.time() + 5
        while any(map(alive, pids)) and time.time() < deadline:
            time.sleep(0.05)
        self.assertFalse([p for p in pids if alive(p)], "left running")


def every_rsync(test):
    """Runs test(self, i) with every rsync of RSYNCS."""
    @functools.wraps(test)
    def run(self):
        for i, path in enumerate(RSYNCS):
            with self.subTest(rsync=path):
                self.use_rsync(path)
                self.job = FakeJob()
                test(self, i)
    return run


class Copies(Base):

    def assert_link(self, link, target):
        self.assertTrue(os.path.islink(link), f"{link} was replaced")
        self.assertEqual(os.readlink(link), target)

    @every_rsync
    def test_linked_hostel(self, i):
        files = ["metadata.yaml", "000001.mp4", "# odd name.txt", ";x", "toml_backups/old/a.toml"]
        experiment = f"FlyHostel1/4X/2026-01-0{i + 1}_10-00-00"
        for name in files + ["000002.mp4"]:
            write(os.path.join(self.remote, experiment, name), name)
        os.utime(os.path.join(self.remote, experiment, "000001.mp4"), (1e9, 1e9))
        self.fetch(files, experiment)
        here = os.path.join(self.drive, experiment.split("/", 1)[1])
        found = sorted(os.path.relpath(os.path.join(d, f), here) for d, _, fs in os.walk(here) for f in fs)
        self.assertEqual(found, sorted(files))            # these files, there, and nothing else
        for name in files:
            self.assertEqual(read(os.path.join(here, name)), name)
        self.assertEqual(os.path.getmtime(os.path.join(here, "000001.mp4")), 1e9)
        self.assert_link(self.link, self.drive)
        self.assertEqual(os.listdir(self.root), ["FlyHostel1"])
        self.assertTrue(all(0 <= p <= 1 for p in self.job.progress))

    @every_rsync
    def test_existing_folder_and_partial_file(self, i):
        experiment = f"FlyHostel1/4X/2026-01-0{i + 1}_10-00-00"
        write(os.path.join(self.remote, experiment, "000001.mp4"), "x" * 300000)
        write(os.path.join(self.root, experiment, "000001.mp4"), "x" * 1000)      # an interrupted fetch
        write(os.path.join(self.root, experiment, "mine.toml"), "kept")
        self.fetch(["000001.mp4"], experiment)
        self.assertEqual(os.path.getsize(os.path.join(self.drive, experiment[11:], "000001.mp4")), 300000)
        self.assertEqual(read(os.path.join(self.drive, experiment[11:], "mine.toml")), "kept")
        self.assert_link(self.link, self.drive)

    @every_rsync
    def test_arena(self, i):
        arena = f"FlyHostel1/4X/2026-01-0{i + 1}_10-00-00/arenas/2"
        write(os.path.join(self.remote, arena, "000001.mp4"), "arena")
        self.fetch(["000001.mp4"], arena)
        self.assertEqual(read(os.path.join(self.drive, arena[11:], "000001.mp4")), "arena")
        self.assert_link(self.link, self.drive)

    @every_rsync
    def test_linked_subfolder(self, i):
        experiment = f"FlyHostel1/4X/2026-01-0{i + 1}_10-00-00"
        files = ["a.mp4", "arenas/1/b.mp4", "arenas/2/c.mp4"]
        for name in files:
            write(os.path.join(self.remote, experiment, name), name)
        other = self.path(f"other{i}")
        os.makedirs(other)
        here = os.path.join(self.drive, experiment[11:])
        os.makedirs(here)
        os.symlink(other, os.path.join(here, "arenas"))
        self.fetch(files, experiment)
        self.assertEqual(read(os.path.join(here, "a.mp4")), "a.mp4")
        self.assertEqual(read(os.path.join(other, "1", "b.mp4")), "arenas/1/b.mp4")
        self.assertEqual(read(os.path.join(other, "2", "c.mp4")), "arenas/2/c.mp4")
        self.assert_link(os.path.join(here, "arenas"), other)
        self.assert_link(self.link, self.drive)
        self.assertEqual(self.job.progress, sorted(self.job.progress))

    @every_rsync
    def test_plain_hostel_folder(self, i):
        if os.path.islink(self.link):
            os.unlink(self.link)
        os.makedirs(os.path.join(self.link, "4X"), exist_ok=True)
        shutil.rmtree(os.path.join(self.link, "4X"))
        write(os.path.join(self.remote, EXPERIMENT, "a.mp4"), "a")
        self.fetch(["a.mp4"])
        self.assertEqual(read(os.path.join(self.root, EXPERIMENT, "a.mp4")), "a")

    @every_rsync
    def test_missing_remote_files(self, i):
        """A real failure: what rsync said is in the message, and the other files are copied."""
        write(os.path.join(self.remote, EXPERIMENT, "a.mp4"), "a")
        with self.assertRaisesRegex(RuntimeError, r"(?s)rsync exited with 23: .*gone\.mp4.*No such file"):
            self.fetch(["a.mp4", "gone.mp4"])
        self.assertEqual(read(os.path.join(self.root, EXPERIMENT, "a.mp4")), "a")

    @every_rsync
    def test_ethoscope_run(self, i):
        results, other = self.path(f"results{i}"), self.path(f"machine{i}")
        self.patch(ethoscope, "REMOTE_RESULTS", self.path("remote_results"))
        self.patch(ethoscope, "RESULTS_DIR", self.path(f"results_link{i}"))
        os.makedirs(results)
        os.makedirs(other)
        os.symlink(results, self.path(f"results_link{i}"))
        os.symlink(other, os.path.join(results, "linked"))
        for machine, here in (("plain", os.path.join(results, "plain")), ("linked", other)):
            relpath = f"{machine}/ETHOSCOPE_001/2026-01-0{i + 1}_10-00-00/run.db"
            write(self.path("remote_results", relpath), "db")
            write(self.path("remote_results", os.path.dirname(relpath), "run.txt"), "log")
            ethoscope._rsync(self.job, 0, relpath)
            run = os.path.join(here, os.path.dirname(relpath).split("/", 1)[1])
            self.assertEqual(sorted(os.listdir(run)), ["run.db", "run.txt"])
        self.assert_link(os.path.join(results, "linked"), other)


class Failures(Base):

    def failed(self, code):
        """The error of a fetch with this rsync, which must come within seconds."""
        self.fake_rsync(code)
        started = time.time()
        with self.assertRaises(RuntimeError) as caught:
            self.fetch(["a.mp4"])
        self.assertLess(time.time() - started, 30)
        return str(caught.exception)

    def test_much_stderr(self):
        message = self.failed("""
            sys.stderr.write("rsync: the cause\\n")
            for i in range(5000):
                sys.stderr.write(f"rsync: failed to stat file {i}: Too many levels of symbolic links (40)\\n")
            sys.stderr.write("rsync error: some files were not transferred (code 23)\\n")
            print("      0   0%    0.00kB/s    0:00:00 (xfr#0, to-chk=0/9)", flush=True)
            sys.exit(23)
            """)
        self.assertTrue(message.startswith("rsync exited with 23: rsync: the cause\n"), message)
        self.assertTrue(message.endswith("(code 23)"), message)
        self.assertIn("more lines)", message)
        self.assertLess(len(message), 2000)

    def test_much_stderr_and_success(self):
        self.fake_rsync("""
            sys.stderr.write("warning\\n" * 50000)
            print("    500  50%    1.00kB/s    0:00:01 (xfr#0, to-chk=1/2)", end="\\r", flush=True)
            time.sleep(0.6)
            """)
        self.fetch(["a.mp4"])
        self.assertEqual(self.job.progress, [0.5])

    def test_one_endless_line(self):
        self.assertLess(len(self.failed("sys.stderr.write('x' * 3000000); sys.exit(1)")), 5000)

    def test_no_progress(self):
        self.patch(processes, "STALL_S", 1)
        message = self.failed("""
            child()
            sys.stderr.write("rsync: something is wrong\\n"); sys.stderr.flush()
            while True:      # saying the same over and over is no progress
                print("    700   7%    0.00kB/s    0:00:00 (xfr#1, to-chk=8/9)", end="\\r", flush=True)
                time.sleep(0.1)
            """)
        self.assertIn("copied nothing for 1 s (at 7 %)", message)
        self.assertIn("rsync: something is wrong", message)
        self.assert_children_gone()

    def test_silent_and_ignoring_sigterm(self):
        self.patch(processes, "STALL_S", 1)
        self.patch(processes, "END_GRACE_S", 0.5)
        message = self.failed("""
            signal.signal(signal.SIGTERM, signal.SIG_IGN)
            child("import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(120)")
            time.sleep(120)
            """)
        self.assertIn("It gave no error", message)
        self.assert_children_gone()

    def test_slow_but_going_on(self):
        self.patch(processes, "STALL_S", 1)
        self.fake_rsync("""
            for i in range(1, 16):      # 3 s in all, the percentage stays
                print(f"    {i}   0%    0.00kB/s    0:00:00", end="\\r", flush=True)
                time.sleep(0.2)
            """)
        self.fetch(["a.mp4"])

    def test_only_parent_killed(self):
        """Its child holds both pipes: the fetch ends anyway, and the child with it."""
        message = self.failed("""
            child()
            sys.stderr.write("rsync: last words\\n"); sys.stderr.flush()
            os.kill(os.getpid(), signal.SIGKILL)
            """)
        self.assertIn("rsync exited with -9: rsync: last words", message)
        self.assert_children_gone()

    def test_real_rsync_hanging_connection(self):
        """The installed rsync on an ssh that connects and then says nothing."""
        self.use_rsync(RSYNCS[0])
        self.patch(processes, "STALL_S", 1)
        executable(self.path("bin", "ssh"), f"""\
            #!/bin/bash
            sleep 120 &
            echo "$$ $!" > {self.path("pids")}
            wait
            """)
        with self.assertRaisesRegex(RuntimeError, "copied nothing for 1 s"):
            self.fetch(["a.mp4"])
        self.assert_children_gone()

    def test_stopped_copy_is_kept(self):
        """What a stalled rsync had copied of a file stays (--partial) and no temporary file is left."""
        self.use_rsync(RSYNCS[0])
        self.patch(processes, "STALL_S", 2)
        size = 8_000_000
        write(os.path.join(self.remote, EXPERIMENT, "a.mp4"), "x" * size)
        executable(self.path("bin", "ssh"), f"""\
            #!{sys.executable}
            # passes 3 MB on and then nothing more
            import os, subprocess, sys, time
            remote = subprocess.Popen(["bash", "-c", " ".join(sys.argv[sys.argv.index("nowhere.invalid") + 1:])],
                                      stdout=subprocess.PIPE)
            os.set_blocking(1, True)
            with open(1, "wb", buffering=0, closefd=False) as out:
                passed = 0
                while passed < 3_000_000:
                    data = os.read(remote.stdout.fileno(), 4096)
                    passed += len(data)
                    while data:
                        data = data[out.write(data):]
            time.sleep(120)
            """)
        with self.assertRaisesRegex(RuntimeError, r"copied nothing for 2 s .*It gave no error"):
            self.fetch(["a.mp4"])
        here = os.path.join(self.drive, EXPERIMENT[11:])
        self.assertEqual(os.listdir(here), ["a.mp4"])
        self.assertTrue(0 < os.path.getsize(os.path.join(here, "a.mp4")) < size)


class Job(Base):
    """The whole job: start_fetch against the fake ssh, as the route and the scheduler call it."""

    def run_fetch(self):
        write(os.path.join(self.remote, EXPERIMENT, "metadata.yaml"),
              "__store:\n  chunksize: 45000\n  framerate: 150\n  created_utc: '2026-01-01T10:00:00'\n")
        write(os.path.join(self.remote, EXPERIMENT, "000001.mp4"), "video")
        for folder, _, names in os.walk(self.remote):
            for name in names:
                os.utime(os.path.join(folder, name), (1e9, 1e9))
        self.patch(data_collector, "FETCH_MARGIN", 0)
        self.patch(data_collector, "reference_hours", lambda: {})
        ended = []
        job = data_collector.start_fetch([EXPERIMENT], 30, self.root, on_end=lambda job, failed: ended.append(failed))
        deadline = time.time() + 30
        while job.status == "running" and time.time() < deadline:
            time.sleep(0.05)
        self.assertTrue(data_collector._fetch_lock.acquire(blocking=False), "the next fetch would be refused")
        data_collector._fetch_lock.release()
        return job.to_dict(), ended

    def test_done(self):
        self.use_rsync(RSYNCS[0])
        job, ended = self.run_fetch()
        self.assertEqual((job["status"], job["items"][0]["status"], ended), ("done", "done", [[]]), job)
        self.assertEqual(read(os.path.join(self.drive, EXPERIMENT[11:], "000001.mp4")), "video")
        self.assertTrue(os.path.islink(self.link))

    def test_failed(self):
        self.fake_rsync("sys.stderr.write('rsync: no room\\n' * 9000); sys.exit(11)")
        job, ended = self.run_fetch()
        self.assertEqual((job["status"], job["items"][0]["status"], ended), ("failed", "failed", [[EXPERIMENT]]))
        self.assertIn("rsync exited with 11: rsync: no room", job["items"][0]["error"])


if __name__ == "__main__":
    unittest.main()
