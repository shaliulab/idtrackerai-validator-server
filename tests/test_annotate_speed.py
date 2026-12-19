"""What the Annotate tab's boxes are made from is read in blocks and kept: the same rows and anchors as reading them
straight, nothing kept once it changed, few queries per frame: python -m unittest tests.test_annotate_speed"""
import json
import os
import random
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from concurrent.futures import Future
from unittest import mock

import psutil
from flask import Flask

from idtrackerai_validator_server import annotate_pack, annotate_workers, continuity, tracking_rows
from idtrackerai_validator_server import box_annotations as ba
from idtrackerai_validator_server.jobs import _jobs

N, SIZE, CHUNKS = 4, 1200, 2


def make_database(path, seed=3):
    """N flies walking in two chunks; at times a fly is not identified, not detected or jumps"""
    r = random.Random(seed)
    with sqlite3.connect(path) as con:
        con.executescript("""
            CREATE TABLE ROI_0 (frame_number INTEGER, in_frame_index INTEGER, x REAL, y REAL, fragment INTEGER, modified INTEGER, area INTEGER);
            CREATE TABLE IDENTITY (frame_number INTEGER, in_frame_index INTEGER, local_identity INTEGER, identity INTEGER);
            CREATE TABLE STORE_INDEX (frame_number INTEGER, frame_time REAL);
            CREATE TABLE CONCATENATION (chunk INTEGER, local_identity INTEGER, identity INTEGER);
            CREATE TABLE METADATA (field TEXT, value TEXT);
            CREATE INDEX r ON ROI_0 (frame_number); CREATE INDEX i ON IDENTITY (frame_number); CREATE INDEX s ON STORE_INDEX (frame_number);
            INSERT INTO METADATA VALUES ('date_time', '1700000000');""")
        at = [[200 + 300 * k + r.random(), 300 + r.random()] for k in range(N)]
        bad = 0
        for fn in range(SIZE * CHUNKS):
            con.execute("INSERT INTO STORE_INDEX VALUES (?, ?)", (fn, fn * 1000 / 150))
            if bad == 0 and r.random() < 0.02:
                bad = r.randrange(1, 60)
            bad = max(0, bad - 1)
            j = 0
            for k in range(N):
                at[k][0] += r.gauss(0, 1.5); at[k][1] += r.gauss(0, 1.5)
                if bad and k == 1 and fn % 3 == 0:
                    continue
                far = 90 if r.random() < 0.001 else 0
                con.execute("INSERT INTO ROI_0 VALUES (?, ?, ?, ?, ?, 0, ?)", (fn, j, at[k][0] + far, at[k][1], 10 * k + fn // 400, 900))
                con.execute("INSERT INTO IDENTITY VALUES (?, ?, ?, ?)", (fn, j, 0 if bad and k == 2 else k + 1, k + 1))
                j += 1
        for c in range(CHUNKS):
            con.executemany("INSERT INTO CONCATENATION VALUES (?, ?, ?)", [(c, k + 1, k + 1) for k in range(N)])


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="test_annotate_speed_")
        self.basedir = os.path.join(self.tmp, "exp")
        os.makedirs(os.path.join(self.basedir, "flyhostel", "validation"))
        self.db = os.path.join(self.basedir, "exp.db")
        make_database(self.db)
        patch = mock.patch.object(tracking_rows.lab_paths, "CONTINUITY_CACHE_DIR", os.path.join(self.tmp, "cache"))
        patch.start(); self.addCleanup(patch.stop); self.addCleanup(shutil.rmtree, self.tmp, True)
        with open(os.path.join(self.basedir, "flyhostel", "validation", "scene_qc.csv"), "w") as handle:
            handle.write("x\n")
        self.scenes = [{"start": s, "length": 25, "reason": ""} for s in range(60, SIZE * CHUNKS - 60, 170)]
        patch = mock.patch.object(ba, "_cached_scenes", lambda *_: self.scenes)
        patch.start(); self.addCleanup(patch.stop)
        self.state = {"experiment": "exp", "basedir": self.basedir, "dbfile": self.db, "chunksize": SIZE, "n_animals": N,
                      "contours": lambda fn: [], "size": lambda: (1500, 900)}

    def save(self, fn, swap=None, updated=None):
        boxes = [{k: b[k] for k in ba.BOX_COLUMNS if k in b} for b in ba.frame_payload(self.state, fn, None, 2, False)["boxes"]]
        if swap:
            for b in boxes:
                b["label"] = {swap[0]: swap[1], swap[1]: swap[0]}.get(b["label"], b["label"])
        ba.write_frames(self.state, [(fn, ba.check_boxes(boxes, N))], now=updated, author="me")


def straight(db, query, args=()):
    with sqlite3.connect(f"file:{db}?mode=ro", uri=True) as con:
        return con.execute(query, args).fetchall()


class Rows(Base):
    def test_rows_are_the_databases(self):
        for first, last in ((0, 0), (490, 510), (999, 1000), (0, SIZE * CHUNKS - 1), (SIZE * CHUNKS - 3, SIZE * CHUNKS + 50), (-1, 2)):
            want = {}
            for fn, *row in straight(self.db, tracking_rows._ROWS, (first, last)):
                want.setdefault(fn, []).append(tuple(row))
            self.assertEqual(tracking_rows.rows_between(self.db, first, last), want)
            self.assertEqual(tracking_rows.rows_of(self.db, range(first, last + 1)), want)
        self.assertIsNone(tracking_rows.frame_time(self.db, 10 ** 6))
        self.assertEqual(tracking_rows.frame_time(self.db, 77), 77 * 1000 / 150)

    def test_changed_database_is_read_again(self):
        x = tracking_rows.rows_of(self.db, (5,))[5][0][tracking_rows.X]
        with sqlite3.connect(self.db) as con:
            con.execute("UPDATE ROI_0 SET x = x + 1 WHERE frame_number = 5")
        os.utime(self.db, (1, 1))
        self.assertAlmostEqual(tracking_rows.rows_of(self.db, (5,))[5][0][tracking_rows.X], x + 1)

    def test_anchor_is_that_of_the_whole_chunk(self):
        for c in range(CHUNKS):
            lo = c * SIZE
            rows = continuity.read_rows(self.db, lo, lo + SIZE - 1)
            ends = continuity.stable_ends(self.db, lo, SIZE, N, rows)
            self.assertTrue(ends and len(ends) < SIZE - 50)
            for fn in range(lo, lo + SIZE):
                want = max((e for e in ends if e < fn), default=None)
                self.assertEqual(continuity.machine_anchor(self.db, fn, lo, SIZE, N)[0], want, fn)


class Kept(Base):
    def test_labels_of_a_chunk_after_each_save(self):
        """read again only where something changed, the same as from nothing"""
        side = ba.sidecar_path(self.basedir)
        r = random.Random(1)
        for k in range(25):
            fn = r.randrange(SIZE)
            if k % 6 == 5:
                with sqlite3.connect(side) as con:       # unsaved
                    one = con.execute("SELECT frame_number FROM frames LIMIT 1").fetchone()[0]
                    con.execute("DELETE FROM frames WHERE frame_number = ?", (one,))
                    con.execute("DELETE FROM boxes WHERE frame_number = ?", (one,))
            else:
                # times going back too: a frame merged from another computer
                self.save(fn, swap=r.sample("1234", 2), updated=1e9 - 10 * k if k % 2 else 1e9 + k)
            con = ba._connect(self.basedir)
            got = ba.chunk_fragment_labels(con, self.db, 0, SIZE, side)
            ba._chunk_labels.clear() if k % 10 == 9 else None
            kept, ba._chunk_labels = ba._chunk_labels, {}
            self.assertEqual(got, ba.chunk_fragment_labels(con, self.db, 0, SIZE, side))
            ba._chunk_labels = kept
            con.close()

    def test_sig_follows_the_tracking_not_the_file(self):
        def sigs():
            return annotate_pack.chunk_sigs(self.state, [0, 1], 2, True)
        before = sigs()
        with sqlite3.connect(self.db) as con:            # Write validated tables
            con.execute("CREATE TABLE ROI_0_VAL AS SELECT * FROM ROI_0")
        os.utime(self.db, (2, 2))
        self.assertEqual(annotate_pack.chunk_sigs(self.state, [0, 1], 2, True, wait=False), {0: None, 1: None})    # not said to be the same before it was read
        self.assertEqual(sigs(), before)
        for k, change in enumerate(("UPDATE ROI_0 SET x = x + 0.001 WHERE frame_number = 1300 AND in_frame_index = 0",
                                    "UPDATE IDENTITY SET local_identity = 0 WHERE frame_number = 1300 AND in_frame_index = 1",
                                    "UPDATE ROI_0 SET fragment = 99 WHERE frame_number = 1300 AND in_frame_index = 0",
                                    "UPDATE CONCATENATION SET identity = 3 WHERE chunk = 1 AND local_identity = 1",
                                    "UPDATE STORE_INDEX SET frame_time = 1 WHERE frame_number = 1300")):
            with sqlite3.connect(self.db) as con:
                con.execute(change)
            os.utime(self.db, (10 + k, 10 + k))
            now = sigs()
            self.assertEqual(now[0], before[0], change)
            self.assertNotEqual(now[1], before[1], change)
            before = now

    def test_hashes_are_kept_for_the_next_server(self):
        want = [tracking_rows.chunk_hash(self.db, c, SIZE) for c in range(CHUNKS)]
        tracking_rows.keep_hashes(self.db)
        tracking_rows._hashes.clear()
        with mock.patch.object(tracking_rows, "content_hash", side_effect=AssertionError("read again")):
            self.assertEqual([tracking_rows.chunk_hash(self.db, c, SIZE) for c in range(CHUNKS)], want)
        os.utime(self.db, (3, 3))
        self.assertIsNone(tracking_rows.known_hash(self.db, 0))


class Cost(Base):
    def test_stepping_hardly_reads_the_database(self):
        """The frames of a scene, and after a correction those after it: no query of the tracking each (there were ~10 a
        frame, each row of which waited for the other threads)"""
        for fn in range(60, 85):
            ba.frame_payload(self.state, fn, None, 2, True)
        opened, connect = [], sqlite3.connect

        def counted(path, *args, **kwargs):
            opened.append(str(path))
            return connect(path, *args, **kwargs)
        with mock.patch.object(sqlite3, "connect", counted):
            for fn in range(60, 85):
                ba.frame_payload(self.state, fn, None, 2, True)
            self.assertFalse([p for p in opened if "exp.db" in p])
            self.save(62, swap=("1", "2"))
            while ba._swap_pending:      # the save's swap completion: one read of the chunk, in a thread, once per save
                time.sleep(0.01)
            opened.clear()
            for fn in range(63, 85):
                self.assertEqual(ba.frame_payload(self.state, fn, None, 2, True)["anchor"]["frame_number"], 62)
            self.assertFalse([p for p in opened if "exp.db" in p])
            self.assertLessEqual(len(opened), 22)          # the annotations: once a frame

    def test_first_frame_of_a_chunk_does_not_read_the_chunk(self):
        asked = []
        read = tracking_rows._read

        def noted(db, first, last):
            asked.append(last - first + 1)
            return read(db, first, last)
        with mock.patch.object(tracking_rows, "_read", noted), mock.patch.object(tracking_rows, "WHOLE", 10 ** 9):
            ba.frame_payload(self.state, SIZE + 1100, None, 2, True)
        self.assertLessEqual(sum(asked), 3 * tracking_rows.BLOCK)


class Following(Base):
    def test_a_near_frame_does_not_wait_for_a_far_one(self):
        """two requests follow one run: the frame that is there after the first block is answered then"""
        steps = []

        class Slow(continuity.RunV2):
            def step(self, fn, rows):
                steps.append(fn)
                time.sleep(0.002)
                return super().step(fn, rows)
        key, make = continuity.anchor_run(self.db, 400, SIZE, N, [], None, None, 2)
        run = make()
        run.__class__ = Slow
        first = run.upto + 1
        far = threading.Thread(target=run.follow, args=(first + 700,))
        far.start()
        while not steps:
            time.sleep(0.001)
        run.follow(first + 1)
        self.assertLess(len(steps), 4 * continuity.FOLLOW_BLOCK)
        far.join()
        self.assertEqual(steps, sorted(set(steps)))          # each frame once, in order


class Route(Base):
    def setUp(self):
        super().setUp()
        app = Flask(__name__)
        ba.register_box_annotations(app, get_state=lambda: self.state)
        self.client = app.test_client()

    def ask(self, frames, experiment="exp", query="continuity=2&split=1"):
        return self.client.get(f"/api/annotate/boxes?{query}&experiment={experiment}&frames={','.join(map(str, frames))}")

    def test_the_same_answers_as_one_by_one(self):
        self.save(62, swap=("1", "2"))
        for query in ("continuity=1", "continuity=2", "continuity=2&split=1"):
            with mock.patch.object(ba, "FRAMES_MS", 10 ** 6):
                got = self.ask(range(60, 70), query=query).get_json()
            self.assertEqual(got["experiment"], "exp")
            self.assertEqual(list(map(int, got["frames"])), list(range(60, 70)))
            for fn in range(60, 70):
                self.assertEqual(got["frames"][str(fn)], self.client.get(f"/api/annotate/frame/{fn}?{query}").get_json())

    def test_time_is_up(self):
        """the frame asked first is always answered, the others while there is time"""
        with mock.patch.object(ba, "FRAMES_MS", 0):
            self.assertEqual(list(self.ask((65, 64, 66)).get_json()["frames"]), ["65"])

    def test_refused(self):
        self.assertEqual(self.ask((65,), experiment="another").status_code, 409)
        self.assertEqual(self.ask(("x",)).status_code, 400)


class Workers(unittest.TestCase):
    def test_one_pool_does_not_wait_for_the_other_and_ends(self):
        """a chunk's data a browser waits for was behind minutes of easy scenes in the same pool"""
        jobs, asked = annotate_workers.Pool(1), annotate_workers.Pool(1)
        with mock.patch.object(annotate_workers, "IDLE_S", 0.3):
            slow = [jobs.submit(time.sleep, 4) for _ in range(3)]
            pid = asked.submit(os.getpid).result(timeout=60)
            self.assertNotEqual(pid, os.getpid())
            self.assertFalse(slow[-1].done())
            for f in slow[1:]:
                f.cancel()
            slow[0].result()
            for _ in range(100):
                if jobs._pool is None and asked._pool is None:
                    break
                time.sleep(0.1)
            self.assertIsNone(asked._pool)
            self.assertIsNone(jobs._pool)
            self.assertNotEqual(asked.submit(os.getpid).result(timeout=60), pid)     # and again
        self.assertIsNot(annotate_workers.jobs, annotate_workers.asked)

    @unittest.skipUnless(hasattr(os, "fork"), "SIGKILL")
    def test_killed_server_leaves_none(self):
        code = ("import os, time\nfrom idtrackerai_validator_server import annotate_workers as w\n"
                "if __name__ == '__main__':\n    print(w.jobs.submit(os.getpid).result(), flush=True); time.sleep(60)\n")
        with tempfile.TemporaryDirectory() as tmp:
            script = os.path.join(tmp, "server.py")
            with open(script, "w") as handle:
                handle.write(code)
            repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            p = subprocess.Popen([sys.executable, script], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, env={**os.environ, "PYTHONPATH": repo})
            worker = psutil.Process(int(p.stdout.readline()))
            p.kill(); p.wait(); p.stdout.close()
            gone, left = psutil.wait_procs([worker], timeout=20)
            self.assertFalse([w for w in left if w.status() != psutil.STATUS_ZOMBIE])


class Easy(Base):
    """Easy scenes: in parts as in one go, and not made again when only the database's file changed"""
    def setUp(self):
        super().setUp()
        patch = mock.patch.object(ba, "EASY_CACHE_DIR", os.path.join(self.tmp, "easy"))
        patch.start(); self.addCleanup(patch.stop)
        patch = mock.patch.object(ba, "read_scenes", lambda *_: (self.scenes, None))
        patch.start(); self.addCleanup(patch.stop)
        self.state["config"] = {}
        ba._easy_cache.clear()

    def run_job(self):
        first = ba.easy_scenes_async(self.state, "rules", False)
        if "pending" in first:
            job = _jobs[str(first["pending"]["id"])]
            for _ in range(600):
                if job.status != "running":
                    break
                time.sleep(0.05)
            self.assertEqual(job.status, "done", job.error)
            return ba.easy_scenes_async(self.state, "rules", False), job.result
        return first, None

    def test_parts(self):
        whole = ba._classify(self.state, self.scenes, "rules", False)
        self.assertTrue(any(r["easy"] for r in whole.values()) and not all(r["easy"] for r in whole.values()))

        def here(function, *args):
            f = Future(); f.set_result(function(*args)); return f
        with mock.patch.object(annotate_pack, "worker_state", lambda state, size: state), mock.patch.object(annotate_pack, "open_state", lambda sent: sent), \
                mock.patch.object(ba, "EASY_PART", 1), mock.patch.object(annotate_workers.jobs, "submit", here):
            self.assertEqual(ba._classify_all(self.state, self.scenes, "rules", False, lambda f: None), whole)

    def test_made_again_only_when_the_tracking_changed(self):
        with mock.patch.object(ba, "_classify_all", lambda state, scenes, method, split, progress: ba._classify(state, scenes, method, split)):
            want, result = self.run_job()
            self.assertTrue(result["classified"])
            for again in (False, True):
                with sqlite3.connect(self.db) as con:
                    con.execute("UPDATE ROI_0 SET x = x + 200 WHERE frame_number = 62" if again else "CREATE TABLE ROI_0_VAL AS SELECT * FROM ROI_0")
                os.utime(self.db, (5 + again, 5 + again))
                ba._easy_cache.clear()
                got, result = self.run_job()
                self.assertEqual(result["classified"], again)
                if not again:
                    self.assertEqual(got, want)


if __name__ == "__main__":
    unittest.main()
