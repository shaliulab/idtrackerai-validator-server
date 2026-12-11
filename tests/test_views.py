"""Per-connection views (views.py) and the per-experiment DatabaseManager (database.py).

    python -m unittest tests.test_views

Registry: two views on two experiments, a new tab, requests without view id, eviction (and reopening for a view
whose experiment was closed), shared managers, idle experiments, reopening when the database changed, concurrent
openings of one experiment, jobs following their view. DatabaseManager: two databases open at once, read only, one
session per thread."""
import os
import sqlite3
import tempfile
import threading
import time
import unittest

from idtrackerai_validator_server import views
from idtrackerai_validator_server.views import OpenExperiment, Registry


class FakeManager:
    def __init__(self, experiment, use_val):
        self.experiment, self.use_val = experiment, use_val
        self.disposed = False
        self.removed = 0

    def remove_session(self):
        self.removed += 1

    def dispose(self):
        self.disposed = True


class Opener:
    """Opens fake experiments, counting the openings"""

    def __init__(self, delay=0.0):
        self.opened = []
        self.delay = delay
        self.lock = threading.Lock()
        self.fail = set()

    def __call__(self, experiment):
        if experiment in self.fail:
            raise RuntimeError(f"cannot open {experiment}")
        time.sleep(self.delay)
        with self.lock:
            self.opened.append(experiment)
        oe = OpenExperiment(experiment, make_manager=lambda use_val: FakeManager(experiment, use_val),
                            default_use_val=experiment.endswith("V"), stamp=STAMPS.get(experiment))
        oe.closes = 0

        def on_close():
            oe.closes += 1
        oe.on_close = on_close
        return oe


STAMPS = {}


class RegistryTest(unittest.TestCase):
    def setUp(self):
        STAMPS.clear()
        self.opener = Opener()
        self.registry = Registry(self.opener, max_open=2, stamp=lambda e: STAMPS.get(e))

    def test_two_views_two_experiments(self):
        r = self.registry
        va, a = r.load("tabA", "FlyHostel1/3X/A")
        vb, b = r.load("tabB", "FlyHostel4/2X/B")
        self.assertEqual(r.resolve("tabA").experiment, "FlyHostel1/3X/A")
        self.assertEqual(r.resolve("tabB").experiment, "FlyHostel4/2X/B")
        self.assertIs(r.for_view(r.resolve("tabA"))[0], a)
        self.assertIs(r.for_view(r.resolve("tabB"))[0], b)
        self.assertEqual(r.for_view(r.resolve("tabB"))[1].experiment, "FlyHostel4/2X/B")
        # loading in one tab leaves the other alone
        r.load("tabA", "FlyHostel4/2X/B")
        self.assertEqual(r.resolve("tabB").experiment, "FlyHostel4/2X/B")
        r.load("tabB", "FlyHostel1/3X/A")
        self.assertEqual(r.resolve("tabA").experiment, "FlyHostel4/2X/B")
        self.assertEqual(r.resolve("tabB").experiment, "FlyHostel1/3X/A")
        self.assertEqual(sorted(self.opener.opened), ["FlyHostel1/3X/A", "FlyHostel4/2X/B"])     # never twice

    def test_new_tab_and_requests_without_id(self):
        r = self.registry
        self.assertIsNone(r.resolve(None))               # nothing loaded yet
        self.assertIsNone(r.resolve("newtab").experiment)
        r.load("tabA", "A")
        r.load("tabB", "B")
        self.assertEqual(r.resolve(None).experiment, "B")          # no id: the last loaded on the server
        self.assertEqual(r.resolve(None, cookie="tabA").experiment, "A")      # ... unless this browser loaded A
        self.assertEqual(r.resolve("tab2", cookie="tabA").experiment, "A")    # a new tab of that browser
        self.assertEqual(r.resolve("tab3").experiment, "B")        # a new tab of a new browser
        self.assertEqual(r.resolve("tab4", cookie="tabA", experiment=lambda: "C").experiment, "C")   # its hint first
        self.assertEqual(r.resolve("tab4", experiment=lambda: "D").experiment, "C")     # hint only for new ids
        self.assertEqual(r.resolve("tab2").experiment, "A")        # kept
        self.assertEqual(r.resolve("bad id!").experiment, "B")     # not an id: as without
        self.assertIsNone(r.get_view("bad id!"))

    def test_shared_managers_and_use_val(self):
        r = self.registry
        _, a1 = r.load("tab1", "AV")
        _, a2 = r.load("tab2", "AV")
        self.assertIs(a1, a2)
        m1 = r.for_view(r.resolve("tab1"))[1]
        self.assertIs(m1, r.for_view(r.resolve("tab2"))[1])
        self.assertTrue(m1.use_val)                       # the experiment's default
        r.set_use_val("tab2", False)
        m2 = r.for_view(r.resolve("tab2"))[1]
        self.assertFalse(m2.use_val)
        self.assertIs(r.for_view(r.resolve("tab1"))[1], m1)        # tab1 keeps the validated tables
        r.set_use_val("tab3", False)                      # unknown view: nothing
        r.set_use_val("tab1", False)
        self.assertIs(r.for_view(r.resolve("tab1"))[1], m2)        # one manager per tracking source
        self.assertEqual(len(a1.managers), 2)
        r.load("tab2", "AV")
        self.assertIsNone(r.resolve("tab2").use_val)      # a load goes back to the default

    def test_eviction_and_reopening(self):
        r = self.registry     # max_open 2
        _, a = r.load("tabA", "A")
        r.load("tabB", "B")
        a_manager = r.for_view(r.resolve("tabA"))[1]
        r.for_view(r.resolve("tabA"))                     # A used last: B goes first
        r.load("tabC", "C")
        self.assertEqual({o.experiment for o in r.open_experiments()}, {"A", "C"})
        r.load("tabD", "D")
        self.assertEqual({o.experiment for o in r.open_experiments()}, {"C", "D"})
        self.assertTrue(a.closed)
        self.assertEqual(a.closes, 1)
        self.assertTrue(a_manager.disposed)
        # tab A still shows A: opened again at its next request
        oe, manager = r.for_view(r.resolve("tabA"))
        self.assertEqual(oe.experiment, "A")
        self.assertIsNot(oe, a)
        self.assertFalse(oe.closed)
        self.assertEqual(self.opener.opened.count("A"), 2)
        self.assertEqual(len(r.open_experiments()), 2)
        self.assertEqual(r.experiments_in_views(), {"A", "B", "C", "D"})

    def test_idle_experiments_closed(self):
        r = Registry(self.opener, max_open=8, experiment_idle_s=0.05)
        r.load("tabA", "A")
        _, b = r.load("tabB", "B")
        time.sleep(0.1)
        r.for_view(r.resolve("tabB"))
        self.assertEqual(r.sweep(), ["A"])
        self.assertEqual([o.experiment for o in r.open_experiments()], ["B"])
        time.sleep(0.1)
        self.assertEqual(r.sweep(), [])                   # the last one stays open
        self.assertFalse(b.closed)

    def test_reopened_when_the_database_changed(self):
        r = self.registry
        STAMPS["A"] = (1, 100)
        _, a = r.load("tabA", "A")
        self.assertIs(r.load("tabB", "A")[1], a)          # unchanged: shared
        STAMPS["A"] = (2, 100)
        self.assertIs(r.for_view(r.resolve("tabA"))[0], a)    # not on every request
        _, a2 = r.load("tabB", "A")                       # on a load
        self.assertIsNot(a2, a)
        self.assertTrue(a.closed)
        self.assertIs(r.for_view(r.resolve("tabA"))[0], a2)   # every view follows

    def test_failed_load_keeps_the_view(self):
        r = self.registry
        r.load("tabA", "A")
        self.opener.fail.add("X")
        with self.assertRaises(RuntimeError):
            r.load("tabA", "X")
        self.assertEqual(r.resolve("tabA").experiment, "A")

    def test_one_opening_at_a_time(self):
        opener = Opener(delay=0.2)
        r = Registry(opener, max_open=4)
        got = []
        threads = [threading.Thread(target=lambda i=i: got.append(r.load(f"tab{i}", "A")[1])) for i in range(6)]
        t0 = time.time()
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertEqual(opener.opened, ["A"])
        self.assertEqual(len({id(o) for o in got}), 1)
        # another experiment opens meanwhile, not after
        opener2 = Opener(delay=0.3)
        r2 = Registry(opener2, max_open=4)
        t0 = time.time()
        ts = [threading.Thread(target=r2.load, args=(f"t{e}", e)) for e in "ABC"]
        for t in ts:
            t.start()
        for t in ts:
            t.join()
        self.assertLess(time.time() - t0, 0.8)
        self.assertEqual(sorted(opener2.opened), ["A", "B", "C"])

    def test_view_limit(self):
        r = Registry(self.opener, max_views=5)
        r.load("tab00", "A")
        for i in range(1, 20):
            r.resolve(f"tab{i:02d}")
        self.assertLessEqual(len(r.views()), 5)
        self.assertIn("tab19", [v["id"] for v in r.views()])

    def test_job_follows_its_view(self):
        from idtrackerai_validator_server.jobs import start_job
        seen = []
        token = views.CURRENT_VIEW.set("tabJ")
        try:
            job = start_job("view test", ["x"], lambda job: seen.append(views.CURRENT_VIEW.get()))
        finally:
            views.CURRENT_VIEW.reset(token)
        for _ in range(100):
            if job.status != "running":
                break
            time.sleep(0.02)
        self.assertEqual(seen, ["tabJ"])


def make_db(path, rows):
    con = sqlite3.connect(path)
    con.executescript("""
        CREATE TABLE ROI_0 (id INTEGER PRIMARY KEY, frame_number INT, in_frame_index INT, x INT, y INT, modified TEXT,
                            fragment TEXT, area INT);
        CREATE TABLE ROI_0_VAL (id INTEGER PRIMARY KEY, frame_number INT, in_frame_index INT, x INT, y INT, modified TEXT,
                                fragment TEXT, area INT);
        CREATE TABLE IDENTITY (id INTEGER PRIMARY KEY, frame_number INT, in_frame_index INT, local_identity INT, identity INT);
        CREATE TABLE IDENTITY_VAL (id INTEGER PRIMARY KEY, frame_number INT, in_frame_index INT, local_identity INT, identity INT);
        CREATE TABLE METADATA (field TEXT PRIMARY KEY, value TEXT);
        CREATE TABLE STORE_INDEX (frame_number INTEGER PRIMARY KEY, frame_time INT);
    """)
    for fn, x in rows:
        con.execute("INSERT INTO ROI_0 (frame_number, in_frame_index, x, y, area) VALUES (?, 0, ?, 5, 10)", (fn, x))
        con.execute("INSERT INTO ROI_0_VAL (frame_number, in_frame_index, x, y, area) VALUES (?, 0, ?, 5, 10)", (fn, x))
        con.execute("INSERT INTO IDENTITY (frame_number, in_frame_index, local_identity, identity) VALUES (?, 0, 1, 1)", (fn,))
        con.execute("INSERT INTO IDENTITY_VAL (frame_number, in_frame_index, local_identity, identity) VALUES (?, 0, 1, 2)", (fn,))
    con.execute("INSERT INTO METADATA VALUES ('framerate', '47')")
    con.commit()
    con.close()


class DatabaseManagerTest(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.a = os.path.join(self.dir.name, "a.db")
        self.b = os.path.join(self.dir.name, "b.db")
        make_db(self.a, [(10, 1), (11, 2)])
        make_db(self.b, [(500, 7)])

    def tearDown(self):
        self.dir.cleanup()

    def test_two_databases_at_once(self):
        from sqlalchemy import func
        from idtrackerai_validator_server.database import DatabaseManager
        a = DatabaseManager(self.a, "A", with_fragments=True, use_val=False)
        b = DatabaseManager(self.b, "B", with_fragments=True, use_val=True)
        try:
            self.assertEqual([r.x for r in a.tables["ROI_0"].query.order_by("frame_number").all()], [1, 2])
            self.assertEqual([r.x for r in b.tables["ROI_0"].query.all()], [7])
            self.assertEqual(b.tables["ROI_0"].__tablename__, "ROI_0_VAL")
            self.assertEqual(b.tables["IDENTITY"].__tablename__, "IDENTITY_VAL")
            self.assertEqual(b.tables["IDENTITY"].query.first().identity, 2)
            self.assertEqual(a.tables["IDENTITY"].query.first().identity, 1)
            self.assertEqual(a.session.query(func.max(a.tables["IDENTITY"].frame_number)).scalar(), 11)
            self.assertEqual(a.tables["METADATA"].query.filter_by(field="framerate").first().value, "47")
            # read only
            with self.assertRaises(Exception):
                a.session.execute(a.tables["METADATA"].__table__.insert().values(field="x", value="y"))
                a.session.commit()
            a.session.rollback()
            # threads: each its own session, all answered
            out = []

            def ask():
                out.append(b.tables["ROI_0"].query.first().frame_number)
                b.remove_session()
            ts = [threading.Thread(target=ask) for _ in range(20)]
            for t in ts:
                t.start()
            for t in ts:
                t.join()
            self.assertEqual(out, [500] * 20)
            # a database written since: a new session sees it
            a.remove_session()
            con = sqlite3.connect(self.a)
            con.execute("INSERT INTO ROI_0 (frame_number, in_frame_index, x, y, area) VALUES (12, 0, 3, 5, 10)")
            con.commit()
            con.close()
            self.assertEqual(a.tables["ROI_0"].query.count(), 3)
        finally:
            a.dispose()
            b.dispose()
        self.assertFalse(os.path.exists(self.a + "-journal"))


if __name__ == "__main__":
    unittest.main()
