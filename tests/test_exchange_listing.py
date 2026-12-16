"""gdrive_exchange.py: one experiment on Drive that cannot be read (Drive does not answer, a manifest that is not
JSON) never fails the listing nor the Check for updates of the others, and the problems the publisher sent (the
flagged frames list) reach the annotator of an experiment that has them.

The annotator's report (2026-12-16): `Command '['rclone', 'cat', 'Gdrive:/FlyHostel1_8X_2026-11-02_17-00-00_arena1/
manifest.json']' timed out after 60 seconds` in the Drive exchange tab: _cat_json caught RuntimeError but not
subprocess.TimeoutExpired, so a slow read of one manifest aborted list_drive's pool.map (the whole listing 502).

Drive is a local folder read by the real rclone through a wrapper sleeping on the paths of $SLOW_PATTERN.
python -m unittest tests.test_exchange_listing"""
import json
import os
import shutil
import stat
import tempfile
import time
import unittest
from unittest import mock

from idtrackerai_validator_server import gdrive_exchange as gx
from idtrackerai_validator_server import exchange_problems as xp
from idtrackerai_validator_server import box_annotations as boxes_mod
from idtrackerai_validator_server import dropbox

RCLONE = shutil.which("rclone")
WITH = "FlyHostel3_18X_2026-11-23_17-00-00"            # problems sent
WITHOUT = "FlyHostel1_2X_2026-08-24_14-00-00"          # published, no problems sent
SLOW = "FlyHostel1_8X_2026-11-02_17-00-00_arena1"     # Drive does not answer for its manifest
BROKEN = "FlyHostel1_8X_2026-11-02_17-00-00_arena2"   # manifest is not JSON
EMPTY = "FlyHostel1_8X_2026-11-02_17-00-00_arena3"    # folder without manifest (being published)

WRAPPER = """#!/bin/sh
# sleep on the calls whose arguments match $SLOW_PATTERN (only the first $SLOW_TIMES calls when set)
case "$*" in
  *"$SLOW_PATTERN"*)
    if [ -n "$SLOW_PATTERN" ]; then
      n=0; [ -f "$SLOW_COUNT" ] && n=$(cat "$SLOW_COUNT"); echo $((n + 1)) > "$SLOW_COUNT"
      if [ -z "$SLOW_TIMES" ] || [ "$n" -lt "$SLOW_TIMES" ]; then exec sleep "${SLOW_SECONDS:-30}"; fi
    fi ;;
esac
exec "%s" "$@"
"""


def problems_doc(n=3):
    items = [{"key": f"label:s{i}", "kind": "label", "frame": 1000 + i} for i in range(n)]
    return {"format": xp.FORMAT, "sent_at": time.time(), "sent_by": "antonio", "integrated_at": None,
            "label": None, "problems": None, "checks": None, "lasting": None, "label_check": None,
            "label_checked_at": time.time(), "items": items, "n_items": n, "frames": []}


@unittest.skipUnless(RCLONE, "rclone not installed")
class Listing(unittest.TestCase):

    def setUp(self):
        self.dir = tempfile.mkdtemp(prefix="xc_listing_")
        self.drive = os.path.join(self.dir, "drive")
        self.videos = os.path.join(self.dir, "videos")
        os.makedirs(self.videos)
        self.wrapper = os.path.join(self.dir, "rclone")
        with open(self.wrapper, "w") as handle:
            handle.write(WRAPPER % RCLONE)
        os.chmod(self.wrapper, os.stat(self.wrapper).st_mode | stat.S_IEXEC)
        self.publish(WITH, problems=problems_doc(3))
        self.publish(WITHOUT)
        self.publish(SLOW)
        self.publish(BROKEN)
        with open(os.path.join(self.drive, BROKEN, "manifest.json"), "w") as handle:
            handle.write('{"kind": "minimal", "publi')
        os.makedirs(os.path.join(self.drive, EMPTY, "base"))
        self.env = mock.patch.dict(os.environ, {"FLYHOSTEL_VIDEOS": self.videos, "SLOW_PATTERN": f"{SLOW}/manifest",
                                                "SLOW_SECONDS": "30", "SLOW_COUNT": os.path.join(self.dir, "count")})
        self.env.start()
        self.patches = [mock.patch.object(gx, "RCLONE", self.wrapper), mock.patch.object(dropbox, "RCLONE", self.wrapper),
                        mock.patch.object(gx, "read_config", lambda: {"remote": self.drive, "annotator": "manasvi"}),
                        mock.patch.object(gx, "READ_TIMEOUT", 1.0), mock.patch.object(gx, "READ_TRIES", 2),
                        mock.patch.object(gx, "CACHE_DIR", os.path.join(self.dir, "cache"))]
        for patch in self.patches:
            patch.start()
        gx._listing.update(at=None, experiments=[], error=None)

    def tearDown(self):
        for patch in self.patches:
            patch.stop()
        self.env.stop()
        shutil.rmtree(self.dir)

    def publish(self, flat, problems=None):
        """what publish() leaves on Drive for a minimal bundle (only the files these tests read)"""
        folder = os.path.join(self.drive, flat)
        validation = os.path.join(folder, "minimal", "flyhostel", "validation")
        os.makedirs(validation)
        with open(os.path.join(validation, "scenes.json"), "w") as handle:
            json.dump([{"start": 1000, "length": 10}], handle)
        if problems:
            with open(os.path.join(validation, xp.FILE), "w") as handle:
                json.dump(problems, handle)
        base = os.path.join(folder, "base", boxes_mod.DB_NAME)
        boxes_mod.connect_path(base).close()
        manifest = {"format": 1, "experiment": flat, "kind": "minimal", "published_at": time.time(),
                    "publisher": "antonio", "snapshot_rowid": 0, "annotated_frames": 0, "bytes": 0, "files": {},
                    "databases": [], "bundle": {"n_scenes": 1, "frames": 10}, "problems": xp.summary(problems)}
        with open(os.path.join(folder, "manifest.json"), "w") as handle:
            json.dump(manifest, handle)
        os.makedirs(os.path.join(folder, "annotations", "manasvi"))
        with open(os.path.join(folder, "annotations", "manasvi", "meta.json"), "w") as handle:
            json.dump({"annotator": "manasvi", "frames": 5}, handle)

    def by_name(self, experiments):
        return {e["experiment"]: e for e in experiments}

    def test_cat_json(self):
        self.assertEqual(gx._cat_json(gx._remote(WITH, "manifest.json"))["experiment"], WITH)
        self.assertIsNone(gx._cat_json(gx._remote(EMPTY, "manifest.json")))          # missing: not an error
        self.assertIsNone(gx._cat_json(gx._remote("FlyHostel9_1X_nothing", "manifest.json")))
        with self.assertRaises(gx.DriveReadError) as caught:
            gx._cat_json(gx._remote(BROKEN, "manifest.json"))
        self.assertEqual(caught.exception.kind, "invalid")
        started = time.time()
        with self.assertRaises(gx.DriveReadError) as caught:
            gx._cat_json(gx._remote(SLOW, "manifest.json"))
        self.assertEqual(caught.exception.kind, "timeout")
        self.assertIn("did not answer in 2 s", str(caught.exception))       # 1 s, then 2 s
        self.assertLess(time.time() - started, 10)
        self.assertIsInstance(caught.exception, RuntimeError)               # jobs report it as any failure

    def test_retry_reads_a_slow_manifest(self):
        os.environ["SLOW_TIMES"] = "1"           # Drive answers the second time
        try:
            self.assertEqual(gx._cat_json(gx._remote(SLOW, "manifest.json"))["experiment"], SLOW)
        finally:
            del os.environ["SLOW_TIMES"]

    def test_one_slow_manifest_does_not_fail_the_listing(self):
        """the annotator's case: before the fix list_drive raised TimeoutExpired for everything"""
        started = time.time()
        experiments = self.by_name(gx.list_drive())
        self.assertLess(time.time() - started, 15)
        self.assertEqual(set(experiments), {WITH, WITHOUT, SLOW, BROKEN, EMPTY})
        self.assertEqual(experiments[SLOW]["error_kind"], "timeout")
        self.assertIsNone(experiments[SLOW]["manifest"])
        self.assertEqual(experiments[BROKEN]["error_kind"], "invalid")
        self.assertIsNone(experiments[EMPTY]["error"])
        self.assertIsNone(experiments[EMPTY]["manifest"])                    # "incomplete" in the tab
        # the problems list: there for the experiment that has one, none (not an error) for the others
        self.assertEqual(experiments[WITH]["manifest"]["problems"]["n_items"], 3)
        self.assertEqual(experiments[WITH]["problems"]["n_items"], 3)
        self.assertIsNone(experiments[WITHOUT]["error"])
        self.assertIsNone(experiments[WITHOUT]["problems"])
        self.assertEqual([a["name"] for a in experiments[WITHOUT]["annotators"]], ["manasvi"])

    def test_retry_one_experiment(self):
        gx.list_drive()
        os.environ["SLOW_PATTERN"] = "nothing-is-slow-now"
        entry = gx.refresh_entry(SLOW)
        self.assertIsNone(entry["error"])
        self.assertEqual(entry["manifest"]["experiment"], SLOW)
        listed = self.by_name(gx._listing["experiments"])
        self.assertIsNone(listed[SLOW]["error"])
        self.assertEqual(len(listed), 5)

    def test_routes(self):
        from flask import Flask
        app = Flask(__name__)
        app.secret_key = "x"
        gx.register_gdrive_exchange(app)
        client = app.test_client()
        response = client.get("/api/exchange/experiments?refresh=1")
        self.assertEqual(response.status_code, 200)
        listed = self.by_name(response.get_json()["experiments"])
        self.assertEqual(listed[SLOW]["error_kind"], "timeout")
        self.assertEqual(listed[WITH]["manifest"]["problems"]["n_items"], 3)
        os.environ["SLOW_PATTERN"] = "nothing-is-slow-now"
        response = client.get(f"/api/exchange/experiment?experiment={SLOW}")
        self.assertEqual(response.status_code, 200)
        self.assertIsNone(response.get_json()["error"])
        self.assertEqual(client.get("/api/exchange/experiment").status_code, 400)

    def test_pull_brings_the_problems_while_another_experiment_hangs(self):
        """an annotator's minimal copy of WITH: Check for updates (pull) brings exchange_problems.json"""
        basedir = os.path.join(self.videos, "FlyHostel3", "18X", "2026-11-23_17-00-00")
        boxes_mod.connect_path(boxes_mod.sidecar_path(basedir)).close()
        gx.write_local(basedir, {"role": "annotator", "experiment": WITH, "kind": "minimal", "base_rowid": 0,
                                 "pulled_rowid": 0})
        self.assertIsNone(xp.read(basedir))
        gx.list_drive()                                        # the tab lists first: SLOW times out there
        job = mock.MagicMock()
        job.id = "pull-1"
        gx.pull_plan(job, WITH)
        self.assertEqual(job.result["kind"], "pull")
        self.assertIn("bundle", job.result["refreshed"])
        self.assertEqual(xp.summary(xp.read(basedir))["n_items"], 3)
        gx._plans.pop("pull-1", None)

    def test_pull_of_a_slow_experiment_says_why(self):
        basedir = os.path.join(self.videos, "FlyHostel1", "8X", "2026-11-02_17-00-00", "arenas", "1")
        gx.write_local(basedir, {"role": "annotator", "experiment": SLOW, "kind": "minimal"})
        job = mock.MagicMock()
        with self.assertRaises(gx.DriveReadError) as caught:
            gx.pull_plan(job, SLOW)
        self.assertIn("did not answer", str(caught.exception))
        self.assertIn(f"{SLOW}/manifest.json", str(caught.exception))


if __name__ == "__main__":
    unittest.main()
