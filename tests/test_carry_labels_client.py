"""The Annotate tab's Carry labels memory (client src/carryLabels.js): the label a fragment was given last wins, not the
one given at the nearest frame before (FlyHostel3_18X_2026-11-23 chunk 72, 2026-12-17). Runs the client's own test
with node, and the temporary scene of a Check labels finding (src/tempScene.js) (skipped without node or the client checkout). python -m unittest tests.test_carry_labels_client"""
import os
import shutil
import subprocess
import unittest

CLIENT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "idtrackerai-validator-client")
NODE = os.environ.get("NODE") or shutil.which("node") or os.path.expanduser("~/opt/node-v18.16.0-linux-x64/bin/node")


@unittest.skipUnless(os.path.exists(os.path.join(CLIENT, "src", "carryLabels.test.js")) and os.path.exists(NODE),
                     "needs the client checkout and node >= 18")
class CarryLabelsClientTest(unittest.TestCase):

    def test_node(self):
        run = subprocess.run([NODE, "--test", "src/carryLabels.test.js"], cwd=CLIENT, capture_output=True, text=True, timeout=120)
        self.assertEqual(run.returncode, 0, run.stdout[-3000:] + run.stderr[-2000:])

    @unittest.skipUnless(os.path.exists(os.path.join(CLIENT, "src", "tempScene.test.js")), "client without tempScene.js")
    def test_temp_scene(self):
        """the temporary scene of a Check labels finding (src/tempScene.js)"""
        run = subprocess.run([NODE, "--test", "src/tempScene.test.js"], cwd=CLIENT, capture_output=True, text=True, timeout=120)
        self.assertEqual(run.returncode, 0, run.stdout[-3000:] + run.stderr[-2000:])

    @unittest.skipUnless(os.path.exists(os.path.join(CLIENT, "src", "fragmentBatches.test.js")), "client without fragmentBatches.js")
    def test_fragment_batches(self):
        """the "Fragment labels:" line: resolved batches greyed with why (src/fragmentBatches.js)"""
        run = subprocess.run([NODE, "--test", "src/fragmentBatches.test.js"], cwd=CLIENT, capture_output=True, text=True, timeout=120)
        self.assertEqual(run.returncode, 0, run.stdout[-3000:] + run.stderr[-2000:])


if __name__ == "__main__":
    unittest.main()
