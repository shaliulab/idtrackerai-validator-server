"""Item 133: a job following a child's output names the step running after the last progress bar.

integrate-human-annotations reached 99 % and then wrote tables and its report for 18 min (14 of them silent) on
FlyHostel2_18X_2026-12-02: flyhostel now prints `@@STAGE <what>` lines, which Job.follow_line turns into the
item's `stage` (tqdm descriptions too), shown next to the bar in the console.

python -m unittest tests.test_job_stages
"""
import os
import subprocess
import sys
import time
import unittest

from idtrackerai_validator_server.jobs import Job, parse_output_line

LOG = os.path.join(os.path.dirname(__file__), "data", "integrate_log", "integrate_18x_stages.log")


class ParseLine(unittest.TestCase):

    def test_marker(self):
        self.assertEqual(parse_output_line("@@STAGE Writing integrated table\n"), ("Writing integrated table", None))
        self.assertEqual(parse_output_line("@@STAGE   \n"), (None, None))

    def test_tqdm(self):
        stage, progress = parse_output_line(
            "Crossing human annotations and machine data (16 processes):  12%|█▏        | 848/7270 [00:48<04:42, 22.71it/s]")
        self.assertEqual(stage, "Crossing human annotations and machine data (16 processes)")
        self.assertAlmostEqual(progress, 0.12)
        self.assertEqual(parse_output_line(" 51%|█████▏    | 74/144 [00:11<00:09,  7.28it/s]"), (None, 0.51))

    def test_other(self):
        self.assertEqual(parse_output_line("Assign in frame index: 0it [00:00, ?it/s]"), (None, None))
        self.assertEqual(parse_output_line("2026-12-13 00:41:52,939 - x - WARNING - NEW-FRAGMENT: fragment 35"), (None, None))


class FollowRecordedLog(unittest.TestCase):

    def follow(self, job, text):
        stages = []
        for line in text.splitlines():
            job.follow_line(0, line)
            item = job.to_dict()["items"][0]
            if not stages or stages[-1] != item.get("stage"):
                stages.append(item.get("stage"))
        return stages

    def test_stages_after_99(self):
        with open(LOG, newline="") as handle:
            text = handle.read()
        job = Job("Integrate", ["FlyHostel2_18X_2026-12-02_17-00-00"])
        stages = self.follow(job, text)
        self.assertEqual(stages, [
            "Crossing human annotations and machine data (16 processes)",
            "Applying the human annotations to the tracking",
            "Writing the merged table",
            "Propagating identities across chunks",
            "Propagating identities",
            "Writing integrated table",
            "Building report (jumps, missing tracks)",
            "Building report (frames still with problems)",
            "Building report (first / last frame seen)",
            "Writing validated tables (feathers)",
            "Writing checks",
        ])
        item = job.to_dict()["items"][0]
        self.assertEqual(item["progress"], 0.99)
        self.assertIn("stage_for", item)

    def test_stage_for(self):
        job = Job("Integrate", ["x"])
        job.follow_line(0, "@@STAGE Writing checks")
        since = job.items[0]["stage_since"]
        time.sleep(0.05)
        job.follow_line(0, "@@STAGE Writing checks")        # the same step again: still counted from its start
        self.assertEqual(job.items[0]["stage_since"], since)
        self.assertGreaterEqual(job.to_dict()["items"][0]["stage_for"], 0.0)

    def test_child_process(self):
        """Read as the integrate job reads it: a pipe in text mode (tqdm's \\r ends a line), stdout and stderr
        joined, the marker flushed by the child before it goes silent."""
        code = ("import sys, time\n"
                "for k in range(0, 101, 50): sys.stderr.write(f'\\rPropagating identities: {k:3d}%|##| {k}/100')\n"
                "sys.stderr.write('\\n'); sys.stderr.flush()\n"
                "print('@@STAGE Building report (jumps, missing tracks)', flush=True)\n"
                "time.sleep(30)\n")
        process = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                   text=True, bufsize=1)
        job = Job("Integrate", ["x"])
        try:
            deadline = time.time() + 20
            for line in process.stdout:
                job.follow_line(0, line)
                if job.items[0].get("stage", "").startswith("Building report") or time.time() > deadline:
                    break
        finally:
            process.kill()
            process.wait()
            process.stdout.close()
        self.assertEqual(job.items[0]["stage"], "Building report (jumps, missing tracks)")
        self.assertEqual(job.items[0]["progress"], 0.99)


if __name__ == "__main__":
    unittest.main()
