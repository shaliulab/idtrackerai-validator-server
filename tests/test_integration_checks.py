"""read_checks: flyhostel's integration_checks.json (written by every integrate / save) for the Annotate tab."""
import json
import os

from idtrackerai_validator_server import box_annotations


def test_read_checks(tmp_path):
    basedir = str(tmp_path)
    assert box_annotations.read_checks(basedir) is None
    folder = os.path.join(basedir, "flyhostel", "validation")
    os.makedirs(folder)
    checks = {"label": "save-human-annotations", "ok": False, "n_fragment_conflicts": 300,
              "fragment_conflicts": [{"chunk": 1, "fragment": i, "identities": []} for i in range(300)],
              "missing_stretches": [], "n_missing_stretches": 0, "missing_frames": 0}
    with open(os.path.join(folder, "integration_checks.json"), "w") as handle:
        json.dump(checks, handle)
    out = box_annotations.read_checks(basedir)
    assert out["ok"] is False and out["n_fragment_conflicts"] == 300
    assert len(out["fragment_conflicts"]) == box_annotations.CHECKS_LISTED
    assert out["mtime"] > 0
    with open(os.path.join(folder, "integration_checks.json"), "w") as handle:
        handle.write("{not json")
    assert box_annotations.read_checks(basedir) is None
