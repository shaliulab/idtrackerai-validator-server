"""The unit tests never write into the caches of the server of this computer: whatever a test does not set itself goes to a
temporary folder (set before lab_paths is imported)."""
import atexit
import os
import shutil
import tempfile

_caches = tempfile.mkdtemp(prefix="validator-tests-")
atexit.register(shutil.rmtree, _caches, ignore_errors=True)
for _name in ("CONTINUITY_CACHE_DIR", "ANNOTATE_PACK_CACHE", "LABEL_CHECK_CACHE", "QC_CACHE_DIR", "CONFLICT_VIDEO_CACHE"):
    os.environ.setdefault(_name, os.path.join(_caches, _name.lower()))
os.environ.setdefault("LABEL_CHECK_FINE", os.path.join(_caches, "label_check_fine.json"))
