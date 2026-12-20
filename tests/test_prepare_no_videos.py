"""Prepare scenes passes make-identogram --no-videos only when the installed make-identogram lists it."""
import os
import stat
import tempfile
import unittest

from idtrackerai_validator_server import box_annotations as B


def _fake(folder, name, help_text):
    path = os.path.join(folder, name)
    with open(path, "w") as handle:
        handle.write("#!/bin/sh\ncat <<'END'\n" + help_text + "\nEND\n")
    os.chmod(path, os.stat(path).st_mode | stat.S_IEXEC)
    return path


class SupportsOption(unittest.TestCase):
    def test_new_and_old_make_identogram(self):
        with tempfile.TemporaryDirectory() as folder:
            new = _fake(folder, "new", "usage: make-identogram [--cache] [--no-videos]")
            old = _fake(folder, "old", "usage: make-identogram [--cache]")
            self.assertTrue(B._supports_option(new, "--no-videos"))
            self.assertFalse(B._supports_option(old, "--no-videos"))
            self.assertFalse(B._supports_option(os.path.join(folder, "missing"), "--no-videos"))


if __name__ == "__main__":
    unittest.main()
