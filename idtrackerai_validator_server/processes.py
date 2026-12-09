"""Child processes whose output is read while they run.

A pipe holds 64 KB: a child writing more to a pipe nobody reads blocks for ever. Reading stdout to
its end and stderr only afterwards hung every fetch of the Data collector at 0 % when rsync had an
error to say about every file (2026-12-03).

- Tail(pipe): reads a pipe in a thread until its end and keeps its first and last lines (the first
  one usually names the cause, the last ones how it ended).
- run_rsync(arguments, on_progress, stop=Event): rsync with --info=progress2 in its own session; raises with
  what it said when it fails or copies nothing for STALL_S (RsyncStopped when `stop` was set), and
  leaves no rsync / ssh behind.
"""
import logging
import os
import re
import subprocess
import threading
import time
from collections import deque

from idtrackerai_validator_server.oscompat import end_tree, new_session

logger = logging.getLogger(__name__)

STALL_S = 600            # rsync is stopped when nothing more was copied for this long
END_GRACE_S = 10         # time it gets to put a partial file in place when stopped
MAX_LINE = 400           # characters kept of a line


def _lines(pipe):
    """Lines (bytes, without \\n or \\r) of a binary pipe as they come; closes it at its end."""
    buffer = b""
    with pipe:
        while True:
            data = os.read(pipe.fileno(), 65536)
            if not data:
                break
            *lines, buffer = re.split(rb"[\r\n]", buffer + data)
            yield from lines
            if len(buffer) > 65536:      # no line end in sight
                yield buffer
                buffer = b""
    if buffer:
        yield buffer


class Tail:
    """Reads a binary pipe until its end, in a thread, keeping its first and last lines."""

    def __init__(self, pipe, first=3, last=5):
        self._first, self._n_first, self._last, self._count = [], first, deque(maxlen=last), 0
        self._lock = threading.Lock()
        self._thread = threading.Thread(target=self._read, args=(pipe,), daemon=True)
        self._thread.start()

    def _read(self, pipe):
        for line in _lines(pipe):
            line = line.decode(errors="replace").strip()
            if not line:
                continue
            if len(line) > MAX_LINE:
                line = line[:MAX_LINE] + "…"
            with self._lock:
                self._count += 1
                if len(self._first) < self._n_first:
                    self._first.append(line)
                else:
                    self._last.append(line)

    def text(self, timeout=5):
        """What was kept, once the pipe ended (or after `timeout`: a grandchild may hold it open)."""
        self._thread.join(timeout)
        with self._lock:
            skipped = self._count - len(self._first) - len(self._last)
            return "\n".join(self._first + ([f"… ({skipped} more lines)"] if skipped else []) + list(self._last))


class RsyncStopped(RuntimeError):
    """run_rsync's `stop` was set: rsync was ended (SIGTERM, so a partial file is kept for the next run)."""


class _Progress:
    """Follows rsync's --info=progress2 output in a thread: `percent`, and `moved`, the time
    (monotonic) the bytes or the files done last changed."""

    def __init__(self, pipe):
        self.percent, self.moved, self._seen = 0, time.monotonic(), None
        threading.Thread(target=self._read, args=(pipe,), daemon=True).start()

    def _read(self, pipe):
        for line in _lines(pipe):
            #      1,234,567  12%    1.18MB/s    0:00:10 (xfr#3, to-chk=5/9)
            match = re.match(rb"\s*(\S+)\s+(\d+)%\s[^(]*(.*)", line)
            if not match:
                continue
            seen = match.group(1, 3)
            if seen != self._seen:
                if self._seen is not None or match.group(1) != b"0":
                    self.moved = time.monotonic()
                self._seen = seen
            self.percent = int(match.group(2))


def run_rsync(arguments, on_progress=None, stall_s=None, stop=None):
    """Run `rsync --info=progress2 --no-inc-recursive <arguments>`, calling on_progress(0..1).
    RuntimeError with the first and last lines of its stderr when it fails, or when nothing was
    copied for `stall_s` (default STALL_S). However it ends, its children (its own second process,
    ssh) end with it.

    The destination must not go through a symbolic link below the folder given: rsync >= 3.2.8
    refuses it ("Too many levels of symbolic links"), also with --keep-dirlinks, and without that
    option rsync replaces the link by a folder. Give it os.path.realpath(folder).

    stop: a threading.Event; once set, rsync and its process group (its ssh, never an ssh
    ControlMaster started elsewhere) get SIGTERM (SIGKILL END_GRACE_S later) and RsyncStopped is raised."""
    stall_s = STALL_S if stall_s is None else stall_s
    process = subprocess.Popen(["rsync", "--info=progress2", "--no-inc-recursive", *arguments],
                               stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                               bufsize=0, **new_session())
    stalled, stopped, said = False, False, None
    try:
        stderr, progress, shown = Tail(process.stderr), _Progress(process.stdout), 0
        while True:
            try:
                process.wait(0.2)
                break
            except subprocess.TimeoutExpired:
                pass
            if progress.percent != shown:
                shown = progress.percent
                if on_progress is not None:
                    on_progress(min(shown / 100, 0.999))
            if stop is not None and stop.is_set():
                stopped = True
                break
            if time.monotonic() - progress.moved > stall_s:
                stalled, said = True, stderr.text(0)      # before it complains about being stopped
                break
    finally:
        # also after rsync ended: someone may have killed only the parent
        end_tree(process, END_GRACE_S)
    if stopped:
        raise RsyncStopped(f"stopped at {progress.percent} %; what was copied is kept, sending again goes on from there")
    if stalled:
        waited = f"{stall_s / 60:.0f} min" if stall_s >= 60 else f"{stall_s:g} s"
        raise RuntimeError(f"rsync copied nothing for {waited} (at {progress.percent} %) and was stopped; "
                           f"what it had copied is kept, starting again goes on from there. "
                           + (f"It said: {said}" if said else "It gave no error."))
    said = stderr.text()
    if process.returncode != 0:
        raise RuntimeError(f"rsync exited with {process.returncode}: {said or 'it gave no error'}")
