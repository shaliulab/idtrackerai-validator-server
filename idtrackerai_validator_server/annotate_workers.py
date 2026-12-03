"""Processes of their own for the Annotate tab's long computations (the frame data of a chunk, the easy scenes).

They are Python: in a thread of the server they and the requests take turns on one interpreter, and a frame's answer
took seconds while one ran. The processes are started when something is asked and end IDLE_S after the last one, so an
idle server has none (updater.py lists every process of the service as work a restart would stop).
"""
import logging
import multiprocessing
import os
import threading
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool

from idtrackerai_validator_server import lab_paths

logger = logging.getLogger(__name__)

WORKERS = max(1, int(lab_paths.ANNOTATE_WORKERS))
IDLE_S = 20


def _end_with_server():
    """A killed server cannot end its workers, which would wait for work forever"""
    multiprocessing.parent_process().join()
    os._exit(1)


def init_worker():
    """A worker uses ~1 core (OpenCV, BLAS and OpenMP would take every one) and gives way to the server"""
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[var] = "1"
    os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "threads;2"
    import cv2
    cv2.setNumThreads(1)
    if hasattr(os, "nice"):
        os.nice(5)
    threading.Thread(target=_end_with_server, daemon=True).start()


class Pool:
    """Worker processes started when something is submitted, ended IDLE_S after the last one is done"""

    def __init__(self, workers):
        self.workers = workers
        self._lock = threading.Lock()
        self._pool, self._running, self._timer = None, 0, None

    def submit(self, function, *args):
        """Future of function(*args) in a worker process (a module's function, arguments that can be pickled)"""
        with self._lock:
            for again in (True, False):
                if self._pool is None:
                    # the server has threads: no fork
                    self._pool = ProcessPoolExecutor(max_workers=self.workers, mp_context=multiprocessing.get_context("spawn"),
                                                     initializer=init_worker)
                try:
                    future = self._pool.submit(function, *args)
                    break
                except BrokenProcessPool:       # a worker was killed: new ones
                    self._pool = None
                    if not again:
                        raise
            self._running += 1
        future.add_done_callback(self._done)
        return future

    def _done(self, _):
        with self._lock:
            self._running -= 1
            if self._running:
                return
            if self._timer is not None:
                self._timer.cancel()
            self._timer = threading.Timer(IDLE_S, self._end_when_idle)
            self._timer.daemon = True
            self._timer.start()

    def _end_when_idle(self):
        with self._lock:
            if self._running or self._pool is None:
                return
            pool, self._pool = self._pool, None
        pool.shutdown(wait=False)


jobs = Pool(WORKERS)                    # the easy scenes: minutes
asked = Pool(min(2, WORKERS))           # a chunk's frame data, which a browser is waiting for: not behind them
