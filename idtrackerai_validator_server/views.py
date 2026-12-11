"""Per-connection "views" of the Group viewer (and every tab following the loaded experiment).

A view is one browser tab: the client makes a random id, keeps it in sessionStorage (a reload keeps it, another tab
gets its own) and sends it with every request (header `X-Validator-View`, or `?view=` in URLs put in element
attributes). The server keeps per view the experiment it loaded and its tracking source (use_val); experiments are
opened once (`OpenExperiment`: recording, metadata, databases per tracking source) and shared by every view showing
them, at most `max_open` at a time (the least recently used is closed first; a view whose experiment was closed opens it
again at its next request, so no view ever loses its experiment).

Which view a request is (`Registry.resolve`):
- its id (header, else `?view=`): that view; an id never seen starts with the experiment the tab says it showed (header
  `X-Validator-View-Experiment`, kept in sessionStorage by the client: the tab survives a server restart, a duplicated
  tab gets an id of its own and keeps showing the same), else (a new tab) with the experiment of the view this browser
  loaded last (cookie `validator_view_<port>`, set by /api/load), else with the experiment loaded last on the server,
  else none;
- no id (scripts: pe_record.py, curl, a link typed in the address bar): the browser's cookie view, else the view that
  loaded last on the server (`default`), i.e. "the most recently loaded experiment", which is what the single loaded
  experiment was before.

`CURRENT_VIEW` (a ContextVar) holds the view id of the request being answered; jobs.start_job carries it into the job's
thread, so a job keeps following the view that started it.

Pure Python: the opener (app.py) does the opening, so the registry is tested with fake experiments
(tests/test_views.py)."""
import contextvars
import itertools
import logging
import os
import re
import threading
import time
import uuid
from collections import OrderedDict

logger = logging.getLogger(__name__)

HEADER = "X-Validator-View"
EXPERIMENT_HEADER = "X-Validator-View-Experiment"
PARAM = "view"
MAX_OPEN = int(os.environ.get("VALIDATOR_MAX_OPEN", 8))
# an experiment no view has asked about for this long is closed (memory)
EXPERIMENT_IDLE_S = float(os.environ.get("VALIDATOR_EXPERIMENT_IDLE_S", 3600))
# a view not seen for this long is forgotten (its tab, if it comes back, starts as a new one)
VIEW_IDLE_S = 14 * 86400
MAX_VIEWS = 2000
VIEW_ID_RE = re.compile(r"^[A-Za-z0-9_-]{4,64}$")

CURRENT_VIEW = contextvars.ContextVar("validator_view", default=None)
_serials = itertools.count(1)


def valid_id(value):
    return value if isinstance(value, str) and VIEW_ID_RE.match(value) else None


def new_id():
    return uuid.uuid4().hex[:16]


class OpenExperiment:
    """An experiment opened once for every view showing it. `fields` (app.py's opener): cap, offset, chunksize,
    framerate, config, store_info, bundle, has_blobs, n_animals, environment, default_use_val, stamp.
    `make_manager(use_val)` -> DatabaseManager or None (no database); one per tracking source, made when first asked."""

    def __init__(self, experiment, make_manager=None, **fields):
        self.experiment = experiment
        self.serial = next(_serials)       # cache keys (an id() can be reused once this one is gone)
        self.make_manager = make_manager
        self.managers = {}
        self._manager_lock = threading.Lock()
        self.reader = threading.Lock()     # one frame read at a time from its recording
        self.reader_at = None              # last frame number read (reads forward instead of seeking)
        self.last_frame = None             # size of the blank image of an unreadable frame
        self.used = time.time()
        self.closed = False
        self.default_use_val = False
        self.has_database = make_manager is not None
        for key, value in fields.items():
            setattr(self, key, value)

    def manager(self, use_val=None):
        """The DatabaseManager of that tracking source (None = the experiment's default), shared by the views"""
        if self.make_manager is None:
            return None
        use_val = self.default_use_val if use_val is None else bool(use_val)
        with self._manager_lock:
            manager = self.managers.get(use_val)
            if manager is None:
                manager = self.managers[use_val] = self.make_manager(use_val)
            return manager

    def remove_sessions(self):
        """End this thread's database sessions (end of a request: a session kept open holds an old snapshot)"""
        for manager in list(self.managers.values()):
            try:
                manager.remove_session()
            except Exception:       # noqa: BLE001 - never fail a request's teardown
                pass

    def close(self):
        self.closed = True
        on_close = getattr(self, "on_close", None)
        if on_close is not None:
            try:
                on_close()
            except Exception as error:  # noqa: BLE001
                logger.warning("Forgetting the caches of %s: %s", self.experiment, error)
        for manager in list(self.managers.values()):
            try:
                manager.dispose()
            except Exception as error:  # noqa: BLE001
                logger.warning("Closing the database of %s: %s", self.experiment, error)


class View:
    __slots__ = ("id", "experiment", "use_val", "seen", "loaded")

    def __init__(self, view_id, experiment=None, use_val=None):
        self.id = view_id
        self.experiment = experiment
        self.use_val = use_val      # None: the experiment's default
        self.seen = time.time()
        self.loaded = None          # when it last loaded an experiment

    def to_dict(self):
        return {"id": self.id, "experiment": self.experiment, "use_val": self.use_val, "seen": self.seen}


class Registry:
    """view id -> View; experiment -> OpenExperiment (LRU, at most max_open)"""

    def __init__(self, opener, max_open=MAX_OPEN, experiment_idle_s=EXPERIMENT_IDLE_S, view_idle_s=VIEW_IDLE_S,
                 max_views=MAX_VIEWS, stamp=None):
        self.opener = opener                # experiment -> OpenExperiment (slow: done outside the registry's lock)
        self.stamp = stamp                  # experiment -> anything; an open experiment whose stamp changed is reopened on load
        self.max_open = max(1, int(max_open))
        self.experiment_idle_s = experiment_idle_s
        self.view_idle_s = view_idle_s
        self.max_views = max_views
        self._lock = threading.RLock()
        self._views = OrderedDict()         # id -> View, least recently seen first
        self._open = OrderedDict()          # experiment -> OpenExperiment, least recently used first
        self._opening = {}                  # experiment -> Lock held while it is opened
        self.default = None                 # id of the view that loaded last

    # -- views --

    def view(self, view_id, inherit=None, experiment=None):
        """The view of that id, made when new: with `experiment` (a value or a callable giving it; what the tab says it showed: after a server restart, or
        in a duplicated tab), else the experiment of view `inherit`, else of the default view"""
        now = time.time()
        with self._lock:
            v = self._views.get(view_id)
            if v is None:
                source = self._views.get(inherit) if inherit else None
                if source is None or source.experiment is None:
                    source = self._views.get(self.default) if self.default else None
                if callable(experiment):        # asked only now: the view is new
                    experiment = experiment()
                if experiment:
                    v = View(view_id, experiment)
                else:
                    v = View(view_id, source.experiment if source else None, source.use_val if source else None)
                self._views[view_id] = v
                self._forget_views(now)
            else:
                self._views.move_to_end(view_id)
            v.seen = now
            return v

    def get_view(self, view_id):
        with self._lock:
            return self._views.get(view_id)

    def default_view(self):
        with self._lock:
            return self._views.get(self.default) if self.default else None

    def resolve(self, view_id=None, cookie=None, experiment=None):
        """The View of a request: its id (a new one starts with `experiment`, the tab's hint, else with the cookie's
        view's experiment), else the cookie's, else the default. None only when no view exists yet and no id was given."""
        view_id, cookie = valid_id(view_id), valid_id(cookie)
        if view_id:
            return self.view(view_id, inherit=cookie, experiment=experiment)
        with self._lock:
            v = self._views.get(cookie) if cookie else None
            if v is None or v.experiment is None:
                v = self.default_view()
            if v is not None:
                v.seen = time.time()
            return v

    def _forget_views(self, now):
        while len(self._views) > self.max_views:
            gone, _ = self._views.popitem(last=False)
            if gone == self.default:
                self.default = None
        for vid in [vid for vid, v in self._views.items() if now - v.seen > self.view_idle_s and vid != self.default]:
            del self._views[vid]

    def views(self):
        with self._lock:
            return [v.to_dict() for v in self._views.values()]

    def experiments_in_views(self):
        """Experiments some view shows (open or not)"""
        with self._lock:
            return {v.experiment for v in self._views.values() if v.experiment}

    # -- experiments --

    def load(self, view_id, experiment, set_default=True):
        """Open `experiment` (again when its stamp changed) for that view, its tracking source back to the default.
        Raises what the opener raises (the view keeps its experiment then)."""
        current = self.opened(experiment, refresh=True)
        with self._lock:
            v = self.view(view_id)
            v.experiment = experiment
            v.use_val = None
            v.loaded = time.time()
            if set_default:
                self.default = view_id
        return v, current

    def set_use_val(self, view_id, use_val):
        with self._lock:
            v = self._views.get(view_id)
            if v is not None:
                v.use_val = bool(use_val)
            return v

    def opened(self, experiment, refresh=False):
        """The OpenExperiment of `experiment`, opened now when it is not (then the least recently used ones beyond
        max_open, and those idle for experiment_idle_s, are closed). refresh: reopen when its stamp changed."""
        with self._lock:
            current = self._open.get(experiment)
            if current is not None and refresh and self.stamp is not None:
                try:
                    if self.stamp(experiment) != getattr(current, "stamp", None):
                        current = None
                except Exception:       # noqa: BLE001 - reopened: the opener says what is wrong
                    current = None
            if current is not None:
                self._open.move_to_end(experiment)
                current.used = time.time()
                return current
            opening = self._opening.setdefault(experiment, threading.Lock())
        with opening:       # one opening per experiment at a time; others wait for it, not for the registry
            with self._lock:
                current = self._open.get(experiment)
                fresh = current is not None and (not refresh or self.stamp is None)
                if current is not None and refresh and self.stamp is not None:
                    try:
                        fresh = self.stamp(experiment) == getattr(current, "stamp", None)
                    except Exception:   # noqa: BLE001
                        fresh = False
                if fresh:
                    self._open.move_to_end(experiment)
                    current.used = time.time()
                    return current
            t0 = time.time()
            new = self.opener(experiment)
            logger.info("Opened %s in %.1f s", experiment, time.time() - t0)
            new.used = time.time()
            with self._lock:
                old = self._open.pop(experiment, None)
                self._open[experiment] = new
                closing = [old] if old is not None else []
                closing += self._evict()
            for gone in closing:
                logger.info("Closing %s", gone.experiment)
                gone.close()
            return new

    def _evict(self):
        """Under the lock: open experiments to close (beyond max_open, least recently used first; idle ones)"""
        out = []
        now = time.time()
        for experiment in [e for e, o in self._open.items() if now - o.used > self.experiment_idle_s]:
            if len(self._open) <= 1:
                break
            out.append(self._open.pop(experiment))
        while len(self._open) > self.max_open:
            _, gone = self._open.popitem(last=False)
            out.append(gone)
        return out

    def sweep(self):
        """Close the experiments idle for experiment_idle_s (called now and then)"""
        with self._lock:
            closing = self._evict()
        for gone in closing:
            logger.info("Closing %s (idle)", gone.experiment)
            gone.close()
        return [g.experiment for g in closing]

    def open_experiments(self):
        with self._lock:
            return list(self._open.values())

    def is_open(self, experiment):
        with self._lock:
            return experiment in self._open

    def for_view(self, view):
        """(OpenExperiment or None, DatabaseManager or None) of a view, opening its experiment when it was closed"""
        if view is None or view.experiment is None:
            return None, None
        current = self.opened(view.experiment)
        return current, current.manager(view.use_val)
