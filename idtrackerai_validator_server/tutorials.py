"""tutorials.py  —  tutorial videos of the How to use tab.

The videos (~25 MB each) are not in git: each is an asset of a GitHub release of $VALIDATOR_UPDATE_REPO under
its own tag (`TUTORIALS_TAG`, independent of the app's version, so a new app release needs nothing attached),
downloaded once by the server into $VALIDATOR_TUTORIALS_DIR (default ~/.cache/idtrackerai-validator/tutorials)
and served from there with Range requests. The download starts by itself the first time the How to use tab
lists the videos (one try per server run; POST /api/tutorials/<id>/download tries again), is written to a
`.part` file, checked against the size and sha256 below and then renamed. A file copied into the folder by
hand is used as it is (only its presence is checked), so an offline install can get it from a USB stick.
$VALIDATOR_TUTORIALS_URL replaces the download base (a mirror, or a local http server in tests).

GET  /api/tutorials                 -> {"tutorials": [{id, title, description, chapters [{t, title}], seconds,
                                        available, url, bytes, download: {state, done, total, error} | null,
                                        source}], "folder"}
GET  /api/tutorials/<id>.mp4        -> the video (404 while it is not here)
POST /api/tutorials/<id>/download   -> starts the download again (202), 200 when already here
"""

import hashlib
import logging
import os
import threading
import urllib.request

from flask import abort, jsonify, send_file

from idtrackerai_validator_server import lab_paths

logger = logging.getLogger(__name__)

TUTORIALS_TAG = "tutorials-2026-12"
USER_AGENT = "idtrackerai-validator-tutorials"
CHUNK = 1 << 20

TUTORIALS = [
    {
        "id": "annotate",
        "title": "The Annotate tab",
        "description": "Boxes, tracks, copying, problem regions, tags, integration and pre-download, in 8 short chapters.",
        "file": "annotate_tab_tutorial.mp4",
        "bytes": 25241341,
        "sha256": "c1648e1c060b113f1c4af91bdc53357f3c6ac27146bd084a92032a46e7e96565",
        "seconds": 511,
        "chapters": [
            [0, "Introduction"],
            [27, "1. Draw a box, and make it last (New track, H)"],
            [102, "2. Propagate a box into the next frames (C)"],
            [153, "3. Copy a box from the frame before (P, Shift+P)"],
            [194, "4. Where to look: the problem regions"],
            [241, "5. Start a frame over: idtrackerai boxes"],
            [278, "6. Fragments and the NEW-FRAGMENT tag"],
            [341, "7. Check labels and Integrate"],
            [421, "8. Pre-download the scenes"],
            [501, "Keys to remember"],
        ],
    },
]
BY_ID = {t["id"]: t for t in TUTORIALS}

_lock = threading.Lock()
_downloads = {}     # id -> {"state": "downloading" | "failed" | "done", "done", "total", "error"}


def folder():
    return lab_paths.TUTORIALS_DIR


def path_of(tutorial):
    return os.path.join(folder(), tutorial["file"])


def source_url(tutorial):
    base = lab_paths.TUTORIALS_URL or "{}/{}/releases/download/{}".format(
        lab_paths.UPDATE_WEB, lab_paths.UPDATE_REPO, TUTORIALS_TAG)
    return base.rstrip("/") + "/" + tutorial["file"]


def available(tutorial):
    path = path_of(tutorial)
    return os.path.isfile(path) and os.path.getsize(path) > 0


def _download(tutorial):
    """Fetch the release asset into <file>.part, check size and sha256, rename it into place."""
    state = _downloads[tutorial["id"]]
    final = path_of(tutorial)
    part = final + ".part"
    try:
        os.makedirs(folder(), exist_ok=True)
        request = urllib.request.Request(source_url(tutorial), headers={"User-Agent": USER_AGENT})
        digest = hashlib.sha256()
        with urllib.request.urlopen(request, timeout=30) as response, open(part, "wb") as out:
            state["total"] = int(response.headers.get("Content-Length") or tutorial["bytes"])
            while True:
                block = response.read(CHUNK)
                if not block:
                    break
                out.write(block)
                digest.update(block)
                state["done"] += len(block)
        if state["done"] != tutorial["bytes"]:
            raise ValueError("got {} bytes, expected {}".format(state["done"], tutorial["bytes"]))
        if digest.hexdigest() != tutorial["sha256"]:
            raise ValueError("the file's sha256 is not the expected one")
        os.replace(part, final)
        state["state"] = "done"
        logger.info("tutorial %s downloaded to %s", tutorial["id"], final)
    except Exception as error:      # network, HTTP 404 (no release yet), disk, check
        state.update(state="failed", error="{}: {}".format(error.__class__.__name__, error))
        logger.warning("tutorial %s not downloaded from %s: %s", tutorial["id"], source_url(tutorial), error)
        try:
            os.remove(part)
        except OSError:
            pass


def start_download(tutorial, again=False):
    """Start fetching the video unless it is here, being fetched, or (unless `again`) failed in this run."""
    with _lock:
        if available(tutorial):
            return False
        state = _downloads.get(tutorial["id"])
        if state and (state["state"] == "downloading" or (state["state"] == "failed" and not again)):
            return False
        _downloads[tutorial["id"]] = {"state": "downloading", "done": 0, "total": tutorial["bytes"], "error": None}
    threading.Thread(target=_download, args=(tutorial,), name="tutorial-" + tutorial["id"], daemon=True).start()
    return True


def describe(tutorial):
    here = available(tutorial)
    state = _downloads.get(tutorial["id"])
    return {
        "id": tutorial["id"], "title": tutorial["title"], "description": tutorial["description"],
        "seconds": tutorial["seconds"], "chapters": [{"t": t, "title": title} for t, title in tutorial["chapters"]],
        "available": here, "url": "/api/tutorials/{}.mp4".format(tutorial["id"]) if here else None,
        "bytes": os.path.getsize(path_of(tutorial)) if here else tutorial["bytes"],
        "download": None if here or not state else dict(state), "source": source_url(tutorial),
    }


def register_tutorials(app):
    @app.route("/api/tutorials", methods=["GET"])
    def tutorials_list():
        for tutorial in TUTORIALS:
            start_download(tutorial)
        return jsonify({"tutorials": [describe(t) for t in TUTORIALS], "folder": folder()})

    @app.route("/api/tutorials/<tutorial_id>.mp4", methods=["GET"])
    def tutorials_video(tutorial_id):
        tutorial = BY_ID.get(tutorial_id)
        if tutorial is None or not available(tutorial):
            abort(404)
        response = send_file(path_of(tutorial), mimetype="video/mp4", conditional=True, max_age=86400)
        response.headers["Accept-Ranges"] = "bytes"
        return response

    @app.route("/api/tutorials/<tutorial_id>/download", methods=["POST"])
    def tutorials_download(tutorial_id):
        tutorial = BY_ID.get(tutorial_id)
        if tutorial is None:
            abort(404)
        started = start_download(tutorial, again=True)
        return jsonify(describe(tutorial)), (202 if started else 200)
