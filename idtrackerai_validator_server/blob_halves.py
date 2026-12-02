"""The two halves of a blob holding two flies: the blob cut in two across its long axis (box_annotations.split_boxes
draws their boxes; continuity.RunV2(split=True) follows them from frame to frame, so the halves turn with the blob and
two flies changing places can be noticed)."""
import json
import logging
import os
import threading

import cv2
import numpy as np

from idtrackerai_validator_server.compat import HAS_IDTRACKERAI

logger = logging.getLogger(__name__)

MAX_OFF_PX = 20          # the blob of a detection is the one holding its centroid, or at most this far from it
MAX_KEPT = 200_000       # halves kept in memory

_kept = {}               # (key, frame, x, y) -> halves of a blob, or None (no such blob in the frame)
_lock = threading.Lock()


def blob_at(contours, x, y):
    """The contour holding (x, y), or the nearest within MAX_OFF_PX, as (n, 1, 2) int32; None if there is none."""
    best, best_d = None, -float(MAX_OFF_PX)
    for c in contours:
        if len(c) < 3:
            continue
        poly = np.asarray(c, dtype=np.float32).reshape((-1, 1, 2))
        d = cv2.pointPolygonTest(poly, (float(x), float(y)), True)
        if d > best_d:
            best, best_d = poly.astype(np.int32), d
    return best


def cut(blob):
    """(pixels of one half, pixels of the other, elongation) of a contour cut across its long axis through its centre,
    or None (too small). elongation: long / short standard deviation of its pixels (1 = round)."""
    bx, by, bw, bh = cv2.boundingRect(blob)
    mask = np.zeros((bh, bw), np.uint8)
    cv2.drawContours(mask, [blob - [bx, by]], -1, 1, -1)
    ys, xs = np.nonzero(mask)
    pts = np.c_[xs + bx, ys + by].astype(float)
    if len(pts) < 10:
        return None
    off = pts - pts.mean(0)
    var, axes = np.linalg.eigh(off.T @ off / len(off))
    side = off @ axes[:, 1] >= 0
    if min(side.sum(), (~side).sum()) < 5:
        return None
    return pts[~side], pts[side], float(np.sqrt(var[1] / max(var[0], 1e-9)))


class BlobHalves:
    """halves(frame, x, y) of continuity.RunV2: ((x1, y1), (x2, y2), elongation) of the blob at (x, y), or None.
    contours(frame) -> contours of the frame; key: the recording they are of (halves are kept in memory per key)."""

    def __init__(self, contours, key):
        self.contours, self.key = contours, key

    def __call__(self, frame_number, x, y):
        k = (self.key, int(frame_number), round(float(x), 1), round(float(y), 1))
        with _lock:
            if k in _kept:
                return _kept[k]
        try:
            blob = blob_at(self.contours(int(frame_number)) or [], x, y)
        except LookupError as error:       # the frame cannot be read: not kept, it may be there later
            logger.warning("No outline of the blob at %.0f, %.0f of frame %s: %s", x, y, frame_number, error)
            return None
        parts = cut(blob) if blob is not None else None
        found = None
        if parts is not None:
            (ax, ay), (bx, by) = parts[0].mean(0).tolist(), parts[1].mean(0).tolist()
            found = ((ax, ay), (bx, by), parts[2])
        with _lock:
            if len(_kept) >= MAX_KEPT:
                _kept.clear()
            _kept[k] = found
        return found


def file_contours(basedir, experiment, chunksize, config, built=None):
    """contours(frame) for work outside the server's requests (easy scenes, pre-download, training): `built`
    ({frame: contours}) when it has the frame, else the pre-download's, else segmented from the recording with a
    reader of its own (the viewer's is left where it is; [] without idtrackerai); a minimal bundle's are the publisher's."""
    from idtrackerai_validator_server.exchange_bundle import bundle_contours, bundle_info
    if bundle_info(basedir) is not None:
        return lambda fn: bundle_contours(basedir, fn)
    reader = []

    def contours(fn):
        if built is not None and fn in built:
            return built[fn]
        from idtrackerai_validator_server.annotate_pack import cached_contours
        found = cached_contours(experiment, fn, chunksize)
        if found is not None:
            return found
        if config is None or not HAS_IDTRACKERAI:
            return []
        from idtrackerai_validator_server.backend import process_frame
        from idtrackerai_validator_server.lite_store import LiteVideoCapture
        try:
            if not reader:
                reader.append(LiteVideoCapture(os.path.join(basedir, "metadata.yaml")))
            image, _ = reader[0].get_image(fn)
        except Exception as error:
            raise LookupError(f"frame {fn} cannot be read: {error}")
        if image is None:
            raise LookupError(f"frame {fn} cannot be read")
        if image.ndim == 3:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        return [np.asarray(c) for c in process_frame(image, json.loads(json.dumps(config)))]
    return contours
