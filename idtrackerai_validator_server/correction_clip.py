"""The clip of one proposed identity correction (review_sets.py, renderer "swap_correction"), drawn in the look of the owner's
corrections_18_swaps.mp4 (swap scan of 2026-12, its scripts/make_video.py): a 2 s card saying what, how long and which
side is right, then the flies concerned followed in two panels, left the tables now ("NOW"), right the same frames after
the proposed correction ("AFTER THE CORRECTION"), the whole arena between them (now and after). It starts 2 s before the
change, or earlier when the flies concerned came within NEAR_BL body lengths of each other before (the approach, as far back
as the rows files go: 4 s in the swap scan's), and plays at half real time (every frame of a 47 fps recording), until 3 s after the change
or until they part; the half second around the change 8 times slower still, holds on the last frame before and the first
after it. The speed is written on every frame.

Run as a child of the server (`python -m idtrackerai_validator_server.correction_clip request.json`, nice 19): it prints
JSON lines, {"progress": p} while drawing and {"result": {...}} at the end. Reads the recording's chunk videos (the
experiment folder, else its copy in the backup) and the rows of the proposal set; writes only the mp4 it is given.

request: item (its render: flies, what, how_long, correction, kind (correction | undecided | suspect: a suspected swap of
lasting_swaps.py, right = the identities exchanged back), before / after: rows files of the set, csv
frame_number,identity,x,y; after null = nothing changes), set_dir, video_dirs, chunksize, framerate, n_animals, out,
position [k, n]. make() itself takes the scene and the rows files directly."""
import json
import os
import sys

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

from idtrackerai_validator_server import conflict_render

W, H, P, FPS = conflict_render.W, conflict_render.H, 760, conflict_render.FPS
SM = 370                 # the whole arena between the panels, now and after
CARD_S = 2
BG, INK, GREY, RED, BLUE = (250, 249, 246), (20, 20, 20), (110, 110, 110), (170, 30, 0), (0, 80, 160)
RGB = [(0, 0, 0), (213, 40, 0), (0, 100, 200), (0, 140, 90), (190, 60, 160), (190, 120, 0), (80, 80, 80)]     # by identity
_fonts = {}


def ink(i):
    """Colour of identity i: those of the owner's video, then spread over the hues"""
    if 0 <= i < len(RGB):
        return RGB[i]
    r, g, b = conflict_render.colour(i)
    return (int(r * .75), int(g * .75), int(b * .75))


def font(size, bold=True):
    """DejaVu Sans, the font of the owner's video (matplotlib ships it)"""
    if (size, bold) not in _fonts:
        import matplotlib
        name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
        _fonts[size, bold] = ImageFont.truetype(os.path.join(matplotlib.get_data_path(), "fonts", "ttf", name), size)
    return _fonts[size, bold]


def text(d, xy, s, f, fill=INK, anchor="la", **k):
    d.text(xy, s, font=f, fill=fill, anchor=anchor, **k)


def wrap(d, s, f, w):
    lines, cur = [], ""
    for word in str(s).split():
        if d.textlength(cur + " " + word, font=f) > w and cur:
            lines.append(cur)
            cur = word
        else:
            cur = (cur + " " + word).strip()
    return lines + [cur]


def read_rows(path):
    """{frame: [(identity, x, y)]}; None without file"""
    if not path or not os.path.exists(path):
        return None
    out = {}
    table = pd.read_csv(path, comment="#")[["frame_number", "identity", "x", "y"]].drop_duplicates()
    for f, i, x, y in table.itertuples(index=False):
        if x == x and y == y:
            out.setdefault(int(f), []).append((int(i), float(x), float(y)))
    return out


class Frames:
    """Grey frames of the recording by frame number: <dir>/<chunk:06d>.mp4, the first dir that has the chunk; read forward
    when close, else seek"""

    def __init__(self, dirs, chunksize):
        self.dirs, self.cs, self.cap = [d for d in dirs if d], int(chunksize), None

    def path(self, chunk):
        for d in self.dirs:
            p = os.path.join(d, f"{chunk:06d}.mp4")
            if os.path.exists(p):
                return p
        return None

    def available(self, fn):
        return self.path(int(fn) // self.cs) is not None

    def image(self, fn):
        c, i = divmod(int(fn), self.cs)
        if self.cap is None or self.cap[0] != c:
            p = self.path(c)
            if p is None:
                return None
            self.cap = [c, cv2.VideoCapture(p), 0]
        cap = self.cap[1]
        if self.cap[2] != i:
            if 0 < i - self.cap[2] < 60:
                for _ in range(i - self.cap[2]):
                    cap.grab()
            else:
                cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ok, im = cap.read()
        self.cap[2] = i + 1
        if not ok:
            return None
        return cv2.cvtColor(im, cv2.COLOR_BGR2GRAY) if im.ndim == 3 else im


def card(scene, position):
    undecided = scene.get("kind") == "undecided"
    im = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(im)
    text(d, (100, 110), scene.get("title") or f"Scene {scene['id']}", font(84), RED if undecided else INK)
    if position:
        text(d, (W - 100, 130), f"scene {position[0]} of {position[1]}", font(34, False), anchor="ra")
    text(d, (100, 235), scene["experiment"], font(46))
    text(d, (100, 300), f"frame {scene['frame']}", font(46), BLUE)
    y = 410
    rows = (("What", scene.get("what") or ""), ("How long", scene.get("how_long") or "-"),
            ("Decision" if undecided else "Correction", scene.get("correction") or ""),
            ("Labels", "left: the validated tables as they are now. Right: " + (
                "the same identities exchanged back from the jump on (each fly keeps the identity it had before it)"
                if scene.get("kind") == "suspect" else
                "the same, nothing is changed" if undecided or not scene.get("has_after", True)
                else "the same tables after the correction, rehearsed on a copy")))
    for head, s in rows:
        text(d, (100, y), head, font(34), GREY)
        f = font(34, head != "Labels")
        alarm = "NOT KNOWN" in s or "UNDECIDED" in s
        for line in wrap(d, s, f, 1440):
            text(d, (370, y), line, f, RED if alarm else INK)
            y += 48
        y += 30
    return np.asarray(im)


# Timing, shared with crop_clip.py. The flies concerned are "near" while their centres are at most NEAR_BL body lengths apart
# (3 body lengths = 7.5 mm, 250 px at 333 px/cm: about 1.5 body lengths of floor between them, well before they touch).
# The whole approach (LEAD_S before they first come near), the contact and the parting (TAIL_S after) play at SLOW times real
# time (every frame on screen up to 60 fps); within CHANGE_S of the change 8 times slower still, then holds. Near stretches less than
# JOIN_S apart are one approach; at most MAX_BEFORE_S / MAX_AFTER_S of it around the change.
NEAR_BL, BODY_MM = 3.0, 2.5
SLOW, CHANGE_SLOW, CHANGE_S = .5, 1 / 8, .25
LEAD_S, TAIL_S, JOIN_S = 1.5, 1.0, 3.0
MAX_BEFORE_S, MAX_AFTER_S = 20.0, 12.0
RAMP = (1, 2, 4, 8)          # speeds between a fast forward and an approach, a quarter of a video second each


def speed_text(sp):
    """'43x', '1x', '1/2x', 'paused'"""
    if sp <= 0:
        return "paused"
    return f"{sp:.0f}x" if sp >= .95 else f"1/{round(1 / sp)}x"


def fill_gaps(m, n):
    """m with the False runs shorter than n frames between two True ones made True"""
    m = m.copy()
    idx = np.flatnonzero(m)
    for a, b in zip(idx[:-1], idx[1:]):
        if 1 < b - a <= n:
            m[a:b] = True
    return m


def approach(dist, at, near, fps, lo=0):
    """[first, last] source frames to play slowly around the change at frame `at`: the stretch where `dist` (per frame from
    `lo`, NaN = unknown) is <= near and that holds the change (near stretches < JOIN_S apart joined; the change itself always
    counts), LEAD_S before it, TAIL_S after it, at most MAX_BEFORE_S / MAX_AFTER_S around the change"""
    n = len(dist)
    k = int(np.clip(at - lo, 0, n - 1))
    with np.errstate(invalid="ignore"):
        m = np.asarray(dist) <= near
    c = int(CHANGE_S * fps) + 1
    m[max(0, k - c):k + c + 1] = True
    m = fill_gaps(m, int(JOIN_S * fps))
    a = b = k
    while a > 0 and m[a - 1]:
        a -= 1
    while b < n - 1 and m[b + 1]:
        b += 1
    a = max(a - int(LEAD_S * fps), k - int(MAX_BEFORE_S * fps), 0)
    b = min(b + int(TAIL_S * fps), k + int(MAX_AFTER_S * fps), n - 1)
    return lo + a, lo + b


def speeds(n, windows, changes, fps, fast):
    """Speed (times real time) of each of n source frames: `fast` far from everything, SLOW in the windows [a, b], CHANGE_SLOW
    within CHANGE_S of each change, RAMP from fast to slow and back around each window"""
    sp = np.full(n, float(fast))
    for a, b in windows:
        e0, e1 = a, b + 1
        for s in RAMP:             # outwards from the window: 1x, 2x, 4x, 8x, each for a quarter of a video second
            w = int(s * fps / FPS * FPS / 4)
            sp[max(0, e0 - w):e0] = np.minimum(sp[max(0, e0 - w):e0], s)
            sp[e1:e1 + w] = np.minimum(sp[e1:e1 + w], s)
            e0, e1 = e0 - w, e1 + w
        sp[max(0, a):b + 1] = np.minimum(sp[max(0, a):b + 1], SLOW)
    c = int(CHANGE_S * fps)
    for f in changes:
        sp[max(0, f - c):f + c + 1] = np.minimum(sp[max(0, f - c):f + c + 1], CHANGE_SLOW)
    return sp


def sequence(sp, fps, lo=0):
    """[(frame, speed)] per video frame going through the source frames lo, lo + 1, ... at their speeds sp"""
    out, t, n = [], 0., len(sp)
    while True:
        k = int(t)
        if k >= n:
            break
        out.append((lo + k, float(sp[k])))
        nt = t + sp[k] * fps / FPS
        slower = np.flatnonzero(sp[k + 1:int(nt) + 1] < sp[k])
        t = k + 1 + slower[0] if len(slower) else nt          # never jump over the start of a slower part
    if out and out[-1][0] != lo + n - 1:
        out.append((lo + n - 1, float(sp[-1])))
    return out


def plan(f, fps, dist=None, lo=None, near=250.):
    """(frame, speed) per video frame: from 2 s before the change to 3 s after it, longer when the flies were near each other
    before or after (`dist` per frame from `lo`: the approach), at SLOW, 8 times slower within CHANGE_S of the change"""
    a, b = int(f - 2 * fps), int(f + 3 * fps)
    if dist is not None and len(dist):
        u, v = approach(dist, f, near, fps, lo)
        a, b = max(min(a, u), lo), min(max(b, v), lo + len(dist) - 1)
    return sequence(speeds(b - a + 1, [(0, b - a)], [f - a], fps, SLOW), fps, a)


def frames(req, progress=lambda p: None):
    """Yields (RGB image, repeats) of the whole clip"""
    scene, fps, n_animals = req["scene"], float(req["framerate"]), int(req["n_animals"])
    undecided = scene.get("kind") == "undecided"
    f, ids = int(scene["frame"]), [int(i) for i in scene["flies"]]
    A = read_rows(req["before"])
    if A is None:
        raise RuntimeError(f"no rows of the tables for scene {scene['id']}")
    B = read_rows(req.get("after"))
    same = B is None
    if same:
        B = A
    scene = {**scene, "has_after": not same}
    src = Frames(req.get("video_dirs") or [], req["chunksize"])
    im0 = src.image(f)
    has = im0 is not None
    if has:
        hw = im0.shape[:2]
    else:
        side = int(max(max(abs(y) for L in A.values() for _, _, y in L), max(abs(x) for L in A.values() for _, x, _ in L)) + 40)
        hw = (max(side, 1030),) * 2
    body = 83 * hw[0] / 2100 if hw[0] > 1500 else 45

    # the approach: how far apart the flies concerned are in each frame of the rows (one fly: the one nearest it at the change)
    lo, hi = min(A), max(A)
    group = set(ids)
    if len(group) == 1:
        (i0,) = group
        p0 = [(x, y) for j, x, y in A.get(f, A.get(f - 1, [])) if j == i0]
        rest = [(np.hypot(x - p0[0][0], y - p0[0][1]), j) for j, x, y in A.get(f, A.get(f - 1, [])) if j != i0] if p0 else []
        if rest:
            group.add(min(rest)[1])
    dist = np.full(hi - lo + 1, np.nan)
    if len(group) > 1:
        for g in range(lo, hi + 1):
            P_ = [(x, y) for j, x, y in A.get(g, []) if j in group]
            if len(P_) > 1:
                P_ = np.array(P_)
                D = np.hypot(*(P_[:, None] - P_[None]).transpose(2, 0, 1))
                dist[g - lo] = D[np.triu_indices(len(P_), 1)].min()
    seq = plan(f, fps, dist, lo, NEAR_BL * body)

    # the view follows the flies concerned (their places, the same on both sides), slowly
    from scipy.ndimage import gaussian_filter1d, maximum_filter1d
    span = np.arange(int(seq[0][0] - .2 * fps), int(seq[-1][0] + .2 * fps) + 1)
    xy = []
    for i in ids:
        q = [(g, x, y) for g in span for j, x, y in B.get(int(g), []) if j == i]
        if q:
            q = np.array(q)
            xy.append(np.c_[np.interp(span, q[:, 0], q[:, 1]), np.interp(span, q[:, 0], q[:, 2])])
    if not xy:              # none of them in the rows: the whole arena
        xy = [np.tile([hw[1] / 2, hw[0] / 2], (len(span), 1))]
    xy = np.array(xy)
    lo, hi = xy.min(0), xy.max(0)
    w, w2 = int(.35 * fps) * 2 + 1, .25 * fps
    lo = gaussian_filter1d(-maximum_filter1d(-lo, w, axis=0), w2, axis=0)
    hi = gaussian_filter1d(maximum_filter1d(hi, w, axis=0), w2, axis=0)
    size = np.minimum(np.maximum(6 * body, (hi - lo).max(1) + 3 * body), hw[0])
    centre = (lo + hi) / 2

    def view(g):
        k = int(np.clip(g - span[0], 0, len(span) - 1))
        s = size[k]
        c = np.clip(centre[k], s / 2, np.maximum(np.array(hw[::-1]) - s / 2, s / 2))
        return (*(c - s / 2), s, P / s)

    def full(g):
        return set(ids) <= {i for i, _, _ in B.get(g, [])} and (undecided or same or any(i in ids for i, _, _ in A.get(g, [])))

    g0 = next((g for g in range(f - 1, int(f - .6 * fps), -1) if full(g)), f - 1)
    g1 = next((g for g in range(f, int(f + .6 * fps)) if full(g)), f)
    k = next(i for i, (g, _) in enumerate(seq) if g >= g0)
    seq = seq[:k] + [(g0, 0)] * 33 + [q for q in seq[k:] if g0 < q[0] < g1] + [(g1, 0)] * 36 + [q for q in seq[k:] if q[0] >= g1]

    yield card(scene, req.get("position")), CARD_S * FPS
    med = float(np.median(im0)) if has else 240.
    suspect = scene.get("kind") == "suspect"      # lasting_swaps.py: a suspected swap, nothing corrected
    right = "NO CORRECTION" if undecided or same else "IF EXCHANGED BACK" if suspect else "AFTER THE CORRECTION"
    top = "UNDECIDED, nothing changed" if undecided else ("nothing changed" if same else "flies " + ", ".join(map(str, ids)))
    i, total = 0, len(seq)
    while i < total:
        g, sp = seq[i]
        n = 1
        while i + n < total and seq[i + n] == (g, sp):
            n += 1
        yield draw(g, sp, f, src if has else None, hw, view, A, B, body, med, scene, top, right, fps, n_animals), n
        i += n
        progress(i / total)


def draw(g, sp, f, src, hw, view, A, B, body, med, scene, top, right, fps, n_animals):
    has = src is not None
    im = src.image(g) if has else None
    if has and im is None:
        im = np.full(hw, 235, np.uint8)
    x0, y0, s, z = view(g)
    cv = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(cv)
    text(d, (30, 14), f"{scene.get('title') or scene['id']}   {scene['experiment']}", font(34))
    text(d, (W - 30, 14), top, font(34), RED, anchor="ra")
    M = cv2.getRotationMatrix2D((0, 0), 0, z)
    M[:, 2] = (-x0 * z, -y0 * z)
    crop = (cv2.warpAffine(im, M, (P, P), flags=cv2.INTER_AREA if z < 1 else cv2.INTER_CUBIC, borderValue=235) if has
            else np.full((P, P), 240, np.uint8))
    crop = np.clip(crop.astype(np.float32) * min(1.12, 225 / max(1., med)), 0, 255).astype(np.uint8)
    small = cv2.resize(im if has else np.full(hw, 240, np.uint8), (SM, SM), interpolation=cv2.INTER_AREA)
    for side, (R, X, head, col) in enumerate(((A, 12, "NOW", (90, 90, 90)), (B, W - 12 - P, right, (0, 110, 60)))):
        Y = 120
        d.rectangle((X, 70, X + P, 118), fill=col)
        text(d, (X + P / 2, 94), head, font(34), (255, 255, 255), anchor="mm")
        pn = Image.fromarray(crop).convert("RGB")
        e = ImageDraw.Draw(pn)
        trails = {}
        for j in range(int(g - .5 * fps), g + 1, max(1, int(fps / 47))):
            for i, x, y in R.get(j, []):
                trails.setdefault(i, []).append(((x - x0) * z, (y - y0) * z))
        for i, L in trails.items():
            for a, b in zip(L, L[1:]):
                e.line((*a, *b), fill=ink(i), width=3)
        L, seen = R.get(g, []), []
        for i, x, y in L:
            px, py = (x - x0) * z, (y - y0) * z
            if not has:
                e.ellipse((px - .25 * body * z, py - .25 * body * z, px + .25 * body * z, py + .25 * body * z), fill=(150, 150, 150))
            k2 = sum(np.hypot(px - a, py - b) < 12 for a, b in seen)
            seen.append((px, py))
            r = 7
            e.ellipse((px - r - 4 * k2, py - r - 4 * k2, px + r + 4 * k2, py + r + 4 * k2), fill=None if k2 else ink(i), outline=ink(i), width=3)
            up = -1 if py - .62 * body * z - 22 > 38 else 1
            tx = min(max(px + 52 * k2, 25), P - 25)
            if -10 < px < P + 10 and -10 < py < P + 10:
                e.text((tx, py + up * (.62 * body * z + 22)), str(i), font=font(60), fill=ink(i), anchor="mm", stroke_width=4,
                       stroke_fill=(255, 255, 255))
        cv.paste(pn, (X, Y))
        d.rectangle((X, Y, X + P, Y + P), outline=col, width=4)
        present = [q[0] for q in L]
        miss = [i for i in range(1, n_animals + 1) if i not in present]
        dbl = [(a[0], b[0]) for j, a in enumerate(L) for b in L[j + 1:] if np.hypot(a[1] - b[1], a[2] - b[2]) < 1]
        m = "; ".join([f"{a} and {b} on the same fly" for a, b in dbl] + ([f"no row for {', '.join(map(str, miss))}"] if miss else []))
        text(d, (X + P / 2, Y + P + 24), m or "every number has its own fly", font(28, bool(m)), RED if m else GREY, anchor="mm")
        yy = 150 + (SM + 50) * side
        xx = (W - SM) // 2
        sm = Image.fromarray(small).convert("RGB")
        e3 = ImageDraw.Draw(sm)
        q = SM / hw[0]
        e3.rectangle((x0 * q, y0 * q, (x0 + s) * q, (y0 + s) * q), outline=INK, width=2)
        for i, x, y in L:
            e3.ellipse((x * q - 7, y * q - 7, x * q + 7, y * q + 7), fill=ink(i), outline=(255, 255, 255))
            right_ = x * q < SM - 40
            e3.text((x * q + (11 if right_ else -11), y * q), str(i), font=font(30), fill=ink(i), anchor="lm" if right_ else "rm",
                    stroke_width=3, stroke_fill=(255, 255, 255))
        cv.paste(sm, (xx, yy))
        d.rectangle((xx, yy, xx + SM, yy + SM), outline=col, width=3)
        text(d, (W / 2, yy - 20), "whole arena, " + ("now" if side == 0 else "exchanged" if scene.get("kind") == "suspect"
                                                     else "after"), font(26), col, anchor="mm")
    text(d, (960, 1020), f"frame {g}", font(40), BLUE, anchor="rm")
    text(d, (985, 1020), f"{(g - f) / fps:+.3f} s", font(34), anchor="lm")
    text(d, (W / 2, 965), "HOLD" if sp <= 0 else "speed " + speed_text(sp), font(40), RED if sp <= 0 else (0, 110, 60) if sp < 1 else INK, anchor="mm")
    text(d, (30, 1058), ("held" if sp <= 0 else "slower than real time" if sp < .95 else "real time" if sp < 1.05 else "faster") +
         ("" if has else "   (positions only, no video left)"), font(28, False), anchor="lm")
    if sp == 0:
        m = ("last frame before the change" if g == f - 1 else "last numbered frame before the change") if g < f else (
            "first frame after the change" if g == f else "first numbered frame after the change")
    else:
        m = "before" if g < f else "after"
    text(d, (W - 30, 1058), m, font(28), RED if sp == 0 else GREY, anchor="rm")
    return np.asarray(cv)


def make(req, progress=lambda p: None):
    """Draw and encode the clip into req["out"]; {seconds, bytes, has_video}"""
    tmp = req["out"] + ".part.mp4"
    try:
        n = conflict_render.encode(frames(req, progress), tmp, threads=int(req.get("threads", 2)), faststart=True)
        os.replace(tmp, req["out"])
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)
    return {"seconds": round(n / FPS, 2), "bytes": os.path.getsize(req["out"]),
            "has_video": Frames(req.get("video_dirs") or [], req["chunksize"]).available(req["scene"]["frame"])}


def run_child(path, make_fn):
    """The child's protocol (also crop_clip.py): read the request, JSON lines {"progress"}, then {"result"} or {"error"}"""
    try:
        os.nice(19)
    except OSError:
        pass
    with open(path) as handle:
        req = json.load(handle)
    last = [-1.0]

    def progress(p):
        if p - last[0] >= .02 or p >= 1:
            last[0] = p
            print(json.dumps({"progress": round(p, 3)}), flush=True)
    try:
        print(json.dumps({"result": make_fn(req, progress)}), flush=True)
    except Exception as error:
        print(json.dumps({"error": str(error)}), flush=True)
        raise


def request_scene(req):
    """The scene as the renderer reads it: the item's render fields, rows files resolved"""
    r = dict(req["item"]["render"])
    r.setdefault("id", req["item"]["id"])
    r.setdefault("title", req["item"].get("title"))
    r.setdefault("experiment", req["item"]["experiment"])
    r.setdefault("frame", req["item"]["frame"])
    return r


def main(path):
    cv2.setNumThreads(2)

    def make_item(req, progress):
        scene = request_scene(req)
        base = req["set_dir"]
        return make({**req, "scene": scene, "before": os.path.join(base, scene["before"]),
                     "after": os.path.join(base, scene["after"]) if scene.get("after") else None}, progress)
    run_child(path, make_item)


if __name__ == "__main__":
    main(sys.argv[1])
