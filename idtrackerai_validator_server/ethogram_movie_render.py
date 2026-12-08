"""The movie of one fly over a stretch of its ethogram (ethogram_movie.py), drawn in the look of the review clips
(correction_clip.py): the fly's number and the speed always on screen, light background, DejaVu fonts.

Source: the fly's single-fly crop, flyhostel/single_animal/<local id>/<chunk>.mp4 (the video SLEAP's pose, and so the behaviour
classifier, was run on; also what the behavior_prediction pipeline's HLS movie is made of): grooming, feeding and proboscis /
leg movements are only readable there. The arena view shows the fly a few tens of pixels big.

Frame k of the video (FPS per second) shows movie time t = start + k * speed / FPS (s since the start of the fly's movie: frame
= first_frame + t * framerate), so the browser maps its video time v to t = start + v * speed: no card, no holds. Seconds of a
chunk without crop video are drawn grey with the reason, never skipped.

Each frame: the fly's number in its colour and the experiment (top left), "speed Nx" (top right), the crop scaled to CROP_PX,
the behaviour of that second (the ethogram's: the same per-second winner /api/ethogram/<fly>/track gives) in its colour with the
classifier's score, ZT, frame number, and a strip of the whole stretch's ethogram with the playhead.

Run as a child of the server (`python -m idtrackerai_validator_server.ethogram_movie_render request.json`, nice 19): JSON lines
{"progress": p}, then {"result": {...}} (correction_clip.run_child). Pure: numpy, OpenCV, PIL; reads only the crop videos.

request: fly, identity, experiment, start, end (movie s), speed, framerate, chunksize, first_frame (frame of movie time 0),
sources [[chunk, path or null, reason]], codes / scores (per movie second from second `code0`), behaviors, kind, zt0 (ZT s of
movie time 0 or null), out."""
import math
import os
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw

from idtrackerai_validator_server import conflict_render
from idtrackerai_validator_server.correction_clip import font, ink, run_child, speed_text, text

W, H, FPS = 720, 880, conflict_render.FPS
CROP_PX = 600
CROP_Y = 76
STRIP_X, STRIP_Y, STRIP_W, STRIP_H = 40, 800, W - 80, 30
BG, INK, GREY, RED, BLUE = (250, 249, 246), (20, 20, 20), (110, 110, 110), (170, 30, 0), (0, 80, 160)
# the Ethograms tab's colours (EthogramTrack.js BEHAVIOR_STYLE, Okabe-Ito)
BEHAVIOR_RGB = {"inactive": (0, 114, 178), "inactive+micromovement": (86, 180, 233), "feed": (0, 158, 115),
                "groom": (230, 159, 0), "walk": (213, 94, 0), "active": (213, 94, 0)}
NONE_RGB = (205, 205, 205)
SPEED_W = 200                 # room of "speed 128x" at the top right


def fit(d, s, f, width):
    """s, shortened with … to fit width"""
    if d.textlength(s, font=f) <= width:
        return s
    while s and d.textlength(s + "…", font=f) > width:
        s = s[:-1]
    return s + "…"


def clock(seconds):
    """'hh:mm:ss.s', hours past 24 kept (the Ethograms tab's formatClock)"""
    sign = "-" if seconds < 0 else ""
    seconds = abs(seconds)
    h, rest = divmod(seconds, 3600)
    m, s = divmod(rest, 60)
    return f"{sign}{int(h):02d}:{int(m):02d}:{s:04.1f}"


def n_frames(req):
    return max(1, int(math.ceil((req["end"] - req["start"]) * FPS / req["speed"] - 1e-9)))


def movie_time(req, k):
    return req["start"] + k * req["speed"] / FPS


def behavior_at(req, t):
    """(name or None, score %) of movie second floor(t)"""
    i = int(math.floor(t)) - req["code0"]
    if 0 <= i < len(req["codes"]) and req["codes"][i] >= 0:
        return req["behaviors"][req["codes"][i]], req["scores"][i]
    return None, None


class Crops:
    """Frames of the fly's crop videos by frame number, read forward (a seek only when going back or far ahead)"""

    def __init__(self, sources, chunksize):
        self.sources = {int(c): (p, why) for c, p, why in sources}
        self.cs = int(chunksize)
        self.cap = None            # [chunk, capture, next index]
        self.last = None           # (frame, image)

    def image(self, frame):
        """(image or None, why not)"""
        if self.last and self.last[0] == frame:
            return self.last[1], None
        chunk, i = divmod(int(frame), self.cs)
        path, why = self.sources.get(chunk, (None, f"chunk {chunk} not in the request"))
        if path is None:
            return None, why
        if self.cap is None or self.cap[0] != chunk:
            if self.cap:
                self.cap[1].release()
            self.cap = [chunk, cv2.VideoCapture(path), 0]
        cap = self.cap[1]
        if i < self.cap[2] or i - self.cap[2] > 3000:
            cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        else:
            for _ in range(i - self.cap[2]):
                cap.grab()
        ok, im = cap.read()
        self.cap[2] = i + 1
        if not ok:
            return None, f"frame {i} of chunk {chunk} could not be read"
        im = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
        self.last = (frame, im)
        return im, None


def strip(req):
    """RGB strip of the stretch's ethogram, one colour per pixel column"""
    out = np.zeros((STRIP_H, STRIP_W, 3), np.uint8)
    span = req["end"] - req["start"]
    for x in range(STRIP_W):
        name, _ = behavior_at(req, req["start"] + (x + .5) / STRIP_W * span)
        out[:, x] = BEHAVIOR_RGB.get(name, (140, 140, 140)) if name else NONE_RGB
    return out


def base(req):
    """The parts that never change: header, frame of the crop, the strip"""
    im = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(im)
    identity = int(req["identity"])
    name = f"Fly {identity}"
    f = font(40)
    w = d.textlength(name, font=f) + 28
    d.rounded_rectangle((20, 14, 20 + w, 62), 8, fill=ink(identity))
    text(d, (20 + w / 2, 38), name, f, (255, 255, 255), anchor="mm")
    room = W - 20 - SPEED_W - (36 + w) - 12          # the speed is drawn on every frame at the right
    text(d, (36 + w, 22), fit(d, req["experiment"], font(20, False), room), font(20, False), GREY)
    text(d, (36 + w, 46), fit(d, "single-fly crop" + ("" if req.get("kind") != "activity" else ", activity from the centroid"),
                              font(18, False), room), font(18, False), GREY)
    d.rectangle(((W - CROP_PX) / 2 - 3, CROP_Y - 3, (W + CROP_PX) / 2 + 2, CROP_Y + CROP_PX + 2), outline=(60, 60, 60), width=3)
    im.paste(Image.fromarray(strip(req)), (STRIP_X, STRIP_Y))
    d.rectangle((STRIP_X - 1, STRIP_Y - 1, STRIP_X + STRIP_W, STRIP_Y + STRIP_H), outline=(60, 60, 60), width=1)
    zt0 = req.get("zt0")
    for x, t, anchor in ((STRIP_X, req["start"], "la"), (STRIP_X + STRIP_W, req["end"], "ra")):
        text(d, (x, STRIP_Y + STRIP_H + 6), ("ZT " + clock(zt0 + t)[:-2]) if zt0 is not None else clock(t)[:-2], font(18, False),
             GREY, anchor=anchor)
    return im


def draw(req, k, crops, background):
    t = movie_time(req, k)
    frame = int(round(req["first_frame"] + t * req["framerate"]))
    im = background.copy()
    d = ImageDraw.Draw(im)
    sp = req["speed"]
    text(d, (W - 20, 38), "speed " + speed_text(sp), font(32), RED if sp > 1.05 else INK, anchor="rm")
    crop, why = crops.image(frame)
    x0 = (W - CROP_PX) // 2
    if crop is None:
        d.rectangle((x0, CROP_Y, x0 + CROP_PX - 1, CROP_Y + CROP_PX - 1), fill=(225, 225, 225))
        text(d, (W / 2, CROP_Y + CROP_PX / 2 - 20), "no video", font(40), GREY, anchor="mm")
        text(d, (W / 2, CROP_Y + CROP_PX / 2 + 24), why or "", font(20, False), GREY, anchor="mm")
    else:
        h, w = crop.shape[:2]
        z = CROP_PX / max(h, w)
        big = cv2.resize(crop, (max(1, round(w * z)), max(1, round(h * z))), interpolation=cv2.INTER_CUBIC)
        im.paste(Image.fromarray(big), (x0 + (CROP_PX - big.shape[1]) // 2, CROP_Y + (CROP_PX - big.shape[0]) // 2))
    name, score = behavior_at(req, t)
    y = CROP_Y + CROP_PX + 16
    label = name or "no behaviour"
    f = font(34)
    w = d.textlength(label, font=f) + 30
    d.rounded_rectangle((20, y, 20 + w, y + 50), 8, fill=BEHAVIOR_RGB.get(name, NONE_RGB) if name else NONE_RGB)
    text(d, (20 + w / 2, y + 25), label, f, (255, 255, 255) if name else INK, anchor="mm")
    if name and req.get("kind") != "activity" and score is not None:
        text(d, (32 + w, y + 25), f"score {score:.0f} %", font(22, False), GREY, anchor="lm")
    zt0 = req.get("zt0")
    text(d, (W - 20, y + 4), ("ZT " + clock(zt0 + t)) if zt0 is not None else clock(t), font(30), INK, anchor="ra")
    text(d, (W - 20, y + 42), f"frame {frame}", font(22, False), BLUE, anchor="ra")
    px = STRIP_X + (t - req["start"]) / (req["end"] - req["start"]) * STRIP_W
    d.line((px, STRIP_Y - 8, px, STRIP_Y + STRIP_H + 2), fill=INK, width=3)
    d.polygon(((px - 7, STRIP_Y - 14), (px + 7, STRIP_Y - 14), (px, STRIP_Y - 5)), fill=INK)
    return np.asarray(im)


def frames(req, progress=lambda p: None):
    crops = Crops(req["sources"], req["chunksize"])
    background = base(req)
    n = n_frames(req)
    for k in range(n):
        yield draw(req, k, crops, background), 1
        if k % 30 == 0:
            progress(k / n)
    progress(1.0)


def make(req, progress=lambda p: None):
    """Draw and encode into req["out"]; {frames, seconds, bytes}"""
    tmp = req["out"] + ".part.mp4"
    try:
        n = conflict_render.encode(frames(req, progress), tmp, threads=int(req.get("threads", 2)), faststart=True, size=(W, H))
        os.replace(tmp, req["out"])
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)
    return {"frames": n, "seconds": round(n / FPS, 3), "bytes": os.path.getsize(req["out"]), "fps": FPS,
            "width": W, "height": H}


def main(path):
    cv2.setNumThreads(1)
    run_child(path, make)


if __name__ == "__main__":
    main(sys.argv[1])
