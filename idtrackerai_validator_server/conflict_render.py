"""Draws the scenes of the Annotate tab's video of doubtful scenes (conflict_video.py), in the look of the check videos of
the 12X corrections (2026-12): dark, the scene's number in the corner, recording, ZT, speed and frame on top, the flies
concerned followed and labelled on leader lines in their colours, the whole arena small beside them, slow near the doubtful
moment and held just before and after it, in words below what is doubtful, a timeline with marks, a 2 s card before each scene.

What is drawn are the boxes of now: the saved ones with a solid line, the proposals (nobody saved the frame) dotted. When the
experiment has validated tables and their names differ from the boxes' for the flies concerned: tables left, boxes right.

`Scene.frames()` yields (image, video frames it is shown for); encode() writes them."""
import colorsys
import logging
import os
import subprocess

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.optimize import linear_sum_assignment

from idtrackerai_validator_server import lab_paths
from idtrackerai_validator_server import conflict_scenes as cs
from idtrackerai_validator_server.processes import Tail

logger = logging.getLogger(__name__)

W, H, FPS = 1920, 1080, cs.VIDEO_FPS
PANEL, GAP, TOP = 772, 8, 108
X0 = [GAP, GAP + PANEL + GAP]
WIDE = 2 * PANEL + GAP
ARENA_X = GAP + 2 * (PANEL + GAP) + 4
ARENA_W = W - ARENA_X - GAP
TEXT_W = 2 * PANEL - 10
CRF = 21

BG, FG, DIM, GRID = (18, 20, 24), (235, 235, 235), (165, 170, 178), (70, 75, 82)
RED, GRN, YEL, GREY = (255, 90, 80), (90, 215, 120), (255, 215, 70), (140, 140, 140)
COLOURS = {1: (230, 60, 60), 2: (70, 140, 255), 3: (60, 190, 75), 4: (255, 160, 30), 5: (190, 90, 230), 6: (70, 225, 225),
           7: (255, 225, 40), 8: (255, 110, 200), 9: (170, 255, 80), 10: (255, 255, 255), 11: (170, 115, 60), 12: (25, 45, 150)}


def colour(name):
    """The colour of a fly: the 12 of the check videos, others spread over the hues (the number is always written too)"""
    if not str(name).isdigit():
        return GREY
    k = int(name)
    if k not in COLOURS:
        rgb = colorsys.hsv_to_rgb((k * 0.381966) % 1, 0.55 if k % 2 else 0.8, 0.95 if k % 3 else 0.7)
        COLOURS[k] = tuple(int(255 * v) for v in rgb)
    return COLOURS[k]


_fonts = {}


def font(size, weight="Semibold"):
    """Open Sans of $VIDEO_FONTS as in the check videos, else matplotlib's DejaVu; "symbol": DejaVu, which has arrows"""
    key = (size, weight)
    if key not in _fonts:
        path = os.path.join(lab_paths.VIDEO_FONTS, f"OpenSans-{weight}.ttf")
        if weight == "symbol" or not os.path.exists(path):
            import matplotlib
            name = "DejaVuSans-Bold.ttf" if weight in ("Bold", "Semibold") else "DejaVuSans.ttf"
            path = os.path.join(matplotlib.get_data_path(), "fonts", "ttf", name)
            size = round(size * (1 if weight == "symbol" else 0.88))        # DejaVu is wider
        _fonts[key] = ImageFont.truetype(path, size)
    return _fonts[key]


def wrap(draw, text, fnt, width):
    lines = [""]
    for word in text.split(" "):
        if draw.textlength((lines[-1] + " " + word).strip(), font=fnt) <= width:
            lines[-1] = (lines[-1] + " " + word).strip()
        else:
            lines.append(word)
    return lines


def put_lines(draw, text, x, y, width, size, weight, fill, most, step):
    """The text in at most `most` lines (smaller when it needs more); the y below it"""
    while True:
        lines = wrap(draw, text, font(size, weight), width)
        if len(lines) <= most or size <= 17:
            break
        size -= 1
    if len(lines) > most:
        lines = lines[:most]
        lines[-1] += " …"
    for line in lines:
        draw.text((x, y), line, font=font(size, weight), fill=fill)
        y += step
    return y


def tag(draw, x, y, name, size, dim=False):
    text, fnt = str(name), font(size, "Bold")
    w, h, c = max(draw.textlength(text, font=fnt) + size * .5, size * 1.15), size * 1.2, colour(name)
    if dim:
        c = tuple(int(v * .72) for v in c)
    draw.rectangle((x - w / 2, y - h / 2, x + w / 2, y + h / 2), fill=c, outline=(0, 0, 0), width=2)
    ink = (0, 0, 0) if .3 * c[0] + .59 * c[1] + .11 * c[2] > 125 else (255, 255, 255)
    draw.text((x, y), text, font=fnt, fill=ink, anchor="mm")


def smooth(v, s):
    k = np.exp(-.5 * (np.arange(-3 * s, 3 * s + 1) / s) ** 2)
    return np.convolve(np.pad(v, 3 * s, mode="edge"), k / k.sum(), "valid")


class Fly:
    """One name in a frame: where it is, its box (None: a row of the tables) and whether somebody saved it"""
    __slots__ = ("name", "x", "y", "box", "saved")

    def __init__(self, name, x, y, box=None, saved=True):
        self.name, self.x, self.y, self.box, self.saved = str(name), float(x), float(y), box, saved


def other_names(left, right, name, tol):
    """The names the left side has on the fly called `name` on the right: one to one by place (at most tol px apart), and
    any other name on the same spot"""
    left, right = [f for f in left if f.name.isdigit()], [f for f in right if f.name.isdigit()]
    if not left or not right:
        return []
    d = np.hypot(*(np.array([[f.x, f.y] for f in left])[:, None] - np.array([[f.x, f.y] for f in right])[None]).transpose(2, 0, 1))
    cost = np.minimum(d, 2 * tol) + np.array([[0 if a.name == b.name else .4 for b in right] for a in left])
    match = {a: b for a, b in zip(*linear_sum_assignment(cost)) if d[a, b] <= tol}
    for a in range(len(left)):
        if a not in match and d[a].min() < tol / 5:
            match[a] = int(d[a].argmin())
    return sorted((left[a].name for a, b in match.items() if right[b].name == name), key=int)


class Scene:
    """One scene ready to be drawn. source (conflict_make.Source): now(frame, chunk) -> ([Fly], saved?, text), table(frame) ->
    [Fly] or None, image(frame), fps, body (px), size (w, h), names, zt(frame), first / last frame there is."""

    def __init__(self, source, scene, total, what, long):
        self.s, self.scene, self.total, self.what, self.long = source, scene, total, what, long
        self.flies = list(dict.fromkeys(scene["names"]))
        self.key_chunk = scene["frame"] // source.chunksize
        self.plan, self.held = cs.plan(scene["marks"], scene["frame"], source.fps, source.first, source.last)
        self.a, self.b = self.plan[0][0], self.plan[-1][0]
        self.k = source.body / 83          # the constants below were set at 333 px/cm
        self.near = round(25 * source.fps / 47)
        self.left_names = set(self.flies)
        self.compare = self._differ()
        self.mode = "tables and boxes" if self.compare else "boxes"

    def now(self, fn):
        return self.s.now(fn, self.key_chunk, self.scene["naming"])

    def table(self, fn):
        return self.s.table(fn) if self.scene["naming"] == "fly" else None

    def _close(self, fn):
        return min(abs(fn - m + .5) for m in self.scene["marks"]) < self.near

    def _differ(self):
        """Do the tables name a fly concerned otherwise than the boxes do, near the doubtful moments? (also collects the
        names the tables have on them)"""
        if self.scene["naming"] != "fly" or not self.flies:
            return False
        differ = False
        for fn, _ in self.plan:
            if not self._close(fn):
                continue
            left, right = self.table(fn), self.now(fn)[0]
            for name in self.flies:
                names = other_names(left, right, name, 30 * self.k)
                self.left_names |= set(names)
                differ |= bool(names) and names != [name]
        return differ

    # ---- camera

    def camera(self):
        """(centre x, centre y, height) per frame of the plan: the flies concerned, smoothed, closer near the marks"""
        n, (w, h) = len(self.plan), self.s.size
        k = self.k
        aspect = 1 if self.compare else WIDE / PANEL
        at = np.full((n, max(1, len(self.flies)), 2), np.nan)
        for q, (fn, _) in enumerate(self.plan):
            here = {f.name: f for f in self.now(fn)[0]}
            for i, name in enumerate(self.flies):
                if name in here:
                    at[q, i] = here[name].x, here[name].y
            if np.isnan(at[q]).any() and self.scene["naming"] == "fly":
                rows = {f.name: f for f in self.table(fn)}
                for i, name in enumerate(self.flies):
                    if np.isnan(at[q, i, 0]) and name in rows:
                        at[q, i] = rows[name].x, rows[name].y
        for i in range(at.shape[1]):
            good = np.flatnonzero(~np.isnan(at[:, i, 0]))
            for m in (0, 1):
                at[:, i, m] = np.interp(np.arange(n), good, at[good, i, m]) if len(good) else np.nan
        at = at[:, ~np.isnan(at[0, :, 0])]
        most = min(h, w / aspect)
        if not at.shape[1]:                # no fly to follow: the whole arena
            return np.full(n, w / 2), np.full(n, h / 2), np.full(n, float(most))
        lo, hi = at.min(1), at.max(1)
        spread = np.maximum((hi - lo)[:, 0] / aspect, (hi - lo)[:, 1])
        least = (460 if self.compare else 400) * k
        tall = np.clip(spread + 300 * k, least, most)
        near = np.array([min(abs(fn - m) for m in self.scene["marks"]) for fn, _ in self.plan]) < 0.6 * self.near
        tall = np.maximum(smooth(tall, 15), np.where(near, np.minimum(spread + 200 * k, most), 0))
        tall = np.minimum(smooth(tall, 8), most)
        centre = (lo + hi) / 2
        cx, cy = smooth(centre[:, 0], 12), smooth(centre[:, 1], 12)
        half_w = tall * aspect / 2
        cx = np.clip(cx, np.minimum(half_w, w / 2), np.maximum(w - half_w, w / 2))
        cy = np.clip(cy, np.minimum(tall / 2, h / 2), np.maximum(h - tall / 2, h / 2))
        return cx, cy, tall

    # ---- drawing

    def panel(self, image, flies, trail, cx, cy, tall, width, concerned, reference=None):
        z = PANEL / tall
        x0, y0 = cx - width / z / 2, cy - tall / 2
        crop = cv2.warpAffine(image, np.float32([[z, 0, -x0 * z], [0, z, -y0 * z]]), (width, PANEL),
                              flags=cv2.INTER_LINEAR if z > .7 else cv2.INTER_AREA, borderValue=0)
        out = Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_GRAY2RGB))
        d = ImageDraw.Draw(out)
        k = self.k

        def to(x, y):
            return (x - x0) * z, (y - y0) * z
        for name in {f.name for f in flies if f.name in concerned}:
            points = [to(f.x, f.y) for frame in trail for f in frame if f.name == name]
            if len(points) > 1:
                d.line(points, fill=colour(name), width=1)
                for u, v in points[:-1]:
                    d.ellipse((u - 3, v - 3, u + 3, v + 3), fill=colour(name))
        spots = []                         # names on one spot are written side by side
        for f in flies:
            for spot in spots:
                if np.hypot(spot[0] - f.x, spot[1] - f.y) < 6 * k:
                    spot[2].append(f)
                    break
            else:
                spots.append([f.x, f.y, [f]])
        points = np.array([[s[0], s[1]] for s in spots]) if spots else np.zeros((0, 2))
        shown = [(i, *to(x, y), here) for i, (x, y, here) in enumerate(spots)]
        shown = [s for s in shown if -20 < s[1] < width + 20 and -20 < s[2] < PANEL + 20]
        shown.sort(key=lambda s: any(f.name in concerned for f in s[3]))        # the flies concerned on top
        for i, u, v, here in shown:
            for f in here:
                if f.box is not None:
                    self.outline(d, to(*f.box[:2]), to(*f.box[2:]), colour(f.name), f.name in concerned, f.saved)
        for i, u, v, here in shown:
            big = any(f.name in concerned for f in here)
            size = 34 if big else 22
            away = np.array([0., -1.])
            if len(points) > 1:
                delta = points - points[i]
                r = np.hypot(*delta.T)
                r[i] = 1e9
                j = r.argmin()
                if 0 < r[j] < 160 * k:
                    away = -delta[j] / r[j]
            reach = (62 if big else 40) * max(1, z * k * .75)
            ex, ey = min(max(u + away[0] * reach, 34), width - 34), min(max(v + away[1] * reach, 28), PANEL - 28)
            c = colour(here[0].name)
            d.line([(u, v), (ex, ey)], fill=c, width=3 if big else 2)
            d.ellipse((u - 5, v - 5, u + 5, v + 5), fill=c, outline=(0, 0, 0))
            widths = [max(size * 1.3, size * .7 * len(f.name or "?")) for f in here]
            x = ex - sum(widths) / 2
            for f, w in zip(here, widths):
                tag(d, x + w / 2, ey, f.name or "?", size, not big)
                x += w
        if reference:                       # left: flies of the right side that have no name here
            for name in self.flies:
                f = next((f for f in reference if f.name == name), None)
                if f is not None and not other_names(flies, reference, name, 30 * k):
                    u, v = to(f.x, f.y)
                    d.ellipse((u - 34, v - 34, u + 34, v + 34), outline=RED, width=3)
                    d.text((u, v + (52 if v < PANEL / 2 else -52)), "no name", font=font(24, "Bold"), fill=RED, anchor="mm",
                           stroke_width=3, stroke_fill=(0, 0, 0))
        return out

    @staticmethod
    def outline(d, p, q, c, big, saved):
        (x0, y0), (x1, y1) = p, q
        if saved:
            d.rectangle((x0, y0, x1, y1), outline=c, width=4 if big else 2)
            return
        for (ax, ay), (bx, by) in (((x0, y0), (x1, y0)), ((x0, y1), (x1, y1)), ((x0, y0), (x0, y1)), ((x1, y0), (x1, y1))):
            n = max(2, int(max(abs(bx - ax), abs(by - ay)) / 14))
            for t in np.arange(n) / n:
                d.line([(ax + (bx - ax) * t, ay + (by - ay) * t), (ax + (bx - ax) * (t + .45 / n), ay + (by - ay) * (t + .45 / n))],
                       fill=c, width=3 if big else 2)

    def arena(self, small, scale, flies, box, concerned):
        out = Image.fromarray(cv2.cvtColor(small, cv2.COLOR_GRAY2RGB))
        d = ImageDraw.Draw(out)
        h, w = small.shape
        for f in sorted(flies, key=lambda f: f.name in concerned):
            if f.name.isdigit():
                big = f.name in concerned
                tag(d, min(max(f.x * scale, 12), w - 12), min(max(f.y * scale - (14 if big else 10), 10), h - 10), f.name,
                    20 if big else 13, not big)
        d.rectangle([v * scale for v in box], outline=YEL, width=2)
        return out

    def speed(self, repeats, step):
        real = FPS / (repeats * self.s.fps) * step
        if real >= .95:
            return "real speed"
        return f"{real:.2f} x real speed" if real > .4 else f"1/{round(1 / real)} speed"

    def called(self):
        """The flies' names and, when they differ, what the Annotate tab calls them in this chunk"""
        names = cs.and_list(self.flies) if self.flies else "no particular one"
        labels = [self.s.label_of(self.key_chunk, n) for n in self.flies] if self.scene["naming"] == "fly" else []
        if labels and all(labels) and labels != self.flies:
            return f"{names}   (the Annotate tab calls {'them' if len(labels) > 1 else 'it'} {cs.and_list(labels)} in this chunk)"
        return names + ("   (the Annotate tab's labels of this chunk)" if self.flies and self.scene["naming"] == "label" else "")

    def card(self):
        im = Image.new("RGB", (W, H), BG)
        d = ImageDraw.Draw(im)
        n = str(self.scene["n"])
        d.text((110, 60), n, font=font(150, "Bold"), fill=YEL)
        x = 140 + d.textlength(n, font=font(150, "Bold"))
        d.text((x, 95), self.s.name, font=font(62, "Bold"), fill=FG)
        d.text((x, 172), f"{self.s.flat}   (place {n} of {self.total}, the worst first)", font=font(28, "Regular"), fill=DIM)
        frame, last = self.scene["frame"], max(self.scene["marks"])
        when = f"{frame}" + (f" to {last}" if last > frame + 1 else "") + (f"   ({self.s.zt_text(frame)})" if self.s.zt_text(frame) else "")
        shown = ("Left the validated tables, right the boxes of now, because they give these flies different names."
                 if self.compare else "The boxes of now in the Annotate tab"
                 + (" (the validated tables give these flies the same names here)." if self.scene["naming"] == "fly" and self.flies else "."))
        rows = [("Frame", when), ("Flies", self.called()), ("Doubtful", self.what),
                ("How long", self.long), ("How likely", cs.how_likely(self.scene["p"])[0].upper() + cs.how_likely(self.scene["p"])[1:] + "."),
                ("Shown", shown + " Solid boxes: saved by somebody. Dotted boxes: the tab's proposal, nobody saved that frame.")]
        if self.scene["more"]:
            rows.insert(5, ("Also", "Frame " + cs.and_list(self.scene["more"][:6]) + " close by, not shown here."))
        size, step = 38, 52
        while size > 24 and 270 + sum(22 + step * len(wrap(d, t, font(size), W - 440)) for _, t in rows) > H - 10:
            size, step = size - 2, step - 3
        y = 270
        for key, text in rows:
            d.text((110, y), key, font=font(min(34, size), "Regular"), fill=DIM)
            for line in wrap(d, text, font(size), W - 440):
                d.text((330, y - 4), line, font=font(size), fill=FG)
                y += step
            y += 22
        return np.asarray(im)

    def frames(self):
        """(RGB image, video frames) of the card and every recording frame; self.moment: seconds in the scene at which the
        doubtful moment is shown; frames that cannot be read are left out"""
        yield self.card(), round(cs.CARD_S * FPS)
        cx, cy, tall = self.camera()
        w, h = self.s.size
        scale = ARENA_W / max(w, h)
        count, self.moment = round(cs.CARD_S * FPS), None
        concerned, width = set(self.flies), PANEL if self.compare else WIDE
        trails = ([], [])
        steps = np.diff([fn for fn, _ in self.plan], append=self.b + 1)
        for q, (fn, repeats) in enumerate(self.plan):
            try:
                image = self.s.image(fn)
            except Exception as error:
                logger.warning("No frame %d: %s", fn, error)
                continue
            right, saved, title = self.now(fn)
            left = self.table(fn) if self.compare else None
            for trail, flies in zip(trails, (left, right)):
                if flies is not None:
                    trail.append(flies)
                    del trail[:-11]
            cv = Image.new("RGB", (W, H), BG)
            d = ImageDraw.Draw(cv)
            view = (cx[q] - width / PANEL * tall[q] / 2, cy[q] - tall[q] / 2, cx[q] + width / PANEL * tall[q] / 2, cy[q] + tall[q] / 2)
            view = (max(0, view[0]), max(0, view[1]), min(w - 1, view[2]), min(h - 1, view[3]))
            small = cv2.resize(image, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
            title = f"BOXES OF NOW: {title}"
            tone = GRN if saved else YEL
            if self.compare:
                cv.paste(self.panel(image, left, trails[0], cx[q], cy[q], tall[q], PANEL, self.left_names, right), (X0[0], TOP))
                cv.paste(self.panel(image, right, trails[1], cx[q], cy[q], tall[q], PANEL, concerned), (X0[1], TOP))
                d.text((X0[0] + PANEL / 2, TOP - 22), "VALIDATED TABLES", font=font(28, "Bold"), fill=RED, anchor="mm")
                d.text((X0[1] + PANEL / 2, TOP - 22), title, font=font(28, "Bold"), fill=tone, anchor="mm")
                below = TOP + small.shape[0] + 34
                cv.paste(self.arena(small, scale, left, view, self.left_names), (ARENA_X, TOP))
                cv.paste(self.arena(small, scale, right, view, concerned), (ARENA_X, below))
                d.text((ARENA_X + ARENA_W / 2, TOP - 20), "whole arena, TABLES", font=font(22), fill=RED, anchor="mm")
                d.text((ARENA_X + ARENA_W / 2, below - 17), "whole arena, BOXES", font=font(22), fill=tone, anchor="mm")
            else:
                cv.paste(self.panel(image, right, trails[1], cx[q], cy[q], tall[q], WIDE, concerned), (X0[0], TOP))
                d.text((X0[0] + WIDE / 2, TOP - 22), title, font=font(28, "Bold"), fill=tone, anchor="mm")
                cv.paste(self.arena(small, scale, right, view, concerned), (ARENA_X, TOP))
                d.text((ARENA_X + ARENA_W / 2, TOP - 20), "whole arena", font=font(22), fill=FG, anchor="mm")
                self.legend(d, TOP + small.shape[0] + 40)
            self.header(d, fn, repeats, steps[q])
            y = self.names_row(d, left, right)
            y = put_lines(d, self.what, 12, y, TEXT_W, 25, "Semibold", FG, 2, 32)
            put_lines(d, self.long, 12, y, TEXT_W, 23, "Regular", DIM, 2, 29)
            self.timeline(d, fn)
            shown = repeats
            if fn in self.held:
                self.hold(d, "HOLD: last frame before the doubtful moment" if fn == self.held[0]
                          else "HOLD: first frame after the doubtful moment")
                shown = round(cs.HOLD_S * FPS)
                if fn == self.held[1]:
                    self.moment = count / FPS
            count += shown
            yield np.asarray(cv), shown

    def header(self, d, fn, repeats, step):
        d.text((10, 2), str(self.scene["n"]), font=font(40, "Bold"), fill=YEL)
        d.text((90, 8), self.s.name, font=font(32, "Bold"), fill=FG)
        x = 90 + d.textlength(self.s.name, font=font(32, "Bold")) + 40
        zt = self.s.zt_text(fn, 4)
        d.text((x, 8), zt, font=font(28, "Regular"), fill=DIM)
        d.text((x + 250, 8), self.speed(repeats, step), font=font(28, "Regular"), fill=DIM)
        d.text((1180, 0), f"frame {fn}", font=font(42, "Bold"), fill=FG)

    def legend(self, d, y):
        self.outline(d, (ARENA_X + 6, y), (ARENA_X + 56, y + 34), FG, False, True)
        d.text((ARENA_X + 74, y + 2), "saved by somebody", font=font(22, "Regular"), fill=FG)
        self.outline(d, (ARENA_X + 6, y + 54), (ARENA_X + 56, y + 88), FG, False, False)
        d.text((ARENA_X + 74, y + 56), "proposal, not saved", font=font(22, "Regular"), fill=FG)
        d.rectangle((ARENA_X + 6, y + 108, ARENA_X + 56, y + 142), outline=YEL, width=2)
        d.text((ARENA_X + 74, y + 110), "part shown large", font=font(22, "Regular"), fill=FG)

    def names_row(self, d, left, right):
        """Below the panels: with two panels what each side calls the same flies, else the flies concerned; the y below"""
        y, x = TOP + PANEL + 12, 12
        here = {f.name for f in right}
        if not self.flies:
            return y
        if not self.compare:
            d.text((x, y + 14), "Flies concerned:", font=font(22, "symbol"), fill=DIM)
            x += 235
            for name in self.flies:
                tag(d, x, y + 28, name, 30, name not in here)
                if name not in here:
                    d.text((x, y + 56), "no box", font=font(15), fill=RED, anchor="mm")
                x += 70
            called = self.called()[len(cs.and_list(self.flies)):].strip(" ()")
            d.text((x + 10, y + 14), called, font=font(22, "Regular"), fill=DIM)
            return y + 70
        d.text((x, y + 14), "Same fly, tables → boxes now:", font=font(22, "symbol"), fill=DIM)
        x += 385
        for name in self.flies:
            names = other_names(left, right, name, 30 * self.k) if name in here else []
            cell = 150 + 46 * max(1, len(names))
            wrong = name in here and names != [name]
            d.rectangle((x - 4, y + 2, x + cell, y + 60), outline=RED if wrong else GRID, width=2)
            u = x + 34
            if name not in here:
                d.text((u, y + 31), "-", font=font(28), fill=DIM, anchor="mm")
                u += 44
            elif not names:
                d.text((u, y + 31), "none", font=font(24), fill=RED, anchor="mm")
                u += 50
            for other in names:
                tag(d, u, y + 31, other, 30)
                u += 46
            d.text((u + 2, y + 31), "→", font=font(30, "symbol"), fill=DIM, anchor="mm")
            u += 46
            if name in here:
                tag(d, u, y + 31, name, 30)
            else:
                d.text((u, y + 31), "none", font=font(24), fill=DIM, anchor="mm")
            x += cell + 14
        return y + 70

    def timeline(self, d, fn):
        y, right = H - 12, ARENA_X - 12

        def at(frame):
            return 12 + (right - 12) * (frame - self.a) / max(1, self.b - self.a)
        d.line((12, y, right, y), fill=GRID, width=6)
        d.line((12, y, at(fn), y), fill=DIM, width=6)
        for m in self.scene["marks"]:
            d.line((at(m), y - 9, at(m), y + 9), fill=YEL, width=4)

    def hold(self, d, text):
        w, x = d.textlength(text, font=font(34, "Bold")) + 40, X0[0] + WIDE / 2
        d.rectangle((x - w / 2, TOP + PANEL - 58, x + w / 2, TOP + PANEL - 6), fill=YEL)
        d.text((x, TOP + PANEL - 32), text, font=font(34, "Bold"), fill=(0, 0, 0), anchor="mm")


def encode(frames, path, threads=1, faststart=False, size=(W, H)):
    """Write (RGB image, repeats) frames as H.264 that every browser plays; returns the video frames written. faststart: the
    index first, so a browser starts playing before the whole file is there. size: (width, height) of the images"""
    cmd = [lab_paths.FFMPEG, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{size[0]}x{size[1]}", "-r", str(FPS),
           "-i", "-", "-c:v", "libx264", "-preset", "medium", "-crf", str(CRF), "-pix_fmt", "yuv420p", "-g", "60",
           "-threads", str(threads), "-video_track_timescale", "30000", *(["-movflags", "+faststart"] if faststart else []), path]
    process = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    errors, n = Tail(process.stderr), 0
    try:
        for image, repeats in frames:
            data = image.tobytes()
            for _ in range(repeats):
                process.stdin.write(data)
            n += repeats
        process.stdin.close()
        if process.wait() != 0:
            raise RuntimeError(f"ffmpeg failed: {errors.text()}")
    except BrokenPipeError:
        process.wait()
        raise RuntimeError(f"ffmpeg failed: {errors.text()}")
    except BaseException:
        process.kill()
        process.wait()
        raise
    return n


def join(parts, path):
    """The scenes' videos one after another, not encoded again"""
    listing = path + ".txt"
    with open(listing, "w") as handle:
        for part in parts:
            handle.write("file '" + os.path.abspath(part).replace("'", "'\\''") + "'\n")
    try:
        done = subprocess.run([lab_paths.FFMPEG, "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", listing, "-c", "copy",
                               "-movflags", "+faststart", path], capture_output=True, stdin=subprocess.DEVNULL)
        if done.returncode != 0:
            raise RuntimeError(f"ffmpeg failed: {done.stderr.decode(errors='replace').strip()[-400:]}")
    finally:
        os.unlink(listing)
