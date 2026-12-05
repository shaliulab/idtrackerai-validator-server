"""The clip of one redone single-fly crop (review_sets.py, renderer "crop_clip"), in the look of the owner's check videos of the
55 redone 12X clips (item 35, 2026-12-04, check_video/scripts/clipvid.py): a 2 s card, then the whole chunk ~43 times faster
far from the changes. Around each change the fly of the clip and the flies of the change (the one the old crop is centred on,
and those within NEAR_BL body lengths of it at the change) are followed slowly: from LEAD_S before they first come within
NEAR_BL = 3 body lengths of each other (correction_clip.approach: 7.5 mm, 250 px at 333 px/cm) until they part, at half real
time with every frame on screen, 8 times slower around the change, holds just before and just after it, ramps of 1x 2x 4x 8x
to and from the fast forward; the speed is written on every frame. Left the crop the predictions were made from ("CLIP USED
NOW", as it is in the experiment folder) and the new crop (the staging folder), right the arena twice their size, zoomed on
the flies concerned (followed smoothly), with the whole arena as an inset in the corner that hides none of them, and the
identities of today's validated tables (ROI_0_VAL + IDENTITY_VAL, read only); a timeline of the chunk at the bottom, the parts
played slowly marked green.

Per frame the state of the old crop (as clips.py): 0 the same as the new one (<= 3 px), 1 centred on another fly, 2 the right fly
off centre, 3 no picture although the fly is there, 4 a picture the table does not have.

Run as a child of the server, as correction_clip.py: `python -m idtrackerai_validator_server.crop_clip request.json`, JSON lines
{"progress"} then {"result"}. request: item (render: experiment, chunk, local, fly_before, fly_now, n, total, name, zt_start,
old_root, new_root), videos (the $FLYHOSTEL_VIDEOS of the experiment), chunksize, framerate, out."""
import json
import os
import sqlite3
import sys
from contextlib import closing

import cv2
import numpy as np
from PIL import Image, ImageDraw

from idtrackerai_validator_server import conflict_render as cr
from idtrackerai_validator_server import correction_clip as cc
from idtrackerai_validator_server.experiments import to_relpath

W, H, FPS = cr.W, cr.H, cr.FPS
CP, XL, YC = 484, [10, 508], 110         # the two crops, side by side on the left
ZP = 900                                 # the arena zoom on the right, twice their size, with the whole arena as an inset
XZ = W - 10 - ZP
INSET = 250
CORNERS = [(6, 6), (ZP - 6 - INSET, 6), (6, ZP - 6 - INSET), (ZP - 6 - INSET, ZP - 6 - INSET)]
ZOOM_MIN_BL = 9                          # the zoom shows at least this many body lengths
ORG = (255, 165, 60)
BG, FG, DIM, RED, GRN, YEL = cr.BG, cr.FG, cr.DIM, cr.RED, cr.GRN, cr.YEL
BASE_S = 7.0             # far from any approach the whole chunk takes this many seconds of video (~43x at 47 fps)
CROP = 200               # px of the crops
GAP = 40                 # changes closer than this many frames are one


def F(size, weight=1):
    return cr.font(size, ("Regular", "Semibold", "Bold")[weight])


def pl(n, w):
    return f"{n:,} {w}" + ("" if n == 1 else "s")


def runs(m):
    m = np.r_[False, m, False]
    e = np.flatnonzero(m[1:] != m[:-1])
    return list(zip(e[::2], e[1::2] - 1))


def crop_paths(root, flat, local, chunk):
    folder = os.path.join(root, "flyhostel", "single_animal", f"{local:03d}")
    return os.path.join(folder, f"{chunk:06d}.mp4"), os.path.join(folder, f"{chunk:06d}.csv")


def positions(csv_path, chunk, cs):
    import pandas as pd
    d = pd.read_csv(csv_path)
    out = np.full((cs, 2), np.nan)
    k = d.frame_number.values - chunk * cs
    ok = (k >= 0) & (k < cs)
    out[k[ok]] = d[["x", "y"]].values[ok]
    return out


def table(db, chunk, cs, n_animals):
    """Today's validated positions of the chunk: frames x flies x 2 (NaN: no row)"""
    out = np.full((cs, n_animals, 2), np.nan)
    a, b = chunk * cs, (chunk + 1) * cs
    with closing(sqlite3.connect(f"file:{db}?mode=ro", uri=True, timeout=30)) as con:
        r = np.array(con.execute("SELECT frame_number, in_frame_index, x, y FROM ROI_0_VAL WHERE frame_number >= ? AND frame_number < ?",
                                 (a, b)).fetchall(), float).reshape(-1, 4)
        i = np.array(con.execute("SELECT frame_number, in_frame_index, identity FROM IDENTITY_VAL WHERE frame_number >= ? AND frame_number < ?",
                                 (a, b)).fetchall(), float).reshape(-1, 3)
    if not len(i) or not len(r):
        return out
    K = (i[:, 0] - a) * 1000 + i[:, 1]
    o = np.argsort(K)
    k = (r[:, 0] - a) * 1000 + r[:, 1]
    j = o[np.searchsorted(K[o], k).clip(0, len(K) - 1)]
    ok = K[j] == k
    ident = i[j, 2].astype(int)
    ok &= (ident > 0) & (ident <= n_animals)
    out[(r[ok, 0] - a).astype(int), ident[ok] - 1] = r[ok, 2:]
    return out


def pixels_per_cm(db):
    """METADATA pixels_per_cm of the database (333 when missing)"""
    try:
        with closing(sqlite3.connect(f"file:{db}?mode=ro", uri=True, timeout=30)) as con:
            row = con.execute("SELECT value FROM METADATA WHERE field = 'pixels_per_cm'").fetchone()
        return float(row[0]) if row and row[0] else 333.
    except (sqlite3.Error, ValueError):
        return 333.


def who(p, T):
    """Nearest fly of the table to each crop centre (0: none) and its distance"""
    D = np.hypot(*np.moveaxis(T - p[:, None], 2, 0))
    D[np.isnan(D)] = 1e9
    k = D.argmin(1)
    m = D[np.arange(len(D)), k]
    return np.where(np.isnan(p[:, 0]) | (m > 1e8), 0, k + 1), m


def state(po, pn, T, now):
    wn, _ = who(pn, T)
    wo, mo = who(po, T)
    d = np.hypot(*(po - pn).T)
    dk = np.hypot(*(po - T[:, now - 1]).T)
    miss = np.isnan(po[:, 0]) & ~np.isnan(pn[:, 0])
    gone = np.isnan(pn[:, 0]) & ~np.isnan(po[:, 0])
    with np.errstate(invalid="ignore"):
        off = d > 3
        other = off & (wo != now) & (wo > 0) & ((mo + 3 < dk) | np.isnan(dk))
    same = off & ~other
    st = np.zeros(len(po), int)
    st[same], st[other], st[miss], st[gone] = 2, 1, 3, 4
    return st, wo, wn, d


def describe(st, wo, d, chunk, cs, fps, now):
    c0 = chunk * cs
    n1, n2, n3, n4 = [int((st == k).sum()) for k in (1, 2, 3, 4)]
    out = []
    if n1:
        r = runs(st == 1)
        fl = sorted(set(int(v) for v in wo[st == 1]))
        dd = d[st == 1]
        med, mx = np.nanmedian(dd), np.nanmax(dd)
        sp = (f"frames {c0 + r[0][0]}-{c0 + r[-1][1]}" if r[0][0] != r[-1][1] else f"frame {c0 + r[0][0]}") + (
            f" ({pl(len(r), 'piece')})" if len(r) > 1 else "")
        out.append(f"In {pl(n1, 'frame')} ({n1 / fps:.1f} s, {sp}) the old clip is centred on fly {' and '.join(map(str, fl))} instead of "
                   f"fly {now}, " + (f"usually {med:.0f} px away, at most {mx:.0f} px." if len(dd) > 1 else f"{med:.0f} px away."))
    if n2:
        r = runs(st == 2)
        out.append(f"In {pl(n2, 'frame')} (from {c0 + r[0][0]}) it shows the right fly but off centre, by at most {np.nanmax(d[st == 2]):.0f} px.")
    if n3:
        out.append(f"In {pl(n3, 'frame')} (from {c0 + runs(st == 3)[0][0]}) it has no picture although the fly is there.")
    if n4:
        out.append(f"In {pl(n4, 'frame')} (from {c0 + runs(st == 4)[0][0]}) it has a picture that today's table does not have.")
    bad = n1 + n2 + n3 + n4
    return " ".join(out) or "The old clip and the new one are the same.", bad, (n1, n2, n3, n4)


def groups(st, cs):
    e = [a for a in range(1, cs) if (st[a] != 0) != (st[a - 1] != 0)]
    g = []
    for a in e:
        if g and a - g[-1][1] <= GAP:
            g[-1][1] = a
        else:
            g.append([a, a])
    return g


def involved(st, wo, T, now, a, near):
    """The other flies of the change at frame a: those the old crop is centred on in the run of wrong frames it starts or ends,
    and those within `near` of fly `now` around it"""
    cs = len(st)
    out = set()
    for k in (a, a - 1):
        if 0 <= k < cs and st[k] == 1:
            lo_, hi_ = k, k
            while lo_ > 0 and st[lo_ - 1] == 1:
                lo_ -= 1
            while hi_ < cs - 1 and st[hi_ + 1] == 1:
                hi_ += 1
            out |= {int(v) for v in wo[lo_:hi_ + 1] if 0 < v != now}
    for k in range(max(0, a - 3), min(cs, a + 4)):
        with np.errstate(invalid="ignore"):
            d = np.hypot(*(T[k] - T[k, now - 1]).T)
        out |= {m + 1 for m in np.flatnonzero(d <= near) if m + 1 != now}
    return sorted(out)


def plan(st, wo, T, now, fps, body):
    """[(frame in the chunk, speed)] per video frame, the changes [[a, b]] and the approaches [(first, last, other flies)]:
    the whole chunk in about BASE_S seconds, slowly (cc.SLOW, every frame) from LEAD_S before fly `now` and the flies of each
    change first come within NEAR_BL body lengths until they part, 8 times slower at the change, holds just before and after"""
    cs = len(st)
    G = groups(st, cs)
    near = cc.NEAR_BL * body
    win = []
    for a, b in G:
        others = involved(st, wo, T, now, a, near)
        dist = np.full(cs, np.nan)
        if others:
            with np.errstate(invalid="ignore"):
                dist = np.nanmin(np.stack([np.hypot(*(T[:, o - 1] - T[:, now - 1]).T) for o in others]), 0)
        u, _ = cc.approach(dist, a, near, fps)
        _, v = cc.approach(dist, b, near, fps)
        win.append((u, v, others))
    merged = []
    for u, v, o in sorted(win):
        if merged and u <= merged[-1][1] + 1:
            merged[-1] = (merged[-1][0], max(v, merged[-1][1]), sorted(set(merged[-1][2]) | set(o)))
        else:
            merged.append((u, v, o))
    fast = cs / fps / BASE_S
    seq = cc.sequence(cc.speeds(cs, [(u, v) for u, v, _ in merged], [a for a, _ in G], fps, fast), fps)
    hold = int(.8 * FPS)
    out, held = [], set()
    for q, sp in seq:
        for a, _ in G:
            if q >= a and a not in held:            # the first frame after the change: hold the last before it, then this one
                held.add(a)
                out += [(max(0, a - 1), 0.)] * hold + [(a, 0.)] * hold
        out.append((q, sp))
    return out, G, merged


def read_frames(path, wanted, size=None):
    """{frame index: grey image} of the frames wanted, read forward"""
    cap, out, i, last = cv2.VideoCapture(path), {}, 0, max(wanted) if wanted else -1
    try:
        while i <= last:
            if i in wanted:
                ok, g = cap.read()
                if not ok:
                    break
                g = g[..., 0] if g.ndim == 3 else g
                out[i] = cv2.resize(g, size, interpolation=cv2.INTER_AREA) if size else g
            elif not cap.grab():
                break
            i += 1
    finally:
        cap.release()
    return out


def put_rows(d, y, rows, size=36):
    for k, t, c in rows:
        d.text((110, y), k, font=F(32, 0), fill=DIM)
        for line in cr.wrap(d, t, F(size), W - 360 - 110):
            d.text((360, y - 3), line, font=F(size), fill=c)
            y += size + 13
        y += 20


def card(it, desc, bad, cs):
    im = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(im)
    n = str(it.get("n", ""))
    d.text((110, 50), n, font=F(140, 2), fill=YEL)
    w = d.textlength(n, font=F(140, 2))
    d.text((140 + w, 80), it.get("name") or it["experiment"], font=F(60, 2), fill=FG)
    d.text((140 + w, 155), f"{it['experiment']}" + (f"   (clip {n} of {it['total']})" if it.get("total") else ""), font=F(28, 0), fill=DIM)
    before, now = it["fly_before"], it["fly_now"]
    zt = it.get("zt_start")
    put_rows(d, 255, [
        ("Clip", f"chunk {it['chunk']}" + (f" (ZT {zt:.2f})" if zt is not None else "") + f", local number {it['local']}", FG),
        ("Fly", (f"fly {before} before the corrections, fly {now} now: the whole clip now belongs to another fly" if before != now
                 else f"fly {now}, before and now"), FG),
        ("Wrong", desc, FG), ("How many", f"{bad:,} of the {cs:,} frames ({100 * bad / cs:.2f} %)", FG),
        ("Redo", ("needed: the old clip shows the wrong picture for a long time" if bad > 1000 else f"useful: {bad} wrong frames" if bad > 30
                  else f"hardly matters by itself: {bad / it['framerate']:.2f} s of {cs / it['framerate'] / 60:.0f} minutes"), RED if bad > 30 else GRN),
        ("Shown", "Left the clip the predictions were made from, middle the new clip, both as they are on disk. Right the arena with the "
                  "identities of today's validated table; the names under the clips come from that table too.", FG)])
    return np.asarray(im)


def views(seq, T, po, pn, st, now, merged, body, hw):
    """(x0, y0, side) of the arena zoom per video frame: fly `now`, both crops while they differ and the other flies of the
    approach it is in, followed smoothly"""
    from scipy.ndimage import gaussian_filter1d, maximum_filter1d
    lo, hi, last = np.zeros((len(seq), 2)), np.zeros((len(seq), 2)), None
    for k, (q, _) in enumerate(seq):
        pts = [T[q, now - 1] + d for d in (-body, body)] + [pn[q] + d for d in (-CROP / 2, CROP / 2)]
        if st[q]:
            pts += [po[q] + d for d in (-CROP / 2, CROP / 2)]
        for u, v, o in merged:
            if u <= q <= v:
                pts += [T[q, m - 1] + d for m in o for d in (-body, body)]
        pts = np.array([p_ for p_ in pts if p_[0] == p_[0]]).reshape(-1, 2)
        if len(pts):
            last = pts.min(0), pts.max(0)
        elif last is None:
            last = np.zeros(2), np.array(hw[::-1], float)
        lo[k], hi[k] = last
    w = 2 * int(.4 * FPS) + 1
    lo = gaussian_filter1d(-maximum_filter1d(-lo, w, axis=0), .25 * FPS, axis=0, mode="nearest")
    hi = gaussian_filter1d(maximum_filter1d(hi, w, axis=0), .25 * FPS, axis=0, mode="nearest")
    side = np.clip((hi - lo).max(1) + 2 * body, ZOOM_MIN_BL * body, min(hw))
    c = (lo + hi) / 2
    top = np.array(hw[::-1], float)
    c = np.clip(c, side[:, None] / 2, np.maximum(top - side[:, None] / 2, side[:, None] / 2))
    return np.c_[c - side[:, None] / 2, side]


def frames(req, progress=lambda p: None):
    it = {**req["item"]["render"], "framerate": float(req["framerate"])}
    cs, fps, flat = int(req["chunksize"]), float(req["framerate"]), it["experiment"]
    chunk, local, now, n_animals = int(it["chunk"]), int(it["local"]), int(it["fly_now"]), int(it["n_animals"])
    base = os.path.join(req["videos"], to_relpath(flat))
    old_mp4, old_csv = crop_paths(it.get("old_root") or base, flat, local, chunk)
    new_mp4, new_csv = crop_paths(os.path.join(it["new_root"], flat), flat, local, chunk)
    for p in (old_mp4, old_csv, new_mp4, new_csv):
        if not os.path.exists(p):
            raise RuntimeError(f"{p} is missing")
    db = os.path.join(base, flat + ".db")
    T = table(db, chunk, cs, n_animals)
    body = cc.BODY_MM * pixels_per_cm(db) / 10
    po, pn = positions(old_csv, chunk, cs), positions(new_csv, chunk, cs)
    st, wo, wn, d_ = state(po, pn, T, now)
    desc, bad, _ = describe(st, wo, d_, chunk, cs, fps, now)
    PL, G, merged = plan(st, wo, T, now, fps, body)
    need = {q for q, _ in PL}
    yield card(it, desc, bad, cs), 2 * FPS
    progress(.02)
    V = [read_frames(old_mp4, need), read_frames(new_mp4, need)]
    progress(.1)
    from idtrackerai_validator_server.lite_store import LiteVideoCapture
    cap = LiteVideoCapture(os.path.join(base, "metadata.yaml"))
    cache = {}

    def arena(q):
        if q not in cache:
            try:
                im, _ = cap.get_image(chunk * cs + q)
                im = im if im.ndim == 2 else im[..., 0]
            except Exception:
                im = None
            cache.clear()
            cache[q] = im
        return cache[q]

    first = next((arena(q) for q in sorted(need) if arena(q) is not None), None)
    hw = first.shape[:2] if first is not None else (2100, 2100)
    VW = views(PL, T, po, pn, st, now, merged, body, hw)
    CC = {0: (70, 75, 82), 1: RED, 2: ORG, 3: ORG, 4: ORG}
    BW = W - 16
    B = np.empty((22, BW, 3), np.uint8)
    B[:] = CC[0]
    for a, b in runs(st != 0):
        u, v = int(a * BW / cs), int(np.ceil((b + 1) * BW / cs))
        B[:, u:max(v, u + 3)] = CC[1] if (st[a:b + 1] == 1).any() else ORG
    for u, v, _ in merged:          # the approaches, played slowly: a thin bar above the timeline
        B[:4, int(u * BW / cs):max(int(np.ceil((v + 1) * BW / cs)), int(u * BW / cs) + 3)] = GRN
    name = it.get("name") or flat
    blank = np.full((CROP, CROP), 40, np.uint8)
    lines = cr.wrap(ImageDraw.Draw(Image.new("RGB", (1, 1))), f"Fly {now}" + (
        f" (the clip was fly {it['fly_before']} before the corrections)" if it["fly_before"] != now else "") + f". {desc}", F(26), XZ - 30)
    k, corner = 0, [0]
    while k < len(PL):
        q, sp = PL[k]
        r = 1
        while k + r < len(PL) and PL[k + r] == (q, sp):
            r += 1
        yield draw(it, q, sp, k, PL, G, merged, VW[k], V, blank, arena(q), hw, T, po, pn, st, wo, wn, d_, now, n_animals,
                   body, B, lines, bad, cs, fps, chunk, local, name, corner), r
        k += r
        if k % 10 < r:
            progress(.1 + .9 * k / len(PL))
    progress(1)


def draw(it, q, sp, k, PL, G, merged, view, V, blank, im, hw, T, po, pn, st, wo, wn, d_, now, n_animals, body, B, lines, bad,
         cs, fps, chunk, local, name, corner):
    fn = chunk * cs + q
    cv = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(cv)
    s = st[q]
    d.text((10, 32), str(it.get("n", "")), font=F(44, 2), fill=YEL, anchor="lm")
    d.text((90, 32), f"{name}   chunk {chunk}, local number {local}", font=F(30, 2), fill=FG, anchor="lm")
    if it.get("zt_start") is not None:
        d.text((700, 32), f"ZT {it['zt_start'] + q / fps / 3600:.4f}", font=F(26, 0), fill=DIM, anchor="lm")
    near = any(u <= q <= v for u, v, _ in merged)
    d.text((900, 32), "HOLD" if sp <= 0 else "speed " + cc.speed_text(sp), font=F(40, 2), fill=YEL if sp <= 0 else GRN if sp < 1.05 else FG,
           anchor="lm")
    d.text((1180, 32), "paused on this frame" if sp <= 0 else "the flies come near: every frame" if near and sp < 1.05 else
           "" if sp < 1.05 else "fast forward", font=F(24, 0), fill=DIM, anchor="lm")
    d.text((1912, 32), f"frame {fn}", font=F(40, 2), fill=FG, anchor="rm")
    for j, (title, col) in enumerate((("CLIP USED NOW (old crop)", RED), ("NEW CLIP", GRN))):
        d.text((XL[j] + CP / 2, YC - 22), title, font=F(28, 2), fill=col, anchor="mm")
        img = V[j].get(q, blank)
        cv.paste(Image.fromarray(cv2.resize(img, (CP, CP), interpolation=cv2.INTER_CUBIC)).convert("RGB"), (XL[j], YC))
        w = int((wo, wn)[j][q])
        good = w == now and (j == 1 or s == 0)
        col = GRN if good else RED if (s == 1 and j == 0) else ORG if s else DIM
        d.rectangle((XL[j], YC, XL[j] + CP - 1, YC + CP - 1), outline=col, width=8)
        y = YC + CP + 28
        if w:
            d.text((XL[j] + 6, y), "centred on fly", font=F(28, 0), fill=DIM, anchor="lm")
            cr.tag(d, XL[j] + 240, y, w, 32)
        t = ("right fly" if good else "WRONG FLY" if s == 1 and j == 0 else
             (f"right fly, {d_[q]:.0f} px off centre" if s == 2 and j == 0 else "no picture in this clip" if not w else "right fly"))
        d.text((XL[j] + 6, y + 40), t, font=F(28, 2), fill=col, anchor="lm")

    # the arena, zoomed on the flies concerned, today's identities
    involved_ = {m for u, v, o in merged if u <= q <= v for m in o}
    d.text((XZ + ZP / 2, YC - 22), f"ARENA, zoomed on fly {now}" + (" and the flies near it" if involved_ else "") +
           ": today's identities", font=F(28, 2), fill=FG, anchor="mm")
    x0, y0, side = view
    z = ZP / side
    if im is not None:
        M = np.float32([[z, 0, -x0 * z], [0, z, -y0 * z]])
        zim = cv2.warpAffine(im, M, (ZP, ZP), flags=cv2.INTER_AREA if z < 1 else cv2.INTER_LINEAR, borderValue=40)
    else:
        zim = np.full((ZP, ZP), 40, np.uint8)
    a = Image.fromarray(zim).convert("RGB")
    e = ImageDraw.Draw(a)
    half = CROP / 2 * z
    if s in (1, 2):
        u, v = (po[q] - (x0, y0)) * z
        e.rectangle((u - half, v - half, u + half, v + half), outline=RED, width=4)
    u, v = (pn[q] - (x0, y0)) * z
    if u == u:
        e.rectangle((u - half, v - half, u + half, v + half), outline=GRN, width=4)
    up = .55 * body * z + 22
    placed, todo = [], []
    for m in sorted(range(n_animals), key=lambda m: (m + 1 != now, m + 1 not in involved_, m)):     # who gets the best place first
        u, v = (T[q, m] - (x0, y0)) * z
        if not (u == u) or not (-40 < u < ZP + 40 and -40 < v < ZP + 40):
            continue
        size = 34 if m + 1 == now else 28 if m + 1 in involved_ else 22
        r_ = .8 * size
        spots = [(u, v - up), (u, v + up), (u - up - r_, v), (u + up + r_, v)]
        spots = [(min(max(x_, 24), ZP - 24), min(max(y_, 24), ZP - 24)) for x_, y_ in spots]
        x_, y_ = next((c for c in spots if all(abs(c[0] - a_) > r_ + b_ or abs(c[1] - c_) > r_ + b_ for a_, c_, b_ in placed)), spots[0])
        placed.append((x_, y_, r_))
        todo.append((m, u, v, x_, y_, size))
    for m, u, v, x_, y_, size in reversed(todo):                    # fly `now` drawn last, on top
        e.line((u, v, x_, y_), fill=cr.colour(m + 1), width=2)
        e.ellipse((u - 5, v - 5, u + 5, v + 5), fill=cr.colour(m + 1), outline=(0, 0, 0))
        cr.tag(e, x_, y_, m + 1, size, size == 22)
    # whole-arena inset, the zoomed part outlined
    if im is not None:
        ins = Image.fromarray(cv2.resize(im, (INSET, INSET), interpolation=cv2.INTER_AREA)).convert("RGB")
    else:
        ins = Image.new("RGB", (INSET, INSET), (40, 40, 40))
    e2 = ImageDraw.Draw(ins)
    qz = INSET / hw[1]
    for m in range(n_animals):
        u, v = T[q, m] * qz
        if u == u:
            e2.ellipse((u - 4, v - 4, u + 4, v + 4), fill=cr.colour(m + 1) if m + 1 == now or m + 1 in involved_ else (150, 150, 150))
    e2.rectangle((x0 * qz, y0 * qz, (x0 + side) * qz, (y0 + side) * qz), outline=YEL, width=2)
    # in a corner where it hides none of the flies concerned and no crop (the one it was in while it can)
    keep = [(T[q, m - 1] - (x0, y0)) * z for m in [now, *involved_]] + [(p_[q] - (x0, y0)) * z for p_ in (pn, po)]
    rest = [(T[q, m] - (x0, y0)) * z for m in range(n_animals)]

    def covers(c, pts, pad):
        return sum(c[0] - pad <= u <= c[0] + INSET + pad and c[1] - pad <= v <= c[1] + INSET + pad for u, v in pts if u == u)
    order = [corner[0]] + [c for c in range(4) if c != corner[0]]
    corner[0] = min(order, key=lambda c: (covers(CORNERS[c], keep, half + 30), covers(CORNERS[c], rest, 30), order.index(c)))
    cx_, cy_ = CORNERS[corner[0]]
    a.paste(ins, (cx_, cy_))
    e.rectangle((cx_, cy_, cx_ + INSET, cy_ + INSET), outline=(255, 255, 255), width=2)
    e.text((cx_ + INSET / 2, cy_ + INSET - 4), "whole arena", font=F(20, 0), fill=(255, 255, 255), anchor="md", stroke_width=2,
           stroke_fill=(0, 0, 0))
    cv.paste(a, (XZ, YC))
    d.rectangle((XZ, YC, XZ + ZP - 1, YC + ZP - 1), outline=DIM, width=2)

    y = YC + CP + 92
    d.text((10, y), "In the arena: green square = new clip, red = old clip; the numbers are today's identities.", font=F(24, 0), fill=DIM)
    y += 40
    for line in lines[:6]:
        d.text((10, y), line, font=F(26), fill=FG)
        y += 35
    d.text((10, y + 4), f"Wrong in {bad:,} of the {cs:,} frames. Redo {'matters' if bad > 30 else 'hardly matters'}.", font=F(26, 0), fill=DIM)
    cv.paste(Image.fromarray(B), (8, H - 44))
    cx = 8 + q * (W - 16) / cs
    d.line((cx, H - 54, cx, H - 12), fill=(255, 255, 255), width=4)
    d.text((8, H - 62), f"the whole chunk, {cs / fps / 60:.0f} minutes; red: old clip on another fly, orange: off centre or no picture; "
           "green line: played slowly", font=F(20, 0), fill=DIM, anchor="lm")
    for a_, _ in G:
        if sp <= 0 and q in (a_ - 1, a_):
            t = "HOLD: last frame before the change" if q == a_ - 1 else "HOLD: first frame after the change"
            w_ = d.textlength(t, font=F(30, 2)) + 40
            u = (XL[0] + XL[1] + CP) / 2
            d.rectangle((u - w_ / 2, YC + CP - 60, u + w_ / 2, YC + CP - 12), fill=YEL)
            d.text((u, YC + CP - 36), t, font=F(30, 2), fill=(0, 0, 0), anchor="mm")
    return np.asarray(cv)


def make(req, progress=lambda p: None):
    tmp = req["out"] + ".part.mp4"
    try:
        n = cr.encode(frames(req, progress), tmp, threads=int(req.get("threads", 2)), faststart=True)
        os.replace(tmp, req["out"])
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)
    return {"seconds": round(n / FPS, 2), "bytes": os.path.getsize(req["out"]), "has_video": True}


def main(path):
    cv2.setNumThreads(2)
    from idtrackerai_validator_server.correction_clip import run_child
    run_child(path, make)


if __name__ == "__main__":
    main(sys.argv[1])
