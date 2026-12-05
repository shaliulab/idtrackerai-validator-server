"""The clip of one redone single-fly crop (review_sets.py, renderer "crop_clip"), in the look of the owner's check videos of the
55 redone 12X clips (item 35, 2026-12-04, check_video/scripts/clipvid.py): a 2 s card, then the whole chunk ~43 times faster,
slow with a hold just before and just after each change. Left the crop the predictions were made from ("CLIP USED NOW", as it is
in the experiment folder), middle the new crop (the staging folder), right the arena with the identities of today's validated
tables (ROI_0_VAL + IDENTITY_VAL, read only); a timeline of the chunk at the bottom.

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
from idtrackerai_validator_server.experiments import to_relpath

W, H, FPS = cr.W, cr.H, cr.FPS
P, X, Y0 = 628, [8, 644, 1280], 100
ORG = (255, 165, 60)
BG, FG, DIM, RED, GRN, YEL = cr.BG, cr.FG, cr.DIM, cr.RED, cr.GRN, cr.YEL
BASE_S = 7.0             # the whole chunk at normal pace takes this many seconds of video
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


def plan(st, cs):
    """[(frame in the chunk, video frames shown)], the changes"""
    G = groups(st, cs)
    n = int(BASE_S * FPS)
    step = cs / n
    R = {f: 1 for f in set(int(i * step) for i in range(n)) | {cs - 1}}
    for a, b in G:
        for f in range(max(0, a - 12), min(cs, b + 12)):
            R[f] = 2 if b - a < 60 else 1
        R[max(0, a - 1)] = int(.8 * FPS)
        R[a] = int(.8 * FPS)
    return sorted(R.items()), G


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
    T = table(os.path.join(base, flat + ".db"), chunk, cs, n_animals)
    po, pn = positions(old_csv, chunk, cs), positions(new_csv, chunk, cs)
    st, wo, wn, d_ = state(po, pn, T, now)
    desc, bad, _ = describe(st, wo, d_, chunk, cs, fps, now)
    PL, G = plan(st, cs)
    need = {q for q, _ in PL}
    yield card(it, desc, bad, cs), 2 * FPS
    progress(.05)
    V = [read_frames(old_mp4, need), read_frames(new_mp4, need)]
    progress(.2)
    from idtrackerai_validator_server.lite_store import LiteVideoCapture
    cap = LiteVideoCapture(os.path.join(base, "metadata.yaml"))
    A, scale = {}, None
    for k, q in enumerate(sorted(need)):
        try:
            im, _ = cap.get_image(chunk * cs + q)
        except Exception:
            im = None
        if im is not None:
            im = im if im.ndim == 2 else im[..., 0]
            scale = P / im.shape[1]
            A[q] = cv2.resize(im, (P, P), interpolation=cv2.INTER_AREA)
        if k % 20 == 0:
            progress(.2 + .4 * k / len(need))
    scale = scale or P / 2100
    CC = {0: (70, 75, 82), 1: RED, 2: ORG, 3: ORG, 4: ORG}
    BW = W - 16
    B = np.empty((22, BW, 3), np.uint8)
    B[:] = CC[0]
    for a, b in runs(st != 0):
        u, v = int(a * BW / cs), int(np.ceil((b + 1) * BW / cs))
        B[:, u:max(v, u + 3)] = CC[1] if (st[a:b + 1] == 1).any() else ORG
    speed = cs / (BASE_S * FPS) * FPS / fps
    name = it.get("name") or flat
    blank = np.full((CROP, CROP), 40, np.uint8)
    for k, (q, rep) in enumerate(PL):
        fn = chunk * cs + q
        cv = Image.new("RGB", (W, H), BG)
        d = ImageDraw.Draw(cv)
        s = st[q]
        near = any(a - 12 <= q < b + 12 for a, b in G)
        d.text((10, 32), str(it.get("n", "")), font=F(44, 2), fill=YEL, anchor="lm")
        d.text((90, 32), f"{name}   chunk {chunk}, local number {local}", font=F(30, 2), fill=FG, anchor="lm")
        if it.get("zt_start") is not None:
            d.text((790, 32), f"ZT {it['zt_start'] + q / fps / 3600:.4f}", font=F(26, 0), fill=DIM, anchor="lm")
        d.text((985, 32), "slow" if near else f"{speed:.0f} x speed", font=F(26, 0), fill=DIM, anchor="lm")
        d.text((1912, 32), f"frame {fn}", font=F(40, 2), fill=FG, anchor="rm")
        for j, (title, col) in enumerate((("CLIP USED NOW (old crop)", RED), ("NEW CLIP", GRN), ("ARENA, today's identities", FG))):
            d.text((X[j] + P / 2, Y0 - 22), title, font=F(28, 2), fill=col, anchor="mm")
        for j in (0, 1):
            img = V[j].get(q, blank)
            cv.paste(Image.fromarray(cv2.resize(img, (P, P), interpolation=cv2.INTER_CUBIC)).convert("RGB"), (X[j], Y0))
            w = int((wo, wn)[j][q])
            good = w == now and (j == 1 or s == 0)
            col = GRN if good else RED if (s == 1 and j == 0) else ORG if s else DIM
            d.rectangle((X[j], Y0, X[j] + P - 1, Y0 + P - 1), outline=col, width=8)
            y = Y0 + P + 34
            if w:
                d.text((X[j] + 6, y), "centred on fly", font=F(28, 0), fill=DIM, anchor="lm")
                cr.tag(d, X[j] + 240, y, w, 32)
            text = ("right fly" if good else "WRONG FLY" if s == 1 and j == 0 else
                    (f"right fly, {d_[q]:.0f} px off centre" if s == 2 and j == 0 else "no picture in this clip" if not w else "right fly"))
            d.text((X[j] + (285 if w else 6), y), text, font=F(28, 2), fill=col, anchor="lm")
        a = Image.fromarray(A.get(q, np.full((P, P), 40, np.uint8))).convert("RGB")
        e = ImageDraw.Draw(a)
        for m in range(n_animals):
            u, v = T[q, m] * scale
            if u == u and m + 1 != now:
                cr.tag(e, u, v - 24, m + 1, 17, True)
        half = CROP / 2 * scale
        if s in (1, 2):
            u, v = po[q] * scale
            e.rectangle((u - half, v - half, u + half, v + half), outline=RED, width=3)
        u, v = pn[q] * scale
        if u == u:
            e.rectangle((u - half, v - half, u + half, v + half), outline=GRN, width=3)
            cr.tag(e, min(max(u, 20), P - 20), v - 38 if v > 60 else v + 38, now, 24)
        cv.paste(a, (X[2], Y0))
        d.text((X[2] + 6, Y0 + P + 34), "green square: new clip, red: old clip", font=F(26, 0), fill=DIM, anchor="lm")
        y = Y0 + P + 78
        before = it["fly_before"]
        for line in cr.wrap(d, f"Fly {now}" + (f" (the clip was fly {before} before the corrections)" if before != now else "") + f". {desc}",
                            F(27), W - 20)[:4]:
            d.text((10, y), line, font=F(27), fill=FG)
            y += 36
        d.text((10, y), f"Wrong in {bad:,} of the {cs:,} frames. Redo {'matters' if bad > 30 else 'hardly matters'}.", font=F(27, 0), fill=DIM)
        cv.paste(Image.fromarray(B), (8, H - 44))
        cx = 8 + q * BW / cs
        d.line((cx, H - 54, cx, H - 12), fill=(255, 255, 255), width=4)
        d.text((8, H - 62), f"the whole chunk, {cs / fps / 60:.0f} minutes; red: old clip on another fly, orange: off centre or no picture",
               font=F(20, 0), fill=DIM, anchor="lm")
        for a_, _ in G:
            if q in (a_ - 1, a_):
                t = "HOLD: last frame before the change" if q == a_ - 1 else "HOLD: first frame after the change"
                w_ = d.textlength(t, font=F(32, 2)) + 40
                u = (X[0] + X[1] + P) / 2
                d.rectangle((u - w_ / 2, Y0 + P - 62, u + w_ / 2, Y0 + P - 12), fill=YEL)
                d.text((u, Y0 + P - 37), t, font=F(32, 2), fill=(0, 0, 0), anchor="mm")
        yield np.asarray(cv), rep
        if k % 10 == 0:
            progress(.6 + .4 * k / len(PL))
    progress(1)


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
