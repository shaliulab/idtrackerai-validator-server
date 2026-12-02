"""Headless Chrome, on a SCRATCH COPY of an experiment (annotate_split.py's arguments: VIDEOS EXPERIMENT WORKDIR FRAME
[--phone]; refused under /flyhostel_data; nothing is saved):

Group viewer, the Magnifying glass tick (real mouse / touch events, the canvas' pixels compared): ticked in a new
browser and the lens is there; unticked while the pointer is over the frame it goes at once, ticked again it comes back
the same; kept after a reload; while off hover draws nothing and click, middle click, wheel work (--phone: finger held
on the frame, swipe, pinch and double tap).
Ethograms, the Fly list: inside the screen on a phone, with the fly's number; whole names on a computer (the copy needs
motionmapper/<NN>/ files of a fly). Screenshots in WORKDIR, light and dark."""
import time

from annotate_split import EXP, FLAT, FRAME, PHONE, Page, VIEW, check, chrome, content, finish, get, private_server, to_relpath, WORK

BOX = "document.querySelector('[data-viewer-option=magnifier] input')"
CANVAS = "document.querySelector('.viewer-frame canvas')"
FN = "Number(document.querySelector('.viewer-nav .frame-jump input, .frame-jump input')?.value)"


def mouse(c, kind, x, y, **kw):
    c.send("Input.dispatchMouseEvent", {"type": kind, "x": x, "y": y, **kw})


def touch(c, kind, *points):
    c.send("Input.dispatchTouchEvent", {"type": kind, "touchPoints": [{"x": x, "y": y, "id": i} for i, (x, y) in enumerate(points)]})


def drag(c, a, b, steps=20):
    touch(c, "touchStart", a)
    for k in range(1, steps + 1):
        touch(c, "touchMove", tuple(p + (q - p) * k / steps for p, q in zip(a, b)))
        time.sleep(0.02)
    touch(c, "touchEnd")
    time.sleep(0.5)


def pixels(p):
    """The canvas once it stops changing"""
    last = None
    for _ in range(40):
        time.sleep(0.15)
        now = p.js(f"{CANVAS}.toDataURL()")
        if now == last:
            return now
        last = now
    return last


def open_viewer(p):
    p.c.send("Page.navigate", {"url": f"{p.base}/?tab=group_viewer&experiment={FLAT}&frame={FRAME}"})
    time.sleep(0.5)
    p.wait(f"!!{BOX} && {FN} === {FRAME} && {CANVAS}.width > 100", "Group viewer")
    # the frame itself is drawn (dark pixels in its middle row) with its flies
    p.wait(f"(() => {{ const k = {CANVAS}, d = k.getContext('2d').getImageData(0, k.height >> 1, k.width, 1).data;"
           " let n = 0; for (let i = 0; i < d.length; i += 4) n += d[i + 3] > 0 && d[i] < 200; return n > 20; })()", "the frame")
    time.sleep(1.5)


def middle(p):
    time.sleep(0.3)
    r = p.js(f"(() => {{ {CANVAS}.scrollIntoView({{block: 'center'}}); const r = {CANVAS}.getBoundingClientRect();"
             " return [r.left, r.top, r.width, r.height]; })()")
    time.sleep(0.5)
    return r[0] + r[2] / 2, r[1] + r[3] / 2, r[2]


def on_fly(p):
    """A fly's place on the screen, away from the edges"""
    cx, cy, w = middle(p)
    rows = get(p.base, f"/api/tracking/{FRAME}")
    rows = rows if isinstance(rows, list) else rows.get("tracking_data") or rows.get("data")
    size = p.js("fetch('/api/frame/%d').then((r) => r.blob()).then(createImageBitmap).then((b) => b.width)" % FRAME)
    fly = min(rows, key=lambda r: abs(r["x"] - size / 2) + abs(r["y"] - size / 2))
    return cx + (fly["x"] / size - 0.5) * w, cy + (fly["y"] / size - 0.5) * w, w


def tick(p, on):
    # by script: the pointer stays where it is
    p.js(f"{BOX}.checked !== {str(on).lower()} && {BOX}.click(); true")
    check(f"the tick is {'on' if on else 'off'}", p.js(f"{BOX}.checked") is on)


def viewer_mouse(p):
    c = p.c
    x, y, w = on_fly(p)
    plain = pixels(p)
    mouse(c, "mouseMoved", x, y)
    lens = pixels(p)
    check("hover opens the lens", lens != plain)
    p.shot("magnifier_on")
    tick(p, False)
    check("unticked with the pointer over the frame: the lens goes at once", pixels(p) == plain)
    p.shot("magnifier_off")
    tick(p, True)
    check("ticked again with the pointer over the frame: the same lens is back", pixels(p) == lens)
    tick(p, False)
    open_viewer(p)
    check("off is kept after a reload", p.js(f"!{BOX}.checked"))
    x, y, w = middle(p)
    plain = pixels(p)
    for dx in (-0.2, 0, 0.2):
        mouse(c, "mouseMoved", x + dx * w, y)
        check(f"off: hover at {dx:+} draws nothing", pixels(p) == plain)
    # the click reaches the frame: it is logged by React's handler and the Validation CSV card
    p.js("[...document.querySelectorAll('.card-header')].find((h) => /Validation CSV/i.test(h.textContent))?.click(); true")
    time.sleep(1.5)
    x, y, w = on_fly(p)
    side = "document.querySelector('.viewer-side').textContent"
    before = p.js(side)
    for kind in ("mousePressed", "mouseReleased"):
        mouse(c, kind, x, y, button="left", clickCount=1)
    time.sleep(0.7)
    check("off: a click on the frame is taken (Validation CSV card)", p.js(side) != before)
    n = p.js(FN)
    mouse(c, "mouseWheel", x, y, deltaX=0, deltaY=200)
    time.sleep(1.5)
    check("off: the wheel steps frames", p.js(FN) > n, f"{n} -> {p.js(FN)}")
    n = p.js(FN)
    for kind in ("mousePressed", "mouseReleased"):
        mouse(c, kind, x, y, button="middle", clickCount=1)
    time.sleep(2.5)
    for kind in ("mousePressed", "mouseReleased"):
        mouse(c, kind, x, y, button="middle", clickCount=1)
    time.sleep(1)
    m = p.js(FN)
    time.sleep(1.5)
    check("off: middle click plays and pauses", m > n and p.js(FN) == m, f"{n} -> {m} -> {p.js(FN)}")


def viewer_touch(p):
    c = p.c

    def hold():
        x, y, w = on_fly(p)
        plain = pixels(p)
        touch(c, "touchStart", (x, y))
        time.sleep(1.2)
        held = pixels(p)
        return x, y, w, plain, held
    x, y, w, plain, held = hold()
    check("a finger held on the frame opens the lens", held != plain)
    p.shot("magnifier_on")
    tick(p, False)
    check("unticked with the finger held: the lens goes at once", pixels(p) == plain)
    touch(c, "touchEnd")
    open_viewer(p)
    check("off is kept after a reload", p.js(f"!{BOX}.checked"))
    x, y, w, plain, held = hold()
    check("off: a finger held opens nothing", held == plain)
    touch(c, "touchEnd")
    n = p.js(FN)
    x, y, w = middle(p)
    drag(c, (x + w * 0.35, y), (x - w * 0.35, y))
    time.sleep(1)
    check("off: a swipe steps frames", p.js(FN) > n, f"{n} -> {p.js(FN)}")
    touch(c, "touchStart", (x - 30, y))
    touch(c, "touchStart", (x - 30, y), (x + 30, y))
    for k in range(10):
        touch(c, "touchMove", (x - 30 - 8 * k, y), (x + 30 + 8 * k, y))
        time.sleep(0.02)
    touch(c, "touchEnd", (x - 110, y))
    touch(c, "touchEnd")
    time.sleep(0.5)
    check("off: a pinch zooms the frame", p.js("!!document.querySelector('.frame-zoom-reset')"))
    for _ in range(2):
        touch(c, "touchStart", (x, y))
        time.sleep(0.05)
        touch(c, "touchEnd")
        time.sleep(0.12)
    time.sleep(0.5)
    check("off: a double tap goes back", not p.js("!!document.querySelector('.frame-zoom-reset')"))


def options_shot(p, name):
    p.js(f"{BOX}.closest('label').scrollIntoView({{block: 'center'}}); true")
    time.sleep(0.5)
    p.shot(name)


def ethograms(p, name):
    p.js("[...document.querySelectorAll('nav.tabs button')].find((b) => b.textContent.trim().startsWith('Ethograms')).click(); true")
    r = p.wait("(() => { const s = document.querySelector('.eth-fly select'); if (!s || !s.options.length) return null;"
               " const r = s.getBoundingClientRect(), l = s.closest('label').getBoundingClientRect();"
               " return {right: Math.max(r.right, l.right), left: l.left, texts: [...s.options].map((o) => o.textContent),"
               " value: s.value, over: document.documentElement.scrollWidth - document.documentElement.clientWidth}; })()", "Fly list")
    time.sleep(4)
    if PHONE:
        check("ethograms: the Fly list is inside the screen", r["left"] >= 0 and r["right"] <= VIEW[0] and r["over"] <= 0, r)
        check("ethograms: fly numbers in the list", r["texts"][0].split(" ")[0] == r["value"].split("__")[1], r["texts"][:3])
    else:
        check("ethograms: whole names in the list", r["texts"][0].startswith(FLAT + "__"), r["texts"][0])
    p.js("window.scrollTo(0, 0); true")
    check("ethograms: the ethogram is drawn", p.js("!!document.querySelector('.eth-plot canvas')"))
    p.shot(name)


def main():
    before = content()
    with private_server(to_relpath(EXP), WORK) as base:
        c = chrome(base)
        p = Page(c, base)
        try:
            open_viewer(p)
            check("ticked in a new browser", p.js(f"{BOX}.checked"))
            over = p.js("document.documentElement.scrollWidth - document.documentElement.clientWidth")
            check("no sideways scroll", over <= 0, over)
            options_shot(p, "magnifier_option")
            (viewer_touch if PHONE else viewer_mouse)(p)
            ethograms(p, "ethograms")
            p.js("localStorage.setItem('fh-theme', 'dark'); true")
            open_viewer(p)
            options_shot(p, "magnifier_option_dark")
            ethograms(p, "ethograms_dark")
        finally:
            c.close()
    check("nothing saved", content() == before)


if __name__ == "__main__":
    main()
    finish()
