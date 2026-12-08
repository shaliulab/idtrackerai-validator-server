"""Ethograms tab's "Make movie" (ethogram_movie.py) in headless Chrome, desktop and phone width, against a SCRATCH server (refused
when the loaded experiment is under /flyhostel_data: run it on a scratch copy whose database is copied and the rest linked; the
server writes only into its $ETHOGRAM_MOVIE_CACHE).

    python tests/browser/ethogram_movie.py BASE_URL OUTDIR [FLY]

Desktop (1600x1000): opens the Ethograms tab (FLY, else the first fly with an ethogram), puts the window on 1 min of it, presses
Make movie, checks the progress shown in the bar, the movie panel beside the ethogram (not under it) with a playing video, that
the ethogram's cursor follows the video (cursor = start + video time x speed, and it moves), that a click on the ethogram seeks
the video there, that the behaviour shown is the ethogram's at the cursor, that pressing Make movie again reuses the movie (no
second one listed), and that a cursor moved outside the movie says so. Phone (390x844, touch): the same movie opened from the
list, panel above the ethogram, full width, no sideways overflow, a tap on the ethogram seeks the video. Screenshots in OUTDIR
(ethogram_movie_desktop.png, ethogram_movie_phone.png); PASS / FAIL lines, exit 1 on a failure. Run the scratch server without
$VALIDATOR_USERNAME / $VALIDATOR_PASSWORD."""
import json
import os
import sys
import tempfile
import time

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from review_sets import DESKTOP, PHONE, Page, check, get, FAILED  # noqa: E402
from idtrackerai_validator_server.pe_record import Chrome  # noqa: E402

ROOT = "[data-ethogram-fly]"


def state(page):
    """cursor (movie s), movie start / end / speed, video time, paused, behaviour shown"""
    return page.js("""(() => {
        const root = document.querySelector('[data-ethogram-fly]');
        const v = document.querySelector('[data-ethogram-movie-video]');
        const now = document.querySelector('[data-ethogram-movie-behavior]');
        return { cursor: root && root.dataset.ethogramCursor !== '' ? Number(root.dataset.ethogramCursor) : null,
                 movie: document.querySelector('[data-ethogram-movie]')?.dataset.ethogramMovie || null,
                 v: v ? v.currentTime : null, ready: v ? v.readyState : 0, paused: v ? v.paused : null,
                 behavior: now ? now.dataset.ethogramMovieBehavior : null,
                 outside: !!document.querySelector('[data-ethogram-movie-outside]') }; })()""")


def open_tab(page):
    page.open("/")
    page.wait("[...document.querySelectorAll('button.tab')].some(b => b.textContent.startsWith('Ethograms') && !b.disabled)", 60,
              "Ethograms tab enabled")
    page.js("[...document.querySelectorAll('button.tab')].find(b => b.textContent.startsWith('Ethograms')).click(); true")
    page.wait("!!document.querySelector('[data-action=ethogram-make-movie]')", 240, "ethogram loaded")


def click_plot(page, frac):
    """click (tap on the phone) the ethogram's plot at frac of its width"""
    sel = ".eth-plot canvas"
    page.js(f"document.querySelector({json.dumps(sel)}).scrollIntoView({{block: 'center'}}); true")
    time.sleep(0.3)
    x, y = page.js(f"(() => {{ const r = document.querySelector({json.dumps(sel)}).getBoundingClientRect(); "
                   f"return [r.x + r.width * {frac}, r.y + 15]; }})()")
    if page.phone:
        # the canvas listens to pointer events: a touch makes them
        page.c.send("Input.dispatchTouchEvent", {"type": "touchStart", "touchPoints": [{"x": x, "y": y}]})
        page.c.send("Input.dispatchTouchEvent", {"type": "touchEnd", "touchPoints": []})
    else:
        for kind in ("mousePressed", "mouseReleased"):
            page.c.send("Input.dispatchMouseEvent", {"type": kind, "x": x, "y": y, "button": "left", "clickCount": 1})
    time.sleep(0.8)


def movie_of(base, fly, key):
    return next(m for m in json.loads(get(base, f"/api/ethogram/{fly}/movies"))["movies"] if m["key"] == key)


def main():
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    base, out = sys.argv[1].rstrip("/"), sys.argv[2]
    current = json.loads(get(base, "/api/current_experiment"))
    if os.path.realpath(current["basedir"]).startswith("/flyhostel_data") or current["basedir"].startswith("/flyhostel_data"):
        sys.exit(f"refused: {current['basedir']} is not a scratch copy")
    flies = json.loads(get(base, "/api/ethogram/flies"))
    fly = sys.argv[3] if len(sys.argv) > 3 else next(f["fly"] for f in flies if f["available"])
    track = json.loads(get(base, f"/api/ethogram/{fly}/track"))
    os.makedirs(out, exist_ok=True)
    with tempfile.TemporaryDirectory() as work:
        chrome = Chrome(work)
        try:
            chrome.open_page()
            # ── desktop ──
            page = Page(chrome, base, DESKTOP, False)
            page.open("/")
            page.js("localStorage.setItem('fh-ethogram-window', '60'); localStorage.setItem('fh-ethogram-movie-speed', 'auto');"
                    "localStorage.setItem('fh-console-open', '1'); true")
            open_tab(page)
            if page.js(f"document.querySelector('{ROOT}').dataset.ethogramFly") != fly:
                page.js(f"(() => {{ const s = document.querySelector('.eth-fly select'); "
                        f"const set = Object.getOwnPropertyDescriptor(HTMLSelectElement.prototype, 'value').set; "
                        f"set.call(s, {json.dumps(fly)}); s.dispatchEvent(new Event('change', {{bubbles: true}})); }})(); true")
                page.wait(f"document.querySelector('{ROOT}').dataset.ethogramFly === {json.dumps(fly)}", 30)
            page.wait("!!document.querySelector('.eth-plot canvas')", 30, "ethogram drawn")
            view = [float(x) for x in page.js(f"document.querySelector('{ROOT}').dataset.ethogramView").split(",")]
            check("the window is 1 min", abs(view[1] - view[0] - 60) < 1, view)
            before = json.loads(get(base, f"/api/ethogram/{fly}/movies"))["movies"]
            page.tap("[data-action=ethogram-make-movie]")
            t0 = time.time()
            progress_seen = False
            while time.time() - t0 < 600 and not page.js("!!document.querySelector('[data-ethogram-movie-video]')"):
                progress_seen |= bool(page.js("!!document.querySelector('[data-ethogram-movie-progress]')"))
                if page.js("!!document.querySelector('[data-ethogram-movie-error]')"):
                    break
                time.sleep(0.2)
            err = page.js("document.querySelector('[data-ethogram-movie-error]')?.textContent || ''")
            check("the movie is made (job), no error", not err and page.js("!!document.querySelector('[data-ethogram-movie-video]')"),
                  err or f"{time.time() - t0:.0f} s")
            if before == [] or not any(abs(m["start"] - view[0]) < 1 and abs(m["end"] - view[1]) < 1 for m in before):
                check("its progress was shown in the bar", progress_seen)
            key = state(page)["movie"]
            movie = movie_of(base, fly, key)
            check("it covers the window", abs(movie["start"] - max(0, round(view[0]))) <= 1 and abs(movie["end"] - round(view[1])) <= 1,
                  (movie["start"], movie["end"], view))
            check("auto speed of 1 min = 1x", movie["speed"] == 1, movie["speed"])
            page.wait("document.querySelector('[data-ethogram-movie-video]').readyState >= 2", 30, "video ready")
            beside = page.js("(() => { const a = document.querySelector('[data-ethogram-movie]').getBoundingClientRect(); "
                             "const b = document.querySelector('.eth-card').getBoundingClientRect(); return a.right <= b.left + 1 && a.top < b.bottom; })()")
            check("desktop: the movie is beside the ethogram", beside)
            # video -> ethogram
            page.js("document.querySelector('[data-ethogram-movie-video]').play(); true")
            time.sleep(2.5)
            s1 = state(page)
            time.sleep(1.5)
            s2 = state(page)
            check("the video plays", s2["paused"] is False and s2["v"] > s1["v"] > 0, (s1["v"], s2["v"]))
            check("the cursor follows the video (start + video time x speed)",
                  abs(s2["cursor"] - (movie["start"] + s2["v"] * movie["speed"])) < 0.6 and s2["cursor"] > s1["cursor"],
                  (s1["cursor"], s2["cursor"], s2["v"]))
            page.js("document.querySelector('[data-ethogram-movie-video]').pause(); true")
            # ethogram -> video
            click_plot(page, 0.75)
            s3 = state(page)
            want = (s3["cursor"] - movie["start"]) / movie["speed"]
            check("a click on the ethogram seeks the video there", abs(s3["v"] - want) < 0.2 and abs(s3["cursor"] - s2["cursor"]) > 3,
                  (s3["cursor"], s3["v"], want))
            code = track["codes"][int(s3["cursor"])]
            shown = track["behaviors"][code] if code >= 0 else ""
            check("the behaviour shown is the ethogram's at the cursor", s3["behavior"] == shown, (s3["behavior"], shown))
            page.shot(os.path.join(out, "ethogram_movie_desktop.png"))
            # the same again: reused
            page.tap("[data-action=ethogram-make-movie]")
            time.sleep(2)
            again = json.loads(get(base, f"/api/ethogram/{fly}/movies"))["movies"]
            check("Make movie again reuses it", sum(m["start"] == movie["start"] and m["end"] == movie["end"]
                                                    and m["speed"] == movie["speed"] for m in again) == 1
                  and state(page)["movie"] == key, [m["key"] for m in again])
            # outside the movie
            page.key("ArrowRight", "ArrowRight", 39)        # 1 s
            page.js("document.querySelector('[data-ethogram-movie-video]').blur(); true")
            page.c.send("Input.dispatchKeyEvent", {"type": "rawKeyDown", "key": "ArrowRight", "code": "ArrowRight",
                                                   "windowsVirtualKeyCode": 39, "modifiers": 2})        # Ctrl: 60 s
            page.c.send("Input.dispatchKeyEvent", {"type": "keyUp", "key": "ArrowRight", "code": "ArrowRight", "windowsVirtualKeyCode": 39,
                                                   "modifiers": 2})
            time.sleep(0.6)
            s4 = state(page)
            check("a cursor outside the movie says so", s4["outside"] and s4["cursor"] > movie["end"], s4)

            # ── phone ──
            page = Page(chrome, base, PHONE, True)
            open_tab(page)
            page.wait(f"!!document.querySelector('[data-movie-key=\"{key}\"]')", 30, "movie listed")
            page.tap(f"[data-movie-key=\"{key}\"]")
            page.wait("document.querySelector('[data-ethogram-movie-video]')?.readyState >= 2", 30, "phone: video ready")
            geo = page.js("(() => { const a = document.querySelector('[data-ethogram-movie]').getBoundingClientRect(); "
                          "const b = document.querySelector('.eth-card').getBoundingClientRect(); "
                          "return {above: a.bottom <= b.top + 1, width: a.width, vw: window.innerWidth, "
                          "overflow: document.documentElement.scrollWidth - window.innerWidth}; })()")
            check("phone: the movie is above the ethogram, full width", geo["above"] and geo["width"] > geo["vw"] - 40, geo)
            check("phone: no sideways overflow", geo["overflow"] <= 1, geo["overflow"])
            click_plot(page, 0.4)
            s5 = state(page)
            want = (s5["cursor"] - movie["start"]) / movie["speed"]
            check("phone: a tap on the ethogram seeks the video", movie["start"] <= s5["cursor"] <= movie["end"] and abs(s5["v"] - want) < 0.2,
                  (s5["cursor"], s5["v"], want))
            page.js("document.querySelector('[data-ethogram-movie]').scrollIntoView({block: 'start'}); true")
            time.sleep(0.5)
            page.shot(os.path.join(out, "ethogram_movie_phone.png"))
        finally:
            chrome.close()
    print("ALL PASS" if not FAILED else f"{len(FAILED)} FAILED: {FAILED}")
    sys.exit(1 if FAILED else 0)


if __name__ == "__main__":
    main()
