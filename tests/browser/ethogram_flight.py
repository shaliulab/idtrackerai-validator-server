"""Ethograms tab's Flight lane (FlightEvents.js, EthogramTrack's "Flight" strip, /api/flight/keypoints) in headless Chrome, desktop
and phone width. Read only (nothing is opened that encodes a clip or writes a label): a scratch server with its own annotation
databases is preferred; refused when the loaded experiment's basedir is under /flyhostel_data (use a scratch folder, a symlink copy
will do).

    python tests/browser/ethogram_flight.py BASE_URL OUTDIR FLY [FLIGHT_DIR]

FLY: a fly of the loaded experiment with airborne calls and an ethogram (FlyHostel4_12X_2026-11-20_17-00-00__02: 11 airborne, 46
tumbling, labels of the owner). FLIGHT_DIR (default /flyhostel_data/sync_paper_data/modelling/flight, read only): its
candidates/<fly>.csv give each candidate's own frame (since first_chunk × chunksize).

Desktop (1600x1000): the bar counts the server's events; F (and ▶) goes to the first / next airborne call: the cursor is at its
start (the lane's ztClock mapping, the Leg events lane's), the mark under it is airborne blue, the bar names it with p_airborne /
p_tumbling, start – end; Shift+F (◀) goes back; hovering a mark shows its tooltip; "Go to frame" = the candidate finder's own frame
of a labelled candidate puts the cursor on its mark (within a frame) and the bar shows the owner's label; a click on a mark selects it;
the step select "tumbling" steps through tumbling calls only. Phone (390x844, touch): ▶ goes to an airborne call, the details are
shown, a tap on a mark selects it, no sideways overflow. Screenshots in OUTDIR: flight_desktop.png (whole tab), flight_lane.png,
flight_hover.png, flight_labelled.png, flight_tumbling.png, flight_phone.png, flight_phone_lane.png. PASS / FAIL lines, exit 1 on a
failure. Run the scratch server without $VALIDATOR_USERNAME / $VALIDATOR_PASSWORD."""
import json
import os
import sys
import tempfile
import time
import urllib.parse

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from review_sets import DESKTOP, PHONE, Page, check, get, FAILED  # noqa: E402
from idtrackerai_validator_server.pe_record import Chrome  # noqa: E402

ROOT = "[data-ethogram-fly]"
BLUE, VERMILLION = (0, 114, 178), (213, 94, 0)


def key(fly, e):
    return f"{fly}|{e['start']}|{e['end']}"


def open_tab(page, fly):
    page.open("/")
    page.wait("[...document.querySelectorAll('button.tab')].some(b => b.textContent.startsWith('Ethograms') && !b.disabled)", 90,
              "Ethograms tab enabled")
    page.js("[...document.querySelectorAll('button.tab')].find(b => b.textContent.startsWith('Ethograms')).click(); true")
    page.wait(f"!!document.querySelector('{ROOT}')", 60, "ethogram tab")
    if page.js(f"document.querySelector('{ROOT}').dataset.ethogramFly") != fly:
        page.js(f"(() => {{ const s = document.querySelector('.eth-fly select'); "
                f"const set = Object.getOwnPropertyDescriptor(HTMLSelectElement.prototype, 'value').set; "
                f"set.call(s, {json.dumps(fly)}); s.dispatchEvent(new Event('change', {{bubbles: true}})); }})(); true")
        page.wait(f"document.querySelector('{ROOT}').dataset.ethogramFly === {json.dumps(fly)}", 30, "fly chosen")
    page.wait("!!document.querySelector('[data-eth-flight-strip]') && !!document.querySelector('[data-eth-flight-events]')", 240,
              "flight lane drawn")
    time.sleep(0.5)


def state(page):
    return page.js(f"""(() => {{
        const root = document.querySelector('{ROOT}');
        const bar = document.querySelector('[data-eth-flight-events]');
        const here = document.querySelector('[data-eth-flight-here]');
        return {{ cursor: root.dataset.ethogramCursor === '' ? null : Number(root.dataset.ethogramCursor),
                 view: root.dataset.ethogramView.split(',').map(Number),
                 n: Number(bar.dataset.ethFlightEvents), step: Number(bar.dataset.ethFlightStepN),
                 pos: Number(document.querySelector('[data-eth-flight-pos]').dataset.ethFlightPos),
                 here: here.dataset.ethFlightHere, call: here.dataset.ethFlightCall, text: here.textContent,
                 label: document.querySelector('[data-eth-flight-label]')?.dataset.ethFlightLabel ?? null }}; }})()""")


def lane_xy(page, t):
    """client x, y of movie second t on the Flight lane (its middle row)"""
    return page.js(f"""(() => {{ const c = document.querySelector('[data-eth-flight-strip]'); const r = c.getBoundingClientRect();
        const [a, b] = document.querySelector('{ROOT}').dataset.ethogramView.split(',').map(Number);
        return [r.x + ({t} - a) / (b - a) * r.width, r.y + r.height / 2]; }})()""")


def lane_pixel(page, t, dx):
    """[r, g, b] of the lane dx px right of movie second t, middle row"""
    return page.js(f"""(() => {{ const c = document.querySelector('[data-eth-flight-strip]');
        const [a, b] = document.querySelector('{ROOT}').dataset.ethogramView.split(',').map(Number);
        const x = ({t} - a) / (b - a) * c.clientWidth + {dx};
        const k = c.width / c.clientWidth;
        const d = c.getContext('2d').getImageData(Math.round(x * k), Math.round(c.clientHeight / 2 * k), 1, 1).data;
        return [d[0], d[1], d[2]]; }})()""")


def near(rgb, want, tol=30):
    return rgb is not None and all(abs(a - b) <= tol for a, b in zip(rgb, want))


def press(page, k, shift=False):
    page.js("document.activeElement && document.activeElement.blur(); true")
    ev = {"key": k, "code": "KeyF", "modifiers": 8 if shift else 0}
    page.c.send("Input.dispatchKeyEvent", {"type": "keyDown", "text": k, **ev})
    page.c.send("Input.dispatchKeyEvent", {"type": "keyUp", **ev})
    time.sleep(0.6)


def set_value(page, selector, value, event="change"):
    page.js(f"(() => {{ const s = document.querySelector({json.dumps(selector)}); "
            f"const proto = s.tagName === 'SELECT' ? HTMLSelectElement.prototype : HTMLInputElement.prototype; "
            f"Object.getOwnPropertyDescriptor(proto, 'value').set.call(s, {json.dumps(value)}); "
            f"s.dispatchEvent(new Event({json.dumps(event)}, {{bubbles: true}})); }})(); true")
    time.sleep(0.3)


def main():
    if len(sys.argv) < 4:
        sys.exit(__doc__)
    base, out, fly = sys.argv[1].rstrip("/"), sys.argv[2], sys.argv[3]
    flight_dir = sys.argv[4] if len(sys.argv) > 4 else "/flyhostel_data/sync_paper_data/modelling/flight"
    current = json.loads(get(base, "/api/current_experiment"))
    if current["basedir"].startswith("/flyhostel_data"):
        sys.exit(f"refused: {current['basedir']} is not a scratch folder")
    data = json.loads(get(base, "/api/flight/keypoints?fly=" + urllib.parse.quote(fly)))
    events = data["events"]
    airborne = [e for e in events if e["call"] == "airborne"]
    tumbling = [e for e in events if e["call"] == "tumbling"]
    if len(airborne) < 2:
        sys.exit(f"{fly} has {len(airborne)} airborne calls: choose another fly")
    track = json.loads(get(base, f"/api/ethogram/{fly}/track"))
    props = json.loads(get(base, f"/api/ethogram/{fly}/properties"))
    fps = float(props["framerate"])
    origin = props["first_chunk"] * props["chunksize"]
    zt_map = np.array(track.get("zt_map") or [[0, track["zt0"]], [1, track["zt0"] + 1]], dtype=float)

    def mt(zt):
        """movie s of a ZT s: /track's zt_map, as the client's ztClock.js"""
        if len(zt_map) < 2 or zt < zt_map[0, 1] or zt > zt_map[-1, 1]:
            return zt - zt_map[0, 1] + zt_map[0, 0]
        return float(np.interp(zt, zt_map[:, 1], zt_map[:, 0]))

    cand = pd.read_csv(os.path.join(flight_dir, "candidates", f"{fly}.csv"))

    def own_frame(e):
        row = cand.iloc[(cand["start"] - e["start"]).abs().argmin()]
        assert abs(row["start"] - e["start"]) < 1e-3, (row["start"], e["start"])
        return int(row["frame"])

    os.makedirs(out, exist_ok=True)
    with tempfile.TemporaryDirectory() as work:
        chrome = Chrome(work)
        try:
            chrome.open_page()
            # ── desktop ──
            page = Page(chrome, base, DESKTOP, False)
            page.open("/")
            page.js("localStorage.setItem('fh-ethogram-window', '10'); localStorage.setItem('fh-ethogram-flight-step', '\"airborne\"');"
                    "localStorage.setItem('fh-ethogram-flight-show', 'true'); localStorage.setItem('fh-ethogram-legs-card', 'false'); true")
            open_tab(page, fly)
            s = state(page)
            check("the bar counts the server's events, ◀ ▶ step through the airborne ones",
                  s["n"] == len(events) and s["step"] == len(airborne), (s["n"], len(events), s["step"], len(airborne)))
            # F from the start: the first airborne call
            press(page, "f")
            first = airborne[0]
            page.wait(f"document.querySelector('[data-eth-flight-here]')?.dataset.ethFlightHere === {json.dumps(key(fly, first))}", 20,
                      "F goes to the first airborne call")
            s = state(page)
            t = mt(first["start"])
            check("F: the cursor is at the call's start (ztClock, as the Leg events lane)", abs(s["cursor"] - t) <= 1.5 / fps,
                  (s["cursor"], t))
            check("F: the bar gives its call, p and times", s["call"] == "airborne" and f"p airborne {first['p_airborne']:.2f}" in s["text"]
                  and f"p tumbling {first['p_tumbling']:.2f}" in s["text"] and "ZT " in s["text"] and s["pos"] == 1, s["text"])
            # alignment: the candidate finder's own frame, through the server's locate, is where the lane draws it
            frame = origin + own_frame(first)
            loc = json.loads(get(base, f"/api/ethogram/{fly}/locate?frame_number={frame}"))
            check("alignment: the candidate's own frame is at the mark (within a frame)",
                  abs(loc["movie_time"] - t) <= 1.0 / fps + 1e-6 and abs(loc["zt"] - first["start"]) <= 0.0011,
                  (loc, t, first["start"]))
            w = max(3, (mt(first["end"]) - t) * (1600 / 10))
            px = lane_pixel(page, t, min(w - 1, max(3, w / 2)))
            check("the mark under the cursor is airborne blue", near(px, BLUE), px)
            page.js("document.querySelector('[data-eth-flight-strip]').scrollIntoView({block: 'center'}); true")
            time.sleep(0.3)
            page.shot(os.path.join(out, "flight_lane.png"))
            # hover
            x, y = lane_xy(page, t)
            page.c.send("Input.dispatchMouseEvent", {"type": "mouseMoved", "x": x + min(w / 2, 4), "y": y})
            time.sleep(0.5)
            tip = page.js("(() => { const d = document.querySelector('[data-eth-flight-tooltip]'); "
                          "return d ? [d.dataset.ethFlightTooltip, d.textContent] : null; })()")
            check("hovering the mark shows its tooltip: call, p, start – end", tip is not None and tip[0] == key(fly, first)
                  and "airborne" in tip[1] and "p airborne" in tip[1] and "p tumbling" in tip[1] and "–" in tip[1], tip)
            page.shot(os.path.join(out, "flight_hover.png"))
            page.c.send("Input.dispatchMouseEvent", {"type": "mouseMoved", "x": 5, "y": 5})
            # next / previous
            press(page, "f")
            s = state(page)
            check("F again: the next airborne call", s["here"] == key(fly, airborne[1]) and s["pos"] == 2, (s["here"], s["pos"]))
            press(page, "F", shift=True)
            check("Shift+F: back", state(page)["here"] == key(fly, first))
            page.tap("[data-action=eth-flight-next]")
            check("▶: the next one", state(page)["here"] == key(fly, airborne[1]))
            page.tap("[data-action=eth-flight-prev]")
            check("◀: back", state(page)["here"] == key(fly, first))
            # a labelled candidate, reached by its own frame number
            labelled = [e for e in events if (e["review"] or {}).get("verdict")]
            if labelled:
                lab = next((e for e in labelled if e["call"] == "airborne"), labelled[0])
                frame = origin + own_frame(lab)
                set_value(page, "form select", "frame_number")
                set_value(page, "form input", str(frame), "input")
                page.js("document.querySelector('form button[type=submit]').click(); true")
                time.sleep(1.5)
                s = state(page)
                tl = mt(lab["start"])
                check("Go to the candidate's own frame: the cursor is on its mark", abs(s["cursor"] - tl) <= 1.5 / fps, (s["cursor"], tl))
                check("…and the bar shows that candidate with the owner's label",
                      s["here"] == key(fly, lab) and s["label"] == lab["review"]["verdict"], (s["here"], s["label"]))
                # click on it selects it
                page.js("document.querySelector('[data-eth-flight-strip]').scrollIntoView({block: 'center'}); true")
                time.sleep(0.3)
                x, y = lane_xy(page, tl)
                for kind in ("mousePressed", "mouseReleased"):
                    page.c.send("Input.dispatchMouseEvent", {"type": kind, "x": x + 2, "y": y, "button": "left", "clickCount": 1})
                time.sleep(0.4)
                page.c.send("Input.dispatchMouseEvent", {"type": "mouseMoved", "x": x + 2, "y": y})
                time.sleep(0.5)
                check("click on the mark: selected, tooltip with the label", state(page)["here"] == key(fly, lab)
                      and lab["review"]["verdict"] in (page.js("document.querySelector('[data-eth-flight-tooltip]')?.textContent") or ""))
                page.shot(os.path.join(out, "flight_labelled.png"))
                page.c.send("Input.dispatchMouseEvent", {"type": "mouseMoved", "x": 5, "y": 5})
            else:
                check("a labelled candidate to look at", False, "none for this fly")
            # step through tumbling
            if tumbling:
                set_value(page, "[data-eth-flight-step]", "tumbling")
                s = state(page)
                check("step 'tumbling': ◀ ▶ count the tumbling calls", s["step"] == len(tumbling), (s["step"], len(tumbling)))
                press(page, "f")
                s = state(page)
                check("F: a tumbling call", s["call"] == "tumbling", s["call"])
                tt = s["cursor"]
                w = max(3, 0.08 * 160)
                check("its mark is vermillion", near(lane_pixel(page, tt, 3), VERMILLION), lane_pixel(page, tt, 3))
                page.shot(os.path.join(out, "flight_tumbling.png"))
                set_value(page, "[data-eth-flight-step]", "airborne")
            page.js("window.scrollTo(0, 0); true")
            time.sleep(0.3)
            page.shot(os.path.join(out, "flight_desktop.png"), full=True)

            # ── phone ──
            page = Page(chrome, base, PHONE, True)
            open_tab(page, fly)
            page.js("window.scrollTo(0, 0); true")
            page.tap("[data-action=eth-flight-next]")
            s = state(page)
            check("phone: ▶ goes to an airborne call with its details", s["call"] == "airborne" and "p airborne" in s["text"],
                  (s["call"], s["text"]))
            overflow = page.js("document.documentElement.scrollWidth - window.innerWidth")
            check("phone: no sideways overflow", overflow <= 1, overflow)
            page.js("document.querySelector('[data-eth-flight-events]').scrollIntoView({block: 'center'}); true")
            time.sleep(0.4)
            page.shot(os.path.join(out, "flight_phone.png"))
            # tap on the mark of the second airborne call (go there with ▶ first, then tap it)
            page.tap("[data-action=eth-flight-next]")
            target = state(page)["here"]
            t2 = state(page)["cursor"]
            page.tap("[data-action=eth-flight-prev]")
            page.js("document.querySelector('[data-eth-flight-strip]').scrollIntoView({block: 'center'}); true")
            time.sleep(0.3)
            x, y = lane_xy(page, t2)
            in_view = page.js(f"(() => {{ const [a, b] = document.querySelector('{ROOT}').dataset.ethogramView.split(',').map(Number);"
                              f" return {t2} >= a && {t2} <= b; }})()")
            if in_view:
                page.c.send("Input.dispatchTouchEvent", {"type": "touchStart", "touchPoints": [{"x": x + 1, "y": y}]})
                page.c.send("Input.dispatchTouchEvent", {"type": "touchEnd", "touchPoints": []})
                time.sleep(0.6)
                check("phone: a tap on a mark selects it", state(page)["here"] == target, (state(page)["here"], target))
            else:     # the phone's window is narrower than the gap between the two calls: tap the current one
                x, y = lane_xy(page, state(page)["cursor"])
                page.c.send("Input.dispatchTouchEvent", {"type": "touchStart", "touchPoints": [{"x": x + 1, "y": y}]})
                page.c.send("Input.dispatchTouchEvent", {"type": "touchEnd", "touchPoints": []})
                time.sleep(0.6)
                check("phone: a tap on a mark selects it", state(page)["call"] == "airborne", state(page)["call"])
            page.shot(os.path.join(out, "flight_phone_lane.png"))
        finally:
            chrome.close()
    print("ALL PASS" if not FAILED else f"{len(FAILED)} FAILED: {FAILED}")
    sys.exit(1 if FAILED else 0)


if __name__ == "__main__":
    main()
