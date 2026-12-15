"""Ethograms tab's leg events (LegEvents.js, /api/legs/keypoints) in headless Chrome, desktop and phone width, against a SCRATCH
server (refused when the loaded experiment is under /flyhostel_data: opening an event asks for its clip, which encodes missing
chunks of a partial movie into the fly's movie folder).

    python tests/browser/ethogram_leg_events.py BASE_URL OUTDIR FLY

FLY: a fly of the loaded experiment with leg events and an HLS movie. Desktop (1600x1000): the switcher bar counts the fly's events
as the server does, the "Leg events" strip is drawn under the ethogram, "." opens the first classified event after the cursor: the
ethogram is centred on it (card closed, the default: no card, the three lights give its calls; "Event card" then opens it),
its keypoint on the strip has the colour of its rejection call and the open outline, the clip plays in
place of the movie with the event shaded, the ethogram's cursor follows the clip, the predictions panel shows the server's side,
rejection, leg touch, partner touch (with "—" for an empty call), pose contact and review; "." / "," step forward and back; "only
rejections" and "only touches" (leg, partner) filter the events stepped through; a click on a keypoint opens that event; Supercut
plays the next event by itself after a fast forward. Phone (390x844, touch): the ▶ button opens an event, the panel is above the
ethogram, full width, the predictions under the clip, no sideways overflow. Screenshots in OUTDIR (leg_events_desktop.png,
leg_events_strip.png, leg_events_filtered.png, leg_events_6h.png, leg_events_phone.png, leg_events_phone_facts.png); PASS / FAIL lines, exit 1 on a
failure. Run the scratch server without $VALIDATOR_USERNAME / $VALIDATOR_PASSWORD."""
import json
import os
import sys
import tempfile
import time
import urllib.parse

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from review_sets import DESKTOP, PHONE, Page, check, get, FAILED  # noqa: E402
from idtrackerai_validator_server.pe_record import Chrome  # noqa: E402

ROOT = "[data-ethogram-fly]"
GREEN, GREY = (0, 158, 115), (140, 140, 140)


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
    page.wait("!!document.querySelector('[data-leg-strip]') && !!document.querySelector('[data-leg-events]')", 240, "leg events drawn")


def panel(page):
    return page.js("""(() => {
        const p = document.querySelector('[data-leg-panel]');
        if (!p) return null;
        const v = document.querySelector('[data-leg-video]');
        const val = (sel) => { const e = p.querySelector(sel); return e ? (e.dataset.value ?? e.textContent.trim()) : null; };
        const contact = {};
        for (const row of ['touch', 'partner']) {
          contact[row] = {};
          p.querySelectorAll(`tr[data-row=${row}] [data-contact]`).forEach((s) => { contact[row][s.dataset.contact] = s.dataset.value; });
        }
        const root = document.querySelector('[data-ethogram-fly]');
        return { key: p.dataset.legPanel, autoplay: p.dataset.legAutoplay,
                 side: p.querySelector('[data-leg-call=side]')?.textContent.trim(),
                 rejection: val('[data-leg-call=rejection]'), touch: val('[data-leg-call=touch]'), partner: val('[data-leg-call=partner]'),
                 partnerText: p.querySelector('[data-leg-call=partner] b')?.textContent.trim(),
                 review: p.querySelector('[data-leg-review]')?.dataset.legReview, contact,
                 shade: !!p.querySelector('[data-leg-shade]'), ff: !!p.querySelector('[data-leg-ff]'),
                 clip: p.querySelector('[data-clip-state]')?.dataset.clipState || null,
                 v: v ? v.currentTime : null, ready: v ? v.readyState : 0, paused: v ? v.paused : null,
                 cursor: root.dataset.ethogramCursor === '' ? null : Number(root.dataset.ethogramCursor),
                 view: root.dataset.ethogramView.split(',').map(Number),
                 shown: Number(document.querySelector('[data-leg-events]')?.dataset.legShown) }; })()""")


def strip_pixel(page, t):
    """[r, g, b] of the leg events strip at movie second t, in the middle row (the keypoint's body), or None outside the view"""
    return page.js(f"""(() => {{
        const c = document.querySelector('[data-leg-strip]');
        const root = document.querySelector('[data-ethogram-fly]');
        const [a, b] = root.dataset.ethogramView.split(',').map(Number);
        const x = ({t} - a) / (b - a) * c.clientWidth;
        if (x < 0 || x > c.clientWidth) return null;
        const k = c.width / c.clientWidth;
        const d = c.getContext('2d').getImageData(Math.round((x + 1.5) * k), Math.round(c.clientHeight / 2 - 4) * k, 1, 1).data;
        return [d[0], d[1], d[2]]; }})()""")


def near(rgb, want, tol=30):
    return rgb is not None and all(abs(a - b) <= tol for a, b in zip(rgb, want))


def expect(fly, e):
    """what the panel should show for the server's event e"""
    p = e["prediction"] or {}
    cv = lambda v: "" if v is None else str(v)       # noqa: E731
    c = e["contact"] or {}
    yn = lambda w: None if w is None else ("yes" if w["yes"] else "no")     # noqa: E731
    return {"key": key(fly, e), "side": p.get("side_call") or "—", "rejection": cv(p.get("rejection_call")),
            "touch": cv(p.get("touch_call")), "partner": cv(p.get("partner_touch_call")),
            "review": (e["review"] or {}).get("verdict") or "",
            "contact": {"touch": {w: yn((c.get("leg") or {}).get(w)) or "—" for w in ("before", "during", "after")},
                        "partner": {w: yn((c.get("partner") or {}).get(w)) or "—" for w in ("before", "during", "after")}}}


def same(fly, shown, e):
    want = expect(fly, e)
    got = {k: shown[k] for k in want}
    return got == want, (got, want)


def press(page, k):
    page.js("document.activeElement && document.activeElement.blur(); true")
    code = {".": "Period", ",": "Comma", "a": "KeyA"}[k]
    page.c.send("Input.dispatchKeyEvent", {"type": "keyDown", "key": k, "text": k, "code": code})
    page.c.send("Input.dispatchKeyEvent", {"type": "keyUp", "key": k, "code": code})
    time.sleep(0.5)


def tick(page, attr, on=True):
    page.js(f"(() => {{ const c = document.querySelector('[{attr}]'); if (c.checked !== {json.dumps(on)}) c.click(); }})(); true")
    time.sleep(0.4)


def select(page, attr, value):
    page.js(f"(() => {{ const s = document.querySelector('[{attr}]'); "
            f"const set = Object.getOwnPropertyDescriptor(HTMLSelectElement.prototype, 'value').set; "
            f"set.call(s, {json.dumps(value)}); s.dispatchEvent(new Event('change', {{bubbles: true}})); }})(); true")
    time.sleep(0.4)


def wait_playing(page, what):
    try:
        page.wait("(() => { const v = document.querySelector('[data-leg-video]'); return v && v.readyState >= 2 && !v.paused "
                  "&& v.currentTime > 0; })()", 120, what)
        return True
    except TimeoutError:
        return False


def main():
    if len(sys.argv) < 4:
        sys.exit(__doc__)
    base, out, fly = sys.argv[1].rstrip("/"), sys.argv[2], sys.argv[3]
    current = json.loads(get(base, "/api/current_experiment"))
    if os.path.realpath(current["basedir"]).startswith("/flyhostel_data") or current["basedir"].startswith("/flyhostel_data"):
        sys.exit(f"refused: {current['basedir']} is not a scratch copy")
    data = json.loads(get(base, "/api/legs/keypoints?fly=" + urllib.parse.quote(fly)))
    events = data["events"]
    scored = [e for e in events if e["scored"]]
    if len(scored) < 3:
        sys.exit(f"{fly} has {len(scored)} classified leg events: choose another fly")
    track = json.loads(get(base, f"/api/ethogram/{fly}/track"))
    zt_map = track.get("zt_map") or [[0, track["zt0"]], [1, track["zt0"] + 1]]

    def mt(zt):
        """movie s of a ZT s: /track's zt_map, as the client's ztClock.js (zt0 + t drifts: tests/test_zt_map.py)"""
        import numpy as np
        m = np.array(zt_map, dtype=float)
        if len(m) < 2 or zt < m[0, 1] or zt > m[-1, 1]:
            return zt - m[0, 1] + m[0, 0]
        return float(np.interp(zt, m[:, 1], m[:, 0]))
    os.makedirs(out, exist_ok=True)
    with tempfile.TemporaryDirectory() as work:
        chrome = Chrome(work)
        try:
            chrome.open_page()
            # ── desktop ──
            page = Page(chrome, base, DESKTOP, False)
            page.open("/")
            page.js("['fh-ethogram-legs-rejections', 'fh-ethogram-legs-touches', 'fh-ethogram-legs-population', "
                    "'fh-ethogram-legs-show'].forEach((k) => localStorage.removeItem(k));"
                    "localStorage.setItem('fh-ethogram-window', '300'); localStorage.setItem('fh-ethogram-legs-speed', '1');"
                    "localStorage.setItem('fh-ethogram-legs-pad', '1'); localStorage.setItem('fh-ethogram-legs-loop', 'true');"
                    "localStorage.setItem('fh-ethogram-legs-card', 'false'); true")
            open_tab(page, fly)
            n_all = page.js("Number(document.querySelector('[data-leg-events]').dataset.legEvents)")
            n_shown = page.js("Number(document.querySelector('[data-leg-events]').dataset.legShown)")
            check("the bar counts the fly's events as the server", n_all == len(events) and n_shown == len(scored),
                  (n_all, len(events), n_shown, len(scored)))
            # "." from the cursor (movie start): the first classified event
            first = scored[0]
            # card closed (the default): "." moves the cursor and the movie, the lights give the event's calls
            press(page, ".")
            page.wait(f"document.querySelector('[data-leg-indicators]')?.dataset.legIndicators === {json.dumps(key(fly, first))}", 20,
                      "lights on the first event")
            lights = page.js("Object.fromEntries([...document.querySelectorAll('[data-light]')].map(l => [l.dataset.light, l.dataset.value]))")
            want = {c: ("na" if (first.get("prediction") or {}).get(f) is None else "on" if first["prediction"][f] == 1 else "off")
                    for c, f in (("rejection", "rejection_call"), ("touch", "touch_call"), ("partner", "partner_touch_call"))}
            check("card closed: '.' opens no card, the lights give the event's three calls",
                  not page.js("!!document.querySelector('[data-leg-panel]')") and lights == want, (lights, want))
            check("card closed: the movie stays", page.js("!!document.querySelector('video:not([data-leg-video])')"))
            page.tap("[data-action=leg-card]")
            page.wait("!!document.querySelector('[data-leg-panel]')", 20, "panel opened")
            s = panel(page)
            ok, detail = same(fly, s, first)
            check("'.' opens the first classified event, with the server's predictions, contact and review", ok, detail)
            t = mt(first["start"])
            check("the ethogram window holds the event", s["view"][0] <= t <= s["view"][1], (s["view"], t))
            px = strip_pixel(page, t)
            want = GREEN if first["prediction"]["rejection_call"] == 1 else GREY
            check("its keypoint has the colour of its rejection call", near(px, want), (px, want))
            check("the clip plays", wait_playing(page, "clip plays"))
            s = panel(page)
            check("the event is shaded on the clip bar", s["shade"])
            time.sleep(1.5)
            s = panel(page)
            pad = 1
            check("the ethogram's cursor follows the clip", s["cursor"] is not None
                  and t - pad - 0.5 <= s["cursor"] <= mt(first["end"]) + pad + 0.5, (s["cursor"], t))
            page.js("document.querySelector('[data-leg-panel]').scrollIntoView({block: 'start'}); true")
            time.sleep(0.4)
            page.shot(os.path.join(out, "leg_events_desktop.png"), full=True)
            # the strip, zoomed on the events (tooltip of the open one)
            page.js("document.querySelector('[data-leg-strip]').scrollIntoView({block: 'center'}); true")
            time.sleep(0.3)
            x, y = page.js(f"(() => {{ const c = document.querySelector('[data-leg-strip]'); const r = c.getBoundingClientRect();"
                           f"const [a, b] = document.querySelector('{ROOT}').dataset.ethogramView.split(',').map(Number);"
                           f"return [r.x + ({t} - a) / (b - a) * r.width + 1, r.y + r.height / 2]; }})()")
            page.c.send("Input.dispatchMouseEvent", {"type": "mouseMoved", "x": x, "y": y})
            time.sleep(0.5)
            check("hovering a keypoint shows its tooltip", page.js("!!document.querySelector('[data-leg-tooltip]')"))
            page.shot(os.path.join(out, "leg_events_strip.png"))
            # next / previous
            press(page, ".")
            ok, detail = same(fly, panel(page), scored[1])
            check("'.' goes to the next event", ok, detail)
            press(page, ",")
            check("',' goes back", panel(page)["key"] == key(fly, first), panel(page)["key"])
            # filters
            rej = [e for e in scored if (e["prediction"] or {}).get("rejection_call") == 1]
            tick(page, "data-leg-only-rejections")
            check("only rejections: the count", panel(page)["shown"] == len(rej), (panel(page)["shown"], len(rej)))
            seen = []
            for _ in range(min(4, len(rej))):
                press(page, ".")
                seen.append(panel(page)["rejection"])
            check("only rejections: '.' steps through rejections only", seen and all(v == "1" for v in seen), seen)
            tick(page, "data-leg-only-touches")
            leg = [e for e in rej if e["prediction"].get("touch_call") == 1]
            check("only touches (leg): the count", panel(page)["shown"] == len(leg), (panel(page)["shown"], len(leg)))
            select(page, "data-leg-touch-kind", "partner")
            partner = [e for e in rej if e["prediction"].get("partner_touch_call") == 1]
            check("only touches (partner): the count", panel(page)["shown"] == len(partner), (panel(page)["shown"], len(partner)))
            if partner:
                page.tap("[data-action=leg-next]")
                page.tap("[data-action=leg-prev]")
                page.tap("[data-action=leg-next]")
                s = panel(page)
                check("the buttons step through partner touches", s["partner"] == "1" and s["rejection"] == "1", s)
            page.js("document.querySelector('[data-leg-strip]').scrollIntoView({block: 'center'}); true")
            time.sleep(0.4)
            page.shot(os.path.join(out, "leg_events_filtered.png"))
            tick(page, "data-leg-only-touches", False)
            tick(page, "data-leg-only-rejections", False)
            # 6 hours: many keypoints; a click on one other than the open one opens it
            page.js("[...document.querySelectorAll('.eth-zooms button')].find((b) => b.textContent === '6 h').click(); true")
            time.sleep(0.8)
            page.js("document.querySelector('[data-leg-strip]').scrollIntoView({block: 'center'}); true")
            time.sleep(0.4)
            page.shot(os.path.join(out, "leg_events_6h.png"))
            view = panel(page)["view"]
            open_key = panel(page)["key"]
            others = [e for e in scored if view[0] + 5 <= mt(e["start"]) <= view[1] - 5 and key(fly, e) != open_key]
            check("6 h window: several keypoints in view", len(others) >= 5, len(others))
            if others:
                # the one farthest from the others: alone under the pointer
                starts = sorted(e["start"] for e in scored)
                gap = lambda e: min([abs(e["start"] - s) for s in starts if s != e["start"]] or [1e9])   # noqa: E731
                target = max(others, key=gap)
                tt = mt(target["start"])
                x, y = page.js(f"(() => {{ const c = document.querySelector('[data-leg-strip]'); const r = c.getBoundingClientRect();"
                               f"const [a, b] = document.querySelector('{ROOT}').dataset.ethogramView.split(',').map(Number);"
                               f"return [r.x + ({tt} - a) / (b - a) * r.width + 1, r.y + r.height / 2]; }})()")
                for kind in ("mousePressed", "mouseReleased"):
                    page.c.send("Input.dispatchMouseEvent", {"type": kind, "x": x, "y": y, "button": "left", "clickCount": 1})
                time.sleep(0.6)
                ok, detail = same(fly, panel(page), target)
                check("a click on a keypoint opens that event", ok, detail)
            page.js("[...document.querySelectorAll('.eth-zooms button')].find((b) => b.textContent === '5 min').click(); true")
            time.sleep(0.4)
            # supercut: open the first event, then 'a': the next one opens by itself after a fast forward
            press(page, ",")
            press(page, ",")
            press(page, ",")
            start_key = panel(page)["key"]
            i = [key(fly, e) for e in scored].index(start_key)
            press(page, "a")
            check("supercut on", panel(page)["autoplay"] == "1")
            ff = False
            t_end = time.time() + 90
            while time.time() < t_end and panel(page)["key"] == start_key:
                ff |= panel(page)["ff"]
                time.sleep(0.1)
            check("supercut: the next event opens by itself", panel(page)["key"] == key(fly, scored[i + 1]),
                  (panel(page)["key"], key(fly, scored[i + 1])))
            check("supercut: a fast forward between the events", ff)
            check("supercut: it plays", wait_playing(page, "supercut plays"))
            press(page, "a")
            check("supercut off", panel(page)["autoplay"] == "0")
            page.tap("[data-action=leg-close]")
            check("✕ closes the event: the movie is back", not page.js("!!document.querySelector('[data-leg-panel]')")
                  and page.js("!!document.querySelector('video:not([data-leg-video])')"))

            # ── phone ──
            page = Page(chrome, base, PHONE, True)
            open_tab(page, fly)
            page.tap("[data-action=leg-next]")
            page.tap("[data-action=leg-card]")         # ✕ above switched the card off
            page.wait("!!document.querySelector('[data-leg-panel]')", 20, "phone: panel opened")
            geo = page.js("""(() => { const a = document.querySelector('[data-leg-panel]').getBoundingClientRect();
                const b = document.querySelector('.eth-card').getBoundingClientRect();
                const v = document.querySelector('.lk-clip').getBoundingClientRect();
                const f = document.querySelector('.lk-facts').getBoundingClientRect();
                return {above: a.bottom <= b.top + 1, width: a.width, vw: window.innerWidth, factsUnder: f.top >= v.bottom - 1,
                        overflow: document.documentElement.scrollWidth - window.innerWidth}; })()""")
            check("phone: the event is above the ethogram, full width", geo["above"] and geo["width"] > geo["vw"] - 40, geo)
            check("phone: the predictions are under the clip", geo["factsUnder"], geo)
            check("phone: no sideways overflow", geo["overflow"] <= 1, geo["overflow"])
            check("phone: the clip plays", wait_playing(page, "phone clip plays"))
            page.js("document.querySelector('[data-leg-panel]').scrollIntoView({block: 'start'}); true")
            time.sleep(0.5)
            page.shot(os.path.join(out, "leg_events_phone.png"))
            page.js("document.querySelector('.lk-facts').scrollIntoView({block: 'start'}); true")
            time.sleep(0.5)
            page.shot(os.path.join(out, "leg_events_phone_facts.png"))
        finally:
            chrome.close()
    print("ALL PASS" if not FAILED else f"{len(FAILED)} FAILED: {FAILED}")
    sys.exit(1 if FAILED else 0)


if __name__ == "__main__":
    main()
