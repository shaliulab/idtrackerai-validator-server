"""Review clips tab in headless Chrome, desktop and phone (iPhone 14 size, touch), against a SCRATCH server whose review
sets live outside ~/.config (refused otherwise: the test writes verdicts, then clears them, which the history keeps).

    python tests/browser/review_sets.py BASE_URL OUTDIR SET:ITEM [SET:ITEM ...]

For each SET:ITEM (an item whose clip is made, or is made on demand within 10 min): opens ?tab=review&set=&item=, waits
for the clip to play, checks the progress line ("N of M reviewed"), the groups in order, no sideways overflow on the
phone; presses Not OK with a note (keyboard X on the desktop, a tap on the phone), checks the badge, the counts, the
verdicts.csv line, the next item not reviewed opened; then goes back and clears it. Screenshots in OUTDIR; PASS / FAIL
lines, exit 1 on a failure. Login from $VALIDATOR_USERNAME / $VALIDATOR_PASSWORD is not handled: run the scratch
server without them."""
import base64
import csv
import io
import json
import os
import sys
import tempfile
import time
import urllib.request

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from idtrackerai_validator_server.pe_record import Chrome  # noqa: E402

PHONE = (390, 844)
DESKTOP = (1600, 1000)
IPHONE_UA = ("Mozilla/5.0 (iPhone; CPU iPhone OS 17_0 like Mac OS X) AppleWebKit/605.1.15 (KHTML, like Gecko) "
             "Version/17.0 Mobile/15E148 Safari/604.1")
FAILED = []


def check(name, ok, detail=""):
    print(("PASS " if ok else "FAIL ") + name + (f"  ({detail})" if detail != "" else ""), flush=True)
    if not ok:
        FAILED.append(name)


def get(base, path):
    with urllib.request.urlopen(base + path, timeout=30) as r:
        return r.read()


class Page:
    def __init__(self, chrome, base, size, phone):
        self.c, self.base, self.phone = chrome, base, phone
        chrome.send("Emulation.setDeviceMetricsOverride", {"width": size[0], "height": size[1],
                                                           "deviceScaleFactor": 2 if phone else 1, "mobile": phone})
        chrome.send("Emulation.setTouchEmulationEnabled", {"enabled": phone, "maxTouchPoints": 5 if phone else 1})
        chrome.send("Emulation.setUserAgentOverride", {"userAgent": IPHONE_UA if phone else "", "platform": ""})

    def js(self, code):
        return self.c.evaluate(code)

    def wait(self, code, timeout=30, what=""):
        end = time.time() + timeout
        while time.time() < end:
            try:
                v = self.js(code)
            except RuntimeError:
                v = None
            if v:
                return v
            time.sleep(0.25)
        raise TimeoutError(what or code)

    def open(self, path):
        self.c.send("Page.navigate", {"url": self.base + path})
        time.sleep(1)

    def shot(self, path, full=False):
        params = {"format": "png"}
        if full:
            w, h = self.js("[document.documentElement.scrollWidth, document.documentElement.scrollHeight]")
            params.update(captureBeyondViewport=True, clip={"x": 0, "y": 0, "width": w, "height": min(h, 6000), "scale": 1})
        data = self.c.send("Page.captureScreenshot", params)["data"]
        with open(path, "wb") as fh:
            fh.write(base64.b64decode(data))
        print("     screenshot", path, flush=True)

    def tap(self, selector):
        self.js(f"document.querySelector({json.dumps(selector)}).scrollIntoView({{block: 'center'}}); true")
        time.sleep(0.2)
        x, y = self.js(f"(() => {{ const r = document.querySelector({json.dumps(selector)}).getBoundingClientRect(); "
                       "return [r.x + r.width / 2, r.y + r.height / 2]; })()")
        if self.phone:
            self.c.send("Input.dispatchTouchEvent", {"type": "touchStart", "touchPoints": [{"x": x, "y": y}]})
            self.c.send("Input.dispatchTouchEvent", {"type": "touchEnd", "touchPoints": []})
        else:
            for kind in ("mousePressed", "mouseReleased"):
                self.c.send("Input.dispatchMouseEvent", {"type": kind, "x": x, "y": y, "button": "left", "clickCount": 1})
        time.sleep(0.4)

    def key(self, key, code, vk):
        self.js("document.activeElement && document.activeElement.blur(); true")
        for kind in ("rawKeyDown", "keyUp"):
            self.c.send("Input.dispatchKeyEvent", {"type": kind, "key": key, "code": code, "windowsVirtualKeyCode": vk})
        time.sleep(0.4)

    def type_note(self, text):
        self.tap("[data-rv-note]")
        self.js("document.querySelector('[data-rv-note]').select(); true")
        self.c.send("Input.insertText", {"text": text})
        time.sleep(0.3)


def one(page, base, out, set_id, item, label):
    sets = json.loads(get(base, "/api/review_sets"))
    s = next(x for x in sets["sets"] if x["id"] == set_id)
    before = s["counts"]
    page.open(f"/?tab=review&set={set_id}&item={item}")
    try:
        page.wait(f"document.querySelector('[data-rv-current]')?.dataset.rvCurrent === {json.dumps(item)}", 30, "item opened")
    except TimeoutError:
        page.shot(os.path.join(out, f"{set_id}_{item}_not_opened.png"))
        state = page.js("[location.href, document.querySelector('[data-review]')?.dataset.review, "
                        "document.querySelector('[data-rv-current]')?.dataset.rvCurrent]")
        raise TimeoutError(f"item {item} not opened: url, set, item shown = {state}")
    check(f"{label}: the link opens item {item}", True)
    t0 = time.time()
    page.wait("(() => { const v = document.querySelector('[data-rv-video]'); return v && v.readyState >= 2; })()", 600, "clip")
    check(f"{label}: the clip plays", True, f"{time.time() - t0:.1f} s")
    page.js("const v = document.querySelector('[data-rv-video]'); v.pause(); v.currentTime = 4.5; true")
    time.sleep(1.2)
    reviewed = before["ok"] + before["not_ok"]
    prog = page.js("document.querySelector('[data-rv-progress]')?.dataset.rvProgress")
    check(f"{label}: progress line", prog == f"{reviewed}/{s['items']}", prog)
    text = page.js("document.querySelector('.rv-progress-text').textContent")
    check(f"{label}: progress says '{reviewed} of {s['items']} reviewed'", f"{reviewed} of {s['items']} reviewed" in text, text)
    groups = page.js("[...document.querySelectorAll('[data-rv-group]')].map((g) => g.dataset.rvGroup)")
    detail = json.loads(get(base, f"/api/review_sets/{set_id}"))
    want = [g["id"] for g in detail["groups"] if any(i["group"] == g["id"] for i in detail["items"])]
    check(f"{label}: groups listed in the set's order", groups == want, groups)
    if page.phone:
        over = page.js("document.documentElement.scrollWidth - window.innerWidth")
        check(f"{label}: no sideways overflow on the phone", over <= 0, over)
        small = page.js("['[data-action=rv-ok]', '[data-action=rv-not-ok]'].map((s) => "
                        "Math.round(document.querySelector(s).getBoundingClientRect().height))")
        check(f"{label}: OK / Not OK at least 44 px high", min(small) >= 44, small)
    tag = "phone" if page.phone else "desktop"
    page.js("window.scrollTo(0, 0); true")
    page.shot(os.path.join(out, f"{set_id}_{item}_{tag}.png"))
    page.shot(os.path.join(out, f"{set_id}_{item}_{tag}_full.png"), full=True)

    # Not OK with a note
    note = f"browser test {tag} {int(time.time())}"
    page.type_note(note)
    if page.phone:
        page.tap("[data-action=rv-not-ok]")
    else:
        page.key("x", "KeyX", 88)
    page.wait(f"(() => {{ const r = document.querySelector('[data-rv-item=\"{item}\"]'); "
              "return r && r.dataset.rvStatusOf === 'not_ok'; })()", 15, "verdict saved")
    now = page.js("document.querySelector('[data-rv-current]').dataset.rvCurrent")
    check(f"{label}: Not OK saved, the next item not reviewed opened", now != item, now)
    time.sleep(0.5)
    top = page.js("Math.round(document.querySelector('[data-rv-current]').getBoundingClientRect().top)")
    check(f"{label}: the next item's card is in view", 0 <= top < page.js("window.innerHeight") / 2, top)
    rows = list(csv.DictReader(io.StringIO(get(base, f"/api/review_sets/{set_id}/verdicts.csv").decode())))
    row = next((r for r in rows if r["item"] == item), None)
    check(f"{label}: verdicts.csv has it with the note and the user", row is not None and row["verdict"] == "not_ok"
          and row["note"] == note and row["user"] != "", row)
    prog = page.js("document.querySelector('[data-rv-progress]').dataset.rvProgress")
    check(f"{label}: progress moved on", prog == f"{reviewed + 1}/{s['items']}", prog)
    page.shot(os.path.join(out, f"{set_id}_{item}_{tag}_after.png"))

    # back to it, clear
    page.tap(f"[data-rv-item=\"{item}\"]")
    page.wait(f"document.querySelector('[data-rv-current]').dataset.rvCurrent === {json.dumps(item)}", 10, "back")
    saved = page.js("document.querySelector('[data-rv-saved]').dataset.rvSaved")
    check(f"{label}: shows Not OK when opened again", saved == "not_ok", saved)
    page.js("[...document.querySelectorAll('.rv-linkbtn')].find((b) => b.textContent === 'clear').click(); true")
    page.wait(f"document.querySelector('[data-rv-item=\"{item}\"]').dataset.rvStatusOf === 'none'", 10, "cleared")
    after = next(x for x in json.loads(get(base, "/api/review_sets"))["sets"] if x["id"] == set_id)["counts"]
    check(f"{label}: cleared, counts as before", after == before, after)
    hist = json.loads(get(base, f"/api/review_sets/{set_id}/history?item={item}"))["lines"]
    check(f"{label}: history keeps both", [h["verdict"] for h in hist[-2:]] == ["not_ok", None], [h["verdict"] for h in hist[-2:]])


def main():
    if len(sys.argv) < 4:
        sys.exit(__doc__)
    base, out = sys.argv[1].rstrip("/"), sys.argv[2]
    folder = json.loads(get(base, "/api/review_sets"))["folder"]
    if folder.startswith(os.path.join(os.path.expanduser("~"), ".config")):
        sys.exit(f"refused: {folder} looks like the real review sets (run a scratch server with REVIEW_SETS set)")
    os.makedirs(out, exist_ok=True)
    pairs = [a.split(":", 1) for a in sys.argv[3:]]
    with tempfile.TemporaryDirectory() as work:
        chrome = Chrome(work)
        try:
            chrome.open_page()
            for phone in (False, True):
                page = Page(chrome, base, PHONE if phone else DESKTOP, phone)
                for set_id, item in pairs:
                    one(page, base, out, set_id, item, f"{'phone' if phone else 'desktop'} {set_id}:{item}")
        finally:
            chrome.close()
    print("ALL PASS" if not FAILED else f"{len(FAILED)} FAILED: {FAILED}")
    sys.exit(1 if FAILED else 0)


if __name__ == "__main__":
    main()
