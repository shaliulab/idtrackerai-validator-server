"""Two browser tabs on two experiments at once (views.py): headless Chrome, a private server on SCRATCH COPIES.

    python tests/browser/two_views.py VIDEOS EXPERIMENT_A FRAME_A EXPERIMENT_B FRAME_B WORKDIR [--phone]

VIDEOS: a folder laid out as $FLYHOSTEL_VIDEOS holding the copies (refused under /flyhostel_data); the two experiments
should have a different number of flies (each tracking answer is checked against its tab's). Checks, printing PASS / FAIL:
1. tab 1 opens A, then tab 2 opens B (links ?tab=group_viewer&experiment=…&frame=…): each shows its own, two view ids;
2. both step 20 s forward at the same time (key 5, 20 times each, interleaved): every tracking answer each tab got is
   of its experiment, each ends 20 s after where it started, the frame each shows is its experiment's (not the other's);
3. /api/current_experiment answers per tab; a request without view id gets the last experiment loaded (B);
4. tab 1 reloaded keeps A and its frame; a new tab (tab 3) starts with B, the experiment this browser loaded last; a load in tab 3
   leaves tabs 1 and 2 as they were.
Screenshots of both tabs in WORKDIR."""
import base64
import hashlib
import json
import os
import sys
import time
import urllib.request

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from idtrackerai_validator_server.experiments import to_flat, to_relpath  # noqa: E402

PHONE = "--phone" in sys.argv
args = [a for a in sys.argv[1:] if not a.startswith("--")]
VIDEOS, EXP_A, FRAME_A, EXP_B, FRAME_B, WORK = (os.path.abspath(args[0]), args[1], int(args[2]), args[3], int(args[4]),
                                                os.path.abspath(args[5]))
if os.path.realpath(VIDEOS).startswith("/flyhostel_data"):
    sys.exit("refused: VIDEOS is under /flyhostel_data (use a scratch copy)")
os.makedirs(WORK, exist_ok=True)
os.environ["FLYHOSTEL_VIDEOS"] = VIDEOS
REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
os.environ["PYTHONPATH"] = REPO + os.pathsep + os.environ.get("PYTHONPATH", "")

from idtrackerai_validator_server.pe_record import Chrome, private_server  # noqa: E402

VIEW = (390, 844) if PHONE else (1600, 1000)
STEPS = 20
results = []
# tracking answers and frame numbers each tab received
RECORD = """(() => { window.__got = []; const open = XMLHttpRequest.prototype.open, send = XMLHttpRequest.prototype.send;
  XMLHttpRequest.prototype.open = function (m, u, ...r) { this.__url = u; return open.call(this, m, u, ...r); };
  XMLHttpRequest.prototype.send = function (b) {
    this.addEventListener('load', () => { const u = String(this.__url || '');
      if (u.includes('/api/tracking/')) { try { const d = JSON.parse(typeof this.response === 'string' ? this.response : JSON.stringify(this.response));
        window.__got.push([u, d.number_of_animals, (d.tracking_data || []).length]); } catch (e) { window.__got.push([u, 'unreadable']); } } });
    return send.call(this, b); }; })()"""
FN = "Number(document.querySelector('.viewer-nav .frame-jump input, .frame-jump input')?.value)"
CANVAS = "document.querySelector('.viewer-frame canvas')"
PICKER = "(document.querySelector('.exp-picker')?.textContent || '')"


def check(name, ok, detail=""):
    results.append(bool(ok))
    print(("PASS " if ok else "FAIL ") + name + (f": {detail}" if detail else ""), flush=True)


def get(base, path):
    with urllib.request.urlopen(base + path, timeout=300) as r:
        return json.loads(r.read())


class Tab:
    """One page of the browser, its own DevTools session"""

    def __init__(self, c, base, target=None):
        self.c, self.base = c, base
        if target is None:
            target = next(t for t in c.send("Target.getTargets", session=False)["targetInfos"] if t["type"] == "page")["targetId"]
        self.sid = c.send("Target.attachToTarget", {"targetId": target, "flatten": True}, session=False)["sessionId"]
        self.send("Page.enable")
        self.send("Runtime.enable")
        if PHONE:
            self.send("Emulation.setDeviceMetricsOverride", {"width": 390, "height": 844, "deviceScaleFactor": 3, "mobile": True})
            self.send("Emulation.setTouchEmulationEnabled", {"enabled": True, "maxTouchPoints": 5})
        else:
            self.send("Emulation.setDeviceMetricsOverride", {"width": VIEW[0], "height": VIEW[1], "deviceScaleFactor": 1, "mobile": False})
        self.send("Page.addScriptToEvaluateOnNewDocument", {"source": RECORD})
        self.send("Page.addScriptToEvaluateOnNewDocument", {"source":
            "if (location.protocol.startsWith('http')) { localStorage.setItem('fh-console-open', 'false'); }"})

    @classmethod
    def new(cls, c, base):
        target = c.send("Target.createTarget", {"url": "about:blank"}, session=False)["targetId"]
        return cls(c, base, target)

    def send(self, method, params=None, timeout=60):
        self.c.session = self.sid
        return self.c.send(method, params, timeout=timeout)

    def js(self, code):
        self.c.session = self.sid
        return self.c.evaluate(code, await_promise=True)

    def wait(self, js, what="", timeout=180):
        t0 = time.time()
        while time.time() - t0 < timeout:
            v = self.js(js)
            if v:
                return v
            time.sleep(0.2)
        raise TimeoutError(what or js)

    def go(self, path):
        self.send("Page.navigate", {"url": self.base + path})
        time.sleep(0.5)

    def viewer(self, frame=None, what="Group viewer"):
        cond = f"{CANVAS} && {CANVAS}.width > 100" + (f" && {FN} === {frame}" if frame is not None else f" && {FN} > 0")
        self.wait(cond, what)
        # the frame itself is drawn (dark pixels in its middle row)
        self.wait(f"(() => {{ const k = {CANVAS}, d = k.getContext('2d').getImageData(0, k.height >> 1, k.width, 1).data;"
                  " let n = 0; for (let i = 0; i < d.length; i += 4) n += d[i + 3] > 0 && d[i] < 200; return n > 20; })()", what)
        time.sleep(1.0)

    def shot(self, name):
        self.send("Page.bringToFront")
        time.sleep(0.6)
        data = self.send("Page.captureScreenshot", {"format": "png"})
        path = os.path.join(WORK, name + ("_phone" if PHONE else "_desktop") + ".png")
        with open(path, "wb") as handle:
            handle.write(base64.b64decode(data["data"]))
        print("screenshot", path, flush=True)

    def view_id(self):
        return self.js("sessionStorage.getItem('fh-view-id')")

    def api(self, path, view=None):
        """GET through the page with its view id (or another one)"""
        vid = view or self.view_id()
        return self.js(f"fetch({json.dumps(path)}, {{headers: {{'X-Validator-View': {json.dumps(vid)}}}}}).then((r) => r.json())")

    def api_text(self, path):
        return self.js(f"fetch({json.dumps(path)}, {{headers: {{'X-Validator-View': {json.dumps(self.view_id())}}}}}).then((r) => r.text())")

    def image_hash(self, frame, view=None):
        vid = view or self.view_id()
        return self.js(f"fetch('/api/frame/{frame}?view={vid}').then((r) => r.arrayBuffer())"
                       ".then((b) => crypto.subtle.digest('SHA-256', b)).then((h) => [...new Uint8Array(h)].join(','))")


def animals(experiment):
    return int(experiment.split("/")[1].rstrip("X")) if "/arenas/" not in experiment else None


def main():
    a, b = to_relpath(EXP_A), to_relpath(EXP_B)
    na, nb = animals(a), animals(b)
    with private_server(a, WORK) as base:
        c = Chrome(WORK, viewport=VIEW)
        try:
            t1 = Tab(c, base)
            t2 = Tab.new(c, base)
            t1.go(f"/?tab=group_viewer&experiment={to_flat(a)}&frame={FRAME_A}")
            t1.viewer(FRAME_A, "tab 1 on A")
            t2.go(f"/?tab=group_viewer&experiment={to_flat(b)}&frame={FRAME_B}")
            t2.viewer(FRAME_B, "tab 2 on B")
            v1, v2 = t1.view_id(), t2.view_id()
            check("two tabs, two view ids", v1 and v2 and v1 != v2, f"{v1} {v2}")
            check("tab 1 shows A", to_flat(a) in t1.js(PICKER) or a in t1.js(PICKER), t1.js(PICKER)[:80])
            check("tab 2 shows B", to_flat(b) in t2.js(PICKER) or b in t2.js(PICKER), t2.js(PICKER)[:80])
            check("tab 1 still on its frame after tab 2 loaded B", t1.js(FN) == FRAME_A, t1.js(FN))
            rate_a, rate_b = float(t1.api_text("/api/framerate")), float(t2.api_text("/api/framerate"))
            for t in (t1, t2):
                t.js("window.__got = []; true")
            # both step forward at the same time
            stepping = ("(async () => { window.__stepped = 0; for (let i = 0; i < %d; i++) {"
                        " document.activeElement?.blur(); document.body.dispatchEvent(new KeyboardEvent('keydown', {key: '5', code: 'Digit5', bubbles: true}));"
                        " window.__stepped++; await new Promise((r) => setTimeout(r, 120)); } })(); true" % STEPS)
            t1.js(stepping)
            t2.js(stepping)
            t1.wait(f"window.__stepped === {STEPS}", "tab 1 stepped", 60)
            t2.wait(f"window.__stepped === {STEPS}", "tab 2 stepped", 60)
            time.sleep(3)
            f1, f2 = t1.js(FN), t2.js(FN)
            fr_a = t1.api("/api/frame_range")
            fr_b = t2.api("/api/frame_range")
            check(f"each tab moved {STEPS} s forward", f1 == FRAME_A + STEPS * round(rate_a) and f2 == FRAME_B + STEPS * round(rate_b),
                  f"A {FRAME_A} -> {f1} ({rate_a} fps), B {FRAME_B} -> {f2} ({rate_b} fps)")
            got1, got2 = t1.js("window.__got"), t2.js("window.__got")
            bad1 = [g for g in got1 if g[1] != na]
            bad2 = [g for g in got2 if g[1] != nb]
            check(f"every tracking answer of tab 1 is A's ({na} flies)", got1 and not bad1, f"{len(got1)} answers, wrong {bad1[:3]}")
            check(f"every tracking answer of tab 2 is B's ({nb} flies)", got2 and not bad2, f"{len(got2)} answers, wrong {bad2[:3]}")
            t1.viewer(f1, "tab 1 drawn")
            t2.viewer(f2, "tab 2 drawn")
            h1_own, h1_other = t1.image_hash(f1), t1.image_hash(f1, v2)
            h2_own, h2_other = t2.image_hash(f2), t2.image_hash(f2, v1)
            check("the frame of tab 1 is A's, not B's", h1_own != h1_other)
            check("the frame of tab 2 is B's, not A's", h2_own != h2_other)
            cur1, cur2 = t1.api("/api/current_experiment"), t2.api("/api/current_experiment")
            check("/api/current_experiment per tab", cur1["experiment"] == a and cur2["experiment"] == b,
                  f"{cur1['experiment']} / {cur2['experiment']}")
            check("frame ranges per tab", fr_a.get("chunksize") and fr_b.get("max_frame") != fr_a.get("max_frame"),
                  f"A {fr_a.get('min_frame')}-{fr_a.get('max_frame')}, B {fr_b.get('min_frame')}-{fr_b.get('max_frame')}")
            check("no view id: the last loaded (B)", get(base, "/api/current_experiment")["experiment"] == b)
            t1.shot("two_views_tab1")
            t2.shot("two_views_tab2")
            # reload keeps the tab's experiment
            t1.send("Page.reload")
            time.sleep(1)
            t1.viewer(f1, "tab 1 after reload, on its frame")
            check("tab 1 reloaded: same view, still A, same frame", t1.view_id() == v1 and t1.api("/api/current_experiment")["experiment"] == a
                  and (to_flat(a) in t1.js(PICKER) or a in t1.js(PICKER)), t1.js(PICKER)[:80])
            check("tab 2 untouched by the reload", t2.api("/api/current_experiment")["experiment"] == b and t2.js(FN) == f2)
            # a new tab: the experiment this browser loaded last
            t3 = Tab.new(c, base)
            t3.go("/?tab=group_viewer")
            t3.viewer(None, "tab 3")
            v3 = t3.view_id()
            check("a new tab gets its own view", v3 not in (v1, v2), v3)
            check("a new tab starts with the experiment this browser loaded last (B)",
                  t3.api("/api/current_experiment")["experiment"] == b, t3.js(PICKER)[:80])
            t3.go(f"/?tab=group_viewer&experiment={to_flat(a)}&frame={FRAME_A}")
            t3.viewer(FRAME_A, "tab 3 on A")
            check("a load in tab 3 leaves tab 2 on B", t2.api("/api/current_experiment")["experiment"] == b)
            views = get(base, "/api/views")
            check("one open experiment each, shared", sorted(o["experiment"] for o in views["open"]) == sorted({a, b}),
                  [o["experiment"] for o in views["open"]])
        finally:
            c.close()
    print(f"{sum(results)} of {len(results)} checks passed", flush=True)
    sys.exit(0 if all(results) else 1)


if __name__ == "__main__":
    main()
