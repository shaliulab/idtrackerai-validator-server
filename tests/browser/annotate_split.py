"""Annotate tab in headless Chrome: "Split merged flies" (continuity v2) on a SCRATCH COPY of an experiment.

    python tests/browser/annotate_split.py VIDEOS EXPERIMENT WORKDIR FRAME [--phone]

VIDEOS: a folder laid out as $FLYHOSTEL_VIDEOS holding the copy, as annotate_accept_easy.py (refused under
/flyhostel_data). FRAME: not saved, in a scene, where two flies are one blob the tracker splits, as in the frame after it.
SCENE_SCORER_DIR may hold the models (kept apart from the live ones). --phone: only the screenshots, on a 390 x 844
touch screen. Screenshots in WORKDIR. Checks, printing PASS / FAIL lines:
1. the box is off and grayed out with Continuity v1, off with v2 (the default), and ticking it is kept after a reload;
2. the frame then has the server's split boxes, one linked to the blob's fragment, the other marked f<n>x;
3. a label changed on the linked box is carried to the next frames (Carry labels) and nothing is written meanwhile;
4. Accept easy shows and asks for the split proposals; the pre-download asks for and opens them."""
import json
import os
import sqlite3
import sys
import time
import urllib.request

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from idtrackerai_validator_server.experiments import to_flat, to_relpath  # noqa: E402

PHONE = "--phone" in sys.argv
args = [a for a in sys.argv[1:] if not a.startswith("--")]
VIDEOS, EXP, WORK, FRAME = os.path.abspath(args[0]), args[1], os.path.abspath(args[2]), int(args[3])
if os.path.realpath(VIDEOS).startswith("/flyhostel_data"):
    sys.exit("refused: VIDEOS is under /flyhostel_data (use a scratch copy)")
os.makedirs(WORK, exist_ok=True)
os.environ["FLYHOSTEL_VIDEOS"] = VIDEOS
for var, sub in (("CONTINUITY_CACHE_DIR", "continuity"), ("ANNOTATE_PACK_CACHE", "pack"), ("QC_CACHE_DIR", "qc")):
    os.environ[var] = os.path.join(WORK, sub)
os.environ.setdefault("SCENE_SCORER_DIR", os.path.join(WORK, "scorer"))
for var in ("ANNOTATE_EASY_METHOD", "ANNOTATE_CONTINUITY_VERSION", "ANNOTATE_SPLIT_MERGED"):
    os.environ.pop(var, None)
REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
os.environ["PYTHONPATH"] = REPO + os.pathsep + os.environ.get("PYTHONPATH", "")

from idtrackerai_validator_server.pe_record import Chrome, private_server  # noqa: E402

FLAT = to_flat(EXP)
SIDECAR = os.path.join(VIDEOS, to_relpath(EXP), "flyhostel", "validation", "validator_annotations.db")
if os.path.realpath(SIDECAR).startswith("/flyhostel_data"):
    sys.exit("refused: the sidecar resolves under /flyhostel_data")
VIEW = (390, 844) if PHONE else (1600, 1000)
results = []
# every request the page sends, kept to look at (and no "leave the page?" question: it would block the navigation)
RECORD = """(() => { window.addEventListener('beforeunload', (e) => e.stopImmediatePropagation(), true); window.__sent = []; const open = XMLHttpRequest.prototype.open, send = XMLHttpRequest.prototype.send;
  XMLHttpRequest.prototype.open = function (m, u, ...r) { this.__req = [m.toUpperCase(), u]; return open.call(this, m, u, ...r); };
  XMLHttpRequest.prototype.send = function (b) { window.__sent.push([...this.__req, typeof b === 'string' ? b : null]); return send.call(this, b); }; })()"""


def check(name, ok, detail=""):
    results.append(bool(ok))
    print(("PASS " if ok else "FAIL ") + name + (f": {detail}" if detail else ""), flush=True)


def get(base, path):
    with urllib.request.urlopen(base + path, timeout=300) as r:
        return json.loads(r.read())


def content():
    """The whole annotations database, to see that nothing was written"""
    with sqlite3.connect(f"file:{SIDECAR}?mode=ro", uri=True) as con:
        return {t: con.execute(f"SELECT * FROM {t} ORDER BY rowid").fetchall()
                for (t,) in con.execute("SELECT name FROM sqlite_master WHERE type = 'table'").fetchall()}


class Page:
    def __init__(self, c, base):
        self.c, self.base = c, base

    def js(self, code):
        return self.c.evaluate(code, await_promise=True)

    def wait(self, js, what="", timeout=180):
        t0 = time.time()
        while time.time() - t0 < timeout:
            v = self.js(js)
            if v:
                return v
            time.sleep(0.2)
        raise TimeoutError(what or js)

    def open(self, frame):
        self.c.send("Page.navigate", {"url": f"{self.base}/?tab=annotate&experiment={FLAT}&frame={frame}"})
        time.sleep(0.5)
        self.ready(frame)

    def ready(self, frame):
        self.wait(f"(() => {{ const s = document.querySelector('section.bx-view'); return s && s.dataset.frame === '{frame}' "
                  "&& s.dataset.ready === '1'; })()", f"frame {frame}")

    def key(self, key, code=None, shift=False):
        self.js("document.activeElement?.blur(); window.dispatchEvent(new KeyboardEvent('keydown', "
                f"{{key: {json.dumps(key)}, code: {json.dumps(code or key)}, shiftKey: {json.dumps(shift)}, bubbles: true}})); true")

    def header(self):
        return self.js("document.querySelector('section.bx-view header').textContent")

    def rows(self):
        """[label, fragment cell] of the boxes table"""
        return self.js("[...document.querySelectorAll('.bx-table tbody tr, .sl-side table tbody tr')].map((r) => "
                       "[...r.cells].map((c) => c.textContent.trim()))")

    def shot(self, name):
        import base64
        data = self.c.send("Page.captureScreenshot", {"format": "png"})
        path = os.path.join(WORK, name + ("_phone" if PHONE else "_desktop") + ".png")
        with open(path, "wb") as handle:
            handle.write(base64.b64decode(data["data"]))
        print("screenshot", path, flush=True)


BOX = "document.querySelector('[data-annotate-option=split] input')"


def chrome(base):
    c = Chrome(WORK, viewport=VIEW)
    c.open_page(VIEW)
    if PHONE:
        c.send("Emulation.setDeviceMetricsOverride", {"width": 390, "height": 844, "deviceScaleFactor": 3, "mobile": True})
        c.send("Emulation.setTouchEmulationEnabled", {"enabled": True, "maxTouchPoints": 5})
        c.send("Emulation.setEmulatedMedia", {"features": [{"name": "pointer", "value": "coarse"}]})
    c.send("Page.addScriptToEvaluateOnNewDocument", {"source": RECORD})
    c.send("Page.addScriptToEvaluateOnNewDocument", {"source":      # room for the frame in the screenshots
        "if (location.protocol.startsWith('http')) { for (const k of ['fh-annotate-queue-open', 'fh-console-open']) localStorage.setItem(k, 'false'); }"})
    return c


def main():
    with private_server(to_relpath(EXP), WORK) as base:
        c = chrome(base)
        p = Page(c, base)
        try:
            p.open(FRAME)
            if PHONE:
                p.js("localStorage.setItem('fh-annotate-continuity', '2'); localStorage.setItem('fh-annotate-split', '1'); true")
                p.open(FRAME)
                time.sleep(1)
                p.js("document.querySelector('section.bx-view').scrollIntoView(); true")
                time.sleep(0.5)
                p.shot("split_frame")
                p.js(f"{BOX}.closest('label').scrollIntoView({{block: 'center'}}); true")
                time.sleep(0.5)
                p.shot("split_option")
                over = p.js("document.documentElement.scrollWidth - document.documentElement.clientWidth")
                check("no sideways scroll", over <= 0, over)
                return
            p.js("localStorage.setItem('fh-annotate-continuity', '1'); localStorage.removeItem('fh-annotate-split'); true")
            p.open(FRAME)
            check("off and grayed out with v1", p.js(f"{BOX}.disabled && !{BOX}.checked"))
            check("v1 kept in this browser: said", p.js("document.querySelector('[data-annotate-mode-note]')?.dataset.annotateModeNote") == "1",
                  p.js("document.querySelector('[data-annotate-mode-note]')?.textContent"))
            p.js("document.querySelector('[data-action=annotate-default-proposals]').click(); true")
            p.wait(f"{BOX}.checked && document.querySelector('[data-annotate-option=continuity] select').value === '2'", "the default back")
            check("Use the default: v2 with merged flies split, nothing kept in the browser",
                  p.js("localStorage.getItem('fh-annotate-continuity') === null && localStorage.getItem('fh-annotate-split') === null "
                       "&& !document.querySelector('[data-annotate-mode-note]')"))
            p.open(FRAME)
            check("on with v2 by default", p.js(f"!{BOX}.disabled && {BOX}.checked"))
            p.js("localStorage.setItem('fh-annotate-split', '0'); true")
            p.open(FRAME)
            check("off in this browser: said", p.js(f"!{BOX}.checked && !!document.querySelector('[data-annotate-mode-note]')"))
            p.shot("split_off")
            plain = p.rows()
            before = content()
            p.js(f"{BOX}.click(); true")
            p.wait("/merged flies split/.test(document.querySelector('section.bx-view header').textContent)", "split proposal")
            p.ready(FRAME)
            check("kept in the browser", p.js("localStorage.getItem('fh-annotate-split')") == "1")
            p.open(FRAME)
            check("still on after a reload", p.js(f"{BOX}.checked") and "merged flies split" in p.header(), p.header()[:120])
            data = get(base, f"/api/annotate/frame/{FRAME}?continuity=2&split=1")
            linked = [b for b in data["boxes"] if b.get("fragment") is not None]
            check("the server gives one linked half per split blob", linked, [(b["label"], b["fragment"]) for b in linked])
            half = linked[0]
            rows = p.rows()
            frags = {r[0].lstrip("⟼↳ "): r[2] for r in rows if len(r) > 2}
            check("boxes as the server's", len(rows) == len(data["boxes"]) and rows != plain, f"{len(rows)} boxes")
            check("the linked box shows the blob's fragment", frags.get(half["label"]) == str(half["fragment"]), frags)
            p.shot("split_on")
            # its label changed: carried along the fragment
            i = next(k for k, b in enumerate(data["boxes"]) if b is half)
            nxt = [get(base, f"/api/annotate/frame/{FRAME + d}?continuity=2&split=1") for d in (1, 2, 3)]
            follows = [d for d, v in zip((1, 2, 3), nxt) if any(b.get("fragment") == half["fragment"] for b in v["boxes"])]
            p.js(f"document.querySelectorAll('.sl-side table tbody tr')[{i}].click(); true")
            time.sleep(0.2)
            other = next(b["label"] for b in data["boxes"] if b["label"] and "merged with" in (b.get("note") or "") and b is not half)
            p.key(other, f"Digit{other}" if len(other) == 1 else None) if len(other) == 1 else \
                p.js(f"[...document.querySelectorAll('.bx-labels .bx-label')].find((b) => b.textContent === '{other}').click(); true")
            p.wait("document.querySelectorAll('.bx-strip .bx-carried').length > 0", "labels carried", 60)
            time.sleep(1.5)
            p.shot("split_carried")
            p.js("[...document.querySelectorAll('section.bx-view header button')].find((b) => b.textContent === '▶').click(); true")
            p.ready(FRAME + 1)
            time.sleep(0.5)
            now = {r[2]: r[0].lstrip("⟼↳ ") for r in p.rows() if len(r) > 2}
            check("the change reaches the next frame through the link", follows and now.get(str(half["fragment"])) == other,
                  f"fragment {half['fragment']}: {half['label']} -> {now.get(str(half['fragment']))}")
            # leaving the edited frame saved it, and only it
            time.sleep(1)
            after = content()
            new = {r[0] for r in after["frames"]} - {r[0] for r in before["frames"]}
            check("only the frame edited was saved", new == {FRAME}, sorted(new))
            kept = [r for r in after["boxes"] if r[0] == FRAME and r[-1] is not None]
            check("its link was saved", len(kept) == len(linked), kept)
            # Accept easy and the pre-download ask for the same proposals
            p.open(FRAME)
            sent = "window.__sent.map((r) => r.join(' '))"
            p.wait("!!document.querySelector('[data-action=accept-easy-open]') && "
                   "!document.querySelector('[data-action=accept-easy-open]').disabled", "easy scenes of the split proposals", 1800)
            p.js("document.querySelector('[data-action=accept-easy-open]').click(); true")
            p.wait("!!document.querySelector('[data-ae-preview] canvas') && document.querySelector('[data-ae-preview] canvas').width > 0", "preview")
            p.wait("/merged flies split/.test(document.querySelector('.ae-legend').textContent)", "split preview")
            check("Accept easy previews the split proposals", "merged flies split" in p.js("document.querySelector('.ae-dialog header').textContent"),
                  p.js("document.querySelector('.ae-dialog header').textContent"))
            easy = get(base, "/api/annotate/scenes?continuity=2&split=1")["easy"]["scenes"]
            rows = {int(k) for k in p.js("[...document.querySelectorAll('[data-ae-row]')].map((r) => r.dataset.aeRow)")}
            one = next((int(k) for k, why in easy.items() if "split in two" in why and int(k) in rows), min(rows))
            p.js(f"window.confirm = () => true; document.querySelector('[data-ae-row=\"{one}\"]').scrollIntoView({{block: 'center'}}); "
                 f"document.querySelector('[data-ae-row=\"{one}\"] td:last-child').click(); true")
            p.wait(f"document.querySelector('[data-ae-preview=\"{one}\"] canvas')?.width > 0", "preview of the split scene")
            length = next(s["length"] for s in get(base, "/api/annotate/scenes")["scenes"] if s["start"] == one)
            shown = {f: get(base, f"/api/annotate/frame/{f}?continuity=2&split=1") for f in range(one, one + length)}
            at = next(f for f, d in shown.items() if d["source"] != "saved" and any(b.get("fragment") is not None for b in d["boxes"]))
            p.js("(() => { const r = document.querySelector('[data-ae-preview] input[type=range]'); "
                 f"Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value').set.call(r, '{at}'); "
                 "r.dispatchEvent(new Event('input', {bubbles: true})); })(); true")
            time.sleep(1)
            p.wait("/merged flies split proposal/.test(document.querySelector('.ae-legend').textContent)", "a split frame in the preview")
            time.sleep(1.5)
            p.shot("split_accept_easy")
            p.js(f"""[...document.querySelectorAll('.ae-tools button')].find((b) => b.textContent === 'None').click();
                    setTimeout(() => document.querySelector('[data-ae-row="{one}"] input').click(), 200); true""")
            time.sleep(0.6)
            p.js("document.querySelector('[data-action=accept-easy-run]').click(); true")
            p.wait("document.querySelector('.ae-dialog')?.dataset.aeState === 'done'", "accept", 600)
            body = [json.loads(r[2]) for r in p.js("window.__sent") if r[0] == "POST" and r[1].endswith("/accept_easy")]
            check("Accept asks for them", body and body[-1]["continuity"] == 2 and body[-1]["split"] is True, {k: v for k, v in body[-1].items() if k != "scenes"})
            def places(d):
                return sorted((b["label"], b.get("fragment"), *(round(b[k], 1) for k in ("x0", "y0", "x1", "y1"))) for b in d["boxes"])
            kept = {f: get(base, f"/api/annotate/frame/{f}") for f in shown}
            check("what it saved is the split proposal shown", all(kept[f]["source"] == "saved" and places(kept[f]) == places(shown[f])
                                                                   for f in shown if shown[f]["source"] != "saved"),
                  f"scene {one}, linked {[b['fragment'] for d in kept.values() for b in d['boxes'] if b.get('fragment') is not None]}")
            p.wait("!!document.querySelector('[data-action=accept-easy-undo]:not([disabled])')", "undo button")
            p.js("document.querySelector('[data-action=accept-easy-undo]:not([disabled])').click(); true")
            p.wait("[...document.querySelectorAll('[data-ae-batch]')].some((r) => /undone/.test(r.textContent))", "undo")
            frames = [u for u in p.js(sent) if ("/api/annotate/frame/" in u or "/api/annotate/boxes" in u) and u.startswith("GET")]
            check("every frame asked with the choice", frames and all("continuity=2" in u and "split=1" in u for u in frames), f"{len(frames)} requests")
            # pre-download of this chunk only, then the frame opens from it
            state = get(base, "/api/annotate/scenes")
            p.js("document.querySelector('.ae-dialog .icon-btn').click(); true")
            zt = next(s for s in state["scenes"] if s["start"] <= FRAME < s["start"] + s["length"])["clock"] / 3600 - 12
            p.js(f"localStorage.setItem('fh-annotate-scene-zt', JSON.stringify(['{zt - 0.0005:.5f}', '{zt + 0.0005:.5f}'])); "
                 "localStorage.setItem('fh-annotate-predownload-open', '1'); localStorage.setItem('fh-annotate-predownload-scope', 'listed'); true")
            p.open(FRAME + 2)
            p.wait("[...document.querySelectorAll('button')].some((b) => /^⇩ (Pre-download|Resume pre)/.test(b.textContent) && !b.disabled)", "pre-download button")
            p.js("[...document.querySelectorAll('button')].find((b) => /^⇩ (Pre-download|Resume pre)/.test(b.textContent) && !b.disabled).click(); true")
            p.wait("""new Promise((ok) => { const r = indexedDB.open('fh-annotate-pack'); r.onsuccess = () => { const d = r.result;
                      if (!d.objectStoreNames.contains('data')) { ok(false); return; }
                      const q = d.transaction('data').objectStore('data').getAllKeys(); q.onsuccess = () => { d.close(); ok(q.result.some((k) => k.endsWith('|c2s'))); }; }; })""",
                   "split data kept", 600)
            time.sleep(1)
            p.open(FRAME + 3)
            where = p.js("document.querySelector('section.bx-view').dataset.boxes")
            got = {r[0].lstrip("⟼↳ ") for r in p.rows()}
            want = {b["label"] for b in get(base, f"/api/annotate/frame/{FRAME + 3}?continuity=2&split=1")["boxes"]}
            check("a pre-downloaded frame opens split", where == "pack" and "merged flies split" in p.header() and got == want, where)
            p.js("localStorage.removeItem('fh-annotate-scene-zt'); true")
        finally:
            c.close()



def finish():
    print("ALL PASS" if all(results) else "SOME FAILED")
    sys.exit(0 if results and all(results) else 1)


if __name__ == "__main__":
    main()
    finish()
