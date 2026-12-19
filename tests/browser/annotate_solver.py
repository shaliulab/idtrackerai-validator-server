"""Annotate tab in headless Chrome: the fragment solver and the Decisions queue on a SCRATCH COPY of an experiment.

    python tests/browser/annotate_solver.py VIDEOS EXPERIMENT WORKDIR --zt START END [--phone]

VIDEOS: a folder laid out as $FLYHOSTEL_VIDEOS holding the copy (refused under /flyhostel_data); its sidecar
`validator_annotations.db` is used as it is (written: solver / decision batches). The solver runs on the scenes' chunks
of ZT START-END. Screenshots in WORKDIR. Checks, printing PASS / FAIL lines:
1. "Fragment solver" is off at first, and the bar appears when ticked (kept after a reload);
2. Run solver (the button, its confirmation) ends with one solver batch, listed with its ↶;
3. no box a person saved changed (frames / boxes tables identical), no solver label on a fragment a person labelled;
4. a frame with a solver label shows the box with ⚙ and its margin;
5. Decisions (N) opens the queue with the crops; a click on a fly writes a decision batch and N goes down;
6. ↶ on the solver batch undoes it (its labels stop counting)."""
import json
import os
import sqlite3
import sys
import time
import urllib.request

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from idtrackerai_validator_server.experiments import to_flat, to_relpath  # noqa: E402

PHONE = "--phone" in sys.argv
argv = sys.argv[1:]
zi = argv.index("--zt")
ZT = (float(argv[zi + 1]), float(argv[zi + 2]))
args = [a for i, a in enumerate(argv) if not a.startswith("--") and i not in (zi + 1, zi + 2)]
VIDEOS, EXP, WORK = os.path.abspath(args[0]), args[1], os.path.abspath(args[2])
if os.path.realpath(VIDEOS).startswith("/flyhostel_data"):
    sys.exit("refused: VIDEOS is under /flyhostel_data (use a scratch copy)")
os.makedirs(WORK, exist_ok=True)
os.environ["FLYHOSTEL_VIDEOS"] = VIDEOS
for var, sub in (("CONTINUITY_CACHE_DIR", "continuity"), ("ANNOTATE_PACK_CACHE", "pack"), ("QC_CACHE_DIR", "qc"),
                 ("LABEL_CHECK_CACHE", "label_check"), ("SCENE_SCORER_DIR", "scorer")):
    os.environ[var] = os.path.join(WORK, sub)
os.environ.pop("ANNOTATE_FRAGMENT_SOLVER", None)
REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
os.environ["PYTHONPATH"] = REPO + os.pathsep + os.environ.get("PYTHONPATH", "")

from idtrackerai_validator_server.pe_record import Chrome, private_server  # noqa: E402

FLAT = to_flat(EXP)
SIDECAR = os.path.join(VIDEOS, to_relpath(EXP), "flyhostel", "validation", "validator_annotations.db")
if os.path.realpath(SIDECAR).startswith("/flyhostel_data"):
    sys.exit("refused: the sidecar resolves under /flyhostel_data")
VIEW = (390, 844) if PHONE else (1600, 1000)
results = []
# confirmations answered yes, no "leave the page?" question
SETUP = """(() => { window.confirm = () => true; window.addEventListener('beforeunload', (e) => e.stopImmediatePropagation(), true);
  if (location.protocol.startsWith('http')) { for (const k of ['fh-annotate-queue-open', 'fh-console-open']) localStorage.setItem(k, 'false'); } })()"""


def check(name, ok, detail=""):
    results.append(bool(ok))
    print(("PASS " if ok else "FAIL ") + name + (f": {detail}" if detail else ""), flush=True)


def get(base, path):
    with urllib.request.urlopen(base + path, timeout=600) as r:
        return json.loads(r.read())


def saved():
    with sqlite3.connect(f"file:{SIDECAR}?mode=ro", uri=True) as con:
        return {t: con.execute(f"SELECT * FROM {t} ORDER BY rowid").fetchall() for t in ("frames", "boxes")}


def labels(kinds):
    with sqlite3.connect(f"file:{SIDECAR}?mode=ro", uri=True) as con:
        q = ("SELECT l.chunk, l.fragment, l.label, l.first_frame, l.last_frame, l.margin, b.id FROM fragment_labels l "
             f"JOIN fragment_batches b ON b.id = l.batch WHERE b.undone IS NULL AND b.kind IN ({','.join('?' * len(kinds))})")
        try:
            return con.execute(q, kinds).fetchall()
        except sqlite3.OperationalError:
            return []


class Page:
    def __init__(self, c, base):
        self.c, self.base = c, base

    def js(self, code):
        return self.c.evaluate(code, await_promise=True)

    def wait(self, js, what="", timeout=600):
        t0 = time.time()
        while time.time() - t0 < timeout:
            v = self.js(js)
            if v:
                return v
            time.sleep(0.3)
        raise TimeoutError(what or js)

    def open(self, frame):
        self.c.send("Page.navigate", {"url": f"{self.base}/?tab=annotate&experiment={FLAT}&frame={frame}"})
        time.sleep(0.5)
        self.wait(f"(() => {{ const s = document.querySelector('section.bx-view'); return s && s.dataset.frame === '{frame}' "
                  "&& s.dataset.ready === '1'; })()", f"frame {frame}")

    def click(self, selector):
        return self.js(f"(() => {{ const b = document.querySelector({json.dumps(selector)}); if (!b) return false; "
                       "b.scrollIntoView({block: 'center'}); b.click(); return true; })()")

    def shot(self, name, element=None):
        import base64
        params = {"format": "png"}
        if element:
            rect = self.js(f"(() => {{ const r = document.querySelector({json.dumps(element)}).getBoundingClientRect(); "
                           "return [r.x + window.scrollX, r.y + window.scrollY, r.width, r.height]; })()")
            params.update(clip={"x": rect[0], "y": rect[1], "width": rect[2], "height": rect[3], "scale": 1},
                          captureBeyondViewport=True)
        data = self.c.send("Page.captureScreenshot", params)
        path = os.path.join(WORK, name + ("_phone" if PHONE else "_desktop") + ".png")
        with open(path, "wb") as handle:
            handle.write(base64.b64decode(data["data"]))
        print("screenshot", path, flush=True)


def chrome():
    c = Chrome(WORK, viewport=VIEW)
    c.open_page(VIEW)
    if PHONE:
        c.send("Emulation.setDeviceMetricsOverride", {"width": 390, "height": 844, "deviceScaleFactor": 2, "mobile": True})
        c.send("Emulation.setTouchEmulationEnabled", {"enabled": True, "maxTouchPoints": 5})
        c.send("Emulation.setEmulatedMedia", {"features": [{"name": "pointer", "value": "coarse"}]})
    c.send("Page.addScriptToEvaluateOnNewDocument", {"source": SETUP})
    return c


def main():
    before = saved()
    with private_server(to_relpath(EXP), WORK) as base:
        info = get(base, "/api/annotate/scenes")
        zt0 = 12
        inside = [s for s in info["scenes"] if s.get("clock") is not None and ZT[0] <= s["clock"] / 3600 - zt0 <= ZT[1]]
        first = inside[0]["start"] if inside else info["scenes"][0]["start"]
        c = chrome()
        p = Page(c, base)
        try:
            p.open(first)
            check("Fragment solver off at first", p.js("document.querySelector('[data-action=solver-toggle]')?.checked === false"))
            p.click("[data-action=solver-toggle]")
            p.wait("!!document.querySelector('[data-solver-bar]')", "solver bar")
            p.open(first)
            check("ticked kept after a reload", p.wait("!!document.querySelector('[data-solver-bar]')", "solver bar"))
            # the tab's ZT range, then Run solver
            p.js("(() => { const set = (el, v) => { Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value').set.call(el, v); "
                 "el.dispatchEvent(new Event('input', {bubbles: true})); }; "
                 f"set(document.querySelector('[data-annotate-zt=start]'), '{ZT[0]}'); set(document.querySelector('[data-annotate-zt=end]'), '{ZT[1]}'); return true; }})()")
            t = time.time()
            batches0 = len(get(base, "/api/annotate/fragment_batches")["batches"])
            p.click("[data-action=solver-run]")
            p.wait("document.querySelector('[data-action=solver-run]') && !document.querySelector('[data-action=solver-run]').disabled "
                   "&& document.querySelector('[data-solver-bar]').dataset.solverBar === 'ran'", "solver run", timeout=3600)
            print(f"solver ran in {time.time() - t:.0f} s", flush=True)
            batches = get(base, "/api/annotate/fragment_batches?kind=solver")["batches"]
            check("one solver batch", len(get(base, "/api/annotate/fragment_batches")["batches"]) == batches0 + 1 and batches,
                  f"{batches[:1]}")
            solver = labels(("solver",))
            check("saved boxes untouched", saved() == before)
            with sqlite3.connect(f"file:{SIDECAR}?mode=ro", uri=True) as con:
                person = {fn for (fn,) in con.execute("SELECT frame_number FROM frames")}
            on_person = [r for r in solver if any(r[3] <= fn <= r[4] for fn in person)]
            print(f"solver labels {len(solver)}, on a stretch with saved frames {len(on_person)} (allowed: other fragments)")
            p.wait("!!document.querySelector('[data-fragment-batch][data-kind=solver]')", "batch listed")
            p.shot("solver_bar")
            # a frame with a solver label, not saved
            target = next(((r, fn) for r in solver for fn in range(r[3], r[4] + 1) if fn not in person), None)
            if target:
                target, fn = target
                p.open(fn)
                shown = p.wait("document.querySelector('[data-auto-kind=solver]')?.textContent", "⚙ box", timeout=60)
                check("⚙ box with its margin", shown and ("⚙" in shown), f"{shown!r}, margin {target[5]}")
                p.js("(() => { const s = document.querySelector('.bx-stage'); if (s) s.scrollIntoView({block: 'center'}); return true; })()")
                time.sleep(0.5)
                p.shot("solver_frame")
            # Decisions
            p.open(first)
            n0 = int(p.wait("document.querySelector('[data-action=decisions-open]')?.dataset.decisions || ''", "asks"))
            check("Decisions (N) > 0", n0 > 0, str(n0))
            p.click("[data-action=decisions-open]")
            p.wait("document.querySelectorAll('[data-ds-crop] img').length && [...document.querySelectorAll('[data-ds-crop] img')].every((i) => i.complete && i.naturalWidth)",
                   "crops", timeout=120)
            p.shot("decisions")
            p.click("[data-action=decision-answer]")
            p.wait(f"(() => {{ const d = document.querySelector('[data-decisions-dialog]'); return d && Number(d.dataset.decisionsDialog) < {n0}; }})()",
                   "answered", timeout=300)
            check("a decision batch", len(labels(("decision",))) == 1)
            p.shot("decisions_after")
            p.js("document.dispatchEvent(new KeyboardEvent('keydown', {key: 'Escape'})); window.dispatchEvent(new KeyboardEvent('keydown', {key: 'Escape'})); true")
            time.sleep(1)
            for _ in range(5):       # the run's batch, and the chunk solved again after the decision
                if not p.click("[data-fragment-batch][data-kind=solver] [data-action=fragment-batch-undo]"):
                    break
                time.sleep(2)
            p.wait("!document.querySelector('[data-fragment-batch][data-kind=solver]')", "undone", timeout=60)
            check("solver batch undone", labels(("solver",)) == [])
            check("saved boxes still untouched", saved() == before)
        finally:
            c.close()
    print(f"{sum(results)} of {len(results)} passed")
    sys.exit(0 if all(results) else 1)


if __name__ == "__main__":
    main()
