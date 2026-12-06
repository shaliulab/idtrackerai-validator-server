"""Annotate tab in headless Chrome: the checks of the last integrate / save (flyhostel's integration_checks.json) under
"After the last integration", and Write validated tables refused / overridden, on a SCRATCH COPY of an experiment
(annotate_split.py's arguments: VIDEOS EXPERIMENT WORKDIR FRAME [--phone]; refused under /flyhostel_data).

The copy: its integration_checks.json passes both checks, and its integrated feathers (IDENTITY_VAL / ROI_0_VAL) have
a fragment with two identities and a stretch with a fly missing. $FLYHOSTEL_VALIDATION_ENV: an env with a flyhostel
that has the checks (save-human-annotations really runs, on the copy). --no-write: stop after the refusal (the
override would write the copy's _VAL tables, minutes for a big experiment). PASS / FAIL lines; screenshots in WORKDIR."""
import json
import os
import sys
import time

from annotate_split import FLAT, PHONE, VIDEOS, EXP, FRAME, Page, check, chrome, finish, private_server, to_relpath  # noqa: E402

PANEL = "document.querySelector('[data-panel=last-integration]')"
CHECKS = "document.querySelector('.bx-checks')"
NO_WRITE = "--no-write" in sys.argv
# window.confirm answers, in order (then false); the questions are kept in window.__asked
CONFIRM = """window.__asked = []; window.__answers = %s;
window.confirm = (q) => { window.__asked.push(q); return window.__answers.length ? window.__answers.shift() : false; }; true"""


def shot_panel(p, name):
    """screenshot of the panel alone, 2x"""
    import base64
    r = p.js(f"(() => {{ {PANEL}.scrollIntoView(); const r = {PANEL}.getBoundingClientRect(); return [r.x + window.scrollX, r.y + window.scrollY, r.width, r.height]; }})()")
    data = p.c.send("Page.captureScreenshot", {"format": "png", "clip": {"x": r[0], "y": r[1], "width": r[2], "height": r[3], "scale": 2}})
    path = os.path.join(os.path.abspath(sys.argv[3]), name + ("_phone" if PHONE else "") + ".png")
    with open(path, "wb") as handle:
        handle.write(base64.b64decode(data["data"]))
    print("screenshot", path, flush=True)


def posts(p):
    return p.js("window.__sent.filter(([m, u]) => m === 'POST' && u.includes('/api/annotate/integrate')).map(([m, u, b]) => JSON.parse(b))")


def write(p):
    p.js("[...document.querySelectorAll('button')].find((b) => b.textContent.startsWith('Write validated tables')).click(); true")


def main():
    folder = os.path.join(VIDEOS, to_relpath(EXP), "flyhostel", "validation")
    with private_server(to_relpath(EXP), os.path.abspath(sys.argv[3])) as base:
        c = chrome(base)
        p = Page(c, base)
        try:
            p.open(FRAME)
            p.wait(f"!!{PANEL}", "panel")
            check("checks shown, passing", p.js(f"{CHECKS}?.dataset.checks") == "ok",
                  p.js(f"{CHECKS}?.textContent"))
            p.js(f"{PANEL}.open = true; true")
            p.shot("checks_ok")
            shot_panel(p, "panel_ok")

            # 1. Write: the checks of the last integration pass, so the usual question; save finds the conflict, refuses
            p.js(CONFIRM % "[true, false]")
            write(p)
            p.wait("window.__asked.length >= 1", "question")
            check("usual question when the last checks pass", p.js("window.__asked[0]").startswith("Write IDENTITY_VAL"))
            t0 = time.time()
            p.wait("window.__asked.length >= 2", "refusal question", 1800)
            asked = p.js("window.__asked[1]")
            check("refused, asks to write anyway", asked.startswith("Nothing was written: 1 fragment with more than one identity"),
                  f"{asked} ({time.time() - t0:.0f} s)")
            check("first save sent without the override", posts(p)[0].get("allow_fragment_identity_conflicts") is False, posts(p))
            p.wait(f"{CHECKS}?.dataset.checks === 'conflicts'", "checks of the refused save")
            rows = p.js(f"[...{CHECKS}.querySelectorAll('[data-conflict]')].map((r) => r.textContent)")
            check("conflicting fragment listed", len(rows) == 1 and "lid 2 (3 fr, 2000000–2000002)" in rows[0], rows)
            missing = p.js(f"[...{CHECKS}.querySelectorAll('[data-missing]')].map((r) => r.textContent)")
            check("missing stretch listed with ZT", len(missing) == 1 and missing[0].startswith("2,500,000") and "ZT" in missing[0]
                  and "missing 5" in missing[0], missing)
            check("panel open", p.js(f"{PANEL}.open"))
            summary = json.load(open(os.path.join(folder, "integration_checks.json")))
            check("integration_checks.json of the save", summary["label"] == "save-human-annotations" and not summary["ok"])
            p.shot("checks_refused")
            shot_panel(p, "panel_refused")
            p.js(f"[...{CHECKS}.querySelectorAll('[data-conflict]')][0].click(); true")
            p.ready(2000000)
            check("a conflict row opens its first frame", p.js("document.querySelector('section.bx-view').dataset.frame") == "2000000")
            p.shot("checks_conflict_frame")
            p.js("document.documentElement.dataset.theme = 'dark'; true")
            p.shot("checks_refused_dark")
            shot_panel(p, "panel_refused_dark")
            p.js("document.documentElement.dataset.theme = 'light'; true")

            # 2. Write again: the checks fail, so the override question; No -> nothing sent
            n = len(posts(p))
            p.js(CONFIRM % "[false]")
            write(p)
            p.wait("window.__asked.length >= 1", "override question")
            check("override question", "Fix the boxes and integrate again, or OK to write the validated tables anyway" in p.js("window.__asked[0]"),
                  p.js("window.__asked[0]"))
            time.sleep(1)
            check("No: nothing sent", len(posts(p)) == n)
            if not NO_WRITE:
                write_anyway(p, n, folder)
        finally:
            c.close()
    finish()


def write_anyway(p, n, folder):
    """3. Yes: written with --allow-fragment-identity-conflicts"""
    p.js(CONFIRM % "[true]")
    write(p)
    p.wait(f"window.__sent.filter(([m, u]) => m === 'POST' && u.includes('/api/annotate/integrate')).length > {n}", "post")
    check("override sent", posts(p)[-1].get("allow_fragment_identity_conflicts") is True, posts(p)[-1])
    t0 = time.time()
    stop = "[...document.querySelectorAll('button.btn-danger')].some((b) => b.textContent.includes('Stop'))"
    p.wait(stop, "write running", 60)
    p.wait(f"!({stop})", "write ended", 3600)
    time.sleep(3)
    done = json.load(open(os.path.join(folder, "integration_checks.json")))
    check("written anyway, checks still say what is wrong", not done["ok"] and p.js("window.__asked.length") == 1,
          f"{time.time() - t0:.0f} s")
    p.shot("checks_written_anyway")


if __name__ == "__main__":
    main()
