"""Annotate tab in headless Chrome: Check labels and the check before Integrate, on a SCRATCH COPY of an experiment
(annotate_split.py's arguments: VIDEOS EXPERIMENT WORKDIR FRAME [--phone]; refused under /flyhostel_data). FRAME: any saved
one. The copy's saved labels have at least 3 places to find in several chunks (FlyHostel3_12X_2026-11-10_17-00-00 with its
annotations of before 2026-12-02). Integrate is a script that writes down its arguments. LABEL_CHECK_CLEAN=<annotations
database without findings>: put in place at the end, Integrate must then start by itself. PASS / FAIL lines; screenshots
in WORKDIR."""
import os
import shutil
import sqlite3
import stat
import sys
import time

WORK = os.path.abspath([a for a in sys.argv[1:] if not a.startswith("--")][2])
ENV = os.path.join(WORK, "env")
CALLS = os.path.join(WORK, "integrate_calls.txt")
os.makedirs(os.path.join(ENV, "bin"), exist_ok=True)
with open(os.path.join(ENV, "bin", "integrate-human-annotations"), "w") as handle:
    handle.write(f'#!/bin/sh\necho "$@" >> {CALLS}\n')
os.chmod(os.path.join(ENV, "bin", "integrate-human-annotations"), 0o755)
for path in (CALLS, os.path.join(WORK, "fine.json")):
    if os.path.exists(path):
        os.remove(path)
shutil.rmtree(os.path.join(WORK, "label_check"), ignore_errors=True)
os.environ.update(FLYHOSTEL_VALIDATION_ENV=ENV, LABEL_CHECK_FINE=os.path.join(WORK, "fine.json"), LABEL_CHECK_CACHE=os.path.join(WORK, "label_check"))

from annotate_split import FLAT, FRAME, PHONE, SIDECAR, EXP, Page, check, chrome, content, finish, private_server, to_relpath  # noqa: E402

DIALOG = "document.querySelector('.lc-dialog')"
BAR = "document.querySelector('.lc-bar')"


def calls():
    if not os.path.exists(CALLS):
        return []
    with open(CALLS) as handle:
        return handle.read().splitlines()


def press(p, action):
    p.js(f"document.querySelector('[data-action=\"{action}\"]').click(); true")


def done(p, phase="done"):
    p.wait(f"{DIALOG}?.dataset.labelCheck === '{phase}'", f"check {phase}", 300)


def frames(p):
    return p.js(f"[...{DIALOG}.querySelectorAll('[data-lc-entry]')].map((x) => Number(x.dataset.lcEntry))")


def set_zt(p, start, end):
    p.js("(() => { const set = Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value').set;"
         f" for (const [k, v] of [['start', '{start}'], ['end', '{end}']]) {{ const i = document.querySelector(`input[placeholder=${{k}}]`); set.call(i, v);"
         " i.dispatchEvent(new Event('input', {bubbles: true})); } })(); true")
    time.sleep(0.3)


def main():
    with private_server(to_relpath(EXP), WORK) as base:
        c = chrome(base)
        p = Page(c, base)
        try:
            p.open(FRAME)
            p.wait("!!document.querySelector('[data-action=label-check]')", "button")
            before = content()
            t0 = time.time()
            press(p, "label-check")
            p.wait(f"{DIALOG}?.dataset.labelCheck === 'running' && {DIALOG}.querySelector('progress').value > 0.1", "progress", 120)
            p.shot("lc_running")
            done(p)
            found = frames(p)
            check("places listed", len(found) >= 3, f"{len(found)} in {time.time() - t0:.0f} s: {found}")
            order = p.js(f"[...{DIALOG}.querySelectorAll('[data-lc-entry]')].map((x) => (x.matches('.lc-doubtful') ? 10 : 0) + (x.matches('.lc-later') ? 0 : x.matches('.lc-chunk') ? 1 : 2))")
            check("worst first, doubtful last", order == sorted(order), order)
            p.shot("lc_list")
            p.js("document.documentElement.dataset.theme = 'dark'; true")
            p.shot("lc_list_dark")
            p.js("document.documentElement.dataset.theme = 'light'; true")
            covered = p.js(f"[...{DIALOG}.querySelectorAll('header button, .lc-foot button')].filter((b) => {{ const r = b.getBoundingClientRect(); return document.elementFromPoint(r.left + r.width / 2, r.top + r.height / 2)?.closest('button') !== b; }}).map((b) => b.textContent)")
            check("nothing covers its buttons", not covered, covered)
            if PHONE:
                over = p.js("document.documentElement.scrollWidth - document.documentElement.clientWidth")
                check("no sideways scroll", over <= 0 and p.js(f"(() => {{ const b = {DIALOG}.querySelector('.lc-body'); return b.scrollWidth <= b.clientWidth; }})()"), over)
                small = p.js(f"[...{DIALOG}.querySelectorAll('button')].map((b) => [b.textContent.slice(0, 20), Math.round(b.getBoundingClientRect().height)]).filter(([, h]) => h < 36)")
                check("tap targets", not small, small)
                inside = p.js(f"(() => {{ const r = {DIALOG}.querySelector('.lc-foot').getBoundingClientRect(); return r.bottom <= innerHeight + 1 && r.top > 0; }})()")
                check("its buttons are on the screen", inside)

            # a place opened, the next one, back
            p.js(f"{DIALOG}.querySelector('.lc-open').click(); true")
            p.ready(found[0])
            time.sleep(0.5)
            check("a click opens its frame", p.js(f"!{DIALOG} && Number({BAR}.dataset.labelCheckBar)") == found[0], found[0])
            if PHONE:
                p.js(f"{BAR}.scrollIntoView(); true")
                check("no sideways scroll with the bar", p.js("document.documentElement.scrollWidth - document.documentElement.clientWidth") <= 0)
            p.shot("lc_bar")
            press(p, "label-check-next")
            p.ready(found[1])
            check("the next one", p.js(f"Number({BAR}.dataset.labelCheckBar)") == found[1], found[1])
            t0 = time.time()
            press(p, "label-check-back")
            done(p)
            check("back to the list, not read again", frames(p) == found, f"{time.time() - t0:.1f} s")
            check("only read", content() == before)

            # fine
            press(p, "label-check-fine")
            p.wait(f"{DIALOG}.querySelectorAll('[data-lc-entry]').length === {len(found) - 1}", "one less")
            check("marked as fine: not listed", frames(p) == found[1:])
            p.open(FRAME)
            press(p, "label-check")
            done(p)
            check("nor after a reload", frames(p) == found[1:])
            press(p, "label-check-show-fine")
            check("but under 'marked as fine'", found[0] in frames(p) and "Marked as fine by" in p.js(f"{DIALOG}.textContent"))
            p.js(f"{DIALOG}.querySelector('[data-action=label-check-unfine]').click(); true")
            p.wait(f"!{DIALOG}.querySelector('.lc-fine')", "not fine")
            check("and back", frames(p) == found)
            p.js(f"{DIALOG}.querySelector('[aria-label=Close]').click(); true")
            time.sleep(0.3)
            check("closed", p.js(f"!{DIALOG} && !{BAR}"))

            # Integrate
            press(p, "integrate")
            done(p)
            time.sleep(1)
            check("Integrate shows the list first", frames(p) == found and not calls())
            p.shot("lc_integrate")
            press(p, "label-check-cancel")
            time.sleep(1)
            check("'Do not integrate yet' starts nothing", p.js(f"!{DIALOG}") and not calls())
            # outside the range
            if not PHONE:
                # the hours of one of the places found (ZT0 at 12)
                clock = p.js("fetch('/api/annotate/label_check', {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({experiment: "
                             f"'{FLAT}'}})}}).then((r) => r.json()).then((d) => d.result.entries.find((e) => e.frame === {found[0]}).clock)")
                first, last = round(clock / 3600 - 12 - 0.02, 2), round(clock / 3600 - 12 + 0.02, 2)
                set_zt(p, first, last)
                press(p, "integrate")
                done(p)
                shown = frames(p)
                check("only the places of the ZT range", 0 < len(shown) < len(found) and all(f in found for f in shown), shown)
                press(p, "label-check-outside")
                check("the others apart", sorted(frames(p)) == sorted(found), p.js(f"{DIALOG}.querySelector('.lc-summary').textContent"))
                p.shot("lc_range")
                press(p, "label-check-integrate")
                p.wait("true", timeout=1)
                time.sleep(3)
                check("'Integrate anyway' starts it, with the range", len(calls()) == 1 and f"--start-zt {first}" in calls()[0], calls())
                set_zt(p, "", "")
                n = len(calls())
                # the check fails
                mode = stat.S_IMODE(os.stat(SIDECAR).st_mode)
                os.chmod(SIDECAR, 0)
                try:
                    press(p, "integrate")
                    done(p, "failed")
                    time.sleep(1)
                    check("a failed check is said, nothing started", "not known whether the labels are right" in p.js(f"{DIALOG}.textContent") and len(calls()) == n,
                          p.js(f"{DIALOG}.querySelector('.lc-failed').textContent"))
                    p.shot("lc_failed")
                finally:
                    os.chmod(SIDECAR, mode)
                press(p, "label-check-integrate")
                time.sleep(3)
                check("the person can go on", len(calls()) == n + 1)
                check("nothing written to the annotations", content() == before)
                clean = os.environ.get("LABEL_CHECK_CLEAN")
                if clean:
                    with sqlite3.connect(f"file:{clean}?mode=ro", uri=True) as a, sqlite3.connect(SIDECAR) as b:
                        a.backup(b)
                    p.open(FRAME)
                    press(p, "integrate")
                    t0 = time.time()
                    while len(calls()) == n + 1 and time.time() - t0 < 200:
                        time.sleep(0.5)
                    time.sleep(1)
                    check("nothing found: Integrate goes on by itself", len(calls()) == n + 2 and p.js(f"!{DIALOG}"), f"{time.time() - t0:.0f} s")
                    check("and says so, as no proof", "nothing found, which is no proof" in p.js("document.body.textContent"))
                    press(p, "label-check")
                    done(p)
                    text = p.js(f"{DIALOG}.querySelector('.lc-body').textContent")
                    check("'Nothing found' says what the check misses", all(x in text for x in (
                        "Nothing found", "no proof", "jump further than they are apart", "no frame was saved", "wrong in every saved frame")), text)
                    p.shot("lc_nothing")
        finally:
            c.close()
    finish()


if __name__ == "__main__":
    main()
