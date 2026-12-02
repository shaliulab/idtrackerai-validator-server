"""Annotate tab in headless Chrome: Save all (Ctrl+S) skips the possible swaps of split flies that nobody opened, on a
SCRATCH COPY of an experiment (annotate_split.py's arguments: VIDEOS EXPERIMENT WORKDIR FRAME [--phone]; refused under
/flyhostel_data). FRAME: in a scene nobody saved, with >= 4 possible swaps, two of them in frames next to each other.

Every check reads the annotations database. PASS / FAIL lines:
1. J to some uncertain frames, then Save all: every frame of the scene is saved, the other uncertain frames passed over
   included, except the possible swaps never on the screen; those are listed with the reasons and flies the server gives;
2. the scene stays in To do; Save all again, and after a reload, still skips them; the list can be dismissed and comes
   back; a click opens the frame;
3. a label carried into a skipped frame, and leaving it for another scene, does not save it; nor does Copy region forward;
4. saved once opened, the list goes with the last one;
5. with the split off everything is saved, nothing is listed.
--phone: 1, the list's size and tap targets, and a tap opens the frame. Screenshots in WORKDIR."""
import time

from annotate_split import EXP, FRAME, PHONE, Page, check, chrome, content, finish, get, private_server, to_relpath, WORK

QUERY = "continuity=2&split=1"
LIST = "document.querySelector('[data-annotate-skipped]')"
ROWS = "[...document.querySelectorAll('[data-skipped-frame]')]"


def saved():
    return {r[0] for r in content()["frames"]}


def listed(p):
    """{frame: (flies, reason)} of the list, {} when it is not shown"""
    rows = p.js(f"{ROWS}.map((r) => [Number(r.dataset.skippedFrame), [...r.querySelectorAll('.bx-skipped-fly')].map((x) => Number(x.textContent)), "
                "r.querySelector('.bx-skipped-why').textContent])")
    return {fn: (flies, why) for fn, flies, why in rows}


def idle(p):
    """nothing on its way any more"""
    time.sleep(0.5)
    p.wait("document.querySelector('section.bx-view').dataset.saving === '0'", "saved", 120)
    time.sleep(0.5)


def save_all(p):
    """Ctrl+S (phone: the button); the frames saved then"""
    if PHONE:
        p.js("[...document.querySelectorAll('.sl-actions button')].find((b) => /^Save all/.test(b.textContent)).click(); true")
    else:
        p.js("document.activeElement?.blur(); window.dispatchEvent(new KeyboardEvent('keydown', {key: 's', code: 'KeyS', ctrlKey: true, bubbles: true})); true")
    idle(p)
    return saved()


def jump(p):
    p.wait("!document.querySelector('.bx-flash')", "the last message gone", 10)
    p.js("document.querySelector('[data-action=next-uncertain-touch]').click(); true") if PHONE else p.key("j", "KeyJ")
    p.wait("document.querySelector('.bx-flash')?.textContent", "an answer", 60)
    at = p.js("Number(document.querySelector('section.bx-view').dataset.frame)")
    p.ready(at)
    time.sleep(0.3)
    return at


def click_row(p, fn):
    p.js(f"document.querySelector('[data-skipped-frame=\"{fn}\"]').click(); true")
    p.ready(fn)
    time.sleep(0.3)


def main():
    with private_server(to_relpath(EXP), WORK) as base:
        c = chrome(base)
        p = Page(c, base)
        try:
            scenes = get(base, "/api/annotate/scenes")["scenes"]
            s = next(s for s in scenes if s["start"] <= FRAME < s["start"] + s["length"])
            first, length = s["start"], s["length"]
            whole = set(range(first, first + length))
            start = saved()
            check("nothing of the scene saved at first", not whole & start, f"scene {first}, {length} frames")
            p.open(first)
            p.js("localStorage.setItem('fh-annotate-continuity', '2'); localStorage.setItem('fh-annotate-split', '1'); true")
            p.open(first)
            time.sleep(0.5)
            d = get(base, f"/api/annotate/uncertain?start={first}&length={length}&{QUERY}")
            swaps = {int(k): v for k, v in d["swaps"].items()}
            uncertain = {fn for fn, _ in d["frames"]}
            opened = {first} | {jump(p) for _ in range(3)}
            skip = set(swaps) - opened
            check("the scene has both kinds", len(skip) >= 4 and uncertain - set(swaps) - opened,
                  f"{len(uncertain)} uncertain, possible swaps {sorted(swaps)}, opened {sorted(opened)}")
            now = save_all(p)
            check("saved: all but the possible swaps never opened", now - start == whole - skip,
                  f"{len(now - start)} of {length} saved, absent {sorted(whole - now)}")
            check("uncertain frames passed over are saved", uncertain - skip <= now, f"{len(uncertain - skip - opened)} of them")
            got = listed(p)
            want = {fn: ([*dict.fromkeys(f for x in swaps[fn] for f in x["flies"])], [x["why"] for x in swaps[fn]]) for fn in skip}
            check("listed with flies and reasons", set(got) == skip and all(got[fn][0] == want[fn][0] and all(w in got[fn][1] for w in want[fn][1]) for fn in skip), got)
            head = p.js(f"{LIST}.querySelector('.bx-skipped-head b').textContent")
            check("says how many were saved", f"{length - len(skip)} frames saved" in head and f"{len(skip)} skipped" in head, head)
            if PHONE:
                p.shot("skipped_list")
                over = p.js("document.documentElement.scrollWidth - document.documentElement.clientWidth")
                check("no sideways scroll", over <= 0, over)
                box = p.js(f"(() => {{ const r = {LIST}.getBoundingClientRect(); return [r.left, r.top, r.right, r.bottom]; }})()")
                check("the list is in view", box[0] >= 0 and box[1] >= 0 and box[2] <= 391 and box[3] <= 844, box)
                sizes = p.js(f"[...{LIST}.querySelectorAll('button')].map((b) => Math.round(b.getBoundingClientRect().height))")
                check("tap targets", min(sizes) >= 40, sizes)
                fn = min(skip)
                x, y = p.js(f"(() => {{ const r = document.querySelector('[data-skipped-frame=\"{fn}\"]').getBoundingClientRect(); return [r.left + 60, r.top + r.height / 2]; }})()")
                p.c.send("Input.dispatchTouchEvent", {"type": "touchStart", "touchPoints": [{"x": x, "y": y}]})
                p.c.send("Input.dispatchTouchEvent", {"type": "touchEnd", "touchPoints": []})
                p.ready(fn)
                time.sleep(0.5)
                check("a tap opens it", "opened, not saved yet" in p.js(f"document.querySelector('[data-skipped-frame=\"{fn}\"]').textContent"), fn)
                p.shot("skipped_opened")
                now = save_all(p)
                check("then Save all saves it, no other", whole - now == skip - {fn}, sorted(whole - now))
                return
            p.shot("skipped_list")
            row = p.js(f"[...document.querySelectorAll('.bx-scenes tr')].find((r) => r.cells[1].textContent === ({first}).toLocaleString())?.cells[3].textContent || ''")
            check("the scene stays in To do", row.startswith(f"{length - len(skip)}/{length}"), row)
            again = save_all(p)
            check("Save all again without opening them: still skipped", again == now and set(listed(p)) == skip)
            p.js(f"{LIST}.querySelector('[aria-label=Dismiss]').click(); true")
            time.sleep(0.3)
            check("dismissed", not listed(p))
            p.open(first)
            time.sleep(1)
            check("still dismissed after a reload", not listed(p))
            again = save_all(p)
            gone = skip - {int(k) for k in get(base, f"/api/annotate/uncertain?start={first}&length={length}&{QUERY}")["swaps"]}
            check("after the reload still skipped, and listed again", again == now and set(listed(p)) == skip,
                  f"{len(gone)} of them no longer flagged from the saved frames: {sorted(gone)}")
            p.open(first)
            time.sleep(1)
            check("the list itself is kept over a reload", set(listed(p)) == skip)

            # a label changed in one of them is carried into the next one, never opened
            a = next(fn for fn in sorted(skip) if fn + 1 in skip)
            click_row(p, a)
            check("a click opens the frame", p.js("Number(document.querySelector('section.bx-view').dataset.frame)") == a)
            check("marked as opened", "opened, not saved yet" in p.js(f"document.querySelector('[data-skipped-frame=\"{a}\"]').textContent"))
            here = get(base, f"/api/annotate/frame/{a}?{QUERY}")
            nxt = get(base, f"/api/annotate/frame/{a + 1}?{QUERY}")
            # two flies detected in both frames, each the only box around its row (its fragment continues)
            x, y = [b["label"] for b in here["boxes"] if not b.get("note") and int(b["label"]) not in swaps[a][0]["flies"]
                    and any(c["label"] == b["label"] and not c.get("note") for c in nxt["boxes"])][:2]
            i = next(k for k, b in enumerate(here["boxes"]) if b["label"] == x)
            p.js(f"document.querySelectorAll('.sl-side table tbody tr')[{i}].click(); true")
            time.sleep(0.2)
            p.js(f"[...document.querySelectorAll('.bx-labels .bx-label')].find((b) => b.textContent === '{y}').click(); true")
            time.sleep(1.5)
            check("labels are carried into the next frame, not saved", p.js("document.querySelectorAll('.bx-strip .bx-carried').length") >= 1 and a + 1 not in saved(), (x, y))
            p.shot("skipped_fixing")
            now2 = save_all(p)
            check("Save all saves the frame fixed, not the one its labels were carried into", whole - now2 == skip - {a}, f"{a} fixed, absent {sorted(whole - now2)}")
            labels = {b["label"]: round(b["x0"]) for b in get(base, f"/api/annotate/frame/{a}")["boxes"]}
            was = {b["label"]: round(b["x0"]) for b in here["boxes"]}
            check("as fixed", (labels[x], labels[y]) == (was[y], was[x]))
            # a region copied forward (C; the pointer in the middle, where a click on it in Where to look brings it)
            p.js("document.querySelector('.bx-region').click(); true")
            time.sleep(0.5)
            p.js("(() => { const c = document.querySelector('.bx-stage canvas'), r = c.getBoundingClientRect(); "
                 "c.dispatchEvent(new PointerEvent('pointermove', {clientX: r.left + r.width / 2, clientY: r.top + r.height / 2, bubbles: true, pointerId: 1, pointerType: 'mouse'})); })(); true")
            p.key("c", "KeyC")
            text = p.wait("/copied into frames/.test(document.querySelector('.bx-flash')?.textContent || '') && document.querySelector('.bx-flash').textContent", "copied forward", 60)
            now2 = save_all(p)
            check("nor one a region was copied into", whole - now2 == skip - {a}, text)
            p.js("window.dispatchEvent(new KeyboardEvent('keydown', {key: 'ArrowRight', code: 'ArrowRight', shiftKey: true, bubbles: true})); true")
            idle(p)
            check("leaving the scene saves none of them", whole - saved() == skip - {a}, f"now at {p.js('document.querySelector(`section.bx-view`).dataset.frame')}")
            for fn in sorted(skip - {a}):
                click_row(p, fn)
            save_all(p)
            check("opened: Save all saves them", whole <= saved(), sorted(whole - saved()))
            check("the list is gone", not p.js(f"!!{LIST}") and not p.js("(JSON.parse(localStorage.getItem('fh-annotate-skipped') || '{}'))['" + EXP + "']"))

            # split off: as before
            def flagged(x):
                return get(base, f"/api/annotate/uncertain?start={x['start']}&length={x['length']}&{QUERY}")["swaps"]
            other = next(x for x in scenes if x["start"] > first + 1000 and not set(range(x["start"], x["start"] + x["length"])) & saved() and flagged(x))
            p.js("localStorage.setItem('fh-annotate-split', '0'); true")
            p.open(other["start"])
            time.sleep(0.5)
            n = len(flagged(other))
            save_all(p)
            all_of = set(range(other["start"], other["start"] + other["length"]))
            check("split off: every frame saved, no list", all_of <= saved() and not p.js(f"!!{LIST}"),
                  f"scene {other['start']}, {len(all_of)} frames, {n} possible swaps if split")
        finally:
            c.close()


if __name__ == "__main__":
    main()
    finish()
