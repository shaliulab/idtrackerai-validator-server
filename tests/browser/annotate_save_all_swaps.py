"""Annotate tab in headless Chrome: where split flies may have swapped, Save all (Ctrl+S) holds back that frame and the
ones after it until a person checked it, on a SCRATCH COPY of an experiment (annotate_split.py's arguments: VIDEOS
EXPERIMENT WORKDIR FRAME [--phone]; refused under /flyhostel_data). FRAME: in a scene nobody saved, with >= 3 possible
swaps not in its first frame, followed by a scene apart from it whose tracking goes through it, then by one with a
possible swap that the next scene overlaps or follows at once (FlyHostel4_12X_2026-11-15_17-00-00: 887400; 3056385 until
continuity.twin_rows: its possible swaps were false alarms, a missing fly given another fly's second detection).

Every check reads the annotations database. PASS / FAIL lines:
1. the scene is saved up to the first possible swap never opened, nothing after it (frames opened there included), nor
   the later scene opened whose tracking goes through it; the list says which frames wait;
2. Save all again, a reload, dismissing the list and going through the frames change nothing;
3. opening the frame alone releases nothing; a real correction there saved (Enter): the frames after it are saved up to
   the next possible swap, with the corrected flies; one opened and left as it is: Save all saves it and goes on;
4. a scene overlapping / following the one held back waits as well, a scene apart with its own tracking does not;
5. a frame changed by hand after a possible swap is saved; once the swap is corrected, it is asked about, as it has the
   flies the wrong way round, and the frames after it wait;
6. with the split off everything is saved, nothing is listed.
--phone: 1, the list's size and tap targets, a tap opens the frame, then Save all goes on. Screenshots in WORKDIR."""
import time

from annotate_split import EXP, FRAME, PHONE, Page, check, chrome, content, finish, get, private_server, to_relpath, WORK

QUERY = "continuity=2&split=1"
LIST = "document.querySelector('[data-annotate-skipped]')"


def saved():
    return {r[0] for r in content()["frames"]}


def places(boxes):
    """{fly: centre} of the numbered boxes"""
    return {int(b["label"]): ((b["x0"] + b["x1"]) / 2, (b["y0"] + b["y1"]) / 2) for b in boxes if b["label"].isdigit()}


def far(p, q):
    return ((p[0] - q[0]) ** 2 + (p[1] - q[1]) ** 2) ** 0.5


def rows(p):
    """{frame: text} of the list, {} when it is not shown"""
    return {fn: text for fn, text in p.js("[...document.querySelectorAll('[data-skipped-frame]')].map((r) => [Number(r.dataset.skippedFrame), r.textContent])")}


def span(a, b):
    return f"frame {a:,}" if a == b else f"frames {a:,}–{b:,}"


def idle(p):
    """nothing on its way any more"""
    time.sleep(0.5)
    p.wait("document.querySelector('section.bx-view').dataset.saving === '0'", "saved", 180)
    time.sleep(0.5)


def save_all(p):
    """Ctrl+S (phone: the button); the frames saved then"""
    if PHONE:
        p.js("[...document.querySelectorAll('.sl-actions button')].find((b) => /^Save all/.test(b.textContent)).click(); true")
    else:
        p.js("document.activeElement?.blur(); window.dispatchEvent(new KeyboardEvent('keydown', {key: 's', code: 'KeyS', ctrlKey: true, bubbles: true})); true")
    idle(p)
    return saved()


def open_frame(p, base):
    """(the open frame says it is saved, its boxes table has the flies saved)"""
    fn = p.js("Number(document.querySelector('section.bx-view').dataset.frame)")
    has = p.js("[...document.querySelectorAll('.sl-side table tbody tr')].map((r) => [r.cells[0].textContent.trim().split(/\\s/)[0], Number(r.cells[3].textContent)])")
    want = {int(b["label"]): (b["x0"] + b["x1"]) / 2 for b in get(base, f"/api/annotate/frame/{fn}")["boxes"] if b["label"]}
    same = len(has) == len(want) and all(abs(want.get(int(label), -99) - x) <= 1 for label, x in has)
    return p.js("!/Edited \\(saved when/.test(document.body.textContent)"), same, has, want


def show(p, fn):
    """open a frame of the scene shown (its cell of the strip), looked at"""
    p.js(f"[...document.querySelectorAll('.bx-cell')].find((c) => c.title.startsWith('Frame {fn}')).click(); true")
    p.ready(fn)
    time.sleep(0.4)


def go_to(p, fn, wait=True):
    """open a frame anywhere, without reloading the page (the Frame box)"""
    p.js("(() => { const i = [...document.querySelectorAll('input[type=number]')].find((x) => /^Frame/.test(x.parentElement.textContent)"
         " && x.parentElement.querySelector('button, input') && x.offsetParent);"
         f" Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value').set.call(i, '{fn}'); i.dispatchEvent(new Event('input', {{bubbles: true}})); window.__jump = i; }})(); true")
    time.sleep(0.2)
    p.js("window.__jump.dispatchEvent(new KeyboardEvent('keydown', {key: 'Enter', bubbles: true})); true")
    if wait:
        p.ready(fn)
    time.sleep(0.4)


def click_row(p, fn):
    p.js(f"document.querySelector('[data-skipped-frame=\"{fn}\"]').click(); true")
    p.ready(fn)
    time.sleep(0.4)


def swap_labels(p, a, b):
    """give the box of fly a the label b, by hand (the two change places)"""
    n = p.js(f"[...document.querySelectorAll('.sl-side table tbody tr')].findIndex((r) => r.cells[0].textContent.trim().split(/\\s/)[0] === '{a}')")
    p.js(f"document.querySelectorAll('.sl-side table tbody tr')[{n}].click(); true")
    time.sleep(0.2)
    p.js(f"[...document.querySelectorAll('.bx-labels .bx-label')].find((x) => x.textContent === '{b}').click(); true")
    time.sleep(1)


def enter(p, fn):
    p.js("document.activeElement?.blur(); window.dispatchEvent(new KeyboardEvent('keydown', {key: 'Enter', code: 'Enter', bubbles: true})); true")
    p.ready(fn + 1)
    idle(p)


def flags(base, s):
    d = get(base, f"/api/annotate/uncertain?start={s['start']}&length={s['length']}&{QUERY}")["swaps"]
    return {int(k): [x for x in v if x.get("frame") is None] for k, v in d.items() if any(x.get("frame") is None for x in v)}


def frames_of(s):
    return range(s["start"], s["start"] + s["length"])


def as_proposed(base, s):
    return {fn: places(get(base, f"/api/annotate/frame/{fn}?{QUERY}")["boxes"]) for fn in frames_of(s)}


def saved_places(base, frames):
    return {fn: places(get(base, f"/api/annotate/frame/{fn}")["boxes"]) for fn in frames}


def exchanged(was, now, a, b):
    """frames where a and b are the other way round than `was`, and those where they are not"""
    yes, no = [], []
    for fn in now:
        p, q = was[fn], now[fn]
        if a in p and b in p and a in q and b in q and far(p[a], p[b]) > 25:
            (yes if far(q[a], p[b]) + far(q[b], p[a]) < far(q[a], p[a]) + far(q[b], p[b]) else no).append(fn)
    return yes, no


def follows(was, now, a, b):
    """frames where fly a is (not) where b was proposed"""
    yes = [fn for fn in now if a in now[fn] and b in was[fn] and far(now[fn][a], was[fn][b]) <= 25]
    return yes, [fn for fn in now if fn not in yes]


def main():
    with private_server(to_relpath(EXP), WORK) as base:
        c = chrome(base)
        p = Page(c, base)
        try:
            scenes = get(base, "/api/annotate/scenes")["scenes"]
            k = next(i for i, s in enumerate(scenes) if s["start"] <= FRAME < s["start"] + s["length"])
            s, apart = scenes[k], scenes[k + 1]
            first, last = s["start"], s["start"] + s["length"] - 1
            whole = set(frames_of(s))
            start = saved()
            p.open(first)
            p.js("localStorage.setItem('fh-annotate-continuity', '2'); localStorage.setItem('fh-annotate-split', '1'); true")
            swaps = flags(base, s)
            F = min(swaps)
            anchor = get(base, f"/api/annotate/frame/{apart['start']}?{QUERY}")["anchor"]["frame_number"]
            check("the scene fits the test", not whole & start and len(swaps) >= 3 and first < F and apart["start"] > last + 1 and anchor < F,
                  f"scene {first}–{last}, possible swaps {sorted(swaps)}; scene {apart['start']} is followed from {anchor}")
            proposed = as_proposed(base, s)
            p.open(first)
            time.sleep(1.5)

            # 1: frames after it looked at, another scene opened
            later = max(swaps) + 5
            show(p, later)
            go_to(p, apart["start"])
            now = save_all(p)
            check("saved: the frames before the first possible swap, nothing after it", now - start == set(range(first, F)),
                  f"{first}–{F - 1} saved, {later} (opened) and {len(whole) - (F - first) - 1} others not")
            got = rows(p)
            text = got.get(F, "")
            check("one row, with flies, reason and the frames that wait", set(got) == {F} and all(x["why"] in text for x in swaps[F])
                  and f"{span(F + 1, last)} and {apart['length']} in 1 later scene wait for this one" in text, got)
            head = p.js(f"{LIST}.querySelector('.bx-skipped-head b').textContent")
            check("says how many", f"{F - first} saved" in head and f"{last - F + 1 + apart['length']} wait" in head, head)
            p.shot("held_list")
            if PHONE:
                over = p.js("document.documentElement.scrollWidth - document.documentElement.clientWidth")
                check("no sideways scroll", over <= 0, over)
                box = p.js(f"(() => {{ const r = {LIST}.getBoundingClientRect(); return [r.left, r.top, r.right, r.bottom]; }})()")
                check("the list is in view", box[0] >= 0 and box[1] >= 0 and box[2] <= 391 and box[3] <= 844, box)
                sizes = p.js(f"[...{LIST}.querySelectorAll('button')].map((b) => Math.round(b.getBoundingClientRect().height))")
                check("tap targets", min(sizes) >= 40, sizes)
                x, y = p.js(f"(() => {{ const r = document.querySelector('[data-skipped-frame=\"{F}\"]').getBoundingClientRect(); return [r.left + 60, r.top + r.height / 2]; }})()")
                p.c.send("Input.dispatchTouchEvent", {"type": "touchStart", "touchPoints": [{"x": x, "y": y}]})
                p.c.send("Input.dispatchTouchEvent", {"type": "touchEnd", "touchPoints": []})
                p.ready(F)
                time.sleep(0.5)
                check("a tap opens it", "opened, not saved yet" in rows(p)[F], F)
                p.shot("held_opened")
                now = save_all(p)
                nxt = min(rows(p))
                check("then Save all goes on to the next one", now - start == set(range(first, nxt)) and nxt in swaps and nxt > F, f"up to {nxt}")
                return

            # 2
            p.open(first)
            p.js("[...document.querySelectorAll('.bx-scenes button, .sl-list button')].find((b) => /^All/.test(b.textContent))?.click(); true")
            time.sleep(1)
            row = p.js(f"[...document.querySelectorAll('.bx-scenes tr')].find((r) => r.cells[1]?.textContent === ({first}).toLocaleString())?.cells[3].textContent || ''")
            check("the scene is still to do", row.startswith(f"{F - first}/{s['length']}"), row)
            check("the list is kept over a reload", rows(p).get(F) == text, rows(p))
            check("Save all again: nothing more", save_all(p) == now and set(rows(p)) == {F})
            p.js(f"{LIST}.querySelector('[aria-label=Dismiss]').click(); true")
            time.sleep(0.3)
            check("dismissed", not rows(p))
            check("and listed again by the next Save all", save_all(p) == now and set(rows(p)) == {F})

            # 3: looked at, not saved
            click_row(p, F)
            check("a click opens it", "opened, not saved yet" in rows(p)[F])
            show(p, F + 1)
            show(p, F)
            check("looking at it saves nothing", saved() == now)
            # the doubtful pair furthest apart there, if possible the second in no other doubt; `follows` and `exchanged`
            # tell flies apart from 25 px on
            others = [n for fn in swaps for x in swaps[fn] for n in x["flies"]]
            pairs = [(m, n) for x in swaps[F] if len(x["flies"]) == 2 for m, n in (x["flies"], x["flies"][::-1]) if far(proposed[F][m], proposed[F][n]) > 25]
            a, b = max(pairs, key=lambda q: (others.count(q[1]) == 1, far(proposed[F][q[0]], proposed[F][q[1]])))
            swap_labels(p, a, b)
            p.shot("held_correcting")
            enter(p, F)
            now = saved()
            check("corrected, Enter saves that frame alone", now - start == set(range(first, F + 1)))
            check(f"with {a} and {b} exchanged", exchanged(proposed, saved_places(base, [F]), a, b)[0] == [F])
            check("the row says it is checked and what comes next", "checked" in rows(p).get(F, "") and f"Save all goes on with {span(F + 1, last)}" in rows(p)[F], rows(p))
            p.shot("held_checked")
            asked = [F]
            while True:
                now = save_all(p)
                inside = [fn for fn in rows(p) if first <= fn <= last]
                if not inside:
                    break
                n = inside[0]
                check(f"then up to the next possible swap, {n}", n in swaps and n > asked[-1] and now - start == set(range(first, n)),
                      f"{n - asked[-1] - 1} frames more saved")
                if len(asked) > 1:
                    clean, same, has, want = open_frame(p, base)
                    check(f"{asked[-1]}, open, is shown as it was saved", clean and same, "" if clean and same else (clean, has, want))
                asked.append(n)
                click_row(p, n)
                if len(asked) > 10:
                    break
            check("every possible swap was asked about", asked == [fn for fn in sorted(swaps) if fn != F + 1], asked)     # F + 1 was opened above
            if apart["start"] in rows(p):       # flies still together at the end of this scene: the next one asks once more
                check("the next scene says the doubt is from before it", "before this scene" in rows(p)[apart["start"]], rows(p))
                click_row(p, apart["start"])
                now = save_all(p)
            check("then the scene is saved to its end, and the one that waited with it", whole <= now and set(frames_of(apart)) <= now, f"{len(now - start)} frames")
            yes, no = follows(proposed, saved_places(base, range(F, last + 1)), a, b)
            check("every frame after the correction has the corrected flies", not no and len(yes) == last - F + 1, f"{a} where {b} was proposed in {len(yes)} frames, not in {no}")
            check("nothing is listed any more", not p.js(f"!!{LIST}"), rows(p))

            # 4: a scene overlapping / following the one with a possible swap; one apart, followed from elsewhere
            i, t = next((i, t) for i, t in enumerate(scenes) if i > k + 1 and not set(frames_of(t)) & saved() and flags(base, t)
                        and scenes[i + 1]["start"] <= t["start"] + t["length"] and min(flags(base, t)) > t["start"])
            u = scenes[i + 1]
            G = min(flags(base, t))
            own = next(x for x in scenes[i + 2:] if (get(base, f"/api/annotate/frame/{x['start']}?{QUERY}")["anchor"] or {}).get("frame_number", 0) > u["start"] + u["length"] and not flags(base, x))
            before = saved()
            for x in (t, u, own):       # (u's first frames can be t's last)
                go_to(p, max(x["start"], t["start"] + t["length"]) if x is u else x["start"])
            now = save_all(p)
            check("the scene after it waits too, one with its own tracking does not", now - before == set(range(t["start"], G)) | set(frames_of(own)),
                  f"{t['start']}–{t['start'] + t['length'] - 1} held from {G}, next scene {u['start']}–{u['start'] + u['length'] - 1}, {own['start']} saved")
            check("in one row", set(rows(p)) == {G} and f"{span(G + 1, u['start'] + u['length'] - 1)} wait" in rows(p)[G], rows(p))

            # 5: a frame changed by hand after a possible swap not checked
            v = next(x for j, x in enumerate(scenes) if j > i + 1 and scenes[j - 1]["start"] + scenes[j - 1]["length"] < x["start"] and not set(frames_of(x)) & saved() and len(flags(base, x)) >= 2 and min(flags(base, x)) > x["start"]
                     and max(flags(base, x)) + 6 < x["start"] + x["length"])
            fl = flags(base, v)
            H, end = min(fl), v["start"] + v["length"] - 1
            hand = max(fl) + 4
            was = as_proposed(base, v)
            a, b = fl[H][0]["flies"]
            x, y = [n for n in was[hand] if n not in {m for w in fl.values() for d in w for m in d["flies"]}][:2]
            p.js("localStorage.removeItem('fh-annotate-skipped'); true")
            p.open(v["start"])
            time.sleep(1.5)
            show(p, hand)
            swap_labels(p, x, y)
            show(p, hand + 1)
            show(p, v["start"])
            idle(p)
            before = saved()
            check("a frame changed by hand is saved when left, the one its labels are carried into is not", hand in before and hand + 1 not in before)
            now = save_all(p)
            check("Save all: only the frames before the possible swap", now - before == set(range(v["start"], H)), f"{H} not checked, {hand} changed by hand")
            click_row(p, H)
            swap_labels(p, a, b)
            enter(p, H)
            for _ in range(8):
                now = save_all(p)
                inside = [fn for fn in rows(p) if fn <= end]
                if not inside or inside[0] >= hand:
                    break
                click_row(p, inside[0])
            clean, same, has, want = open_frame(p, base)
            check("the open frame is shown as it was saved", clean and same, "" if clean and same else (clean, has, want))
            check("the frame changed by hand is asked about", inside == [hand] and "saved before frame" in rows(p)[hand], rows(p))
            check("the frames before it are saved, those after it wait", set(range(v["start"], hand + 1)) <= now and not set(range(hand + 1, end + 1)) & now)
            p.shot("held_changed_before")
            yes, no = exchanged(was, saved_places(base, range(H, hand + 1)), a, b)
            check("it still has the flies the wrong way round, the ones before it do not", no == [hand], (yes, no))
            click_row(p, hand)
            swap_labels(p, a, b)
            now = save_all(p)
            yes, no = exchanged(was, saved_places(base, range(H, end + 1)), a, b)
            check("corrected there: the scene is saved to its end with the corrected flies", set(frames_of(v)) <= now and not no and not p.js(f"!!{LIST}"),
                  f"{a} and {b}: {len(yes)} frames exchanged, not in {no}")
            yes, _ = exchanged(was, saved_places(base, range(hand, end + 1)), x, y)
            check("and with the change made by hand", hand in yes and len(yes) >= end - hand, (x, y, len(yes)))

            # 6: split off
            other = next(x for j, x in enumerate(scenes) if x["start"] > first + 1000 and scenes[j - 1]["start"] + scenes[j - 1]["length"] < x["start"] and not set(frames_of(x)) & saved() and flags(base, x))
            n = len(flags(base, other))
            p.js("localStorage.setItem('fh-annotate-split', '0'); localStorage.removeItem('fh-annotate-skipped'); true")
            p.open(other["start"])
            time.sleep(0.5)
            save_all(p)
            check("split off: every frame saved, no list", set(frames_of(other)) <= saved() and not p.js(f"!!{LIST}"),
                  f"scene {other['start']}, {other['length']} frames, {n} possible swaps if split")
        finally:
            c.close()


if __name__ == "__main__":
    main()
    finish()
