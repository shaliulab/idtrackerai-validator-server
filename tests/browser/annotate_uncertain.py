"""Annotate tab in headless Chrome: "Uncertain ▶" / J, the next uncertain frame of the scene, on a SCRATCH COPY of an
experiment (annotate_split.py's arguments: VIDEOS EXPERIMENT WORKDIR FRAME [--phone]; refused under /flyhostel_data).

FRAME: not saved, in a scene with uncertain frames nobody saved. Checks, printing PASS / FAIL lines:
1. with Continuity v1 it says what it needs and stays;
2. with v2 + Split merged flies the strip marks the frames of /api/annotate/uncertain, and J goes through them from
   the scene's start, in order, with their reasons, then says none is left and stays; the whole annotations database
   is as before;
3. a label changed on one of them: J saves that frame and no other, and the frames after it follow from it.
--phone: the same jumps with the touch bar's button, on a 390 x 844 touch screen. Screenshots in WORKDIR."""
import time

from annotate_split import EXP, FRAME, PHONE, Page, check, chrome, content, finish, get, private_server, to_relpath, WORK

CELLS = "[...document.querySelectorAll('.bx-strip .bx-cell')]"
BUTTON = "[data-action=next-uncertain" + ("-touch]" if PHONE else "]")
QUERY = "continuity=2&split=1"


def frame(p):
    return int(p.js("document.querySelector('section.bx-view').dataset.frame"))


def flash(p):
    return p.js("document.querySelector('.bx-flash')?.textContent || ''")


def jump(p):
    """presses it; (frame open afterwards, what it says)"""
    p.wait("!document.querySelector('.bx-flash')", "the last message gone", 10)
    p.js(f"document.querySelector('{BUTTON}').click(); true") if PHONE else p.key("j", "KeyJ")
    text = p.wait("document.querySelector('.bx-flash')?.textContent", "an answer", 60)
    at = frame(p)
    p.ready(at)
    return at, text


def main():
    with private_server(to_relpath(EXP), WORK) as base:
        c = chrome(base)
        p = Page(c, base)
        try:
            scenes = get(base, "/api/annotate/scenes")["scenes"]
            s = next(s for s in scenes if s["start"] <= FRAME < s["start"] + s["length"])
            first, last = s["start"], s["start"] + s["length"] - 1
            p.open(first)
            p.js("localStorage.setItem('fh-annotate-continuity', '1'); true")
            p.open(first)
            at, text = jump(p)
            check("v1: says it needs v2 and stays", at == first and "Continuity v2" in text, text)
            p.js("localStorage.setItem('fh-annotate-continuity', '2'); localStorage.setItem('fh-annotate-split', '1'); true")
            p.open(first)
            listed = get(base, f"/api/annotate/uncertain?start={first}&length={s['length']}&{QUERY}")["frames"]
            why = dict((fn, w) for fn, w in listed)
            p.wait("document.querySelectorAll('.bx-strip .bx-uncertain').length > 0", "marks in the strip", 60)
            marked = [first + i for i in p.js(f"{CELLS}.map((x, i) => (x.classList.contains('bx-uncertain') ? i : -1)).filter((i) => i >= 0)")]
            check("the strip marks them", marked == list(why), f"{len(marked)} of {s['length']} frames")
            before = content()
            ahead, seen = [fn for fn in why if fn > first], []
            for i in range(len(ahead) + 1):
                at, text = jump(p)
                if "No uncertain frame left" in text:
                    break
                seen.append(at)
                shown = p.js("document.querySelector('[data-annotate-why]')?.textContent || ''")
                if at not in why or not all(w in shown and w in text for w in why[at]):
                    check("the reasons are shown", False, (at, why.get(at), shown, text))
                    break
                if i == 1:
                    time.sleep(0.5)
                    if PHONE:
                        p.js("document.querySelector('.bx-strip').scrollIntoView({block: 'start'}); window.scrollBy(0, -60); true")
                    p.shot("uncertain_jump")
            check("it goes through them in order, with the reasons", seen == ahead, f"{len(seen)} jumps over {last - first + 1} frames")
            check("none left: says so and stays in the scene", "No uncertain frame left" in text and frame(p) == (ahead[-1] if ahead else first), text)
            p.shot("uncertain_none_left")
            time.sleep(1)
            check("the annotations database is as before", content() == before, f"{len(before['frames'])} frames saved, {len(before['log'])} log rows")
            if PHONE:
                over = p.js("document.documentElement.scrollWidth - document.documentElement.clientWidth")
                check("no sideways scroll", over <= 0, over)
                return

            # a correction at one of them: saved when it is left, and the frames after follow from it
            fn = ahead[0]
            p.open(fn)
            data = get(base, f"/api/annotate/frame/{fn}?{QUERY}")
            nxt = get(base, f"/api/annotate/frame/{fn + 1}?{QUERY}")
            a, b = [x["label"] for x in data["boxes"] if not x.get("note") and x["label"]][:2]
            i = next(k for k, x in enumerate(data["boxes"]) if x["label"] == a)
            p.js(f"document.querySelectorAll('.sl-side table tbody tr')[{i}].click(); true")
            time.sleep(0.2)
            p.js(f"[...document.querySelectorAll('.bx-labels .bx-label')].find((b) => b.textContent === '{b}').click(); true")
            time.sleep(0.5)
            at, text = jump(p)
            time.sleep(1)
            after = content()
            new = {r[0] for r in after["frames"]} - {r[0] for r in before["frames"]}
            check("an edited frame is saved when left, no other", new == {fn} and at > fn, f"{sorted(new)}, now at {at}")
            saved = get(base, f"/api/annotate/frame/{at}?{QUERY}")
            check("the frame opened follows from it", saved["anchor"] == {"frame_number": fn, "kind": "saved"}, saved["anchor"])
            swap = {a: b, b: a}
            then = get(base, f"/api/annotate/frame/{fn + 1}?{QUERY}")

            def spots(d, m):
                return {m.get(x["label"], x["label"]): (round(x["x0"]), round(x["y0"])) for x in d["boxes"] if x["label"] in (a, b)}
            check("the correction goes on to the next frames", spots(then, {}) == spots(nxt, swap), (a, b, spots(then, {})))
            check("the open page shows it", f"saved frame {fn:,}" in p.header(), p.header()[:110])
        finally:
            c.close()


if __name__ == "__main__":
    main()
    finish()
