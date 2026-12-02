"""Annotate tab in headless Chrome: a possible swap of two flies after their blob was split reaches a person, on a
SCRATCH COPY of an experiment (annotate_split.py's arguments: VIDEOS EXPERIMENT WORKDIR FRAME [--phone]; refused under
/flyhostel_data).

FRAME: in a scene whose split proposal (continuity v2, Split merged flies) has possible swaps in frames nobody saved.
Checks, printing PASS / FAIL lines: every such frame is listed as uncertain and marked in the strip; J stops on it and
says the reason with both flies' numbers; "Where to look" has it as its first region, around both flies; the scene is
easy neither by rules nor learned; nothing is saved. Screenshots in WORKDIR."""
import time

from annotate_split import EXP, FRAME, PHONE, Page, check, chrome, content, finish, get, private_server, to_relpath, WORK
from annotate_uncertain import CELLS, QUERY, jump


def easy(base, method):
    while True:
        e = get(base, f"/api/annotate/scenes?easy={method}&{QUERY}")["easy"]
        if not e.get("pending"):
            return e
        time.sleep(5)


def main():
    with private_server(to_relpath(EXP), WORK) as base:
        c = chrome(base)
        p = Page(c, base)
        try:
            scenes = get(base, "/api/annotate/scenes")["scenes"]
            s = next(s for s in scenes if s["start"] <= FRAME < s["start"] + s["length"])
            first, last = s["start"], s["start"] + s["length"] - 1
            data = {fn: get(base, f"/api/annotate/frame/{fn}?{QUERY}") for fn in range(first, last + 1)}
            flagged = {fn: d["swaps"] for fn, d in data.items() if d.get("swaps")}
            check("the scene has possible swaps", bool(flagged), {fn: w[0]["why"] for fn, w in flagged.items()})
            why = dict(get(base, f"/api/annotate/uncertain?start={first}&length={s['length']}&{QUERY}")["frames"])
            check("each is an uncertain frame, with both flies in the reason",
                  all(fn in why and x["why"] in why[fn] and all(str(f) in x["why"] for f in x["flies"]) for fn, w in flagged.items() for x in w))
            for method in ("rules", "learned"):
                e = easy(base, method)
                check(f"the scene is not easy ({method})", not e.get("error") and str(first) not in e["scenes"], f"{len(e['scenes'])} easy scenes")
            p.open(first)
            p.js("localStorage.setItem('fh-annotate-continuity', '2'); localStorage.setItem('fh-annotate-split', '1'); true")
            p.open(first)
            before = content()
            p.wait("document.querySelectorAll('.bx-strip .bx-uncertain').length > 0", "marks in the strip", 60)
            marked = {first + i for i in p.js(f"{CELLS}.map((x, i) => (x.classList.contains('bx-uncertain') ? i : -1)).filter((i) => i >= 0)")}
            check("the strip marks them", set(flagged) <= marked, sorted(marked))
            met = set()
            while True:
                at, text = jump(p)
                if "No uncertain frame left" in text:
                    break
                if at not in flagged:
                    continue
                met.add(at)
                x = flagged[at][0]
                region = p.js("document.querySelector('.bx-region:not(.bx-region-resolved)')?.textContent || ''")
                check(f"frame {at}: J says it, Where to look has it first", x["why"] in text and x["why"] in region, region)
                if len(met) == 1:
                    p.js("document.querySelector('.bx-region').click(); true")
                    time.sleep(1)
                    p.shot("split_swap")
            check("J stopped on every one", met == {fn for fn in flagged if fn > first}, sorted(met))
            check("nothing was saved", content() == before)
        finally:
            c.close()


main()
finish()
