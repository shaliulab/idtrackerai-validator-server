"""Annotate tab in headless Chrome: the keyboard shortcuts under the boxes table, hidden unless asked for, on a SCRATCH
COPY of an experiment (annotate_split.py's arguments: VIDEOS EXPERIMENT WORKDIR FRAME [--phone]; refused under
/flyhostel_data). FRAME: not saved, the frame after it not either, with boxes.

Real clicks and keys (CDP input events, so the focus moves as a person's would). Checks, printing PASS / FAIL lines:
hidden in a new browser; a click shows it, another hides it; kept after a reload; after the click the focus is where it
was and the tab's keys do what they did (Space nothing, →, ←, Tab, Enter saves and goes on); ? does the same; reached
with the keyboard, Enter and Space press it; the room goes to the boxes table; dark mode, full screen; How to use lists
every shortcut the text names. Screenshots in WORKDIR."""
import re
import time

from annotate_split import EXP, FRAME, PHONE, Page, check, chrome, content, finish, private_server, to_relpath, WORK

TOGGLE = "document.querySelector('[data-action=annotate-shortcuts]')"
SHOWN = "!!document.querySelector('.bx-help')"
KEYS = {"Enter": 13, " ": 32, "ArrowRight": 39, "ArrowLeft": 37, "Tab": 9, "Escape": 27, "?": 191}


def press(p, key, code=None, shift=False):
    for kind in ("rawKeyDown", "keyUp"):
        p.c.send("Input.dispatchKeyEvent", {"type": kind, "key": key, "code": code or key, "modifiers": 8 if shift else 0,
                                            "windowsVirtualKeyCode": KEYS[key]})
        if kind == "rawKeyDown" and key in ("Enter", " "):      # as a real keyboard: Enter / Space press a focused button
            p.c.send("Input.dispatchKeyEvent", {"type": "char", "key": key, "text": "\r" if key == "Enter" else " "})
    time.sleep(0.3)


def click(p):
    p.js(f"{TOGGLE}.scrollIntoView({{block: 'center'}}); true")
    x, y = p.js(f"(() => {{ const r = {TOGGLE}.getBoundingClientRect(); return [r.x + r.width / 2, r.y + r.height / 2]; }})()")
    if PHONE:
        p.c.send("Input.dispatchTouchEvent", {"type": "touchStart", "touchPoints": [{"x": x, "y": y}]})
        p.c.send("Input.dispatchTouchEvent", {"type": "touchEnd", "touchPoints": []})
    else:
        for kind in ("mousePressed", "mouseReleased"):
            p.c.send("Input.dispatchMouseEvent", {"type": kind, "x": x, "y": y, "button": "left", "clickCount": 1})
    time.sleep(0.4)


def heights(p):
    """room of the boxes table and of the whole side panel, px"""
    return p.js("['.sl-side .ov-scroll', '.sl-side'].map((s) => Math.round(document.querySelector(s).getBoundingClientRect().height))")


def at(p):
    return int(p.js("document.querySelector('section.bx-view').dataset.frame"))


def main():
    with private_server(to_relpath(EXP), WORK) as base:
        c = chrome(base)
        p = Page(c, base)
        try:
            p.open(FRAME)
            check("hidden in a new browser", not p.js(SHOWN) and p.js(f"{TOGGLE}.getAttribute('aria-expanded')") == "false",
                  p.js(f"{TOGGLE}.textContent"))
            time.sleep(1)
            if PHONE:
                p.js("document.querySelector('[data-action=annotate-shortcuts]').scrollIntoView({block: 'center'}); true")
                time.sleep(0.3)
                p.shot("shortcuts_hidden")
                check("a finger hits it (40 px)", p.js(f"{TOGGLE}.getBoundingClientRect().height") >= 40)
                click(p)
                check("a tap shows it, the touch gestures too", p.js(SHOWN) and "two fingers" in p.js("document.querySelector('.bx-help').innerText"))
                p.js("document.querySelector('[data-action=annotate-shortcuts]').scrollIntoView({block: 'center'}); true")
                time.sleep(0.3)
                p.shot("shortcuts_shown")
                click(p)
                check("a tap hides it", not p.js(SHOWN))
                over = p.js("document.documentElement.scrollWidth - document.documentElement.clientWidth")
                check("no sideways scroll", over <= 0, over)
                return
            p.js(f"{TOGGLE}.scrollIntoView({{block: 'center'}}); true")
            time.sleep(0.5)
            hidden = heights(p)
            p.shot("shortcuts_hidden")
            before, focus = content(), p.js("document.activeElement.tagName")
            click(p)
            shown = heights(p)
            check("a click shows it", p.js(SHOWN) and p.js(f"{TOGGLE}.getAttribute('aria-expanded')") == "true")
            check("hidden, its room is the boxes table's", hidden[0] >= shown[0] + 60 and hidden[1] == shown[1],
                  f"table {shown[0]} -> {hidden[0]} px of {hidden[1]}")
            check("the click leaves the focus where it was", p.js("document.activeElement.tagName") == focus, focus)
            p.shot("shortcuts_shown")
            text = p.js("document.querySelector('.bx-help').innerText")
            p.open(FRAME)
            check("still shown after a reload", p.js(SHOWN))
            click(p)
            check("a click hides it", not p.js(SHOWN))
            # the keys afterwards
            press(p, " ", "Space")
            check("Space after the click does not press it", not p.js(SHOWN) and at(p) == FRAME)
            press(p, "ArrowRight"); p.ready(FRAME + 1)
            press(p, "ArrowLeft"); p.ready(FRAME)
            check("arrows step frames after it", at(p) == FRAME)
            press(p, "Tab")
            check("Tab selects a box", p.js("document.querySelectorAll('.sl-side tr.pose-selected').length") == 1)
            press(p, "Escape")
            check("nothing saved so far", content() == before)
            press(p, "Enter"); p.ready(FRAME + 1)
            time.sleep(1.5)
            new = {r[0] for r in content()["frames"]} - {r[0] for r in before["frames"]}
            check("Enter saves the frame and opens the next one", new == {FRAME} and not p.js(SHOWN), sorted(new))
            p.open(FRAME + 1)
            check("still hidden after a reload", not p.js(SHOWN))
            # the keyboard alone
            press(p, "?", "Slash", shift=True)
            first = p.js(SHOWN)
            press(p, "?", "Slash", shift=True)
            check("? shows and hides it", first and not p.js(SHOWN))
            p.js(f"{TOGGLE}.focus(); true")
            press(p, "Enter")
            first = p.js(SHOWN)
            press(p, " ", "Space")
            check("focused with the keyboard, Enter and Space press it, saving nothing", first and not p.js(SHOWN) and at(p) == FRAME + 1)
            p.js("document.activeElement.blur(); true")
            # full screen, dark
            p.js("localStorage.setItem('theme', 'dark'); document.documentElement.dataset.theme = 'dark'; true")
            p.key("m", "KeyM")
            p.wait("!!document.querySelector('.bx-full')", "full screen")
            time.sleep(1)
            click(p)
            check("works in full screen", p.js(f"{SHOWN} && !!document.querySelector('.bx-full')"))
            p.shot("shortcuts_full_dark")
            p.key("m", "KeyM")
            # every key it names is in How to use
            helps = p.js("document.querySelector('#help-shortcuts, .help-keys-grid')?.textContent || ''")
            if not helps:
                p.js("[...document.querySelectorAll('.tab')].find((t) => /How to use/.test(t.textContent)).click(); true")
                p.wait("!!document.querySelector('.help-keys-grid')", "How to use")
            rows = p.js("""(() => { const g = [...document.querySelectorAll('.help-keys-grid > *')].find((e) => /^Annotate/.test(e.textContent));
                           return [...g.querySelectorAll('tr')].map((r) => r.cells[0].textContent).join(' | '); })()""")
            names = ["N", "Shift+N", "H", "1", "Shift+1", "Shift+0", "Ctrl+Shift+1", "U", "Del", "Tab", "Enter", "Ctrl+S", "←", "→", "D", "F",
                     "G", "Shift+G", "J", "P", "Shift+P", "C", ".", "Z", "Shift+Z", "M", "Ctrl+Z", "?", "Esc", "Wheel", "double click", "Drag"]
            missing = [k for k in names if not re.search(r"(?<![\w+])" + re.escape(k) + r"(?!\w)", rows)]
            check("How to use lists every one", not missing, missing or f"{len(names)} keys")
            check("the names are those of the text", all(k in text for k in ("N / Shift+N", "Ctrl+S", "J:", "M:", "P:", "C:", "U:", "Z / Shift+Z")))
        finally:
            c.close()


if __name__ == "__main__":
    main()
    finish()
