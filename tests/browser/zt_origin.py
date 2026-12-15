"""The ZT the Group viewer and the Annotate tab show, in headless Chrome against a SCRATCH server (refused when the
experiment's folder is under /flyhostel_data: the Annotate tab may make its sidecar there), desktop size.

    python tests/browser/zt_origin.py BASE_URL OUTDIR FRAME

The expected ZT of FRAME is the Ethograms tab's (/api/ethogram/<fly>/locate: flyhostel's origin, the pose's t), which
both tabs now share (zt_origin.py). Opens ?tab=group_viewer&frame= and ?tab=annotate&frame= on the loaded experiment,
checks the text "HH:MM:SS" of that ZT in the Group viewer and "ZT HH:MM:SS" in the Annotate frame header (ZT0 at 12, the
tab's default; the experiment's reference_hour must be 12), and that the old one (one hour later) is not there. Screenshots
zt_group_viewer.png and zt_annotate.png in OUTDIR; PASS / FAIL lines, exit 1 on a failure."""
import json
import os
import sys
import tempfile
import time
import urllib.parse

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from review_sets import DESKTOP, Page, check, get, FAILED  # noqa: E402
from idtrackerai_validator_server.pe_record import Chrome  # noqa: E402


def hms(seconds):
    s = int(seconds)
    return f"{s // 3600:02d}:{(s % 3600) // 60:02d}:{s % 60:02d}"


def main():
    base, out, frame = sys.argv[1].rstrip("/"), sys.argv[2], int(sys.argv[3])
    os.makedirs(out, exist_ok=True)
    info = json.loads(get(base, "/api/current_experiment"))
    if os.path.realpath(info["basedir"]).startswith("/flyhostel_data") or info["basedir"].startswith("/flyhostel_data"):
        sys.exit("refused: the experiment's folder is under /flyhostel_data, use a scratch copy")
    flat = info["experiment"].replace("/", "_")
    flies = json.loads(get(base, "/api/ethogram/flies"))
    fly = (flies.get("flies") if isinstance(flies, dict) else flies)[0]
    fly = fly["fly"] if isinstance(fly, dict) else fly
    zt = json.loads(get(base, f"/api/ethogram/{urllib.parse.quote(fly)}/locate?frame_number={frame}"))["zt"]
    now, old = hms(zt), hms(zt + 3600)
    clock = json.loads(get(base, f"/api/annotate/frame/{frame}"))["clock"]
    check("Annotate clock = Ethograms ZT + ZT0", abs(clock - 12 * 3600 - zt) < 0.01, f"{clock} vs {zt}")
    rows = json.loads(get(base, f"/api/tracking/{frame}"))["tracking_data"]
    check("Group viewer ZT = Ethograms ZT", rows and abs(rows[0]["t"] - zt) < 0.01, rows[0]["t"] if rows else None)
    print(f"     {flat} frame {frame}: ZT {now} (was {old})", flush=True)
    text = "document.body.innerText"
    with tempfile.TemporaryDirectory() as work:
        chrome = Chrome(work)
        try:
            chrome.open_page()
            page = Page(chrome, base, DESKTOP, False)
            page.open(f"/?tab=group_viewer&experiment={flat}&frame={frame}")
            try:
                page.wait(f"{text}.includes({json.dumps(now)})", 60, "Group viewer ZT")
                time.sleep(2)
                check("Group viewer shows ZT " + now, True)
            except TimeoutError as error:
                check(f"Group viewer shows ZT {now}: {error}", False)
            check("Group viewer does not show " + old, not page.js(f"{text}.includes({json.dumps(old)})"))
            page.shot(os.path.join(out, "zt_group_viewer.png"))
            page.js("localStorage.removeItem('fh-annotate-zt0'); true")
            page.open(f"/?tab=annotate&experiment={flat}&frame={frame}")
            try:
                page.wait(f"{text}.includes({json.dumps('ZT ' + now)})", 90, "Annotate ZT")
                time.sleep(3)
                check("Annotate tab shows ZT " + now, True)
            except TimeoutError as error:
                check(f"Annotate tab shows ZT {now}: {error}", False)
            header = (f"[...document.querySelectorAll('div, section, header')].map(e => e.innerText)"
                      f".filter(t => t && t.includes({json.dumps(f'{frame:,}')}) && t.includes('ZT ') && t.length < 300)")
            headers = page.js(header) or []
            check("the Annotate frame header shows ZT " + now + ", not " + old,
                  headers and any("ZT " + now in h for h in headers) and not any("ZT " + old in h for h in headers),
                  headers[:1])
            page.shot(os.path.join(out, "zt_annotate.png"))
        finally:
            chrome.close()
    print("FAILED: " + ", ".join(FAILED) if FAILED else "ALL PASSED", flush=True)
    sys.exit(1 if FAILED else 0)


if __name__ == "__main__":
    main()
