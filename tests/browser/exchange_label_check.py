"""Drive exchange, Check labels findings sent to an annotator without integrating (exchange_problems.py `label_check`),
end to end on two SCRATCH servers sharing a scratch rclone remote (a local folder remote is fine):

    python tests/browser/exchange_label_check.py PUB_BASE ANN_BASE EXPERIMENT OUTDIR [--phone]

Before: PUB published EXPERIMENT (minimal or full), ANN downloaded it, PUB saved two labels swapped in one frame
(e.g. 9 <-> 10), ran Check labels (it lists the swap) and pressed Send problems (no integration needed). Then,
printing PASS / FAIL lines:
1. ANN pulls: its Annotate tab lists the publisher's Check labels findings in their own section, with the time;
2. a row opens its frame (in a minimal bundle too); the annotator swaps the two labels back (label key, Enter saves)
   and ticks "looked at";
3. ANN uploads, PUB imports (the annotator's side) and runs Check labels again: the finding is gone;
4. PUB sends again, ANN pulls: the old list is gone (marks too), Check labels "nothing found".
Screenshots in OUTDIR. Refuses servers whose experiment folder is under /flyhostel_data."""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import exchange_problems as base  # noqa: E402  (its helpers: call, job, pull, Page)
from exchange_problems import PANEL, call, check, job, pull, results  # noqa: E402

PUB, ANN, EXP = base.PUB, base.ANN, base.EXP
SECTION = f"{PANEL}.querySelector('[data-label-check-sent]')"


def label_check(server):
    """Check labels until it answers for the boxes saved now: its entries"""
    for _ in range(240):
        status, out = call(server, "/api/annotate/label_check", {"experiment": EXP})
        if status == 200:
            return out["result"]["entries"]
        if status != 202:
            raise RuntimeError(f"label_check: {status} {out}")
        time.sleep(3)
    raise TimeoutError("label_check")


def main():
    for server in (PUB, ANN):
        _, cur = call(server, "/api/current_experiment")
        if cur.get("realpath") and cur["realpath"].startswith("/flyhostel_data"):
            sys.exit(f"refused: {server} serves {cur['realpath']}")
    _, local = call(ANN, f"/api/exchange/local?experiment={EXP}")
    check("the annotator's copy", (local.get("exchange") or {}).get("role") == "annotator", local.get("exchange"))

    # 1. pull: the publisher's Check labels findings
    result, _ = pull(ANN)
    _, info = call(ANN, "/api/annotate/scenes")
    sent, found = info.get("problems_from"), info.get("label_check_from")
    check("pull brings the Check labels findings", found and found["entries"], result.get("refreshed"))
    # with an integration too, both are sent, each with its time
    check("sent with the Check labels' time" + ("" if sent and sent.get("integration") else ", without integration"),
          sent and sent.get("label_checked_at") and (not sent.get("integration") or sent.get("integrated_at")),
          {k: sent.get(k) for k in ("integration", "integrated_at", "label_checked_at", "n_items")} if sent else None)
    entry = found["entries"][0]
    key, fn, (a, b) = f"label:{entry['sig']}", entry["frame"], entry["flies"][:2]

    p = base.Page(ANN)
    try:
        start = info["scenes"][0]["start"] if info["scenes"] else fn
        p.open(start)
        p.js(f"{PANEL}.open = true; true")
        summary = p.js(f"{PANEL}.querySelector('summary').textContent")
        check("panel marked as the publisher's Check labels", "Check labels at" in summary and "0 of" in summary
              and (not sent.get("integration") or "integration at" in summary), summary)
        section = p.js(f"{SECTION}?.innerText || ''")
        check("own section with frame, flies and message", "Check labels (the publisher's" in section
              and f"flies {a}, {b}" in section and entry["what"][:40] in section, section[:300])
        row = f"{SECTION}.querySelector('[data-label-finding=\"{entry['sig']}\"]')"
        check("no search / send buttons on the copy", p.js(f"!{PANEL}.querySelector('[data-action=lasting-search], [data-action=send-problems]')"))
        p.shot("annotator_label_check_panel", panel=True)

        # 2. click: its frame (inside the bundle), swap the labels back, mark
        p.js(f"{row}.click(); true")
        p.ready(fn)
        check("row opens its frame", True, fn)
        frame = call(ANN, f"/api/annotate/frame/{fn}")[1]
        idx = next(i for i, x in enumerate(frame["boxes"]) if x["label"] == str(b))
        p.shot("annotator_label_check_frame")
        p.js(f"document.querySelectorAll('.sl-side table tbody tr')[{idx}].click(); true")
        time.sleep(0.3)
        label = str(a)
        if len(label) == 1:
            p.key(label, f"Digit{label}")
        else:
            p.js(f"[...document.querySelectorAll('.bx-labels button')].find((x) => x.textContent.trim() === '{label}').click(); true")
        time.sleep(0.5)
        p.key("Enter")
        p.wait(f"(async () => {{ const r = await fetch('/api/annotate/frame/{fn}'); const d = await r.json(); "
               f"return d.saved && d.boxes[{idx}].label === '{label}'; }})()", "fix saved", 60)
        check("fix saved by the annotator", True, f"box {idx}: {b} -> {a} (and {a} -> {b})")
        p.js(f"{PANEL}.open = true; {PANEL}.querySelector('[data-seen=\"{key}\"]').click(); true")
        p.wait(f"{PANEL}.querySelector('summary').textContent.includes('1 of')", "looked at")
        seen = call(ANN, "/api/annotate/scenes")[1]["problems_from"]["seen"]
        check("looked at kept on the server", key in seen, list(seen))
        p.shot("annotator_label_check_looked_at", panel=True)

        # 3. upload, import, Check labels again on the publisher
        up = job(ANN, "/api/exchange/upload", {"experiment": EXP})
        check("upload", up["result"]["frames"] > 0, up["result"])
        _, meta = call(PUB, "/api/exchange/experiments?refresh=1")
        me = call(ANN, "/api/exchange/status")[1]["annotator_effective"]
        annotator = next(x for e in meta["experiments"] if e["experiment"] == EXP for x in e["annotators"] if x["name"] == me)
        check("upload says how many were looked at", (annotator.get("problems") or {}).get("seen") == 1, annotator.get("problems"))
        imp = job(PUB, "/api/exchange/import", {"experiment": EXP, "annotator": annotator["name"]})
        _, applied = call(PUB, "/api/exchange/apply", {"job_id": imp["id"], "prefer": "remote"})
        check("import takes the fix", applied.get("taken", 0) + applied.get("conflicts_remote", 0) > 0, applied)
        entries = label_check(PUB)
        check("Check labels comes back clean", not any(e["sig"] == entry["sig"] or e["frame"] == fn for e in entries),
              [(e["kind"], e["flies"], e["frame"]) for e in entries])

        # 4. new list replaces the old one
        old = sent["sent_at"]
        job(PUB, "/api/exchange/send_problems", {"experiment": EXP})
        pull(ANN)
        info = call(ANN, "/api/annotate/scenes")[1]
        now = info["problems_from"]
        check("new list replaced the old one", now["sent_at"] > old and not now["seen"]
              and not (info.get("label_check_from") or {}).get("entries"), {k: now[k] for k in ("n_items", "kinds")})
        p.open(start)
        p.js(f"{PANEL}.open = true; true")
        section = p.js(f"{SECTION}?.innerText || ''")
        check("panel: Check labels found nothing", "nothing found" in section, section[:200])
        p.shot("annotator_label_check_round2", panel=True)
    finally:
        p.close()
    print(f"{sum(results)} of {len(results)} passed", flush=True)
    sys.exit(0 if all(results) else 1)


if __name__ == "__main__":
    main()
