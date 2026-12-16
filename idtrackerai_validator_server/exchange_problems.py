"""
exchange_problems.py  —  the problems of the publisher's last integration and / or last Check labels, sent to the
annotators of the Drive exchange (gdrive_exchange.py), who can neither integrate nor check labels on their own instance.

The publisher integrates or runs Check labels (Annotate tab), then "Send problems to annotators" writes
`<basedir>/flyhostel/validation/exchange_problems.json` (FILE) and publishes it with the experiment:

    {format, experiment, sent_at, sent_by, integrated_at,     integrated_at = the newest of the files read
     problems: read_problems(),                               validator_problem_frames.csv: frames still with problems
     checks: read_checks(),                                   integration_checks.json: fragments with more than one
                                                              identity, stretches with flies missing
     lasting: the lasting swaps result (suspects) or null,    lasting_swaps.py, without its local review set
     label_check: label_check.last_findings() or null,        the last Check labels: {checked, current, entries
                                                              [{sig, kind, flies, frame, first, last, what, reach, …}]},
                                                              findings marked fine left out; integrated_at null
                                                              when only Check labels ran
     items: [{key, kind, frame}],                             one per row of the Annotate tab's panel (`seen` keys)
     frames: [[first, last]]}                                 what a minimal bundle must hold to show them (bundle_frames)

Full copies get it with the folder and with every pull (gdrive_exchange.PULL_FILES); minimal bundles hold it and
the frames it points at (exchange_bundle.export adds `frames` to the clips, the cut database and the contours), so
sending problems of a minimal publish builds and syncs the bundle again (only chunks whose frames changed are
encoded again). A new send replaces the file: the old list is gone.

The annotator's Annotate tab shows it in place of their own integration files ("After the last integration",
marked as the publisher's, with its times), with the same click-to-jump. Each row can be marked as looked at:
`exchange_problems_seen.json` (SEEN_FILE) next to it, {sent_at, seen: {key: {at, by}}}, local, never sent (only
its counts go with an upload's meta.json); marks of another sent_at are dropped.
"""
import json
import os
import time

FILE = "exchange_problems.json"
SEEN_FILE = "exchange_problems_seen.json"
FORMAT = 1
CONTEXT = 3              # frames shown around each flagged frame / stretch end
LASTING_CONTEXT = 10     # frames around a lasting swap's jump
SPAN_MAX = 40            # of a long stretch only its first and last SPAN_MAX frames are bundled


def _validation(basedir):
    return os.path.join(basedir, "flyhostel", "validation")


def path_of(basedir):
    return os.path.join(_validation(basedir), FILE)


def read(basedir):
    try:
        with open(path_of(basedir)) as handle:
            doc = json.load(handle)
    except (OSError, ValueError):
        return None
    return doc if isinstance(doc, dict) and doc.get("format") == FORMAT else None


def _write_json(path, value):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path + ".tmp", "w") as handle:
        json.dump(value, handle, indent=1)
    os.replace(path + ".tmp", path)


def items_of(problems, checks, lasting, label_check=None):
    """One item per row of the panel: {key, kind, frame} (frame = where its row jumps to)"""
    items = [{"key": f"label:{e['sig']}", "kind": "label", "frame": e["frame"]} for e in (label_check or {}).get("entries") or []]
    for c in (checks or {}).get("fragment_conflicts") or []:
        others = [i for i in c.get("identities", []) if not i.get("majority")] or c.get("identities", [])
        first = min((i["first_frame"] for i in others), default=None)
        items.append({"key": f"conflict:{c['chunk']}:{c['fragment']}", "kind": "conflict", "frame": first})
    for m in (checks or {}).get("missing_stretches") or []:
        items.append({"key": f"missing:{m['first_frame']}", "kind": "missing", "frame": m["first_frame"]})
    for x in (lasting or {}).get("suspects") or []:
        items.append({"key": f"lasting:{x['id']}", "kind": "lasting", "frame": x["frame"]})
    for p in (problems or {}).get("frames") or []:
        items.append({"key": f"frame:{p['frame_number']}", "kind": "frame", "frame": p["frame_number"]})
    return items


def _span(first, last, context=CONTEXT):
    """Frame ranges showing a stretch: whole when short, else its two ends"""
    if last - first + 1 <= 2 * SPAN_MAX:
        return [(first - context, last + context)]
    return [(first - context, first + SPAN_MAX), (last - SPAN_MAX, last + context)]


def frame_ranges(problems, checks, lasting, label_check=None):
    """[(first, last)] of the frames the panel's rows point at, with context (merged)"""
    ranges = []
    for e in (label_check or {}).get("entries") or []:
        # the frames whose names are wrong (whole when short, else their ends), the frame its row opens and where it is undone
        ranges += _span(int(e["first"]), int(e["last"]))
        for f in {e["frame"], e.get("until", e["last"])}:
            ranges.append((f - CONTEXT, f + CONTEXT))
    for p in (problems or {}).get("frames") or []:
        ranges.append((p["frame_number"] - CONTEXT, p["frame_number"] + CONTEXT))
    for c in (checks or {}).get("fragment_conflicts") or []:
        for i in c.get("identities", []):
            ranges += _span(int(i["first_frame"]), int(i["last_frame"]))
    for m in (checks or {}).get("missing_stretches") or []:
        ranges += _span(int(m["first_frame"]), int(m["last_frame"]))
    for x in (lasting or {}).get("suspects") or []:
        ranges.append((x["frame"] - LASTING_CONTEXT, x["frame"] + LASTING_CONTEXT))
        if x.get("end") is not None and x["end"] != x["frame"]:
            ranges.append((x["end"] - CONTEXT, x["end"] + CONTEXT))
    merged = []
    for a, b in sorted((max(0, int(a)), int(b)) for a, b in ranges):
        if merged and a <= merged[-1][1] + 1:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    return merged


def bundle_frames(doc, lo=None, hi=None):
    """Set of frames a minimal bundle must hold for this doc (clipped to [lo, hi])"""
    out = set()
    for a, b in (doc or {}).get("frames") or []:
        a = a if lo is None else max(lo, a)
        b = b if hi is None else min(hi, b)
        out.update(range(a, b + 1))
    return out


def build(basedir, lasting_state=None, sent_by="", label_check=None):
    """The doc of the last integration (and label_check, the last Check labels' findings) of the experiment in
    basedir (not written)"""
    from idtrackerai_validator_server.box_annotations import read_checks, read_problems
    from idtrackerai_validator_server.experiments import to_flat
    problems = read_problems(basedir)
    checks = read_checks(basedir)
    lasting = None
    result = (lasting_state or {}).get("result")
    if result:
        lasting = {k: v for k, v in result.items() if k not in ("set",)}
        lasting["outdated"] = (lasting_state or {}).get("outdated")
    stamps = [x.get("mtime") for x in (problems, checks) if x and x.get("mtime")]
    items = items_of(problems, checks, lasting, label_check)
    return {"format": FORMAT, "experiment": to_flat(basedir), "sent_at": time.time(), "sent_by": sent_by,
            "integrated_at": max(stamps) if stamps else None, "label": (checks or {}).get("label"),
            "problems": problems, "checks": checks, "lasting": lasting, "label_check": label_check,
            "label_checked_at": (label_check or {}).get("checked"),
            "items": items, "n_items": len(items), "frames": frame_ranges(problems, checks, lasting, label_check)}


def write(basedir, doc):
    _write_json(path_of(basedir), doc)


def summary(doc):
    if not doc:
        return None
    kinds = {}
    for item in doc.get("items") or []:
        kinds[item["kind"]] = kinds.get(item["kind"], 0) + 1
    integrated = doc.get("problems") is not None or doc.get("checks") is not None
    return {"sent_at": doc.get("sent_at"), "sent_by": doc.get("sent_by"), "integrated_at": doc.get("integrated_at"),
            "integration": integrated, "label_checked_at": doc.get("label_checked_at"),
            "label_check_current": (doc.get("label_check") or {}).get("current"),
            "label": doc.get("label"), "n_items": doc.get("n_items", 0), "kinds": kinds}


# ---------------------------------------------------------------- looked at (annotator, local)

def read_seen(basedir, doc=None):
    """{key: {at, by}} of the current doc (marks of an older list are not returned)"""
    doc = doc if doc is not None else read(basedir)
    try:
        with open(os.path.join(_validation(basedir), SEEN_FILE)) as handle:
            seen = json.load(handle)
    except (OSError, ValueError):
        return {}
    if not doc or seen.get("sent_at") != doc.get("sent_at"):
        return {}
    return seen.get("seen") or {}


def set_seen(basedir, key, on, by=""):
    doc = read(basedir)
    if doc is None:
        raise LookupError("no problems were sent for this experiment")
    keys = {item["key"] for item in doc.get("items") or []}
    if key not in keys:
        raise KeyError(key)
    seen = read_seen(basedir, doc)
    if on:
        seen[key] = {"at": time.time(), "by": by}
    else:
        seen.pop(key, None)
    _write_json(os.path.join(_validation(basedir), SEEN_FILE), {"sent_at": doc.get("sent_at"), "seen": seen})
    return seen


def seen_counts(basedir):
    doc = read(basedir)
    if doc is None:
        return None
    return {"sent_at": doc.get("sent_at"), "items": doc.get("n_items", 0), "seen": len(read_seen(basedir, doc))}


def for_annotator(basedir, role):
    """What the Annotate tab shows in place of the local integration files, or None: on an annotator's copy, the
    publisher's doc (its validator_problem_frames.csv / integration_checks.json, which a full copy also has, may be of
    an integration that was not sent)"""
    if role != "annotator":
        return None
    return read(basedir)
