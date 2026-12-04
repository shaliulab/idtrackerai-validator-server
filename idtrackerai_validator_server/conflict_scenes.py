"""Which scenes the Annotate tab's video of doubtful scenes shows (conflict_video.py): the places the app's own checks
doubt, put together, ranked and said in plain words. Pure functions: nothing here reads the image or writes anything.

A place = {kind, frame (the doubtful moment: the first frame after it), marks (every frame where something changes),
flies ([(namespace, name)]: ("fly", identity of the validated tables) or ("label", local identity, chunk)), p (how likely it
is a mistake), seconds (how long the mistake would last), what / long (words), sig (Check labels' mark, label entries only)}.

Kinds: "tables" (the QC tab's swap check, swaps.py), "labels" (Check labels, label_check.py), "merged" (flies split from a
merged blob that may have swapped, continuity.RunV2), "uncertain" (frames whose proposal should be looked at).

The probabilities were set on the four 12X of 2026-11 with what people corrected in them (docs/conflict_video_2026-12.md):
strong exchanges in the tables and in the saved labels were nearly always real, "onto" jumps mostly tracking noise, about
half of the merged-flies flags a swap. They rank, they are not more than that."""
import math
import re

KINDS = {"tables": "possible swap in the tables", "labels": "Check labels", "merged": "merged flies",
         "uncertain": "uncertain proposal"}

MERGE_S = 2.0              # places closer than this are one scene, when they are about the same flies or the same spot
MERGE_PX_BODIES = 3.5      # ... the same spot: flies closer than this many body lengths
REACH_S = 5.0              # marks further than this from the doubtful moment are said, not shown
AT_ONCE_S = 0.2            # the reasons of an uncertain scene: those so close to its moment
MAX_FLIES = 4              # followed by the camera
MIN_P = 0.02
FEW_S = 10.0

UNCERTAIN = (              # (what the reason holds, how likely a mistake, what to say)
    ("no frame to follow identities", 0.10, "nothing to follow the flies from in this chunk: the boxes are idtrackerai's"),
    ("no fly claimed", 0.10, "a fly was found that fits none of the known ones"),
    ("reappeared", 0.08, "a fly that was not seen for a while is back, named by the place that was left"),
    ("placed from idtrackerai", 0.08, "a fly got its name from idtrackerai, not from where it was"),
    ("crossing", 0.06, "two flies are so close that the name could go to either"),
    ("best guess", 0.10, "the solver could only guess which fly this is"),
    ("add box for", 0.05, "a fly has no box: nothing was found where it should be"),
    ("check the box added", 0.03, "a box was added where a fly is barely visible"),
    ("extra box", 0.01, "there are two boxes on one fly"),
    ("check the label", 0.04, "the solver is not sure of a name"),
    ("delete the box", 0.02, "there may be a box too many"),
    ("left unassigned", 0.05, "two boxes were proposed for one fly"),
    ("lost", 0.03, "a fly is no longer seen"),
    ("new idtrackerai fragment", 0.02, "idtrackerai lost the track of a fly and started a new one"),
    ("detections instead of", 0.01, "the number of flies found changes"),
)
UNCERTAIN_OTHER = 0.05
UNCERTAIN_MAX = 0.12
MERGED_P = 0.4


def weight(seconds):
    """Importance of a mistake lasting so long: a frame 1, 10 s 2, 10 min 3.8, 12 h 5.6. Not the time itself: one unlikely
    place reaching the end of the recording would come before every sure short swap."""
    return 1 + math.log10(1 + max(0.0, seconds))


def score(p, seconds):
    """What the scenes are sorted by: a sure mistake of one frame comes before an unlikely one lasting hours"""
    return p ** 1.5 * weight(seconds)


def duration(seconds):
    if seconds < 1:
        return f"{seconds:.2f} s"
    if seconds < 60:
        return f"{seconds:.1f} s"
    if seconds < 3600:
        return f"{seconds / 60:.1f} min"
    return f"{seconds / 3600:.1f} h"


def and_list(names):
    names = [str(n) for n in names]
    return "".join(names) if len(names) < 2 else ", ".join(names[:-1]) + " and " + names[-1]


# ---- the checks' findings as places ------------------------------------------------------------------------------

def table_places(events, source, sides, fps, end, saved=None):
    """Places of the swap check's events (swaps.compute_swaps). sides: {index of the event: ((lid before, lid after) of a,
    the same of b)} for the validated tables: idtrackerai's local identity each fly had in the seconds before and after
    (0 = the fly has no rows there), which tells a swap that stays from a jump that came back. end: last tracked frame.
    saved: frames a person saved; events of the machine tables inside them were looked at."""
    out = []
    for i, e in enumerate(events):
        flies = [k for k in (e["a"], e["b"]) if k]
        ns = "fly" if source == "validated" else "label"
        s = e["score"]
        if source == "machine" and saved is not None and e["start"] - 1 in saved and e["end"] in saved:
            continue
        p = {"exchange": 0.5 + 0.45 * s, "takeover": 0.25 + 0.5 * s}.get(e["type"], 0.04 + 0.45 * s)
        before_after = sides.get(i)
        stays, why, known = True, "", False          # known: the names afterwards tell that it stays
        tables = "the validated tables" if source == "validated" else "idtrackerai's tracking"
        if before_after and len(before_after) == 2 and e["b"]:
            (a0, a1), (b0, b1) = before_after
            if a0 and b0 and a1 == b0 and b1 == a0 and a0 != b0 and (e["type"] != "onto" or s >= 0.4):
                p, why, known = max(p, 0.85), "It does not come back.", True
            elif (a0 and not a1) or (b0 and not b1):
                lost = e["a"] if a0 and not a1 else e["b"]
                p, why, known = max(p, 0.35), f"Afterwards fly {lost} is missing in {tables} for a while.", True
            elif a0 == a1 and (b0 == b1 or not b0):
                stays, why = False, "The names are back on the same flies soon after."
                p = p if e["type"] == "exchange" else p * 0.4
        if not e.get("net_swap", True) and source == "machine":
            stays, why = False, "They change back at once."
        last = e["end"]
        seconds = (end - e["frame"] + 1) / fps if stays else max(1, last - e["start"] + 1) / fps
        long = f"if it is a swap, to the end of the tracking ({duration(seconds)})" if stays \
            else f"a short one: {last - e['start'] + 1} frame{'s' if last > e['start'] else ''}"
        a, b = e["a"], e["b"] or None
        if e["type"] == "exchange":
            what = f"In {tables} flies {a} and {b} change places from one frame to the next."
        elif b is None:
            what = f"In {tables} the name of fly {a} jumps to a fly without a name."
        elif e["type"] == "takeover":
            what = f"In {tables} the name of fly {a} jumps to where fly {b} was, and fly {b} is gone."
        else:
            what = f"In {tables} the name of fly {a} jumps next to fly {b}."
        out.append({"kind": "tables", "source": source, "frame": e["frame"],
                    "marks": sorted({e["start"], e["frame"], e["end"] + (1 if e["end"] > e["start"] else 0)}),
                    "flies": [(ns, k) if ns == "fly" else (ns, k, e["chunk"]) for k in flies],
                    "p": min(p, 0.95), "seconds": seconds, "what": f"{what} {why}".strip(), "long": long, "type": e["type"], "known": known or not stays})
    return out


def _l(label):
    """A label inside a place's words: in_fly_numbers writes the name the fly is drawn with"""
    return f"‹{label}›"


def _in_words(entry):
    """Check labels' entry with its labels as _l"""
    return {**entry, "flies": [_l(f) for f in entry["flies"]],
            "fragments": [{**f, **({"runs": [[a, b, _l(label), *rest] for a, b, label, *rest in f["runs"]]} if "runs" in f else {})}
                          for f in entry.get("fragments") or []]}


def already_corrected(place):
    """The boxes saved now do not have this jump of the tables: they were corrected after the tables were written"""
    place["p"] *= 0.25
    place["what"] += " The boxes saved now do not have it: the tables are older than that correction."
    place["long"] = "until the tables are written again from the boxes of now (Integrate, Write validated tables)"


def label_places(entries, describe, fps, end, fine=()):
    """Places of Check labels' entries (label_check.check); describe = label_check.describe. Those marked fine are left out."""
    out = []
    for e in entries:
        if e["sig"] in fine:
            continue
        p = {"exchange": 0.92, "double": 0.75, "same_place": 0.7}[e["kind"]] * (0.35 if e["doubtful"] else 1)
        seconds = (end - e["first"] + 1 if e["effect"] == "later" else e["frames"]) / fps
        what, reach = describe(_in_words(e), e["frames"] / fps)
        marks = {e["frame"], e["first"]}
        if e["kind"] == "exchange" and e.get("undone"):
            marks.add(e["until"] + 1)
        out.append({"kind": "labels", "frame": e["frame"], "marks": sorted(marks),
                    "flies": [("label", str(f), e["chunk"]) for f in e["flies"]], "p": p, "seconds": seconds,
                    "what": what, "long": reach, "sig": e["sig"], "doubtful": bool(e["doubtful"])})
    return out


def _lasts(frame, end, saved_after, fps):
    """(seconds, words): how long a wrong proposal of this frame would go on: to the next frame somebody saved"""
    if saved_after is not None:
        seconds = (saved_after - frame) / fps
        return seconds, f"to frame {saved_after:,}, the next one somebody saved ({duration(seconds)})"
    seconds = (end - frame + 1) / fps
    return seconds, f"nobody saved a frame after it in this chunk: it can go on to the end of the tracking ({duration(seconds)})"


def merged_places(swaps, chunksize, fps, end, saved_after):
    """Places of the merged-flies flags: {frame: [{flies, why[, frame]}]} of box_annotations.uncertain_frames. Flags of one
    pair in frames close together are one. saved_after(frame) -> next saved frame of its chunk or None."""
    out, open_ = [], {}
    for fn in sorted(swaps):
        for s in swaps[fn]:
            at = s.get("frame", fn)
            flies = tuple(sorted(str(f) for f in s["flies"]))
            kept = open_.get(flies)
            if kept is not None and at - kept["marks"][-1] <= MERGE_S * fps and at // chunksize == kept["frame"] // chunksize:
                kept["marks"] = sorted({*kept["marks"], at})
                continue
            seconds, long = _lasts(at, end, saved_after(at), fps)
            why = s["why"].split(" (frame ")[0]
            kept = {"kind": "merged", "frame": at, "marks": [at], "flies": [("label", f, at // chunksize) for f in flies],
                    "p": MERGED_P, "seconds": seconds, "long": f"if they swapped, {long}",
                    "what": f"Flies {and_list(map(_l, flies))} were one blob and came apart: which is which? ({why})"}
            open_[flies] = kept
            out.append(kept)
    return out


def uncertain_places(frames, chunksize, fps, end, saved_after):
    """Places of the uncertain frames [[frame, [why]]]: frames closer than MERGE_S are one.
    Never more likely than UNCERTAIN_MAX: these are frames to look at, most proposals are right."""
    groups = []
    for fn, why in frames:
        why = [w for w in why if "swap" not in w]
        if not why:
            continue
        if groups and fn - groups[-1][-1][0] <= MERGE_S * fps and fn - groups[-1][0][0] <= 2 * REACH_S * fps \
                and fn // chunksize == groups[-1][0][0] // chunksize:
            groups[-1].append((fn, why))
        else:
            groups.append([(fn, why)])
    def reasons(group):
        found = {}             # words -> (p, frame, flies)
        for fn, why in group:
            for w in why:
                p, words = next(((p, text) for key, p, text in UNCERTAIN if key in w), (UNCERTAIN_OTHER, w))
                m = re.search(r"(?:best guess|box added for fly|the label|fly|flies) (\d+)", w)
                found.setdefault(words, [p, fn, set()])
                if m:
                    found[words][2].add(m.group(1))
        return sorted(found.items(), key=lambda kv: -kv[1][0])

    out = []
    for group in groups:
        best = reasons(group)
        miss = 1.0
        for _, (p, _, _) in best:
            miss *= 1 - p
        p = min(1 - miss, UNCERTAIN_MAX)
        frame = best[0][1][1]
        # shown and said: what is doubtful at that moment, not in another corner some seconds later
        best = reasons([g for g in group if abs(g[0] - frame) <= AT_ONCE_S * fps])
        seconds, long = _lasts(frame, end, saved_after(frame), fps)
        flies = list(dict.fromkeys(f for _, (_, _, fs) in best for f in sorted(fs, key=int)))[:MAX_FLIES]
        said = []
        for words, (_, _, fs) in best[:3]:
            said.append(words + (f" ({'fly' if len(fs) == 1 else 'flies'} {and_list([_l(f) for f in sorted(fs, key=int)])})" if fs else ""))
        text = "; ".join(said)
        out.append({"kind": "uncertain", "frame": frame, "marks": [frame],
                    "flies": [("label", f, frame // chunksize) for f in flies], "p": p, "seconds": seconds,
                    "what": text[0].upper() + text[1:] + ".", "long": f"if the proposal is wrong, {long}"})
    # one look at a chunk says how good its proposals are: its second place counts half, the third a third, ...
    nth = {}
    for p in sorted(out, key=lambda p: (-score(p["p"], p["seconds"]), p["frame"])):
        chunk = p["frame"] // chunksize
        p["nth"] = nth[chunk] = nth.get(chunk, 0) + 1
    return out


# ---- scenes -------------------------------------------------------------------------------------------------------

def same_flies(p, q):
    return bool(set(p["flies"]) & set(q["flies"]))


def in_fly_numbers(places, fly_of):
    """The places with their labels as fly numbers of the whole recording, fly_of(chunk, label) -> identity or None
    (CONCATENATION_VAL), also in their words: the same fly has the same name in the tables' places and in the labels' ones, and in
    every chunk. None (no validated tables): the labels."""
    out = []
    for p in places:
        def name(label, chunk):
            return str((fly_of(chunk, label) if fly_of else None) or label)
        flies = [("fly", name(f[1], f[2])) if f[0] == "label" and fly_of and fly_of(f[2], f[1]) else (f[0], str(f[1]), *f[2:])
                 for f in p["flies"]]
        chunk = next((f[2] for f in p["flies"] if f[0] == "label"), None)
        out.append({**p, "flies": flies, "what": re.sub("‹([^›]*)›", lambda m: name(m.group(1), chunk), p["what"])})
    return out


def settle(places, fps):
    """A jump of the tables that nothing says the end of, where Check labels found the same flies' labels exchanged and back
    within FEW_S in the saved boxes (which the tables were made from): as short as that."""
    short = [q for q in places if q["kind"] == "labels" and q["seconds"] <= FEW_S]
    for p in places:
        if p["kind"] == "tables" and not p["known"]:
            for q in short:
                if abs(q["frame"] - p["frame"]) <= MERGE_S * fps and set(p["flies"]) <= set(q["flies"]):
                    p.update(seconds=q["seconds"], long=q["long"])
                    break
    return places


def choose(places, n, fps, near=None):
    """The n worst scenes of the places, worst first: each starts from the worst place left and takes in the places within
    MERGE_S that are about the same flies or (near(place, place)) the same spot. A scene: {frame, marks, flies, parts (its
    places, worst first), p, seconds, score, also (places of it too far away to be shown)}."""
    places = sorted((dict(p, score=score(p["p"], p["seconds"]) / p.get("nth", 1)) for p in places if p["p"] >= MIN_P),
                    key=lambda p: (-p["score"], p["frame"]))
    scenes = []
    for p in places:
        home = None
        for s in scenes:
            gap = min(abs(m - q) for m in p["marks"] for q in s["marks"] + s["more"])
            if gap <= MERGE_S * fps and (any(same_flies(p, q) for q in s["parts"])
                                         or (near is not None and any(near(p, q) for q in s["parts"][:2]))):
                home = s
                break
        if home is None:
            if len(scenes) < n:
                scenes.append({"frame": p["frame"], "marks": [], "more": [], "flies": [], "parts": []})
                home = scenes[-1]
            else:
                continue
        home["parts"].append(p)
        for m in p["marks"]:
            here = abs(m - home["frame"]) <= REACH_S * fps
            if m not in home["marks"] and m not in home["more"]:
                home["marks" if here else "more"].append(m)
        for f in p["flies"]:
            if f not in home["flies"] and len(home["flies"]) < MAX_FLIES and p["score"] >= 0.3 * home["parts"][0]["score"]:
                home["flies"].append(f)
    for s in scenes:
        s["marks"], s["more"] = sorted(s["marks"]), sorted(s["more"])
        miss = 1.0
        for p in s["parts"]:
            miss *= 1 - p["p"]
        s["p"], s["seconds"] = 1 - miss, s["parts"][0]["seconds"]
        # the scene's own likelihood with the length of its worst place: several doubts about one spot raise it
        s["score"] = round(max(s["parts"][0]["score"], score(min(1 - miss, 0.97), s["seconds"]) / s["parts"][0].get("nth", 1)), 4)
        s["kinds"] = list(dict.fromkeys(p["kind"] for p in s["parts"]))
    scenes.sort(key=lambda s: (-s["score"], s["frame"]))
    for i, s in enumerate(scenes):
        s["n"] = i + 1
    return scenes


def how_likely(p):
    return "very likely a mistake" if p >= 0.8 else "likely a mistake" if p >= 0.5 else "may be a mistake" if p >= 0.2 \
        else "probably right, worth a look"


def words(scene):
    """(what is doubtful, how long) of a scene: its worst place, and what else is there"""
    main = scene["parts"][0]
    others = [p for p in scene["parts"][1:] if p["kind"] != main["kind"]]
    what = main["what"]
    seen = {main["kind"]}
    for p in others:
        if p["kind"] not in seen:
            seen.add(p["kind"])
            what += {"tables": " The tables jump here too.", "labels": " Check labels lists it too.",
                     "merged": " The flies were one blob here.", "uncertain": " The proposal is uncertain here too."}[p["kind"]]
    long = main["long"][0].upper() + main["long"][1:]
    if not long.endswith("."):
        long += "."
    return what, long


# ---- timeline -----------------------------------------------------------------------------------------------------

BEFORE_S, AFTER_S = 2.0, 3.0
SLOW_S, MEDIUM_S = 8 / 47, 20 / 47      # around a mark: 1/9 and 1/3 of real speed at 47 fps and 30 video frames per second
HOLD_S = 1.5
CARD_S = 2.0
VIDEO_FPS = 30


def plan(marks, frame, fps, lo=None, hi=None):
    """[(recording frame, video frames it is shown for)] and the two held frames (the last before the doubtful moment, the
    first after it). Every recording frame is shown, slower near the marks. lo / hi: first / last frame there is."""
    a = min(marks) - round(BEFORE_S * fps)
    b = max(marks) + round(AFTER_S * fps)
    a, b = a if lo is None else max(a, lo), b if hi is None else min(b, hi)
    out = []
    # 1/9 and 1/3 of real speed whatever the recording's frame rate; elsewhere every frame once at 47 fps
    slow, medium, real = (max(1, round(9 * VIDEO_FPS / fps)), max(1, round(3 * VIDEO_FPS / fps)), max(1, round(VIDEO_FPS / fps)))
    for fn in range(a, b + 1):
        d = min(abs(fn - m + 0.5) for m in marks) / fps
        out.append((fn, slow if d <= SLOW_S else medium if d <= MEDIUM_S else real))
    step = max(1, round(fps / (2 * VIDEO_FPS)))     # 150 fps: not every frame of the part at normal speed
    if step > 1:
        out = [(fn, k) for fn, k in out if k > 1 or fn % step == 0 or fn in (frame - 1, frame)]
    return out, (frame - 1, frame)


def plan_seconds(frames_and_repeats):
    """Length in the video of a plan, with its card and the two holds"""
    held = 2 * round(HOLD_S * VIDEO_FPS)
    return CARD_S + (sum(k for _, k in frames_and_repeats) + held) / VIDEO_FPS


def typical_seconds(fps):
    return plan_seconds(plan([10 ** 6], 10 ** 6, fps)[0])
