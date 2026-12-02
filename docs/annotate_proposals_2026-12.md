# Fewer Annotate edits: two boxes for merged flies, jump to the next uncertain frame (2026-12-01)

Follow-up to [annotate_proposals_2026-11.md](annotate_proposals_2026-11.md). Baseline: continuity v2
(`continuity.RunV2`). Same data, ground truth and protocols (step, cold), replayed with the harness of that study
plus `annotate_proposals_2026-12/harness/`.

Answer:

- **A. Two boxes for merged flies**: when a fly is not detected and a detection near its last position has a blob
  ≥ 1.6× the median area, the blob is split in two and both flies are proposed in it. On 12X, **edits −51 %**
  (step: 2927 → 1440; frames entirely right 96.2 → 97.8 %), a stretch proposed with no input inside it is entirely
  right in **83.3 % instead of 76.2 %**. Frames made worse: 1 of 35,827 (step), 9 of 32,273 (cold). The boxes, cut
  from the blob across its major axis, are a median **7.8 px** from the person's box, IoU ≥ 0.5 in **87 %** (today
  the merged pair gets the blob's box, IoU ≥ 0.5 in 8 %). Small groups (≤ 6 flies) barely change (they rarely merge).
- **B. Jump to the next uncertain frame**: with A and a flag rule of 6 structural events + crossings without
  identity, a person stepping through a 12X stretch would look at **19 % of its frames**, make **1011 edits instead
  of 1317** (stepping through every frame with A) or 2799 (v2 today), and the frames accepted without being looked
  at are **99.0 % entirely right, 99.95 % of identities right**. Adding "every frame with a split" to the flags: 25 %
  of frames looked at, 99.4 % / 99.96 %.
- A works on its own and makes B much better (without A, the same flags leave 3.5× as many errors in the frames
  not looked at). Both are prototyped behind opt-in switches, defaults unchanged.

## Data

Sidecars and scene_qc.csv copied (2026-12-01 ~22:30) — the same frames as the 2026-11-25 snapshot (no frame saved
since); experiment databases read with `mode=ro`; the split frames segmented from the recordings (read only). The
harness reproduces the earlier study's v2 numbers exactly (12X: 96.2 % / 2927 edits / 76.2 % / 2799).

## A. Two boxes for merged flies

### What is left under v2

On 12X, v2 leaves 1036 *missing fly*, 360 *extra ghost* and 151 *ghost misplaced* edits (step). Of the missing
flies, 62 % are within 50 px of a detection whose blob is > 1.4× the median area (median 2×): two touching flies
segmented as one. v2 gives that detection to one of them and keeps the other where it was last seen; when the pair
moves, the kept fly stays behind; and in 22 % of merged blobs the person's two boxes do not contain the centroid at
all (it falls between the flies), so the detection's label is itself an edit. In the person's frames, the two boxes
of a merged pair are 59 px apart (median), the box of the fly without detection 36 px from the blob centroid.

### Rule (`RunV2(split=True)`)

After v2's matching, a fly not detected whose last position is ≤ `MERGE_NEAR_PX` (80) from a detection ≥
`MERGE_RATIO` (1.6) × the frame's median detection area is put in that blob: two points `MERGE_HALF_K` (0.67) ×
√median area (≈ 30 px) either side of the centroid along the line to the lost fly's last position; the lost fly's
half is the one on its side, the detection's fly the other; the lost fly's position then follows its half (so when
the pair parts, each takes its side). The detection's note gets "merged with fly B: split in two" (medium). Boxes
(`box_annotations.split_boxes`): the blob's contour (the proposal has it already) filled and cut across its major
axis, each half's bounding box (+4 px, ≥ 50 px), the half nearer the lost fly's point being its; without contour,
boxes of the frame's fly size on the points. ~1 ms a split, the tracker itself unchanged in cost.

Scoring a split: the detection is right when the person's label of it is one of the two flies (or the person left it
unlabelled); the other half must be within the ghost tolerance (max(40 px, half the box)) of the person's box of
that fly, as kept flies are.

### Results (identities, all experiments)

| tracker | 12X step right | 12X step edits | 12X cold right | 12X cold edits | others step | others cold |
|---|---|---|---|---|---|---|
| v2 | 96.2 % | 2927 | 76.2 % | 2799 | 97.6 % (401) | 81.6 % (368) |
| **v2 + split** | **97.8 %** | **1440** | **83.3 %** | **1317** | 97.6 % (393) | 82.0 % (349) |
| ratio 1.4 | 97.8 % | 1435 | 83.3 % | 1314 | 97.6 % | 82.0 % |
| ratio 1.8 | 97.8 % | 1510 | 82.8 % | 1406 | | |
| ratio 2.0 | 97.6 % | 1691 | 81.7 % | 1580 | | |
| near 60 / 100 px | 97.8 % | 1445 / 1440 | 83.3 % | 1319 / 1317 | | |
| half 0.5 / 0.8 √area | 97.8 % | 1442 / 1440 | 83.2 % | 1317 / 1320 | | |
| lost fly not following its half | 97.8 % | 1441 | 83.1 % | 1319 | | |
| detection's fly put on its half too | 97.8 % | 1440 | 83.3 % | 1322 | | |
| no split after 30 frames unseen | 97.8 % | 1440 | 82.9 % | 1340 | | |

Robust to its parameters; the ratio matters most (≥ 1.8 starts missing real merges). Edits by kind, 12X step:

| | missing fly | extra ghost | ghost misplaced | wrong label | extra label | unlabelled |
|---|---|---|---|---|---|---|
| v2 | 1036 | 360 | 151 | 457 | 814 | 109 |
| v2 + split | 425 | 75 | 173 | 168 | 490 | 109 |

Per 12X experiment (step: frames right / edits; cold: stretches right / edits):

| experiment | frames | v2 step | split step | v2 cold | split cold |
|---|---|---|---|---|---|
| FlyHostel4_12X_2026-11-15 | 16656 | 95.3 % / 1802 | **98.0 % / 671** | 67.7 % / 1762 | **83.3 % / 624** |
| FlyHostel3_12X_2026-11-10 | 10351 | 96.6 % / 688 | 97.3 % / 481 | 80.9 % / 644 | 84.1 % / 443 |
| FlyHostel1_12X_2026-11-11 | 3757 | 97.5 % / 196 | 98.2 % / 121 | 76.8 % / 186 | 78.8 % / 111 |
| FlyHostel4_12X_2026-11-20 | 3189 | 98.1 % / 118 | 98.7 % / 70 | 84.2 % / 92 | 86.9 % / 50 |
| FlyHostel3_12X_2026-11-09 | 1874 | 97.0 % / 123 | 97.4 % / 97 | 74.4 % / 115 | 77.8 % / 89 |

New errors: frames right with v2 and wrong with the split: 1 (step) and 9 (cold) on 12X, none elsewhere; frames
made right: 582 / 591. The split halves outside the person's box tolerance: 2.3 %.

### Box placement (12X + 6X, 2609 splits in the step protocol, 5219 boxes with a person's box of the same fly)

| boxes | centre distance (median / p90) | IoU median | IoU ≥ 0.5 | IoU ≥ 0.3 |
|---|---|---|---|---|
| today: the blob's box for the detection's fly | 32.6 / 46.9 px | 0.36 | 8 % | 76 % |
| fly-size boxes on the two points (no pixels) | 8.8 / 21.6 px | 0.61 | 75 % | 97 % |
| **blob cut across its major axis (shipped)** | 7.8 / 20.4 px | **0.67** | **87 %** | 97 % |
| blob halves by k-means | 7.6 / 20.4 px | 0.67 | 87 % | 97 % |
| fly-size boxes on the halves' centres | 5.8 / 17.7 px | 0.65 | 80 % | 96 % |

Per experiment (major-axis cut, boxes / median centre distance / IoU ≥ 0.5): FlyHostel4_12X_2026-11-15 3609 / 8.1 px /
87 %, FlyHostel3_12X_2026-11-10 1176 / 7.4 px / 83 %, FlyHostel1_12X_2026-11-11 202 / 5.4 px / 98 %,
FlyHostel4_12X_2026-11-20 142 / 6.7 px / 94 %, FlyHostel3_12X_2026-11-09 52 / 8.4 px / 89 %, FlyHostel1_6X 38 /
8.4 px / 82 %. k-means adds nothing over the major-axis cut.

### Examples (person / v2 / v2 + split; blue: detections' boxes, orange: flies kept undetected)

![](annotate_proposals_2026-12/FlyHostel1_12X_2026-11-11_17-00-00_2543997.jpg)

![](annotate_proposals_2026-12/FlyHostel4_12X_2026-11-15_17-00-00_1024599.jpg)

![](annotate_proposals_2026-12/FlyHostel3_12X_2026-11-10_17-00-00_2609785.jpg)

## B. Jump to the next uncertain frame

### Simulation

Each stretch whose frames were all saved (1696 on 12X, 479 elsewhere), from the anchor before it (as the cold
protocol). Frame by frame: if the frame is flagged (or is the stretch's first), the person looks at it: its errors
are edits and the proposal restarts from the person's frame (the server's anchor = last saved frame); otherwise
the frame is accepted as proposed (saved without being looked at, the run goes on from the proposal) and its
errors stay (residual). Identity precision = detections of the accepted frames with the person's label / labelled
detections; whole-frame precision = accepted frames without any edit (kept flies and splits included).

Flags (per frame, from the tracker's state):

- *structural*: a fly lost this frame (detected the frame before, kept or split now), a fly reappearing
  (leftover pairing), a fly placed from idtrackerai's identity, a detection no fly claimed, a fly's idtrackerai
  fragment changing, the number of detections changing;
- *margin m*: a detection without identity whose second-nearest fly is less than m px further than the nearest
  (a crossing);
- *pair d*: two flies (detections, kept flies, split halves) closer than d px;
- *split*: every frame with a split; *relabel*: a detection given another fly than idtrackerai's;
  *notes*: any v2 medium / low note; *jump 40*: a fly moving > 40 px from its last position.

### Results, 12X (32,273 frames, 1696 stretches)

| tracker | flags | frames looked at | edits | errors left | accepted frames right | identity precision | stretches clean |
|---|---|---|---|---|---|---|---|
| v2 | every frame (today) | 100 % | 2799 | 0 | – | – | 100 % |
| v2 | none (accept all) | 5.3 % | 12 | 8135 | 89.3 % | 98.87 % | 76.5 % |
| v2 | structural + margin 20 | 19.8 % | 1945 | 1494 | 97.6 % | 99.83 % | 92.2 % |
| v2 | structural + pair 40 | 25.1 % | 2177 | 786 | 98.3 % | 99.88 % | 94.3 % |
| v2 | structural + pair 60 | 40.2 % | 2676 | 170 | 99.4 % | 99.97 % | 97.1 % |
| split | every frame | 100 % | 1317 | 0 | – | – | 100 % |
| split | none (accept all) | 5.3 % | 12 | 5467 | 92.3 % | 99.16 % | 83.6 % |
| split | structural | 19.0 % | 1006 | 440 | 99.0 % | 99.95 % | 94.9 % |
| **split** | **structural + margin 20 (prototype)** | **19.1 %** | **1011** | **425** | **99.0 %** | **99.95 %** | **95.1 %** |
| split | structural + margin 20 + jump 40 | 20.5 % | 1093 | 340 | 99.2 % | 99.96 % | 95.7 % |
| split | structural + margin 30 | 23.6 % | 1109 | 281 | 99.2 % | 99.96 % | 95.6 % |
| split | structural + margin 20 + split | 24.8 % | 1121 | 234 | 99.4 % | 99.96 % | 96.2 % |
| split | structural + pair 40 | 26.9 % | 1174 | 180 | 99.5 % | 99.97 % | 96.7 % |
| split | structural + pair 60 | 40.4 % | 1199 | 157 | 99.4 % | 99.97 % | 97.2 % |
| split | any note (notes) | 42.0 % | 1105 | 263 | 99.2 % | 99.94 % | 96.0 % |
| split | notes + structural | 46.4 % | 1179 | 167 | 99.4 % | 99.97 % | 97.5 % |

Per 12X experiment (split, structural + margin 20): frames looked at / accepted frames right / identity precision:

| experiment | frames | looked at | edits (all frames) | accepted right | identity precision |
|---|---|---|---|---|---|
| FlyHostel4_12X_2026-11-15 | 15441 | 17.6 % | 523 (624) | 99.3 % | 99.96 % |
| FlyHostel3_12X_2026-11-10 | 9516 | 21.8 % | 284 (443) | 98.7 % | 99.92 % |
| FlyHostel1_12X_2026-11-11 | 3262 | 16.0 % | 77 (111) | 98.1 % | 99.96 % |
| FlyHostel4_12X_2026-11-20 | 2488 | 21.1 % | 48 (50) | 99.7 % | 100 % |
| FlyHostel3_12X_2026-11-09 | 1566 | 20.9 % | 79 (89) | 99.4 % | 99.97 % |

Other experiments (6948 frames): split + structural + margin 20: 20.4 % looked at, 272 edits (349 stepping every
frame), accepted frames 99.1 % right, identity precision 99.85 % (v2: 98.8 % / 99.76 %).

What is left in the 26,114 accepted 12X frames (split, structural + margin 20): 425 edits, of which 21 wrong
labels (identity swaps), 131 detections the person left unlabelled (second detections of one fly / debris), and 273
on flies drawn where nothing was detected (156 placed > tolerance away, 101 missing, 16 extra). Adding "every frame
with a split" halves those (234: 8 wrong labels, 96 extra labels, 130 kept-fly). With v2 the same flags leave 1494
(321 wrong labels). The person jumps a median of 3 frames (1 with "+ split") between frames to look at, so the gain
is mostly in the long quiet stretches.

Things that did not pay: idtrackerai disagreeing with the proposal (*relabel*) or any v2 note doubles the frames
looked at for few errors found (most relabels are right: idtrackerai's local identities are wrong in 60 % of scene
frames); the crossing margin above 20 px adds frames in FlyHostel3_12X_2026-11-10 mostly.

## Prototype (opt-in, defaults unchanged)

- `continuity.RunV2(..., split=True)`: the split (`splits` in the result, the lost flies out of `ghosts`); switched
  on server-wide with `ANNOTATE_SPLIT_MERGED=1` or per request with `/api/annotate/frame/<n>?continuity=2&split=1`;
  the pre-download's data signature includes it. Continuity v1 and the default v2 are unchanged.
- Every v2 result has `uncertain` (the flag rule *structural + margin 20*, reasons as text), returned by
  `/api/annotate/frame` (null for other sources).
- `GET /api/annotate/uncertain/<n>[?split=1|0]`: the frames after n in its stretch whose v2 proposal is uncertain,
  from the frame saved last ≤ n with every frame between taken as proposed, and `next`.
- The repo code reproduces the harness exactly (`harness/repo_check.py`: step / cold edits of the split and the
  simulated sessions per experiment).
- Tests: `tests/test_merged_split.py` (split, uncertain reasons, split boxes, the routes on a synthetic experiment).

## Recommendation and effort

1. **Ship A with v2** (`ANNOTATE_CONTINUITY_VERSION=2` + `ANNOTATE_SPLIT_MERGED=1` on the next 12X): no client
   change needed (two ordinary boxes, the second with a medium note). Before making it the default: the client's
   `fragmentsOf` gives a box the machine row whose centroid is inside it; a merged blob's centroid often falls in
   neither half, so the split boxes carry no fragment ("Carry labels" does not follow them) — acceptable, or give
   the detection's half the row explicitly (`row` on the box) — ~½ day. Also switch `classify_scenes` /
   `scene_scorer` features to the split run and retrain the scorer (a stretch with merged flies is no longer a
   reason to distrust it) — ~½ day.
2. **B in the Annotate tab**: "Jump to next uncertain" (key, e.g. J) in a scene: saves the frames from the open one
   up to the next uncertain frame as proposed (as Accept easy does: one batch, logged as such, undoable) and opens
   it; the uncertain frames marked in the strip and the reasons shown above the labels. Server side exists
   (`/api/annotate/uncertain`, `uncertain` per frame); client ~1.5–2 days, plus an "accepted without looking" mark
   in the log so integration QC can tell them apart. Start with *structural + margin 20* (19 % of the frames, 99 %
   whole frames right); offer *+ split* (25 %, 99.4 %) as the careful setting.
3. Not worth it: k-means halves (no better than the major-axis cut), flags on idtrackerai disagreement or every v2
   note (twice the frames for little), the crossing margin above 20 px.

## Shipped: "Split merged flies" (opt-in, 2026-12-02)

Next to Proposal in the Annotate tab, for Continuity v2 only, remembered in the browser, off by default (server-wide
default: `ANNOTATE_SPLIT_MERGED`). The same choice goes with every proposal request: frames, the pre-download, the easy
scenes and Accept easy. Fragment link: the half of the detection carries the blob's idtrackerai fragment (`fragment`,
saved with the box), so "Carry labels" follows it; over the 12X the tracker's fly at the linked half never changes
within a fragment, the person's does in 19 of 643 fragments with a split (3 %).

Easy scenes of the split run, on the fully saved stretches (1699 of the five 12X; identities right / whole frames right):

| | stretches easy | identities | whole |
|---|---|---|---|
| rules, v1 run (today) | 779 (45.9 %) | 96.0 % | 92.0 % |
| **rules, split run** | **913 (53.7 %)** | **99.2 %** | **96.9 %** |

Learned scorer, each experiment left out in turn (12X), the models trained on the same 11 experiments:

| | precision asked | accepted | identities right | wrong |
|---|---|---|---|---|
| not split (as today, retrained) | 0.99 | 1170 (68.9 %) | 99.32 % | 8 |
| split | 0.99 | 1399 (82.3 %) | 98.86 % | 16 |
| split | 0.993 | 1282 (75.5 %) | 99.38 % | 8 |
| **split, shipped** | **0.995** | 1185 (69.7 %) | **99.58 %** | 5 |

At the same target the split accepts far more stretches but its precision **drops below 99 %**, so the bar was raised
to 0.995 instead (`TARGET_PRECISION_SPLIT`): the share is then about today's. Two caveats: the target was chosen after
seeing these held-out numbers; and "identities right" is stricter for the split (both halves on the right fly, not only
the detection). Splits as extra features did not help and were left out. The split has its own model, training data,
report and caches (`model_split.pkl`, `datasets_split/`, `<flat>[.learned].split.json`); the not-split ones are untouched.

## Shipped: next uncertain frame (2026-12-02), jump only

"Uncertain ▶" / J opens the next frame of the scene with a *structural + margin 20* flag and its reasons. Unlike the
proposal above it **saves nothing**: no batch, no log entry, the frames passed over stay unsaved. So the simulation's
numbers for "frames accepted without being looked at" describe the proposals, not what ends in the validated tables:

- the integration reads saved frames only. In a frame passed over, a detection keeps the identity a person gave its
  idtrackerai fragment in a saved frame of the chunk, else idtrackerai's own; a fly without a detection (merged, lost)
  is not added. The scene stays in To do.
- Save all (Ctrl+S) still writes every frame of the scenes opened in the session, the ones passed over included.
  Since then, with "Split merged flies", only up to the first possible swap nobody checked: it and the frames after it
  wait, as they are followed from it, and are proposed again from what the person saves there. The browser remembers
  the flags, because they do not last on the server: in the 5 scenes with possible swaps of frames 3055230-3062000 of
  FlyHostel4_12X_2026-11-15, saving the frames before the first one as proposed dropped 1 flag of 5, and saving a
  flagged frame as proposed dropped 8 of the 15 after it (a run from a saved frame no longer knows which flies were
  just split or had jumped).
- With "Carry labels", a label corrected on one frame is put in the next ones as an unsaved edit; a frame opened with
  such a label is saved when it is left, by J as by ▶.
- The frame opened follows from the last saved frame before it, or from the last clean idtrackerai frame before the
  scene when that is later (nothing saved in the scene yet); both as before.

## Shipped: swap check of split flies (2026-12-02)

After two flies in one blob are split in consecutive frames, their positions must not trade places. The proposal now
keeps each fly on its own half and tells a person wherever that is doubtful (split proposals only; v1 and v2 without the
split are unchanged).

**Following.** The halves come from the blob's outline, cut across its long axis (`blob_halves.py`). Of the two ways to
give them to the flies, the one that keeps both paths shortest is taken, so the halves turn with the blob. Both flies
are then followed by position alone until each is detected with no other fly near: idtrackerai's fragment is not used,
because after a merge it may have gone on with the other fly.

**Flags.** Lengths are in units of the square root of the frame's median detection area (about 45 px on 12X). They were
measured on the frames people saved, not scaled by the frame rate (all 47 fps):

| | value | why |
|---|---|---|
| a jump | 0.67 (30 px) in one frame | flies alone: 99.9 % of moves ≤ 17 px; in scenes 99.5 % ≤ 31 px; half to half 99 % ≤ 13 px |
| ambiguous | the exchanged assignment costs < 0.5 more | the line between the flies turned about 45° in one frame |
| near | 2.5 (110 px) | flies that can be taken for one another |
| before the split | 25 frames | a jump just before it may already be the swap |
| round blob | long axis < 1.15 × the short one | the halves cannot be told apart |

A flagged frame is uncertain (J stops there, orange in the strip), names both flies, is the first region of Where to
look, and its scene is never easy (Rules or Learned) nor saved by Accept easy. The doubt lasts from the anchor on: a
later scene that depends on it says so in its first frame. A run never crosses a chunk boundary; unsure boundaries have
scenes of their own.

**Measured** on the fully saved stretches of 11 experiments (2178 stretches, 39,403 frames, 2809 of them with a split,
379 split pairs):

| frame-to-frame changes of split pairs | before | after |
|---|---|---|
| looked at | 9898 | 9900 |
| the two boxes trade places | 32 | 3 |
| … inside a split | 8 | 0 |
| a jump > 30 px | 201 | 169 |
| … inside a split | 18 | 12 |
| not smooth or ambiguous | 249 | 210, all flagged |

Against the saved boxes there are 48 places where the proposal starts to disagree about a split pair:

- 23 are errors of the proposal. 15 are flagged at the frame, 7 follow an earlier flag of the same run, and 1 is flagged
  3 frames later, when the split starts. None is left without a flag.
- 25 are places where the *saved* boxes trade places between two frames while the proposal stays on its flies. 8 are
  flagged, 17 are not. In the images of those 17 the saved labels are the ones that are swapped.

Swaps injected in split runs: 724 of 724 flagged in their frame, with both flies named, the scene not easy.

A real swap of the proposal, flagged where it happens (frame 1208684, "8 and 11 may have swapped after being split";
dots: proposal, rectangles: saved boxes):

![](annotate_proposals_2026-12/flagged_swap_FlyHostel3_12X_2026-11-10_1208684.jpg)

Cost: 367 flagged frames (0.9 %) in 88 stretches; frames J stops at 6053 → 6157. On 12X 77 stretches are flagged: 44 have
a real error, 33 do not.

Easy scenes on the five 12X (1699 stretches), each experiment held out for the learned scorer:

| | easy | identities right | wrong |
|---|---|---|---|
| learned, not split (asked 0.99) | 1170 (68.9 %) | 99.32 % | 8 |
| learned, split, before the check (0.995) | 1185 (69.7 %) | 99.58 % | 5 |
| **learned, split, with the check (0.995)** | **1188 (69.9 %)** | **99.66 %** | **4** |
| learned, split, with the check (0.99) | 81.5 % | 98.92 % | 15 |
| rules, split, before / with the check | 913 (53.7 %) / 913 (53.7 %) | 99.23 % / 99.23 % | 7 / 7 |

One of the 4 wrong ones is a swap in the saved boxes. Of the 7 the rules accept wrongly, 6 are such swaps in the saved
boxes and 1 has no split: none is a swap of the split proposal. `continuity.SPLIT_VERSION` is part of every stored result of the
split (easy scenes, model, training data, pre-download), so nothing made without the check is used: the split scorer has
to be trained again (`scripts/train_scene_scorer.py --split`), until then Learned is off with the split.

## Reproducing

`annotate_proposals_2026-12/harness/README.md`. The 12X simulations of B take ~30 min per experiment and rule set
on one core (FlyHostel3_12X_2026-11-10 is the slowest).
