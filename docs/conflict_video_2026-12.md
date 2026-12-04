# Video of doubtful scenes (Annotate tab), December 2026

A button in the Annotate tab makes a video of the places of the open experiment where a mistake is most likely and would last
longest, worst first, in the style of the check videos of 2026-12-02. Code: `conflict_video.py` (routes, cache, job),
`conflict_make.py` (the separate process), `conflict_scenes.py` (which scenes), `conflict_render.py` (the picture).

## Which scenes

| Kind | Where it comes from | How likely a mistake (p) |
|---|---|---|
| tables | swap check of the QC tab, on the validated tables if there are any | high when two flies change places, lower when a name jumps next to another fly (`onto`: mostly tracking noise) |
| saved labels | Check labels | high, lower when that check itself calls it doubtful |
| merged flies | two flies that were one blob and may have come apart swapped (continuity v2, split) | 0.4 |
| uncertain | frames whose proposal should be looked at | at most 0.12 |

Places closer than 2 s about the same flies, or on the same spot, are one scene. Order: `p^1.5 × (1 + log10(1 + seconds))`, the
seconds being how long the mistake would last: until the names are back, until the next frame somebody saved, or until the end
of the tracking. The logarithm keeps one unlikely place that reaches the end of the night from coming before every sure short
one. Several uncertain places of one chunk count less and less (half, a third, …), or they fill the video with its first minute.
Without a ZT range, an experiment with validated tables is searched only where those tables and the saved frames are.

Set by hand on the 12X of November with what people corrected in them, so the numbers below are not an independent test.

## Known mistakes found

Copies of before the corrections of 2026-12-02 (`tests/data/conflict_scenes/` keeps their places for the unit tests):

- **FlyHostel3_12X_2026-11-10_17-00-00**: the swap that lasted 11.6 h (frame 1131326) is scene 1; 12 of 14 known places are in
  the first 20 scenes, 13 in the first 22; frame 2042042 is found by none of the checks.
- **FlyHostel4_12X_2026-11-15_17-00-00**: the first 8 scenes are all lasting swaps; at least 11 of 22 known places are in the first
  20. Not in the first 30: 1012950, 1014799, 1105944, 2481600, 3023640, 3047915.

## Time and size

20 scenes of FlyHostel3_12X, 2 processes, one thread each, lowest CPU and disk priority, four cores shared, on a busy server
(load 50–200):

| | looking for the places | drawing | video | file |
|---|---|---|---|---|
| today's data, nothing kept, whole recording looked through | 4.7 min | 7.1 min | 5 min 20 s | 58 MB |
| the same again (swap check and Check labels kept) | 0.9 min | 9.7 min | 5 min 26 s | 58 MB |
| before the corrections, swap check and Check labels kept | 1.2 min | 11.8 min | 5 min 41 s | 60 MB |

One scene is about 16 s and 3 MB. Looking takes longer where no proposals were made and nothing was pre-downloaded (up to 46 s a
chunk was seen on FlyHostel4_12X: outlines are read from the recording); what was found is kept per chunk.

The viewer meanwhile, stepping through frames of that 12X (median per request, 120 frames each): boxes 14–29 ms while a video was
being made, 40–45 ms without; images 19–24 and 28–29 ms. The differences are the load of the server, not the video. The first
frame of a chunk took 1–3 s with and without, once 5 s while drawing.

## What it misses

- What none of the checks notices: a label wrong in every saved frame, a swap where flies jump further than they are apart, a
  mistake in frames nobody saved in which the tracking is smooth.
- It is a list of doubts. With all known mistakes corrected, FlyHostel3_12X still gives 20 scenes, most of them fast flies whose
  name jumps in the tables and is right.
- The flies named are those of the check: at frame 1131326 the swap is between flies 7 and 4, the words say 7 and 3 (next to which
  fly 7's name lands); all three are in the picture.
- "To the end of the tracking" is the worst case: nothing checks whether the names come back later by another mistake.
- Experiments with one fly and minimal bundles of the Drive exchange cannot have one.
