# Annotate tab: the boxes as fast as the frames (December 2026)

Measured 2026-12-03 on scratch copies of FlyHostel4_12X_2026-11-15_17-00-00 and FlyHostel4_12X_2026-11-20_17-00-00, headless
Chrome on the server itself, database copies on the SSD, images on the HDD. Before = v1.11.0 (cf8ac08); after = server
45c077c, client 2fa288d. Times are ms from the key or the jump until the boxes of now are drawn: **median / 95th percentile / worst**.

## Why it was slow

1. Writing a database ("Write validated tables", metadata) made every pre-downloaded box of the experiment outdated, though
   the tracking they come from was the same. They were then asked of the server one frame a request.
2. The easy scenes (also made again after each such write) ran inside the server for minutes; every request waited for them.
   The proposals read the tracking row by row, and gave way to the other work at each row.
3. After a correction the boxes of the rest of the chunk were gone from the browser until the page was reloaded.

## Pre-downloaded, database written since, easy scenes being made (what the owner had; 11-20, v2 + split)

| | before | after |
|---|---|---|
| next frame | 16 / 70 / 82 | 16 / 82 / 83 |
| jump to another scene | 15322 / 25269 / 25269 | 149 / 467 / 467 |
| next scene (Shift+→) | 17 / 2105 / 5200 | 17 / 17 / 17 |
| after a correction, the next frame | 52 / 18752 / 18752 | 156 / 239 / 239 |
| after a correction, the one after | 1950 / 12422 / 12422 | 20 / 50 / 50 |
| jump outside the scenes | 10752 / 25166 / 25166 | 588 / 850 / 850 |
| opening the page | 12.7 s | 1.3 s |

Before: 13:34 UTC, load 5–18, images' disk 34 % busy. After: 15:26, load 7–40 (falling), its disk idle, another disk 98 % busy.

## Pre-downloaded and valid, nothing else running (11-15, v2 + split)

| | before | after |
|---|---|---|
| next frame | 16 / 73 / 99 | 16 / 66 / 67 |
| next frame, 0.1 s apart | 16 / 109 / 248 | 16 / 23 / 66 |
| jump to another scene | 185 / 199 / 209 | 165 / 182 / 316 |
| next scene | 8 / 14 / 15 | 6 / 10 / 17 |
| jump to a saved frame / the next | 165 / 231 / 231, 16 / 17 / 17 | 149 / 229 / 229, 16 / 17 / 17 |
| J | 37 / 130 / 763 | 18 / 81 / 97 |
| Enter, as proposed | 18 / 99 / 99 | 38 / 84 / 150 |
| after a correction, carry on: 1st / 2nd / 3rd–8th | 66 / 74 / 74 *, 24 / 82 / 82, 17 / 65 / 69 | 236 / 547 / 547, 72 / 101 / 101, 64 / 127 / 134 |
| — 40 frames on | 165 / 648 / 648 | 443 / 463 / 463 |
| after a correction, carry off: 1st / 2nd / 3rd–8th | 90 / 540 / 540 *, 19 / 1583 / 1583, 16 / 49 / 66 | 239 / 297 / 297, 18 / 19 / 19, 18 / 49 / 68 |
| — 40 frames on | 153 / 225 / 225 | 360 / 425 / 425 |
| jump outside the scenes / the next frame | 1532 / 2280 / 2298, 44 / 65 / 72 | 645 / 1232 / 1499, 35 / 38 / 46 |

\* v1.11.0 drew the boxes from before the correction first (and could save them). Since v1.11.1 they are not shown: the frame
says "Updating the boxes…" until those of now are there. That wait is the 0.24 s.
Before: 13:27 UTC, load 13–36, images' disk 32 % busy. After: 15:28, load 9–18, images' disk 99 % busy.

## Not pre-downloaded (11-15)

| | v2 + split | v2 | v1 |
|---|---|---|---|
| next frame, before → after | 40 / 63 / 90 → 36 / 44 / 52 | 49 / 58 / 64 → 35 / 52 / 65 | 37 / 51 / 58 → 34 / 44 / 50 |
| jump to another scene, before | 3207 / 4286 / 5087 | 9265 / 29981 / 36681 | 5516 / 28401 / 30581 |
| — after | 919 / 1541 / 2226 | 715 / 1120 / 1483 | 654 / 866 / 983 |
| jump outside the scenes, before | 1398 / 1941 / 2199 | 30913 / 40453 / 41714 | 32132 / 42013 / 45401 |
| — after | 566 / 1048 / 1183 | 569 / 1064 / 1133 | 566 / 845 / 898 |

v2 and v1: the easy scenes of that choice were being made (before: not done after 20 min; after: 2–17 min with the computer busy).
Most of what is left of a jump is the image (0.6 s: a seek in the video on the HDD). 15:35–17:00 UTC, load 4–28; nothing but
these runs used the computer in the v2 and v1 "before" runs.

## Check labels and a pre-download build running (11-20, v2 + split, pre-downloaded)

| | before | after |
|---|---|---|
| next frame | 16 / 71 / 133 | 16 / 49 / 50 |
| jump to another scene | 138 / 170 / 170 | 132 / 174 / 174 |
| after a correction, the next frame | 51 / 53 / 53 * | 158 / 436 / 436 |
| jump to a place outside the scenes, as from the Check labels list | 1367 / 2055 / 2055 | 616 / 1892 / 1892 |

20:04 UTC, load 6–18, images' disk 73–79 % busy; the easy scenes were also being made in the "after" run only.
Not measured: the tracking database itself on a busy HDD in the browser. Read alone from a cold HDD, the rows around a frame
take 0.13 s, the check of a chunk 0.9 s (a whole recording ~3 min, in the background, the open chunk first).

## Same results

- 12380 answers (proposals, flags, uncertain, possible swaps; v1, v2, v2 + split; before and after corrections) of both
  recordings: identical to v1.11.0.
- Easy scenes by rules: identical. Learned: identical to what v1.11.0 gives on the same annotations (checked in every chunk
  that differed from the older cache files, which were made before later saves).
- `tests/test_annotate_speed.py`, `tests/browser/annotate_speed.py` (fails on v1.11.1).

## What stays slow

- A frame outside the scenes: its image has to be read from the HDD and its blobs outlined (0.6 s, up to 1.5 s).
- A scene followed from thousands of frames back (a fly missing for long): up to 2 s when its chunk is not in the browser, as in
  the seconds (3–10) after a correction until the chunk's boxes have been made and fetched again.
- A save made on another computer is seen when the page reads the pre-download's status again (reload, Pre-download).

## Once, after the update

Reload every open tab. Press Pre-download again for each experiment: only the boxes are made again (87 s for the 150 000 frames of
11-15, up to ~2.5 min when the computer is busy), the images stay. After that writing the validated tables changes nothing.
