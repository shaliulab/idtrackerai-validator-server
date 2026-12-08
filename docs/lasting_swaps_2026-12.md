# Search for lasting identity swaps (Annotate tab), December 2026

The search looks for lasting identity swaps in an experiment's validated tables (ROI_0_VAL + IDENTITY_VAL). It runs after
"Write validated tables", or when someone presses "Search for lasting swaps" in the integration checks panel. It uses the
method and constants of the swap scan of 2026-12 (bot item 57, `~/flyhostel_backups/swap_scan_2026-12/`, `REPORT.md`). Code:
`lasting_swaps.py`. Tests: `tests/test_lasting_swaps.py`, `tests/browser/annotate_lasting_swaps.py`.

## Method

1. Every fly is followed by its position, whatever identity the table gives it.
2. Some frames have identities jump (swaps.detect_block's threshold: `jump_bl` body lengths, at least `step_factor` × the
   chunk's 99th percentile step). There, the identities that jumped or went unseen are matched to the flies' last places
   (linear_sum_assignment). A matching clearly shorter than "each stays" is an event.
3. The map identity → fly is replayed over the whole table:
   - An exchange undone within 2 s is a flicker.
   - An event is closed when its identities are back on their flies.
   - The frames around the event are checked (`steady`). When fewer than half agree with it, the event is contradicted
     (group `unlikely`).
4. A suspect is an event not undone for at least 60 s. Its score is the jump score × the share of frames that hold it.
   - Score ≥ 0.55: `likely`. Among the scan's candidates over 10 min, 16 of 17 at this score were real.
   - Lower: `possible`.
   - Contradicted: `unlikely`.
5. Double identities lasting ≥ 2 s are counted.

The database is opened read only:
- sqlite `mode=ro`, plus `immutable` for a WAL database without a -wal file.
- A database with a -wal file (being written) is refused.
- Its mtime and size are checked unchanged after the search.

The search runs in a child process at nice 19 / ionice idle. Its result is kept in `$QC_CACHE_DIR/lasting_swaps/<flat>.json`
and becomes outdated when the database changes.

## Review

The suspects become the Review clips set `lasting_<flat>`, grouped likely / possible / unlikely, with clips made on demand.

- Each clip uses the swap_correction renderer with the `suspect` kind. The left side shows the tables now. The right side
  shows the two identities exchanged back from the jump on ("IF EXCHANGED BACK").
- The question asked is: do the validated tables keep each identity on its fly here? OK means there is no swap.
- When the search runs again, the verdicts of items it finds again are kept.
- Nothing is corrected: applying a correction is a separate step.

## Known cases

The scan's swaps were checked on the copies made before their correction
(`/media/vibflysleep/FLYHOSTEL4_HDD/swaps18_undo_2026-12-06/`):

| Experiment | Scan swap | Found at | Flies | Time |
|---|---|---|---|---|
| FlyHostel3_3X_2026-07-14 | 12 | 2154635 (lasts 29757 s, score 0.96) | 1, 3 | 13 s |
| FlyHostel1_3X_2026-07-14 | 15, 17 | 2650800, 3082993 | 1-2, 2-3 | 12.6 s |
| FlyHostel1_3X_2026-08-12 | 4, 18 | 352500, 3468600 | 1-2-3, 2-3 | 27 s |
| FlyHostel1_4X | 6 | 530867 | 3, 4 | 193 s (busy HDD) |
| FlyHostel3_3X_2026-08-07 (clean) | none | 0 suspects | | 22 s |

On 12X:

| Experiment | Tables | Suspects | Time |
|---|---|---|---|
| FlyHostel4_12X_2026-11-15 | validated, corrected | 0 | 212 s |
| FlyHostel1_12X_2026-11-11 | validated | 0 | 322 s |
| FlyHostel4_12X_2026-11-20 | before integration, 12 h | 1: the known 2-11 swap at 3117982, lasting to the end of the table (1460 s), score 0.91, likely | 80 s |

All 12X runs were made at nice 19 / ionice idle under a server load of ~40–60. The original scan took ~85–90 s per 12X. No
database changed in any run.

## What it misses

These are the same limits as the scan's:
- swaps without a position jump (fights, tumbling, flies passing through each other);
- swaps while two identities are on one fly, or while several flies are unlabelled for more than ~2 s;
- a mistake present from the first frame of the table.

It also does not say which side of a swap is right. In the scan's calibration it found 7 of the 8 known lasting swaps of
FlyHostel4_12X_2026-11-15.
