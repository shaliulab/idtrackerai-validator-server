# Prepare scenes: where the time goes and how to make it faster (2026-12-20)

Read-only review of the Annotate tab's "Prepare scenes". Measured on scratch copies of two experiments,
FlyHostel1_6X_2026-11-08_17-00-00 and FlyHostel3_18X_2026-11-23_17-00-00, in `~/scratch/prepare_review/`.
The copies have their own database and `index.db`; the chunk videos are symlinks to the originals, which were only read.
The live server, its env and `~/opt/*` were not touched. The commands ran with the `rapids-23.04` env's python and
`PYTHONPATH` set to a clone of flyhostel 4bdf80f.

**Result.** The prototype gives a byte-identical `scene_qc.csv`, an identical tracking feather and an identical
machine-QC index:

- FlyHostel3 18X: **6 h 46 min** (live, no cache) or **3 h 42 min** (live, cached feather) → **3 min 21 s**.
- FlyHostel1 6X: **33 min** (live) → **70 s**.

The server's load average was 60–160 on 64 cores during every run, so the timings below are noisy. They are
meant for comparing stages, not as exact figures.

## 1. The path

1. **Button.** `AnnotateTab.js` "Prepare scenes" sends `POST /api/annotate/prepare` (`box_annotations.annotate_prepare`).
2. **Job.** One job runs in a server thread with two child processes, one after the other, from `$FLYHOSTEL_VALIDATION_ENV`
   (rapids-23.04). Before them it deletes a `*_tracking_data.feather` older than the database.
3. **`make-identogram --time-window-length 0.002 --cache --n-jobs 10`**
   (`flyhostel/data/human_validation/main.py:annotate_for_validation`):
   1. `load_tracking_data`: the three tables are read with `pd.read_sql` (`SELECT *` of IDENTITY, ROI_0 and
      STORE_INDEX). Then two pandas merges and a sort, and `set_0_identity_to_negative`, which uses joblib with one
      `iterrows` loop per scene of frames where a fly has local identity 0. The result is written as
      `<flat>_tracking_data.feather`. Last, `annotate_nan_frames`.
   2. `analyze_experiment`: frame QC. `generate_consecutive_windows` builds one pandas `groupby` group per frame (3 M
      frames) in a single thread. Then joblib runs `unisex_qc` once per frame.
   3. Run-length encoding of the failed frames gives the scenes and `<flat>_machine-qc-index-0.002-s.csv`.
   4. One `df.loc[(fn >= a) & (fn <= b)]` per scene. Each one scans the whole table (18–55 M rows).
   5. **One mp4 per scene** (`video.generate_validation_video`, joblib 10). For each scene it opens an imgstore,
      seeks, decodes 2100×2100 frames, draws the labels with `iterrows`, and encodes with mp4v at full size. It
      writes `<scene>.mp4`, `.mp4.csv` (the QC row plus `nframes`) and `.mp4.jsonl`.
4. **`auto-annotate-qc --n-jobs 10`** (`scene_qc.annotate_scene_quality`):
   1. Reads the 1 GB feather again and runs `annotate_nan_frames` again. It also builds an `id` string column that
      is never used.
   2. Globs the manifests and reads each scene's `.mp4.csv` (10 527 files on the 18X).
   3. Another full-table `df.loc` per scene.
   4. `scene_qc` per scene in joblib batches of 50, then `scene_qc.csv`:
      1. `min_distance` uses `compute_distance_between_all_ids`: one pandas `isin` + concat + merge + pivot per pair
         of `in_frame_index`. That is 153+ pairs on an 18X.
      2. `fragment_gap_qc` runs cupy `diff` / `stack` per fragment. The results are never used.
      3. `all_id_expected_qc_scene` is a `groupby.apply` per frame.
5. **What the viewer reads.** Only `scene_qc.csv`: `read_scenes` uses `pass`, `length`, `all_valid_ids`,
   `maintains_id`, `broken`, `gap_n_frames`, `between_chunks`, `n_failed_fragments` and `scene_start`. It also reads
   the feather's frame range (`scene_coverage`) and `validation_version.txt`. **No one in the viewer reads the
   movies.** Only flyhostel's `export-images` (CVAT) reads the mp4s and `_qc.yaml`.
6. **Later steps triggered by the new `scene_qc.csv`** (on the first `/api/annotate/scenes`):
   - easy scenes: `continuity.classify_scenes` in `annotate_workers` processes, about 6 min for a 12X;
   - `quiet_scenes_async`;
   - `unsure_boundaries` (about 10 ms);
   - the pre-download, which is started by a person.

   These steps are not part of the job's wall time.

## 2. Time per stage

### FlyHostel3 18X (55.3 M rows, 3.07 M frames, 10 527 scenes)

The "before" times come from the file mtimes of the two live 18X runs, made by the current code with `--n-jobs 10`.
FH3 18X ran on 2026-12-01 with a cached feather. FH2 18X (2026-12-02_17-00-00, 12 295 scenes) ran on 2026-12-10
without a cache.

| Stage | FH2 18X live (no cache) | FH3 18X live (cached) | FH3 18X prototype |
|---|---|---|---|
| load: SQL, merge, `set_0_identity` + feather | 14.8 min | (cached) | 59 s (parallel parts) |
| frame QC (windows + joblib) | 7.3 min | 8.3 min (incl. feather read) | 13 s nan frames + 18 s QC |
| `df.loc` per scene | 17.8 min | 19.2 min | < 1 s (bisection) |
| **videos** | **2 h 56 min** | **2 h 22 min** | 17 s (csv + manifest only) |
| auto-annotate-qc: feather + `annotate_nan_frames` + csv reads + `df.loc` per scene | 29 min | 18 min | ~45 s |
| scene QC | 41.6 min | 34.3 min | ~47 s |
| **Total** | **6 h 46 min** | **3 h 42 min** | **3 min 21 s** (106 s + 95 s) |

### FlyHostel1 6X (18.4 M rows, 3.06 M frames, 2 566 scenes)

These were measured stage by stage on the scratch copy with the current code (`bench/profile_identogram.py`,
`profile_sceneqc.py`, `compare_*.py`). Where a stage ran twice, both times are given.

| Stage | Current code | Prototype |
|---|---|---|
| SQL reads (IDENTITY 37 s, ROI_0 28 s, STORE_INDEX 3 s) | 52–68 s | whole load incl. `set_0_identity` and the feather: 22 s, in 10 processes |
| merges + sort | 20–78 s | (in the parts) |
| `set_0_identity_to_negative` (joblib + `iterrows`) | 22–114 s | in place (inside the 22 s; the vectorized split / concat version took 40 s) |
| `annotate_nan_frames` | 3–48 s (pandas block consolidation under load) | same code, 4 s |
| frame QC: `generate_consecutive_windows` + joblib | 210 s + 28 s | 7 s (vectorized; 36 s in a run at load 86) |
| `df.loc` per scene | 38 s | < 1 s |
| **videos** (113 s per 200 scenes; per scene: imgstore open 0.8 s, seek 0.8 s, decode 0.3 s, encode 0.2 s) | **~24 min** (live 25.8 min) | 4 s |
| auto-annotate-qc: feather + `id` column + `df.loc` per scene | 9 + 8 + 38–212 s | ~20 s |
| scene QC | 73 s | 8 s |
| **Total** | **33 min** live (cached feather) | **70 s** (40 s + 30 s) |

**Where the time went before.** The videos took 65–78 % of the total. The two O(rows × scenes) `df.loc` loops took
about 15 %. The scene QC and the per-frame Python QC took most of the rest.

**What is left after the prototype (18X, profiled).**

- `make-identogram` (106 s): the load takes 59 s; `annotate_nan_frames`, QC and the scene files about 45 s.
- `auto-annotate-qc` (95 s; 140 s under cProfile): `annotate_nan_frames` 44 s, the 10 527 `read_csv` 25 s, scene QC 47 s.

## 3. Ideas, ranked by gain against effort and risk

All the gains in this table are measured. "Same output" means `scene_qc.csv` is byte-identical, and so are the
machine-QC index and the tracking feather, unless the row says otherwise.

| # | Idea | Gain 18X / 6X | Effort | Risk | Output |
|---|---|---|---|---|---|
| 1 | **Make no videos for the viewer.** `make-identogram --no-videos` writes only the scene's `.mp4.csv` (with `nframes = last − first + 1`) and a manifest. A scene reaching outside the recording's `index.db` range still gets its video. The viewer passes the flag when `--help` lists it; `PREPARE_VIDEOS=1` keeps the videos. | **2.4–2.9 h / ~24 min**, and 5.1 GB of mp4 per 18X | small | low | `scene_qc.csv` same. `movies/` has no `.mp4`, so CVAT `export-images` needs a run with videos. |
| 2 | **Bisection per scene.** Use `np.searchsorted` on the frame-sorted table instead of one full-table mask per scene, in both tools (`utils.frame_slices`). | ~36 min / 1–4 min | tiny | none (falls back to the mask when the table is not sorted) | same |
| 3 | **Vectorized frame QC** (`analyze_experiment_vectorized`): same int32 cast, `reduceat` per frame, `inter_qc` as hash membership of (frame, fragment) in the previous frame. | ~7 min / 218 s → 6–36 s | small | low | same (the whole QC table checked equal) |
| 4 | **Scene QC without the per-pair merges** (`scene_qc_fast`): numpy pairwise distances per frame, a bit-mask check for "ids expected", no GPU calls for distances that are never used. The velocities stay on cupy, as before. | 34–42 min → ~47 s / 73 → 8 s | small | low | same. All 11 keys of all 2 566 6X scenes were checked equal, and the 18X csv is byte-identical. |
| 5 | **Parallel load** (`load_data_parallel`: parts of 10 chunks, the same SQL / merge / sort per part in 10 processes) and **`set_0_identity` in place** on the already-sorted table (no split, concat and re-sort). | 9.9 → 1 min / ~2.5 min → 22 s | small | low | same feather, also compared with the live 2026-12-01 feather |
| 6 | **Run the scene QC inside `make-identogram`** (or a `prepare-scenes` entry point): no second feather read, no `annotate_nan_frames` again, no 10 k csv / jsonl / yaml written and read back. The scene list is already in memory. | est. ~70 s / ~20 s | moderate | low | `scene_qc.csv` can stay identical (replicate the batch index `i % 50`). No per-scene files unless asked for. |
| 7 | `annotate_nan_frames` as a concat of the missing frames plus a stable sort, instead of a 55 M-row left merge and six `.loc` writes. | est. 20–40 s twice on an 18X | small | low–moderate (dtypes must be checked) | same if checked |
| 8 | Velocities on numpy instead of cupy (`scene_qc_fast(xp=np)`). This also removes the GPU need, and the GPU is often 100 % busy with other work. | scene QC 6X 8 s → 1.7 s; 18X ~47 s → ~10 s (est.) | tiny | low | `max_velocity` differs in the last ulp for 853 of 2 566 scenes (CUDA `pow` against numpy). The viewer does not read that column. |
| 9 | **Start the later steps at the end of the job**: easy-scene classification, quiet scenes, boundaries. They would be ready when the person opens the tab. | hides ~6 min (12X) of the first look | small (viewer) | low | same |
| 10 | Key the feather to the tracking's content instead of the database mtime. "Write validated tables" changes the mtime, so a later Prepare always reloads. | ≤ 1 min after #5 | small | low | same |

Not worth it:
- A positional join of IDENTITY and ROI_0. The tables are row-aligned on the 6X, but this saved only 19.7 → 14.5 s; the sort dominates.
- Caching the scene videos.
- More joblib workers for the old loops.

## 4. Prototype

### flyhostel (scratch clone `~/scratch/prepare_review/flyhostel_src`)

Branch `prepare-speedups`, local only, never pushed. The commits are on top of 4bdf80f.

**0bd74e5** contains ideas 1–4:
- `qc.analyze_experiment_vectorized`
- `set_0_identity.set_0_identity_to_negative_vectorized`
- `scene_qc.scene_qc_fast` and `fragment_gap_qc_cpu`
- `utils.frame_slices`
- `video.write_scene_without_video` and `recording_range`
- `make-identogram --no-videos`

`FLYHOSTEL_VALIDATION_VECTORIZED=0` brings back the old loops. The vectorized `set_0_identity` does not write the
`logs/<scene>_<frame>_status.txt` files, which nobody reads.

**da42c27** contains idea 5 (`utils.load_data_parallel`, `set_0_identity_to_negative_inplace`). It is on branch
`prepare-speedups-2` (worktree `flyhostel_src2`).

Patches: `docs/prepare_scenes_speed_2026-12/000{1,2}-*.patch` (also `~/scratch/prepare_review/patches/`), with the bench scripts used for the timings.

### Viewer (this worktree)

Local branch `prepare-scenes-no-videos`:
- `box_annotations`: `PREPARE_VIDEOS` and `_supports_option`. The job adds `--no-videos` when the installed
  `make-identogram --help` lists it. The check runs once per server process and takes 3.6 s, in the job's thread.
- `tests/test_prepare_no_videos.py`.

### Timings and checks

Each line is a run of the two Prepare commands (`bench/run_pipeline.sh`). All runs started with no feather.

| Run | 6X | 18X |
|---|---|---|
| current code | 33 min (live), ~37 min without cache (estimated from stages) | 3 h 42 min (live, cached) / 6 h 46 min (FH2 18X, no cache) |
| 0bd74e5 (`--no-videos`, ideas 1–4) | 206 s (166 + 39) | 744 s (644 + 99) |
| da42c27 (+ idea 5) | **70 s** (40 + 30) | **201 s** (106 + 95) |

Outputs checked:
- `scene_qc.csv` byte-identical to the live one (`cmp`) for both experiments and both prototype commits.
- `machine-qc-index` csv byte-identical to the live one.
- The tracking feather equal (`pd.testing.assert_frame_equal`) to the current code's feather made on the copy (6X)
  and to the live feather (18X, 55.3 M rows, 13 columns).
- The frame-QC table equal to `analyze_experiment`'s (3.06 M rows).
- `scene_qc` dictionaries equal for every 6X scene.

**`nframes` rule.** On 26 797 existing `.mp4.csv` of five experiments, `nframes == last − first + 1` for every scene
that starts at frame 0 or later. The one exception starts at −2 (FlyHostel4 12X: 20 frames instead of 21). That is why
a scene outside the recording's index range still goes through the video path.

## 5. Things found on the way (kept as they are in the prototype)

- **`unisex_qc` uses the first-frame check twice.** The qc term is `(first_frame_idx_pass or all_id_expected_pass)`
  repeated, so `last_frame_idx_qc` is computed but never used.
- **`min_distance_between_animals_qc` renames `scene["id"]` to the `in_frame_index` string.** Because of this,
  `broken`, `max_velocity` and `maintains_id` are computed per blob index, not per fly. This is probably not intended.
  It is reproduced exactly.
- **A failing scene video can crash `auto-annotate-qc`.** `generate_validation_video` swallows errors. If the
  failure comes after the writer was made, the `.jsonl` is still written but the `.mp4.csv` is not. `auto-annotate-qc`
  then fails on `read_csv`.
- **`annotate_scene_quality` can write an incomplete csv.** It writes `scene_qc.csv` only with the scenes it computed
  in that run (scenes with an existing `_qc.yaml` are skipped). This does not show today only because `make-identogram`
  deletes `movies/` first.
- **The feather cache is refused after every "Write validated tables".** The job drops a feather older than the
  database, and that step changes the database's mtime even though ROI_0 / IDENTITY stay the same (idea 10).
