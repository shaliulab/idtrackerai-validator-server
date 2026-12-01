Offline evaluation of docs/annotate_proposals_2026-12.md. Builds on ../../annotate_proposals_2026-11/harness (evallib.py,
methods.py, extract.py: copy them next to these files, with `WT` in evallib.py pointing at this checkout). Data:
`side/<flat>.db` + `side/<flat>.scene_qc.csv` (copies of the sidecars and scene_qc.csv), `rows/<flat>.npz`
(extract.py, databases opened read-only), results in `work/`.

- ev2.py: step + cold protocols with splits (score2), variants of the split (`python ev2.py FLAT '{"name": "split", "MERGE_RATIO": 1.4}'`); sum2.py
- diagA.py, geomA.py: ghost errors left by v2 and the geometry of merged flies in the saved frames
- dumpA.py, geoA2.py: split events of the step protocol, their frames segmented (read-only), boxes vs the person's
- evB.py / evB2.py: simulated sessions jumping between flagged frames (rules), sumB.py / sumB2.py
- repo_check.py: the repo's RunV2(split=True) and `uncertain` replayed (must equal ev2 'split' and evB 'struct+margin20+split')
- render2.py: example images
