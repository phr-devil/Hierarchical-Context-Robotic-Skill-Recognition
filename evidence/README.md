# Published evidence package

This directory contains the **score-side** material needed to check the
manuscript's numeric claims without re-opening the consumed holdout. No test
labels, test predictions, DEV posteriors or corpus data are redistributed.

| Directory | Contents | Evidence class |
|---|---|---|
| `frozen/` | Pre-registration, locked specification, freeze manifest, prediction/row fingerprints, the 37-episode score file, secondary scores, verdict, logs and historical frozen scripts | `FROZEN_VERIFIED` |
| `per_episode/` | 37 rows of A/P/S scores per seed, seed-averaged P−A, all-seed improvement flag; derived from `frozen/h9_scores.json` | `REPRODUCED` from frozen scores |
| `figures/` | `FIGURE_PLOT_DATA.xlsx` and three DEV registries in `sources/`, the exact numeric tables behind Figures 1–6 | `FROZEN_VERIFIED` / `REPORTED_ONLY` inputs |
| `auxiliary/` | Development decoder-sensitivity results, no-leak control, fidelity check, code-validation results, and the reports that explain them | `POST_HOC_DEV` / `READ_ONLY_CHECK` |
| `grid/` | SHA-256 and canonical array digests of the development reference grid, plus shape/count summary | `READ_ONLY_CHECK` |

## What is deliberately absent

The freeze manifest names 23 artifacts. Six are **not published**:

* `sealed_features.npz`, `sealed_labels.npz`, `sealed_segments.npz` — the consumed test-side arrays;
* `pred_seed0.npz`, `pred_seed1.npz`, `pred_seed2.npz` — the test predictions.

They are listed with their original hashes in `frozen/H9_FREEZE.json` and
`frozen/h9_scores.json`, but the arrays themselves remain outside this
repository. The 554 MB development posteriors from the decoder audit are also
absent; `auxiliary/` contains their score-level results only.

Consequences, stated plainly:

1. A reader can verify every reported endpoint, interval, seed contrast,
   per-episode count, plotting value and freeze claim from the published files.
2. A reader cannot recompute segmental F1 from raw predictions, because doing
   so would require the consumed test labels and predictions.
3. A reader can verify that a locally built development grid matches the
   frozen one, but cannot obtain the original feature array `ALL`; the grid
   digest is a comparison target, not a data release.

## Verification

```bash
# check SHA-256 of every listed evidence file and frozen-artefact consistency
python scripts/95_verify_evidence.py

# check a locally built development grid against the published digest
python scripts/96_reference_grid_digest.py --reference /path/to/grid.npz \
    --check evidence/grid/REFERENCE_GRID_MANIFEST.json
```

`frozen/scripts/` preserves the historical frozen programs **as provenance
only**. They contain absolute paths from the original workspace and import a
private helper module; they are not a drop-in pipeline. The maintained,
portable implementation is `src/skillseg/` plus `scripts/00`–`scripts/50`.

## Mapping to the manuscript

| Manuscript item | Published source |
|---|---|
| pre-registered endpoint, rule, width clause | `frozen/H9_PREREG_REV1.md`, `frozen/SPEC.md`, `frozen/H9_SPEC_LOCK.json` |
| freeze: nine scripts, 23 artifacts, one pass, zero reruns | `frozen/H9_FREEZE.json`, `frozen/run_step*.log` |
| fingerprints and prediction hashing | `frozen/h9_step2_seed*.json`, `frozen/h9_scores.json` (`pred_sha256`) |
| Figure 1–6 numeric data | `figures/FIGURE_PLOT_DATA.xlsx` |
| 37-episode paired values, 35/37 and 24/37 | `per_episode/per_episode_statistics.{json,csv}`, `frozen/h9_scores.json` |
| decoder sensitivity, four matrices, no-leak control | `auxiliary/e3_fhm_raw.json`, `e3_per_fold.csv`, `e3b_foldscope.json`, `e5_fidelity.json`, `auxiliary/reports/` |
