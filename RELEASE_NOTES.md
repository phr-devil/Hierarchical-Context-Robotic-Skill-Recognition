# Local release candidate 2.0.2

Status: **local candidate only**. No GitHub push, no remote tag, no Release.
Baseline: `repo_publish` HEAD `119a2c2` (clean tree at the time of copying).
Frozen numerical results, pre-registration, algorithm defaults and the consumed
holdout are unchanged.

## What this candidate fixes

| Review item | Change |
|---|---|
| P0-1 | The candidate carries the H16 documentation state locally: README, `REPRODUCIBILITY.md`, `docs/DECODER_SENSITIVITY.md` and `docs/RESULTS.md` describe the measured decoder contrast (+1.76…+3.12 pp, 1.35 pp decomposition, `PROTOCOL_DEVIATION`). Publishing this candidate removes the contradiction between the manuscript and the old public `main`. |
| P0-2 | Added `evidence/` with the pre-registration, locked specification, freeze manifest, 37-episode score file, fingerprint logs, plotting workbook, auxiliary decoder results and a chronology note. Added `evidence/MANIFEST.json` and `scripts/95_verify_evidence.py`. |
| P0-3 | Added `ENVIRONMENT.md` and `requirements-frozen.txt` with the exact recorded versions, thread settings and `PYTHONHASHSEED`. Stated explicitly that determinism is environment-conditional. |
| P1-1 | Added `tests/test_default_path.py`, porting the AST/namespace guards that previously existed only in the private audit. The official path is now pinned in the public suite. |
| P1-2 | Added `evidence/grid/REFERENCE_GRID_MANIFEST.json` and `scripts/96_reference_grid_digest.py`: file SHA-256, canonical array digests and shape/count summary, without redistributing the grid or its `ALL` features. |
| P2-1 | Corrected README run instructions: steps 3/4 create new JSON files and do not overwrite the frozen record. |
| P2-2 | Fixed pooled TP/FP/FN in `docs/RESULTS.md` to the nearest-integer rounding of three-seed means, matching `results/paper_results.json`; documented that pooled F1 is the mean of seed F1 values. |
| P2-3 | Corrected `scripts/30_score.py` wording to "verified before labels were used for scoring". A corrected manuscript **working copy** is kept outside the public candidate at `dev_postreview_v1/local_manuscript/`; the unpublished manuscript text is not included in this repository. |
| P2-4 | Added the training-seed / `fold_seed + 1` naming mapping to `docs/PROTOCOL.md`. |
| Housekeeping | Bumped local version metadata to 2.0.2; added `src/skillseg/evidence.py`, `tests/test_evidence.py`, evidence documentation; removed cache directories; kept `legacy/` as historical evidence. |

## Verification performed

* `python -m pytest -q` → **60 passed** (54 baseline + 6 new tests).
* `python scripts/95_verify_evidence.py` → **ok**: 56/56 listed files match SHA-256 and size; 9 frozen scripts/specs and 17 published frozen artifacts match the freeze manifest; 6 redacted SEALED/prediction arrays are reported as absent by design; 37 per-episode rows and 24 all-seed improvements confirmed.
* `python scripts/96_reference_grid_digest.py --reference <frozen grid> --check evidence/grid/REFERENCE_GRID_MANIFEST.json` → **ok**, no digest mismatches.
* `python -m py_compile scripts/*.py src/skillseg/*.py` → ok.
* A fresh `git clone` of the candidate was checked: all 56 evidence hashes still
  match and `pytest -q -p no:cacheprovider` → 60 passed. Evidence files are
  marked `-text` in `.gitattributes`, so CRLF normalisation cannot break the
  freeze hashes.

No training, no holdout scoring, no SEALED access, no frozen-result modification.

## Remaining limitations

1. The manuscript is still a framework, and `CITATION.cff` still has an explicit author placeholder. These are status gaps, not code defects; they must be resolved by the authors before submission.
2. Raw test predictions and labels remain unpublished by design, so segmental F1 cannot be recomputed from raw arrays; the published score-side files support all reported contrasts and counts.
3. The six redacted arrays held by the freeze manifest are not available to reviewers; the freeze file still carries their original hashes as a record of the one-pass protocol.
4. The frozen scripts in `evidence/frozen/scripts/` are provenance only: they contain original absolute paths and import a private helper. The maintained implementation is `src/skillseg/`.
5. h5py 3.16.0 is recorded from the local environment but was not part of the pre-registered pin list.
6. The interval-width conflict (`CONFIRMED` vs `INCONCLUSIVE`) remains a reported result; this candidate does not resolve it by changing the rule.
