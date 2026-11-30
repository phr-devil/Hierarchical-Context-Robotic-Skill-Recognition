# v2.0.2

Release of the reference implementation for the readout-sensitivity and
temporal-evaluation measurement study. Frozen numerical results, the
pre-registration, algorithm defaults and the consumed holdout are unchanged
from `v2.0.0` / `v2.0.1`.

## What changed

| Area | Change |
|---|---|
| Public documentation | README rewritten around a repository map, a dataset-free quick start, a full-pipeline example and a figure/evidence index. `docs/FIGURE_INDEX.md` maps every Fig1–Fig6 panel to its workbook sheet, frozen source and verification command. |
| Evidence access | `evidence/` publishes the pre-registration, locked specification, freeze manifest, 37-episode paired scores, plotting workbook, three DEV figure registries, auxiliary decoder results and audit chronology. Six SEALED/prediction arrays and all raw posteriors remain withheld. |
| Environment | `ENVIRONMENT.md` and `requirements-frozen.txt` record exact versions, thread settings and `PYTHONHASHSEED`, with an explicit cross-environment determinism caveat. |
| Tests | Default-path AST/namespace guards and evidence-integrity checks were added to the public suite (60 tests total). |
| Verification tooling | `scripts/95_verify_evidence.py`, `scripts/96_reference_grid_digest.py` and `scripts/97_release_check.py` provide dataset-free evidence, grid-digest and release checks. |
| Automation | `.github/workflows/ci.yml` installs from `requirements.txt`, runs `00_check_env.py`, all 60 tests, evidence verification and release checks on Linux and Windows (Python 3.11 and 3.13). |
| Citation | Software authors now follow verifiable Git history and the MIT copyright holder; the unpublished manuscript author list is explicitly separate. |
| Corrections | README run instructions, pooled-count rounding, seed naming and hash-verification wording were corrected. |

## Verification performed

* `pytest -q` → **60 passed** (local and clean-clone).
* `python scripts/95_verify_evidence.py` → **ok**: 59/59 listed files match SHA-256 and size; 9 frozen scripts/specs and 17 published frozen artifacts match the freeze manifest; 6 redacted SEALED/prediction arrays are reported absent by design; 37 per-episode rows and 24 all-seed improvements confirmed.
* `python scripts/97_release_check.py` → **ok**: version metadata match; no restricted data tracked; evidence verification passes.
* `python scripts/96_reference_grid_digest.py --check` → **ok**, no digest mismatches.
* `python scripts/00_check_env.py` → exit 0 without the corpus; missing split files are reported as warnings.
* `git diff --check` → clean. Evidence files are marked `-text whitespace=cr-at-eol` so CRLF normalisation cannot break freeze hashes.
* No training, holdout scoring, SEALED access or frozen-result modification was performed.

## Limitations

1. The manuscript is a framework and its author list is not final. The software authors in `CITATION.cff` are not a manuscript author list.
2. Raw test predictions and labels remain unpublished by design; segmental F1 cannot be recomputed from raw arrays. All reported contrasts and counts are supported by score-side files.
3. The six redacted arrays named by the freeze manifest remain unavailable to reviewers; their original hashes are recorded in `H9_FREEZE.json`.
4. `evidence/frozen/scripts/` is provenance only: it contains original absolute paths and a private helper import. The maintained implementation is `src/skillseg/`.
5. h5py 3.16.0 is recorded from the local environment but was not part of the pre-registered pin list.
6. The interval-width conflict (`CONFIRMED` vs strict `INCONCLUSIVE`) remains a reported result; the rule was not changed to resolve it.
