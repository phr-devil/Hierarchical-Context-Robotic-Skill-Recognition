# Figure and reproduction index

Every plotted value is either in `evidence/figures/FIGURE_PLOT_DATA.xlsx` or in a
small frozen registry under `evidence/figures/sources/`. The workbook is the
authoritative numeric source; the registries explain where DEV-side panels came
from. No panel requires SEALED data to read.

| Panel | Manuscript role | Open this | Reproduce / check with | Evidence class |
|---|---|---|---|---|
| Fig1a | corpus and split composition | workbook `Fig1a` | dataset split files in your own REASSEMBLE copy | descriptive |
| Fig1b | class distribution | workbook `Fig1b`; `evidence/frozen/h9_secondary.json` | `scripts/50_censoring.py --split train/test` | FROZEN_VERIFIED |
| Fig1c | recording-day balance | workbook `Fig1c` | split files; no test-side prediction needed | descriptive |
| Fig2a | DEV baseline and prior-exponent sweep | `evidence/figures/sources/h1_registry.json`, `a1_trace.json` | `legacy/context_study/` (archived, not maintained) | REPORTED_ONLY |
| Fig2b | hierarchical-context contrast by seed | `evidence/figures/sources/a1_trace.json` | DEV object-level protocol only; see `docs/RESULTS.md` | REPORTED_ONLY |
| Fig2c | DEV A/P fold values | `evidence/figures/sources/a1_trace.json` | 17 object folds × 3 seeds; no SEALED data | REPORTED_ONLY |
| Fig3a | per-episode confirmation scores | workbook `Fig3a`; `evidence/per_episode/per_episode_statistics.csv` | `python scripts/95_verify_evidence.py` | FROZEN_VERIFIED / REPRODUCED from frozen |
| Fig3b | seed heterogeneity and all-seed improvements | workbook `Fig3b`; per-episode statistics | same verification command | FROZEN_VERIFIED |
| Fig3c | endpoint, bootstrap CI and width clause | workbook `Fig3c`; `evidence/frozen/h9_verdict.json`; `results/decision_record.json` | `python scripts/40_decide.py` on frozen values | FROZEN_VERIFIED |
| Fig4a–b | short-grid coverage and train–test gap | workbook `Fig4a`/`Fig4b`; `h9_secondary.json` | `python scripts/50_censoring.py --split test --dataset-root ...` | FROZEN_VERIFIED |
| Fig5a–c | segment durations and long-`Release` diagnostics | workbook `Fig5a`/`Fig5b`/`Fig5c`; `h9_secondary.json` | label-side recomputation through `scripts/50_censoring.py`; prediction-side values are frozen only | FROZEN_VERIFIED |
| Fig6 | onset confuser AUC | `evidence/figures/sources/x6_event.json` | DEV emission-side registry only; no held-out data | REPORTED_ONLY |

## Reading rules

1. **A panel is not a claim on another pool.** Fig2 panels are development or
   archived measurements; Fig3 panels are the single-pass confirmation result.
   They must not be averaged or compared as if they shared a unit.
2. **Unfavourable numbers stay in the workbook.** The width violation, negative
   context contrast, per-seed spread and near-zero `Nudge` score are present.
3. **No raw-array recomputation is offered.** The test predictions and labels
   are not published; score-side files support every reported contrast.
4. **Panel-to-file correspondence is checked by hash.** The integrity manifest
   `evidence/MANIFEST.json` covers the workbook and all three source registries.
