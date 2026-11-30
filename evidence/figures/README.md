# Numeric data for Figures 1–6

`FIGURE_PLOT_DATA.xlsx` is a value-only workbook: 15 worksheets, no formulas,
no embedded objects and no raw signals. Sheet names are the figure panels.
Column one is the category or x-axis value; the remaining columns are point
estimates, counts and uncertainty intervals as labelled in the header row.

`sources/` contains three small DEV-side JSON registries that feed the earlier
panels. They contain scores and counts only — no corpus signals, no SEALED
arrays and no test predictions.

| Panels | What is plotted | Primary source | Limits |
|---|---|---|---|
| Fig1a | corpus and split overview | workbook only; official REASSEMBLE split files | descriptive counts |
| Fig1b | class distribution by split | workbook only; `h9_secondary.json` | label-side counts |
| Fig1c | recording-day composition of the split | workbook only; official split files | same days in train and test |
| Fig2a | DEV baseline sweep (SF/GRU variants, prior exponent, Viterbi) | `sources/h1_registry.json`, `sources/a1_trace.json` | `REPORTED_ONLY` / DEV; not the confirmation endpoint |
| Fig2b | DEV hierarchical-context effect by seed | `sources/a1_trace.json` | DEV effect, negative; not comparable with P−A |
| Fig2c | DEV object-level fold values for A and P | `sources/a1_trace.json` | 17 object folds, 3 seeds; dev only |
| Fig3a | per-episode confirmation scores and P−A, ranked | `frozen/h9_scores.json`, `per_episode/per_episode_statistics.csv` | 37 episodes; seed-averaged |
| Fig3b | confirmation endpoint by seed and all-seed improvement count | `frozen/h9_scores.json`, `per_episode/` | seeds averaged inside episodes |
| Fig3c | endpoint, CI, width clause and decision thresholds | `frozen/h9_verdict.json`, `results/decision_record.json` | both `CONFIRMED` and strict `INCONCLUSIVE` retained |
| Fig4a | short-grid coverage by class and split | `frozen/h9_secondary.json`, `scripts/50_censoring.py` | ≤2 frames includes 0, 1 and 2; not zero-frame censoring |
| Fig4b | per-class train–test coverage gap | `frozen/h9_secondary.json` | descriptive; classes under 20 segments not judged |
| Fig5a | native segment duration distributions | `frozen/h9_secondary.json` | label-side |
| Fig5b | segment match rate by frame-length bucket | `frozen/h9_secondary.json` | deterministic SF reference decoder |
| Fig5c | long-segment match and `Grasp` confusion | `frozen/h9_secondary.json` | diagnostic, not a causal claim |
| Fig6 | onset confuser AUC (`Release` vs `Grasp`, `Lift` vs `Approach`) | `sources/x6_event.json` | DEV emission-side diagnostic; not used in the decision |

Negative and unfavourable results are kept: the interval-width violation, the
three per-seed contrasts smaller than the pooled effect, the negative
hierarchical-context contrast, and classes with near-zero F1 are all present.
No sheet was pruned to make a figure more favourable.

The workbook and the three source registries are frozen numeric tables. See
[../README.md](../README.md) for source mapping and the limits on
recomputation.
