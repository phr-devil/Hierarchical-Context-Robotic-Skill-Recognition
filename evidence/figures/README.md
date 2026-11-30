# Numeric data for Figures 1–6

`FIGURE_PLOT_DATA.xlsx` is a value-only workbook: 15 worksheets, no formulas,
no embedded objects and no raw signals. Each sheet is named after the panel it
feeds. Column one is the category or x-axis value; the remaining columns are
point estimates, sample sizes and uncertainty intervals as labelled in the
header row.

| Sheets | Panel content | Unit / uncertainty |
|---|---|---|
| Fig1a, Fig1b, Fig1c | grid coverage and censoring diagnostics | share or count; n per class/segment in the table |
| Fig2a, Fig2b, Fig2c | confirmation endpoint, seed contrast and per-episode paired values | segmental F1 (0–1) or pp; 95% percentile bootstrap where labelled |
| Fig3a, Fig3b, Fig3c | per-class and pooled scores, confusion diagnostics | F1 (0–1), pp difference, frame counts |
| Fig4a, Fig4b | readout-versus-context development comparison | pp; fold-level n in the table |
| Fig5a, Fig5b, Fig5c | decoder-sensitivity contrasts | pp; 17 folds / 51 fold-seed units as labelled |
| Fig6 | decision-rule interval and width clause | pp; CI bounds from 4,000 episode resamples |

Negative and unfavourable results are kept in the workbook: the interval-width
violation, the three per-seed contrasts smaller than the pooled effect, the
negative hierarchical-context contrast, and the classes with near-zero F1 are
all present. No sheet has been pruned to make a figure more favourable.

The workbook was produced from frozen score-side artifacts; see
[../README.md](../README.md) for the source mapping and the restrictions on
recomputation.
