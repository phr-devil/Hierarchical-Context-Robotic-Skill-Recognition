# Readout Sensitivity and Temporal Evaluation in Sensor-Based Robot Skill Segmentation for Contact-Rich Assembly

[![CI](https://github.com/phr-devil/Hierarchical-Context-Robotic-Skill-Recognition/actions/workflows/ci.yml/badge.svg)](https://github.com/phr-devil/Hierarchical-Context-Robotic-Skill-Recognition/actions/workflows/ci.yml)

Reference implementation for the manuscript of that title. The manuscript is
not published, so this repository does not cite it as a paper; see
[CITATION.cff](CITATION.cff).

This is a **measurement study**, not a new model. It asks how much of the
reported segmental F1 is fixed by annotation and the evaluation grid, and
whether changing the **readout** on a frozen encoder moves the score more than
adding hierarchical context. The answer on REASSEMBLE is: a substantial part is
fixed by the measurement layer; the readout effect is large but its interval is
wider than the pre-registration allowed, and seed variation makes a lower bound
more defensible than a point estimate.

---

## Repository map

| Path | What a reader needs it for |
|---|---|
| `src/skillseg/` | maintained implementation: data, features, models, decoding, metrics, pipeline, seed checks and evidence verification |
| `scripts/00`–`50` | install check, grid build, training/inference, scoring, decision rule, censoring diagnostic |
| `scripts/90`–`97` | reference-grid verification, evidence verification, grid digest, release check |
| `configs/default.json` | machine-readable protocol constants |
| `docs/PROTOCOL.md`, `docs/SCORING.md` | what was fixed in advance and how the endpoint is computed |
| `docs/RESULTS.md` | full frozen tables, including unfavourable results |
| `docs/DECODER_SENSITIVITY.md` | what may and may not be claimed about decoding |
| [docs/FIGURE_INDEX.md](docs/FIGURE_INDEX.md) | every manuscript panel → workbook sheet / frozen source / verification command |
| `evidence/` | score-side evidence package (no SEALED labels, predictions or DEV posteriors) |
| `ENVIRONMENT.md`, `requirements-frozen.txt` | exact frozen environment and determinism boundary |
| `results/` | frozen summary endpoint and decision record |
| `legacy/context_study/` | archived prior study, retained for provenance only |

---

## Key results

Official test split: 37 episodes, scored once after the protocol was frozen.
Segmental F1 is the mean over episodes after averaging three seeds **inside**
each episode; the definition is in [docs/SCORING.md](docs/SCORING.md).

| Arm | What it is | segF1 |
|---|---|---|
| **A** | causal GRU (72→48) trained jointly with a softmax skill head | 0.7001 |
| **P** | the same seed's GRU, **frozen**, with a class-balanced logistic probe on its 48-d hidden state | **0.7477** |
| **S** | single-frame class-balanced logistic regression, no encoder | 0.6619 |

Paired episode-level effect, P − A: **+4.7555 pp**; 95% bootstrap interval
(4,000 episode resamples) **[+3.4741, +5.9937] pp**; width 2.5196 pp;
**35/37** episodes improved; Wilcoxon p = 7.2e-8, sign-test p = 5.1e-9.

Three qualifications are part of the result:

* **The width condition fails.** The pre-registered bound was 2.0 pp. The coded
  ordered rule passes effect size, interval sign and episode count and returns
  `CONFIRMED`; treating width as a confirmation condition gives
  `INCONCLUSIVE`. Both readings are reported — see
  `results/decision_record.json`.
* **Seed variation is large.** Per-seed differences are +8.85, +1.47 and
  +3.95 pp. The defensible lower bound is **24/37 episodes improve under all
  three seeds**; +8.85 pp is not the effect.
* **The number is decoder-conditional.** The frozen transition matrix contains
  a documented background-negative-index defect. Re-decoding the same
  **development** posteriors with four estimators gives P−A between +1.76 and
  +3.12 pp; the frozen estimator inflates it by 1.35 pp (0.41 defect +
  0.94 repair-strategy difference). No corrected test-side value exists.
  See [docs/DECODER_SENSITIVITY.md](docs/DECODER_SENSITIVITY.md).

This is a **same-dataset** result: the 37 test episodes come from the same five
recording days and same 17 objects as training. No cross-day, cross-session or
cross-embodiment claim is made. Full tables and diagnostics are in
[docs/RESULTS.md](docs/RESULTS.md).

---

## Quick start

### A. No corpus required — install, test, verify the evidence

```bash
python -m venv .venv && . .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -e .
pytest                                          # 60 dataset-free tests
python scripts/95_verify_evidence.py            # 56-file SHA-256 evidence check
```

`torch` is only needed for the recurrent arms; `pytest -k "not arms"` runs
without it. The exact environment used for the frozen run is in
[ENVIRONMENT.md](ENVIRONMENT.md).

### B. With the REASSEMBLE corpus — full pipeline

```bash
export REASSEMBLE=/data/REASSEMBLE              # PowerShell: $env:REASSEMBLE = "..."
python scripts/00_check_env.py --dataset-root "$REASSEMBLE"
python scripts/10_build_grid.py --split train --dataset-root "$REASSEMBLE"
python scripts/10_build_grid.py --split test  --dataset-root "$REASSEMBLE"

for s in 0 1 2; do
  python scripts/20_train_predict.py --seed-index $s --dataset-root "$REASSEMBLE"
done

python scripts/30_score.py
python scripts/40_decide.py
python scripts/50_censoring.py --split test --dataset-root "$REASSEMBLE"
```

`--dataset-root` may be replaced by the `SKILLSEG_DATASET_ROOT` environment
variable. Generated grids, features and predictions go to `./artifacts` and
are not committed. Steps 3/4 write **new** `results/scores.json` and
`results/decision.json`; they do **not** overwrite the frozen
`paper_results.json` / `decision_record.json`. Re-running the consumed holdout
to replace the published number is not part of the protocol.

On one CPU core, grid/features for 111 episodes take about 1 minute, one seed
about 4 minutes, and scoring under a minute.

---

## Dataset

[REASSEMBLE](https://tuwien-asl.github.io/REASSEMBLE_page/) is a contact-rich
assembly corpus with 9 low-level skills, 4 high-level actions, 17 objects and
148 episodes over 5 recording days. It is **not redistributed here**. Download
it from the official release (`git clone https://github.com/TUWIEN-ASL/REASSEMBLE.git`,
dataset paper arXiv:2502.05086) and use its split files:

```
REASSEMBLE/
  data/data/<episode>.h5          # robot_state, timestamps, segments_info
  splits/train_split1.txt         # 111 episodes
  splits/test_split1.txt          # 37 episodes
```

Only robot state is read: 60 proprioception dims and 12 force/torque dims.
No camera, audio, event or object-identity signal is used at inference time.
The dataset has its own licence; the MIT licence here does not grant rights to it.

---

## Figures and reproduction material

[docs/FIGURE_INDEX.md](docs/FIGURE_INDEX.md) maps every Fig1–Fig6 panel to its
workbook sheet, frozen source and verification command. The numeric tables are
in `evidence/figures/FIGURE_PLOT_DATA.xlsx`; three small DEV registries are in
`evidence/figures/sources/`.

The score-side [evidence package](evidence/README.md) includes the
pre-registration, locked specification, freeze manifest, 37-episode paired
values, plotting data and development sensitivity results. It is verified by
`scripts/95_verify_evidence.py` and contains no SEALED labels, test predictions
or DEV posteriors. `scripts/96_reference_grid_digest.py` compares a locally
built development grid with the published digest; the raw grid is not
redistributed.

---

## Method in brief

```
                  15 x 72 causal history
                            |
                  GRU(72 -> 48)  <-- trained once per seed (arm A)
                            |
          +-----------------+------------------+
          |                                    |
    Linear(48 -> 9)                  frozen 48-d hidden state
    trained jointly                          |
    with encoder                  LogisticRegression (balanced)
          |                                    |
        arm A                                arm P

    72-d frame features -> LogisticRegression -> arm S
```

Arm P is a readout replacement on arm A's frozen encoder, not a second model.
`freeze_encoder`, `ProbeFit`, `assert_paired` and `verify_seed_pairing` enforce
this in code; `tests/test_arms.py` corrupts the encoder after fitting and
requires the pairing check to fail.

A **cell** is one `(episode, object)` run between object/background changes.
Ground-truth and predicted runs are matched one-to-one within the same class by
frame-index IoU ≥ 0.5, greedily by best IoU; `S_cell = 2TP / (2TP + FP + FN)`.
An episode is the unweighted mean of its cells, and episodes are the
statistical unit. The 473 cells and 3 × 37 seed-episode pairs are diagnostics.

---

## Reproducibility status

| Layer | Status | Basis |
|---|---|---|
| grid, labels, background mask, 72-d features | **REPRODUCED** | rebuilt from the corpus and compared bit-for-bit with the frozen grid (111 episodes, 185,451 frames, max diff 0.0) |
| cell/episode aggregation, bootstrap, decision | **REPRODUCED** | recomputed from frozen per-episode values; Δ, bounds, width and counts match to 0.0 |
| training, holdout inference, pooled/per-class scores | **FROZEN_VERIFIED** | one pass; holdout consumed; not re-run |
| grid censoring, long-`Release` diagnostics | **FROZEN_VERIFIED** | from the same frozen pass |
| development decoder sensitivity | **POST_HOC_DEV** | measured once on DEV; score-side results in `evidence/auxiliary/` |
| `legacy/context_study/` | **REPORTED_ONLY** | archived, not part of the current claim |

Bit-identical retraining requires the same torch build and thread settings;
`ENVIRONMENT.md` records them. Cross-environment determinism is not claimed.

---

## Interpretation limits

| Observation | Dev | Test | Reading |
|---|---|---|---|
| `Release` segments with ≤2 grid frames | 54.9% | 64.5% | includes 0, 1 and 2 frames; **not** zero-frame censoring |
| all segments with ≤2 grid frames | 14.9% | 17.1% | pooled across nine skills |
| native intervals with 0 grid frames | 1.07% | 1.35% | pooled; not `Release`-specific |
| long `Release` (≥6 frames) matched at IoU 0.5 | 28.0% | 7.3% | diagnostic, not an annotation verdict |

No double-annotated subset was collected, so the study does not show that
`Release` annotations are wrong. It does not support comparison with published
F1@τ from video baselines: class inventory, metric and modality differ. Cells
are equally weighted, not frame-weighted. Object-level DEV leave-one-out is not
leave-one-domain-out. Three seeds are reported, not eliminated.

---

## Tests and CI

`pytest` runs 60 dataset-free tests covering decoding equivalence, the default
F-estimator guard, matching, aggregation, bootstrap, pairing, the decision
rule, evidence hashes and censoring. The GitHub Actions workflow repeats
installation, tests and evidence verification on a clean checkout. It does not
train or access the corpus.

---

## Licence and citation

Code and documentation are MIT licensed; see [LICENSE](LICENSE). This covers
`src/`, `scripts/`, `tests/`, `configs/`, `docs/`, `evidence/` and `legacy/`.
It does **not** cover the REASSEMBLE corpus, third-party dependencies or the
unpublished manuscript. Cite the software through [CITATION.cff](CITATION.cff);
no DOI or article citation is claimed until the manuscript is published.
Software authors in `CITATION.cff` follow verifiable Git history and are not a
manuscript author list.

Questions: open an issue on this repository.
