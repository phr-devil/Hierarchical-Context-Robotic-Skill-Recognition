# Reproducibility

What was re-run, what was not, and how to check either claim.

**Status at `v2.0.2`.** The frozen algorithm, configuration and numerical results are unchanged
from `v2.0.0`/`v2.0.1`. This release adds the published score-side
[evidence package](evidence/README.md), exact environment records, a reference-grid digest, the
missing default-path guard test, a figure/evidence index, automated dataset-free CI and
documentation corrections. No training, holdout scoring or SEALED access was repeated to produce
it. The commands under "Reproducing the verification" are non-experimental checks;
`scripts/20_train_predict.py` and `scripts/30_score.py` were not executed against the corpus.
GitHub Actions repeats installation, tests and evidence verification on a clean checkout.

---

## Post-v2.0.1 decoder audit (later `main` changes)

The historical `v2.0.1` tag and the frozen numerical results remain unchanged.
The later `main` updates expose an **opt-in** background-masked transition
estimator and add synthetic regression tests pinning both estimators. The frozen
`transition_matrix()`, the default pipeline, `configs/default.json`, and the
reported A/P/S scores are not changed.

The defect is now described precisely: a background label `-1` can index the last
row **or** the last column of the transition matrix. Because all arms share the
matrix, the defect does not cancel by construction, and the question was left open
in the previous version of this file.

**It has since been measured — on the development pool only.** The same A/P
posteriors were decoded with four estimators, changing nothing else: the frozen
matrix (F), a background-skipping variant (M), a bridged variant estimated globally
(G) and the per-fold bridged estimator the development protocol actually used (H).
The paired difference P − A is +3.12, +2.77, +1.76 and +1.76 pp respectively,
positive in 17 of 17 folds in all four conditions. The frozen estimator inflates the
contrast by 1.35 pp on that pool — 0.41 pp the defect, 0.94 pp the choice of repair.

Three statements bound that result.

* It is `POST_HOC_DEV`. It was not preregistered, it changes no published number, and
  it is descriptive: 51 (fold, seed) cells are correlated, so no interval and no
  p-value is attached.
* There is **no test-side value** under any estimator other than the frozen one, and
  none can be produced: the 37 episodes were decoded once and the holdout is consumed.
* The regenerated development posteriors reproduce the frozen development scores to
  0.0000 per cell for arm A and 0.0041 at worst for arm P. That is score-level
  reproduction in a fixed environment, not evidence that the historical weight files
  are identical — they were not retained.

The protocol, the evidence it rests on, the results and the reporting restrictions are in
[docs/DECODER_SENSITIVITY.md](docs/DECODER_SENSITIVITY.md). The audit scripts are
part of the project's development record rather than this repository, because they
need the corpus and 554 MB of intermediate posteriors; nothing in the existing
`results/*.json` was recomputed, and no corrected-decoder result is labelled
`REPRODUCED`.

---

## Environment

| | |
|---|---|
| Python | 3.13 (local interpreter 3.13.14; 3.10+ expected to work) |
| CPU only | no GPU used at any point |
| numpy / scipy / scikit-learn / torch / h5py | 2.5.4 / 1.18.1 / 1.9.1 / 2.15.0+cpu / 3.16.0 |
| threads and hashing | `OMP_NUM_THREADS=2`, `MKL_NUM_THREADS=2`, `OPENBLAS_NUM_THREADS=2`, two torch threads, `PYTHONHASHSEED=0` |
| wall clock, one seed | ≈ 4 min training and inference, ≈ 2 min grid and features for 111 episodes |

The exact pins, their provenance and the determinism caveat are in
[ENVIRONMENT.md](ENVIRONMENT.md) and `requirements-frozen.txt`. `pytest` runs
the unit suite in well under a minute without the corpus.

---

## What was verified here

### 1. Grid, labels, background mask and features — REPRODUCED

`scripts/90_verify_dev_grid.py` rebuilds the development split from the corpus and compares it
to the grid the frozen scoring run consumed, element by element, with zero tolerance.

```
grid frames=185451 annotated=169728 background=15723 (8.48%) episodes=111
frame features (185451, 72) dtype=float32
{
 "split": "train",
 "reference_frames": 185451,
 "rebuilt_frames": 185451,
 "frames_equal": true,
 "episode_ids_equal": true,
 "times_max_abs_diff": 0.0,
 "labels_equal": true,
 "background_equal": true,
 "features_max_abs_diff": 0.0,
 "features_shape_equal": true,
 "identical": true
}
```

This covers the parts that are most likely to drift silently: the `start + 0.4 s` frame rule,
the `0.2 s` stride, the skip rule for short segments, the insertion of background frames, the
temporal ordering used for windows, and the 60 + 12 feature construction.

### 2. Aggregation and paired inference — REPRODUCED

Given the frozen per-episode values, the aggregation and decision code in `skillseg.metrics`
reproduces the frozen report exactly:

```
delta    0.0475553982   (difference 0.0)
ci95     [0.0347411538, 0.0599369398]   (difference 0.0 on both bounds)
width    0.0251957861   (difference 0.0)
episodes improved      35
t statistic            7.234272
verdict                CONFIRMED
verdict_strict         INCONCLUSIVE
clause_conflict        true
```

Seed averaging also matches: recomputing the seed-averaged episode arrays from the per-seed
values reproduces the frozen paired arrays with a maximum difference of 0.0.

### 3. Decision-rule behaviour — REPRODUCED

`tests/test_protocol.py` covers the four branches with synthetic inputs, including the width
conflict: a case that clears effect size, sign and episode count while exceeding the width bound
must return `CONFIRMED`, `underpowered`, `clause_conflict` and `verdict_strict == INCONCLUSIVE`.
`tests/test_arms.py` corrupts the encoder after the probe is fitted and requires
`assert_paired` to raise.

---

## What was not re-run

### Training, holdout inference, per-class and pooled scores — FROZEN_VERIFIED

The 37 test episodes were scored once, before this repository existed in its current form. The
holdout is consumed: re-running training or inference to obtain a slightly different number
would be a second look at the same data, and the pre-registration forbids it. The values are
therefore reported as they were produced, with their hashes, and the code that produced them is
this code.

For the same reason `scripts/20_train_predict.py` and `scripts/30_score.py` have **not** been
executed against the corpus in this checkout: doing so would mean building the test grid and
running inference over the consumed holdout. What was exercised here is `scripts/10_build_grid.py`
(development split, executed) and `scripts/90_verify_dev_grid.py` (executed, identical), plus the
components of steps 2 and 3 through the unit suite — pairing, decoding, matching, aggregation and
the decision rule — and the decision step end to end on the frozen per-episode values.

A reader who runs the pipeline end to end will get numbers close to, but not necessarily
identical to, those above. Sources of legitimate divergence, in order of size:

1. **torch version and thread count** — the batch loop draws from the global RNG; a different
   torch build changes the sampled order and therefore the trained encoder;
2. **BLAS and `lbfgs` convergence** in the logistic readouts;
3. **species of the CPU** for floating-point reductions.

The protocol is deterministic conditional on the environment, not across environments. A
bit-identical rerun requires the same torch build; no claim is made that it is portable.

### Secondary diagnostics — FROZEN_VERIFIED

Grid censoring and the long-`Release` confusion were computed from the same frozen scoring
pass. `scripts/50_censoring.py` recomputes the label-side half from the corpus and will agree
with the censoring table, because that half uses no prediction.

---

## Reproducing the verification

```bash
# unit tests and published-evidence checks, no dataset required
pytest
python scripts/95_verify_evidence.py

# grid equivalence (needs the corpus and a reference grid file)
python scripts/90_verify_dev_grid.py \
    --reference /path/to/reference_grid.npz \
    --dataset-root /path/to/REASSEMBLE

# check that a locally built grid matches the published digest, without
# redistributing the grid itself
python scripts/96_reference_grid_digest.py \
    --reference /path/to/grid.npz \
    --check evidence/grid/REFERENCE_GRID_MANIFEST.json
```

The reference file must contain `grid_ep`, `grid_t`, `grid_label`, `is_bg` and `ALL`, which is
the layout the frozen scoring program used. Exit code 0 from `scripts/90` means the rebuild is
identical. `scripts/96` compares the file digest and canonical array digests recorded in
`evidence/grid/REFERENCE_GRID_MANIFEST.json`; the raw `ALL` array is not published, so a reader
must build it from the corpus they obtained.

---

## Evidence classes

| Layer | Class |
|---|---|
| grid, labels, background mask, features | REPRODUCED |
| cell/episode aggregation, bootstrap, decision rule | REPRODUCED |
| training, test inference, per-class and pooled scores | FROZEN_VERIFIED |
| grid censoring, long-`Release` confusion | FROZEN_VERIFIED |
| development decoder sensitivity (four transition matrices) | POST_HOC_DEV — measured once on the development pool, outside this repository; score-side results in `evidence/auxiliary/`, summary in [docs/DECODER_SENSITIVITY.md](docs/DECODER_SENSITIVITY.md) |
| published evidence package | FROZEN_VERIFIED / REPRODUCED-from-frozen / READ_ONLY_CHECK by directory; see [evidence/README.md](evidence/README.md) |
| development reference-grid digest | READ_ONLY_CHECK — digest and summary only; no corpus data redistributed |
| `legacy/context_study/` results | REPORTED_ONLY — archived, not reproduced by this code, not part of the current claim |

No result in this repository is labelled REPRODUCED unless it was recomputed here and matched.
The development sensitivity is not a reproduction of anything: it is a new measurement on a
pool that was already used, and it is labelled accordingly.
