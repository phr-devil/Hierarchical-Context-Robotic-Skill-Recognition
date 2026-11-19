# Post hoc decoder sensitivity (development pool only)

## Status

**EXECUTED ON THE DEVELOPMENT POOL. `POST_HOC_DEV`. NO TEST-SIDE VALUE EXISTS.**

This document reports a measurement made after the confirmation run, on the development pool,
and it reports it as descriptive evidence. It is not part of the preregistered comparison, it
does not revise any published number, and it cannot be converted into a corrected official-test
estimate.

The headline result of this repository — P − A = +4.7555 pp on the 37 test episodes — was
produced by the frozen pipeline, which includes the transition estimator described below. Its
value under any other estimator is **unknown and will remain unknown**: answering that would
require a second pass over a consumed holdout, which the protocol forbids.

## What is being compared

Four transition matrices, applied to one set of A/P posteriors, everything else fixed.

| Label | Estimator | Where it is used |
|---|---|---|
| **F** | `skillseg.decode.transition_matrix()` over the complete timelines of all 111 development episodes, background `-1` included | the frozen pipeline and every number in `results/` |
| **M** | `skillseg.decode.transition_matrix_masked()` over the same timelines, skipping any transition whose source or destination is outside `[0, n_skills)` | opt-in; not called by the pipeline |
| **G** | background frames removed before counting, so skills on either side of a gap become adjacent (one global matrix) | post hoc comparison only |
| **H** | the same bridging rule, estimated **per development fold** | the historical development estimates; reconstructed here |

F is the defect. In F a background label `-1` is a valid NumPy index, so a transition into or
out of background is counted at the last skill index (`Twist`). That contaminates the last
**row** when background is the source and the last **column** when background is the
destination. Across the development grid, 23,263 of 185,340 adjacent transitions (12.6 %) involve
a background frame.

Two consequences differ in size, and they are worth separating:

* a transition **into** background pulls mass out of the row of the class that preceded it,
  depressing its self-transition (Lift 0.731, Release 0.719, Twist 0.679 under F against
  0.997–1.000 under M);
* a transition **out of** background injects mass into the last row from every other row,
  turning a strong smoothing prior into a weak and misdirected one.

## Why the frozen text did not settle it

The specification fixed the smoothing constant (Laplace α = 1), the episode range (all 111, or
per fold) and the instruction that the quantity not change between development and confirmation.
It did not say whether background frames participate in the count, and it froze no digest of the
matrix itself. The development pathway estimates the matrix per fold from training frames with
background already removed, so `-1` never reaches it; the confirmation pathway feeds complete
timelines, so `-1` does. Both call the same counting loop. The difference is a specification
under-definition with a measurable consequence — not a code change, and not a licensed choice.

## Design of the measurement

1. The historical development posteriors were never persisted, so they were regenerated once
   under the frozen development protocol: 17 object folds, three seeds, identical training rows
   for head and probe, the frozen prior correction, lag-3 Viterbi.
2. Fidelity check. Under H the regenerated arm A reproduces the frozen development scores to
   **0.0000** on all 51 (fold, seed) cells; arm P to within 0.0041, fold-mean difference
   +0.0001. This is score-level reproduction in a fixed environment. It is *not* evidence that
   the historical weight files are identical — those were not retained, so parameter identity is
   neither shown nor refuted.
3. Each (fold, seed) unit is decoded four times from the **same** posterior array, changing only
   the transition matrix. Prior correction, lag, IoU 0.5, greedy matching, object-cell
   aggregation, evaluation frames and their order are identical across conditions.
4. A separate no-leak control re-estimates F and M per fold after removing the held-out object's
   frames, so that the defect can be separated from the estimation range. That control
   reproduces H exactly when background frames are dropped from the same sequences.

## Result

Fold mean over 17 folds, seeds averaged inside each fold:

| Quantity | F (frozen) | M (masked) | G (bridged) | H (per-fold bridged) |
|---|---|---|---|---|
| Arm A segF1 | 0.6676 | 0.6879 | 0.7212 | 0.7210 |
| Arm P segF1 | 0.6989 | 0.7156 | 0.7389 | 0.7386 |
| **P − A** | **+3.12 pp** | **+2.77 pp** | **+1.76 pp** | **+1.76 pp** |
| Folds with P > A | 17 / 17 | 17 / 17 | 17 / 17 | 17 / 17 |
| P − A, episode-paired | +3.19 | +2.91 | +1.96 | +1.95 |
| Episodes with P > A (of 111) | 102 | 101 | 93 | 92 |
| Predictions changed versus F | — | 1.62 % | 3.60 % | 3.60 % |
| Error rate within two frames of background | 25.4 % | 24.6 % | 19.8 % | 19.9 % |

The H row reproduces the development values quoted elsewhere in this repository (+1.75 pp at
cell level, +1.92 pp episode-paired) to 0.03 pp; the residual is the re-fitted probe.

**Decomposition.** On the same frame set the no-leak control gives F +3.11 and M +2.70, so the
estimation range is worth at most 0.07 pp. What remains splits cleanly:

```
F -> M : -0.41 pp   the negative-index defect itself
M -> H : -0.94 pp   skipping background versus bridging across it
total    1.35 pp    how much F inflates the contrast on the development pool
```

The repair costs more than the defect: F differs from H by roughly 3.3 times as much as from M.

**Where the change sits.** Lift F1 moves 0.635 → 0.679 → 0.772 and Release 0.467 → 0.494 →
0.559 across F, M and G/H, while Twist stays at 0.078 in all four conditions. The contaminated
index is therefore not the carrier of the change: Twist has almost no usable segmental quality
to begin with. F lowers both arms but lowers A more (A −5.3 pp, P −4.0 pp relative to H), and
the paired difference is largest when the prior is weakest (M) and smallest when it is strongest
and correct (G/H).

## What this licenses

Permitted:

* on the development pool the paired difference is positive under all four estimators, in 17 of
  17 folds and in at least 92 of 111 episodes, with a magnitude between **+1.76 and +3.12 pp**;
* the frozen estimator inflates the contrast on that pool by 1.35 pp, of which 0.41 pp is the
  defect and 0.94 pp the choice of repair;
* a same-decoder comparison — both conditions F, both episode-paired — puts development at +3.19
  and the test split at +4.76, an increment of **1.57 pp**. The pair (+1.75, +4.76) printed side
  by side in earlier drafts compares two different decoders and must not be read as an increment
  of about 3 pp.

Forbidden:

* any statement that +4.76 pp holds, or would hold, under a corrected decoder;
* any statement that the defect "cancels" because both arms share the matrix. They do share it,
  and the contrast still moves 1.35 pp;
* treating the 51 (fold, seed) cells as 51 independent observations. Everything here is paired
  and descriptive: no interval, no p-value, no significance claim;
* calling M the correct decoder. M is the most conservative variant, and its near-identity
  diagonal (0.995–1.000) is itself a modelling defect: with no background state the transition
  model has almost nothing to say. A model with background as a tenth state, or a
  duration/semi-Markov decoder, was **not** fitted.

## Reproducing this

The audit lives with the project's development record, not in this repository, because it needs
the corpus, about 25 minutes on ten CPU cores and 554 MB of intermediate posteriors. It consists of:

| Script | Role |
|---|---|
| `e1_manifest.py` | fold/split verification and the run manifest |
| `e2_train_oof.py` | 51 out-of-fold A/P fits; writes posteriors, weights and hashes |
| `e3_decode_fhm.py` | F/M/G/H decoding and paired scoring on one posterior set |
| `e3b_foldscope.py` | the no-leak control (F and M per fold, held-out object removed) |
| `e5_fidelity.py` | comparison against the frozen development scores |

Neither the posteriors nor the refitted weights are published here: they are a development-side
re-fit, not a frozen deliverable, and publishing them would invite them to be mistaken for the
frozen predictions. The synthetic decoder tests in `tests/test_decode.py` pin the two
implementations that ship in this repository, and that is the part a reader can check without
the corpus.
