# Chronology of the decoder audits

These reports were written at different stages and **do not all describe the
same state of knowledge**. Read them in this order:

1. `DEV_DECODER_AUDIT_README.md`, `CODE_VALIDATION.md`, `DEV_ARTIFACT_AUDIT.md`
   and `DEV_DECODER_SENSITIVITY.md` — the first audit (H14). It established
   that the frozen official path uses the original estimator, that the
   background-masked decoder is opt-in, and that historical A/P DEV posteriors
   were missing at that moment. Its `A/P = NOT_RUN` status is **superseded**.
2. `P0_PROVENANCE.md`, `P1_MATRIX_VALIDATION.md`, `P2_DEV_EXPERIMENT.md` and
   `P3_VERDICT.md` — the later trace (H15). New DEV posteriors were generated
   under authorisation; A/P sensitivity was then measured with four transition
   estimators (F/M/G/H), 17/17 folds positive for each, and a no-leak control.

The headline in the manuscript and in `docs/DECODER_SENSITIVITY.md` follows
step 2: `POST_HOC_DEV`, +1.76 to +3.12 pp, no corrected test-side value. The
earlier `NOT_RUN` lines are kept as historical evidence that the missing data
were detected rather than silently replaced. They are not the current status.
