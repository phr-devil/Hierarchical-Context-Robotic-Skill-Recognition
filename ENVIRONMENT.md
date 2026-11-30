# Frozen compute environment

`requirements.txt` states the supported version ranges. `requirements-frozen.txt`
records the exact packages used for the H9 confirmation run. Neither file makes
a cross-machine bit-identical guarantee.

| Setting | Value recorded in `SPEC.md` / `H9_PREREG_REV1.md` |
|---|---|
| Python | 3.13 (local interpreter 3.13.14) |
| torch | 2.15.0+cpu, CPU wheel only |
| numpy | 2.5.4 |
| scipy | 1.18.1 |
| scikit-learn | 1.9.1 |
| h5py | 3.16.0 (local environment; not pinned by the pre-registration) |
| pytest | 9.2.0 (unit tests only) |
| `OMP_NUM_THREADS` | 2 |
| `MKL_NUM_THREADS` | 2 |
| `OPENBLAS_NUM_THREADS` | 2 |
| Torch threads | 2 |
| `PYTHONHASHSEED` | 0 |

Reproduce the thread and hash settings before running any training command:

```bash
export PYTHONHASHSEED=0
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export TORCH_THREADS=2
```

On Windows PowerShell, set the same variables with `$env:NAME = "value"`.

## What determinism means here

The confirmation run is deterministic **inside this environment**. The batch
loop draws from the global torch RNG, so a different torch build changes the
sampled order and therefore the trained encoder. BLAS implementations,
`lbfgs` convergence and CPU floating-point reduction details are further
sources of legitimate drift. A reader rerunning the full pipeline on another
machine should expect numbers close to, but not bit-identical with, the frozen
report. The unit tests and score-side recomputations in this repository do not
depend on torch's training RNG and are portable.

`scripts/00_check_env.py` prints the versions of the packages actually
installed on the reader's machine. Compare that output with the table above
before attributing a numerical difference to the algorithm.
