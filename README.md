# Kadane's algorithm for fast boxcar pulse detection

Code and recorded results for the paper *Kadane's algorithm for fast boxcar pulse detection*
(D. Gazith, P. Kumar, E. Assaf and B. Zackay).

A boxcar (rectangular-pulse) search scores every window of a data stream by `sum / sqrt(width)` and
keeps the best. The dense search over all widths costs `O(N W_max)`. Here a biased Kadane
maximum-subarray pass, `O(N)` per bias, proposes one window per bias, and the window is re-scored
with its true boxcar SNR. A calibrated bank of one or two biases recovers the detections of the
dense search at a fraction of the cost of the width banks in common use.

## Start here

`kadane_core/reference.py` is the algorithm in about 30 lines of plain Python, slow and commented.
The compiled kernels compute the same thing, and `tests/test_reference.py` checks that they do.

```python
import numpy as np
from kadane_core.reference import boxcar_search, kadane_search

rng = np.random.default_rng(0)
x = rng.standard_normal(4096)
x[1000:1016] += 2.5                            # a pulse of width 16 and SNR 10
print(kadane_search(x, biases=[0.79]))         # (snr, width, start), one O(N) pass
print(boxcar_search(x, max_width=128))         # the exhaustive search it replaces
```

## Layout

| Path | What it is |
|---|---|
| `kadane_core/` | The engine (NumPy / Numba): boxcar kernels, Kadane kernels, width banks, the Kadane gate, the exact threshold test. `from kadane_core import ...` |
| `kadane_rs/` | Rust ports of the stream-interleaved float32 kernels, called through `kadane_core.rust`. The paper's run times are theirs |
| `kadane_cuda/` | CUDA ports of the same kernels (work in progress, not used in the paper) |
| `01_context/` | The width banks of existing searches |
| `02_statistics/` | Calibration of the bias banks and recovery against the dense boxcar reference |
| `03_timing/` | Benchmarks and the recorded timing runs |
| `04_publication/` | The manuscript, its figure scripts and table printer |
| `tests/` | Correctness and reproducibility suite |
| `tools/` | Environment tooling behind `make env*` |

Each numbered area has `src/` (scripts) and `results/` (outputs), and imports only `kadane_core`.

## Setup

```bash
make env          # create ./.venv, install requirements.lock, editable-install kadane_core
make env-check    # doctor: interpreter, imports, drift against requirements.lock
make rust         # build the Rust kernels for this machine's CPU (needs cargo)
make test         # the test suite (Rust and CUDA tests skip when the library is not built)
```

`make env` needs a `python3` >= 3.10 on PATH (3.14 matches the lock, or set
`KADANE_PYTHON=/path/to/python`). `requirements.lock` is the exact environment the statistics were
produced with (Python 3.14.2, numpy 2.3.5, numba 0.63.1). Every `make` target runs through
`.venv/bin/python`, so nothing needs activating.

## Reproducing the paper

Everything statistical is regenerated from fixed seeds. Run times were measured on one core of an
AMD EPYC 9654, and the measurements are kept in `03_timing/results/`.

| Paper item | Produced by | Output |
|---|---|---|
| Calibration map, bias banks, bank table (recoveries) | `make figures` (`02_statistics/src/make_figures.py`, about 2 min) | `02_statistics/results/*.csv`, `fig1_calibration.pdf` |
| Recovery per width, literature boxcar comparators | `02_statistics/src/statistics_comparators.py` (needs `make rust`) | `02_statistics/results/comparators/recovery_*.csv` |
| Threshold sensitivity of the comparators (appendix) | `02_statistics/src/statistics_sensitivity_comparators.py` | `02_statistics/results/comparators/sensitivity_summary.csv` |
| Noise flag rate of the Kadane gate | `02_statistics/src/statistics_gate_flag_rate.py` | `02_statistics/results/gate_flag_rate/` |
| Rust kernels return what the Numba kernels return on every trial | `02_statistics/src/statistics_rust.py`, `tests/test_rust*.py` | `02_statistics/results/rust_recovery/` |
| Run times of the bank table and the run-time figures | `03_timing/src/benchmark_comparators.py`, fitted by `plot_linear_fit.py` | `03_timing/results/walle_comparators_2026-12-16/` |
| Run time of the exact threshold test (appendix) | `03_timing/src/benchmark_rust.py --rust-only --threshold` | `03_timing/results/walle_threshold_f32_2026-12-14/` |
| Circular against linear cost (Numba) | `03_timing/src/benchmark_optimized.py` | `03_timing/results/sweep_optimized.csv` |
| Schematics, run-time figures | `make figures` (`04_publication/src/make_*.py`) | `04_publication/results/` |
| Table bodies | `python 04_publication/src/print_tables.py` | printed LaTeX |
| The manuscript | `make paper` (after `make figures`) | `04_publication/results/main.pdf` |

`make figures` reads `02_statistics/results/comparators/` and the recorded timing fits, which are
tracked, so it runs without the Rust library and without repeating a benchmark. Each `results/`
folder has a README that describes its files.

## Conventions of the code

- **Boxcar SNR** is `sum / sqrt(width)` on unit-variance noise.
- **One-sided surrogate.** Every Kadane candidate is re-scored with its true SNR, so a Kadane search
  can fall short of the dense boxcar optimum but never exceed it. Recovery (false negatives) is the
  metric. A false positive above the threshold cannot be manufactured.
- **Biased Kadane** subtracts a bias, recovers the unbiased sum of the window it returns, and ranks
  candidates by `sum / sqrt(width)`.
- **NaN.** A NaN sample ends a Kadane run, as a sample of -inf does. No returned window contains it,
  and the search goes on after it. The Kadane kernels are compiled without the nnan / ninf fast-math
  flags for this reason. Cumulative-sum searches keep IEEE semantics.
- **Circular.** Functions with `circular` in the name wrap around the end of the stream. The others
  are linear.
- **Layouts.** The scalar kernels of `kadane_core.core` take one stream and are the test oracles.
  The kernels of `kadane_core.simd`, `kadane_rs` and `kadane_cuda` take a stream-interleaved block
  `(N, S)`, one stream per vector lane, and return per stream what the oracle returns.
- **Precision.** Inputs are `float32`. The timed kernels accumulate in `float32` and re-score the
  winning window in `float64`.

## Checks

```bash
make test         # pytest
make lint         # ruff
make typecheck    # mypy on the engine
```

## Licence

MIT, see [LICENSE](LICENSE).
