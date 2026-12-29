#!/usr/bin/env python
"""Time the Rust kernels (``kadane_rs/``) against the Numba ones, and the Kadane bound gate, for a linear fit.

Protocol and CSV schema of ``benchmark_linear_fit.py`` (pinned to an idle physical core, ``REPEATS``
shuffled passes over every (kernel, N) cell, one median per cell and pass), on the same 64-stream
float32 blocks. In one run:

* the Numba kernels of the paper's bank table (Kadane K = 1, K = 2, decimated Kadane f = 4, power-of-two
  boxcar and its decimated scan) and riptide's geometric bank (ratio 1.5), as the same-run reference;
* their Rust ports (methods ``*_rs``: the same results, ``tests/test_rust.py``);
* the Kadane bound gate in Rust (``gate_rs``): a value-only Kadane pass at ``gate_bias(8, 128)`` and the
  exact dense rescan where its running sum reaches the cut; on these noise blocks it fires on about 4e-5
  of the samples;
* with ``--threshold``, the exact threshold test of the manuscript's appendix (``kadane_core.capped``) in Rust at
  W = 128 and 1024, in float64 (``threshold{W}_rs``) and in float32 (``threshold{W}_f32_rs``,
  ``kadane_rs/src/exact_f32.rs``), and the dense bank of widths 1..128 (``dense128_rs``).

The biases are the FRB banks of the 2026-10-04 statistics run (``02_statistics/results``:
``bias_bucket_selection.csv``, ``decimated_bank_selection.csv``), for both implementations. The rows go
to their own CSV (default ``../results/rust_linear_fit_sweep.csv``); ``plot_linear_fit.py --csv`` fits
them. Build the library on the machine that runs this (``make rust``); on the Wall-E scratch copy pass
``KADANE_REPO_COMMIT`` and ``KADANE_TREE_DIRTY``.
"""

from __future__ import annotations

import argparse
import subprocess
from pathlib import Path
from typing import Callable

import numpy as np

import kadane_core as kc
from benchmark_linear_fit import N_GRID, REPEATS, run
from kadane_core import rust
from kadane_core.core import gate_bias

HERE = Path(__file__).resolve().parent
CSV_PATH = HERE.parent / "results" / "rust_linear_fit_sweep.csv"

K1_BIAS = np.asarray([0.7894656], dtype=np.float32)
K2_BIASES = np.asarray([1.9264452, 0.6882237], dtype=np.float32)
DECIMATE = (1.9264452, 1.2762797, 4)  # stream bias, decimated-stream bias, factor
POWER2 = np.ascontiguousarray(kc.generate_power2_width_trials(128), dtype=np.int64)
GEOMETRIC = np.ascontiguousarray(kc.generate_geometric_width_trials(128, 1.5), dtype=np.int64)
THRESHOLD = 8.0  # FRB: eta - delta
GATE_BIAS = np.float32(gate_bias(THRESHOLD, 128))

Kernel = tuple[str, str, float, Callable[[np.ndarray], object]]
NUMBA: list[Kernel] = [
    ("Kadane K=1", "K1", 1.0, lambda b: kc.kadane_bias_snr_interleaved_f32(b, K1_BIAS)),
    ("Kadane K=2", "K2", 2.0, lambda b: kc.kadane_bias_snr_interleaved_f32(b, K2_BIASES)),
    ("Decimated Kadane f=4", "K1_decimate4", 1.25, lambda b: kc.kadane_bias_snr_decimate_interleaved_f32(b, *DECIMATE)),
    ("Power-of-two boxcar", "power2", float(len(POWER2)), lambda b: kc.single_pulse_snr_prefix_interleaved(b, POWER2)),
    ("Power-of-two boxcar, decimated", "decimated_power2", 2.0, lambda b: kc.single_pulse_snr_decimate_interleaved(b, 128)),
    ("Geometric boxcar, ratio 1.5", "geometric1p5", float(len(GEOMETRIC)),
     lambda b: kc.single_pulse_snr_prefix_interleaved(b, GEOMETRIC)),
]
RUST: list[Kernel] = [
    ("Kadane K=1, Rust", "K1_rs", 1.0, lambda b: rust.kadane_bias_snr_interleaved_f32(b, K1_BIAS)),
    ("Kadane K=2, Rust", "K2_rs", 2.0, lambda b: rust.kadane_bias_snr_interleaved_f32(b, K2_BIASES)),
    ("Decimated Kadane f=4, Rust", "K1_decimate4_rs", 1.25,
     lambda b: rust.kadane_bias_snr_decimate_interleaved_f32(b, *DECIMATE)),
    ("Power-of-two boxcar, Rust", "power2_rs", float(len(POWER2)),
     lambda b: rust.single_pulse_snr_prefix_interleaved(b, POWER2)),
    ("Power-of-two boxcar, decimated, Rust", "decimated_power2_rs", 2.0,
     lambda b: rust.single_pulse_snr_decimate_interleaved(b, 128)),
    ("Geometric boxcar, ratio 1.5, Rust", "geometric1p5_rs", float(len(GEOMETRIC)),
     lambda b: rust.single_pulse_snr_prefix_interleaved(b, GEOMETRIC)),
    ("Kadane bound gate, Rust", "gate_rs", 1.0, lambda b: rust.kadane_gate_interleaved_f32(b, GATE_BIAS, THRESHOLD, 128)),
]

def _threshold(w: int) -> list[Kernel]:
    return [
        (f"Threshold scan, W={w}, Rust", f"threshold{w}_rs", 1.0,
         lambda b: rust.threshold_scan_capped_interleaved(b, THRESHOLD, w)),
        (f"Threshold scan, W={w}, Rust, float32", f"threshold{w}_f32_rs", 1.0,
         lambda b: rust.threshold_scan_capped_interleaved_f32(b, THRESHOLD, w)),
    ]


DENSE128 = np.arange(1, 129, dtype=np.int64)
THRESHOLD_SCANS: list[Kernel] = [
    ("Dense boxcar 1..128, Rust", "dense128_rs", 128.0, lambda b: rust.single_pulse_snr_prefix_interleaved(b, DENSE128)),
    *_threshold(128),
    *_threshold(1024),
]


def rustc_version() -> str:
    try:
        return subprocess.check_output(["rustc", "--version"], text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        cargo_rustc = Path.home() / ".cargo" / "bin" / "rustc"
        try:
            return subprocess.check_output([str(cargo_rustc), "--version"], text=True).strip()
        except (OSError, subprocess.CalledProcessError):
            return "unknown"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--csv", type=Path, default=CSV_PATH)
    parser.add_argument("--repeats", type=int, default=REPEATS)
    parser.add_argument("--n", type=int, nargs="*", default=N_GRID)
    parser.add_argument("--quick", action="store_true", help="one call per measurement (smoke test)")
    parser.add_argument("--rust-only", action="store_true", help="leave out the Numba reference kernels")
    parser.add_argument("--threshold", action="store_true",
                        help="add the Rust threshold scans, float64 and float32, at W = 128 and 1024, and dense 1..128")
    args = parser.parse_args()
    print(f"library {rust.library_path()}, {rustc_version()}", flush=True)
    extra = THRESHOLD_SCANS if args.threshold else []
    run(args.n, args.repeats, args.csv, args.quick, ([] if args.rust_only else NUMBA) + RUST + extra)
