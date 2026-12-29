#!/usr/bin/env python
"""Time the five banks of the manuscript's bank table against stream length, for a linear fit.

Author request (2026-09-30): the time per stream-sample of Table 2 and Fig. 3 comes from a linear fit
``T(N) = a + b N`` of the time of one search of a block, so the slope ``b`` is the cost per sample and
the intercept ``a`` the fixed cost of a call, instead of a value at one ``N`` or a median over four.
Only the linear, stream-interleaved float32 kernels of the paper's banks are timed, with the FRB
biases of ``02_statistics/results`` (``bias_bucket_selection.csv``, ``decimated_bank_selection.csv``):

* Kadane K = 1 (0.7824), K = 2 (1.7348, 0.6672), decimated Kadane f = 4 (1.7348 on the stream, 0.9935
  on the stream decimated by 4);
* the power-of-two boxcar (widths 1, 2, ..., 128) and its decimated variant (the halving scan to 128).

Protocol as ``benchmark_optimized.py``: the process pins itself to a physical core whose two hardware
threads are idle, then makes ``REPEATS`` passes over all (kernel, N) cells in shuffled order; in each
pass a cell records the median of repeated calls. Every value is appended to
``../results/linear_fit_sweep.csv``; ``plot_linear_fit.py`` fits and draws them. On the Wall-E scratch
copy (no git) pass the commit in ``KADANE_REPO_COMMIT`` and ``KADANE_TREE_DIRTY``.

Opt-in: ``--geometric`` adds the riptide-style geometric boxcar bank (ratio 1.5: widths 1, 2, 3, 4, 6, ..., 94)
and ``--circular`` the circular K = 1, K = 2 and power-of-two kernels (and the circular geometric bank with
both flags).
"""

from __future__ import annotations

import argparse
import csv
import os
import platform
import random
import time
from datetime import UTC, datetime
from pathlib import Path
from statistics import median
from typing import Callable

import llvmlite
import numba
import numpy as np

import kadane_core as kc
from benchmark_optimized import _commit, _cpu_model, _idle_of, pin_to_idle_core

HERE = Path(__file__).resolve().parent
CSV_PATH = HERE.parent / "results" / "linear_fit_sweep.csv"

# 2**12 .. 2**20 in steps of about sqrt(2): from L2-resident blocks (64 streams x 4 bytes x N) to DRAM
N_GRID = [int(m * 2**e) for e in range(12, 21) for m in (1, 1.5)][:-1]
N_STREAMS = 64
REPEATS = 15
BUDGET_S = 0.05  # per measurement: reps = max(3, budget / first call)
SEED = 20260930

K1_BIAS = np.asarray([0.7824167], dtype=np.float32)
K2_BIASES = np.asarray([1.7347572, 0.6672337], dtype=np.float32)
DECIMATE = (1.7347572, 0.9935238, 4)  # stream bias, decimated-stream bias, factor
POWER2 = np.ascontiguousarray(kc.generate_power2_width_trials(128), dtype=np.int64)
GEOMETRIC = np.ascontiguousarray(kc.generate_geometric_width_trials(128, 1.5), dtype=np.int64)  # 1, 2, 3, 4, 6, ..., 94

# (label, method key of timing_table.csv / tab:banks, passes, call on a block)
KERNELS: list[tuple[str, str, float, Callable[[np.ndarray], object]]] = [
    ("Kadane K=1", "K1", 1.0, lambda b: kc.kadane_bias_snr_interleaved_f32(b, K1_BIAS)),
    ("Kadane K=2", "K2", 2.0, lambda b: kc.kadane_bias_snr_interleaved_f32(b, K2_BIASES)),
    ("Decimated Kadane f=4", "K1_decimate4", 1.25, lambda b: kc.kadane_bias_snr_decimate_interleaved_f32(b, *DECIMATE)),
    ("Power-of-two boxcar", "power2", float(len(POWER2)), lambda b: kc.single_pulse_snr_prefix_interleaved(b, POWER2)),
    ("Power-of-two boxcar, decimated", "decimated_power2", 2.0, lambda b: kc.single_pulse_snr_decimate_interleaved(b, 128)),
]
# opt-in cells (--geometric, --circular; 2026-10-10); the default run is the paper's five kernels above, unchanged
GEOMETRIC_KERNELS: list[tuple[str, str, float, Callable[[np.ndarray], object]]] = [
    ("Geometric boxcar, ratio 1.5", "geometric1p5", float(len(GEOMETRIC)),
     lambda b: kc.single_pulse_snr_prefix_interleaved(b, GEOMETRIC)),
]
CIRCULAR_KERNELS: list[tuple[str, str, float, Callable[[np.ndarray], object]]] = [
    ("Kadane K=1, circular", "K1_circular", 1.0, lambda b: kc.kadane_bias_snr_circular_interleaved_f32(b, K1_BIAS)),
    ("Kadane K=2, circular", "K2_circular", 2.0, lambda b: kc.kadane_bias_snr_circular_interleaved_f32(b, K2_BIASES)),
    ("Power-of-two boxcar, circular", "power2_circular", float(len(POWER2)),
     lambda b: kc.boxcar_snr_prefix_interleaved(b, POWER2)),
    ("Geometric boxcar, ratio 1.5, circular", "geometric1p5_circular", float(len(GEOMETRIC)),
     lambda b: kc.boxcar_snr_prefix_interleaved(b, GEOMETRIC)),
]

FIELDNAMES = [
    "timestamp", "repo_commit", "tree_dirty", "python", "numba", "llvmlite", "numpy", "hardware", "cpu_model",
    "cpu", "sibling", "idle_start", "idle_end", "load_start", "load_end", "repeat", "method", "label",
    "passes", "n_streams", "n_bins", "reps", "seconds_per_call", "ns_per_stream_sample",
]


def _measure(call: Callable[[], object], reps: int) -> float:
    times = []
    for _ in range(reps):
        start = time.perf_counter()
        call()
        times.append(time.perf_counter() - start)
    return median(times)


def run(
    n_grid: list[int],
    repeats: int,
    csv_path: Path,
    quick: bool,
    kernels: list[tuple[str, str, float, Callable[[np.ndarray], object]]] = KERNELS,
) -> None:
    cpu, sibling, idle_start = pin_to_idle_core()
    commit, dirty = _commit()
    common = {
        "timestamp": datetime.now(UTC).isoformat(timespec="seconds").replace("+00:00", "Z"),
        "repo_commit": commit, "tree_dirty": dirty, "python": platform.python_version(),
        "numba": numba.__version__, "llvmlite": llvmlite.__version__, "numpy": np.__version__,
        "hardware": f"{platform.platform()} {platform.machine()}", "cpu_model": _cpu_model(),
        "cpu": cpu, "sibling": sibling, "idle_start": f"{idle_start:.3f}", "load_start": f"{os.getloadavg()[0]:.1f}",
    }
    print(f"pinned to cpu {cpu} (sibling {sibling}, idle {idle_start:.3f}), load {common['load_start']}", flush=True)
    rng = np.random.default_rng(SEED)
    blocks = {n: kc.interleave_streams(np.ascontiguousarray(rng.standard_normal((N_STREAMS, n)).astype(np.float32)))
              for n in n_grid}
    cells = [(k, n) for k in range(len(kernels)) for n in n_grid]
    reps = {}
    for k, n in cells:  # compile, warm up, size the repetitions
        call = kernels[k][3]
        call(blocks[n])
        start = time.perf_counter()
        call(blocks[n])
        reps[(k, n)] = max(1 if quick else 3, int(np.ceil(BUDGET_S / max(time.perf_counter() - start, 1e-9))))
    rows = []
    for repeat in range(repeats):
        order = cells[:]
        random.Random(repeat).shuffle(order)
        for k, n in order:
            label, method, passes, call = kernels[k]
            seconds = _measure(lambda: call(blocks[n]), reps[(k, n)])
            rows.append({**common, "repeat": repeat, "method": method, "label": label, "passes": passes,
                         "n_streams": N_STREAMS, "n_bins": n, "reps": reps[(k, n)], "seconds_per_call": f"{seconds:.6g}",
                         "ns_per_stream_sample": f"{seconds / (N_STREAMS * n) * 1e9:.5g}"})
        print(f"repeat {repeat + 1}/{repeats} done, load {os.getloadavg()[0]:.1f}", flush=True)
    idle_end = _idle_of((cpu, sibling))
    for r in rows:
        r["idle_end"] = f"{idle_end:.3f}"
        r["load_end"] = f"{os.getloadavg()[0]:.1f}"
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    exists = csv_path.exists()
    with csv_path.open("a", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDNAMES)
        if not exists:
            writer.writeheader()
        writer.writerows(rows)
    print(f"appended {len(rows)} rows to {csv_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--csv", type=Path, default=CSV_PATH)
    parser.add_argument("--repeats", type=int, default=REPEATS)
    parser.add_argument("--n", type=int, nargs="*", default=N_GRID)
    parser.add_argument("--quick", action="store_true", help="one call per measurement (smoke test)")
    parser.add_argument("--geometric", action="store_true", help="also time the geometric (ratio 1.5) boxcar bank")
    parser.add_argument(
        "--circular", action="store_true", help="also time circular K=1, K=2, power-of-two (and, with --geometric, geometric)"
    )
    args = parser.parse_args()
    extra = (GEOMETRIC_KERNELS if args.geometric else []) + (
        [k for k in CIRCULAR_KERNELS if args.geometric or "geometric" not in k[1]] if args.circular else []
    )
    if extra and args.csv.resolve() == CSV_PATH.resolve():
        parser.error("extra kernels go to their own --csv: linear_fit_sweep.csv is the paper's Wall-E record")
    run(args.n, args.repeats, args.csv, args.quick, KERNELS + extra)
