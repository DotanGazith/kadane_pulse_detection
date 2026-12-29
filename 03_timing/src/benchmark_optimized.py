#!/usr/bin/env python
"""Run-time sweep of the optimized kernels (``kadane_core.simd``) and of the scalar kernels before them.

Every cell times one kernel on one block of ``N_STREAMS`` streams of ``N`` samples, in nanoseconds
per stream-sample. The optimized kernels run on a stream-interleaved block (one stream per vector
lane): Kadane K = 1, 2, 3 and the decimated banks (f = 2, 3, 4), in float64 (exact) and float32
(the precision adopted by ``02_statistics/results/precision_check.csv``); the prefix-sum boxcar
banks (power-of-two <= 128, consecutive <= 32, dense <= 128) and the decimated power-of-two scan;
linear and circular. The scalar kernels of the previous sweep are timed row by row on a smaller
block ("before", N <= 2**18), and ``interleave_streams`` gives the cost of the layout.

Protocol (author rule, 2026-09-27): the process pins itself to a physical core whose two hardware
threads are idle, then makes ``REPEATS`` interleaved passes over all cells in shuffled order; in each
pass a cell records the median of repeated calls. A cell is kept if the middle four of its ten
values agree within ``TOLERANCE`` (max - min over their mean); failing cells are re-measured up to
``MAX_ATTEMPTS - 1`` more times. Every repeat is appended to ``../results/sweep_optimized.csv``,
so the rule can be re-applied; ``make_figures.py`` does that. On a machine without git (the Wall-E
scratch copy) pass the commit in ``KADANE_REPO_COMMIT`` and ``KADANE_TREE_DIRTY``.
"""

from __future__ import annotations

import argparse
import csv
import os
import platform
import random
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from statistics import median
from typing import Callable

import llvmlite
import numba
import numpy as np

import kadane_core as kc

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
CSV_PATH = HERE.parent / "results" / "sweep_optimized.csv"

N_GRID = [2**14, 2**16, 2**18, 2**20]
N_STREAMS = 64  # 32 in the 2026-09-27 run; 64 since (author choice: the fused f = 4 pass pays off there)
BEFORE_STREAMS = 4
BEFORE_N_MAX = 2**18
REPEATS = 10
TOLERANCE = 0.10
MAX_ATTEMPTS = 3
BUDGET_S = 0.03  # per measurement: reps = max(3, budget / first call)
SEED = 12345
K_BIASES = {k: np.geomspace(0.36, 1.6, k).astype(np.float32) for k in (1, 2, 3)}
DECIMATE_BIASES = (0.95, 0.66)  # the PSR bank's biases at f = 4 (02_statistics)
FACTORS = (2, 3, 4)
BANKS = {
    "power2": ("power2_max128", kc.generate_power2_width_trials(128)),
    "consecutive32": ("consecutive_max32", kc.generate_consecutive_width_trials(32)),
    "dense128": ("consecutive_max128", kc.generate_consecutive_width_trials(128)),
}

FIELDNAMES = [
    "timestamp", "repo_commit", "tree_dirty", "python", "numba", "llvmlite", "numpy", "hardware",
    "cpu_model", "cpu", "sibling", "idle_start", "idle_end", "load_start", "load_end",
    "attempt", "repeat", "family", "method", "kernel", "boundary", "precision", "layout",
    "n_streams", "n_bins", "passes", "reps", "ns",
]


# ----------------------------------------------------------------------------- machine state


def _cpu_model() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    if sys.platform == "darwin":  # platform.processor() says only "arm" on Apple silicon
        try:
            return subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
        except (OSError, subprocess.CalledProcessError):
            pass
    return platform.processor()


def _idle_fractions(seconds: float = 2.0) -> dict[int, float]:
    """Per hardware thread, the idle fraction over ``seconds`` (Linux ``/proc/stat``)."""

    def read() -> dict[int, tuple[int, int]]:
        out = {}
        for line in Path("/proc/stat").read_text().splitlines():
            parts = line.split()
            if parts[0].startswith("cpu") and parts[0] != "cpu":
                values = [int(v) for v in parts[1:]]
                out[int(parts[0][3:])] = (sum(values), values[3] + values[4])
        return out

    a = read()
    time.sleep(seconds)
    b = read()
    return {c: (b[c][1] - a[c][1]) / max(b[c][0] - a[c][0], 1) for c in a}


def _siblings(cpu: int) -> list[int]:
    text = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list").read_text().strip()
    out: list[int] = []
    for part in text.split(","):
        lo, _, hi = part.partition("-")
        out.extend(range(int(lo), int(hi or lo) + 1))
    return out


def pin_to_idle_core() -> tuple[int, int, float]:
    """Pin to a physical core whose hardware threads are both idle; returns (cpu, sibling, idle).

    Only CPUs in the current affinity mask are candidates, so ``taskset`` / ``numactl`` choose the region.
    """
    if not sys.platform.startswith("linux"):
        return -1, -1, float("nan")
    idle = _idle_fractions()
    allowed = os.sched_getaffinity(0)
    best = None
    for cpu in sorted(c for c in idle if c in allowed):
        sib = [s for s in _siblings(cpu) if s != cpu]
        both = min([idle[cpu]] + [idle.get(s, 0.0) for s in sib])
        if best is None or both > best[2]:
            best = (cpu, sib[0] if sib else -1, both)
    assert best is not None
    os.sched_setaffinity(0, {best[0]})
    return best


def _idle_of(cpus: tuple[int, int]) -> float:
    if not sys.platform.startswith("linux") or cpus[0] < 0:
        return float("nan")
    idle = _idle_fractions(1.0)
    return min(idle.get(c, 0.0) for c in cpus if c >= 0)


def _commit() -> tuple[str, str]:
    if "KADANE_REPO_COMMIT" in os.environ:
        return os.environ["KADANE_REPO_COMMIT"], os.environ.get("KADANE_TREE_DIRTY", "unknown")
    try:
        commit = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=REPO, text=True).strip()
        dirty = subprocess.check_output(["git", "status", "--porcelain"], cwd=REPO, text=True).strip()
        return commit, "true" if dirty else "false"
    except (OSError, subprocess.CalledProcessError):
        return "unknown", "unknown"


# ----------------------------------------------------------------------------- cells


def _cells(n: int, rng: np.random.Generator) -> list[tuple[dict[str, object], Callable[[], object]]]:
    """(row metadata, call) of every cell at stream length ``n``."""
    rows = np.ascontiguousarray(rng.standard_normal((N_STREAMS, n)).astype(np.float32))
    block = kc.interleave_streams(rows)
    block3 = block[: n - n % 3]  # the circular decimated search needs f | N
    out: list[tuple[dict[str, object], Callable[[], object]]] = []

    def add(family, method, kernel, boundary, precision, layout, passes, call, n_streams=N_STREAMS, n_bins=n):
        out.append((
            {"family": family, "method": method, "kernel": kernel, "boundary": boundary, "precision": precision,
             "layout": layout, "n_streams": n_streams, "n_bins": n_bins, "passes": passes},
            call,
        ))

    add("layout", "interleave", "interleave_streams", "-", "float32", "row->interleaved", 0,
        lambda: kc.interleave_streams(rows))
    bias, dbias = DECIMATE_BIASES
    for k, biases in K_BIASES.items():
        for precision, lin, circ in (
            ("float64", kc.kadane_bias_snr_interleaved, kc.kadane_bias_snr_circular_interleaved),
            ("float32", kc.kadane_bias_snr_interleaved_f32, kc.kadane_bias_snr_circular_interleaved_f32),
        ):
            add("kadane", f"K{k}", lin.__name__, "linear", precision, "interleaved", k, lambda f=lin, b=biases: f(block, b))
            add("kadane", f"K{k}", circ.__name__, "circular", precision, "interleaved", k, lambda f=circ, b=biases: f(block, b))
    for f in FACTORS:
        passes = round(1.0 + 1.0 / f, 4)
        for precision, lin, circ in (
            ("float64", kc.kadane_bias_snr_decimate_interleaved, kc.kadane_bias_snr_decimate_circular_interleaved),
            ("float32", kc.kadane_bias_snr_decimate_interleaved_f32, kc.kadane_bias_snr_decimate_circular_interleaved_f32),
        ):
            add("kadane", f"K1_decimate{f}", lin.__name__, "linear", precision, "interleaved", passes,
                lambda fn=lin, f=f: fn(block, bias, dbias, f))
            circ_block = block3 if f == 3 else block
            add("kadane", f"K1_decimate{f}", circ.__name__, "circular", precision, "interleaved", passes,
                lambda fn=circ, f=f, b=circ_block: fn(b, bias, dbias, f), n_bins=circ_block.shape[0])
    for method, (_, widths) in BANKS.items():
        w = np.ascontiguousarray(widths, dtype=np.int64)
        add("boxcar", method, "single_pulse_snr_prefix_interleaved", "linear", "float32", "interleaved", len(w),
            lambda w=w: kc.single_pulse_snr_prefix_interleaved(block, w))
        add("boxcar", method, "boxcar_snr_prefix_interleaved", "circular", "float32", "interleaved", len(w),
            lambda w=w: kc.boxcar_snr_prefix_interleaved(block, w))
    add("boxcar", "decimated_power2", "single_pulse_snr_decimate_interleaved", "linear", "float32", "interleaved", 2,
        lambda: kc.single_pulse_snr_decimate_interleaved(block, 128))

    if n <= BEFORE_N_MAX:  # the scalar kernels of the previous sweep, row by row
        few = [np.ascontiguousarray(r) for r in rows[:BEFORE_STREAMS]]
        for k, biases in K_BIASES.items():
            add("kadane", f"K{k}", "kadane_bias_snr", "linear", "float64", "row", k,
                lambda b=biases: [kc.kadane_bias_snr(r, b) for r in few], n_streams=BEFORE_STREAMS)
            add("kadane", f"K{k}", "kadane_bias_snr_circular", "circular", "float64", "row", k,
                lambda b=biases: [kc.kadane_bias_snr_circular(r, b) for r in few], n_streams=BEFORE_STREAMS)
        for f in FACTORS:
            passes = round(1.0 + 1.0 / f, 4)
            add("kadane", f"K1_decimate{f}", "kadane_bias_snr_decimate", "linear", "float64", "row", passes,
                lambda f=f: [kc.kadane_bias_snr_decimate(r, bias, dbias, f) for r in few], n_streams=BEFORE_STREAMS)
            few_c = [r[: n - n % f] for r in few]
            add("kadane", f"K1_decimate{f}", "kadane_bias_snr_decimate_circular", "circular", "float64", "row", passes,
                lambda f=f, rs=few_c: [kc.kadane_bias_snr_decimate_circular(r, bias, dbias, f) for r in rs],
                n_streams=BEFORE_STREAMS, n_bins=n - n % f)
        for method, (_, widths) in BANKS.items():
            w = np.ascontiguousarray(widths, dtype=np.int64)
            add("boxcar", method, "single_pulse_snr_prefix", "linear", "float32", "row", len(w),
                lambda w=w: [kc.single_pulse_snr_prefix(r, w) for r in few], n_streams=BEFORE_STREAMS)
            add("boxcar", method, "boxcar_snr_prefix", "circular", "float32", "row", len(w),
                lambda w=w: [kc.boxcar_snr_prefix(r, w) for r in few], n_streams=BEFORE_STREAMS)
        add("boxcar", "decimated_power2", "single_pulse_snr_decimate", "linear", "float32", "row", 2,
            lambda: [kc.single_pulse_snr_decimate(r, 128) for r in few], n_streams=BEFORE_STREAMS)
    return out


# ----------------------------------------------------------------------------- protocol


def _measure(call: Callable[[], object], reps: int) -> float:
    times = []
    for _ in range(reps):
        start = time.perf_counter()
        call()
        times.append(time.perf_counter() - start)
    return median(times)


def accepted(values: list[float], tolerance: float = TOLERANCE) -> tuple[bool, float, float]:
    """The author's rule: the middle four of ten values (in general, all but the lowest and highest
    three) agree within ``tolerance``. Returns (kept, mean of the middle, spread)."""
    ordered = sorted(values)
    drop = max(0, (len(ordered) - 4) // 2)
    middle = ordered[drop : len(ordered) - drop] if len(ordered) > 4 else ordered
    mean = float(np.mean(middle))
    spread = (max(middle) - min(middle)) / mean if mean > 0 else float("inf")
    return spread <= tolerance, mean, spread


def run(n_grid: list[int], repeats: int, csv_path: Path, quick: bool) -> None:
    cpu, sibling, idle_start = pin_to_idle_core()
    commit, dirty = _commit()
    common = {
        "timestamp": datetime.now(UTC).isoformat(timespec="seconds").replace("+00:00", "Z"),
        "repo_commit": commit,
        "tree_dirty": dirty,
        "python": platform.python_version(),
        "numba": numba.__version__,
        "llvmlite": llvmlite.__version__,
        "numpy": np.__version__,
        "hardware": f"{platform.platform()} {platform.machine()}",
        "cpu_model": _cpu_model(),
        "cpu": cpu,
        "sibling": sibling,
        "idle_start": f"{idle_start:.3f}",
        "load_start": f"{os.getloadavg()[0]:.1f}",
    }
    print(f"pinned to cpu {cpu} (sibling {sibling}, idle {idle_start:.3f}), load {common['load_start']}", flush=True)
    rng = np.random.default_rng(SEED)
    cells = []
    for n in n_grid:
        cells.extend(_cells(n, rng))
    reps = []
    for meta, call in cells:  # compile, warm up, size the repetitions
        call()
        start = time.perf_counter()
        call()
        reps.append(max(1 if quick else 3, int(np.ceil(BUDGET_S / max(time.perf_counter() - start, 1e-9)))))
    rows: list[dict[str, object]] = []
    pending = list(range(len(cells)))
    for attempt in range(1, MAX_ATTEMPTS + 1):
        values: dict[int, list[float]] = {i: [] for i in pending}
        for repeat in range(repeats):
            order = pending[:]
            random.Random(1000 * attempt + repeat).shuffle(order)
            for i in order:
                meta, call = cells[i]
                ns = _measure(call, reps[i]) / (int(meta["n_streams"]) * int(meta["n_bins"])) * 1e9
                values[i].append(ns)
                rows.append({**common, **meta, "attempt": attempt, "repeat": repeat, "reps": reps[i], "ns": f"{ns:.5g}"})
            print(f"attempt {attempt}, repeat {repeat + 1}/{repeats} done", flush=True)
        failing = [i for i in pending if not accepted(values[i])[0]]
        print(f"attempt {attempt}: {len(pending) - len(failing)} of {len(pending)} cells kept", flush=True)
        pending = failing
        if not pending:
            break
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
    print(f"appended {len(rows)} rows to {csv_path}; cells still failing: {len(pending)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--csv", type=Path, default=CSV_PATH)
    parser.add_argument("--repeats", type=int, default=REPEATS)
    parser.add_argument("--n", type=int, nargs="*", default=N_GRID, help="stream lengths (default: the paper grid)")
    parser.add_argument("--quick", action="store_true", help="one call per measurement (smoke test)")
    args = parser.parse_args()
    run(args.n, args.repeats, args.csv, args.quick)
