#!/usr/bin/env python
"""Time all paper Kadane kernels and surveyed FRB boxcar comparators in one shuffled pass.

Uses the exact linear-fit benchmark protocol of :mod:`benchmark_linear_fit` (64-stream interleaved
``float32`` Gaussian noise blocks, ``SEED = 20260930``, idle physical core pinning on Linux,
shuffled ``(kernel, N)`` passes with per-cell median over budget-sized repetitions) so every
kernel is measured under identical clock speed, cache state, and compiler build.

Timed Rust kernels (``*_rs``):
* Paper Kadane banks (FRB ``N = 4096`` biases from ``02_statistics/results/``):
  ``K1_rs``, ``K2_rs``, ``K1_decimate4_rs``, ``gate_rs``;
* Every comparator in :data:`kadane_core.banks.COMPARATORS`:
  ``sigproc_seek_rs``, ``igrid_ig1_rs``, ``astroaccelerate_boxdit_rs``, ``power2_rs``,
  ``geometric1p5_rs``, ``geometric1p5_cap128_rs``, ``presto128_rs``, ``dense128_rs``,
  ``decimated_power2_rs``.

Modes:
* Default (Wall-E publication sweep): full 17-point ``N_GRID`` (``4096..1048576``), ``REPEATS = 15``.
* ``--prototype`` (local Mac prototype): 6-point L3 grid (``4096..98304``), ``REPEATS = 5``,
  default output ``tmp_files/comparators/m4pro_comparator_sweep.csv``.
* ``--direct-chunks``: direct-N summary table at production chunks ``N = 4096, 8192, 16384``
  (median + 95% bootstrap CI + fit slope/intercept/residuals; supports ``--from-csv`` to extract
  directly from an existing sweep CSV without re-timing).
* ``--rotating-llc``: out-of-LLC streaming benchmark walking a rotating ring of distinct ``(N, 64)``
  buffers totaling ``>= 96 MiB`` (``> 2x`` Zen 4 32 MiB CCD L3) at ``N = 4096, 8192, 16384``.
* ``--layout-check``: stream-width sensitivity check at ``S = 1, 32, 64`` for ``N = 4096, 65536``.
* ``--all-cores [P]``: multi-process throughput check pinned across ``P`` distinct physical cores
  (``0`` = auto-detect all physical cores) at ``N = 65536`` (L3) and ``N = 524288`` (DRAM).
"""

from __future__ import annotations

import argparse
import csv
import math
import multiprocessing as mp
import os
import random
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from statistics import median

import numpy as np
from benchmark_linear_fit import BUDGET_S, N_GRID, N_STREAMS, REPEATS, SEED, run
from benchmark_optimized import _cpu_model, pin_to_idle_core
from benchmark_rust import (
    DECIMATE,
    GATE_BIAS,
    K1_BIAS,
    K2_BIASES,
    THRESHOLD,
    rustc_version,
)
from plot_linear_fit import fit as linear_fit

import kadane_core as kc
from kadane_core import banks, rust

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
STATS_RESULTS = REPO / "02_statistics" / "results"
DEFAULT_CSV = HERE.parent / "results" / "comparator_linear_fit_sweep.csv"
PROTOTYPE_CSV = REPO / "tmp_files" / "comparators" / "m4pro_comparator_sweep.csv"
PROTOTYPE_N_GRID = [4096, 8192, 16384, 32768, 65536, 98304]
PROTOTYPE_REPEATS = 5
DIRECT_N_GRID = [4096, 8192, 16384]
LAYOUT_N_GRID = [4096, 65536]
LAYOUT_S_GRID = [1, 32, 64]
ALL_CORES_N_GRID = [65536, 524288]

Kernel = tuple[str, str, float, Callable[[np.ndarray], object]]


def _verify_frb_biases() -> None:
    """Assert that the hardcoded N=4096 FRB biases match 02_statistics/results when present."""
    bucket_csv = STATS_RESULTS / "bias_bucket_selection.csv"
    dec_csv = STATS_RESULTS / "decimated_bank_selection.csv"
    if not (bucket_csv.exists() and dec_csv.exists()):
        return
    with bucket_csv.open(newline="") as fh:
        rows = [r for r in csv.DictReader(fh) if r["scenario"] == "FRB"]
    k1 = [float(r["selected_bias"]) for r in rows if int(r["k"]) == 1]
    k2 = [float(r["selected_bias"]) for r in rows if int(r["k"]) == 2]
    assert len(k1) == 1 and math.isclose(k1[0], float(K1_BIAS[0]), rel_tol=0.0, abs_tol=1e-6)
    assert len(k2) == 2 and all(
        math.isclose(a, float(b), rel_tol=0.0, abs_tol=1e-6) for a, b in zip(k2, K2_BIASES, strict=True)
    )
    with dec_csv.open(newline="") as fh:
        dec = {
            r["stream"]: float(r["selected_bias"])
            for r in csv.DictReader(fh)
            if r["scenario"] == "FRB" and r["width_max"] == "128" and r["decimation_factor"] == "4"
        }
    assert math.isclose(dec["stream"], DECIMATE[0], rel_tol=0.0, abs_tol=1e-6)
    assert math.isclose(dec["decimated"], DECIMATE[1], rel_tol=0.0, abs_tol=1e-6)


def _comparator_callable(spec: banks.BoxcarComparatorSpec) -> Callable[[np.ndarray], object]:
    """Bind a zero-allocation-per-call Rust closure for a comparator spec."""
    if spec.kind == "prefix":
        if spec.widths is None:
            raise ValueError(f"{spec.key}: prefix comparator missing widths")
        widths = np.ascontiguousarray(spec.widths, dtype=np.int64)
        return lambda b, w=widths: rust.single_pulse_snr_prefix_interleaved(b, w)
    if spec.kind == "decimate":
        if spec.max_width is None:
            raise ValueError(f"{spec.key}: decimate comparator missing max_width")
        max_w = int(spec.max_width)
        return lambda b, mw=max_w: rust.single_pulse_snr_decimate_interleaved(b, mw)
    if spec.kind == "decimate_halfshift":
        if spec.max_width is None:
            raise ValueError(f"{spec.key}: decimate_halfshift comparator missing max_width")
        max_w = int(spec.max_width)
        return lambda b, mw=max_w: rust.single_pulse_snr_decimate_halfshift_interleaved(b, mw)
    if spec.kind == "decimated_multitap":
        if spec.stages is None:
            raise ValueError(f"{spec.key}: decimated_multitap comparator missing stages")
        stages = spec.stages
        return lambda b, st=stages: rust.single_pulse_snr_decimated_multitap_interleaved(b, st)
    return lambda b, s=spec: banks.run_comparator_rust(s, b)


def build_kernels() -> list[Kernel]:
    """Build the unified list of Rust Kadane + comparator kernels."""
    kernels: list[Kernel] = [
        ("Kadane K=1, Rust", "K1_rs", 1.0, lambda b: rust.kadane_bias_snr_interleaved_f32(b, K1_BIAS)),
        ("Kadane K=2, Rust", "K2_rs", 2.0, lambda b: rust.kadane_bias_snr_interleaved_f32(b, K2_BIASES)),
        (
            "Decimated Kadane f=4, Rust",
            "K1_decimate4_rs",
            1.25,
            lambda b: rust.kadane_bias_snr_decimate_interleaved_f32(b, *DECIMATE),
        ),
        (
            "Kadane bound gate, Rust",
            "gate_rs",
            1.0,
            lambda b: rust.kadane_gate_interleaved_f32(b, GATE_BIAS, THRESHOLD, 128),
        ),
    ]
    for spec in banks.COMPARATORS.values():
        method = f"{spec.timing_key}_rs"
        label = f"{spec.label}, Rust"
        passes = round(float(spec.equiv_passes()), 4)
        kernels.append((label, method, passes, _comparator_callable(spec)))
    return kernels


def _boot_median_ci(values: np.ndarray, n_boot: int = 1000, seed: int = 20261206) -> tuple[float, float, float]:
    """Return (median, ci95_lo, ci95_hi) for a 1-D array of repeat measurements."""
    med = float(np.median(values))
    if len(values) < 2:
        return med, med, med
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(values), size=(n_boot, len(values)))
    meds = np.median(values[idx], axis=1)
    lo, hi = np.quantile(meds, [0.025, 0.975])
    return med, float(lo), float(hi)


def _write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run_direct_chunks(
    kernels: list[Kernel],
    n_grid: list[int],
    repeats: int,
    csv_path: Path,
    from_csv: Path | None,
    quick: bool,
) -> None:
    """Emit direct-N table at production chunks (N=4096, 8192, 16384) with 95% CIs + fit stats."""
    stamp = datetime.now(UTC).isoformat(timespec="seconds").replace("+00:00", "Z")
    cpu = _cpu_model()
    by_method_n: dict[tuple[str, int], list[float]] = {}
    labels: dict[str, str] = {}
    method_order: list[str] = []
    fit_rows_by_method: dict[str, dict[int, list[float]]] = {}

    if from_csv is not None:
        with from_csv.open(newline="") as fh:
            raw = list(csv.DictReader(fh))
        latest = max(r["timestamp"] for r in raw)
        raw = [r for r in raw if r["timestamp"] == latest]
        stamp = latest
        cpu = raw[0]["cpu_model"]
        for r in raw:
            m = r["method"]
            if m not in labels:
                labels[m] = r["label"]
                method_order.append(m)
            nb = int(r["n_bins"])
            ns_per_s = int(r["n_streams"])
            sec_per_stream = float(r["seconds_per_call"]) / ns_per_s
            fit_rows_by_method.setdefault(m, {}).setdefault(nb, []).append(sec_per_stream)
            if nb in n_grid:
                by_method_n.setdefault((m, nb), []).append(float(r["ns_per_stream_sample"]))
    else:
        pin_to_idle_core()
        rng = np.random.default_rng(SEED)
        blocks = {
            n: kc.interleave_streams(np.ascontiguousarray(rng.standard_normal((N_STREAMS, n)).astype(np.float32)))
            for n in n_grid
        }
        cells = [(k, n) for k in range(len(kernels)) for n in n_grid]
        reps = {}
        for k, n in cells:
            call = kernels[k][3]
            call(blocks[n])
            t0 = time.perf_counter()
            call(blocks[n])
            dt = max(time.perf_counter() - t0, 1e-9)
            reps[(k, n)] = 1 if quick else max(3, int(np.ceil(BUDGET_S / dt)))
        for label, method, _, _ in kernels:
            labels[method] = label
            method_order.append(method)
        for rep in range(repeats):
            order = cells[:]
            random.Random(rep).shuffle(order)
            for k, n in order:
                _, method, _, call = kernels[k]
                ts = []
                for _ in range(reps[(k, n)]):
                    s0 = time.perf_counter()
                    call(blocks[n])
                    ts.append(time.perf_counter() - s0)
                sec = median(ts)
                by_method_n.setdefault((method, n), []).append(sec / (N_STREAMS * n) * 1e9)
                fit_rows_by_method.setdefault(method, {}).setdefault(n, []).append(sec / N_STREAMS)

    # Fit T(N) = a + b N over the L3 range (<= 98304) when available, else over n_grid.
    out_rows: list[dict[str, object]] = []
    for method in method_order:
        per_n_map = fit_rows_by_method[method]
        ns_fit = np.asarray(sorted(n for n in per_n_map if n <= 98304), dtype=np.float64)
        if len(ns_fit) < 2:
            ns_fit = np.asarray(sorted(per_n_map), dtype=np.float64)
        t_med = np.asarray([np.median(per_n_map[int(n)]) for n in ns_fit], dtype=np.float64)
        err = np.asarray(
            [(np.percentile(per_n_map[int(n)], 75) - np.percentile(per_n_map[int(n)], 25)) / 2.0 for n in ns_fit],
            dtype=np.float64,
        )
        f = linear_fit(ns_fit, t_med, err)
        for n in n_grid:
            vals = np.asarray(by_method_n[(method, n)], dtype=np.float64)
            med, lo, hi = _boot_median_ci(vals)
            out_rows.append(
                {
                    "timestamp": stamp,
                    "cpu_model": cpu,
                    "method": method,
                    "label": labels[method],
                    "n_bins": n,
                    "n_streams": N_STREAMS,
                    "repeats": len(vals),
                    "median_ns_per_sample": f"{med:.5g}",
                    "ci95_lo_ns": f"{lo:.5g}",
                    "ci95_hi_ns": f"{hi:.5g}",
                    "median_us_per_stream": f"{med * n / 1e3:.5g}",
                    "fit_n_max": int(ns_fit.max()),
                    "fit_slope_ns": f"{f['b'] * 1e9:.4g}",
                    "fit_slope_err_ns": f"{f['b_err'] * 1e9:.2g}",
                    "fit_intercept_us": f"{f['a'] * 1e6:.3g}",
                    "fit_chi2_dof": f"{f['chi2_dof']:.3g}",
                    "fit_max_rel_resid": f"{f['max_rel_resid']:.3g}",
                }
            )
    _write_csv(csv_path, out_rows)
    print(f"wrote {len(out_rows)} direct-chunk rows to {csv_path}", flush=True)


def run_rotating_llc(
    kernels: list[Kernel],
    n_grid: list[int],
    repeats: int,
    llc_mib: float,
    csv_path: Path,
) -> None:
    """Out-of-LLC rotating-buffer benchmark (>= llc_mib distinct blocks per N)."""
    pin_to_idle_core()
    stamp = datetime.now(UTC).isoformat(timespec="seconds").replace("+00:00", "Z")
    cpu = _cpu_model()
    rng = np.random.default_rng(SEED + 101)
    bytes_per_mib = 1024 * 1024
    out_rows: list[dict[str, object]] = []

    for n_bins in n_grid:
        block_bytes = n_bins * N_STREAMS * 4
        n_ring = max(4, int(math.ceil(llc_mib * bytes_per_mib / block_bytes)))
        ring = [
            np.ascontiguousarray(rng.standard_normal((n_bins, N_STREAMS)).astype(np.float32))
            for _ in range(n_ring)
        ]
        ring_mib = n_ring * block_bytes / bytes_per_mib
        # Warm up every kernel on ring[0]
        for _, _, _, call in kernels:
            call(ring[0])
        per_kernel: dict[str, list[float]] = {m: [] for _, m, _, _ in kernels}
        for rep in range(repeats):
            order = list(range(len(kernels)))
            random.Random(rep * 1009 + n_bins).shuffle(order)
            for k in order:
                _, method, _, call = kernels[k]
                t0 = time.perf_counter()
                for blk in ring:
                    call(blk)
                elapsed = time.perf_counter() - t0
                ns_per_sample = elapsed / (n_ring * N_STREAMS * n_bins) * 1e9
                per_kernel[method].append(ns_per_sample)
        for label, method, _, _ in kernels:
            vals = np.asarray(per_kernel[method], dtype=np.float64)
            med, lo, hi = _boot_median_ci(vals)
            out_rows.append(
                {
                    "timestamp": stamp,
                    "cpu_model": cpu,
                    "method": method,
                    "label": label,
                    "n_bins": n_bins,
                    "n_streams": N_STREAMS,
                    "ring_blocks": n_ring,
                    "ring_mib": f"{ring_mib:.1f}",
                    "repeats": repeats,
                    "median_ns_per_sample": f"{med:.5g}",
                    "ci95_lo_ns": f"{lo:.5g}",
                    "ci95_hi_ns": f"{hi:.5g}",
                }
            )
        print(f"[rotating-llc] N={n_bins} ({n_ring} blocks = {ring_mib:.1f} MiB) done", flush=True)
    _write_csv(csv_path, out_rows)
    print(f"wrote {len(out_rows)} rotating-LLC rows to {csv_path}", flush=True)


def run_layout_check(
    kernels: list[Kernel],
    n_grid: list[int],
    s_grid: list[int],
    repeats: int,
    csv_path: Path,
    quick: bool,
) -> None:
    """Measure layout sensitivity across S = 1, 32, 64 at N = 4096, 65536."""
    pin_to_idle_core()
    stamp = datetime.now(UTC).isoformat(timespec="seconds").replace("+00:00", "Z")
    cpu = _cpu_model()
    rng = np.random.default_rng(SEED + 202)
    blocks = {
        (n, s): np.ascontiguousarray(rng.standard_normal((n, s)).astype(np.float32))
        for n in n_grid
        for s in s_grid
    }
    cells = [(k, n, s) for k in range(len(kernels)) for n in n_grid for s in s_grid]
    reps = {}
    for k, n, s in cells:
        call = kernels[k][3]
        call(blocks[(n, s)])
        t0 = time.perf_counter()
        call(blocks[(n, s)])
        dt = max(time.perf_counter() - t0, 1e-9)
        reps[(k, n, s)] = 1 if quick else max(3, min(100, int(np.ceil(BUDGET_S / dt))))

    results: dict[tuple[str, int, int], list[float]] = {}
    for rep in range(repeats):
        order = cells[:]
        random.Random(rep * 313 + 7).shuffle(order)
        for k, n, s in order:
            _, method, _, call = kernels[k]
            blk = blocks[(n, s)]
            ts = []
            for _ in range(reps[(k, n, s)]):
                s0 = time.perf_counter()
                call(blk)
                ts.append(time.perf_counter() - s0)
            results.setdefault((method, n, s), []).append(median(ts) / (s * n) * 1e9)

    out_rows: list[dict[str, object]] = []
    for label, method, _, _ in kernels:
        for n in n_grid:
            for s in s_grid:
                vals = np.asarray(results[(method, n, s)], dtype=np.float64)
                med, lo, hi = _boot_median_ci(vals)
                out_rows.append(
                    {
                        "timestamp": stamp,
                        "cpu_model": cpu,
                        "method": method,
                        "label": label,
                        "n_bins": n,
                        "n_streams": s,
                        "repeats": repeats,
                        "median_ns_per_sample": f"{med:.5g}",
                        "ci95_lo_ns": f"{lo:.5g}",
                        "ci95_hi_ns": f"{hi:.5g}",
                    }
                )
    _write_csv(csv_path, out_rows)
    print(f"wrote {len(out_rows)} layout-check rows to {csv_path}", flush=True)


def _physical_core_cpus() -> list[int]:
    """Return one logical CPU id per distinct physical core (Linux sysfs topology, fallback on macOS)."""
    sys_cpu = Path("/sys/devices/system/cpu")
    if sys_cpu.exists():
        seen_groups: set[tuple[int, ...]] = set()
        cpus: list[int] = []
        for entry in sorted(sys_cpu.glob("cpu[0-9]*"), key=lambda p: int(p.name[3:])):
            sib_path = entry / "topology" / "thread_siblings_list"
            if not sib_path.exists():
                continue
            raw = sib_path.read_text().strip()
            ids: list[int] = []
            for part in raw.split(","):
                if "-" in part:
                    a, b = part.split("-")
                    ids.extend(range(int(a), int(b) + 1))
                else:
                    ids.append(int(part))
            group = tuple(sorted(set(ids)))
            if group not in seen_groups:
                seen_groups.add(group)
                cpus.append(group[0])
        if cpus:
            return cpus
    return list(range(os.cpu_count() or 1))


def _all_cores_worker(
    worker_id: int,
    cpu_id: int,
    n_grid: list[int],
    method_names: list[str],
    duration_s: float,
    barrier: object,
    out_q: object,
) -> None:
    """Spawned worker process pinned to one physical core for aggregate throughput measurement."""
    if hasattr(os, "sched_setaffinity"):
        try:
            os.sched_setaffinity(0, {cpu_id})
        except OSError:
            pass
    kernel_map = {m: call for _, m, _, call in build_kernels()}
    rng = np.random.default_rng(SEED + 1000 * worker_id)
    blocks = {
        n: np.ascontiguousarray(rng.standard_normal((n, N_STREAMS)).astype(np.float32))
        for n in n_grid
    }
    stats: list[tuple[int, str, int, float]] = []
    for n in n_grid:
        blk = blocks[n]
        for method in method_names:
            call = kernel_map[method]
            call(blk)
            barrier.wait()  # type: ignore[attr-defined]
            t0 = time.perf_counter()
            calls = 0
            while True:
                call(blk)
                calls += 1
                elapsed = time.perf_counter() - t0
                if elapsed >= duration_s and calls >= 3:
                    break
            barrier.wait()  # type: ignore[attr-defined]
            stats.append((n, method, calls, elapsed))
    out_q.put((worker_id, cpu_id, stats))  # type: ignore[attr-defined]


def run_all_cores(
    kernels: list[Kernel],
    n_cores_req: int,
    n_grid: list[int],
    duration_s: float,
    csv_path: Path,
) -> None:
    """Multi-process all-cores throughput sanity sweep pinned across distinct physical cores."""
    phys_cpus = _physical_core_cpus()
    n_cores = len(phys_cpus) if n_cores_req <= 0 else min(n_cores_req, len(phys_cpus))
    chosen_cpus = phys_cpus[:n_cores]
    stamp = datetime.now(UTC).isoformat(timespec="seconds").replace("+00:00", "Z")
    cpu_model = _cpu_model()
    labels = {m: lbl for lbl, m, _, _ in kernels}
    method_names = [m for _, m, _, _ in kernels]

    print(
        f"[all-cores] launching {n_cores} pinned workers (cpus {chosen_cpus[:8]}{'...' if n_cores > 8 else ''}) "
        f"for N={n_grid}, {duration_s:.2f}s/kernel",
        flush=True,
    )
    ctx = mp.get_context("spawn")
    barrier = ctx.Barrier(n_cores)
    out_q = ctx.Queue()
    procs = [
        ctx.Process(
            target=_all_cores_worker,
            args=(i, chosen_cpus[i], n_grid, method_names, duration_s, barrier, out_q),
        )
        for i in range(n_cores)
    ]
    for p in procs:
        p.start()
    worker_results = [out_q.get() for _ in range(n_cores)]
    for p in procs:
        p.join()
        if p.exitcode != 0:
            raise RuntimeError(f"all-cores worker exited with code {p.exitcode}")

    agg: dict[tuple[int, str], list[tuple[int, float]]] = {}
    for _wid, _cid, stats in worker_results:
        for n, method, calls, elapsed in stats:
            agg.setdefault((n, method), []).append((calls, elapsed))

    out_rows: list[dict[str, object]] = []
    for n in n_grid:
        for method in method_names:
            pairs = agg[(n, method)]
            total_calls = sum(c for c, _ in pairs)
            mean_wall = float(np.mean([e for _, e in pairs]))
            # Sum of per-worker throughput (samples/s) gives exact aggregate GSamp/s
            agg_samples_s = sum(c * N_STREAMS * n / e for c, e in pairs)
            per_core_ns = float(np.median([e / (c * N_STREAMS * n) * 1e9 for c, e in pairs]))
            out_rows.append(
                {
                    "timestamp": stamp,
                    "cpu_model": cpu_model,
                    "n_cores": n_cores,
                    "n_bins": n,
                    "n_streams": N_STREAMS,
                    "method": method,
                    "label": labels[method],
                    "mean_wall_s": f"{mean_wall:.3f}",
                    "total_calls": total_calls,
                    "agg_gsamples_per_s": f"{agg_samples_s / 1e9:.4g}",
                    "per_core_ns_per_sample": f"{per_core_ns:.5g}",
                    "agg_ns_per_sample": f"{1e9 / agg_samples_s:.5g}",
                }
            )
    _write_csv(csv_path, out_rows)
    print(f"wrote {len(out_rows)} all-cores rows to {csv_path}", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--prototype",
        action="store_true",
        help="local Mac prototype mode (N=4096..98304, repeats=5, csv=tmp_files/comparators/m4pro_comparator_sweep.csv)",
    )
    parser.add_argument("--csv", type=Path, default=None, help="output CSV path")
    parser.add_argument("--repeats", type=int, default=None, help="number of shuffled passes")
    parser.add_argument("--n", type=int, nargs="*", default=None, help="stream lengths N to time")
    parser.add_argument("--quick", action="store_true", help="one call per measurement (smoke test)")
    parser.add_argument("--methods", nargs="*", default=None, help="optional subset of method keys (e.g. K1_rs)")
    parser.add_argument(
        "--direct-chunks",
        action="store_true",
        help="emit direct-N summary table at production chunks (N=4096, 8192, 16384)",
    )
    parser.add_argument(
        "--from-csv",
        type=Path,
        default=None,
        help="with --direct-chunks: extract direct-N summary + L3 fit stats from an existing sweep CSV",
    )
    parser.add_argument(
        "--rotating-llc",
        action="store_true",
        help="run out-of-LLC rotating-ring streaming benchmark (>=96 MiB distinct blocks at N=4096,8192,16384)",
    )
    parser.add_argument("--llc-mib", type=float, default=96.0, help="minimum rotating ring footprint in MiB")
    parser.add_argument(
        "--layout-check",
        action="store_true",
        help="run S=1,32,64 layout sensitivity check at N=4096, 65536",
    )
    parser.add_argument(
        "--all-cores",
        nargs="?",
        const=0,
        default=None,
        type=int,
        metavar="P",
        help="run multi-process throughput check pinned across P physical cores (0 = auto-detect all)",
    )
    parser.add_argument(
        "--all-cores-duration",
        type=float,
        default=None,
        help="wall-clock seconds per (kernel, N) in --all-cores mode (default: 1.0s, 0.35s in --prototype)",
    )
    args = parser.parse_args()

    _verify_frb_biases()

    kernels = build_kernels()
    if args.methods:
        wanted = set(args.methods)
        kernels = [k for k in kernels if k[1] in wanted or k[1].removesuffix("_rs") in wanted]
        if not kernels:
            parser.error(f"no kernels matched {sorted(wanted)}")

    repeats = args.repeats if args.repeats is not None else (PROTOTYPE_REPEATS if args.prototype else REPEATS)

    if args.direct_chunks:
        n_grid = args.n if args.n is not None else DIRECT_N_GRID
        csv_path = args.csv or (REPO / "tmp_files" / "comparators" / "direct_chunks.csv")
        run_direct_chunks(kernels, n_grid, repeats, csv_path, args.from_csv, args.quick)
        return 0

    if args.rotating_llc:
        n_grid = args.n if args.n is not None else DIRECT_N_GRID
        csv_path = args.csv or (REPO / "tmp_files" / "comparators" / "rotating_llc.csv")
        run_rotating_llc(kernels, n_grid, repeats, args.llc_mib, csv_path)
        return 0

    if args.layout_check:
        n_grid = args.n if args.n is not None else LAYOUT_N_GRID
        csv_path = args.csv or (REPO / "tmp_files" / "comparators" / "layout_check.csv")
        run_layout_check(kernels, n_grid, LAYOUT_S_GRID, repeats, csv_path, args.quick)
        return 0

    if args.all_cores is not None:
        n_grid = args.n if args.n is not None else ALL_CORES_N_GRID
        dur = args.all_cores_duration if args.all_cores_duration is not None else (0.35 if args.prototype else 1.0)
        csv_path = args.csv or (REPO / "tmp_files" / "comparators" / "all_cores.csv")
        run_all_cores(kernels, args.all_cores, n_grid, dur, csv_path)
        return 0

    n_grid = args.n if args.n is not None else (PROTOTYPE_N_GRID if args.prototype else N_GRID)
    csv_path = args.csv if args.csv is not None else (PROTOTYPE_CSV if args.prototype else DEFAULT_CSV)

    mode = "prototype" if args.prototype else "publication"
    print(
        f"mode={mode}, library={rust.library_path()}, {rustc_version()}, "
        f"{len(kernels)} kernels x {len(n_grid)} lengths x {repeats} repeats -> {csv_path}",
        flush=True,
    )
    run(n_grid, repeats, csv_path, args.quick, kernels)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
