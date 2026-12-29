#!/usr/bin/env python
"""Pinned sensitivity (A_90, Q_90), equal-FAR p99 thresholds, and A/T scale-invariance suite.

Every injected box is pinned: its amplitude is set per stream so that the box SNR is exactly ``A``
(the protocol of the paper's Section 3), and every width ``1..128`` is evaluated.

Evaluates the locked 7-family FRB boxcar comparator ensemble plus lossless ``kadane_gate`` and
both frozen Kadane calibration sets (paper ``eta = 10``, operational DP-calibrated ``eta = 8``,
and prior verified ``eta = 7.5`` continuity bank) via Rust SIMD interleaved ``(4096, 256)`` blocks:

1. Operational DP calibration at ``(eta = 8.0, delta = 1.0)`` (using the exact dynamic-programming
   bucket selection of :mod:`statistics_calibration`) -> ``calibrated_eta8_banks.json``.
2. Equal-FAR ``p99`` noise thresholds from 65,536 pure unit-Gaussian streams (with bootstrap 95%
   CIs and white-noise ``kadane_gate`` flag rate ``f_noise`` at ``T = 8.0``) ->
   ``noise_p99_thresholds.csv``.
3. Pinned completeness & ``A_90`` on every width ``1..128`` (step ``0.25``, 2,048 paired
   trials/width) with paired bootstrap 95% CIs on ``A_90(w)`` and
   ``Q_90 = min_w [A_90,dense(w) / A_90,m(w)]`` for BOTH ``common T = 8.0`` (primary one-sided
   surrogate estimand) and ``equal-FAR p99`` (complementary estimand, kept strictly separate) ->
   ``sensitivity_summary.csv`` and ``sensitivity_a90_per_width.csv``.
4. Scale-invariance disclosure across ``A/T in [0.75, 2.5]`` (``A = 6, 7, 8, 9, 10, 12, 15, 20``,
   1,024 trials/width) -> ``sensitivity_snr_vs_amp.csv``.
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from statistics_calibration import select_decimated_banks, select_rectangular_bias_banks
from statistics_config import (
    DEFAULT_CONFIG,
    RESULTS,
    RectangularStatisticsConfig,
    Scenario,
)
from statistics_search import rectangular_trial

import kadane_core as kc
from kadane_core import banks, rust
from kadane_core.core import gate_bias

REPO = Path(__file__).resolve().parents[2]
DEFAULT_OUT = REPO / "tmp_files" / "comparators" / "sensitivity"

NBINS = DEFAULT_CONFIG.nbins  # 4096
WMAX = DEFAULT_CONFIG.width_max  # 128
BATCH_S = 256  # interleaved streams per Rust call (multiple of 16, zero-copy)
THRESHOLD_T = 8.0  # FRB common detection threshold

# Prior verified K=2 continuity bank at (eta=7.5, delta=1.5), split=7.
K2_ETA7P5_BIASES = np.asarray([1.5475, 0.5162], dtype=np.float32)

# Comparator bank keys from kadane_core.banks.COMPARATORS (all 7 families + PRESTO; drop legacy decimated_power2).
COMPARATOR_KEYS = (
    "sigproc_seek",
    "igrid_ig1",
    "astroaccelerate_boxdit",
    "heimdall_power2",
    "riptide_1p5",
    "geometric_1p5_cap128",
    "presto_downfact",
    "dense128",
)

FINE_AMPS = np.arange(5.25, 14.01, 0.25, dtype=np.float64)
SCALE_AMPS = np.asarray([6.0, 7.0, 8.0, 9.0, 10.0, 12.0, 15.0, 20.0], dtype=np.float64)

SEED_NOISE = 20261201
SEED_FINE = 20261203
SEED_SCALE = 20261204
SEED_BOOT = 20261205


@dataclass(frozen=True)
class MethodSpec:
    """One search method evaluated on interleaved float32 blocks."""

    method: str
    timing_key: str
    family: str
    calibration_set: str
    in_figure3: bool
    run_rust: Callable[[np.ndarray], tuple[np.ndarray, ...]]


def _load_eta10_banks(results: Path) -> dict[str, np.ndarray]:
    """Load the paper's frozen N=4096 FRB (eta=10, delta=2) Kadane biases."""
    with (results / "bias_bucket_selection.csv").open(newline="") as fh:
        rows = [r for r in csv.DictReader(fh) if r["scenario"] == "FRB"]
    k_banks = {
        kk: np.asarray([float(r["selected_bias"]) for r in rows if int(r["k"]) == kk], dtype=np.float32)
        for kk in (1, 2)
    }
    with (results / "decimated_bank_selection.csv").open(newline="") as fh:
        dec = [
            r
            for r in csv.DictReader(fh)
            if r["scenario"] == "FRB" and r["width_max"] == "128" and r["decimation_factor"] == "4"
        ]
    pair = {r["stream"]: float(r["selected_bias"]) for r in dec}
    return {
        "K1": k_banks[1],
        "K2": k_banks[2],
        "dec4": np.asarray([pair["stream"], pair["decimated"]], dtype=np.float32),
    }


def calibrate_eta8_dp(eta: float = 8.0, delta: float = 1.0, seed: int = 42) -> dict[str, object]:
    """Run exact repo DP calibration at operational (eta, delta) using Rust interleaved f32 kernels."""
    t0 = time.perf_counter()
    scenario = Scenario("FRB_eta8", eta, delta)
    cfg = RectangularStatisticsConfig(
        nbins=NBINS,
        width_max=WMAX,
        scenarios=(scenario,),
        n_biases=64,
        trials_per_cell=BATCH_S,
        k_values=(1, 2),
        dense_excess_max=0.2,
        seed=seed,
        decimation_factors=(4,),
        figure_scenario="FRB_eta8",
    )
    widths = cfg.widths
    biases = cfg.biases
    threshold = float(eta - delta)
    n_w, n_b = len(widths), len(biases)

    success_trials = np.zeros((n_w, 1, BATCH_S, n_b), dtype=np.bool_)
    dec4_success_trials = np.zeros((n_w, 1, BATCH_S, n_b), dtype=np.bool_)
    rng = np.random.default_rng(cfg.seed)
    bias_arrs = [np.ascontiguousarray([b], dtype=np.float32) for b in biases]
    inv_sqrt4 = np.float32(0.5)

    for i_w, width in enumerate(widths):
        rows = np.empty((BATCH_S, NBINS), dtype=np.float32)
        for t in range(BATCH_S):
            sig, _, _ = rectangular_trial(width=int(width), snr_inj=eta, rng=rng, config=cfg)
            rows[t] = sig
        blk = kc.interleave_streams(rows)
        # Unit-variance f=4 decimated interleaved block: sum of 4 rows * 0.5 (exact match to kadane_decimate).
        dec_blk = np.ascontiguousarray(blk.reshape(NBINS // 4, 4, BATCH_S).sum(axis=1) * inv_sqrt4, dtype=np.float32)
        for i_b, b_arr in enumerate(bias_arrs):
            snr_full = rust.kadane_bias_snr_interleaved_f32(blk, b_arr)[0]
            snr_dec = rust.kadane_bias_snr_interleaved_f32(dec_blk, b_arr)[0]
            success_trials[i_w, 0, :, i_b] = snr_full >= threshold
            dec4_success_trials[i_w, 0, :, i_b] = snr_dec >= threshold

    success_cube = success_trials.mean(axis=2, dtype=np.float64)
    dec4_cube = dec4_success_trials.mean(axis=2, dtype=np.float64)
    bias_sets = select_rectangular_bias_banks(
        success_cube=success_cube,
        success_trials=success_trials,
        snr_grid=cfg.snrs,
        biases=biases,
        k_values=(1, 2),
    )
    dec_banks = select_decimated_banks(
        success_cube=success_cube,
        decimated_success_cube=dec4_cube,
        success_trials=success_trials,
        decimated_success_trials=dec4_success_trials,
        snr_grid=cfg.snrs,
        biases=biases,
        factor=4,
    )
    k2 = bias_sets[eta][2]
    d4 = dec_banks[eta]
    dt = time.perf_counter() - t0
    out = {
        "eta": eta,
        "delta": delta,
        "threshold": threshold,
        "seed": seed,
        "nbins": NBINS,
        "width_max": WMAX,
        "n_biases": int(n_b),
        "trials_per_width": BATCH_S,
        "dense_excess_max": 0.2,
        "elapsed_s": round(dt, 2),
        "K2": {
            "biases": [float(v) for v in np.asarray(k2["biases"])],
            "ranges_1based": [(int(a) + 1, int(b) + 1) for a, b in k2["ranges"]],  # type: ignore[union-attr]
            "worst_cell_success_rate": float(k2["worst_cell_success_rate"]),  # type: ignore[arg-type]
            "overall_success_rate": float(k2["overall_success_rate"]),  # type: ignore[arg-type]
        },
        "K1_decimate4": {
            "biases": [float(v) for v in np.asarray(d4["biases"])],
            "ranges_1based": [(int(a) + 1, int(b) + 1) for a, b in d4["ranges"]],  # type: ignore[union-attr]
            "worst_cell_success_rate": float(d4["worst_cell_success_rate"]),  # type: ignore[arg-type]
            "overall_success_rate": float(d4["overall_success_rate"]),  # type: ignore[arg-type]
        },
    }
    print(
        f"[calib] DP eta={eta:g}, delta={delta:g} done in {dt:.1f}s | "
        f"K2={out['K2']['biases']} (worst={out['K2']['worst_cell_success_rate']:.4f}) | "
        f"K1_dec4={out['K1_decimate4']['biases']} (worst={out['K1_decimate4']['worst_cell_success_rate']:.4f})",
        flush=True,
    )
    return out


def _comparator_callable(spec: banks.BoxcarComparatorSpec) -> Callable[[np.ndarray], tuple[np.ndarray, ...]]:
    if spec.kind == "prefix":
        assert spec.widths is not None
        w = np.ascontiguousarray(spec.widths, dtype=np.int64)
        return lambda b, ww=w: rust.single_pulse_snr_prefix_interleaved(b, ww)
    if spec.kind == "decimate":
        assert spec.max_width is not None
        mw = int(spec.max_width)
        return lambda b, m=mw: rust.single_pulse_snr_decimate_interleaved(b, m)
    if spec.kind == "decimate_halfshift":
        assert spec.max_width is not None
        mw = int(spec.max_width)
        return lambda b, m=mw: rust.single_pulse_snr_decimate_halfshift_interleaved(b, m)
    if spec.kind == "decimated_multitap":
        assert spec.stages is not None
        st = spec.stages
        return lambda b, s=st: rust.single_pulse_snr_decimated_multitap_interleaved(b, s)
    return lambda b, s=spec: banks.run_comparator_rust(s, b)


def build_methods(eta8_calib: dict[str, object]) -> list[MethodSpec]:
    """Assemble the 8 boxcar comparators + 6 Kadane banks (eta=10, 8, 7.5) + kadane_gate."""
    eta10 = _load_eta10_banks(RESULTS)
    k1_10 = eta10["K1"]
    k2_10 = eta10["K2"]
    d4_10_s, d4_10_d = float(eta10["dec4"][0]), float(eta10["dec4"][1])

    k2_8_dict = eta8_calib["K2"]
    d4_8_dict = eta8_calib["K1_decimate4"]
    assert isinstance(k2_8_dict, dict) and isinstance(d4_8_dict, dict)
    k2_8 = np.asarray(k2_8_dict["biases"], dtype=np.float32)
    d4_8_s, d4_8_d = float(d4_8_dict["biases"][0]), float(d4_8_dict["biases"][1])

    b_gate = np.float32(gate_bias(THRESHOLD_T, WMAX))

    methods: list[MethodSpec] = []
    for key in COMPARATOR_KEYS:
        spec = banks.COMPARATORS[key]
        methods.append(
            MethodSpec(
                method=spec.recovery_key,
                timing_key=spec.timing_key,
                family=spec.family,
                calibration_set="none",
                in_figure3=spec.in_figure3,
                run_rust=_comparator_callable(spec),
            )
        )

    methods.extend(
        [
            MethodSpec(
                method="kadane_K1",
                timing_key="K1",
                family="kadane",
                calibration_set="eta10",
                in_figure3=True,
                run_rust=lambda b: rust.kadane_bias_snr_interleaved_f32(b, k1_10),
            ),
            MethodSpec(
                method="kadane_K2",
                timing_key="K2",
                family="kadane",
                calibration_set="eta10",
                in_figure3=True,
                run_rust=lambda b: rust.kadane_bias_snr_interleaved_f32(b, k2_10),
            ),
            MethodSpec(
                method="kadane_K1_decimate4",
                timing_key="K1_decimate4",
                family="kadane",
                calibration_set="eta10",
                in_figure3=True,
                run_rust=lambda b: rust.kadane_bias_snr_decimate_interleaved_f32(b, d4_10_s, d4_10_d, 4),
            ),
            MethodSpec(
                method="kadane_K2_eta8",
                timing_key="K2",
                family="kadane_eta8",
                calibration_set="eta8",
                in_figure3=True,
                run_rust=lambda b: rust.kadane_bias_snr_interleaved_f32(b, k2_8),
            ),
            MethodSpec(
                method="kadane_K1_decimate4_eta8",
                timing_key="K1_decimate4",
                family="kadane_eta8",
                calibration_set="eta8",
                in_figure3=True,
                run_rust=lambda b: rust.kadane_bias_snr_decimate_interleaved_f32(b, d4_8_s, d4_8_d, 4),
            ),
            MethodSpec(
                method="kadane_K2_eta7p5",
                timing_key="K2",
                family="kadane_eta7p5",
                calibration_set="eta7p5",
                in_figure3=False,
                run_rust=lambda b: rust.kadane_bias_snr_interleaved_f32(b, K2_ETA7P5_BIASES),
            ),
            MethodSpec(
                method="kadane_gate",
                timing_key="gate",
                family="kadane_gate",
                calibration_set="analytic_T8",
                in_figure3=True,
                run_rust=lambda b: rust.kadane_gate_interleaved_f32(b, b_gate, THRESHOLD_T, WMAX),
            ),
        ]
    )
    return methods


def _inject_block(noise_blk: np.ndarray, starts: np.ndarray, width: int, amp: float) -> np.ndarray:
    """Return a copy of interleaved (NBINS, S) noise_blk with a pinned box added at each start.

    The amplitude is set per stream so that the box sum is ``amp * sqrt(width)`` on that noise
    realization, i.e. the injected box has SNR exactly ``amp``.
    """
    blk = noise_blk.copy()
    lanes = np.arange(blk.shape[1])[:, None]
    idx = starts[:, None].astype(np.int64) + np.arange(width)[None, :]
    noise_sum = noise_blk[idx, lanes].astype(np.float64).sum(axis=1)
    per_sample = (amp * np.sqrt(width) - noise_sum) / width
    blk[idx, lanes] += per_sample[:, None].astype(np.float32)
    return blk


def _interp_a90(amps: np.ndarray, probs: np.ndarray) -> float:
    """Linearly interpolate the amplitude where detection probability crosses 0.90."""
    if probs[0] >= 0.90:
        return float(amps[0])
    if probs[-1] < 0.90:
        return float("nan")
    idx = int(np.searchsorted(probs, 0.90, side="left"))
    # Ensure we bracket cleanly even if a minor Monte Carlo wiggle occurs.
    if idx == 0:
        return float(amps[0])
    p0, p1 = float(probs[idx - 1]), float(probs[idx])
    a0, a1 = float(amps[idx - 1]), float(amps[idx])
    if p1 <= p0:
        return a1
    return a0 + (0.90 - p0) / (p1 - p0) * (a1 - a0)


def run_noise_thresholds(
    methods: list[MethodSpec],
    n_streams: int,
    seed: int,
    n_boot: int = 400,
) -> tuple[dict[str, float], list[dict[str, object]]]:
    """Experiment 1: equal-FAR p99 noise thresholds + white-noise gate flag rate."""
    t0 = time.perf_counter()
    n_batches = n_streams // BATCH_S
    total = n_batches * BATCH_S
    n_m = len(methods)
    maxima = np.empty((n_m, total), dtype=np.float32)
    gate_flagged_total = 0
    gate_flagged_streams = 0

    rng = np.random.default_rng(seed)
    for b in range(n_batches):
        blk = np.ascontiguousarray(rng.standard_normal((NBINS, BATCH_S)).astype(np.float32))
        s0, s1 = b * BATCH_S, (b + 1) * BATCH_S
        for i_m, m in enumerate(methods):
            got = m.run_rust(blk)
            maxima[i_m, s0:s1] = got[0]
            if m.method == "kadane_gate":
                nf = got[3]
                gate_flagged_total += int(nf.sum())
                gate_flagged_streams += int(np.sum(nf > 0))

    boot_rng = np.random.default_rng(seed + 17)
    p99_map: dict[str, float] = {}
    rows: list[dict[str, object]] = []
    f_noise = gate_flagged_total / float(total * NBINS)

    for i_m, m in enumerate(methods):
        vals = maxima[i_m].astype(np.float64)
        p99 = float(np.quantile(vals, 0.99))
        p999 = float(np.quantile(vals, 0.999))
        p99_map[m.method] = p99
        boot_p99 = np.empty(n_boot, dtype=np.float64)
        for bi in range(n_boot):
            idx = boot_rng.integers(0, total, size=total)
            boot_p99[bi] = np.quantile(vals[idx], 0.99)
        ci_lo, ci_hi = np.quantile(boot_p99, [0.025, 0.975])
        is_gate = m.method == "kadane_gate"
        rows.append(
            {
                "method": m.method,
                "timing_key": m.timing_key,
                "family": m.family,
                "calibration_set": m.calibration_set,
                "n_streams": total,
                "nbins": NBINS,
                "p99": p99,
                "p99_ci95_lo": float(ci_lo),
                "p99_ci95_hi": float(ci_hi),
                "p999": p999,
                # Unflagged conditional-gate streams return -f32::MAX sentinels; mean/median are undefined.
                "mean_max_snr": "" if is_gate else float(vals.mean()),
                "median_max_snr": "" if is_gate else float(np.median(vals)),
                "gate_f_noise": f"{f_noise:.6e}" if is_gate else "",
                "gate_frac_streams_flagged": f"{gate_flagged_streams / total:.6f}" if is_gate else "",
            }
        )
    dt = time.perf_counter() - t0
    print(
        f"[exp1] {total} noise streams done in {dt:.1f}s | "
        f"dense p99={p99_map['boxcar_dense']:.4f} | "
        f"gate f_noise={f_noise:.3e} ({gate_flagged_streams}/{total} streams flagged)",
        flush=True,
    )
    return p99_map, rows


def run_fine_refinement(
    methods: list[MethodSpec],
    p99_map: dict[str, float],
    fine_widths: list[int],
    trials_per_width: int,
    seed: int,
    n_boot: int = 400,
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    """Experiment 2b: high-precision A_90 & Q_90 with paired bootstrap 95% CIs on fine_widths."""
    t0 = time.perf_counter()
    n_batches = max(1, trials_per_width // BATCH_S)
    n_trials = n_batches * BATCH_S
    n_m = len(methods)
    n_w = len(fine_widths)
    n_a = len(FINE_AMPS)
    p99_vec = np.asarray([p99_map[m.method] for m in methods], dtype=np.float64)
    dense_idx = next(i for i, m in enumerate(methods) if m.method == "boxcar_dense")

    # Store full binary detection indicators (n_m, n_w, n_a, n_trials) -> ~15*35*36*2048 bools (~38 MB)
    # so we can do exact joint paired bootstrap across widths and methods!
    det_t8 = np.zeros((n_m, n_w, n_a, n_trials), dtype=np.bool_)
    det_p99 = np.zeros((n_m, n_w, n_a, n_trials), dtype=np.bool_)
    rng = np.random.default_rng(seed)

    for i_w, w in enumerate(fine_widths):
        for b in range(n_batches):
            s0, s1 = b * BATCH_S, (b + 1) * BATCH_S
            noise_blk = np.ascontiguousarray(rng.standard_normal((NBINS, BATCH_S)).astype(np.float32))
            starts = rng.integers(0, NBINS - w + 1, size=BATCH_S)
            for i_a, amp in enumerate(FINE_AMPS):
                blk = _inject_block(noise_blk, starts, w, float(amp))
                for i_m, m in enumerate(methods):
                    snrs = m.run_rust(blk)[0]
                    det_t8[i_m, i_w, i_a, s0:s1] = snrs >= THRESHOLD_T
                    det_p99[i_m, i_w, i_a, s0:s1] = snrs >= p99_vec[i_m]
        if (i_w + 1) % 8 == 0 or i_w + 1 == n_w:
            print(f"[exp2b] fine refinement: {i_w + 1:2d}/{n_w} widths ({time.perf_counter() - t0:.1f}s)", flush=True)

    # Point estimates of A_90(m, w)
    a90_t8 = np.empty((n_m, n_w), dtype=np.float64)
    a90_p99 = np.empty((n_m, n_w), dtype=np.float64)
    for i_m in range(n_m):
        for i_w in range(n_w):
            a90_t8[i_m, i_w] = _interp_a90(FINE_AMPS, det_t8[i_m, i_w].mean(axis=1))
            a90_p99[i_m, i_w] = _interp_a90(FINE_AMPS, det_p99[i_m, i_w].mean(axis=1))

    # Paired bootstrap across the n_trials independent stream realizations per width.
    boot_rng = np.random.default_rng(SEED_BOOT)
    boot_a90_t8 = np.empty((n_boot, n_m, n_w), dtype=np.float64)
    boot_a90_p99 = np.empty((n_boot, n_m, n_w), dtype=np.float64)
    for bi in range(n_boot):
        for i_w in range(n_w):
            idx = boot_rng.integers(0, n_trials, size=n_trials)
            # Vectorized mean over resampled streams per (m, a)
            p_t8 = det_t8[:, i_w, :, :][:, :, idx].mean(axis=2)
            p_p99 = det_p99[:, i_w, :, :][:, :, idx].mean(axis=2)
            for i_m in range(n_m):
                boot_a90_t8[bi, i_m, i_w] = _interp_a90(FINE_AMPS, p_t8[i_m])
                boot_a90_p99[bi, i_m, i_w] = _interp_a90(FINE_AMPS, p_p99[i_m])

    per_width_rows: list[dict[str, object]] = []
    for i_m, m in enumerate(methods):
        for i_w, w in enumerate(fine_widths):
            lo_t8, hi_t8 = np.nanquantile(boot_a90_t8[:, i_m, i_w], [0.025, 0.975])
            lo_p99, hi_p99 = np.nanquantile(boot_a90_p99[:, i_m, i_w], [0.025, 0.975])
            q_t8 = float(a90_t8[dense_idx, i_w] / a90_t8[i_m, i_w])
            q_p99 = float(a90_p99[dense_idx, i_w] / a90_p99[i_m, i_w])
            bq_t8 = boot_a90_t8[:, dense_idx, i_w] / boot_a90_t8[:, i_m, i_w]
            bq_p99 = boot_a90_p99[:, dense_idx, i_w] / boot_a90_p99[:, i_m, i_w]
            qlo_t8, qhi_t8 = np.nanquantile(bq_t8, [0.025, 0.975])
            qlo_p99, qhi_p99 = np.nanquantile(bq_p99, [0.025, 0.975])
            per_width_rows.append(
                {
                    "method": m.method,
                    "timing_key": m.timing_key,
                    "family": m.family,
                    "calibration_set": m.calibration_set,
                    "width": w,
                    "n_trials": n_trials,
                    "a90_t8": a90_t8[i_m, i_w],
                    "a90_t8_ci95_lo": float(lo_t8),
                    "a90_t8_ci95_hi": float(hi_t8),
                    "q90_t8": q_t8,
                    "q90_t8_ci95_lo": float(qlo_t8),
                    "q90_t8_ci95_hi": float(qhi_t8),
                    "a90_p99": a90_p99[i_m, i_w],
                    "a90_p99_ci95_lo": float(lo_p99),
                    "a90_p99_ci95_hi": float(hi_p99),
                    "q90_p99": q_p99,
                    "q90_p99_ci95_lo": float(qlo_p99),
                    "q90_p99_ci95_hi": float(qhi_p99),
                }
            )

    summary_rows: list[dict[str, object]] = []
    for i_m, m in enumerate(methods):
        q_t8_w = a90_t8[dense_idx] / a90_t8[i_m]
        q_p99_w = a90_p99[dense_idx] / a90_p99[i_m]
        iw_t8 = int(np.nanargmin(q_t8_w))
        iw_p99 = int(np.nanargmin(q_p99_w))
        # Paired bootstrap distribution of Q_90 = min_w [A_90,dense(w) / A_90,m(w)]
        boot_q_t8 = np.nanmin(boot_a90_t8[:, dense_idx, :] / boot_a90_t8[:, i_m, :], axis=1)
        boot_q_p99 = np.nanmin(boot_a90_p99[:, dense_idx, :] / boot_a90_p99[:, i_m, :], axis=1)
        qlo_t8, qhi_t8 = np.nanquantile(boot_q_t8, [0.025, 0.975])
        qlo_p99, qhi_p99 = np.nanquantile(boot_q_p99, [0.025, 0.975])
        q90_t8_val = float(q_t8_w[iw_t8])
        q90_p99_val = float(q_p99_w[iw_p99])
        # kadane_gate is parameterized specifically for T = 8.0; evaluating it at p99 (~4.91) is invalid.
        is_gate = m.method == "kadane_gate"
        summary_rows.append(
            {
                "method": m.method,
                "timing_key": m.timing_key,
                "family": m.family,
                "calibration_set": m.calibration_set,
                "in_figure3": int(m.in_figure3),
                "n_fine_widths": n_w,
                "n_trials_per_width": n_trials,
                "p99_threshold": "" if is_gate else p99_map[m.method],
                # Primary estimand: common T = 8.0 one-sided surrogate
                "q90_t8": q90_t8_val,
                "q90_t8_ci95_lo": float(qlo_t8),
                "q90_t8_ci95_hi": float(qhi_t8),
                "q90_t8_eucl_vol": q90_t8_val**1.5,
                "worst_width_t8": fine_widths[iw_t8],
                "worst_a90_t8": float(a90_t8[i_m, iw_t8]),
                "dense_a90_at_worst_t8": float(a90_t8[dense_idx, iw_t8]),
                "mean_q90_t8": float(np.nanmean(q_t8_w)),
                # Complementary estimand: equal-FAR p99 (strictly separate; undefined for T=8 gate)
                "q90_p99": "" if is_gate else q90_p99_val,
                "q90_p99_ci95_lo": "" if is_gate else float(qlo_p99),
                "q90_p99_ci95_hi": "" if is_gate else float(qhi_p99),
                "worst_width_p99": "" if is_gate else fine_widths[iw_p99],
                "worst_a90_p99": "" if is_gate else float(a90_p99[i_m, iw_p99]),
                "dense_a90_at_worst_p99": "" if is_gate else float(a90_p99[dense_idx, iw_p99]),
                "mean_q90_p99": "" if is_gate else float(np.nanmean(q_p99_w)),
            }
        )
    print(f"[exp2b] refinement + {n_boot} bootstrap resamples done in {time.perf_counter() - t0:.1f}s", flush=True)
    return summary_rows, per_width_rows


def run_scale_invariance(
    methods: list[MethodSpec],
    p99_map: dict[str, float],
    fine_widths: list[int],
    trials_per_width: int,
    seed: int,
) -> list[dict[str, object]]:
    """Experiment 3: worst-width and mean SNR_hat / SNR_dense across A/T in [0.75, 2.5]."""
    t0 = time.perf_counter()
    n_batches = max(1, trials_per_width // BATCH_S)
    n_trials = n_batches * BATCH_S
    n_m = len(methods)
    n_w = len(fine_widths)
    n_a = len(SCALE_AMPS)
    dense_idx = next(i for i, m in enumerate(methods) if m.method == "boxcar_dense")
    p99_vec = np.asarray([p99_map[m.method] for m in methods], dtype=np.float64)

    ratio_sum = np.zeros((n_m, n_w, n_a), dtype=np.float64)
    hits_t8 = np.zeros((n_m, n_w, n_a), dtype=np.int64)
    hits_p99 = np.zeros((n_m, n_w, n_a), dtype=np.int64)
    rng = np.random.default_rng(seed)

    for i_w, w in enumerate(fine_widths):
        for _ in range(n_batches):
            noise_blk = np.ascontiguousarray(rng.standard_normal((NBINS, BATCH_S)).astype(np.float32))
            starts = rng.integers(0, NBINS - w + 1, size=BATCH_S)
            for i_a, amp in enumerate(SCALE_AMPS):
                blk = _inject_block(noise_blk, starts, w, float(amp))
                dense_snr = methods[dense_idx].run_rust(blk)[0].astype(np.float64)
                for i_m, m in enumerate(methods):
                    snr = dense_snr if i_m == dense_idx else m.run_rust(blk)[0].astype(np.float64)
                    ratio_sum[i_m, i_w, i_a] += float(np.sum(snr / dense_snr))
                    hits_t8[i_m, i_w, i_a] += int(np.sum(snr >= THRESHOLD_T))
                    hits_p99[i_m, i_w, i_a] += int(np.sum(snr >= p99_vec[i_m]))

    mean_ratio_w = ratio_sum / float(n_trials)
    pdet_t8_w = hits_t8 / float(n_trials)
    pdet_p99_w = hits_p99 / float(n_trials)

    rows: list[dict[str, object]] = []
    for i_m, m in enumerate(methods):
        for i_a, amp in enumerate(SCALE_AMPS):
            r_w = mean_ratio_w[i_m, :, i_a]
            iw = int(np.argmin(r_w))
            rows.append(
                {
                    "method": m.method,
                    "timing_key": m.timing_key,
                    "family": m.family,
                    "calibration_set": m.calibration_set,
                    "amp_a": float(amp),
                    "a_over_t": float(amp / THRESHOLD_T),
                    "n_widths": n_w,
                    "n_trials_per_width": n_trials,
                    "mean_snr_ratio": float(r_w.mean()),
                    "worst_width_mean_snr_ratio": float(r_w[iw]),
                    "worst_width": fine_widths[iw],
                    "mean_pdet_t8": float(pdet_t8_w[i_m, :, i_a].mean()),
                    "worst_width_pdet_t8": float(pdet_t8_w[i_m, :, i_a].min()),
                    "mean_pdet_p99": float(pdet_p99_w[i_m, :, i_a].mean()),
                    "worst_width_pdet_p99": float(pdet_p99_w[i_m, :, i_a].min()),
                }
            )
    print(f"[exp3] scale-invariance sweep done in {time.perf_counter() - t0:.1f}s", flush=True)
    return rows


def _write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--noise-streams", type=int, default=65536)
    parser.add_argument("--fine-trials", type=int, default=2048)
    parser.add_argument("--scale-trials", type=int, default=1024)
    parser.add_argument("--boot", type=int, default=400)
    args = parser.parse_args()

    t_all = time.perf_counter()
    args.out.mkdir(parents=True, exist_ok=True)

    # 0. Operational DP calibration at eta=8.0, delta=1.0
    eta8_calib = calibrate_eta8_dp(eta=8.0, delta=1.0, seed=42)
    (args.out / "calibrated_eta8_banks.json").write_text(json.dumps(eta8_calib, indent=2) + "\n")

    methods = build_methods(eta8_calib)

    # 1. Equal-FAR p99 noise thresholds + gate white-noise flag rate
    p99_map, noise_rows = run_noise_thresholds(methods, args.noise_streams, SEED_NOISE, n_boot=args.boot)
    _write_csv(args.out / "noise_p99_thresholds.csv", noise_rows)

    # 2. Pinned A_90 / Q_90 on every width with paired bootstrap 95% CIs
    fine_widths = list(range(1, WMAX + 1))
    summary_rows, per_width_rows = run_fine_refinement(
        methods, p99_map, fine_widths, args.fine_trials, SEED_FINE, n_boot=args.boot
    )
    _write_csv(args.out / "sensitivity_summary.csv", summary_rows)
    _write_csv(args.out / "sensitivity_a90_per_width.csv", per_width_rows)

    # 3. Scale-invariance disclosure (A/T in [0.75, 2.5])
    scale_rows = run_scale_invariance(methods, p99_map, fine_widths, args.scale_trials, SEED_SCALE)
    _write_csv(args.out / "sensitivity_snr_vs_amp.csv", scale_rows)

    print(f"\n=== Sensitivity Summary (total elapsed {time.perf_counter() - t_all:.1f}s) ===")
    print(
        f"{'Method':38s} {'p99':>6s}  {'Q90(T=8)':>17s} {'w_T8':>4s} {'Q^1.5':>6s}  "
        f"{'Q90(p99)':>17s} {'w_p99':>5s}"
    )
    for r in summary_rows:
        # The T = 8 gate has no p99 estimand (empty fields).
        p99 = "" if r["p99_threshold"] == "" else (
            f"{float(r['q90_p99']):.4f} [{float(r['q90_p99_ci95_lo']):.4f},{float(r['q90_p99_ci95_hi']):.4f}] "
            f"{int(r['worst_width_p99']):5d}"
        )
        p99_thr = "" if r["p99_threshold"] == "" else f"{float(r['p99_threshold']):6.3f}"
        print(
            f"{r['method']!s:38s} {p99_thr:>6s}  "
            f"{float(r['q90_t8']):.4f} [{float(r['q90_t8_ci95_lo']):.4f},{float(r['q90_t8_ci95_hi']):.4f}] "
            f"{int(r['worst_width_t8']):4d} {float(r['q90_t8_eucl_vol']):6.3f}  {p99}"
        )
    print(f"\nwrote outputs to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
