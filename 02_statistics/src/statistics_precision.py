"""Precision check: the float32-accumulation Kadane kernels against the exact float64 ones.

The timing uses the float32 kernels of :mod:`kadane_core.simd` where they are faster. They re-score
every candidate window on the stream, so their result is always the true SNR of a real window and
stays one-sided; what float32 can change is *which* window a near-tie picks. This experiment
measures that on fresh injections (seed 4246, 64 trials per (width, scenario) cell): the trials of
a cell form one stream-interleaved block, and every matched Kadane bank runs on it in float64
(equal to the scalar oracle, asserted in the tests) and in float32.

Per (method, scenario): the fraction of trials with the identical window, the float32 - float64
SNR differences, the McNemar counts of the success rule (``b``: float64 succeeds and float32 fails,
``c``: the reverse) with the exact two-sided binomial p-value, the change in recovery and in the
mean paired ratio to the dense reference, and the count of results above that reference for both
precisions (it spans widths up to ``width_max``, and Kadane may return a wider window, in float64
as in float32). The adoption rule for the run-time headline: ``p > 0.01``, ``|delta recovery| < 1e-3``
and ``|delta mean ratio| < 1e-3`` in every scenario.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from kadane_core import (
    interleave_streams,
    kadane_bias_snr_decimate_interleaved,
    kadane_bias_snr_decimate_interleaved_f32,
    kadane_bias_snr_interleaved,
    kadane_bias_snr_interleaved_f32,
)

from statistics_calibration import RectangularCalibration, bias_bank, decimated_bank
from statistics_config import Row
from statistics_search import rectangular_trial

PRECISION_SEED = 4246
PRECISION_TRIALS_PER_CELL = 64
PRECISION_K_VALUES = (1, 2, 3)
P_MIN = 0.01  # adoption: McNemar p above this ...
DELTA_MAX = 1e-3  # ... and |delta recovery|, |delta mean ratio| below this


@dataclass(frozen=True)
class PrecisionCheck:
    """Paired float64 / float32 outcomes of the matched Kadane banks on the same trials."""

    methods: tuple[str, ...]
    snr_grid: np.ndarray
    width_grid: np.ndarray
    exact_snrs: np.ndarray  # (n_methods, n_widths, n_snr, n_trials)
    fast_snrs: np.ndarray
    same_window: np.ndarray  # bool, same shape
    reference_snrs: np.ndarray  # (n_widths, n_snr, n_trials) dense boxcar
    thresholds: np.ndarray  # (n_snr,) eta - delta


def _methods(calibration: RectangularCalibration) -> list[tuple[str, int, int]]:
    """(name, K or 0, decimation factor or 0) of every matched Kadane bank checked."""
    out = [(f"kadane_K{k}", k, 0) for k in PRECISION_K_VALUES]
    out += [(f"kadane_K1_decimate{f}", 0, f) for f in sorted(calibration.decimated_banks)]
    return out


def run_precision_check(
    calibration: RectangularCalibration,
    *,
    trials_per_cell: int = PRECISION_TRIALS_PER_CELL,
    seed: int = PRECISION_SEED,
) -> PrecisionCheck:
    """Run the matched banks in float64 and float32 on the same fresh trials (linear streams only)."""
    config = calibration.config
    widths, snrs = config.widths, config.snrs
    methods = _methods(calibration)
    rng = np.random.default_rng(seed)
    shape = (len(methods), len(widths), len(snrs), trials_per_cell)
    exact_snrs = np.zeros(shape, dtype=np.float64)
    fast_snrs = np.zeros(shape, dtype=np.float64)
    same_window = np.zeros(shape, dtype=np.bool_)
    reference = np.zeros((len(widths), len(snrs), trials_per_cell), dtype=np.float64)
    for i_width, width in enumerate(widths):
        print(f"precision check: width {int(width)} ({i_width + 1}/{len(widths)})", flush=True)
        for i_snr, snr_inj in enumerate(snrs):
            rows = np.empty((trials_per_cell, config.nbins), dtype=np.float32)
            for i_trial in range(trials_per_cell):
                rows[i_trial], reference[i_width, i_snr, i_trial], _ = rectangular_trial(
                    width=int(width), snr_inj=float(snr_inj), rng=rng, config=config
                )
            block = interleave_streams(rows)
            for i_method, (_, k, factor) in enumerate(methods):
                if k:
                    biases = np.ascontiguousarray(bias_bank(calibration, float(snr_inj), k)["biases"], dtype=np.float32)
                    exact = kadane_bias_snr_interleaved(block, biases)
                    fast = kadane_bias_snr_interleaved_f32(block, biases)
                else:
                    bias, decimated_bias = (float(b) for b in decimated_bank(calibration, float(snr_inj), factor)["biases"])
                    exact = kadane_bias_snr_decimate_interleaved(block, bias, decimated_bias, factor)
                    fast = kadane_bias_snr_decimate_interleaved_f32(block, bias, decimated_bias, factor)
                exact_snrs[i_method, i_width, i_snr] = exact[0]
                fast_snrs[i_method, i_width, i_snr] = fast[0]
                same_window[i_method, i_width, i_snr] = (exact[1] == fast[1]) & (exact[2] == fast[2])
    return PrecisionCheck(
        methods=tuple(m[0] for m in methods),
        snr_grid=snrs,
        width_grid=widths,
        exact_snrs=exact_snrs,
        fast_snrs=fast_snrs,
        same_window=same_window,
        reference_snrs=reference,
        thresholds=np.asarray([calibration.threshold(float(s)) for s in snrs]),
    )


def mcnemar_p(b: int, c: int) -> float:
    """Exact two-sided McNemar p-value: the binomial test of ``b`` against ``c`` at one half."""
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2.0**n
    return float(min(1.0, 2.0 * tail))


def precision_rows(check: PrecisionCheck, scenario_of) -> list[Row]:
    """One row per (method, scenario): agreement, SNR differences, McNemar, recovery and ratio."""
    rows: list[Row] = []
    for i_method, method in enumerate(check.methods):
        for i_snr, snr_inj in enumerate(check.snr_grid):
            exact = check.exact_snrs[i_method, :, i_snr].ravel()
            fast = check.fast_snrs[i_method, :, i_snr].ravel()
            reference = check.reference_snrs[:, i_snr].ravel()
            threshold = float(check.thresholds[i_snr])
            ok_exact, ok_fast = exact >= threshold, fast >= threshold
            b = int(np.sum(ok_exact & ~ok_fast))
            c = int(np.sum(~ok_exact & ok_fast))
            delta = fast - exact
            p = mcnemar_p(b, c)
            d_recovery = float(ok_fast.mean() - ok_exact.mean())
            d_ratio = float((fast / reference).mean() - (exact / reference).mean())
            rows.append(
                {
                    "method": method,
                    "scenario": scenario_of(float(snr_inj)),
                    "snr_inj": float(snr_inj),
                    "threshold_snr": threshold,
                    "n_trials": int(exact.size),
                    "same_window_fraction": float(check.same_window[i_method, :, i_snr].mean()),
                    "delta_snr_min": float(delta.min()),
                    "delta_snr_median": float(np.median(delta)),
                    "delta_snr_max": float(delta.max()),
                    "mcnemar_b_exact_only": b,
                    "mcnemar_c_float32_only": c,
                    "mcnemar_p": p,
                    "recovery_float64": float(ok_exact.mean()),
                    "recovery_float32": float(ok_fast.mean()),
                    "delta_recovery": d_recovery,
                    "mean_ratio_float64": float((exact / reference).mean()),
                    "mean_ratio_float32": float((fast / reference).mean()),
                    "delta_mean_ratio": d_ratio,
                    # the reference spans widths 1..width_max; Kadane may return a wider window
                    "above_reference_float64": int(np.sum(exact > reference + 1e-4)),
                    "above_reference_float32": int(np.sum(fast > reference + 1e-4)),
                    "adopt": int(p > P_MIN and abs(d_recovery) < DELTA_MAX and abs(d_ratio) < DELTA_MAX),
                }
            )
    return rows
