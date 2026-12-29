"""Rectangular-box bias calibration: the (width, snr, bias) success cube and the bias banks.

The injected SNR and the success tolerance form the operator's detection scenario (PSR,
FRB, ...), so bias banks are selected separately for every scenario from that scenario's own
``(width, bias)`` success slice; nothing is collapsed over scenarios. The products are keyed by
the scenario's injected SNR.

The same trials also give, for every factor in ``config.decimation_factors``, the success table
of a Kadane pass on the stream decimated by that factor, from which the decimated bank is
selected: one bias on the stream for the narrow widths and one on the decimated stream for the
wide widths.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from statistics_config import DEFAULT_CONFIG, FIGURE_K, RectangularStatisticsConfig, Row, snr_index
from statistics_search import (
    kadane_decimated_single_bias_snrs,
    kadane_single_bias_snrs,
    recovery_threshold,
    rectangular_trial,
)

BiasBank = dict[str, np.ndarray | list[tuple[int, int]] | float]
BiasBanks = dict[float, dict[int, BiasBank]]  # calibration snr_inj -> K -> bank
DecimatedBanks = dict[int, dict[float, BiasBank]]  # decimation factor -> calibration snr_inj -> bank


@dataclass(frozen=True)
class RectangularCalibration:
    """All calibration products needed for the CSVs and figures."""

    config: RectangularStatisticsConfig
    width_grid: np.ndarray
    snr_grid: np.ndarray
    bias_grid: np.ndarray
    success_cube: np.ndarray  # (n_widths, n_snr, n_biases) single-bias success rate
    success_trials: np.ndarray  # (n_widths, n_snr, n_trials, n_biases) per-trial success
    boxcar_snrs: np.ndarray  # (n_widths, n_snr, n_trials) dense reference SNR
    kadane_snrs: np.ndarray  # (n_widths, n_snr, n_trials, n_biases) re-scored Kadane SNR
    draws: np.ndarray  # (n_widths, n_snr, n_trials) injection draws behind each accepted trial
    bias_sets: BiasBanks
    # the same trials searched by one Kadane pass on the stream decimated by each factor
    decimated_success_cube: dict[int, np.ndarray]  # factor -> (n_widths, n_snr, n_biases)
    decimated_success_trials: dict[int, np.ndarray]  # factor -> (n_widths, n_snr, n_trials, n_biases)
    decimated_kadane_snrs: dict[int, np.ndarray]  # factor -> (n_widths, n_snr, n_trials, n_biases)
    decimated_banks: DecimatedBanks  # factor -> calibration snr_inj -> full-plus-decimated bank

    def threshold(self, snr_inj: float) -> float:
        """Success threshold of the scenario injected at ``snr_inj``: ``eta - delta``."""
        return recovery_threshold(float(snr_inj), self.config.margin(snr_inj))


def build_calibration(config: RectangularStatisticsConfig = DEFAULT_CONFIG) -> RectangularCalibration:
    """Run the deterministic calibration and select the bias banks."""
    widths, snrs, biases = config.widths, config.snrs, config.biases
    rng = np.random.default_rng(config.seed)
    n_widths, n_snrs, n_biases, n_trials = len(widths), len(snrs), len(biases), config.trials_per_cell

    success_trials = np.zeros((n_widths, n_snrs, n_trials, n_biases), dtype=np.bool_)
    boxcar_snrs = np.zeros((n_widths, n_snrs, n_trials), dtype=np.float32)
    kadane_snrs = np.zeros((n_widths, n_snrs, n_trials, n_biases), dtype=np.float32)
    draws = np.zeros((n_widths, n_snrs, n_trials), dtype=np.int64)
    factors = tuple(int(f) for f in config.decimation_factors)
    decimated_success_trials = {f: np.zeros_like(success_trials) for f in factors}
    decimated_kadane_snrs = {f: np.zeros_like(kadane_snrs) for f in factors}

    for i_width, width in enumerate(widths):
        print(f"calibrating width {int(width)} ({i_width + 1}/{n_widths})", flush=True)
        for i_snr, snr_inj in enumerate(snrs):
            threshold = recovery_threshold(float(snr_inj), config.margin(float(snr_inj)))
            for i_trial in range(n_trials):
                signal, snr_boxcar, n_draws = rectangular_trial(
                    width=int(width), snr_inj=float(snr_inj), rng=rng, config=config
                )
                snrs_kadane = kadane_single_bias_snrs(signal, biases)
                success_trials[i_width, i_snr, i_trial, :] = snrs_kadane >= threshold
                boxcar_snrs[i_width, i_snr, i_trial] = np.float32(snr_boxcar)
                kadane_snrs[i_width, i_snr, i_trial, :] = snrs_kadane
                draws[i_width, i_snr, i_trial] = n_draws
                for f in factors:
                    snrs_decimated = kadane_decimated_single_bias_snrs(signal, biases, f)
                    decimated_success_trials[f][i_width, i_snr, i_trial, :] = snrs_decimated >= threshold
                    decimated_kadane_snrs[f][i_width, i_snr, i_trial, :] = snrs_decimated

    success_cube = success_trials.mean(axis=2, dtype=np.float64)
    bias_sets = select_rectangular_bias_banks(
        success_cube=success_cube,
        success_trials=success_trials,
        snr_grid=snrs,
        biases=biases,
        k_values=config.k_values,
    )
    decimated_success_cube = {f: t.mean(axis=2, dtype=np.float64) for f, t in decimated_success_trials.items()}
    return RectangularCalibration(
        config=config,
        width_grid=widths,
        snr_grid=snrs,
        bias_grid=biases,
        success_cube=success_cube,
        success_trials=success_trials,
        boxcar_snrs=boxcar_snrs,
        kadane_snrs=kadane_snrs,
        draws=draws,
        bias_sets=bias_sets,
        decimated_success_cube=decimated_success_cube,
        decimated_success_trials=decimated_success_trials,
        decimated_kadane_snrs=decimated_kadane_snrs,
        decimated_banks={
            f: select_decimated_banks(
                success_cube=success_cube,
                decimated_success_cube=decimated_success_cube[f],
                success_trials=success_trials,
                decimated_success_trials=decimated_success_trials[f],
                snr_grid=snrs,
                biases=biases,
                factor=f,
            )
            for f in factors
        },
    )


def select_rectangular_bias_banks(
    *,
    success_cube: np.ndarray,
    success_trials: np.ndarray | None,
    snr_grid: np.ndarray,
    biases: np.ndarray,
    k_values: tuple[int, ...],
) -> BiasBanks:
    """Select one contiguous-width bias bank per (calibration SNR, K).

    Each calibration SNR is served from its own slice ``success_cube[:, i_snr, :]``; there is
    no collapse over SNR. When ``success_trials`` is given, every bank is also evaluated as a
    whole (best bias per trial) on the trials of *every* calibration SNR, so the bank's
    behaviour away from the SNR it was tuned for is recorded alongside its own-SNR score
    (``cross_cell_success_rates`` has shape ``(n_widths, n_snr)``).
    """
    snrs = np.asarray(snr_grid, dtype=np.float64)
    bias_sets: BiasBanks = {}
    for i_snr, snr_inj in enumerate(snrs):
        width_bias_success = success_cube[:, i_snr, :]
        banks_for_snr: dict[int, BiasBank] = {}
        for k in k_values:
            bias_indices, ranges, recalls = _select_width_buckets(width_bias_success, k)
            bank: BiasBank = {
                "snr_inj": float(snr_inj),
                "bias_indices": bias_indices.astype(np.int64),
                "biases": biases[bias_indices].astype(np.float32),
                "ranges": ranges,
                "recalls": recalls.astype(np.float32),
                "selection_score": float(np.min(recalls)),
            }
            if success_trials is not None:
                cross = _bank_cell_success(success_trials, bias_indices)
                own = cross[:, i_snr]
                bank["cross_cell_success_rates"] = cross
                bank["cell_success_rates"] = own
                bank["overall_success_rate"] = float(np.mean(own))
                bank["median_cell_success_rate"] = float(np.median(own))
                bank["worst_cell_success_rate"] = float(np.min(own))
            banks_for_snr[int(k)] = bank
        bias_sets[float(snr_inj)] = banks_for_snr
    return bias_sets


def select_decimated_banks(
    *,
    success_cube: np.ndarray,
    decimated_success_cube: np.ndarray,
    success_trials: np.ndarray | None,
    decimated_success_trials: np.ndarray | None,
    snr_grid: np.ndarray,
    biases: np.ndarray,
    factor: int,
) -> dict[float, BiasBank]:
    """Select one full-plus-decimated bank per calibration SNR.

    The rule is that of the ``K = 2`` bank with the second bucket read from the decimated table:
    the width axis is split in two, the narrow bucket takes the stream bias with the best worst
    success over its widths, the wide bucket the decimated-stream bias with the best worst success
    over its widths, and the split maximizes the worse of the two bucket scores (smallest split
    and smallest bias on ties, as in :func:`_select_width_buckets`). ``biases`` of the bank is
    ``[stream bias, decimated bias]``. With per-trial tables the bank is also evaluated as a
    whole (a trial succeeds if either pass does) on every calibration SNR, as for the K banks.
    """
    n_widths = success_cube.shape[0]
    if n_widths < 2:
        msg = f"the decimated bank needs at least 2 widths to split, got {n_widths}"
        raise ValueError(msg)
    banks: dict[float, BiasBank] = {}
    for i_snr, snr_inj in enumerate(np.asarray(snr_grid, dtype=np.float64)):
        stream_table = success_cube[:, i_snr, :]
        decimated_table = decimated_success_cube[:, i_snr, :]
        # narrow[s]: widths 0..s-1 on the stream; wide[s]: widths s..n-1 on the decimated stream
        narrow = np.minimum.accumulate(stream_table, axis=0)
        wide = np.minimum.accumulate(decimated_table[::-1], axis=0)[::-1]
        best_split, best_score = 0, -1.0
        for split in range(1, n_widths):
            score = min(float(narrow[split - 1].max()), float(wide[split].max()))
            if score > best_score:
                best_split, best_score = split, score
        bias_indices = np.asarray(
            [int(np.argmax(narrow[best_split - 1])), int(np.argmax(wide[best_split]))], dtype=np.int64
        )
        recalls = np.asarray(
            [narrow[best_split - 1, bias_indices[0]], wide[best_split, bias_indices[1]]], dtype=np.float64
        )
        bank: BiasBank = {
            "snr_inj": float(snr_inj),
            "decimation_factor": int(factor),
            "bias_indices": bias_indices,
            "biases": biases[bias_indices].astype(np.float32),
            "ranges": [(0, best_split - 1), (best_split, n_widths - 1)],
            "recalls": recalls.astype(np.float32),
            "selection_score": float(np.min(recalls)),
        }
        if success_trials is not None and decimated_success_trials is not None:
            either = success_trials[..., bias_indices[0]] | decimated_success_trials[..., bias_indices[1]]
            cross = either.mean(axis=2, dtype=np.float64)
            own = cross[:, i_snr]
            bank["cross_cell_success_rates"] = cross
            bank["cell_success_rates"] = own
            bank["overall_success_rate"] = float(np.mean(own))
            bank["median_cell_success_rate"] = float(np.median(own))
            bank["worst_cell_success_rate"] = float(np.min(own))
        banks[float(snr_inj)] = bank
    return banks


def bias_bank(calibration: RectangularCalibration, snr_inj: float, k: int) -> BiasBank:
    """Return the K-bias bank calibrated at ``snr_inj``."""
    key = float(calibration.snr_grid[snr_index(calibration.snr_grid, snr_inj)])
    return calibration.bias_sets[key][int(k)]


def decimated_bank(calibration: RectangularCalibration, snr_inj: float, factor: int) -> BiasBank:
    """Return the full-plus-decimated bank of decimation ``factor`` calibrated at ``snr_inj``."""
    key = float(calibration.snr_grid[snr_index(calibration.snr_grid, snr_inj)])
    return calibration.decimated_banks[int(factor)][key]


def figure_bias_set(calibration: RectangularCalibration) -> BiasBank:
    """The design-SNR bank drawn on the calibration figure (``K = FIGURE_K`` when calibrated)."""
    k_values = calibration.config.k_values
    k = FIGURE_K if FIGURE_K in k_values else max(k_values)
    return bias_bank(calibration, calibration.config.design_snr, k)


def rectangular_calibration_success_rows(calibration: RectangularCalibration) -> list[Row]:
    """CSV rows of the full width/SNR/bias success table."""
    rows: list[Row] = []
    n_trials = calibration.config.trials_per_cell
    for i_width, width in enumerate(calibration.width_grid):
        for i_snr, snr_inj in enumerate(calibration.snr_grid):
            threshold = calibration.threshold(float(snr_inj))
            boxcar_values = calibration.boxcar_snrs[i_width, i_snr, :]
            acceptance = n_trials / float(calibration.draws[i_width, i_snr, :].sum())
            for i_bias, bias in enumerate(calibration.bias_grid):
                kadane_values = calibration.kadane_snrs[i_width, i_snr, :, i_bias]
                success_rate = float(calibration.success_cube[i_width, i_snr, i_bias])
                rows.append(
                    {
                        "width": int(width),
                        "scenario": calibration.config.scenario(float(snr_inj)).name,
                        "snr_inj": float(snr_inj),
                        "threshold_snr": threshold,
                        "bias_index": int(i_bias),
                        "bias": float(bias),
                        "n_trials": n_trials,
                        "acceptance_fraction": acceptance,
                        "n_recovered": int(round(success_rate * n_trials)),
                        "success_rate": success_rate,
                        "mean_boxcar_snr": float(np.mean(boxcar_values)),
                        "median_boxcar_snr": float(np.median(boxcar_values)),
                        "mean_kadane_snr": float(np.mean(kadane_values)),
                        "median_kadane_snr": float(np.median(kadane_values)),
                    }
                )
    return rows


def selected_bias_bucket_rows(calibration: RectangularCalibration) -> list[Row]:
    """CSV rows of each selected contiguous-width bucket, per calibration SNR and K."""
    rows: list[Row] = []
    for snr_inj in calibration.snr_grid:
        for k in calibration.config.k_values:
            selected = bias_bank(calibration, float(snr_inj), int(k))
            bucket_items = sorted(
                zip(
                    selected["ranges"],
                    selected["bias_indices"],
                    selected["biases"],
                    selected["recalls"],
                    strict=True,
                ),
                key=lambda item: item[0][0],
            )
            for bucket_index, ((start, end), bias_index, bias, recovery) in enumerate(bucket_items, start=1):
                rows.append(
                    {
                        "scenario": calibration.config.scenario(float(snr_inj)).name,
                        "snr_inj": float(snr_inj),
                        "k": int(k),
                        "bucket_index": int(bucket_index),
                        "width_index_start": int(start),
                        "width_index_end": int(end),
                        "width_start": int(calibration.width_grid[start]),
                        "width_end": int(calibration.width_grid[end]),
                        "selected_bias_index": int(bias_index),
                        "selected_bias": float(bias),
                        "bucket_success_rate": float(recovery),
                    }
                )
    return rows


def decimated_bank_rows(calibration: RectangularCalibration) -> list[Row]:
    """CSV rows of the two buckets of each full-plus-decimated bank, with the whole-bank recovery."""
    rows: list[Row] = []
    for factor in sorted(calibration.decimated_banks):
        rows.extend(_decimated_bank_rows(calibration, factor))
    return rows


def _decimated_bank_rows(calibration: RectangularCalibration, factor: int) -> list[Row]:
    rows: list[Row] = []
    for snr_inj in calibration.snr_grid:
        bank = decimated_bank(calibration, float(snr_inj), factor)
        items = zip(
            ("stream", "decimated"), bank["ranges"], bank["bias_indices"], bank["biases"], bank["recalls"], strict=True
        )
        for bucket_index, (stream, (start, end), bias_index, bias, recovery) in enumerate(items, start=1):
            rows.append(
                {
                    "width_max": int(calibration.config.width_max),
                    "scenario": calibration.config.scenario(float(snr_inj)).name,
                    "snr_inj": float(snr_inj),
                    "decimation_factor": int(factor),
                    "bucket_index": bucket_index,
                    "stream": stream,
                    "width_index_start": int(start),
                    "width_index_end": int(end),
                    "width_start": int(calibration.width_grid[start]),
                    "width_end": int(calibration.width_grid[end]),
                    "selected_bias_index": int(bias_index),
                    "selected_bias": float(bias),
                    "bucket_success_rate": float(recovery),
                    "overall_success_rate": float(bank["overall_success_rate"]),
                    "worst_cell_success_rate": float(bank["worst_cell_success_rate"]),
                }
            )
    return rows


def bias_count_success_rows(calibration: RectangularCalibration) -> list[Row]:
    """Whole-bank recovery versus K for every (calibration SNR, evaluation SNR) pair.

    Rows with ``matched == 1`` evaluate a bank on the trials of the SNR it was calibrated
    for; the other rows show how that same bank fares on the other calibration SNRs.
    """
    rows: list[Row] = []
    n_widths = len(calibration.width_grid)
    trials = calibration.config.trials_per_cell
    for i_cal, cal_snr in enumerate(calibration.snr_grid):
        for k in calibration.config.k_values:
            selected = bias_bank(calibration, float(cal_snr), int(k))
            cross = np.asarray(selected["cross_cell_success_rates"], dtype=np.float64)
            for i_eval, eval_snr in enumerate(calibration.snr_grid):
                cell_success = cross[:, i_eval]
                rows.append(
                    {
                        "calibration_scenario": calibration.config.scenario(float(cal_snr)).name,
                        "calibration_snr_inj": float(cal_snr),
                        "k": int(k),
                        "eval_scenario": calibration.config.scenario(float(eval_snr)).name,
                        "eval_snr_inj": float(eval_snr),
                        "matched": int(i_eval == i_cal),
                        "n_widths": n_widths,
                        "trials_per_cell": trials,
                        "n_cells": n_widths,
                        "n_trials": int(n_widths * trials),
                        "overall_success_rate": float(np.mean(cell_success)),
                        "median_cell_success_rate": float(np.median(cell_success)),
                        "worst_cell_success_rate": float(np.min(cell_success)),
                        "worst_width": int(calibration.width_grid[int(np.argmin(cell_success))]),
                        "selection_score": float(selected["selection_score"]),
                    }
                )
    return rows


def _select_width_buckets(
    width_bias_success: np.ndarray,
    k: int,
) -> tuple[np.ndarray, list[tuple[int, int]], np.ndarray]:
    """Partition the width axis into ``k`` contiguous buckets maximizing the worst bucket score.

    ``width_bias_success`` is the ``(width, bias)`` success table of one calibration SNR. The
    bucket score is the best worst-over-widths success of a single bias (Appendix C of the
    manuscript); the recursion maximizes the minimum bucket score.
    """
    n_widths = width_bias_success.shape[0]
    if k < 1 or k > n_widths:
        msg = f"k must be between 1 and {n_widths}, got {k}"
        raise ValueError(msg)

    peak = np.zeros((n_widths, n_widths), dtype=np.float64)
    bidx = np.zeros((n_widths, n_widths), dtype=np.int64)
    for i in range(n_widths):
        running_min = width_bias_success[i].copy()
        for j in range(i, n_widths):
            running_min = np.minimum(running_min, width_bias_success[j])
            best_bias = int(np.argmax(running_min))
            peak[i, j] = running_min[best_bias]
            bidx[i, j] = best_bias

    best = np.full((k + 1, n_widths + 1), -1.0, dtype=np.float64)
    parent = np.full((k + 1, n_widths + 1), -1, dtype=np.int64)
    best[0, 0] = 1.0
    for kk in range(1, k + 1):
        for end in range(1, n_widths + 1):
            for split in range(end):
                if best[kk - 1, split] < 0:
                    continue
                bucket_recall = peak[split, end - 1]
                worst = min(best[kk - 1, split], bucket_recall)
                if worst > best[kk, end]:
                    best[kk, end] = worst
                    parent[kk, end] = split

    if best[k, n_widths] < 0:
        msg = f"Could not partition {n_widths} widths into {k} buckets"
        raise RuntimeError(msg)

    ranges: list[tuple[int, int]] = []
    cur = n_widths
    for kk in range(k, 0, -1):
        prev = int(parent[kk, cur])
        ranges.append((prev, cur - 1))
        cur = prev
    ranges.reverse()

    bias_indices = np.asarray([bidx[start, end] for start, end in ranges], dtype=np.int64)
    recalls = np.asarray([peak[start, end] for start, end in ranges], dtype=np.float64)
    return bias_indices, ranges, recalls


def _bank_cell_success(success_trials: np.ndarray, bias_indices: np.ndarray) -> np.ndarray:
    """Whole-bank (best bias per trial) success per ``(width, snr)`` cell."""
    selected_trials = success_trials[:, :, :, bias_indices]
    return np.any(selected_trials, axis=3).mean(axis=2, dtype=np.float64)
