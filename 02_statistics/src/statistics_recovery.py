"""Paired recovery experiments on fresh rectangular injections.

Every method scores the *same* injection, so ratios to the dense boxcar reference are paired
(:func:`run_bank_recovery`):

* width-bank comparison -- dense boxcar (reference), Heimdall-style power-of-two bank,
  FREDDA-style consecutive bank, the decimated power-of-two search (the same widths, each
  tested only at the starts of its own grid because the stream is halved between widths),
  the calibrated Kadane banks for K=1..4, and the decimated Kadane banks (one bias on the
  stream, one on the stream decimated by each factor of ``config.decimation_factors``), and last
  the riptide-style geometric bank (``geometric_ratio``). The
  Kadane banks are *matched*: in each scenario they use the bank calibrated for that scenario,
  which is what an operator running it would deploy.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from kadane_core import (
    generate_consecutive_width_trials,
    generate_geometric_width_trials,
    generate_power2_width_trials,
    kadane_bias_snr,
    kadane_bias_snr_decimate,
    single_pulse_snr_decimate,
    single_pulse_snr_prefix,
)

from statistics_calibration import RectangularCalibration, bias_bank, decimated_bank
from statistics_config import (
    DEFAULT_EXPERIMENTS,
    RecoveryExperimentsConfig,
    RectangularStatisticsConfig,
    Row,
)
from statistics_search import recovery_threshold, rectangular_trial


@dataclass(frozen=True)
class MethodBank:
    """One search method: the dense reference, a boxcar width bank, the decimated power-of-two
    search, a Kadane bias bank or the decimated Kadane bank.

    A *matched* Kadane bank carries one bias array per entry of the run's SNR grid in
    ``snr_trials`` (the bank calibrated at that SNR); every other method uses ``trials``.
    ``passes`` states the cost when it is not one linear pass per trial. A decimated Kadane bank
    (``kadane_decimate``) holds ``[stream bias, decimated bias]`` and its ``decimation_factor``.
    """

    name: str
    kind: str  # "reference" | "boxcar" | "decimate" | "kadane" | "kadane_decimate"
    trials: np.ndarray  # int64 widths (boxcar, decimate) or float32 biases (kadane, kadane_decimate)
    snr_trials: tuple[np.ndarray, ...] | None = None
    calibration_label: str = ""  # "" for boxcars, "matched" for Kadane banks
    passes: float | None = None  # cost in equivalent linear passes; None = one pass per trial
    decimation_factor: int = 0  # kadane_decimate only

    @property
    def n_passes(self) -> float:
        """Cost of the method in O(N) linear passes: its widths or biases unless ``passes`` is set.

        An integer except for the decimated Kadane bank, whose ``1 + 1/factor`` Kadane updates per
        sample are not a whole number of passes.
        """
        return int(len(self.trials)) if self.passes is None else self.passes

    def trials_at(self, i_snr: int) -> np.ndarray:
        """Trials used at evaluation-SNR index ``i_snr``."""
        return self.trials if self.snr_trials is None else self.snr_trials[i_snr]


@dataclass(frozen=True)
class BankRecovery:
    """Paired SNR outcomes of several methods on the same injections."""

    experiment: str
    banks: tuple[MethodBank, ...]
    width_grid: np.ndarray
    snr_grid: np.ndarray
    n_trials: int
    config: RectangularStatisticsConfig  # the scenarios: each injected SNR's success tolerance
    method_snrs: np.ndarray  # (n_banks, n_widths, n_snr, n_trials)
    reference_snrs: np.ndarray  # (n_widths, n_snr, n_trials) dense boxcar
    draws: np.ndarray  # (n_widths, n_snr, n_trials) injection draws behind each accepted trial

    def success_threshold(self, snr_inj: float) -> float:
        """Success threshold of the scenario injected at ``snr_inj``, ``eta - delta``."""
        return recovery_threshold(float(snr_inj), self.config.margin(float(snr_inj)))

    def scenario_name(self, snr_inj: float) -> str:
        """Name of the scenario injected at ``snr_inj``."""
        return self.config.scenario(float(snr_inj)).name


def method_banks(
    calibration: RectangularCalibration,
    k_values: tuple[int, ...],
    *,
    consecutive_max: int,
    boxcar_banks: bool = True,
    geometric_ratio: float | None = None,
) -> list[MethodBank]:
    """Dense reference, optional sparse boxcar banks (power-of-two, consecutive, decimated
    power-of-two), the Kadane banks and the decimated Kadane banks.

    One *matched* bank ``kadane_K{k}`` is added per K, whose biases follow the evaluation
    scenario (the evaluation grid must be the calibration grid), then one matched
    ``kadane_K1_decimate{f}`` per decimation factor. With ``geometric_ratio`` (and the boxcar
    banks) the geometric bank ``boxcar_geometric{ratio}_max{width_max}`` comes last.
    """
    config = calibration.config
    banks = [MethodBank("boxcar_dense", "reference", config.widths)]
    if boxcar_banks:
        power2 = np.ascontiguousarray(generate_power2_width_trials(config.width_max), dtype=np.int64)
        banks.append(MethodBank(f"boxcar_power2_max{config.width_max}", "boxcar", power2))
        banks.append(
            MethodBank(
                f"boxcar_consecutive_max{consecutive_max}",
                "boxcar",
                np.ascontiguousarray(generate_consecutive_width_trials(consecutive_max), dtype=np.int64),
            )
        )
        # the power-of-two widths once more, each tested only at the starts of its own grid because
        # the stream is halved between widths: N + N/2 + ... < 2N samples visited, counted as 2 passes
        banks.append(MethodBank(f"boxcar_power2_decimate_max{config.width_max}", "decimate", power2, passes=2))
    for k in k_values:
        per_snr = tuple(_bank_biases(calibration, float(s), int(k)) for s in calibration.snr_grid)
        banks.append(
            MethodBank(f"kadane_K{int(k)}", "kadane", per_snr[0], snr_trials=per_snr, calibration_label="matched")
        )
    for factor in sorted(calibration.decimated_banks):
        per_snr = tuple(_decimated_biases(calibration, float(s), factor) for s in calibration.snr_grid)
        banks.append(
            MethodBank(
                f"kadane_K1_decimate{factor}",
                "kadane_decimate",
                per_snr[0],
                snr_trials=per_snr,
                calibration_label="matched",
                passes=round(1.0 + 1.0 / factor, 4),  # one read of the stream, 1 + 1/factor Kadane updates per sample
                decimation_factor=factor,
            )
        )
    if boxcar_banks and geometric_ratio is not None:
        # riptide-style geometric widths, appended last so every other bank keeps its
        # rows and their order in the CSVs
        geometric = np.ascontiguousarray(
            generate_geometric_width_trials(config.width_max, geometric_ratio), dtype=np.int64
        )
        banks.append(
            MethodBank(f"boxcar_geometric{_ratio_tag(geometric_ratio)}_max{config.width_max}", "boxcar", geometric)
        )
    return banks


def _ratio_tag(ratio: float) -> str:
    """``1.5`` -> ``"1p5"``: a width ratio spelled for a bank name."""
    return f"{ratio:g}".replace(".", "p")


def _bank_biases(calibration: RectangularCalibration, snr_inj: float, k: int) -> np.ndarray:
    return np.ascontiguousarray(bias_bank(calibration, snr_inj, k)["biases"], dtype=np.float32)


def _decimated_biases(calibration: RectangularCalibration, snr_inj: float, factor: int) -> np.ndarray:
    return np.ascontiguousarray(decimated_bank(calibration, snr_inj, factor)["biases"], dtype=np.float32)


def run_bank_recovery(
    *,
    banks: list[MethodBank],
    snr_grid: np.ndarray,
    trials_per_cell: int,
    seed: int,
    experiment: str,
    config: RectangularStatisticsConfig,
) -> BankRecovery:
    """Score every method on the same fresh rectangular injections."""
    widths = config.widths
    snrs = np.asarray(snr_grid, dtype=np.float64)
    rng = np.random.default_rng(seed)
    n_banks, n_widths, n_snrs = len(banks), len(widths), len(snrs)
    for bank in banks:
        if bank.snr_trials is not None and len(bank.snr_trials) != n_snrs:
            msg = f"matched bank {bank.name} has {len(bank.snr_trials)} SNR entries, grid has {n_snrs}"
            raise ValueError(msg)

    method_snrs = np.zeros((n_banks, n_widths, n_snrs, trials_per_cell), dtype=np.float32)
    reference_snrs = np.zeros((n_widths, n_snrs, trials_per_cell), dtype=np.float32)
    draws = np.zeros((n_widths, n_snrs, trials_per_cell), dtype=np.int64)

    for i_width, width in enumerate(widths):
        print(f"{experiment}: width {int(width)} ({i_width + 1}/{n_widths})", flush=True)
        for i_snr, snr_inj in enumerate(snrs):
            for i_trial in range(trials_per_cell):
                signal, snr_boxcar, n_draws = rectangular_trial(
                    width=int(width), snr_inj=float(snr_inj), rng=rng, config=config
                )
                reference_snrs[i_width, i_snr, i_trial] = np.float32(snr_boxcar)
                draws[i_width, i_snr, i_trial] = n_draws
                for i_bank, bank in enumerate(banks):
                    if bank.kind == "reference":
                        snr = snr_boxcar
                    elif bank.kind == "boxcar":
                        snr = single_pulse_snr_prefix(signal, bank.trials)[0]
                    elif bank.kind == "decimate":
                        snr = single_pulse_snr_decimate(signal, int(bank.trials[-1]))[0]
                    elif bank.kind == "kadane_decimate":
                        stream_bias, decimated_bias = bank.trials_at(i_snr)
                        snr = kadane_bias_snr_decimate(
                            signal, float(stream_bias), float(decimated_bias), bank.decimation_factor
                        )[0]
                    else:
                        snr = kadane_bias_snr(signal, bank.trials_at(i_snr))[0]
                    method_snrs[i_bank, i_width, i_snr, i_trial] = np.float32(snr)

    return BankRecovery(
        experiment=experiment,
        banks=tuple(banks),
        width_grid=widths,
        snr_grid=snrs,
        n_trials=trials_per_cell,
        config=config,
        method_snrs=method_snrs,
        reference_snrs=reference_snrs,
        draws=draws,
    )


def run_width_bank_comparison(
    calibration: RectangularCalibration,
    experiments: RecoveryExperimentsConfig = DEFAULT_EXPERIMENTS,
) -> BankRecovery:
    """Compare sparse boxcar banks and matched Kadane banks against the dense reference."""
    banks = method_banks(
        calibration,
        experiments.k_values,
        consecutive_max=experiments.consecutive_bank_max,
        geometric_ratio=experiments.geometric_ratio,
    )
    return run_bank_recovery(
        banks=banks,
        snr_grid=calibration.snr_grid,
        trials_per_cell=experiments.bank_trials_per_cell,
        seed=experiments.seed,
        experiment="bank_comparison",
        config=calibration.config,
    )


def bank_recovery_rows(result: BankRecovery) -> list[Row]:
    """Per (method, width, snr) recovery and paired SNR-ratio statistics."""
    rows: list[Row] = []
    for i_bank, bank in enumerate(result.banks):
        for i_width, width in enumerate(result.width_grid):
            for i_snr, snr_inj in enumerate(result.snr_grid):
                threshold = result.success_threshold(float(snr_inj))
                snrs = result.method_snrs[i_bank, i_width, i_snr, :].astype(np.float64)
                reference = result.reference_snrs[i_width, i_snr, :].astype(np.float64)
                ratio = snrs / reference
                recovered = snrs >= threshold
                rows.append(
                    {
                        "experiment": result.experiment,
                        "method": bank.name,
                        "calibration_snr": bank.calibration_label,
                        "bank_kind": bank.kind,
                        "n_passes": bank.n_passes,
                        "width": int(width),
                        "scenario": result.scenario_name(float(snr_inj)),
                        "snr_inj": float(snr_inj),
                        "threshold_snr": threshold,
                        "n_trials": int(result.n_trials),
                        "acceptance_fraction": float(result.n_trials / result.draws[i_width, i_snr, :].sum()),
                        "n_recovered": int(recovered.sum()),
                        "recovery_fraction": float(recovered.mean()),
                        "mean_snr_ratio": float(ratio.mean()),
                        "median_snr_ratio": float(np.median(ratio)),
                        "min_snr_ratio": float(ratio.min()),
                        "max_snr_ratio": float(ratio.max()),
                        "frac_above_reference": float(np.mean(ratio > 1.0 + 1e-6)),
                        "mean_snr": float(snrs.mean()),
                        "mean_reference_snr": float(reference.mean()),
                    }
                )
    return rows


def bank_recovery_summary_rows(result: BankRecovery) -> list[Row]:
    """Per (method, snr) summaries over all widths, plus an all-SNR row per method."""
    rows: list[Row] = []
    for i_bank, bank in enumerate(result.banks):
        snr_items: list[tuple[str, str, np.ndarray, np.ndarray, np.ndarray]] = []
        for i_snr, snr_inj in enumerate(result.snr_grid):
            threshold = result.success_threshold(float(snr_inj))
            snrs = result.method_snrs[i_bank, :, i_snr, :].astype(np.float64)
            reference = result.reference_snrs[:, i_snr, :].astype(np.float64)
            snr_items.append(
                (
                    result.scenario_name(float(snr_inj)),
                    f"{float(snr_inj):g}",
                    snrs >= threshold,
                    snrs / reference,
                    result.draws[:, i_snr, :],
                )
            )
        snr_items.append(
            (
                "all",
                "all",
                np.concatenate([item[2] for item in snr_items], axis=1),
                np.concatenate([item[3] for item in snr_items], axis=1),
                np.concatenate([item[4] for item in snr_items], axis=1),
            )
        )
        for scenario, label, recovered, ratio, draws in snr_items:
            per_width = recovered.mean(axis=1)
            rows.append(
                {
                    "experiment": result.experiment,
                    "method": bank.name,
                    "calibration_snr": bank.calibration_label,
                    "bank_kind": bank.kind,
                    "n_passes": bank.n_passes,
                    "scenario": scenario,
                    "snr_inj": label,
                    "n_trials": int(recovered.size),
                    "acceptance_fraction": float(recovered.size / draws.sum()),
                    "overall_recovery_fraction": float(recovered.mean()),
                    "worst_width_recovery_fraction": float(per_width.min()),
                    "worst_width": int(result.width_grid[int(np.argmin(per_width))]),
                    "mean_snr_ratio": float(ratio.mean()),
                    "median_snr_ratio": float(np.median(ratio)),
                    "worst_width_mean_snr_ratio": float(ratio.mean(axis=1).min()),
                }
            )
    return rows
