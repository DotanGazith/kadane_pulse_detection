"""Configuration of the rectangular-box statistics pipeline. Seeds and grids are fixed."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

RESULTS = Path(__file__).resolve().parents[1] / "results"

Row = dict[str, object]

FIGURE_K = 2  # bank size drawn on the single-panel calibration figure


@dataclass(frozen=True)
class Scenario:
    """A detection scenario: the injected SNR ``eta`` and the success tolerance ``delta``.

    A trial succeeds when the recovered SNR is at least ``eta - delta``.
    """

    name: str
    eta: float
    delta: float


FRB = Scenario("FRB", 10.0, 2.0)  # bright bursts, looser tolerance; the only scenario since 2026-10-04 (PSR, eta 5 / delta 1, dropped)


@dataclass(frozen=True)
class RectangularStatisticsConfig:
    """Inputs of the calibration: exact box injections into linear white-noise streams.

    Banks are calibrated per scenario. The scenarios' injected SNRs must be distinct: the products
    are keyed by the injected SNR.
    """

    nbins: int = 4096  # stream (chunk) length; 256 before 2026-10-04 (author decision)
    width_max: int = 128  # injected widths and dense-reference widths are 1..width_max
    scenarios: tuple[Scenario, ...] = (FRB,)  # (PSR, FRB) before 2026-10-04 (author decision); the bias grid follows eta_min
    n_biases: int = 64  # log-spaced candidate biases
    trials_per_cell: int = 256  # trials per (width, scenario) cell
    k_values: tuple[int, ...] = tuple(range(1, 9))  # bank sizes
    dense_excess_max: float | None = 0.2  # keep a draw only if snr_dense <= snr_inj + this; None = keep every draw
    seed: int = 42
    decimation_factors: tuple[int, ...] = (2, 3, 4)  # block sizes of the decimated Kadane banks
    figure_scenario: str = "FRB"  # the scenario of the single-scenario figures (author choice 2026-09-29; was PSR)

    def __post_init__(self) -> None:
        etas = [s.eta for s in self.scenarios]
        if len(set(etas)) != len(etas):
            msg = f"scenario injected SNRs must be distinct, got {etas}"
            raise ValueError(msg)

    @property
    def snr_grid(self) -> tuple[float, ...]:
        """The scenarios' injected SNRs, in scenario order."""
        return tuple(float(s.eta) for s in self.scenarios)

    def scenario(self, snr_inj: float) -> Scenario:
        """The scenario injected at ``snr_inj``."""
        return self.scenarios[snr_index(self.snr_grid, snr_inj)]

    def margin(self, snr_inj: float) -> float:
        """The success tolerance ``delta`` of the scenario injected at ``snr_inj``."""
        return float(self.scenario(snr_inj).delta)

    @property
    def widths(self) -> np.ndarray:
        """Every injected (and dense-reference) width, ``1..width_max``."""
        return np.arange(1, self.width_max + 1, dtype=np.int64)

    @property
    def snrs(self) -> np.ndarray:
        """The injected-SNR calibration grid as an array."""
        return np.asarray(self.snr_grid, dtype=np.float64)

    @property
    def biases(self) -> np.ndarray:
        """Log-spaced candidate biases from ``0.3 * snr_min / (2 sqrt(width_max))`` to ``snr_max``."""
        b_min = 0.3 * float(self.snrs.min()) / (2.0 * np.sqrt(float(self.width_max)))
        return np.geomspace(b_min, float(self.snrs.max()), self.n_biases).astype(np.float32)

    @property
    def design_snr(self) -> float:
        """The injected SNR of ``figure_scenario``, or of the weakest scenario when no scenario has
        that name (small test configs): single-panel figures are drawn there."""
        for s in self.scenarios:
            if s.name == self.figure_scenario:
                return float(s.eta)
        return float(min(self.snr_grid))


DEFAULT_CONFIG = RectangularStatisticsConfig()


def snr_index(snr_values: np.ndarray | tuple[float, ...], snr_inj: float) -> int:
    """Index of ``snr_inj`` in an SNR grid, tolerant to float round-off."""
    values = np.asarray(snr_values, dtype=np.float64)
    matches = np.flatnonzero(np.isclose(values, float(snr_inj), rtol=0.0, atol=1e-9))
    if len(matches) == 0:
        msg = f"snr_inj={snr_inj} is not on the SNR grid {values.tolist()}"
        raise KeyError(msg)
    return int(matches[0])


@dataclass(frozen=True)
class RecoveryExperimentsConfig:
    """Inputs of the paired width-bank comparisons.

    These experiments never touch the calibration RNG (seed 42): each draws its own stream.
    """

    seed: int = 4242  # bank comparison
    k_values: tuple[int, ...] = (1, 2, 3, 4)
    bank_trials_per_cell: int = 256
    consecutive_bank_max: int = 32  # FREDDA-style consecutive bank
    # riptide-style geometric boxcar bank, appended last to the comparison; None leaves it out
    geometric_ratio: float | None = 1.5


DEFAULT_EXPERIMENTS = RecoveryExperimentsConfig()
