"""Excursion check for the bright-pulse behaviour of a calibrated bank.

Beside an isolated box the biased stream ``x_t - b`` is a Gaussian random walk with drift
``-b``. Kadane extends the returned window over the neighbouring stretch whenever the partial
sums of that walk become positive, and this probability depends on ``b`` alone, not on the
box amplitude. The table produced here gives, for every bias selected by the ``K <= 2`` banks
of each scenario, the probability that the walk on one side ever becomes positive and the
probability that the window is extended on at least one side.
"""

from __future__ import annotations

import numpy as np

from statistics_calibration import RectangularCalibration, bias_bank
from statistics_config import Row

EXCURSION_STEPS = 128
EXCURSION_WALKS = 200_000
EXCURSION_SEED = 4244


def excursion_probability(
    bias: float,
    *,
    n_steps: int = EXCURSION_STEPS,
    n_walks: int = EXCURSION_WALKS,
    seed: int = EXCURSION_SEED,
) -> float:
    """Probability that a unit-variance Gaussian walk with drift ``-bias`` ever exceeds zero."""
    rng = np.random.default_rng(seed)
    steps = rng.normal(size=(n_walks, n_steps)) - bias
    return float(np.mean(np.cumsum(steps, axis=1).max(axis=1) > 0.0))


def excursion_rows(calibration: RectangularCalibration, k_max: int = 2) -> list[Row]:
    """One row per selected bias of the ``K <= k_max`` banks of every scenario."""
    rows: list[Row] = []
    for snr_inj in calibration.snr_grid:
        for k in calibration.config.k_values:
            if k > k_max:
                continue
            bank = bias_bank(calibration, float(snr_inj), int(k))
            for bucket, (bias, (start, end)) in enumerate(zip(bank["biases"], bank["ranges"], strict=True), 1):
                p_side = excursion_probability(float(bias))
                rows.append(
                    {
                        "scenario": calibration.config.scenario(float(snr_inj)).name,
                        "snr_inj": float(snr_inj),
                        "k": int(k),
                        "bucket_index": bucket,
                        "width_start": int(calibration.width_grid[start]),
                        "width_end": int(calibration.width_grid[end]),
                        "bias": float(bias),
                        "p_extend_one_side": p_side,
                        "p_extend_either_side": 1.0 - (1.0 - p_side) ** 2,
                        "p_window_exact": (1.0 - p_side) ** 2,
                        "n_walks": EXCURSION_WALKS,
                        "n_steps": EXCURSION_STEPS,
                    }
                )
    return rows
