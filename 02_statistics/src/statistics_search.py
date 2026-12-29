"""Exact rectangular injection and the per-bias Kadane kernel of the statistics area."""

from __future__ import annotations

import numpy as np
from numba import njit

from kadane_core import single_pulse_snr_prefix

from statistics_config import RectangularStatisticsConfig


def rectangular_box_signal(
    *,
    nbins: int,
    width: int,
    snr_inj: float,
    rng: np.random.Generator,
    start: int | None = None,
    noise_scale: float = 1.0,
) -> tuple[np.ndarray, int]:
    """Inject a rectangular box into white noise so that the box interval has exactly ``snr_inj``.

    The amplitude is chosen *after* the noise is drawn: ``A = (snr_inj*sqrt(w) - sum(noise in
    box)) / w``, so the boxcar SNR of the injected interval, ``sum(x)/sqrt(w)`` over exactly the
    box, equals ``snr_inj`` for every realization. The dense search therefore always reaches at
    least ``snr_inj`` (it may exceed it on a neighbouring window), and no trial is ever rejected.
    """
    if not 1 <= width <= nbins:
        msg = f"width must be in [1, {nbins}], got {width}"
        raise ValueError(msg)
    if start is None:
        start = int(rng.integers(0, nbins - width + 1))
    if not 0 <= start <= nbins - width:
        msg = f"start must be in [0, {nbins - width}], got {start}"
        raise ValueError(msg)

    signal = (noise_scale * rng.standard_normal(nbins)).astype(np.float32)
    box_noise_sum = float(np.sum(signal[start : start + width], dtype=np.float64))
    amplitude = (snr_inj * np.sqrt(width) - box_noise_sum) / width
    signal[start : start + width] += np.float32(amplitude)
    return signal, start


def dense_reference_snr(signal: np.ndarray, widths: np.ndarray) -> float:
    """Dense boxcar reference SNR over ``widths``: the linear prefix-sum search."""
    return float(single_pulse_snr_prefix(signal, widths)[0])


MAX_DRAWS_PER_TRIAL = 10_000  # guard on the acceptance loop; the rule accepts >= 10% of draws in every cell


def rectangular_trial(
    *,
    width: int,
    snr_inj: float,
    rng: np.random.Generator,
    config: RectangularStatisticsConfig,
) -> tuple[np.ndarray, float, int]:
    """One accepted injection, the dense linear boxcar reference SNR of its stream, and the
    number of draws it took.

    The injected interval scores exactly ``snr_inj``, so the dense reference over widths
    ``1..width_max`` always reaches it and may exceed it on a neighbouring window. With
    ``config.dense_excess_max`` set, a draw is kept only if the dense reference is at most
    ``snr_inj + dense_excess_max``; rejected draws are redrawn from the same stream, so the
    reference is pinned to the injected level up to that tolerance (``None`` keeps every draw).
    The lower check only guards the construction against float32 round-off and never fires.
    """
    excess_max = config.dense_excess_max
    for n_draws in range(1, MAX_DRAWS_PER_TRIAL + 1):
        signal, _ = rectangular_box_signal(nbins=config.nbins, width=width, snr_inj=snr_inj, rng=rng)
        snr_boxcar = dense_reference_snr(signal, config.widths)
        if snr_boxcar < snr_inj * (1.0 - 1e-4):
            msg = f"dense reference {snr_boxcar:.4f} below injected SNR {snr_inj:g} (width={width})"
            raise RuntimeError(msg)
        if excess_max is None or snr_boxcar <= snr_inj + excess_max:
            return signal, snr_boxcar, n_draws
    msg = f"no draw accepted in {MAX_DRAWS_PER_TRIAL} attempts (width={width}, snr_inj={snr_inj:g})"
    raise RuntimeError(msg)


def recovery_threshold(snr_inj: float, recovery_margin: float) -> float:
    """Success threshold of the injected-margin rule, ``snr_inj - recovery_margin``."""
    return float(snr_inj - recovery_margin)


def kadane_single_bias_snrs(signal: np.ndarray, biases: np.ndarray) -> np.ndarray:
    """True-SNR rescored linear Kadane result for every candidate bias.

    Equivalent to ``kadane_one`` followed by ``sum / sqrt(width)`` per bias (asserted in the
    tests), fused into one jitted loop so the calibration is not dispatch-bound.
    """
    return _kadane_single_bias_snrs(
        np.ascontiguousarray(signal, dtype=np.float32),
        np.ascontiguousarray(biases, dtype=np.float32),
    )


def kadane_decimated_single_bias_snrs(signal: np.ndarray, biases: np.ndarray, factor: int) -> np.ndarray:
    """True-SNR rescored Kadane result for every candidate bias on the stream decimated by ``factor``.

    The decimated stream is the block sums of ``factor`` samples scaled by ``1/sqrt(factor)`` (unit
    noise variance, trailing partial block dropped), so each value is the true boxcar SNR of the
    window of input samples the decimated window covers. This is the second pass of
    ``kadane_bias_snr_decimate`` (asserted in the tests).
    """
    data = np.ascontiguousarray(signal, dtype=np.float32)
    n_blocks = len(data) // factor
    blocks = data[: n_blocks * factor].reshape(n_blocks, factor).sum(axis=1, dtype=np.float64)
    return _kadane_single_bias_snrs(blocks * (1.0 / np.sqrt(factor)), np.ascontiguousarray(biases, dtype=np.float32))


# fastmath=True without nnan and ninf, as kadane_core.core._FAST: under them LLVM may drop the NaN case of the
# reset, where a NaN ends the run as in kadane_one
@njit(cache=True, fastmath={"nsz", "arcp", "contract", "afn", "reassoc"})
def _kadane_single_bias_snrs(signal: np.ndarray, biases: np.ndarray) -> np.ndarray:
    snrs = np.empty(len(biases), dtype=np.float32)
    size = len(signal)
    for j in range(len(biases)):
        bias = np.float64(biases[j])
        max_sum = -np.finfo(np.float64).max
        cur = np.float64(0.0)
        start = 0
        end = 0
        tmp_start = 0
        for i in range(size):
            cur += np.float64(signal[i]) - bias
            if cur > max_sum:
                max_sum = cur
                start = tmp_start
                end = i
            if not cur >= 0.0:  # below zero or NaN
                cur = np.float64(0.0)
                tmp_start = i + 1
        width = end - start + 1
        unbiased_sum = max_sum + width * bias
        snrs[j] = np.float32(unbiased_sum / np.sqrt(width))
    return snrs
