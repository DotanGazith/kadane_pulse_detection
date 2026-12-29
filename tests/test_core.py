"""Correctness suite for ``kadane_core``.

Codifies the conventions stated in the README:
- the three circular boxcar implementations agree (brute == naive == prefix);
- Kadane agrees with itself on an unwrapped case and finds the wrapped optimum on a
  wrapped case (linear vs circular);
- the bias bank returns the best-SNR candidate;
- one-sided surrogate: a true-SNR-rescored Kadane bank never beats the dense boxcar search;
- the sparse production width banks are subsets of the dense bank, and the geometric (riptide)
  bank follows its recurrence;
- the decimating power-of-two search scores exactly the aligned windows of each halving
  level, never beats the power-of-two prefix bank, and keeps 1/sqrt(2) of a half-shifted box;
- the full-plus-decimated Kadane search equals its two separate passes and stays one-sided.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from kadane_core import (
    boxcar_snr_brute,
    boxcar_snr_naive,
    boxcar_snr_prefix,
    generate_consecutive_width_trials,
    generate_fredda_width_trials,
    generate_geometric_width_trials,
    generate_power2_width_trials,
    kadane_bias_snr,
    kadane_bias_snr_circular,
    kadane_bias_snr_decimate,
    kadane_one,
    kadane_one_circular,
    single_pulse_snr_decimate,
    single_pulse_snr_prefix,
)
from kadane_core.noise_floor import (
    analytic_floor_quantiles,
    analytic_noise_floor,
    dilution_edge,
    dilution_edge_typical,
    dilution_success,
    extension_time_cdf,
    served_width_curves,
    served_widths,
    simulated_noise_floor,
)

RTOL = 1e-4  # float32 accumulation tolerance


@pytest.mark.parametrize(
    "data",
    [
        np.array([0, 0, 5, 5, 0, 0], dtype=np.float32),
        np.array([1, -1, 2, 3, -2, 4, 1, -3], dtype=np.float32),
        np.array([2, 2, 2, 2], dtype=np.float32),
        np.array([-1, -1, 3, -1, 6, -1, -1, 2], dtype=np.float32),
    ],
)
@pytest.mark.parametrize("widths", [np.array([1, 2, 3], dtype=np.int64),
                                    np.array([1, 2, 4], dtype=np.int64)])
def test_boxcar_implementations_agree(data, widths):
    """brute == naive == prefix on the max SNR and best width (all circular)."""
    snr_b, w_b, _ = boxcar_snr_brute(data, widths)
    snr_n, w_n, _ = boxcar_snr_naive(data, widths)
    snr_p, w_p, _ = boxcar_snr_prefix(data, widths)
    assert np.isclose(snr_b, snr_n, rtol=RTOL)
    assert np.isclose(snr_b, snr_p, rtol=RTOL)
    assert w_b == w_n == w_p


def test_kadane_unwrapped_matches_linear():
    """When the max subarray sits in the interior, linear == circular Kadane."""
    data = np.array([-1, -1, 5, 6, -1, -1], dtype=np.float32)
    lin = kadane_one(data, 0.0)
    circ = kadane_one_circular(data, 0.0)
    assert lin == pytest.approx((11.0, 2, 2))
    assert circ == pytest.approx((11.0, 2, 2))


def test_kadane_wrapped_case():
    """A window that wraps the boundary: circular beats linear and finds it."""
    data = np.array([5, -10, 5], dtype=np.float32)
    # Linear: best contiguous window is a single 5.
    s_lin, w_lin, _ = kadane_one(data, 0.0)
    assert s_lin == pytest.approx(5.0)
    assert w_lin == 1
    # Circular: the wrapped window {idx 2, idx 0} = 5 + 5 = 10, width 2, start 2.
    s_circ, w_circ, start_circ = kadane_one_circular(data, 0.0)
    assert s_circ == pytest.approx(10.0)
    assert w_circ == 2
    assert start_circ == 2
    assert s_circ > s_lin


def test_bias_bank_returns_best():
    """kadane_bias_snr is >= the SNR of any single bias in the bank."""
    data = np.array([0, 0, 4, 5, 4, 0, 0, -2], dtype=np.float32)
    biases = np.array([0.0, 0.5, 1.0], dtype=np.float32)
    best_snr, best_w, _ = kadane_bias_snr(data, biases)
    for b in biases:
        s, w, _ = kadane_one(data, float(b))
        single_snr = s / np.sqrt(w)
        assert best_snr >= single_snr - RTOL
    assert best_w >= 1


def _random_stream(seed: int, nbins: int = 256) -> np.ndarray:
    rng = np.random.default_rng(seed)
    data = rng.standard_normal(nbins).astype(np.float32)
    width = int(rng.integers(1, 65))
    start = int(rng.integers(0, nbins - width + 1))
    data[start : start + width] += np.float32(6.0 / np.sqrt(width))
    return data


@pytest.mark.parametrize("seed", range(8))
@pytest.mark.parametrize(
    ("kadane_bank", "dense_boxcar"),
    [(kadane_bias_snr, single_pulse_snr_prefix), (kadane_bias_snr_circular, boxcar_snr_prefix)],
    ids=["linear", "circular"],
)
def test_kadane_bank_never_exceeds_dense_boxcar(seed, kadane_bank, dense_boxcar):
    """One-sided surrogate: true-SNR-rescored Kadane <= dense boxcar optimum over all widths."""
    data = _random_stream(seed)
    rng = np.random.default_rng(1000 + seed)
    biases = np.geomspace(0.05, 5.0, int(rng.integers(1, 9))).astype(np.float32)
    widths = np.arange(1, len(data) + 1, dtype=np.int64)
    snr_k, w_k, start_k = kadane_bank(data, biases)
    snr_dense, _, _ = dense_boxcar(data, widths)
    assert snr_k <= snr_dense + 1e-3
    # The rescored value is the true boxcar statistic of the returned window.
    idx = (start_k + np.arange(w_k)) % len(data)
    assert snr_k == pytest.approx(float(data[idx].sum()) / np.sqrt(w_k), rel=1e-4, abs=1e-3)


@pytest.mark.parametrize("seed", range(6))
def test_sparse_width_banks_never_exceed_dense_bank(seed):
    """Power-of-two and consecutive(32) banks are subsets of the dense 1..128 bank."""
    data = _random_stream(seed)
    dense = generate_consecutive_width_trials(128)
    assert dense.tolist() == list(range(1, 129))
    power2 = generate_power2_width_trials(128)
    assert power2.tolist() == [1, 2, 4, 8, 16, 32, 64, 128]
    fredda = generate_fredda_width_trials()
    assert fredda.tolist() == list(range(1, 33))
    for kernel in (single_pulse_snr_prefix, boxcar_snr_prefix):
        snr_dense = kernel(data, dense)[0]
        for bank in (power2, fredda):
            assert kernel(data, bank)[0] <= snr_dense + 1e-6


def _geometric_reference(max_width: int, ratio: float) -> list[int]:
    widths, width = [], 1
    while width <= max(1, max_width):
        widths.append(width)
        width = max(math.floor(ratio * width), width + 1)
    return widths


@pytest.mark.parametrize("max_width", [0, 1, 2, 5, 32, 36, 127, 128, 129, 4096])
@pytest.mark.parametrize("ratio", [1.0, 1.25, 1.5, 2.0, 3.7])
def test_geometric_width_trials_follow_the_riptide_recurrence(max_width, ratio):
    """w -> max(floor(ratio w), w + 1) from 1 up to max_width (CoherentSearch.jl boxcar_widths)."""
    widths = generate_geometric_width_trials(max_width, ratio)
    assert widths.dtype == np.int64 and widths.flags.c_contiguous
    assert widths.tolist() == _geometric_reference(max_width, ratio)


def test_geometric_width_trials_defaults_and_limits():
    assert generate_geometric_width_trials(128).tolist() == [1, 2, 3, 4, 6, 9, 13, 19, 28, 42, 63, 94]
    assert generate_geometric_width_trials(32).tolist() == [1, 2, 3, 4, 6, 9, 13, 19, 28]
    assert generate_geometric_width_trials(128, 2.0).tolist() == generate_power2_width_trials(128).tolist()
    assert generate_geometric_width_trials(32, 1.0).tolist() == generate_consecutive_width_trials(32).tolist()


@pytest.mark.parametrize("seed", range(6))
def test_geometric_width_bank_never_exceeds_dense_bank(seed):
    data = _random_stream(seed)
    geometric, dense = generate_geometric_width_trials(128), generate_consecutive_width_trials(128)
    for kernel in (single_pulse_snr_prefix, boxcar_snr_prefix):
        assert kernel(data, geometric)[0] <= kernel(data, dense)[0] + 1e-6


def _decimate_reference(data: np.ndarray, max_width: int) -> tuple[float, int, int]:
    """Aligned windows of every power of two <= max_width, level by level, trailing pair dropped."""
    best = (-np.inf, 0, 0)
    level = data.astype(np.float32)
    width = 1
    while width <= max_width and len(level) > 0:
        snr = level / np.float32(np.sqrt(width))
        j = int(np.argmax(snr))
        if snr[j] > best[0]:
            best = (float(snr[j]), width, j * width)
        n = len(level) // 2
        level = (level[: 2 * n : 2] + level[1 : 2 * n : 2]).astype(np.float32)
        width *= 2
    return best


@pytest.mark.parametrize("nbins", [1, 7, 256, 1000])
@pytest.mark.parametrize("max_width", [1, 8, 128])
def test_decimate_matches_level_by_level_reference(nbins, max_width):
    """The kernel scores exactly the aligned windows of each halving level and returns the first best."""
    rng = np.random.default_rng(nbins * 1000 + max_width)
    for _ in range(5):
        data = rng.standard_normal(nbins).astype(np.float32)
        snr, width, start = single_pulse_snr_decimate(data, max_width)
        ref_snr, ref_width, ref_start = _decimate_reference(data, max_width)
        assert (width, start) == (ref_width, ref_start)
        assert snr == pytest.approx(ref_snr, rel=1e-5, abs=1e-5)
        assert start % width == 0  # on its own grid
        assert snr == pytest.approx(float(data[start : start + width].sum()) / np.sqrt(width), rel=1e-4, abs=1e-4)


@pytest.mark.parametrize("seed", range(6))
def test_decimate_never_exceeds_power2_prefix_bank(seed):
    """Its windows are a subset of the power-of-two prefix bank's, hence of the dense bank's."""
    data = _random_stream(seed)
    snr_decimate = single_pulse_snr_decimate(data, 128)[0]
    assert snr_decimate <= single_pulse_snr_prefix(data, generate_power2_width_trials(128))[0] + 1e-5
    assert snr_decimate <= single_pulse_snr_prefix(data, generate_consecutive_width_trials(128))[0] + 1e-5


def test_decimate_box_geometry():
    """An aligned power-of-two box is recovered exactly; shifted by half its width it keeps
    1/sqrt(2) through the aligned half at the level below; a width-5 box straddling a boundary of
    the width-8 grid, with no aligned width-4 block inside, keeps 3/(2 sqrt 5) = 0.67."""
    data = np.zeros(256, dtype=np.float32)
    data[64:96] = 1.0
    assert single_pulse_snr_decimate(data, 128) == pytest.approx((np.sqrt(32.0), 32, 64))
    data = np.zeros(256, dtype=np.float32)
    data[80:112] = 1.0
    snr, width, start = single_pulse_snr_decimate(data, 128)
    assert (width, start) == (16, 80)
    assert snr / np.sqrt(32.0) == pytest.approx(1.0 / np.sqrt(2.0))
    data = np.zeros(256, dtype=np.float32)
    data[5:10] = 1.0
    snr, width, start = single_pulse_snr_decimate(data, 128)
    assert (width, start) == (4, 4)
    assert snr / np.sqrt(5.0) == pytest.approx(3.0 / (2.0 * np.sqrt(5.0)))


def _kadane_decimate_reference(data: np.ndarray, bias: float, decimated_bias: float, factor: int):
    """Two separate kadane_one passes: on the stream, and on its unit-variance block sums."""
    s, w, st = kadane_one(data, bias)
    best = (s / np.sqrt(w), w, st)
    n_blocks = len(data) // factor
    if n_blocks == 0:
        return best
    blocks = data[: n_blocks * factor].reshape(n_blocks, factor).sum(axis=1, dtype=np.float64) / np.sqrt(factor)
    s, w, st = kadane_one(blocks.astype(np.float32), decimated_bias)
    if s / np.sqrt(w) > best[0]:
        best = (s / np.sqrt(w), w * factor, st * factor)
    return best


@pytest.mark.parametrize("nbins", [3, 103, 256])
@pytest.mark.parametrize("factor", [1, 2, 4, 5])
def test_kadane_decimate_matches_two_pass_reference(nbins, factor):
    """The fused loop equals a Kadane pass on the stream plus one on the decimated stream."""
    rng = np.random.default_rng(nbins * 10 + factor)
    for _ in range(5):
        data = _random_stream(int(rng.integers(0, 1000)))[:nbins].copy()
        bias, decimated_bias = (float(b) for b in rng.uniform(0.05, 2.0, size=2))
        snr, width, start = kadane_bias_snr_decimate(data, bias, decimated_bias, factor)
        ref_snr, ref_width, ref_start = _kadane_decimate_reference(data, bias, decimated_bias, factor)
        assert (width, start) == (ref_width, ref_start)
        assert snr == pytest.approx(ref_snr, rel=1e-5, abs=1e-5)


@pytest.mark.parametrize("seed", range(8))
def test_kadane_decimate_never_exceeds_dense_boxcar(seed):
    """One-sided: the returned window is a real window of the stream, re-scored with its true SNR."""
    data = _random_stream(seed)
    snr, width, start = kadane_bias_snr_decimate(data, 0.8, 0.3, 4)
    assert snr <= single_pulse_snr_prefix(data, generate_consecutive_width_trials(len(data)))[0] + 1e-3
    assert snr == pytest.approx(float(data[start : start + width].sum()) / np.sqrt(width), rel=1e-4, abs=1e-3)


def test_kadane_decimate_box_geometry():
    """A wide aligned box is found by the decimated pass and mapped back to input samples; a
    narrow box is kept by the full-resolution pass, since its block dilutes it by 1/sqrt(4)."""
    data = np.zeros(256, dtype=np.float32)
    data[64:96] = 1.0
    # full-resolution bias above the amplitude: that pass returns a single sample (SNR 1)
    assert kadane_bias_snr_decimate(data, 1.5, 0.5, 4) == pytest.approx((np.sqrt(32.0), 32, 64))
    data = np.zeros(256, dtype=np.float32)
    data[70] = 5.0
    assert kadane_bias_snr_decimate(data, 0.5, 0.5, 4) == pytest.approx((5.0, 1, 70))
    # factor < 1: the full-resolution pass alone
    assert kadane_bias_snr_decimate(data, 0.5, 0.5, 0) == pytest.approx((5.0, 1, 70))


def test_served_widths_are_the_crossings_of_the_threshold_curve():
    """Both crossings satisfy eta*sqrt(w) == b*w + c, and they bracket the widths a bias serves."""
    eta, bias, floor = 5.0, 0.5, 3.9

    w_minus, w_plus = served_widths(eta, bias, floor)

    for w in (w_minus, w_plus):
        assert eta * np.sqrt(w) == pytest.approx(bias * w + floor, rel=1e-9)
    assert w_minus < w_plus
    mid = np.sqrt(w_minus * w_plus)  # inside the range the box clears the floor, outside it does not
    assert eta * np.sqrt(mid) > bias * mid + floor
    assert eta * np.sqrt(0.5 * w_minus) < bias * 0.5 * w_minus + floor
    assert eta * np.sqrt(2.0 * w_plus) < bias * 2.0 * w_plus + floor


def test_served_widths_edge_cases():
    """A floor the curve never clears serves nothing; a floor at or below zero has no narrow limit."""
    assert served_widths(5.0, 2.0, 4.0) is None  # 4*b*c = 32 > eta^2 = 25
    w_minus, w_plus = served_widths(5.0, 3.0, -1.0)
    assert w_minus == 0.0
    assert w_plus > (5.0 / 3.0) ** 2  # a floor below zero widens the range past the amplitude bound


def test_simulated_noise_floor_falls_with_bias_and_brackets_the_median():
    """The floor drops as the drift grows, and the returned quantiles are ordered."""
    floors = [
        simulated_noise_floor(b, n_streams=400, quantiles=(0.5, 0.1, 0.9))
        for b in (0.34, 0.53, 1.02)
    ]
    for median, low, high in floors:
        assert low <= median <= high
    assert floors[0][0] > floors[1][0] > floors[2][0]
    # the analytic estimate sits above the sampled walk at these biases (manuscript Appendix B)
    assert analytic_noise_floor(0.53) > floors[1][0]


def test_analytic_floor_quantiles_are_the_gumbel_law_of_the_floor():
    """Location c(b), scale 1/(2b): the coefficients Appendix B quotes, and consistent with the
    simulated walk up to its overshoot."""
    bias = 0.53
    floor = analytic_noise_floor(bias)
    median, low, high = analytic_floor_quantiles(bias)
    for quantile, coefficient in ((median, 0.367), (low, -0.834), (high, 2.250)):
        assert quantile == pytest.approx(floor + coefficient / (2.0 * bias), abs=1e-3)
    assert low < floor < median < high
    # the sampled walk sits about a unit below, but its scatter is the same order (Appendix B)
    sim_median, sim_low, sim_high = simulated_noise_floor(bias, n_streams=400)
    assert sim_median < median
    assert sim_high - sim_low == pytest.approx(high - low, rel=0.5)


def test_served_width_curves_follow_the_analytic_floor():
    """The curves are :func:`served_widths` on the analytic floor, bias by bias, and the range
    they bracket shrinks as the bias grows past the design point."""
    biases = np.array([0.2, 0.5, 1.0, 2.0])
    w_minus, w_plus = served_width_curves(5.0, biases)

    for i, bias in enumerate(biases):
        served = served_widths(5.0, float(bias), analytic_noise_floor(float(bias)))
        if served is None:
            assert np.isnan(w_minus[i]) and np.isnan(w_plus[i])
        else:
            assert (w_minus[i], w_plus[i]) == pytest.approx(served, rel=1e-12)
    assert np.all(np.diff(w_plus[:3]) < 0.0)  # the wide edge falls as b^-2


def test_dilution_edge_typical_solves_the_mean_extension_criterion():
    """At u_* the window extended by its expected 1/b^2 samples and 2/b of sum sits exactly on the
    tolerance; a quarter of the amplitude (u = eta/4) is well above it."""
    eta, delta = 5.0, 1.0
    u = dilution_edge_typical(eta, delta)
    assert (eta * u + 2.0) / np.sqrt(u * u + 1.0) == pytest.approx(eta - delta, rel=1e-12)
    assert 0.4 < u < eta / 4.0
    assert dilution_edge_typical(7.0, 1.0) > u  # a fixed one-unit tolerance is tighter for a stronger signal


def test_extension_time_cdf_is_the_inverse_gaussian_of_mean_half_the_height():
    """F(t | Y) runs from 0 to 1, and the mean of T recovered from it is Y/2."""
    for y in (0.5, 2.0, 6.0):
        t = np.linspace(1e-6, 400.0, 400_001)
        f = extension_time_cdf(t, y)
        assert f[0] < 1e-6 and f[-1] > 1.0 - 1e-9
        assert np.all(np.diff(f) >= -1e-12)
        assert np.trapezoid(1.0 - f, t) == pytest.approx(y / 2.0, rel=1e-3)


def test_dilution_success_is_monotone_and_saturates():
    p = [dilution_success(u, 5.0, 1.0) for u in (0.3, 0.5, 0.7, 1.0, 2.0)]
    assert all(a <= b for a, b in zip(p[:-1], p[1:], strict=True))
    assert p[-2] == 1.0 and p[-1] == 1.0  # Y_max <= 0 for u >= 1 at eta=5, delta=1: no failure at all


def test_dilution_edge_lies_above_the_typical_estimate():
    """The scatter of the extension's length makes the full-law edge larger than the mean-path one;
    the exact integral gives 0.615 at eta=5, delta=1, and the bisection lands on the level."""
    u_star = dilution_edge(5.0, 1.0)
    assert dilution_edge_typical(5.0, 1.0) < u_star
    assert u_star == pytest.approx(0.615, abs=0.002)
    assert dilution_success(u_star, 5.0, 1.0) == pytest.approx(0.9, abs=1e-5)
    assert dilution_edge(5.0, 1.0) < dilution_edge(6.0, 1.0) < dilution_edge(7.0, 1.0)
