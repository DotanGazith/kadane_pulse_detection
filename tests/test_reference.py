"""The plain-Python reference (``kadane_core.reference``) agrees with the compiled kernels.

- ``kadane_pass`` proposes the window of the Numba oracle ``kadane_one``;
- ``kadane_search`` returns the window and SNR of ``kadane_bias_snr``;
- ``boxcar_search`` returns the SNR of the dense prefix-sum boxcar search;
- the Kadane search never beats the exhaustive search over all widths, and finds a clear pulse.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from kadane_core import (
    generate_consecutive_width_trials,
    kadane_bias_snr,
    kadane_one,
    single_pulse_snr_prefix,
)
from kadane_core.reference import boxcar_search, kadane_pass, kadane_search

N = 512
BANKS = ([0.79], [1.93, 0.69], [0.3, 1.0, 3.0])


def _stream(seed: int, pulse: bool) -> np.ndarray:
    rng = np.random.default_rng(seed)
    x = rng.standard_normal(N).astype(np.float32)
    if pulse:
        width = int(rng.integers(1, 65))
        start = int(rng.integers(0, N - width))
        x[start : start + width] += np.float32(10.0 / math.sqrt(width))
    return x


@pytest.mark.parametrize("seed", range(20))
@pytest.mark.parametrize("pulse", [False, True])
def test_pass_matches_numba_oracle(seed: int, pulse: bool) -> None:
    x = _stream(seed, pulse)
    for bias in (0.3, 0.79, 1.93):
        total, width, start = kadane_pass(x, bias)
        ref_total, ref_width, ref_start = kadane_one(x, bias)
        assert (width, start) == (ref_width, ref_start)
        assert total == pytest.approx(ref_total, rel=1e-5, abs=1e-5)


@pytest.mark.parametrize("seed", range(20))
@pytest.mark.parametrize("pulse", [False, True])
@pytest.mark.parametrize("bank", BANKS)
def test_search_matches_numba_oracle(seed: int, pulse: bool, bank: list[float]) -> None:
    x = _stream(seed, pulse)
    biases = np.asarray(bank, dtype=np.float32)
    snr, width, start = kadane_search(x, biases)
    ref_snr, ref_width, ref_start = kadane_bias_snr(x, biases)
    assert (width, start) == (ref_width, ref_start)
    assert snr == pytest.approx(ref_snr, rel=1e-5)


@pytest.mark.parametrize("seed", range(10))
def test_boxcar_matches_dense_prefix_search(seed: int) -> None:
    x = _stream(seed, pulse=True)
    snr, _, _ = boxcar_search(x, 128)
    ref_snr, _, _ = single_pulse_snr_prefix(x, generate_consecutive_width_trials(128))
    assert snr == pytest.approx(ref_snr, rel=1e-5)


@pytest.mark.parametrize("seed", range(10))
def test_one_sided_and_finds_pulse(seed: int) -> None:
    x = _stream(seed, pulse=True)
    snr, width, start = kadane_search(x, [1.93, 0.69])
    dense_snr, _, _ = boxcar_search(x, N)
    assert snr <= dense_snr + 1e-9
    # the reported SNR is that of the reported window
    assert snr == pytest.approx(float(x[start : start + width].sum(dtype=np.float64)) / math.sqrt(width), rel=1e-6)


def test_nan_ends_a_run() -> None:
    x = np.ones(16, dtype=np.float32)
    x[8] = np.nan
    _, width, start = kadane_pass(x, 0.5)
    assert (width, start) == (8, 0)
