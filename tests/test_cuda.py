"""The CUDA kernels (:mod:`kadane_core.cuda`) return, per stream, what the Numba kernels return.

Each CUDA kernel is compared with its :mod:`kadane_core.simd` counterpart on the same block (the
same window and the same statistic), and the gate with its scalar oracle
:func:`kadane_core.core.kadane_gate_snr`, over lengths around the chunk, tile, sub-block and
segment boundaries, lane counts that are not a multiple of 16, and tie-heavy integer data. The gate
is also checked to be lossless: wherever the dense search reaches the threshold, the gate reports
the dense result. Skipped when the library is not built (``make`` in ``kadane_cuda/``).
"""

from __future__ import annotations

import numpy as np
import pytest

from kadane_core import (
    generate_geometric_width_trials,
    generate_power2_width_trials,
    interleave_streams,
    kadane_bias_snr_decimate_interleaved_f32,
    kadane_bias_snr_interleaved_f32,
    single_pulse_snr_decimate_interleaved,
    single_pulse_snr_prefix,
    single_pulse_snr_prefix_interleaved,
)
from kadane_core import cuda
from kadane_core.core import gate_bias, gate_cut, kadane_gate_snr

pytestmark = pytest.mark.skipif(not cuda.available(), reason="kadane_cuda is not built or no GPU (make in kadane_cuda/)")

LENGTHS = [1, 2, 3, 7, 63, 64, 65, 129, 255, 256, 257, 300, 1000, 4097, 9000]
LANES = [1, 5, 16, 17, 64, 70, 130]


def _streams(seed: int, n_streams: int, n: int, *, integer: bool = False) -> np.ndarray:
    """Row-major streams (S, N): noise with one box each, or small integers (many exact ties)."""
    rng = np.random.default_rng(seed)
    if integer:
        return rng.integers(-2, 3, size=(n_streams, n)).astype(np.float32)
    rows = rng.standard_normal((n_streams, n)).astype(np.float32)
    for row in rows:
        width = int(rng.integers(1, min(n, 128) + 1))
        start = int(rng.integers(0, n - width + 1))
        row[start : start + width] += np.float32(rng.uniform(0.0, 12.0) / np.sqrt(width))
    return rows


def _cases():
    for i, n in enumerate(LENGTHS):
        for lanes in (LANES[i % len(LANES)], 64):
            for integer in (False, True):
                yield n, lanes, integer


CASES = list(_cases())


def _block(n: int, lanes: int, integer: bool) -> np.ndarray:
    return interleave_streams(_streams(1000 * n + lanes, lanes, n, integer=integer))


def _assert_same(got, want) -> None:
    np.testing.assert_array_equal(got[1], want[1], err_msg="width")
    np.testing.assert_array_equal(got[2], want[2], err_msg="start")
    np.testing.assert_array_equal(got[0], want[0], err_msg="snr")


@pytest.mark.parametrize(("n", "lanes", "integer"), CASES)
@pytest.mark.parametrize("biases", [[0.79], [1.93, 0.69], [1.93, 0.69, 1.0], [0.5, 0.5]])
def test_kadane_bank(n, lanes, integer, biases):
    block = _block(n, lanes, integer)
    b = np.asarray(biases, dtype=np.float32)
    _assert_same(cuda.kadane_bias_snr_interleaved_f32(block, b), kadane_bias_snr_interleaved_f32(block, b))


@pytest.mark.parametrize(("n", "lanes", "integer"), CASES)
@pytest.mark.parametrize("factor", [0, 1, 2, 3, 4, 5])
def test_kadane_decimate(n, lanes, integer, factor):
    block = _block(n, lanes, integer)
    _assert_same(
        cuda.kadane_bias_snr_decimate_interleaved_f32(block, 1.93, 1.28, factor),
        kadane_bias_snr_decimate_interleaved_f32(block, 1.93, 1.28, factor),
    )


BANKS = [
    generate_power2_width_trials(128),
    generate_geometric_width_trials(128, 1.5),
    np.arange(1, 129, dtype=np.int64),  # more widths than the register scan holds
    np.asarray([5, 1, 3, 3, 700, 0, 2], dtype=np.int64),  # unsorted, duplicate, too long, zero
]


@pytest.mark.parametrize(("n", "lanes", "integer"), CASES)
@pytest.mark.parametrize("bank", range(len(BANKS)))
def test_prefix_bank(n, lanes, integer, bank):
    block = _block(n, lanes, integer)
    widths = np.ascontiguousarray(BANKS[bank], dtype=np.int64)
    _assert_same(cuda.single_pulse_snr_prefix_interleaved(block, widths), single_pulse_snr_prefix_interleaved(block, widths))


@pytest.mark.parametrize(("n", "lanes", "integer"), CASES)
@pytest.mark.parametrize("max_width", [1, 2, 64, 128, 1000])
def test_decimate_scan(n, lanes, integer, max_width):
    block = _block(n, lanes, integer)
    _assert_same(cuda.single_pulse_snr_decimate_interleaved(block, max_width), single_pulse_snr_decimate_interleaved(block, max_width))


@pytest.mark.parametrize("threshold", [8.0, 6.0, 3.0, 618.0])
@pytest.mark.parametrize("max_width", [1, 32, 128, 1024, 1069, 4096])  # past 1068 at T = 8 the allowance grows
def test_gate_cut(threshold, max_width):
    b = np.float32(gate_bias(threshold, max_width))
    assert cuda.gate_cut(b, threshold, max_width) == gate_cut(b, threshold, max_width)


@pytest.mark.parametrize(("n", "lanes", "integer"), CASES)
@pytest.mark.parametrize(("threshold", "max_width"), [(8.0, 128), (4.0, 32), (2.0, 128)])
def test_gate_matches_oracle(n, lanes, integer, threshold, max_width):
    rows = _streams(1000 * n + lanes, lanes, n, integer=integer)
    block = interleave_streams(rows)
    bias = np.float32(gate_bias(threshold, max_width))
    got = cuda.kadane_gate_interleaved_f32(block, bias, threshold, max_width)
    for s, row in enumerate(rows):
        want = kadane_gate_snr(row, bias, threshold, max_width)
        assert (got[1][s], got[2][s], got[3][s]) == want[1:], f"stream {s}"
        assert got[0][s] == np.float32(want[0]), f"stream {s}"


@pytest.mark.parametrize("snr_inj", [7.9, 8.0, 8.05, 8.3, 10.0, 40.0])
def test_gate_is_lossless(snr_inj):
    """Boxes of every width injected at (or just around) the threshold: wherever the dense search
    reaches the threshold, the gate reports the dense window."""
    threshold, max_width, n = 8.0, 128, 4096
    bias = np.float32(gate_bias(threshold, max_width))
    rng = np.random.default_rng(int(snr_inj * 100))
    widths = np.arange(1, max_width + 1, dtype=np.int64)
    rows = rng.standard_normal((4 * max_width, n)).astype(np.float32)
    for i, row in enumerate(rows):
        w = i % max_width + 1
        start = int(rng.integers(0, n - w + 1))
        noise = float(np.sum(row[start : start + w], dtype=np.float64))
        row[start : start + w] += np.float32((snr_inj * np.sqrt(w) - noise) / w)
    got = cuda.kadane_gate_interleaved_f32(interleave_streams(rows), bias, threshold, max_width)
    reached = 0
    for s, row in enumerate(rows):
        dense = single_pulse_snr_prefix(row, widths)
        if dense[0] >= threshold:
            reached += 1
            assert got[0][s] == pytest.approx(dense[0], rel=1e-5), f"stream {s}"
            assert (got[1][s], got[2][s]) == dense[1:], f"stream {s}"
        assert got[0][s] <= dense[0] * (1 + 1e-5) + 1e-5, f"stream {s}"
    assert reached > 0


@pytest.mark.parametrize("n", [1, 5, 300, 5000])
def test_kadane_negative_best(n):
    """Streams whose every biased sum is negative (the kernels' integer maxima are exact only from the
    first positive running sum on; these lanes take the exact path), mixed with ordinary ones."""
    rng = np.random.default_rng(n)
    rows = rng.standard_normal((40, n)).astype(np.float32)
    rows[::2] = -np.abs(rows[::2]) - 3.0
    block = interleave_streams(rows)
    for biases in ([0.79], [1.93, 0.69]):
        b = np.asarray(biases, dtype=np.float32)
        _assert_same(cuda.kadane_bias_snr_interleaved_f32(block, b), kadane_bias_snr_interleaved_f32(block, b))
    for factor in (0, 2, 4):
        _assert_same(
            cuda.kadane_bias_snr_decimate_interleaved_f32(block, 1.93, 1.28, factor),
            kadane_bias_snr_decimate_interleaved_f32(block, 1.93, 1.28, factor),
        )


@pytest.mark.parametrize("n", [1, 5, 300, 5000])
def test_boxcar_negative_best(n):
    """Streams whose every window sum is negative take the boxcar kernels' exact path."""
    rng = np.random.default_rng(n + 7)
    rows = rng.standard_normal((40, n)).astype(np.float32)
    rows[::2] = -np.abs(rows[::2]) - 3.0
    block = interleave_streams(rows)
    for bank in BANKS:
        widths = np.ascontiguousarray(bank, dtype=np.int64)
        _assert_same(cuda.single_pulse_snr_prefix_interleaved(block, widths), single_pulse_snr_prefix_interleaved(block, widths))
    for max_width in (1, 64, 128):
        _assert_same(cuda.single_pulse_snr_decimate_interleaved(block, max_width), single_pulse_snr_decimate_interleaved(block, max_width))
