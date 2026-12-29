"""The SIMD kernels over stream-interleaved blocks return, per stream, what their oracles return.

Every kernel of :mod:`kadane_core.simd` is compared stream by stream with its scalar oracle in
:mod:`kadane_core.core`: the same window (width, start) and the same statistic. The cases cover
tile boundaries, lane counts that are not a multiple of the vector width, tie-heavy
integer-valued data (the first-best tie-break), repeated biases, unsorted banks with duplicate and
over-long widths, and every decimation factor from 0 to 5.
"""

from __future__ import annotations

import numpy as np
import pytest

from kadane_core import (
    boxcar_snr_prefix,
    boxcar_snr_prefix_interleaved,
    generate_consecutive_width_trials,
    generate_geometric_width_trials,
    generate_power2_width_trials,
    interleave_streams,
    kadane_bias_snr,
    kadane_bias_snr_circular,
    kadane_bias_snr_circular_interleaved,
    kadane_bias_snr_circular_interleaved_f32,
    kadane_bias_snr_decimate,
    kadane_bias_snr_decimate_circular,
    kadane_bias_snr_decimate_circular_interleaved,
    kadane_bias_snr_decimate_circular_interleaved_f32,
    kadane_bias_snr_decimate_interleaved,
    kadane_bias_snr_decimate_interleaved_f32,
    kadane_bias_snr_interleaved,
    kadane_bias_snr_interleaved_f32,
    kadane_one_circular,
    single_pulse_snr_decimate,
    single_pulse_snr_decimate_interleaved,
    single_pulse_snr_prefix,
    single_pulse_snr_prefix_interleaved,
)
from kadane_core.simd import tile_len



def _length(where: int, n_streams: int, multiple: int = 1) -> int:
    """Stream lengths around the tile boundaries of a block of ``n_streams`` streams (tiles depend
    on the stream count), rounded up to ``multiple``."""
    tile = tile_len(n_streams)
    n = [1, 2, 3, 7, 129, tile - 1, tile, tile + 1, 2 * tile + 5][where]
    return -(-n // multiple) * multiple


WHERE = range(9)


def _streams(seed: int, n_streams: int, n: int, *, integer: bool = False) -> np.ndarray:
    """Row-major streams (S, N): noise with one box each, or small integers (many exact ties)."""
    rng = np.random.default_rng(seed)
    if integer:
        return rng.integers(-2, 3, size=(n_streams, n)).astype(np.float32)
    rows = rng.standard_normal((n_streams, n)).astype(np.float32)
    for row in rows:
        width = int(rng.integers(1, min(n, 64) + 1))
        start = int(rng.integers(0, n - width + 1))
        row[start : start + width] += np.float32(rng.uniform(0.0, 8.0) / np.sqrt(width))
    return rows


def _assert_rows_match(result, rows, oracle) -> None:
    snrs, widths, starts = result
    for s, row in enumerate(rows):
        ref_snr, ref_width, ref_start = oracle(row)
        assert (int(widths[s]), int(starts[s])) == (ref_width, ref_start), f"stream {s}"
        assert snrs[s] == pytest.approx(ref_snr, rel=1e-6, abs=1e-6), f"stream {s}"


@pytest.mark.parametrize("n", [1, 5, 64, 1000])
def test_interleave_streams_transposes(n):
    rows = _streams(n, 7, n)
    assert np.array_equal(interleave_streams(rows), rows.T)


@pytest.mark.parametrize("where", WHERE)
@pytest.mark.parametrize(("n_streams", "n_biases"), [(1, 1), (5, 2), (16, 3), (33, 2)])
def test_kadane_bank_matches_oracle(where, n_streams, n_biases):
    n = _length(where, n_streams)
    rows = _streams(1000 * n + n_streams, n_streams, n, integer=n_streams == 5)
    biases = np.sort(np.random.default_rng(n).uniform(0.05, 2.0, n_biases)).astype(np.float32)
    if n_biases > 2:
        biases[1] = biases[0]  # a tie between biases
    block = interleave_streams(rows)
    _assert_rows_match(kadane_bias_snr_interleaved(block, biases), rows, lambda r: kadane_bias_snr(r, biases))
    _assert_rows_match(
        kadane_bias_snr_circular_interleaved(block, biases), rows, lambda r: kadane_bias_snr_circular(r, biases)
    )


@pytest.mark.parametrize("where", WHERE)
@pytest.mark.parametrize("factor", [0, 1, 2, 3, 4, 5])
def test_decimated_kadane_matches_oracle(where, factor):
    n = _length(where, 19)
    rows = _streams(10 * n + factor, 19, n)
    bias, decimated_bias = 0.8, 0.4
    result = kadane_bias_snr_decimate_interleaved(interleave_streams(rows), bias, decimated_bias, factor)
    _assert_rows_match(result, rows, lambda r: kadane_bias_snr_decimate(r, bias, decimated_bias, factor))


@pytest.mark.parametrize("where", [3, 5, 7, 8])
@pytest.mark.parametrize("factor", [0, 1, 2, 3, 4, 5])
def test_circular_decimated_kadane_matches_oracle(where, factor):
    n = _length(where, 19, multiple=60)  # divisible by every factor 1..5
    rows = _streams(10 * n + factor, 19, n)
    bias, decimated_bias = 0.8, 0.4
    result = kadane_bias_snr_decimate_circular_interleaved(interleave_streams(rows), bias, decimated_bias, factor)
    _assert_rows_match(result, rows, lambda r: kadane_bias_snr_decimate_circular(r, bias, decimated_bias, factor))


def test_circular_decimated_oracle_is_the_two_circular_passes():
    """At factor 1 the decimated stream is the stream itself, so the oracle is the better of two
    circular Kadane passes; at any factor its window is a real (wrapped) window of the stream."""
    rng = np.random.default_rng(3)
    for _ in range(20):
        row = rng.standard_normal(96).astype(np.float32)
        row[90:] += 1.5
        row[:4] += 1.5  # a box across the wrap
        a = kadane_one_circular(row, 0.9)
        b = kadane_one_circular(row, 0.3)
        best = max((a[0] / np.sqrt(a[1]), a[1], a[2]), (b[0] / np.sqrt(b[1]), b[1], b[2]), key=lambda c: c[0])
        snr, width, start = kadane_bias_snr_decimate_circular(row, 0.9, 0.3, 1)
        assert snr == pytest.approx(best[0], rel=1e-6)
        for factor in (2, 3, 4):
            snr, width, start = kadane_bias_snr_decimate_circular(row, 0.9, 0.3, factor)
            window = row[(start + np.arange(width)) % len(row)]
            assert snr == pytest.approx(float(window.sum(dtype=np.float64)) / np.sqrt(width), rel=1e-4, abs=1e-4)
    with pytest.raises(ValueError):
        kadane_bias_snr_decimate_circular(np.zeros(10, dtype=np.float32), 0.5, 0.5, 3)
    with pytest.raises(ValueError):
        kadane_bias_snr_decimate_circular_interleaved(np.zeros((10, 2), dtype=np.float32), 0.5, 0.5, 3)


@pytest.mark.parametrize("circular", [False, True])
@pytest.mark.parametrize("kind", ["bank", "decimate2", "decimate3", "decimate4"])
def test_float32_kernels_report_true_snr_and_track_float64(kind, circular):
    """The float32-accumulation kernels return the true SNR of a real window, never above the
    dense search, and the float64 kernel's window in almost every stream."""
    n = 480  # divisible by 2, 3, 4
    rows = _streams(7, 200, n)
    block = interleave_streams(rows)
    biases = np.asarray([0.36, 1.1], dtype=np.float32)
    if kind == "bank":
        fast = (kadane_bias_snr_circular_interleaved_f32 if circular else kadane_bias_snr_interleaved_f32)(block, biases)
        exact = (kadane_bias_snr_circular_interleaved if circular else kadane_bias_snr_interleaved)(block, biases)
    else:
        f = int(kind[-1])
        fn32 = kadane_bias_snr_decimate_circular_interleaved_f32 if circular else kadane_bias_snr_decimate_interleaved_f32
        fn64 = kadane_bias_snr_decimate_circular_interleaved if circular else kadane_bias_snr_decimate_interleaved
        fast, exact = fn32(block, 0.95, 0.66, f), fn64(block, 0.95, 0.66, f)
    dense = (boxcar_snr_prefix if circular else single_pulse_snr_prefix)
    all_widths = generate_consecutive_width_trials(n)
    same = 0
    for s, row in enumerate(rows):
        snr, width, start = float(fast[0][s]), int(fast[1][s]), int(fast[2][s])
        window = row[(start + np.arange(width)) % n] if circular else row[start : start + width]
        assert circular or start + width <= n
        assert snr == pytest.approx(float(window.sum(dtype=np.float64)) / np.sqrt(width), rel=1e-6, abs=1e-6)
        assert snr <= dense(row, all_widths)[0] + 1e-4
        if (width, start) == (int(exact[1][s]), int(exact[2][s])):
            same += 1
        else:
            assert snr == pytest.approx(float(exact[0][s]), rel=1e-3)
    assert same >= 0.99 * len(rows)


BANKS = {
    "power2": generate_power2_width_trials(128),
    "consecutive32": generate_consecutive_width_trials(32),
    "consecutive128": generate_consecutive_width_trials(128),
    "geometric": generate_geometric_width_trials(128),  # riptide ratio 1.5: 1, 2, 3, 4, 6, ..., 94
    "unsorted": np.asarray([16, 3, 3, 200, 1, 64, 5000, 7], dtype=np.int64),
}


@pytest.mark.parametrize("where", WHERE)
@pytest.mark.parametrize("bank", list(BANKS))
def test_boxcar_banks_match_oracles(where, bank):
    n = _length(where, 17)
    widths = np.ascontiguousarray(BANKS[bank], dtype=np.int64)
    for integer in (False, True):
        rows = _streams(n + len(widths), 17, n, integer=integer)
        block = interleave_streams(rows)
        _assert_rows_match(
            single_pulse_snr_prefix_interleaved(block, widths), rows, lambda r: single_pulse_snr_prefix(r, widths)
        )
        if n >= 2:  # the circular oracle's prefix wraps modulo N
            _assert_rows_match(
                boxcar_snr_prefix_interleaved(block, widths), rows, lambda r: boxcar_snr_prefix(r, widths)
            )


@pytest.mark.parametrize("n", [1, 7, 256, 1000, 4096, 2 * 4096 + 3])
@pytest.mark.parametrize("max_width", [1, 8, 128, 1000, 5000])
def test_decimated_boxcar_matches_oracle(n, max_width):
    for integer in (False, True):
        rows = _streams(n * 7 + max_width, 21, n, integer=integer)
        result = single_pulse_snr_decimate_interleaved(interleave_streams(rows), max_width)
        _assert_rows_match(result, rows, lambda r: single_pulse_snr_decimate(r, max_width))


@pytest.mark.parametrize("n", [63, 64, 65, 200, 2**14, 2**14 + 64 * 3 + 5])
@pytest.mark.parametrize("n_streams", [16, 64, 65, 130])
def test_decimated_boxcar_block_shapes(n, n_streams):
    """The vector scan's structure: 64-row sub-blocks, chunks of 128 rows below N = 2**14 and 256
    rows above, rows after the last sub-block, and bands of 64 lanes, whole and partial."""
    for integer in (False, True):
        rows = _streams(n + n_streams, n_streams, n, integer=integer)
        block = interleave_streams(rows)
        for max_width in (64, 128, 1 << 20):
            result = single_pulse_snr_decimate_interleaved(block, max_width)
            _assert_rows_match(result, rows, lambda r: single_pulse_snr_decimate(r, max_width))


def _per_sample_f32(block, biases, factor=None):
    """The linear float32 kernels as they were before the chunk-history version: every bias's
    per-sample recurrence with its indices (:func:`kadane_core.simd._run_bank` /
    ``_run_decimate``), then the same re-scoring and first-best choice."""
    from kadane_core import simd

    n, n_lanes = block.shape
    lowest = np.float32(-3.0e38)
    passes = []  # (state, bias-index scale f)
    if factor is None:
        state = np.empty((len(biases), 5, n_lanes), dtype=np.float32)
        for k in range(len(biases)):
            simd._reset_state(state[k], lowest)
        simd._run_bank(block, biases, state, np.arange(n + 1).astype(np.float32), np.float32(0.0), False)
        passes = [(state[k], 1) for k in range(len(biases))]
    else:
        bias, decimated_bias = biases
        f = max(factor, 1)
        n_blocks = n // factor if factor >= 1 else 0
        stream, dec = np.empty((5, n_lanes), dtype=np.float32), np.empty((5, n_lanes), dtype=np.float32)
        simd._reset_state(stream, lowest)
        simd._reset_state(dec, lowest)
        simd._run_decimate(
            block, f, np.float32(bias), np.float32(decimated_bias), np.float32(1.0 / np.sqrt(f)), stream, dec,
            np.arange(n + 1).astype(np.float32), np.arange(n_blocks + 1).astype(np.float32),
            np.empty((simd.tile_len(n_lanes) // f, n_lanes), dtype=np.float32), np.float32(0.0), False,
        )
        passes = [(stream, 1)] + ([(dec, f)] if n_blocks > 0 else [])
    out = (np.empty(n_lanes, dtype=np.float32), np.empty(n_lanes, dtype=np.int64), np.empty(n_lanes, dtype=np.int64))
    for lane in range(n_lanes):
        top = -np.inf
        for state, f in passes:
            st = int(state[2, lane])
            w = int(state[3, lane]) - st + 1
            snr = simd._true_snr(block, lane, st * f, w * f)
            if snr > top:
                top = snr
                out[0][lane], out[1][lane], out[2][lane] = snr, w * f, st * f
    return out


@pytest.mark.parametrize("n", [1, 7, 64, 65, 1000, 2**14 + 3])
@pytest.mark.parametrize("n_streams", [16, 21, 64, 65, 130])
def test_float32_kernels_equal_the_per_sample_recurrence(n, n_streams):
    """The linear float32 kernels keep only running values per pass and recover the windows from a
    chunk history; they return, bit for bit, what the per-sample recurrence returns: on noise with
    boxes, on tie-heavy integers, and on long positive runs that begin chunks before their best end."""
    for kind in ("noise", "integer", "runs"):
        rows = _streams(n + n_streams, n_streams, n, integer=kind == "integer")
        scale = np.float32(0.2) if kind == "runs" else np.float32(1.0)
        if kind == "runs":
            rows += np.float32(0.3)
        block = interleave_streams(rows)
        for k in (1, 2, 3):
            biases = (np.geomspace(0.36, 1.6, k) * scale).astype(np.float32)
            got = kadane_bias_snr_interleaved_f32(block, biases)
            want = _per_sample_f32(block, biases)
            for g, w in zip(got, want):
                assert np.array_equal(g, w)
        for factor in (0, 1, 2, 3, 4, 5):
            biases = (0.95 * scale, 0.66 * scale)
            got = kadane_bias_snr_decimate_interleaved_f32(block, biases[0], biases[1], factor)
            want = _per_sample_f32(block, biases, factor)
            for g, w in zip(got, want):
                assert np.array_equal(g, w)
