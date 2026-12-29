"""SIMD kernels over stream-interleaved blocks: many streams side by side, one per vector lane.

A block holds ``S`` streams sample-major: ``block[t, s]`` is sample ``t`` of stream ``s`` (shape
``(N, S)``, C-contiguous). One vector load then reads the same sample of consecutive streams, and
every recurrence of the searches (Kadane's running sum, the prefix sum, a running maximum)
advances in all lanes at once. The loops are written for LLVM's loop vectorizer: the loop over
lanes is innermost and element-wise, four time steps are written out inside it so the state stays
in registers across them, and all state of one kind lives in one array. A single stream is a
latency-bound chain; a block of streams is throughput-bound, which is where the speed comes from.

The linear float32 Kadane kernels and the decimated power-of-two scan go further, with explicit
vector code (:mod:`kadane_core.vector`): the state of 64 lanes stays in registers for the whole
pass, the block is read once in row order (the order the hardware prefetchers follow best), and
the hot loop keeps only running values (sums and maxima); the window of each stream is recovered
afterwards from a short per-chunk history, by replaying one chunk.

Every kernel returns, for each stream, exactly what its single-stream oracle in
:mod:`kadane_core.core` returns: the same window and the same statistic, from the same
arithmetic in the same order (asserted in ``tests/test_simd.py``). ``interleave_streams`` builds a
block from row-major streams; the conversion is a separate step, shared by every search.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
from numba import njit, types
from numba.extending import intrinsic

from kadane_core import vector as vec
from kadane_core.core import _FAST, _decimate_pick

TILE_ELEMENTS = 65536  # samples x streams per tile: 256 KB of float32, so a tile and its derived arrays stay in L2
_F32_LOWEST = np.float32(-np.finfo(np.float32).max)
# The kernels built on :mod:`kadane_core.vector` and every function they call are compiled with these
# flags, not ``fastmath=True``: Numba compiles a callee with its caller's fast-math flags, and with
# reassociation or contraction LLVM may regroup their sums or fuse a product into the next addition
# (an FMA rounds once), which would no longer be the arithmetic written. Nor nnan and ninf: under them
# LLVM may assume no sample is NaN, and a NaN must reach the Kadane resets, where it ends the run.
_EXACT = {"nsz"}


@njit(cache=True)
def tile_len(n_lanes: int) -> int:
    """Samples per tile for a block of ``n_lanes`` streams: about ``TILE_ELEMENTS / n_lanes``, a
    multiple of 12 (so of every decimation factor 1..4 and of the four-step groups), at least 12."""
    return max(12, (TILE_ELEMENTS // max(n_lanes, 1)) // 12 * 12)


# ----------------------------------------------------------------------------- layout


@njit(
    "f4[:, ::1](f4[:, ::1])",
    cache=True,
    fastmath=True,
)
def interleave_streams(rows: npt.NDArray[np.float32]) -> npt.NDArray[np.float32]:
    """Row-major streams ``(S, N)`` to a stream-interleaved block ``(N, S)``.

    Transposed in 16 x 16 squares through a buffer in L1: each stream's 16 samples are read as one
    cache line and each block row is written contiguously.
    """
    n_streams, n = rows.shape
    block = np.empty((n, n_streams), dtype=np.float32)
    square = np.empty((16, 16), dtype=np.float32)
    for t0 in range(0, n, 16):
        t1 = min(t0 + 16, n)
        for s0 in range(0, n_streams, 16):
            s1 = min(s0 + 16, n_streams)
            for s in range(s0, s1):
                row = rows[s]
                for t in range(t0, t1):
                    square[t - t0, s - s0] = row[t]
            for t in range(t0, t1):
                out = block[t]
                src = square[t - t0]
                for s in range(s0, s1):
                    out[s] = src[s - s0]
    return block


# ----------------------------------------------------------------------------- Kadane


@njit(inline="always", fastmath=_FAST)
def _kadane_step(c, b, st, en, tp, v, at, at_next, zero):
    """One step of :func:`kadane_core.core.kadane_one` on the biased value ``v`` at index ``at``."""
    c = c + v
    better = c > b
    b = c if better else b
    st = tp if better else st
    en = at if better else en
    reset = not c >= zero  # below zero or NaN: a NaN ends the run
    c = zero if reset else c
    tp = at_next if reset else tp
    return c, b, st, en, tp


@njit(cache=True, fastmath=_FAST)
def _kadane_lanes(values, bias, zero, state, pos):
    """Advance every lane's Kadane state over the rows of ``values`` (T, S).

    ``state`` is (5, S): running sum, best biased sum, start, end, reset index, all in the
    accumulator dtype; ``pos[t]`` is the absolute index of row ``t`` (``T + 1`` entries).
    """
    n_rows, n_lanes = values.shape
    n4 = n_rows - n_rows % 4
    for t in range(0, n4, 4):
        x0 = values[t]
        x1 = values[t + 1]
        x2 = values[t + 2]
        x3 = values[t + 3]
        p0 = pos[t]
        p1 = pos[t + 1]
        p2 = pos[t + 2]
        p3 = pos[t + 3]
        p4 = pos[t + 4]
        for lane in range(n_lanes):
            c, b, st, en, tp = state[0, lane], state[1, lane], state[2, lane], state[3, lane], state[4, lane]
            c, b, st, en, tp = _kadane_step(c, b, st, en, tp, x0[lane] - bias, p0, p1, zero)
            c, b, st, en, tp = _kadane_step(c, b, st, en, tp, x1[lane] - bias, p1, p2, zero)
            c, b, st, en, tp = _kadane_step(c, b, st, en, tp, x2[lane] - bias, p2, p3, zero)
            c, b, st, en, tp = _kadane_step(c, b, st, en, tp, x3[lane] - bias, p3, p4, zero)
            state[0, lane], state[1, lane], state[2, lane], state[3, lane], state[4, lane] = c, b, st, en, tp
    for t in range(n4, n_rows):
        x = values[t]
        p = pos[t]
        p_next = pos[t + 1]
        for lane in range(n_lanes):
            c, b, st, en, tp = state[0, lane], state[1, lane], state[2, lane], state[3, lane], state[4, lane]
            c, b, st, en, tp = _kadane_step(c, b, st, en, tp, x[lane] - bias, p, p_next, zero)
            state[0, lane], state[1, lane], state[2, lane], state[3, lane], state[4, lane] = c, b, st, en, tp


@njit(cache=True, fastmath=_FAST)
def _kadane_lanes_circular(values, bias, zero, state, pos):
    """As :func:`_kadane_lanes` for :func:`kadane_core.core.kadane_one_circular`.

    ``state`` is (11, S): the maximum recurrence (rows 0-4), the minimum recurrence kept negated
    so it is a maximum recurrence on ``-v`` (rows 5-9), and the running total (row 10).
    """
    n_rows, n_lanes = values.shape
    n4 = n_rows - n_rows % 4
    for t in range(0, n4, 4):
        x0 = values[t]
        x1 = values[t + 1]
        x2 = values[t + 2]
        x3 = values[t + 3]
        p0 = pos[t]
        p1 = pos[t + 1]
        p2 = pos[t + 2]
        p3 = pos[t + 3]
        p4 = pos[t + 4]
        for lane in range(n_lanes):
            c, b, st, en, tp = state[0, lane], state[1, lane], state[2, lane], state[3, lane], state[4, lane]
            d, e, su, ev, tq = state[5, lane], state[6, lane], state[7, lane], state[8, lane], state[9, lane]
            total = state[10, lane]
            v = x0[lane] - bias
            c, b, st, en, tp = _kadane_step(c, b, st, en, tp, v, p0, p1, zero)
            d, e, su, ev, tq = _kadane_step(d, e, su, ev, tq, -v, p0, p1, zero)
            total += v
            v = x1[lane] - bias
            c, b, st, en, tp = _kadane_step(c, b, st, en, tp, v, p1, p2, zero)
            d, e, su, ev, tq = _kadane_step(d, e, su, ev, tq, -v, p1, p2, zero)
            total += v
            v = x2[lane] - bias
            c, b, st, en, tp = _kadane_step(c, b, st, en, tp, v, p2, p3, zero)
            d, e, su, ev, tq = _kadane_step(d, e, su, ev, tq, -v, p2, p3, zero)
            total += v
            v = x3[lane] - bias
            c, b, st, en, tp = _kadane_step(c, b, st, en, tp, v, p3, p4, zero)
            d, e, su, ev, tq = _kadane_step(d, e, su, ev, tq, -v, p3, p4, zero)
            total += v
            state[0, lane], state[1, lane], state[2, lane], state[3, lane], state[4, lane] = c, b, st, en, tp
            state[5, lane], state[6, lane], state[7, lane], state[8, lane], state[9, lane] = d, e, su, ev, tq
            state[10, lane] = total
    for t in range(n4, n_rows):
        x = values[t]
        p = pos[t]
        p_next = pos[t + 1]
        for lane in range(n_lanes):
            c, b, st, en, tp = state[0, lane], state[1, lane], state[2, lane], state[3, lane], state[4, lane]
            d, e, su, ev, tq = state[5, lane], state[6, lane], state[7, lane], state[8, lane], state[9, lane]
            v = x[lane] - bias
            c, b, st, en, tp = _kadane_step(c, b, st, en, tp, v, p, p_next, zero)
            d, e, su, ev, tq = _kadane_step(d, e, su, ev, tq, -v, p, p_next, zero)
            state[0, lane], state[1, lane], state[2, lane], state[3, lane], state[4, lane] = c, b, st, en, tp
            state[5, lane], state[6, lane], state[7, lane], state[8, lane], state[9, lane] = d, e, su, ev, tq
            state[10, lane] += v


@njit(cache=True, fastmath=_FAST)
def _kadane_lanes_sums4(values, bias, zero, state, pos, sums, scale):
    """:func:`_kadane_lanes` that also writes the block sums of decimation factor 4.

    ``sums[g, s]`` is rows ``4g .. 4g + 3`` of lane ``s`` added from ``zero`` in sample order, times
    ``scale`` (the expression of :func:`_block_sums`), computed while the samples are in registers,
    so the block sums cost no second read of the tile. Rows after the last whole group get the plain
    step and no sum. (At factor 2 the same fusion, two sums per group, runs slower than the separate
    passes on the EPYC, so it is not used.)
    """
    n_rows, n_lanes = values.shape
    n4 = n_rows - n_rows % 4
    for t in range(0, n4, 4):
        x0 = values[t]
        x1 = values[t + 1]
        x2 = values[t + 2]
        x3 = values[t + 3]
        p0 = pos[t]
        p1 = pos[t + 1]
        p2 = pos[t + 2]
        p3 = pos[t + 3]
        p4 = pos[t + 4]
        out = sums[t // 4]
        for lane in range(n_lanes):
            a0, a1, a2, a3 = x0[lane], x1[lane], x2[lane], x3[lane]
            c, b, st, en, tp = state[0, lane], state[1, lane], state[2, lane], state[3, lane], state[4, lane]
            c, b, st, en, tp = _kadane_step(c, b, st, en, tp, a0 - bias, p0, p1, zero)
            c, b, st, en, tp = _kadane_step(c, b, st, en, tp, a1 - bias, p1, p2, zero)
            c, b, st, en, tp = _kadane_step(c, b, st, en, tp, a2 - bias, p2, p3, zero)
            c, b, st, en, tp = _kadane_step(c, b, st, en, tp, a3 - bias, p3, p4, zero)
            state[0, lane], state[1, lane], state[2, lane], state[3, lane], state[4, lane] = c, b, st, en, tp
            out[lane] = ((((zero + a0) + a1) + a2) + a3) * scale
    for t in range(n4, n_rows):
        x = values[t]
        p = pos[t]
        p_next = pos[t + 1]
        for lane in range(n_lanes):
            c, b, st, en, tp = state[0, lane], state[1, lane], state[2, lane], state[3, lane], state[4, lane]
            c, b, st, en, tp = _kadane_step(c, b, st, en, tp, x[lane] - bias, p, p_next, zero)
            state[0, lane], state[1, lane], state[2, lane], state[3, lane], state[4, lane] = c, b, st, en, tp


@njit(cache=True, fastmath=_FAST)
def _kadane_lanes_circular_sums4(values, bias, zero, state, pos, sums, scale):
    """:func:`_kadane_lanes_circular` that also writes the block sums of decimation factor 4, as
    :func:`_kadane_lanes_sums4`."""
    n_rows, n_lanes = values.shape
    n4 = n_rows - n_rows % 4
    for t in range(0, n4, 4):
        x0 = values[t]
        x1 = values[t + 1]
        x2 = values[t + 2]
        x3 = values[t + 3]
        p0 = pos[t]
        p1 = pos[t + 1]
        p2 = pos[t + 2]
        p3 = pos[t + 3]
        p4 = pos[t + 4]
        out = sums[t // 4]
        for lane in range(n_lanes):
            a0, a1, a2, a3 = x0[lane], x1[lane], x2[lane], x3[lane]
            c, b, st, en, tp = state[0, lane], state[1, lane], state[2, lane], state[3, lane], state[4, lane]
            d, e, su, ev, tq = state[5, lane], state[6, lane], state[7, lane], state[8, lane], state[9, lane]
            total = state[10, lane]
            v = a0 - bias
            c, b, st, en, tp = _kadane_step(c, b, st, en, tp, v, p0, p1, zero)
            d, e, su, ev, tq = _kadane_step(d, e, su, ev, tq, -v, p0, p1, zero)
            total += v
            v = a1 - bias
            c, b, st, en, tp = _kadane_step(c, b, st, en, tp, v, p1, p2, zero)
            d, e, su, ev, tq = _kadane_step(d, e, su, ev, tq, -v, p1, p2, zero)
            total += v
            v = a2 - bias
            c, b, st, en, tp = _kadane_step(c, b, st, en, tp, v, p2, p3, zero)
            d, e, su, ev, tq = _kadane_step(d, e, su, ev, tq, -v, p2, p3, zero)
            total += v
            v = a3 - bias
            c, b, st, en, tp = _kadane_step(c, b, st, en, tp, v, p3, p4, zero)
            d, e, su, ev, tq = _kadane_step(d, e, su, ev, tq, -v, p3, p4, zero)
            total += v
            state[0, lane], state[1, lane], state[2, lane], state[3, lane], state[4, lane] = c, b, st, en, tp
            state[5, lane], state[6, lane], state[7, lane], state[8, lane], state[9, lane] = d, e, su, ev, tq
            state[10, lane] = total
            out[lane] = ((((zero + a0) + a1) + a2) + a3) * scale
    for t in range(n4, n_rows):
        x = values[t]
        p = pos[t]
        p_next = pos[t + 1]
        for lane in range(n_lanes):
            c, b, st, en, tp = state[0, lane], state[1, lane], state[2, lane], state[3, lane], state[4, lane]
            d, e, su, ev, tq = state[5, lane], state[6, lane], state[7, lane], state[8, lane], state[9, lane]
            v = x[lane] - bias
            c, b, st, en, tp = _kadane_step(c, b, st, en, tp, v, p, p_next, zero)
            d, e, su, ev, tq = _kadane_step(d, e, su, ev, tq, -v, p, p_next, zero)
            state[0, lane], state[1, lane], state[2, lane], state[3, lane], state[4, lane] = c, b, st, en, tp
            state[5, lane], state[6, lane], state[7, lane], state[8, lane], state[9, lane] = d, e, su, ev, tq
            state[10, lane] += v


@njit(cache=True, fastmath=_FAST)
def _block_sums(values, factor, scale, zero, sums):
    """``sums[j, s]`` = the sum of ``values[j*factor : (j+1)*factor, s]``, times ``scale``.

    The samples are added one after another from ``zero``, in the dtype of ``zero`` and ``sums``:
    in float64 this is the decimated pass of :func:`kadane_core.core.kadane_bias_snr_decimate`.
    Factors 2, 3 and 4 add a block in registers and store it once; other factors accumulate in
    ``sums``.
    """
    n_blocks, n_lanes = sums.shape
    if factor == 4:
        for j in range(n_blocks):
            x0, x1, x2, x3 = values[4 * j], values[4 * j + 1], values[4 * j + 2], values[4 * j + 3]
            out = sums[j]
            for lane in range(n_lanes):
                out[lane] = ((((zero + x0[lane]) + x1[lane]) + x2[lane]) + x3[lane]) * scale
    elif factor == 3:
        for j in range(n_blocks):
            x0, x1, x2 = values[3 * j], values[3 * j + 1], values[3 * j + 2]
            out = sums[j]
            for lane in range(n_lanes):
                out[lane] = (((zero + x0[lane]) + x1[lane]) + x2[lane]) * scale
    elif factor == 2:
        for j in range(n_blocks):
            x0, x1 = values[2 * j], values[2 * j + 1]
            out = sums[j]
            for lane in range(n_lanes):
                out[lane] = ((zero + x0[lane]) + x1[lane]) * scale
    else:
        for j in range(n_blocks):
            acc = sums[j]
            for lane in range(n_lanes):
                acc[lane] = zero
            for r in range(factor):
                x = values[j * factor + r]
                for lane in range(n_lanes):
                    acc[lane] += x[lane]
            for lane in range(n_lanes):
                acc[lane] *= scale


@njit(cache=True)
def _reset_state(state, lowest):
    """Kadane state before the first sample: sums, indices and totals zero, every best (rows 1
    and 6 of the circular state) at ``lowest``."""
    state[:] = 0.0
    for row in range(1, state.shape[0], 5):
        state[row] = lowest


# The runners below are shared by the float64 kernels (exact: the oracles' arithmetic) and the
# float32 kernels (twice the lanes per vector; windows re-scored on the block). They take the
# state, positions and constants in the accumulator dtype.


@njit(cache=True, fastmath=_FAST)
def _run_bank(block, biases, state, pos, zero, circular):
    """Every bias's Kadane pass over the block, tile by tile (the tile is read once per bias
    while it is in cache). ``state`` is (K, 5 or 11, S)."""
    n, n_lanes = block.shape
    tile = tile_len(n_lanes)
    for t0 in range(0, n, tile):
        t1 = min(t0 + tile, n)
        for k in range(len(biases)):
            bias = zero + biases[k]
            if circular:
                _kadane_lanes_circular(block[t0:t1], bias, zero, state[k], pos[t0 : t1 + 1])
            else:
                _kadane_lanes(block[t0:t1], bias, zero, state[k], pos[t0 : t1 + 1])


@njit(cache=True, fastmath=_FAST)
def _run_decimate(block, factor, bias, decimated_bias, scale, stream_state, dec_state, pos, dec_pos, sums, zero, circular):
    """The two passes of the decimated bank, tile by tile: the samples, then the tile's block
    sums, built while the tile is in cache, then the decimated pass on them. At factor 4 the stream
    pass writes the block sums itself (:func:`_kadane_lanes_sums4`). (Running both recurrences in
    one lane loop spills registers and is slower.) Tiles hold whole blocks."""
    n, n_lanes = block.shape
    n_blocks = len(dec_pos) - 1
    tile = tile_len(n_lanes)
    tile -= tile % factor
    fused = factor == 4 and n_blocks > 0
    for t0 in range(0, n, tile):
        t1 = min(t0 + tile, n)
        if fused and circular:
            _kadane_lanes_circular_sums4(block[t0:t1], bias, zero, stream_state, pos[t0 : t1 + 1], sums, scale)
        elif fused:
            _kadane_lanes_sums4(block[t0:t1], bias, zero, stream_state, pos[t0 : t1 + 1], sums, scale)
        elif circular:
            _kadane_lanes_circular(block[t0:t1], bias, zero, stream_state, pos[t0 : t1 + 1])
        else:
            _kadane_lanes(block[t0:t1], bias, zero, stream_state, pos[t0 : t1 + 1])
        if n_blocks > 0:
            j0 = t0 // factor
            j1 = min(t1 // factor, n_blocks)
            if j1 > j0:
                if not fused:
                    _block_sums(block[t0:t1], factor, scale, zero, sums[: j1 - j0])
                if circular:
                    _kadane_lanes_circular(sums[: j1 - j0], decimated_bias, zero, dec_state, dec_pos[j0 : j1 + 1])
                else:
                    _kadane_lanes(sums[: j1 - j0], decimated_bias, zero, dec_state, dec_pos[j0 : j1 + 1])


@njit(cache=True, fastmath=_FAST)
def _circular_pick(state, lane, bias, size):
    """The result of :func:`kadane_core.core.kadane_one_circular` from one lane's (11, S) state:
    (unbiased sum rounded to float32, width, start)."""
    max_sum = state[1, lane]
    start_max = np.int64(state[2, lane])
    end_max = np.int64(state[3, lane])
    min_sum = -state[6, lane]
    start_min = np.int64(state[7, lane])
    end_min = np.int64(state[8, lane])
    total = state[10, lane]
    best_biased = max_sum
    best_start = start_max
    best_width = end_max - start_max + 1
    wrapped_width = size - (end_min - start_min + 1)
    if wrapped_width > 0:
        wrapped_sum = total - min_sum
        if wrapped_sum > best_biased:
            best_biased = wrapped_sum
            best_start = (end_min + 1) % size
            best_width = wrapped_width
    return np.float32(best_biased + best_width * bias), best_width, best_start


@njit(cache=True, fastmath=_FAST)
def _true_snr(block, lane, start, width):
    """``sum / sqrt(width)`` of the window of stream ``lane`` (float64; wraps around the end); -inf for
    no window (width 0: a pass whose best never rose, every sample NaN or -inf)."""
    if width == 0:
        return -np.inf
    n = block.shape[0]
    total = 0.0
    for i in range(width):
        total += np.float64(block[(start + i) % n, lane])
    return total / np.sqrt(width)


@njit(
    "Tuple((f4[::1], i8[::1], i8[::1]))(f4[:, ::1], f4[::1])",
    cache=True,
    fastmath=_FAST,
)
def kadane_bias_snr_interleaved(
    block: npt.NDArray[np.float32],
    biases: npt.NDArray[np.float32],
) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.int64], npt.NDArray[np.int64]]:
    """:func:`kadane_core.core.kadane_bias_snr` on every stream of a block, all streams per vector.

    Tile by tile, each bias runs one Kadane pass over all lanes (float64 accumulation, as the
    oracle); per stream the passes are re-scored with ``sum / sqrt(width)`` and the first best
    bias is kept. Linear only. Returns per-stream arrays (best_snr, width, start).
    """
    n, n_lanes = block.shape
    n_biases = len(biases)
    lowest = -np.finfo(np.float64).max
    state = np.empty((n_biases, 5, n_lanes), dtype=np.float64)
    for k in range(n_biases):
        _reset_state(state[k], lowest)
    _run_bank(block, biases, state, np.arange(n + 1).astype(np.float64), np.float64(0.0), False)
    best_snr = np.empty(n_lanes, dtype=np.float32)
    best_w = np.empty(n_lanes, dtype=np.int64)
    best_start = np.empty(n_lanes, dtype=np.int64)
    for lane in range(n_lanes):
        top = lowest
        top_w: int | np.int64 = 1
        top_start: int | np.int64 = 0
        for k in range(n_biases):
            st = np.int64(state[k, 2, lane])
            w = np.int64(state[k, 3, lane]) - st + 1
            # recover the unbiased sum, rounded to float32 as kadane_one returns it
            snr = np.float32(state[k, 1, lane] + w * np.float64(biases[k])) / np.sqrt(w)
            if snr > top:
                top, top_w, top_start = snr, w, st
        best_snr[lane], best_w[lane], best_start[lane] = top, top_w, top_start
    return best_snr, best_w, best_start


@njit(
    "Tuple((f8[::1], i8[::1], i8[::1]))(f4[:, ::1], f4[::1])",
    cache=True,
    fastmath=_FAST,
)
def kadane_bias_snr_circular_interleaved(
    block: npt.NDArray[np.float32],
    biases: npt.NDArray[np.float32],
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.int64], npt.NDArray[np.int64]]:
    """:func:`kadane_core.core.kadane_bias_snr_circular` on every stream of a block.

    Each lane runs the maximum and the minimum recurrence and the running total of
    :func:`kadane_core.core.kadane_one_circular`. Returns per-stream arrays (best_snr, width, start).
    """
    n, n_lanes = block.shape
    n_biases = len(biases)
    lowest = -np.finfo(np.float64).max
    state = np.empty((n_biases, 11, n_lanes), dtype=np.float64)
    for k in range(n_biases):
        _reset_state(state[k], lowest)
    _run_bank(block, biases, state, np.arange(n + 1).astype(np.float64), np.float64(0.0), True)
    best_snr = np.empty(n_lanes, dtype=np.float64)
    best_w = np.empty(n_lanes, dtype=np.int64)
    best_start = np.empty(n_lanes, dtype=np.int64)
    for lane in range(n_lanes):
        top = lowest
        top_w = 1
        top_start = 0
        for k in range(n_biases):
            s, w, st = _circular_pick(state[k], lane, np.float64(biases[k]), n)
            snr = s / np.sqrt(w)
            if snr > top:
                top, top_w, top_start = snr, w, st
        best_snr[lane], best_w[lane], best_start[lane] = top, top_w, top_start
    return best_snr, best_w, best_start


@njit(
    "Tuple((f4[::1], i8[::1], i8[::1]))(f4[:, ::1], f8, f8, i8)",
    cache=True,
    fastmath=_FAST,
)
def kadane_bias_snr_decimate_interleaved(
    block: npt.NDArray[np.float32],
    bias: float,
    decimated_bias: float,
    factor: int,
) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.int64], npt.NDArray[np.int64]]:
    """:func:`kadane_core.core.kadane_bias_snr_decimate` on every stream of a block.

    Tile by tile (whole decimation blocks), one Kadane pass on the samples, then the tile's
    block sums and one Kadane pass on them. Linear only. Returns per-stream arrays
    (best_snr, width, start) in input samples.
    """
    n, n_lanes = block.shape
    f = max(factor, 1)
    n_blocks = n // factor if factor >= 1 else 0
    lowest = -np.finfo(np.float64).max
    stream_state = np.empty((5, n_lanes), dtype=np.float64)
    dec_state = np.empty((5, n_lanes), dtype=np.float64)
    _reset_state(stream_state, lowest)
    _reset_state(dec_state, lowest)
    sums = np.empty((tile_len(n_lanes) // f, n_lanes), dtype=np.float64)
    _run_decimate(
        block, f, bias, decimated_bias, 1.0 / np.sqrt(f), stream_state, dec_state,
        np.arange(n + 1).astype(np.float64), np.arange(n_blocks + 1).astype(np.float64), sums, np.float64(0.0), False,
    )
    best_snr = np.empty(n_lanes, dtype=np.float32)
    best_w = np.empty(n_lanes, dtype=np.int64)
    best_start = np.empty(n_lanes, dtype=np.int64)
    for lane in range(n_lanes):
        passes = (
            stream_state[1, lane],
            np.int64(stream_state[2, lane]),
            np.int64(stream_state[3, lane]),
            dec_state[1, lane],
            np.int64(dec_state[2, lane]),
            np.int64(dec_state[3, lane]),
        )
        best_snr[lane], best_w[lane], best_start[lane] = _decimate_pick(passes, n_blocks, bias, decimated_bias, f)
    return best_snr, best_w, best_start


@njit(
    "Tuple((f4[::1], i8[::1], i8[::1]))(f4[:, ::1], f8, f8, i8)",
    cache=True,
    fastmath=_FAST,
)
def kadane_bias_snr_decimate_circular_interleaved(
    block: npt.NDArray[np.float32],
    bias: float,
    decimated_bias: float,
    factor: int,
) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.int64], npt.NDArray[np.int64]]:
    """:func:`kadane_core.core.kadane_bias_snr_decimate_circular` on every stream of a block.

    ``factor`` must divide the stream length (the decimated stream then wraps onto whole
    blocks). Returns per-stream arrays (best_snr, width, start) in input samples.
    """
    n, n_lanes = block.shape
    f = max(factor, 1)
    if factor >= 1 and n % factor != 0:
        raise ValueError("the decimation factor must divide the stream length for a circular search")
    n_blocks = n // factor if factor >= 1 else 0
    lowest = -np.finfo(np.float64).max
    stream_state = np.empty((11, n_lanes), dtype=np.float64)
    dec_state = np.empty((11, n_lanes), dtype=np.float64)
    _reset_state(stream_state, lowest)
    _reset_state(dec_state, lowest)
    sums = np.empty((tile_len(n_lanes) // f, n_lanes), dtype=np.float64)
    _run_decimate(
        block, f, bias, decimated_bias, 1.0 / np.sqrt(f), stream_state, dec_state,
        np.arange(n + 1).astype(np.float64), np.arange(n_blocks + 1).astype(np.float64), sums, np.float64(0.0), True,
    )
    best_snr = np.empty(n_lanes, dtype=np.float32)
    best_w = np.empty(n_lanes, dtype=np.int64)
    best_start = np.empty(n_lanes, dtype=np.int64)
    for lane in range(n_lanes):
        s, w, st = _circular_pick(stream_state, lane, bias, n)
        top = s / np.sqrt(w)
        top_w = w
        top_start = st
        if n_blocks > 0:
            s, w, st = _circular_pick(dec_state, lane, decimated_bias, n_blocks)
            dec_snr = s / np.sqrt(w)
            if dec_snr > top:
                top, top_w, top_start = dec_snr, w * f, st * f
        best_snr[lane], best_w[lane], best_start[lane] = top, top_w, top_start
    return best_snr, best_w, best_start


# ----------------------------------------------------------------------------- Kadane, float32
# float32 accumulation: 16 lanes per 512-bit vector instead of 8. A float32 running sum can pick a
# different window than the float64 oracle in a near-tie, so every candidate window is re-scored
# on the block (``_true_snr``) and ranked by that: the result is the true SNR of a real window,
# one-sided against the dense search. The statistical cost is measured in 02_statistics.

F32_MAX_SAMPLES = 2**24  # float32 index lanes are exact below this


# Linear float32 kernels: explicit vectors (:mod:`kadane_core.vector`), one read of the block in row
# order, and only values in the hot loop. Each pass keeps its running sum c and best b in registers,
# ``c = c + (x - bias); b = max(c, b); c = max(c, 0)`` with ``max(a, b) = a > b ? a : b``, so a NaN sum
# is reset (four vector operations per bias and sample, against nine plus the state traffic when the
# window indices are tracked too), for 64 lanes at a time. At the start of every chunk c is stored,
# and b at its end. The window is recovered per stream
# afterwards: b only rises, so its final value was reached in the last chunk where it rose; that chunk
# is replayed from its stored c with the indices tracked, and if the run began before it, the chunks
# before it are replayed back to the reset that began it. The replay is the same float32 arithmetic in
# the same order, so the windows, and the re-scored SNRs, are those of the per-sample recurrence of
# :func:`_kadane_lanes` in float32.

_F32_START = np.float32(-3.0e38)  # b before the first sample


def _lazy_scan(n_bias, n_groups, masked, decimate):
    """The hot loop of the linear float32 kernels as an intrinsic, for lanes [col0, col0 + 16 n_groups)
    (``masked``: the lanes past the block read as zero) over rows [r0, r1), r0 a chunk boundary.

    Passes: ``n_bias`` biases on the samples and, with ``decimate``, the next bias on the sums of
    ``factor`` consecutive rows times ``scale`` (whole blocks only). Pass p's c and b are read from
    and written back to ``state`` rows 2p, 2p + 1; for chunk j (``chunk`` rows), c at its start goes
    to ``hist`` row 2 P j + 2p and b at its end to row 2 P j + 2p + 1 (P passes).
    """
    n_pass = n_bias + (1 if decimate else 0)

    @intrinsic
    def scan(typingctx, block, biases, state, hist, col0, r0, r1, chunk, factor, scale):
        sig = types.void(block, biases, state, hist, types.intp, types.intp, types.intp, types.intp, types.intp,
                         types.float32)

        def codegen(context, builder, signature, args):
            a = signature.args
            blk, (b_st, _), (_, n_lanes) = vec.array_parts(context, builder, a[0], args[0])
            bp, _, _ = vec.array_parts(context, builder, a[1], args[1])
            sp, (s_st, _), _ = vec.array_parts(context, builder, a[2], args[2])
            hp, (h_st, _), _ = vec.array_parts(context, builder, a[3], args[3])
            col0, r0, r1, chunk, factor, scale = args[4:]
            c = vec.const
            zero = vec.fvec(0.0)
            cols = [builder.add(col0, c(vec.W * g)) for g in range(n_groups)]
            masks = [vec.lane_mask(builder, col, n_lanes) for col in cols] if masked else []
            bias = [vec.splat(builder, builder.load(builder.gep(bp, [c(p)])), vec.VEC) for p in range(n_pass)]
            scale_v = vec.splat(builder, scale, vec.VEC)

            def slot(p, g):  # position of pass p, group g in the carried values: (c, b)
                return 2 * (n_groups * p + g)

            def row_values(row):
                roff = builder.mul(row, b_st)
                if masked:
                    return [vec.load_masked(builder, blk, builder.add(roff, col), m) for col, m in zip(cols, masks)]
                return [vec.load(builder, blk, builder.add(roff, col)) for col in cols]

            def step(cc, bb, v):
                cc = builder.fadd(cc, v)
                bb = vec.vmax(builder, cc, bb)
                return vec.vmax(builder, cc, zero), bb  # cc > 0 ? cc : 0, so a NaN sum is reset too

            def sample_steps(cur, x):
                new = list(cur)
                for p in range(n_bias):
                    for g in range(n_groups):
                        i = slot(p, g)
                        new[i], new[i + 1] = step(new[i], new[i + 1], builder.fsub(x[g], bias[p]))
                return new

            def state_offset(p, which, g):
                return builder.add(builder.mul(c(2 * p + which), s_st), cols[g])

            init = [vec.load(builder, sp, state_offset(p, w, g)) for p in range(n_pass) for g in range(n_groups) for w in (0, 1)]
            n_chunks = builder.sdiv(builder.add(builder.sub(r1, r0), builder.sub(chunk, c(1))), chunk)
            first_chunk = builder.sdiv(r0, chunk)

            def chunk_body(ci, cur):
                cr0 = builder.add(r0, builder.mul(ci, chunk))
                cr1 = builder.add(cr0, chunk)
                cr1 = builder.select(builder.icmp_signed("<", cr1, r1), cr1, r1)
                hrow = builder.mul(builder.add(first_chunk, ci), c(2 * n_pass))

                def hist_offset(p, which, g):
                    return builder.add(builder.mul(builder.add(hrow, c(2 * p + which)), h_st), cols[g])

                for p in range(n_pass):
                    for g in range(n_groups):
                        vec.store(builder, cur[slot(p, g)], hp, hist_offset(p, 0, g))
                if not decimate:
                    out = vec.loop(builder, builder.sub(cr1, cr0), cur,
                                   lambda t, st: sample_steps(st, row_values(builder.add(cr0, t))))
                else:
                    n_blocks = builder.sdiv(builder.sub(cr1, cr0), factor)

                    def block_body(j, st):
                        row0 = builder.add(cr0, builder.mul(j, factor))
                        x0 = row_values(row0)
                        n_st = len(st)

                        def rest(r, carried):  # the block's other rows: steps, and the running sum
                            x = row_values(builder.add(builder.add(row0, c(1)), r))
                            return sample_steps(carried[:n_st], x) + [builder.fadd(s, v) for s, v in zip(carried[n_st:], x)]

                        done = vec.loop(builder, builder.sub(factor, c(1)), sample_steps(st, x0) + list(x0), rest)
                        new = list(done[:n_st])
                        for g in range(n_groups):
                            i = slot(n_bias, g)
                            v = builder.fsub(builder.fmul(done[n_st + g], scale_v), bias[n_bias])
                            new[i], new[i + 1] = step(new[i], new[i + 1], v)
                        return new

                    out = vec.loop(builder, n_blocks, cur, block_body)
                    tail = builder.add(cr0, builder.mul(n_blocks, factor))  # rows past the last whole block
                    out = vec.loop(builder, builder.sub(cr1, tail), out,
                                   lambda t, st: sample_steps(st, row_values(builder.add(tail, t))))
                for p in range(n_pass):
                    for g in range(n_groups):
                        vec.store(builder, out[slot(p, g) + 1], hp, hist_offset(p, 1, g))
                return out

            fin = vec.loop(builder, n_chunks, init, chunk_body)
            k = 0
            for p in range(n_pass):
                for g in range(n_groups):
                    for w in (0, 1):
                        vec.store(builder, fin[k], sp, state_offset(p, w, g))
                        k += 1
            return context.get_dummy_value()

        return sig, codegen

    return scan


# the hot loop per kind (one bias, two biases, one bias + the decimated pass) and band: 64 lanes, or 32
# for a narrow last band; masked when the band runs past the block
_scan_b1_64, _scan_b1_64m, _scan_b1_32, _scan_b1_32m = (_lazy_scan(1, g, m, False) for g, m in ((4, 0), (4, 1), (2, 0), (2, 1)))
_scan_b2_64, _scan_b2_64m, _scan_b2_32, _scan_b2_32m = (_lazy_scan(2, g, m, False) for g, m in ((4, 0), (4, 1), (2, 0), (2, 1)))
_scan_d_64, _scan_d_64m, _scan_d_32, _scan_d_32m = (_lazy_scan(1, g, m, True) for g, m in ((4, 0), (4, 1), (2, 0), (2, 1)))


@njit(cache=True, fastmath=_EXACT)
def _lazy_bands(kind, block, biases, state, hist, r0, r1, chunk, factor, scale):
    """The hot loop of ``kind`` (1: one bias, 2: two biases, 3: one bias + decimated) on every band."""
    n_lanes = block.shape[1]
    col0 = 0
    while col0 < n_lanes:
        left = n_lanes - col0
        wide = left > 32
        masked = left < (64 if wide else 32)
        if kind == 1:
            if wide and masked:
                _scan_b1_64m(block, biases, state, hist, col0, r0, r1, chunk, factor, scale)
            elif wide:
                _scan_b1_64(block, biases, state, hist, col0, r0, r1, chunk, factor, scale)
            elif not wide and masked:
                _scan_b1_32m(block, biases, state, hist, col0, r0, r1, chunk, factor, scale)
            elif not wide:
                _scan_b1_32(block, biases, state, hist, col0, r0, r1, chunk, factor, scale)
        elif kind == 2:
            if wide and masked:
                _scan_b2_64m(block, biases, state, hist, col0, r0, r1, chunk, factor, scale)
            elif wide:
                _scan_b2_64(block, biases, state, hist, col0, r0, r1, chunk, factor, scale)
            elif not wide and masked:
                _scan_b2_32m(block, biases, state, hist, col0, r0, r1, chunk, factor, scale)
            elif not wide:
                _scan_b2_32(block, biases, state, hist, col0, r0, r1, chunk, factor, scale)
        elif kind == 3:
            if wide and masked:
                _scan_d_64m(block, biases, state, hist, col0, r0, r1, chunk, factor, scale)
            elif wide:
                _scan_d_64(block, biases, state, hist, col0, r0, r1, chunk, factor, scale)
            elif not wide and masked:
                _scan_d_32m(block, biases, state, hist, col0, r0, r1, chunk, factor, scale)
            elif not wide:
                _scan_d_32(block, biases, state, hist, col0, r0, r1, chunk, factor, scale)
        col0 += 64 if wide else 32


@njit(cache=True, fastmath=_EXACT)
def _lazy_chunk(n, factor):
    """Rows per chunk: about sqrt(N) / 2 (64 .. 1024), a multiple of the decimation factor. Small chunks
    cost the hot loop almost nothing (two stores each), and the replay reads one or two chunks."""
    chunk = 64
    while chunk < 1024 and 4 * chunk * chunk < n:
        chunk *= 2
    f = max(factor, 1)
    return max(f, chunk - chunk % f)


@njit(cache=True, fastmath=_EXACT)
def _pass_sample(block, lane, j, factor, scale):
    """Sample j of a pass: the stream (factor 0), or rows j f .. j f + f - 1 summed in order, times scale."""
    if factor == 0:
        return block[j, lane]
    s = block[j * factor, lane]
    for r in range(1, factor):
        s = s + block[j * factor + r, lane]
    return s * scale


@njit(cache=True, fastmath=_EXACT)
def _replay(block, lane, bias, j0, j1, c, b, factor, scale):
    """The per-sample recurrence over samples [j0, j1) of a pass from (c, b): the last improvement
    (en, -1 if none), its start (st, -1 if the run began before j0) and the last reset (tp, -1 if none)."""
    en = -1
    st = -1
    tp = -1
    zero = np.float32(0.0)
    for j in range(j0, j1):
        c = c + (_pass_sample(block, lane, j, factor, scale) - bias)
        if c > b:
            b = c
            en = j
            st = tp
        if not c >= zero:  # below zero or NaN, as the pass's max(c, 0)
            c = zero
            tp = j + 1
    return en, st, tp


@njit(cache=True, fastmath=_EXACT)
def _last_rise(hist, n_chunks, p, n_pass, n_lanes):
    """Per lane, the last chunk in which pass p's best rose (where its final value was reached)."""
    at = np.zeros(n_lanes, dtype=np.int64)
    prev = np.full(n_lanes, _F32_START, dtype=np.float32)
    for j in range(n_chunks):
        b = hist[2 * n_pass * j + 2 * p + 1]
        for lane in range(n_lanes):
            at[lane] = j if b[lane] > prev[lane] else at[lane]
            prev[lane] = b[lane]
    return at


@njit(cache=True, fastmath=_EXACT)
def _window(block, hist, at, p, n_pass, lane, bias, chunk, n_samples, factor, scale):
    """(start, width) of pass p's best window for one lane, in the pass's samples."""
    b0 = hist[2 * n_pass * (at - 1) + 2 * p + 1, lane] if at > 0 else _F32_START
    j0 = at * chunk
    en, st, _ = _replay(block, lane, bias, j0, min(j0 + chunk, n_samples), hist[2 * n_pass * at + 2 * p, lane], b0,
                        factor, scale)
    j = at - 1
    while st < 0:  # the run began in an earlier chunk: find the reset that began it
        if j < 0:
            st = 0
            break
        _, _, st = _replay(block, lane, bias, j * chunk, (j + 1) * chunk, hist[2 * n_pass * j + 2 * p, lane],
                           np.float32(np.inf), factor, scale)
        j -= 1
    return st, en - st + 1


@njit(cache=True, fastmath=_EXACT)
def _true_snr_linear(block, lane, start, width):
    """:func:`_true_snr` for a window inside the stream: the same float64 sum in the same order, without
    an index modulo per sample; -inf for no window (width 0)."""
    if width == 0:
        return -np.inf
    total = 0.0
    for i in range(start, start + width):
        total += np.float64(block[i, lane])
    return total / np.sqrt(width)


@njit(
    "Tuple((f4[::1], i8[::1], i8[::1]))(f4[:, ::1], f4[::1])",
    cache=True,
    fastmath=_EXACT,
)
def kadane_bias_snr_interleaved_f32(
    block: npt.NDArray[np.float32],
    biases: npt.NDArray[np.float32],
) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.int64], npt.NDArray[np.int64]]:
    """:func:`kadane_bias_snr_interleaved` with float32 accumulation; each bias's window re-scored
    on the block and the first best kept. Returns per-stream arrays (snr, width, start).

    The biases run two per pass over the block, values only; the windows are recovered from the
    chunk history (see above), so they are those of the per-sample float32 recurrence.
    """
    n, n_lanes = block.shape
    if n >= F32_MAX_SAMPLES:
        raise ValueError("float32 accumulation needs fewer than 2**24 samples per stream")
    if n == 0:
        raise ValueError("empty streams: there is no window to score")
    n_biases = len(biases)
    padded = -(-n_lanes // 64) * 64
    chunk = _lazy_chunk(n, 0)
    n_chunks = -(-n // chunk)
    best_snr = np.full(n_lanes, -np.inf, dtype=np.float32)  # when no window scores above -inf (NaN or -inf)
    best_w = np.ones(n_lanes, dtype=np.int64)
    best_start = np.zeros(n_lanes, dtype=np.int64)
    top = np.full(n_lanes, -np.inf)
    one = np.float32(1.0)
    for k0 in range(0, n_biases, 2):
        nk = min(2, n_biases - k0)
        group = np.ascontiguousarray(biases[k0 : k0 + nk])
        state = np.zeros((2 * nk, padded), dtype=np.float32)
        for p in range(nk):
            state[2 * p + 1] = _F32_START
        hist = np.empty((2 * nk * n_chunks, padded), dtype=np.float32)
        _lazy_bands(nk, block, group, state, hist, 0, n, chunk, 0, one)
        for p in range(nk):
            at = _last_rise(hist, n_chunks, p, nk, n_lanes)
            for lane in range(n_lanes):
                st, w = _window(block, hist, at[lane], p, nk, lane, group[p], chunk, n, 0, one)
                snr = _true_snr_linear(block, lane, st, w)
                if snr > top[lane]:
                    top[lane] = snr
                    best_snr[lane], best_w[lane], best_start[lane] = snr, w, st
    return best_snr, best_w, best_start


@njit(
    "Tuple((f8[::1], i8[::1], i8[::1]))(f4[:, ::1], f4[::1])",
    cache=True,
    fastmath=_FAST,
)
def kadane_bias_snr_circular_interleaved_f32(
    block: npt.NDArray[np.float32],
    biases: npt.NDArray[np.float32],
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.int64], npt.NDArray[np.int64]]:
    """:func:`kadane_bias_snr_circular_interleaved` with float32 accumulation; windows re-scored."""
    n, n_lanes = block.shape
    if n >= F32_MAX_SAMPLES:
        raise ValueError("float32 accumulation needs fewer than 2**24 samples per stream")
    n_biases = len(biases)
    state = np.empty((n_biases, 11, n_lanes), dtype=np.float32)
    for k in range(n_biases):
        _reset_state(state[k], np.float32(-3.0e38))
    _run_bank(block, biases, state, np.arange(n + 1).astype(np.float32), np.float32(0.0), True)
    best_snr = np.empty(n_lanes, dtype=np.float64)
    best_w = np.empty(n_lanes, dtype=np.int64)
    best_start = np.empty(n_lanes, dtype=np.int64)
    for lane in range(n_lanes):
        top = -np.inf
        top_w = 1
        top_start = 0
        for k in range(n_biases):
            _, w, st = _circular_pick(state[k], lane, np.float32(biases[k]), n)
            snr = _true_snr(block, lane, st, w)
            if snr > top:
                top, top_w, top_start = snr, w, st
        best_snr[lane], best_w[lane], best_start[lane] = top, top_w, top_start
    return best_snr, best_w, best_start


@njit(cache=True, fastmath=_FAST)
def _decimate_f32(block, bias, decimated_bias, factor, circular):
    n, n_lanes = block.shape
    if n >= F32_MAX_SAMPLES:
        raise ValueError("float32 accumulation needs fewer than 2**24 samples per stream")
    f = max(factor, 1)
    if circular and factor >= 1 and n % factor != 0:
        raise ValueError("the decimation factor must divide the stream length for a circular search")
    n_blocks = n // factor if factor >= 1 else 0
    rows = 11 if circular else 5
    stream_state = np.empty((rows, n_lanes), dtype=np.float32)
    dec_state = np.empty((rows, n_lanes), dtype=np.float32)
    _reset_state(stream_state, np.float32(-3.0e38))
    _reset_state(dec_state, np.float32(-3.0e38))
    sums = np.empty((tile_len(n_lanes) // f, n_lanes), dtype=np.float32)
    _run_decimate(
        block, f, np.float32(bias), np.float32(decimated_bias), np.float32(1.0 / np.sqrt(f)), stream_state,
        dec_state, np.arange(n + 1).astype(np.float32), np.arange(n_blocks + 1).astype(np.float32), sums,
        np.float32(0.0), circular,
    )
    best_snr = np.empty(n_lanes, dtype=np.float32)
    best_w = np.empty(n_lanes, dtype=np.int64)
    best_start = np.empty(n_lanes, dtype=np.int64)
    for lane in range(n_lanes):
        top = -np.inf  # (-inf, 1, 0) when no window scores above -inf (NaN or -inf)
        top_w = 1
        top_start = 0
        if circular:
            _, w, st = _circular_pick(stream_state, lane, np.float32(bias), n)
        else:
            st = np.int64(stream_state[2, lane])
            w = np.int64(stream_state[3, lane]) - st + 1
        snr = _true_snr(block, lane, st, w)
        if snr > top:
            top, top_w, top_start = snr, w, st
        if n_blocks > 0:
            if circular:
                _, w, st = _circular_pick(dec_state, lane, np.float32(decimated_bias), n_blocks)
            else:
                st = np.int64(dec_state[2, lane])
                w = np.int64(dec_state[3, lane]) - st + 1
            snr = _true_snr(block, lane, st * f, w * f)
            if snr > top:
                top, top_w, top_start = snr, w * f, st * f
        best_snr[lane], best_w[lane], best_start[lane] = top, top_w, top_start
    return best_snr, best_w, best_start


@njit(
    "Tuple((f4[::1], i8[::1], i8[::1]))(f4[:, ::1], f8, f8, i8)",
    cache=True,
    fastmath=_EXACT,
)
def kadane_bias_snr_decimate_interleaved_f32(
    block: npt.NDArray[np.float32],
    bias: float,
    decimated_bias: float,
    factor: int,
) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.int64], npt.NDArray[np.int64]]:
    """:func:`kadane_bias_snr_decimate_interleaved` with float32 accumulation; the two candidate
    windows re-scored on the block (the stream pass's on a tie).

    Both passes run in one read of the block, values only; each block sum is built while its samples
    are in registers. The windows are recovered from the chunk history, as for the bank.
    """
    n, n_lanes = block.shape
    if n >= F32_MAX_SAMPLES:
        raise ValueError("float32 accumulation needs fewer than 2**24 samples per stream")
    if n == 0:
        raise ValueError("empty streams: there is no window to score")
    f = max(factor, 1)
    n_blocks = n // factor if factor >= 1 else 0
    padded = -(-n_lanes // 64) * 64
    chunk = _lazy_chunk(n, f)
    n_chunks = -(-n // chunk)
    scale = np.float32(1.0 / np.sqrt(f))
    one = np.float32(1.0)
    n_pass = 2 if n_blocks > 0 else 1
    pass_biases = np.empty(2, dtype=np.float32)
    pass_biases[0] = np.float32(bias)
    pass_biases[1] = np.float32(decimated_bias)
    state = np.zeros((2 * n_pass, padded), dtype=np.float32)
    for p in range(n_pass):
        state[2 * p + 1] = _F32_START
    hist = np.empty((2 * n_pass * n_chunks, padded), dtype=np.float32)
    _lazy_bands(3 if n_pass == 2 else 1, block, pass_biases, state, hist, 0, n, chunk, f, scale)
    at_stream = _last_rise(hist, n_chunks, 0, n_pass, n_lanes)
    at_dec = _last_rise(hist, n_chunks, 1, n_pass, n_lanes) if n_pass == 2 else at_stream
    best_snr = np.empty(n_lanes, dtype=np.float32)
    best_w = np.empty(n_lanes, dtype=np.int64)
    best_start = np.empty(n_lanes, dtype=np.int64)
    for lane in range(n_lanes):
        top = -np.inf  # (-inf, 1, 0) when no window scores above -inf (NaN or -inf)
        top_w = 1
        top_start = 0
        st, w = _window(block, hist, at_stream[lane], 0, n_pass, lane, pass_biases[0], chunk, n, 0, one)
        snr = _true_snr_linear(block, lane, st, w)
        if snr > top:
            top, top_w, top_start = snr, w, st
        if n_blocks > 0:
            st, w = _window(block, hist, at_dec[lane], 1, n_pass, lane, pass_biases[1], chunk // f, n_blocks, f, scale)
            snr = _true_snr_linear(block, lane, st * f, w * f)
            if snr > top:
                top, top_w, top_start = snr, w * f, st * f
        best_snr[lane], best_w[lane], best_start[lane] = top, top_w, top_start
    return best_snr, best_w, best_start


@njit(
    "Tuple((f4[::1], i8[::1], i8[::1]))(f4[:, ::1], f8, f8, i8)",
    cache=True,
    fastmath=_FAST,
)
def kadane_bias_snr_decimate_circular_interleaved_f32(
    block: npt.NDArray[np.float32],
    bias: float,
    decimated_bias: float,
    factor: int,
) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.int64], npt.NDArray[np.int64]]:
    """:func:`kadane_bias_snr_decimate_circular_interleaved` with float32 accumulation; the two
    candidate windows re-scored on the block. ``factor`` must divide the stream length."""
    return _decimate_f32(block, bias, decimated_bias, factor, True)


# ----------------------------------------------------------------------------- boxcar


@njit(cache=True, fastmath=True)
def _max_lanes(lo, hi, best, best_at, pos):
    """Running maximum of ``hi - lo`` per lane over the rows, with the first row reaching it.

    ``best`` (S,) float32, ``best_at`` (S,) int32, ``pos[t]`` the absolute start of row ``t``.
    """
    n_rows, n_lanes = lo.shape
    n4 = n_rows - n_rows % 4
    for t in range(0, n4, 4):
        l0 = lo[t]
        l1 = lo[t + 1]
        l2 = lo[t + 2]
        l3 = lo[t + 3]
        h0 = hi[t]
        h1 = hi[t + 1]
        h2 = hi[t + 2]
        h3 = hi[t + 3]
        p0 = pos[t]
        p1 = pos[t + 1]
        p2 = pos[t + 2]
        p3 = pos[t + 3]
        for lane in range(n_lanes):
            m = best[lane]
            at = best_at[lane]
            v = h0[lane] - l0[lane]
            g = v > m
            m = v if g else m
            at = p0 if g else at
            v = h1[lane] - l1[lane]
            g = v > m
            m = v if g else m
            at = p1 if g else at
            v = h2[lane] - l2[lane]
            g = v > m
            m = v if g else m
            at = p2 if g else at
            v = h3[lane] - l3[lane]
            g = v > m
            m = v if g else m
            at = p3 if g else at
            best[lane] = m
            best_at[lane] = at
    for t in range(n4, n_rows):
        lt = lo[t]
        ht = hi[t]
        p = pos[t]
        for lane in range(n_lanes):
            v = ht[lane] - lt[lane]
            g = v > best[lane]
            best[lane] = v if g else best[lane]
            best_at[lane] = p if g else best_at[lane]


@njit(cache=True, fastmath=True)
def _prefix_rows(block, prefix, row0, first, last, size):
    """Fill ``prefix[i - row0] = prefix[i - 1 - row0] + block[(i - 1) % size]`` for ``i`` in [first, last).

    float32 and in order, as the oracles' prefix sums; ``prefix[first - 1 - row0]`` must be set.
    """
    n_lanes = prefix.shape[1]
    for i in range(first, last):
        prev = prefix[i - 1 - row0]
        cur = prefix[i - row0]
        x = block[(i - 1) % size]
        for lane in range(n_lanes):
            cur[lane] = prev[lane] + x[lane]


@njit(cache=True, fastmath=True)
def _boxcar_scan(block, widths, n_starts_of, circular, best, best_at):
    """Per width and lane, the maximum window sum and its first start, from a rolling prefix tile.

    ``n_starts_of(width)`` is the number of starts the oracle scores for that width (``size -
    width + 1`` linear, ``size`` circular); widths the oracle skips have none.
    """
    size, n_lanes = block.shape
    max_width = 0
    for iw in range(len(widths)):
        max_width = max(max_width, widths[iw])
    tile = tile_len(n_lanes)
    span = tile + max_width + 1
    prefix = np.empty((span, n_lanes), dtype=np.float32)
    starts = np.arange(size + 1).astype(np.int32)
    total_rows = size + max_width + 1 if circular else size + 1  # prefix rows the oracle defines
    for lane in range(n_lanes):
        prefix[0, lane] = 0.0
    filled = 1  # prefix rows [row0, row0 + filled) are valid
    row0 = 0
    for s0 in range(0, size, tile):
        s1 = min(s0 + tile, size)
        if s0 > row0:  # slide the tile: keep the rows from s0 on
            keep = row0 + filled - s0
            prefix[:keep] = prefix[s0 - row0 : s0 - row0 + keep]
            row0 = s0
            filled = keep
        need = min(s1 + max_width + 1, total_rows)
        if row0 + filled < need:
            _prefix_rows(block, prefix, row0, row0 + filled, need, size)
            filled = need - row0
        for iw in range(len(widths)):
            w = widths[iw]
            hi_start = min(s1, n_starts_of[iw])
            if w < 1 or hi_start <= s0:
                continue
            _max_lanes(
                prefix[s0 - row0 : hi_start - row0],
                prefix[s0 - row0 + w : hi_start - row0 + w],
                best[iw],
                best_at[iw],
                starts[s0:hi_start],
            )


@njit(
    "Tuple((f4[::1], i8[::1], i8[::1]))(f4[:, ::1], i8[::1])",
    cache=True,
    fastmath=True,
)
def single_pulse_snr_prefix_interleaved(
    block: npt.NDArray[np.float32],
    widths: npt.NDArray[np.int64],
) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.int64], npt.NDArray[np.int64]]:
    """:func:`kadane_core.core.single_pulse_snr_prefix` on every stream of a block.

    The float32 prefix sums advance in all lanes at once; per width, the maximum window sum and
    its first start are kept per lane, then scaled by the oracle's ``1/sqrt(width)`` and compared
    across widths in bank order. Returns per-stream arrays (max_snr, width, start).
    """
    size, n_lanes = block.shape
    n_widths = len(widths)
    lowest = -np.finfo(np.float32).max
    best_snr = np.empty(n_lanes, dtype=np.float32)
    best_w = np.zeros(n_lanes, dtype=np.int64)
    best_start = np.zeros(n_lanes, dtype=np.int64)
    best_snr[:] = lowest
    if size == 0 or n_widths == 0:
        return best_snr, best_w, best_start
    n_starts_of = np.empty(n_widths, dtype=np.int64)
    for iw in range(n_widths):
        w = widths[iw]
        n_starts_of[iw] = size - w + 1 if 1 <= w <= size else 0
    best = np.empty((n_widths, n_lanes), dtype=np.float32)
    best[:] = _F32_LOWEST
    best_at = np.zeros((n_widths, n_lanes), dtype=np.int32)
    _boxcar_scan(block, widths, n_starts_of, False, best, best_at)
    for lane in range(n_lanes):
        top = lowest
        top_w: int | np.int64 = 0
        top_start: int | np.int64 = 0
        for iw in range(n_widths):
            if n_starts_of[iw] == 0:
                continue
            snr = best[iw, lane] * (1.0 / np.sqrt(widths[iw]))
            if snr > top:
                top, top_w, top_start = snr, widths[iw], np.int64(best_at[iw, lane])
        best_snr[lane], best_w[lane], best_start[lane] = top, top_w, top_start
    return best_snr, best_w, best_start


@njit(
    "Tuple((f4[::1], i8[::1], i8[::1]))(f4[:, ::1], i8[::1])",
    cache=True,
    fastmath=True,
)
def boxcar_snr_prefix_interleaved(
    block: npt.NDArray[np.float32],
    widths: npt.NDArray[np.int64],
) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.int64], npt.NDArray[np.int64]]:
    """:func:`kadane_core.core.boxcar_snr_prefix` (circular) on every stream of a block.

    The prefix sums wrap around the stream as the oracle's; every width is scored at all ``N``
    starts. Returns per-stream arrays (max_snr, best_width, best_start).
    """
    size, n_lanes = block.shape
    n_widths = len(widths)
    lowest = -np.finfo(np.float32).max
    best_snr = np.empty(n_lanes, dtype=np.float32)
    best_w = np.zeros(n_lanes, dtype=np.int64)
    best_start = np.zeros(n_lanes, dtype=np.int64)
    best_snr[:] = lowest
    if size == 0 or n_widths == 0:
        return best_snr, best_w, best_start
    n_starts_of = np.full(n_widths, size, dtype=np.int64)
    best = np.empty((n_widths, n_lanes), dtype=np.float32)
    best[:] = _F32_LOWEST
    best_at = np.zeros((n_widths, n_lanes), dtype=np.int32)
    _boxcar_scan(block, widths, n_starts_of, True, best, best_at)
    for lane in range(n_lanes):
        top = lowest
        top_w: int | np.int64 = 0
        top_start: int | np.int64 = 0
        for iw in range(n_widths):
            snr = best[iw, lane] / np.sqrt(widths[iw])
            if snr > top:
                top, top_w, top_start = snr, widths[iw], np.int64(best_at[iw, lane])
        best_snr[lane], best_w[lane], best_start[lane] = top, top_w, top_start
    return best_snr, best_w, best_start


# ----------------------------------------------------------------------------- decimated power-of-two scan
# One read of the block, in row order, with explicit vectors (:mod:`kadane_core.vector`). The block is
# cut into sub-blocks of 64 rows, inside which the widths 1 .. 64 (levels 0 .. 6) are complete: a first
# stage keeps the maxima of levels 0 and 1 in registers and writes the level-2 sums (16 rows) to an L1
# buffer, and a second takes that buffer through levels 2 .. 6 as a pairwise tree. Only maxima are
# kept on the way; the start is found afterwards. Every ``k`` sub-blocks (a chunk) the scaled maxima
# are folded into a per-level best with the first chunk reaching it, and at the end the one chunk of
# the winning level is scanned again per stream for its first start. Levels 7 and up run on the
# level-6 sums (1/64 of the samples) with exact starts. The sums are the oracle's, pair by pair in
# float32, so the result is its result.

_SUB = 64  # rows per sub-block
_SUB_LEVELS = 7  # levels complete inside a sub-block (widths 1 .. 64)
_PREFETCH_BYTES = 32768  # how far ahead of the stage-1 loads to prefetch (into L2)


@intrinsic
def _decimate_scan(typingctx, block, l2, s6, macc, best, best_at, inv, n_sub, k):
    """Sub-blocks 0 .. n_sub - 1 of ``block`` (N, S): the maxima of levels 0 .. 6 into ``macc`` (7, P),
    the level-6 sum of sub-block ``sb`` into ``s6[sb]``, and after every ``k`` sub-blocks the fold of
    ``macc * inv`` into ``best`` / ``best_at`` (7+, P; strictly greater, chunk index ``sb // k``) and
    the reset of ``macc``. ``l2`` (16, P) is scratch. P is S rounded up to a multiple of 64."""
    sig = types.void(block, l2, s6, macc, best, best_at, inv, types.intp, types.intp)

    def codegen(context, builder, signature, args):
        a = signature.args
        blk, (b_st, _), (_, n_lanes) = vec.array_parts(context, builder, a[0], args[0])
        l2p, (l2_st, _), _ = vec.array_parts(context, builder, a[1], args[1])
        s6p, (s6_st, _), _ = vec.array_parts(context, builder, a[2], args[2])
        mp, (m_st, _), _ = vec.array_parts(context, builder, a[3], args[3])
        bp, (bs_st, _), _ = vec.array_parts(context, builder, a[4], args[4])
        ap, (as_st, _), _ = vec.array_parts(context, builder, a[5], args[5])
        ip, _, _ = vec.array_parts(context, builder, a[6], args[6])
        n_sub, k = args[7], args[8]
        c = vec.const
        W = vec.W
        n_groups = builder.sdiv(builder.add(n_lanes, c(W - 1)), c(W))  # column groups of 16 lanes
        full_bands = builder.sdiv(n_lanes, c(4 * W))  # bands of four whole column groups
        partial_band = builder.icmp_signed("<", builder.mul(full_bands, c(4 * W)), n_lanes)
        ahead = builder.add(builder.sdiv(c(_PREFETCH_BYTES // 4), b_st), c(4))  # prefetch distance in rows
        lowest = vec.fvec(_F32_LOWEST)

        def first_stage(row0, col0, masked):
            """Rows row0 .. row0 + 63, lanes col0 .. col0 + 63 in four groups, four rows per step."""
            cols = [builder.add(col0, c(W * g)) for g in range(4)]
            masks = [vec.lane_mask(builder, col, n_lanes) for col in cols] if masked else []
            init = [vec.load(builder, mp, col) for col in cols] + [vec.load(builder, mp, builder.add(m_st, col)) for col in cols]

            def body(q, cur):
                row = builder.add(row0, builder.mul(q, c(4)))
                if not masked:
                    for r in range(4):
                        vec.prefetch(builder, blk, builder.add(builder.mul(builder.add(row, builder.add(ahead, c(r))), b_st), cols[0]))
                x = []
                for r in range(4):
                    roff = builder.mul(builder.add(row, c(r)), b_st)
                    if masked:
                        x.append([vec.load_masked(builder, blk, builder.add(roff, col), m) for col, m in zip(cols, masks)])
                    else:
                        x.append([vec.load(builder, blk, builder.add(roff, col)) for col in cols])
                orow = builder.mul(q, l2_st)
                level0, level1 = [], []
                for g in range(4):
                    a0, a1, a2, a3 = x[0][g], x[1][g], x[2][g], x[3][g]
                    p = builder.fadd(a0, a1)
                    s = builder.fadd(a2, a3)
                    level0.append(vec.vmax(builder, cur[g], vec.max_tree(builder, [a0, a1, a2, a3])))
                    level1.append(vec.vmax(builder, cur[4 + g], vec.vmax(builder, p, s)))
                    vec.store(builder, builder.fadd(p, s), l2p, builder.add(orow, cols[g]))
                return level0 + level1

            fin = vec.loop(builder, c(_SUB // 4), init, body)
            for g in range(4):
                vec.store(builder, fin[g], mp, cols[g])
                vec.store(builder, fin[4 + g], mp, builder.add(m_st, cols[g]))

        with vec.for_range(builder, n_sub) as sub_loop:
            sb = sub_loop.index
            row0 = builder.mul(sb, c(_SUB))
            with vec.for_range(builder, full_bands) as band:
                first_stage(row0, builder.mul(band.index, c(4 * W)), False)
            with builder.if_then(partial_band):
                first_stage(row0, builder.mul(full_bands, c(4 * W)), True)
            # levels 2 .. 6: the sub-block's 16 level-2 rows as a pairwise tree, per column group
            with vec.for_range(builder, n_groups) as group:
                col = builder.mul(group.index, c(W))
                vals = [vec.load(builder, l2p, builder.add(builder.mul(c(r), l2_st), col)) for r in range(16)]
                for lv in range(2, _SUB_LEVELS):
                    moff = builder.add(builder.mul(c(lv), m_st), col)
                    vec.store(builder, vec.vmax(builder, vec.load(builder, mp, moff), vec.max_tree(builder, vals)), mp, moff)
                    if lv < _SUB_LEVELS - 1:
                        vals = vec.pair_sums(builder, vals)
                vec.store(builder, vals[0], s6p, builder.add(builder.mul(sb, s6_st), col))
            # end of a chunk: fold the scaled maxima into the running best, first chunk on ties
            chunk_end = builder.icmp_signed("==", builder.srem(builder.add(sb, c(1)), k), c(0))
            with builder.if_then(chunk_end):
                chunk = vec.splat(builder, builder.trunc(builder.sdiv(sb, k), vec.I32), vec.IVEC)
                with vec.for_range(builder, n_groups) as group:
                    col = builder.mul(group.index, c(W))
                    for lv in range(_SUB_LEVELS):
                        scale = vec.splat(builder, builder.load(builder.gep(ip, [c(lv)], inbounds=True)), vec.VEC)
                        moff = builder.add(builder.mul(c(lv), m_st), col)
                        v = builder.fmul(vec.load(builder, mp, moff), scale)
                        boff = builder.add(builder.mul(c(lv), bs_st), col)
                        b = vec.load(builder, bp, boff)
                        gt = builder.fcmp_ordered(">", v, b)
                        vec.store(builder, builder.select(gt, v, b), bp, boff)
                        aoff = builder.add(builder.mul(c(lv), as_st), col)
                        vec.store(builder, builder.select(gt, chunk, vec.load(builder, ap, aoff, vec.IVEC)), ap, aoff)
                        vec.store(builder, lowest, mp, moff)
        return context.get_dummy_value()

    return sig, codegen


@njit(cache=True, fastmath=_EXACT)
def _level_maxima(x, buf, macc, n_levels):
    """Running maxima of levels 0 .. n_levels - 1 over the rows of ``x`` (fewer than 64, starting at a
    multiple of 64), each level on whole aligned windows only; ``buf`` holds half the rows."""
    n_rows, n_lanes = x.shape
    for t in range(n_rows):
        for lane in range(n_lanes):
            v = x[t, lane]
            macc[0, lane] = v if v > macc[0, lane] else macc[0, lane]
    length = n_rows // 2
    if n_levels < 2 or length == 0:
        return
    for j in range(length):
        for lane in range(n_lanes):
            buf[j, lane] = x[2 * j, lane] + x[2 * j + 1, lane]
    level = 1
    while True:
        for j in range(length):
            for lane in range(n_lanes):
                v = buf[j, lane]
                macc[level, lane] = v if v > macc[level, lane] else macc[level, lane]
        if level + 1 >= n_levels or length < 2:
            break
        length //= 2
        for j in range(length):
            for lane in range(n_lanes):
                buf[j, lane] = buf[2 * j, lane] + buf[2 * j + 1, lane]
        level += 1


@njit(cache=True, fastmath=_EXACT)
def _fold(macc, inv, n_levels, best, best_at, chunk, n_lanes):
    """The fold of :func:`_decimate_scan` for the last (partial) chunk."""
    for level in range(n_levels):
        s = inv[level]
        for lane in range(n_lanes):
            v = macc[level, lane] * s
            if v > best[level, lane]:
                best[level, lane] = v
                best_at[level, lane] = chunk
            macc[level, lane] = _F32_LOWEST


@njit(cache=True, fastmath=_EXACT)
def _first_start(block, lane, r0, r1, level, target, inv, h):
    """The first start in rows [r0, r1) (r0 a multiple of 2**level) of stream ``lane`` whose
    level-``level`` sum times ``inv`` equals ``target``, and that value. ``h`` has r1 - r0 items."""
    n = r1 - r0
    for i in range(n):
        h[i] = block[r0 + i, lane]
    length = n
    for _ in range(level):
        length //= 2
        for j in range(length):
            h[j] = h[2 * j] + h[2 * j + 1]
    for j in range(length):
        v = h[j] * inv
        if v == target:
            return r0 + j * (1 << level), v
    return r0, target  # not reached: target is a value of these rows


@njit(
    "Tuple((f4[::1], i8[::1], i8[::1]))(f4[:, ::1], i8)",
    cache=True,
    fastmath=_EXACT,
)
def single_pulse_snr_decimate_interleaved(
    block: npt.NDArray[np.float32],
    max_width: int,
) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.int64], npt.NDArray[np.int64]]:
    """:func:`kadane_core.core.single_pulse_snr_decimate` on every stream of a block.

    One pass over the block in row order computes every level's maximum per stream (widths 1 .. 64
    inside 64-row sub-blocks, wider ones on the width-64 sums); the start of the winning level is
    then found in the one chunk of about sqrt(N) rows that first reaches it. Levels are compared in
    width order, starts in order, as the oracle does. Returns per-stream arrays (max_snr, width, start).
    """
    size, n_lanes = block.shape
    lowest = -np.finfo(np.float32).max
    best_snr = np.empty(n_lanes, dtype=np.float32)
    best_w = np.zeros(n_lanes, dtype=np.int64)
    best_start = np.zeros(n_lanes, dtype=np.int64)
    best_snr[:] = lowest
    if size == 0 or max_width < 1:
        return best_snr, best_w, best_start
    # levels 0..n_levels-1 have width 2**l <= min(max_width, size), as the oracle scores
    n_levels = 1
    while (1 << n_levels) <= max_width and (1 << n_levels) <= size:
        n_levels += 1
    n_in = min(n_levels, _SUB_LEVELS)
    n_rows = max(n_levels, _SUB_LEVELS)
    inv = np.empty(n_rows, dtype=np.float32)
    for level in range(n_rows):
        inv[level] = np.float32(1.0 / np.sqrt(1 << level))
    n_sub = size // _SUB
    chunk = 2 * _SUB  # about sqrt(N): balances the per-chunk fold against the final re-scan of a chunk
    while chunk < 16 * _SUB and chunk * chunk < size:
        chunk *= 2
    k = chunk // _SUB
    padded = -(-n_lanes // (4 * 16)) * (4 * 16)
    macc = np.empty((_SUB_LEVELS, padded), dtype=np.float32)
    macc[:] = _F32_LOWEST
    best = np.empty((n_rows, padded), dtype=np.float32)
    best[:] = _F32_LOWEST
    best_at = np.zeros((n_rows, padded), dtype=np.int32)  # chunk (levels < n_in) or start (above)
    s6 = np.empty((n_sub, padded), dtype=np.float32)
    if n_sub > 0:
        _decimate_scan(block, np.empty((16, padded), dtype=np.float32), s6, macc, best, best_at, inv, n_sub, k)
    r0 = n_sub * _SUB
    if r0 < size:  # the last rows: whole aligned windows of widths below 64
        _level_maxima(block[r0:size], np.empty((_SUB // 2, n_lanes), dtype=np.float32), macc[:, :n_lanes], n_in)
    if n_sub % k != 0 or r0 < size:
        _fold(macc, inv, n_in, best, best_at, np.int32(n_sub // k), n_lanes)
    # widths 128 and up: the width-64 sums halved level by level, starts exact
    length = n_sub
    level = _SUB_LEVELS - 1
    while level + 1 < n_levels and length >= 2:
        length //= 2
        level += 1
        scale = inv[level]
        for j in range(length):
            a = s6[2 * j]
            b = s6[2 * j + 1]
            out = s6[j]
            start = np.int32(j << level)
            bl = best[level]
            al = best_at[level]
            for lane in range(n_lanes):
                v = a[lane] + b[lane]
                out[lane] = v
                sv = v * scale
                g = sv > bl[lane]
                bl[lane] = sv if g else bl[lane]
                al[lane] = start if g else al[lane]
    h = np.empty(chunk, dtype=np.float32)
    for lane in range(n_lanes):
        top = _F32_LOWEST
        top_level = -1
        for level in range(n_levels):
            if best[level, lane] > top:
                top = best[level, lane]
                top_level = level
        if top_level < 0:
            continue
        if top_level < n_in:
            c0 = np.int64(best_at[top_level, lane]) * chunk
            start64, top = _first_start(block, lane, c0, min(c0 + chunk, size), top_level, top, inv[top_level], h)
        else:
            start64 = np.int64(best_at[top_level, lane])
        best_snr[lane], best_w[lane], best_start[lane] = top, 1 << top_level, start64
    return best_snr, best_w, best_start
