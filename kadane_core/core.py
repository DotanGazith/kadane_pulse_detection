"""Numba kernels for boxcar (rectangular-pulse) search and its biased-Kadane surrogate.

Boxcar SNR is ``sum / sqrt(width)``. The boxcar kernels are the brute-force references;
the Kadane kernels subtract a bias, recover the unbiased sum of the returned window and
re-score it with the true boxcar SNR, so a Kadane result can never exceed the dense boxcar
optimum (one-sided surrogate). Functions with ``circular`` in the name wrap around the end
of the array; the others are linear. ``single_pulse_snr_decimate`` is the power-of-two
search that halves the stream between widths (aligned offsets only, under two passes of work).
``kadane_bias_snr_decimate`` runs one biased Kadane pass on the stream and a second on the stream
decimated by a fixed factor, in a single loop (``kadane_bias_snr_decimate_circular``: both passes
wrap). The stream-interleaved SIMD kernels of :mod:`kadane_core.simd` are tested against these.

A NaN sample ends a Kadane run, as a sample of -inf does: the reset tests ``not c >= 0``, which holds
for a NaN, so no window containing a NaN is returned and the search goes on after it. The Kadane
kernels are compiled with ``_FAST``, ``fastmath=True`` without the nnan and ninf flags, under which
LLVM could drop that case of the test.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import numpy.typing as npt
from numba import njit

# ``fastmath=True`` without nnan and ninf, for the Kadane kernels: with those flags LLVM may assume
# that no sample is NaN or infinite and drop the NaN case of the reset ``not c >= 0`` (a NaN ends the run).
_FAST = {"nsz", "arcp", "contract", "afn", "reassoc"}


@njit(
    "Tuple((f4, i8, i8))(f4[::1], i8[::1])",
    cache=True,
    fastmath=True,
)
def boxcar_snr_prefix(
    norm_data: npt.NDArray[np.float32],
    widths: npt.NDArray[np.int64],
) -> tuple[float, int, int]:
    """Circular prefix-sum O(N_b * N_w). Returns (max_snr, best_width, best_start)."""
    size = len(norm_data)
    n_widths = len(widths)
    max_width = np.max(widths)
    prefix_size = size + max_width + 1
    prefix_sum = np.empty(prefix_size, dtype=np.float32)
    # Initial prefix sum (exclusive scan)
    prefix_sum[0] = np.float32(0.0)
    for i in range(1, prefix_size):
        prefix_sum[i] = prefix_sum[i - 1] + norm_data[(i - 1) % size]
    max_snr = -np.finfo(np.float32).max
    best_w: int = 0
    best_start: int = 0
    for iw in range(n_widths):
        width = widths[iw]
        for start in range(size):
            window_sum = prefix_sum[start + width] - prefix_sum[start]
            snr = window_sum / np.sqrt(width)
            if snr > max_snr:
                max_snr = snr
                best_w = width
                best_start = start
    return float(max_snr), best_w, best_start


@njit(
    "Tuple((f4, i8, i8))(f4[::1], i8[::1])",
    cache=True,
    fastmath=True,
)
def boxcar_snr_naive(
    norm_data: npt.NDArray[np.float32],
    widths: npt.NDArray[np.int64],
) -> tuple[float, int, int]:
    """Exhaustive O(N_b * w_max^2). Returns (max_snr, width, start)."""
    size = len(norm_data)
    max_snr = -np.finfo(np.float32).max
    best_w: int = 0
    best_start: int = 0
    for iw in range(len(widths)):
        width = widths[iw]
        for start in range(size):
            running = np.float32(0.0)
            for k in range(width):
                running += norm_data[(start + k) % size]
            snr = running / np.sqrt(width)
            if snr > max_snr:
                max_snr = snr
                best_w = width
                best_start = start
    return float(max_snr), best_w, best_start


@njit(
    "Tuple((f4, i8, i8))(f4[::1], i8[::1])",
    cache=True,
    fastmath=True,
)
def boxcar_snr_brute(
    norm_data: npt.NDArray[np.float32],
    widths: npt.NDArray[np.int64],
) -> tuple[float, int, int]:
    """Exhaustive O(N_b * w_max). Returns (max_snr, width, start)."""
    size = len(norm_data)
    max_snr = -np.finfo(np.float32).max
    best_w: int = 0
    best_start: int = 0
    max_width = np.max(widths)
    # Boolean lookup table for requested widths
    use_width = np.zeros(max_width + 1, dtype=np.uint8)
    for w in widths:
        use_width[w] = 1
    # Modulo Avoidance: Pad the data array
    # Mirrors the O(N + w_max) setup cost of the prefix-sum algorithm
    pad_size = size + max_width
    padded_data = np.empty(pad_size, dtype=np.float32)
    for i in range(pad_size):
        padded_data[i] = norm_data[i % size]
    for start in range(size):
        running = np.float32(0.0)
        for width in range(1, max_width + 1):
            running += padded_data[(start + width - 1)]
            if use_width[width]:
                snr = running / np.sqrt(width)
                if snr > max_snr:
                    max_snr = snr
                    best_w = width
                    best_start = start
    return float(max_snr), best_w, best_start


@njit(cache=True)
def generate_power2_width_trials(max_width: int) -> npt.NDArray[np.int64]:
    """Generate Heimdall-style power-of-two boxcar width trials."""
    wmax = int(max(1, max_width))
    n_widths = 1
    width = 1
    while width * 2 <= wmax:
        width *= 2
        n_widths += 1
    widths = np.empty(n_widths, dtype=np.int64)
    width = 1
    for i in range(n_widths):
        widths[i] = width
        width *= 2
    return widths


@njit(cache=True)
def generate_consecutive_width_trials(max_width: int) -> npt.NDArray[np.int64]:
    """Generate FREDDA-style consecutive boxcar width trials."""
    wmax = int(max(1, max_width))
    widths = np.empty(wmax, dtype=np.int64)
    for i in range(wmax):
        widths[i] = i + 1
    return widths


@njit(cache=True)
def generate_geometric_width_trials(max_width: int, ratio: float = 1.5) -> npt.NDArray[np.int64]:
    """Generate riptide's geometric boxcar width trials.

    ``w_0 = 1``, ``w_{k+1} = max(floor(ratio * w_k), w_k + 1)``, truncated at ``max_width``: riptide's
    ``generate_width_trials`` (``src/riptide/ffautils.py``, default ``wtsp = 1.5``, its cap
    ``ducy_max * nbins`` replaced by ``max_width``; also CoherentSearch.jl ``boxcar_widths``,
    ``fsp = 1.5``): 1, 2, 3, 4, 6, 9, 13, 19, 28, 42, 63, 94 up to 128. ``max_width`` is a trial only
    if the recurrence lands on it; ``ratio = 2`` gives the power-of-two bank and ``ratio <= 1`` the
    consecutive one.
    """
    wmax = int(max(1, max_width))
    n_widths = 0
    width = 1
    while width <= wmax:
        n_widths += 1
        width = max(int(np.floor(ratio * width)), width + 1)
    widths = np.empty(n_widths, dtype=np.int64)
    width = 1
    for i in range(n_widths):
        widths[i] = width
        width = max(int(np.floor(ratio * width)), width + 1)
    return widths


@njit(cache=True)
def generate_heimdall_width_trials(boxcar_max: int = 4096) -> npt.NDArray[np.int64]:
    """Generate the default Heimdall logarithmic boxcar trial bank."""
    return generate_power2_width_trials(boxcar_max)


@njit(cache=True)
def generate_fredda_width_trials(boxcar_max: int = 32) -> npt.NDArray[np.int64]:
    """Generate the default FREDDA consecutive boxcar trial bank."""
    return generate_consecutive_width_trials(boxcar_max)


@njit(
    "Tuple((f4, i8, i8))(f4[::1], i8[::1])",
    cache=True,
    fastmath=True,
)
def single_pulse_snr_prefix(
    norm_data: npt.NDArray[np.float32],
    widths: npt.NDArray[np.int64],
) -> tuple[float, int, int]:
    """Linear CPU prefix-sum boxcar search. Returns (max_snr, width, start)."""
    size = len(norm_data)
    n_widths = len(widths)
    max_snr = -np.finfo(np.float32).max
    best_w: int = 0
    best_start: int = 0
    if size == 0 or n_widths == 0:
        return float(max_snr), best_w, best_start

    prefix_sum = np.empty(size + 1, dtype=np.float32)
    prefix_sum[0] = np.float32(0.0)
    for i in range(size):
        prefix_sum[i + 1] = prefix_sum[i] + norm_data[i]

    for iw in range(n_widths):
        width = widths[iw]
        if width < 1 or width > size:
            continue
        inv_sqrt_width = 1.0 / np.sqrt(width)
        n_starts = size - width + 1
        for start in range(n_starts):
            window_sum = prefix_sum[start + width] - prefix_sum[start]
            snr = window_sum * inv_sqrt_width
            if snr > max_snr:
                max_snr = snr
                best_w = width
                best_start = start
    return float(max_snr), best_w, best_start


@njit(
    "Tuple((f4, i8, i8))(f4[::1], i8)",
    cache=True,
    fastmath=True,
)
def single_pulse_snr_decimate(
    norm_data: npt.NDArray[np.float32],
    max_width: int,
) -> tuple[float, int, int]:
    """Linear power-of-two boxcar search that halves the stream between widths.

    Width 1 is scored at every sample; the stream is then halved by summing adjacent pairs
    and scored as width 2, and so on up to the largest power of two ``<= max_width``. Width
    ``2**l`` is therefore tested only at starts that are multiples of ``2**l`` (a trailing
    partial pair is dropped at each level), and the whole search visits ``N + N/2 + ... < 2N``
    samples whatever the number of widths. Every window it scores belongs to the power-of-two
    prefix-sum bank of the same ``max_width``, so its result never exceeds that bank's.
    Linear only: when ``2**l`` divides ``N`` no aligned window straddles the wrap, so on
    power-of-two stream lengths the circular search is the same computation.
    Returns (max_snr, best_width, best_start).
    """
    size = len(norm_data)
    max_snr = -np.finfo(np.float32).max
    best_w: int = 0
    best_start: int = 0
    if size == 0 or max_width < 1:
        return float(max_snr), best_w, best_start

    # width 1: the samples themselves
    for i in range(size):
        if norm_data[i] > max_snr:
            max_snr = norm_data[i]
            best_w = 1
            best_start = i

    # wider widths live in one buffer that is halved in place: level j reads indices 2j and
    # 2j + 1 >= j before writing j, so the forward loop never reads an overwritten value
    length = size // 2
    if max_width < 2 or length == 0:
        return float(max_snr), best_w, best_start
    halved = np.empty(length, dtype=np.float32)
    for j in range(length):
        halved[j] = norm_data[2 * j] + norm_data[2 * j + 1]
    width = 2
    while True:
        inv_sqrt_width = np.float32(1.0 / np.sqrt(width))
        for j in range(length):
            snr = halved[j] * inv_sqrt_width
            if snr > max_snr:
                max_snr = snr
                best_w = width
                best_start = j * width
        if 2 * width > max_width or length < 2:
            break
        length //= 2
        for j in range(length):
            halved[j] = halved[2 * j] + halved[2 * j + 1]
        width *= 2
    return float(max_snr), best_w, best_start


@njit(
    "Tuple((f4, i8, i8))(f4[::1], f8)",
    cache=True,
    fastmath=_FAST,
)
def kadane_one(
    norm_data: npt.NDArray[np.float32],
    bias: float,
) -> tuple[float, int, int]:
    """Single Kadane pass on (norm_data - bias). Returns (raw_sum, width, start)."""
    size = len(norm_data)
    # Always use f8 accumulation
    max_sum = -np.finfo(np.float64).max
    cur = np.float64(0.0)
    start = 0
    end = 0
    tmp_start = 0
    for i in range(size):
        cur += np.float64(norm_data[i]) - bias
        if cur > max_sum:
            max_sum = cur
            start = tmp_start
            end = i
        if not cur >= 0.0:
            cur = np.float64(0.0)
            tmp_start = i + 1
    width = end - start + 1
    # recover the unbiased sum
    unbiased_sum = max_sum + width * bias
    return float(unbiased_sum), width, start


@njit(
    "Tuple((f4, i8, i8))(f4[::1], f8)",
    cache=True,
    fastmath=_FAST,
)
def kadane_one_circular(
    norm_data: npt.NDArray[np.float32],
    bias: float,
) -> tuple[float, int, int]:
    """Zero-allocation circular Kadane. Returns (raw_sum, width, start).

    Uses inverted sub-array subtraction for O(1) space complexity.
    The maximum circular subarray can only exist in two states:

    Unwrapped: It sits contiguous in the middle of the array - Standard Kadane

    Wrapped: It sits on the edges, crossing the boundary. If the maximum sum
    wraps around the edges, then the elements it excludes form a contiguous block
    in the middle. By definition, this excluded block must be the minimum
    contiguous subarray.

    Therefore: Wrapped Max Sum = Total Array Sum - Minimum Subarray Sum
    """
    size = len(norm_data)

    # State for Standard Max Kadane (Unwrapped)
    max_sum = -np.finfo(np.float64).max
    cur_max = np.float64(0.0)
    start_max = 0
    end_max = 0
    tmp_start_max = 0

    # State for Min Kadane (Excluded block for Wrapped)
    min_sum = np.finfo(np.float64).max
    cur_min = np.float64(0.0)
    start_min = 0
    end_min = 0
    tmp_start_min = 0

    total_sum = np.float64(0.0)

    for i in range(size):
        # Always use f8 accumulation
        val = np.float64(norm_data[i]) - bias
        total_sum += val

        # Track the Maximum Contiguous Subarray
        cur_max += val
        if cur_max > max_sum:
            max_sum = cur_max
            start_max = tmp_start_max
            end_max = i

        if not cur_max >= 0.0:
            cur_max = np.float64(0.0)
            tmp_start_max = i + 1

        # Track the Minimum Contiguous Subarray
        cur_min += val
        if cur_min < min_sum:
            min_sum = cur_min
            start_min = tmp_start_min
            end_min = i

        if not cur_min <= 0.0:
            cur_min = np.float64(0.0)
            tmp_start_min = i + 1

    # Candidate 1: ordinary non-wrapped maximum.
    best_biased_sum = max_sum
    best_start = start_max
    best_width = end_max - start_max + 1

    # Candidate 2: wrapped maximum = total - minimum excluded block.
    excluded_width = end_min - start_min + 1
    wrapped_width = size - excluded_width

    # Only allow non-empty wrapped window.
    if wrapped_width > 0:
        wrapped_sum = total_sum - min_sum

        if wrapped_sum > best_biased_sum:
            best_biased_sum = wrapped_sum
            best_start = (end_min + 1) % size
            best_width = wrapped_width

    unbiased_sum = best_biased_sum + best_width * bias
    return float(unbiased_sum), best_width, best_start


@njit(
    "Tuple((f4, i8, i8))(f4[::1], f4[::1])",
    cache=True,
    fastmath=_FAST,
)
def kadane_bias_snr(
    norm_data: npt.NDArray[np.float32],
    biases: npt.NDArray[np.float32],
) -> tuple[float, int, int]:
    """Run Kadane with k biases, take the best by SNR=sum/sqrt(w)."""
    best_snr = -np.finfo(np.float64).max
    best_w = 1
    best_start = 0
    for k in range(len(biases)):
        s, w, st = kadane_one(norm_data, biases[k])
        snr = s / np.sqrt(w)
        if snr > best_snr:
            best_snr = snr
            best_w = w
            best_start = st
    return float(best_snr), best_w, best_start


@njit(
    "Tuple((f8, i8, i8))(f4[::1], f4[::1])",
    cache=True,
    fastmath=_FAST,
)
def kadane_bias_snr_circular(
    norm_data: npt.NDArray[np.float32],
    biases: npt.NDArray[np.float32],
) -> tuple[float, int, int]:
    """Circular counterpart of :func:`kadane_bias_snr`. Returns (best_snr, width, start)."""
    best_snr = -np.finfo(np.float64).max
    best_w = 1
    best_start = 0
    for k in range(len(biases)):
        s, w, st = kadane_one_circular(norm_data, biases[k])
        snr = s / np.sqrt(w)
        if snr > best_snr:
            best_snr = snr
            best_w = w
            best_start = st

    return float(best_snr), best_w, best_start


@njit(cache=True, fastmath=_FAST)
def _decimate_pick(
    lane: tuple[float, int, int, float, int, int],
    n_blocks: int,
    bias: float,
    decimated_bias: float,
    factor: int,
) -> tuple[float, int, int]:
    """Re-score the two passes of a decimated Kadane search and keep the better (stream on a tie).

    ``lane`` is (biased_max, start, end) of the stream pass followed by the same, in blocks, of the
    decimated pass. Returns (snr, width, start) in input samples.
    """
    max_sum, start, end, dec_max_sum, dec_start, dec_end = lane
    # recover the unbiased sums and re-score both candidates with the true boxcar SNR
    best_w = end - start + 1
    best_start = start
    best_snr = (max_sum + best_w * bias) / np.sqrt(best_w)
    if n_blocks > 0:
        dec_width = dec_end - dec_start + 1
        dec_snr = (dec_max_sum + dec_width * decimated_bias) / np.sqrt(dec_width)
        if dec_snr > best_snr:
            best_snr = dec_snr
            best_w = dec_width * factor
            best_start = dec_start * factor
    return best_snr, best_w, best_start


@njit(
    "Tuple((f4, i8, i8))(f4[::1], f8, f8, i8)",
    cache=True,
    fastmath=_FAST,
)
def kadane_bias_snr_decimate(
    norm_data: npt.NDArray[np.float32],
    bias: float,
    decimated_bias: float,
    factor: int,
) -> tuple[float, int, int]:
    """Kadane at ``bias`` on the stream and at ``decimated_bias`` on the stream decimated by ``factor``.

    The decimated stream sums ``factor`` adjacent samples and scales the sum by ``1/sqrt(factor)``,
    so it keeps unit noise variance and a window of ``w`` decimated samples starting at ``j``
    scores the true boxcar SNR of the ``factor * w`` samples starting at ``factor * j``; a trailing
    partial block is dropped. Both passes run in one loop over the stream, so the search reads it
    once and makes ``1 + 1/factor`` Kadane updates per sample. Each pass is re-scored with
    ``sum / sqrt(width)`` and the better one is returned (the full-resolution one on a tie), so
    the result never exceeds the dense boxcar optimum. ``factor < 1`` runs the full-resolution
    pass alone. Linear only. Returns (best_snr, width, start) in samples of the input stream.
    """
    size = len(norm_data)
    scale = 1.0 / np.sqrt(max(factor, 1))

    # full-resolution pass, as in kadane_one (f8 accumulation)
    max_sum = -np.finfo(np.float64).max
    cur = np.float64(0.0)
    start = 0
    end = 0
    tmp_start = 0

    # decimated pass, indexed in blocks of ``factor`` samples
    dec_max_sum = -np.finfo(np.float64).max
    dec_cur = np.float64(0.0)
    dec_start = 0
    dec_end = 0
    dec_tmp_start = 0
    block_sum = np.float64(0.0)
    block_fill = 0
    n_blocks = 0

    for i in range(size):
        x = np.float64(norm_data[i])
        cur += x - bias
        if cur > max_sum:
            max_sum = cur
            start = tmp_start
            end = i
        if not cur >= 0.0:
            cur = np.float64(0.0)
            tmp_start = i + 1

        block_sum += x
        block_fill += 1
        if block_fill == factor:
            dec_cur += block_sum * scale - decimated_bias
            if dec_cur > dec_max_sum:
                dec_max_sum = dec_cur
                dec_start = dec_tmp_start
                dec_end = n_blocks
            if not dec_cur >= 0.0:
                dec_cur = np.float64(0.0)
                dec_tmp_start = n_blocks + 1
            block_sum = np.float64(0.0)
            block_fill = 0
            n_blocks += 1

    return _decimate_pick(
        (max_sum, start, end, dec_max_sum, dec_start, dec_end), n_blocks, bias, decimated_bias, factor
    )


@njit(cache=True, fastmath=_FAST)
def _circular_candidate(
    max_sum: float,
    start_max: int,
    end_max: int,
    min_sum: float,
    start_min: int,
    end_min: int,
    total_sum: float,
    bias: float,
    size: int,
) -> tuple[float | np.float32, int, int]:
    """The candidate of :func:`kadane_one_circular` from its two recurrences and the total.

    Returns (unbiased sum rounded to float32, width, start).
    """
    best_biased_sum = max_sum
    best_start = start_max
    best_width = end_max - start_max + 1
    wrapped_width = size - (end_min - start_min + 1)
    if wrapped_width > 0:
        wrapped_sum = total_sum - min_sum
        if wrapped_sum > best_biased_sum:
            best_biased_sum = wrapped_sum
            best_start = (end_min + 1) % size
            best_width = wrapped_width
    return np.float32(best_biased_sum + best_width * bias), best_width, best_start


@njit(
    "Tuple((f4, i8, i8))(f4[::1], f8, f8, i8)",
    cache=True,
    fastmath=_FAST,
)
def kadane_bias_snr_decimate_circular(
    norm_data: npt.NDArray[np.float32],
    bias: float,
    decimated_bias: float,
    factor: int,
) -> tuple[float, int, int]:
    """Circular counterpart of :func:`kadane_bias_snr_decimate`: both passes wrap.

    The stream pass is :func:`kadane_one_circular` at ``bias``; the decimated pass runs the same
    circular search on the block sums (scaled by ``1/sqrt(factor)``) at ``decimated_bias``, which
    needs ``factor`` to divide the stream length, so the decimated stream wraps onto whole blocks.
    Each candidate is re-scored with ``sum / sqrt(width)`` and the better one kept (the stream
    pass on a tie). ``factor < 1`` runs the stream pass alone. Returns (best_snr, width, start) in
    samples of the input stream.
    """
    size = len(norm_data)
    if factor >= 1 and size % factor != 0:
        raise ValueError("the decimation factor must divide the stream length for a circular search")
    scale = 1.0 / np.sqrt(max(factor, 1))
    lowest = np.finfo(np.float64).max

    max_sum = -lowest
    cur_max = np.float64(0.0)
    start_max = end_max = tmp_start_max = 0
    min_sum = lowest
    cur_min = np.float64(0.0)
    start_min = end_min = tmp_start_min = 0
    total_sum = np.float64(0.0)

    dec_max_sum = -lowest
    dec_cur_max = np.float64(0.0)
    dec_start_max = dec_end_max = dec_tmp_start_max = 0
    dec_min_sum = lowest
    dec_cur_min = np.float64(0.0)
    dec_start_min = dec_end_min = dec_tmp_start_min = 0
    dec_total_sum = np.float64(0.0)
    block_sum = np.float64(0.0)
    block_fill = 0
    n_blocks = 0

    for i in range(size):
        x = np.float64(norm_data[i])
        val = x - bias
        total_sum += val
        cur_max += val
        if cur_max > max_sum:
            max_sum, start_max, end_max = cur_max, tmp_start_max, i
        if not cur_max >= 0.0:
            cur_max, tmp_start_max = np.float64(0.0), i + 1
        cur_min += val
        if cur_min < min_sum:
            min_sum, start_min, end_min = cur_min, tmp_start_min, i
        if not cur_min <= 0.0:
            cur_min, tmp_start_min = np.float64(0.0), i + 1

        block_sum += x
        block_fill += 1
        if block_fill == factor:
            val = block_sum * scale - decimated_bias
            j = n_blocks
            dec_total_sum += val
            dec_cur_max += val
            if dec_cur_max > dec_max_sum:
                dec_max_sum, dec_start_max, dec_end_max = dec_cur_max, dec_tmp_start_max, j
            if not dec_cur_max >= 0.0:
                dec_cur_max, dec_tmp_start_max = np.float64(0.0), j + 1
            dec_cur_min += val
            if dec_cur_min < dec_min_sum:
                dec_min_sum, dec_start_min, dec_end_min = dec_cur_min, dec_tmp_start_min, j
            if not dec_cur_min <= 0.0:
                dec_cur_min, dec_tmp_start_min = np.float64(0.0), j + 1
            block_sum = np.float64(0.0)
            block_fill = 0
            n_blocks += 1

    s, best_w, best_start = _circular_candidate(
        max_sum, start_max, end_max, min_sum, start_min, end_min, total_sum, bias, size
    )
    best_snr = s / np.sqrt(best_w)
    if n_blocks > 0:
        s, w, st = _circular_candidate(
            dec_max_sum, dec_start_max, dec_end_max, dec_min_sum, dec_start_min, dec_end_min,
            dec_total_sum, decimated_bias, n_blocks,
        )
        dec_snr = s / np.sqrt(w)
        if dec_snr > best_snr:
            best_snr, best_w, best_start = dec_snr, w * factor, st * factor
    return float(best_snr), best_w, best_start


# ----------------------------------------------------------------------------- Kadane bound gate
# For any bias b and any window W of width w ending at sample i, S_W - b w <= c_i, where c_i is
# Kadane's running biased sum after sample i (before the reset to zero). A window with SNR
# S_W / sqrt(w) >= T therefore forces c_i >= T sqrt(w) - b w >= cut = min_{w <= W_max} (T sqrt(w) - b w),
# so one value-only Kadane pass finds every end at which a window can reach the threshold; only
# those ends are scored exactly, over the dense widths. The result equals the dense boxcar search
# whenever that reaches T: the gate is lossless, and it never reports more than the dense search.
#
# The pass runs in float32, so each cut is lowered by an allowance for the rounding of c_i
# (gate_allowance). Let the stream's maximum M >= T be attained on a window of sum S = M sqrt(w),
# w <= w_hi. Every prefix and every suffix of that window has a sum >= 0 (dropping one of negative
# sum would raise the SNR), so its partial sums lie in [0, S] and its samples in [-S, S]. With
# u = 2**-24, rounding x - b and each new sum then lowers c at the window's end by at most about
# 2 u w (S + b), however long the run before the window (its c >= 0 only adds). That grows with M
# more slowly than S - b w does, so the worst case is M = T, which 3 u w_hi (T sqrt(w_hi) + b)
# covers for w_hi <= 2**22. The allowance is never below GATE_MARGIN, and equals it at T = 8 for
# w_hi up to 1068.

GATE_MARGIN = 0.05  # the smallest allowance for the float32 rounding of the running sum, in noise sigma
GATE_ROUNDING = 3.0 * 2.0**-24  # the allowance per step of the window and unit of its sum (3 u)
GATE_ROUNDING_MAX_WIDTH = 2**22  # widths up to which GATE_ROUNDING bounds the rounding


@njit("f8(f8, f8, i8)", cache=True)
def gate_allowance(threshold: float, bias: float, w_hi: int) -> float:
    """What a cut for widths up to ``w_hi`` is lowered by, for the float32 rounding of the running sum.

    ``max(GATE_MARGIN, 3 u w_hi (T sqrt(w_hi) + b))`` with ``u = 2**-24`` (see the comment above
    ``GATE_MARGIN``): at least the rounding of the running sum at the end of any window whose SNR is
    the stream's maximum and reaches T. Past ``GATE_ROUNDING_MAX_WIDTH`` the bound is not shown, and
    the allowance is infinite (every end is flagged).
    """
    if w_hi > GATE_ROUNDING_MAX_WIDTH:
        return np.inf
    return max(GATE_MARGIN, GATE_ROUNDING * w_hi * (threshold * np.sqrt(np.float64(w_hi)) + bias))


@njit("f8(f8, i8)", cache=True)
def gate_bias(threshold: float, max_width: int) -> float:
    """The bias that rejects the most noise for a threshold ``T`` and widths ``1..max_width``.

    ``T sqrt(w) - b w`` is concave in ``w``, so the cut is its smaller end value; the noise survival
    of a drift ``-b`` walk falls as ``exp(-2 b cut)``, and ``b cut`` is largest where the two ends
    are equal: ``b = T (sqrt(W) - 1) / (W - 1)`` (``T / 2`` for ``W = 1``).
    """
    if max_width <= 1:
        return threshold / 2.0
    return threshold * (np.sqrt(max_width) - 1.0) / (max_width - 1.0)


@njit("f4(f4, f8, i8, i8)", cache=True)
def gate_class_cut(bias: np.float32, threshold: float, w_lo: int, w_hi: int) -> np.float32:
    """The float32 cut for widths ``w_lo..w_hi``: ``min_w (T sqrt(w) - b w)`` less :func:`gate_allowance`,
    rounded down."""
    cut = np.inf
    b = np.float64(bias)
    for w in range(w_lo, w_hi + 1):
        cut = min(cut, threshold * np.sqrt(w) - b * w)
    cut -= gate_allowance(threshold, b, w_hi)
    c32 = np.float32(cut)
    if np.float64(c32) > cut:
        c32 = np.nextafter(c32, np.float32(-np.inf))
    return c32


@njit("f4(f4, f8, i8)", cache=True)
def gate_cut(bias: np.float32, threshold: float, max_width: int) -> np.float32:
    """The float32 cut on the running sum: ``min_w (T sqrt(w) - b w)`` less :func:`gate_allowance`, rounded down."""
    return gate_class_cut(bias, threshold, 1, max_width)


@njit(
    "Tuple((f4, i8, i8, i8))(f4[::1], f4, f8, i8)",
    cache=True,
)
def kadane_gate_snr(
    norm_data: npt.NDArray[np.float32],
    bias: np.float32,
    threshold: float,
    max_width: int,
) -> tuple[float, int, int, int]:
    """Kadane bound gate: a float32 value-only pass at ``bias``, the dense search where it fires.

    Every sample whose running sum reaches :func:`gate_cut` is an end at which all widths
    ``1..max_width`` are scored (float64 sums, added from the end backwards, times ``1 / sqrt(w)``);
    the best SNR is kept, the first on a tie (ends in order, then widths). Returns
    (snr, width, start, n_flagged), with ``snr = -float32 max`` and width 0 when no end fires.
    Linear only.
    """
    size = len(norm_data)
    cut = gate_cut(bias, threshold, max_width)
    inv_sqrt = np.empty(max_width + 1)
    for w in range(1, max_width + 1):
        inv_sqrt[w] = 1.0 / np.sqrt(w)
    zero = np.float32(0.0)
    c = zero
    best = float(-np.finfo(np.float64).max)
    best_w = 0
    best_start = 0
    n_flagged = 0
    for i in range(size):
        c = c + (norm_data[i] - bias)
        if c >= cut:
            n_flagged += 1
            total = 0.0
            for w in range(1, min(max_width, i + 1) + 1):
                total += np.float64(norm_data[i - w + 1])
                snr = total * inv_sqrt[w]
                if snr > best:
                    best = snr
                    best_w = w
                    best_start = i - w + 1
        if not c >= zero:
            c = zero
    if best_w == 0:
        best = float(-np.finfo(np.float32).max)
    return float(np.float32(best)), best_w, best_start, n_flagged


# ------------------------------------------------------------ extended boxcar comparator oracles


@njit(
    "Tuple((f4, i8, i8))(f4[::1], i8)",
    cache=True,
)
def single_pulse_snr_decimate_halfshift(
    norm_data: npt.NDArray[np.float32],
    max_width: int,
) -> tuple[float, int, int]:
    """Linear half-shifted (50%-overlapping) power-of-two boxcar search (SIGPROC ``seek``).

    Level ``l = 0`` (width 1) scores every native sample. For each level ``l >= 1`` with
    ``w = 2**l <= min(max_width, n)``, adjacent pairs of level ``l - 1`` aligned sums
    ``y_{l-1}[j] + y_{l-1}[j + 1]`` (``j = 0 .. N_{l-1} - 2``) are scored at width ``2**l`` and
    start ``j << (l - 1)`` using ``float32`` sums and ``float32`` ``1 / sqrt(w)`` scaling, then
    the even pairs form ``y_l`` of length ``N_{l-1} // 2`` for the next level. Strictly greater
    (``>``) tie-breaking in ``(level, j)`` order. Returns ``(max_snr, best_width, best_start)``
    with ``(-float32 max, 0, 0)`` when empty or ``max_width < 1``.
    """
    size = len(norm_data)
    max_snr = np.float32(-np.finfo(np.float32).max)
    best_w = np.int64(0)
    best_start = np.int64(0)
    if size == 0 or max_width < 1:
        return float(max_snr), int(best_w), int(best_start)

    for i in range(size):
        val = norm_data[i]
        if val > max_snr:
            max_snr = val
            best_w = np.int64(1)
            best_start = np.int64(i)

    if max_width < 2 or size < 2:
        return float(max_snr), int(best_w), int(best_start)

    inv_sqrt_w = np.float32(1.0 / np.sqrt(np.float64(2)))
    for j in range(size - 1):
        snr = np.float32(norm_data[j] + norm_data[j + 1]) * inv_sqrt_w
        if snr > max_snr:
            max_snr = snr
            best_w = np.int64(2)
            best_start = np.int64(j)

    length = size // 2
    if max_width < 4 or length < 2:
        return float(max_snr), int(best_w), int(best_start)

    cur = np.empty(length, dtype=np.float32)
    for k in range(length):
        cur[k] = np.float32(norm_data[2 * k] + norm_data[2 * k + 1])

    width = np.int64(4)
    stride = np.int64(2)
    while True:
        inv_sqrt_w = np.float32(1.0 / np.sqrt(np.float64(width)))
        for j in range(length - 1):
            snr = np.float32(cur[j] + cur[j + 1]) * inv_sqrt_w
            if snr > max_snr:
                max_snr = snr
                best_w = width
                best_start = np.int64(j) * stride
        next_len = length // 2
        if width > max_width // 2 or next_len < 2:
            break
        for k in range(next_len):
            cur[k] = np.float32(cur[2 * k] + cur[2 * k + 1])
        length = next_len
        stride = width
        width *= 2

    return float(max_snr), int(best_w), int(best_start)


@njit(
    "Tuple((f4, i8, i8))(f4[::1], i8[::1], i8[::1], i8[::1], i8[::1])",
    cache=True,
)
def _single_pulse_snr_decimated_multitap_csr(
    norm_data: npt.NDArray[np.float32],
    stage_decim: npt.NDArray[np.int64],
    tap_offsets: npt.NDArray[np.int64],
    taps: npt.NDArray[np.int64],
    stage_strides: npt.NDArray[np.int64],
) -> tuple[float, int, int]:
    """CSR-packed scalar oracle for multi-stage decimated multi-tap boxcar search."""
    cur_len = len(norm_data)
    n_stages = len(stage_decim)
    lowest_f32 = np.float32(-np.finfo(np.float32).max)
    best_snr = np.float64(lowest_f32)
    best_w = np.int64(0)
    best_start = np.int64(0)
    if cur_len == 0 or n_stages == 0:
        return float(lowest_f32), 0, 0

    cur = norm_data
    d_cum = np.int64(1)
    for s in range(n_stages):
        decim = stage_decim[s]
        stride = stage_strides[s]
        d_cum *= decim
        if decim > 1:
            new_len = cur_len // decim
            if new_len == 0:
                break
            nxt = np.empty(new_len, dtype=np.float32)
            for k in range(new_len):
                base = k * decim
                acc = cur[base]
                for r in range(1, decim):
                    acc = np.float32(acc + cur[base + r])
                nxt[k] = acc
            cur = nxt
            cur_len = new_len

        tap_lo = tap_offsets[s]
        tap_hi = tap_offsets[s + 1]
        max_tap = np.int64(0)
        min_tap = taps[tap_lo]
        for it in range(tap_lo, tap_hi):
            t_val = taps[it]
            max_tap = max(max_tap, t_val)
            min_tap = min(min_tap, t_val)

        if min_tap > cur_len:
            continue

        if max_tap == 1:
            for it in range(tap_lo, tap_hi):
                t = taps[it]
                if t > cur_len:
                    continue
                tap_best = lowest_f32
                tap_at = np.int64(0)
                for j in range(0, cur_len, stride):
                    v = cur[j]
                    if v > tap_best:
                        tap_best = v
                        tap_at = np.int64(j)
                eff_w = t * d_cum
                snr = np.float64(tap_best) * (1.0 / np.sqrt(np.float64(eff_w)))
                if snr > best_snr:
                    best_snr = snr
                    best_w = eff_w
                    best_start = tap_at * d_cum
        else:
            prefix = np.empty(cur_len + 1, dtype=np.float32)
            prefix[0] = np.float32(0.0)
            for k in range(cur_len):
                prefix[k + 1] = np.float32(prefix[k] + cur[k])
            for it in range(tap_lo, tap_hi):
                t = taps[it]
                if t > cur_len:
                    continue
                tap_best = lowest_f32
                tap_at = np.int64(0)
                for j in range(0, cur_len - t + 1, stride):
                    v = np.float32(prefix[j + t] - prefix[j])
                    if v > tap_best:
                        tap_best = v
                        tap_at = np.int64(j)
                eff_w = t * d_cum
                snr = np.float64(tap_best) * (1.0 / np.sqrt(np.float64(eff_w)))
                if snr > best_snr:
                    best_snr = snr
                    best_w = eff_w
                    best_start = tap_at * d_cum

    return float(np.float32(best_snr)), int(best_w), int(best_start)


def single_pulse_snr_decimated_multitap(
    norm_data: npt.NDArray[np.float32],
    stages: Sequence[tuple[int, Sequence[int], int]],
) -> tuple[float, int, int]:
    """Linear multi-stage decimated multi-tap boxcar search (e.g., IGRID IG(1), BoxDIT).

    Each stage is ``(decim_s, taps_s, stride_s)`` with ``decim_s >= 1``, non-empty positive
    ``taps_s``, and ``stride_s >= 1``. Stage ``s`` decimates the prior stage by left-to-right
    ``float32`` sums of ``decim_s`` elements (cumulative decimation ``d_s = prod_{k<=s} decim_k``),
    then scores each tap ``t`` at indices ``j = 0, stride_s, ... <= N_s - t`` (native width
    ``t * d_s``, start ``j * d_s``) via ``float32`` prefix sums (or direct ``y_s[j]`` when
    ``max(taps_s) == 1``) and ``float64`` ``1 / sqrt(t * d_s)`` scaling, casting the winning SNR
    to ``float32``. Returns ``(-float32 max, 0, 0)`` when ``norm_data`` is empty or no tap fits.
    """
    if len(stages) == 0:
        raise ValueError("stages must be non-empty")
    n_stages = len(stages)
    stage_decim = np.empty(n_stages, dtype=np.int64)
    tap_offsets = np.empty(n_stages + 1, dtype=np.int64)
    stage_strides = np.empty(n_stages, dtype=np.int64)
    taps_list: list[int] = []
    tap_offsets[0] = 0
    for s, (decim, stage_taps, stride) in enumerate(stages):
        decim_i = int(decim)
        stride_i = int(stride)
        if decim_i < 1:
            raise ValueError(f"stage {s} decimation must be >= 1, got {decim_i}")
        if stride_i < 1:
            raise ValueError(f"stage {s} stride must be >= 1, got {stride_i}")
        if len(stage_taps) == 0:
            raise ValueError(f"stage {s} taps must be non-empty")
        stage_decim[s] = decim_i
        stage_strides[s] = stride_i
        for tap in stage_taps:
            tap_i = int(tap)
            if tap_i < 1:
                raise ValueError(f"stage {s} tap must be >= 1, got {tap_i}")
            taps_list.append(tap_i)
        tap_offsets[s + 1] = len(taps_list)
    data = np.ascontiguousarray(norm_data, dtype=np.float32)
    if data.ndim != 1:
        raise ValueError("norm_data must be 1-D")
    taps_arr = np.asarray(taps_list, dtype=np.int64)
    return _single_pulse_snr_decimated_multitap_csr(data, stage_decim, tap_offsets, taps_arr, stage_strides)
