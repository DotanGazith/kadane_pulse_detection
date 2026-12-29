"""Exact threshold test with the width capped at ``max_width`` (linear, not circular), in O(N).

``threshold_scan_capped`` / ``threshold_best_capped`` run the one-pass threshold test
``S_j > min_i S_{i-1} + eta sqrt(j - i + 1)`` with the start restricted to ``j - i + 1 <= max_width``
(the manuscript's appendix "An exact threshold test"). The uncapped stack scan is restarted at every
block of ``max_width`` observations, and the starts of the previous block are supplied by the scan
run backward in time once that block is complete (van Herk / Gil-Werman blocks).
``threshold_scan_capped`` stops at the first end that admits a window above ``eta``;
``threshold_best_capped`` runs over the whole stream and returns the window of the largest margin
``S_j - min_i(...)``, re-scored as ``sum / sqrt(width)``.

Every result is a window scored by its true ``sum / sqrt(width)`` (accumulated in float64), so the
test is one-sided against the dense search of the same cap. With ``max_width >= N`` it is the uncapped
test. ``tests/test_capped.py`` checks it against brute force.

The test keeps IEEE semantics on a NaN or -inf sample: a cumulative sum through it is NaN (or -inf,
whose differences are NaN), which no comparison selects, so it hides every later window.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
from numba import njit


def _check_cap(max_width: int) -> None:
    if max_width < 1:
        raise ValueError("max_width must be at least 1")


# --------------------------------------------------------------------------------------------
# Threshold test with the width capped: the stack scan restarted per block + a backward table
# --------------------------------------------------------------------------------------------


@njit(inline="always")
def _crossing_forward(i, s_i, j, s_j, eta):
    """End of the piece of start i once start j > i (s_j = S_{j-1} < s_i - ...) is pushed."""
    d = (s_j - s_i) / eta
    if d <= 0.0:
        return np.inf
    r = (j - i - d * d) / (2.0 * d)
    return j - 1 + r * r


@njit(inline="always")
def _crossing_backward(a, s_a, i, s_i, eta):
    """Lemma (crossing with a newer curve): f_a < f_i exactly for u > C' (u >= i)."""
    d = (s_i - s_a) / eta
    if d * d >= i - a:
        return -np.inf
    r = (i - a - d * d) / (2.0 * d)
    return i - 1 + r * r


@njit(cache=True)
def _backward_table(cum, hi, w, eta, g_start, g_beg, t_start):
    """Algorithm 3: for the ends t = hi+1..hi+w-1, t_start[t - hi] is a start among hi-w+1..hi
    within reach of t (i >= t - w + 1) that attains the smallest threshold S_{i-1} + eta sqrt(t-i+1).

    Algorithm 1 with time reversed; records carry the left end ``g_beg`` of their piece.
    """
    g_top = -1
    for t in range(hi + w - 1, hi, -1):
        a = t - w + 1  # the oldest start within reach of t, older than every start on the stack
        while g_top >= 0 and g_beg[g_top] > t:
            g_top -= 1
        s_a = cum[a - 1]
        if g_top < 0 or s_a + eta * np.sqrt(w) < (
            cum[g_start[g_top] - 1] + eta * np.sqrt(t - g_start[g_top] + 1)
        ):
            c = -np.inf
            while g_top >= 0:
                ig = g_start[g_top]
                c = _crossing_backward(a, s_a, ig, cum[ig - 1], eta)
                if c > g_beg[g_top]:
                    break
                g_top -= 1
            if g_top < 0:
                c = -np.inf
            g_top += 1
            g_start[g_top] = a
            g_beg[g_top] = c
        t_start[t - hi] = g_start[g_top]


@njit(cache=True)
def _threshold_scan_capped(norm_data, eta, max_width, first):
    """Bounded scan. Indices are 1-based observations; cum[t] = S_t, start i has s_i = S_{i-1}.

    Returns (found, i, j, margin) with [i, j] 1-based: the first end above eta (first=True) or the
    end of the largest margin S_j - min_i f_i(j) (first=False).
    """
    n = len(norm_data)
    cum = np.empty(n + 1, dtype=np.float64)
    cum[0] = 0.0
    for t in range(n):
        cum[t + 1] = cum[t] + np.float64(norm_data[t])
    w = min(max_width, n) if n > 0 else 1
    # forward stack H (Algorithm 1), restarted at every block
    h_start = np.empty(w + 1, dtype=np.int64)
    h_end = np.empty(w + 1, dtype=np.float64)
    h_top = -1
    # table of the previous block (Algorithm 3): t_start[r] for the end h + r, r = 1..w-1
    t_start = np.zeros(w + 1, dtype=np.int64)
    has_table = False
    table_base = 0
    # stack of Algorithm 3
    g_start = np.empty(w + 1, dtype=np.int64)
    g_beg = np.empty(w + 1, dtype=np.float64)
    best_margin = -np.inf
    best_i = 0
    best_j = 0
    for j in range(1, n + 1):
        if (j - 1) % w == 0:
            h_top = -1
        s_prev = cum[j - 1]
        while h_top >= 0 and h_end[h_top] <= j:
            h_top -= 1
        if h_top < 0 or s_prev + eta < cum[h_start[h_top] - 1] + eta * np.sqrt(j - h_start[h_top] + 1):
            cross = np.inf
            while h_top >= 0:
                i = h_start[h_top]
                cross = _crossing_forward(i, cum[i - 1], j, s_prev, eta)
                if cross < h_end[h_top]:
                    break
                h_top -= 1
            if h_top < 0:
                cross = np.inf
            h_top += 1
            h_start[h_top] = j
            h_end[h_top] = cross
        i = h_start[h_top]
        thr = cum[i - 1] + eta * np.sqrt(j - i + 1)
        r = j - table_base
        if has_table and 1 <= r <= w - 1:
            i2 = t_start[r]
            thr2 = cum[i2 - 1] + eta * np.sqrt(j - i2 + 1)
            if thr2 < thr:
                thr = thr2
                i = i2
        margin = cum[j] - thr
        if first:
            if margin > 0.0:
                return True, i, j, margin
        elif margin > best_margin:
            best_margin = margin
            best_i = i
            best_j = j
        if j % w == 0 and w < n:
            _backward_table(cum, j, w, eta, g_start, g_beg, t_start)
            has_table = True
            table_base = j
    if first:
        return False, 0, 0, -np.inf
    return best_j > 0, best_i, best_j, best_margin


def _scan_result(found, i, j, norm_data):
    if not found:
        return -np.inf, 0, 0
    total = float(np.sum(norm_data[i - 1 : j], dtype=np.float64))
    width = j - i + 1
    return total / np.sqrt(width), width, i - 1


def threshold_scan_capped(
    norm_data: npt.NDArray[np.float32],
    eta: float,
    max_width: int,
) -> tuple[float, int, int]:
    """First window of width <= max_width with sum/sqrt(w) > eta, at the earliest end.

    Returns (snr, width, start), or (-inf, 0, 0) if there is none. Requires eta > 0.
    """
    _check_cap(max_width)
    if not eta > 0.0:
        raise ValueError("eta must be positive")
    found, i, j, _ = _threshold_scan_capped(norm_data, float(eta), int(max_width), True)
    return _scan_result(found, i, j, norm_data)


def threshold_best_capped(
    norm_data: npt.NDArray[np.float32],
    eta: float,
    max_width: int,
) -> tuple[float, int, int]:
    """Window of the largest margin S_j - min_i (S_{i-1} + eta sqrt(j-i+1)), width <= max_width.

    The threshold scan run over the whole stream; the window is re-scored as sum/sqrt(w).
    Its SNR exceeds eta exactly when some window of width <= max_width does. Returns
    (snr, width, start). Requires eta > 0.
    """
    _check_cap(max_width)
    if not eta > 0.0:
        raise ValueError("eta must be positive")
    found, i, j, _ = _threshold_scan_capped(norm_data, float(eta), int(max_width), False)
    return _scan_result(found, i, j, norm_data)


# --------------------------------------------------------------------------------------------
# The threshold test on every stream of an interleaved block, one stream at a time
# --------------------------------------------------------------------------------------------


@njit("Tuple((f4[::1], i8[::1], i8[::1]))(f4[:, ::1], f8, i8)", cache=True)
def _threshold_scan_capped_interleaved(block, eta, max_width):
    n, s = block.shape
    snr = np.empty(s, dtype=np.float32)
    width = np.zeros(s, dtype=np.int64)
    start = np.zeros(s, dtype=np.int64)
    col = np.empty(n, dtype=np.float32)
    for lane in range(s):
        for t in range(n):
            col[t] = block[t, lane]
        found, i, j, _ = _threshold_scan_capped(col, eta, max_width, True)
        if not found:
            snr[lane] = -np.inf
            continue
        total = 0.0
        for t in range(i - 1, j):
            total += np.float64(col[t])
        width[lane] = j - i + 1
        start[lane] = i - 1
        snr[lane] = np.float32(total / np.sqrt(j - i + 1))
    return snr, width, start


def threshold_scan_capped_interleaved(
    block: npt.NDArray[np.float32],
    eta: float,
    max_width: int,
) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.int64], npt.NDArray[np.int64]]:
    """:func:`threshold_scan_capped` on every stream of an interleaved block (N, S), stream by stream."""
    _check_cap(max_width)
    if not eta > 0.0:
        raise ValueError("eta must be positive")
    return _threshold_scan_capped_interleaved(np.ascontiguousarray(block, dtype=np.float32), float(eta), int(max_width))
