"""Correctness of the capped threshold test of ``kadane_core.capped`` against brute force.

The capped threshold scan stops at the earliest end that admits a window above eta, and the
whole-stream form returns the window of the largest margin. The brute-force references enumerate
every window in float64.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

import kadane_core as kc

from kadane_core import threshold_best_capped, threshold_scan_capped

RTOL = 1e-9


def _windows(x: np.ndarray, max_width: int):
    """Yield (start, width, sum) of every window of width <= max_width, in float64."""
    cum = np.concatenate(([0.0], np.cumsum(x, dtype=np.float64)))
    n = len(x)
    for start in range(n):
        for width in range(1, min(max_width, n - start) + 1):
            yield start, width, cum[start + width] - cum[start]


def _brute_max_snr(x, max_width):
    return max(s / math.sqrt(w) for _, w, s in _windows(x, max_width))


def _brute_first_end(x, eta, max_width):
    """Earliest end (exclusive, 0-based) of a window of width <= max_width with snr > eta."""
    ends = [st + w for st, w, s in _windows(x, max_width) if s / math.sqrt(w) > eta]
    return min(ends) if ends else None


def _brute_max_margin(x, eta, max_width):
    """max_j (S_j - min_{j-W < i <= j} (S_{i-1} + eta sqrt(j-i+1))), 1-based ends j."""
    cum = np.concatenate(([0.0], np.cumsum(x, dtype=np.float64)))
    best = -np.inf
    for j in range(1, len(x) + 1):
        thr = min(cum[i - 1] + eta * math.sqrt(j - i + 1) for i in range(max(1, j - max_width + 1), j + 1))
        best = max(best, cum[j] - thr)
    return best


def _cases(n_cases=120, seed=20261206):
    """Random streams of length 1..40 with caps 1..n+2, noise and noise plus a box."""
    rng = np.random.default_rng(seed)
    cases = []
    for _ in range(n_cases):
        n = int(rng.integers(1, 41))
        x = rng.standard_normal(n)
        if rng.random() < 0.5:
            w = int(rng.integers(1, n + 1))
            st = int(rng.integers(0, n - w + 1))
            x[st : st + w] += rng.uniform(0.5, 3.0)
        if rng.random() < 0.15:
            x -= 3.0  # every window negative: the maximum is the largest sample
        cap = int(rng.integers(1, n + 3))
        cases.append((x.astype(np.float32), cap))
    return cases


CASES = _cases()


def _window_sum(x, width, start):
    return float(np.sum(x[start : start + width], dtype=np.float64))


@pytest.mark.parametrize("x,cap", CASES)
def test_threshold_scan_capped_stops_at_the_earliest_end(x, cap):
    xd = x.astype(np.float64)
    for eta in (0.5, 1.5, 3.0):
        snr, width, start = threshold_scan_capped(x, eta, cap)
        first_end = _brute_first_end(xd, eta, cap)
        if first_end is None:
            assert width == 0 and snr == -np.inf
            continue
        assert start + width == first_end
        assert 1 <= width <= cap
        assert snr > eta


@pytest.mark.parametrize("x,cap", CASES)
def test_threshold_best_capped_has_the_largest_margin(x, cap):
    xd = x.astype(np.float64)
    for eta in (0.5, 1.5, 3.0):
        snr, width, start = threshold_best_capped(x, eta, cap)
        assert 1 <= width <= cap
        s = _window_sum(x, width, start)
        margin = s - eta * math.sqrt(width)
        assert math.isclose(margin, _brute_max_margin(xd, eta, cap), rel_tol=1e-6, abs_tol=1e-6)
        # the decision: above eta exactly when the capped maximum is
        assert (snr > eta) == (_brute_max_snr(xd, cap) > eta)


def test_threshold_scan_capped_note_counterexample():
    """x = (5, 9, 6), eta = 10, W = 2: only [2, 3] (1-based) qualifies; the uncapped scan returns [1, 3]."""
    x = np.array([5, 9, 6], dtype=np.float32)
    snr, width, start = threshold_scan_capped(x, 10.0, 2)
    assert (width, start) == (2, 1)
    assert math.isclose(snr, 15 / math.sqrt(2), rel_tol=1e-6)
    snr, width, start = threshold_scan_capped(x, 10.0, 3)
    assert (width, start) == (3, 0)


def test_long_streams_against_brute_force():
    """Blocks with many cross-block pairs: N = 600, caps 1..64."""
    rng = np.random.default_rng(99)
    x = rng.standard_normal(600).astype(np.float32)
    x[300:340] += 0.8
    xd = x.astype(np.float64)
    for cap in (1, 2, 7, 16, 31, 64):
        _, w, st = threshold_best_capped(x, 3.0, cap)
        margin = _window_sum(x, w, st) - 3.0 * math.sqrt(w)
        assert math.isclose(margin, _brute_max_margin(xd, 3.0, cap), rel_tol=1e-6, abs_tol=1e-6)
        _, w, st = threshold_scan_capped(x, 3.0, cap)
        if w:
            assert st + w == _brute_first_end(xd, 3.0, cap)
        else:
            assert _brute_first_end(xd, 3.0, cap) is None


def test_threshold_scans_many_blocks():
    """Streams of 10..30 blocks, where the backward table decides many ends."""
    rng = np.random.default_rng(31)
    for _ in range(150):
        cap = int(rng.integers(2, 9))
        n = cap * int(rng.integers(10, 31)) + int(rng.integers(0, cap))
        x = (rng.standard_normal(n) + rng.uniform(-0.5, 0.5)).astype(np.float32)
        xd = x.astype(np.float64)
        eta = float(rng.uniform(0.3, 2.5))
        _, w, st = threshold_best_capped(x, eta, cap)
        margin = _window_sum(x, w, st) - eta * math.sqrt(w)
        assert math.isclose(margin, _brute_max_margin(xd, eta, cap), rel_tol=1e-6, abs_tol=1e-6)
        _, w, st = threshold_scan_capped(x, eta, cap)
        first_end = _brute_first_end(xd, eta, cap)
        assert (st + w if w else None) == first_end


def test_backward_table_attains_the_smallest_threshold():
    """Algorithm 3 alone: at every end t of the next block, the tabulated start attains
    min{S_{i-1} + eta sqrt(t-i+1) : t-W+1 <= i <= hi} over the starts of the completed block."""
    from kadane_core.capped import _backward_table

    rng = np.random.default_rng(5)
    for _ in range(400):
        w = int(rng.integers(2, 12))
        x = (rng.standard_normal(2 * w) * rng.uniform(0.3, 3.0) + rng.uniform(-1, 1)).astype(np.float64)
        cum = np.concatenate(([0.0], np.cumsum(x)))
        eta = float(rng.uniform(0.2, 3.0))
        hi = w  # the first block is complete: starts 1..w, ends w+1..2w-1
        g_start = np.empty(w + 1, dtype=np.int64)
        g_beg = np.empty(w + 1, dtype=np.float64)
        t_start = np.zeros(w + 1, dtype=np.int64)
        _backward_table(cum, hi, w, eta, g_start, g_beg, t_start)
        for t in range(hi + 1, hi + w):
            thr = {i: cum[i - 1] + eta * math.sqrt(t - i + 1) for i in range(t - w + 1, hi + 1)}
            i = int(t_start[t - hi])
            assert i in thr, (w, t, i)
            assert math.isclose(thr[i], min(thr.values()), rel_tol=1e-12, abs_tol=1e-12)


def test_invalid_arguments():
    x = np.zeros(4, dtype=np.float32)
    with pytest.raises(ValueError):
        threshold_scan_capped(x, 3.0, 0)
    with pytest.raises(ValueError):
        threshold_scan_capped(x, 0.0, 2)
    with pytest.raises(ValueError):
        threshold_best_capped(x, -1.0, 2)


@pytest.mark.parametrize("max_width", [1, 5, 128, 1000])
def test_threshold_scan_on_blocks(max_width):
    """The block wrapper returns, per stream, what the one-stream scan returns."""
    rng = np.random.default_rng(max_width)
    rows = rng.standard_normal((7, 3000)).astype(np.float32)
    rows[2, 100:140] += np.float32(9.0 / np.sqrt(40))
    block = kc.interleave_streams(rows)
    scan = kc.threshold_scan_capped_interleaved(block, 4.0, max_width)
    for s, row in enumerate(rows):
        want = kc.threshold_scan_capped(row, 4.0, max_width)
        got = (scan[0][s], scan[1][s], scan[2][s])
        if want[1] == 0:
            assert got == (-np.inf, 0, 0)
        else:
            assert got == (np.float32(want[0]), want[1], want[2])
