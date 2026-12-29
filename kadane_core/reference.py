"""The biased Kadane search in plain Python: slow, and meant to be read.

Start here to see the algorithm. Nothing in this file is compiled or vectorized, and it needs
only a sequence of numbers. The fast kernels (``kadane_core.core``, ``kadane_core.simd``,
``kadane_rs``, ``kadane_cuda``) compute the same thing, and ``tests/test_reference.py`` checks that
they do.

The data are one stream ``x`` of unit-variance noise, possibly with a rectangular pulse in it. A
boxcar search scores the window of width ``w`` that starts at ``i`` by its signal-to-noise ratio

    SNR(i, w) = (x[i] + ... + x[i + w - 1]) / sqrt(w)

and wants the window with the highest score. Trying every window costs ``O(N * W_max)``.

Kadane's algorithm finds the window with the largest *sum* in one ``O(N)`` pass, over all widths at
once. The largest sum is not the largest SNR, so every sample is first lowered by a bias ``b``. The
biased sum of a window is ``sum - b * w``: the bias charges each sample of width a fixed price, and
its value sets which widths the pass favours (a large bias favours narrow windows). The pass proposes
one window; its true SNR is then computed from its sum and width, so the reported score is always
the SNR of a real window and can never exceed that of the exhaustive search. A bank of one or two
calibrated biases covers the widths 1 to 128 (``02_statistics/results/bias_bucket_selection.csv``).

Example::

    import numpy as np
    from kadane_core.reference import kadane_search

    rng = np.random.default_rng(0)
    x = rng.standard_normal(4096)
    x[1000:1016] += 2.5                       # a pulse of width 16 and SNR 2.5 * sqrt(16) = 10
    snr, width, start = kadane_search(x, biases=[0.79])
"""

from __future__ import annotations

import math
from collections.abc import Sequence


def kadane_pass(x: Sequence[float], bias: float) -> tuple[float, int, int]:
    """One Kadane pass on ``x - bias``. Returns ``(sum, width, start)`` of the proposed window.

    ``sum`` is the plain (unbiased) sum of the window's samples.
    """
    best_biased_sum = -math.inf  # largest biased sum of any window seen so far
    best_start = 0
    best_end = 0

    run = 0.0  # biased sum of the best window that ends at the current sample
    run_start = 0  # where that window starts

    for i in range(len(x)):
        run += float(x[i]) - bias

        if run > best_biased_sum:
            best_biased_sum = run
            best_start = run_start
            best_end = i

        # A window that has sunk below zero can only lower whatever follows it, so the next
        # window starts fresh at the next sample. Written as "not >=" so that a NaN sample
        # also ends the run.
        if not run >= 0.0:
            run = 0.0
            run_start = i + 1

    width = best_end - best_start + 1
    # undo the bias: biased sum = sum - bias * width
    return best_biased_sum + bias * width, width, best_start


def kadane_search(x: Sequence[float], biases: Sequence[float]) -> tuple[float, int, int]:
    """Run one pass per bias and keep the window with the highest true SNR.

    Returns ``(snr, width, start)`` with ``snr = sum / sqrt(width)``.
    """
    best = (-math.inf, 1, 0)
    for bias in biases:
        window_sum, width, start = kadane_pass(x, float(bias))
        snr = window_sum / math.sqrt(width)
        if snr > best[0]:
            best = (snr, width, start)
    return best


def boxcar_search(x: Sequence[float], max_width: int) -> tuple[float, int, int]:
    """The exhaustive search that Kadane replaces: every window of width 1 to ``max_width``.

    Returns ``(snr, width, start)``. Costs ``O(N * max_width)``.
    """
    n = len(x)
    prefix = [0.0] * (n + 1)  # prefix[i] = x[0] + ... + x[i - 1]
    for i in range(n):
        prefix[i + 1] = prefix[i] + float(x[i])

    best = (-math.inf, 1, 0)
    for width in range(1, min(max_width, n) + 1):
        for start in range(n - width + 1):
            snr = (prefix[start + width] - prefix[start]) / math.sqrt(width)
            if snr > best[0]:
                best = (snr, width, start)
    return best
