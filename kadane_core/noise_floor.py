r"""Noise floor of a biased Kadane pass and the widths one bias serves.

On a signal-free stream Kadane's running sum with reset is a random walk with drift ``-b``
reflected at zero, and the biased maximum is the greatest height it reaches in ``N`` steps. Its
typical value ``c(b)`` makes ``S = b w + c(b)`` the effective threshold of the biased search, so
a box at ``\snr = eta`` (sum ``eta sqrt(w)``) is usually returned only between the two crossings
of that line with the concave threshold curve. :func:`served_widths` is those crossings.

Kept out of the package ``__init__`` alongside :mod:`kadane_core.figure_style`: it is figure and
estimate geometry rather than a search kernel. Shared because two areas draw the same estimate --
the statistics calibration figure (guide curves over the measured success map) and the
publication geometry schematic -- and they must not drift apart.
"""

from __future__ import annotations

import math

import numpy as np
import numpy.typing as npt

from kadane_core.core import kadane_one

N_SAMPLES = 4096  # stream length of the calibration (256 before 2026-10-04); the floor grows only logarithmically with it
NOISE_STREAMS = 4000  # signal-free streams behind a simulated floor
NOISE_SEED = 20260915
FLOOR_QUANTILES = (0.5, 0.10, 0.90)  # median and the 10th-90th band drawn as the floor's scatter


def analytic_noise_floor(bias: float, *, n_samples: int = N_SAMPLES) -> float:
    """``c(b) = ln(2 b^2 N) / (2 b)``, the height the reflected walk reaches once on average.

    The continuous-walk estimate of the manuscript, and the floor the figures draw. The sampled
    walk sits about one unit below it at the biases used here (:func:`simulated_noise_floor`),
    which widens the served range slightly at both ends.
    """
    return float(np.log(2.0 * bias * bias * n_samples) / (2.0 * bias))


def analytic_floor_quantiles(
    bias: float,
    *,
    n_samples: int = N_SAMPLES,
    quantiles: tuple[float, ...] = FLOOR_QUANTILES,
) -> tuple[float, ...]:
    """Quantiles of the biased maximum under the Gumbel law of the continuous walk.

    ``P[M_b <= x] = exp(-exp(-2 b (x - c)))``, location :func:`analytic_noise_floor` and scale
    ``1/(2b)``, so the quantile at ``q`` is ``c - ln(-ln q) / (2 b)``. The closed-form
    counterpart of :func:`simulated_noise_floor`: the median sits at ``c + 0.37/(2b)`` and the
    10th to 90th percentiles at ``c - 0.83/(2b)`` and ``c + 2.25/(2b)``.
    """
    floor = analytic_noise_floor(bias, n_samples=n_samples)
    return tuple(float(floor - math.log(-math.log(q)) / (2.0 * bias)) for q in quantiles)


def simulated_noise_floor(
    bias: float,
    *,
    n_samples: int = N_SAMPLES,
    n_streams: int = NOISE_STREAMS,
    seed: int = NOISE_SEED,
    quantiles: tuple[float, ...] = FLOOR_QUANTILES,
) -> tuple[float, ...]:
    """Quantiles of the biased maximum ``max_{i<=j} sum(n_t - b)`` over signal-free streams.

    The default ``quantiles`` give the typical floor ``c(b)`` and its 10th-90th percentile
    scatter. ``seed`` is not varied with ``bias``, so a curve computed over a bias grid sees the
    same streams at every bias (common random numbers) and is smooth in ``bias``.

    The sampled walk overshoots the wall at zero and the height it climbs to, so these sit about
    one unit below :func:`analytic_floor_quantiles`; the figures draw the analytic law and this
    function measures the gap (manuscript Appendix B).
    """
    rng = np.random.default_rng(seed)
    maxima = np.empty(n_streams)
    for k in range(n_streams):
        raw_sum, width, _ = kadane_one(rng.standard_normal(n_samples).astype(np.float32), bias)
        maxima[k] = raw_sum - width * bias  # kadane_one adds the penalty back; undo it
    return tuple(float(np.quantile(maxima, q)) for q in quantiles)


def served_widths(eta: float, bias: float, floor: float) -> tuple[float, float] | None:
    """Crossings of ``S = eta sqrt(w)`` with ``S = bias w + floor``: the widths ``bias`` serves.

    Returns ``(w_minus, w_plus)``, the narrow and wide crossings of the manuscript's served-range
    equation, or ``None`` when the line clears the curve (``4 bias floor > eta^2``) and the bias
    serves no width at all. A floor at or below zero (a bias so large that the biased stream
    rarely leaves the reset) puts the line below the curve at every positive width: the box
    always clears it, there is no narrow crossing, and ``w_minus`` is 0.
    """
    disc = eta * eta - 4.0 * bias * floor
    if disc < 0.0:
        return None
    root = np.sqrt(disc)
    w_minus = 0.0 if floor <= 0.0 else ((eta - root) / (2.0 * bias)) ** 2
    return w_minus, ((eta + root) / (2.0 * bias)) ** 2


def served_width_curves(
    eta: float,
    biases: npt.NDArray[np.float64],
    *,
    n_samples: int = N_SAMPLES,
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """The two served-width crossings over a grid of biases, on the analytic floor.

    Returns ``(w_minus, w_plus)``, each the same length as ``biases``, with ``NaN`` wherever the
    bias serves no width. Drawn against ``biases`` these are the two branches of the estimate.
    """
    w_minus = np.full(len(biases), np.nan)
    w_plus = np.full(len(biases), np.nan)
    for i, bias in enumerate(biases):
        floor = analytic_noise_floor(float(bias), n_samples=n_samples)
        served = served_widths(eta, float(bias), floor)
        if served is not None:
            w_minus[i], w_plus[i] = served
    return w_minus, w_plus


# --- the dilution edge: the same walk, unreflected, started at the edge of the box ---------------

DILUTION_LEVEL = 0.9  # the edge is where the extension keeps the tolerance with this probability
_QUADRATURE_NODES = 200  # Gauss-Legendre nodes for the failure integral; converged to 1e-6 at 100
_SQRT2 = float(np.sqrt(2.0))


def dilution_edge_typical(eta: float, delta: float) -> float:
    """``u_*`` of the dilution edge ``b = u_* / sqrt(w)`` with the extension at its expected size.

    Beside the box the biased stream is a walk with drift ``-b``; Kadane extends the window to
    the walk's maximum on each side, an expected ``1/(2 b^2)`` samples carrying a noise sum of
    ``1/b``. With both sides at their means the window has width ``w + 1/b^2`` and sum
    ``eta sqrt(w) + 2/b``, and the tolerance ``delta`` is met when
    ``(eta u + 2) / sqrt(u^2 + 1) >= eta - delta`` with ``u = b sqrt(w)``. Returns the root
    ``u_*`` of that equation (the positive root of a quadratic).
    """
    a = 2.0 * eta * delta - delta * delta
    b = 4.0 * eta
    c = 4.0 - (eta - delta) ** 2
    return float((-b + np.sqrt(b * b - 4.0 * a * c)) / (2.0 * a))


_erfc = np.vectorize(math.erfc, otypes=[np.float64])


def extension_time_cdf(t: npt.ArrayLike, y: npt.ArrayLike) -> npt.NDArray[np.float64]:
    """``P[T <= t | Y = y]`` for the scaled length ``T`` of the two-sided extension of height ``Y``.

    In the walk's own units the height ``2 b M`` of one side is exponential with unit mean and
    its length ``b^2 tau`` is inverse Gaussian with mean ``b M`` and shape ``(b M)^2`` (the
    first-passage time of the reversed walk). First-passage times add, so both sides together
    are one extension of height ``Y`` (density ``Y e^-Y``) and length ``T`` inverse Gaussian
    with mean ``Y/2`` and shape ``Y^2/4``, whose distribution function is
    ``Phi(sqrt t - Y/(2 sqrt t)) + e^Y Phi(-sqrt t - Y/(2 sqrt t))``. Exact in double precision
    for ``Y`` up to about 700, far beyond any threshold of interest.
    """
    t_arr = np.asarray(t, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    r = np.sqrt(t_arr)
    first = 0.5 * _erfc(-(r - y_arr / (2.0 * r)) / _SQRT2)
    second = 0.5 * np.exp(y_arr) * _erfc((r + y_arr / (2.0 * r)) / _SQRT2)
    return np.asarray(first + second, dtype=np.float64)


def dilution_failure(u: float, eta: float, delta: float) -> float:
    """Probability that the extension of the returned window costs the tolerance ``delta``.

    The re-scored SNR of the window depends on ``b`` and ``w`` only through ``u = b sqrt(w)``:
    ``(eta + (Y/2 + T)/u) / sqrt(1 + T/u^2)``. For a given height ``Y`` it falls below
    ``eta - delta`` when ``T`` lies between the two roots of
    ``(eta u + Y/2 + T)^2 = (eta - delta)^2 (u^2 + T)``, which are real for
    ``Y <= Y_max = [(eta - delta)^2 - 4 eta u + 4 u^2] / 2``. The failure probability is the
    integral of ``Y e^-Y [F(T_2 | Y) - F(T_1 | Y)]`` over ``0 < Y < Y_max``, evaluated by
    Gauss-Legendre quadrature; it is zero when ``Y_max <= 0``, i.e. for
    ``u >= [eta - sqrt(2 eta delta - delta^2)] / 2``.
    """
    q = (eta - delta) ** 2
    y_max = 0.5 * (q - 4.0 * eta * u + 4.0 * u * u)
    if y_max <= 0.0:
        return 0.0
    nodes, weights = np.polynomial.legendre.leggauss(_QUADRATURE_NODES)
    y = 0.5 * y_max * (nodes + 1.0)
    w = 0.5 * y_max * weights
    p = eta * u + 0.5 * y
    root = np.sqrt(np.maximum(q * (q - 4.0 * p + 4.0 * u * u), 0.0))
    t_low = np.maximum(0.5 * ((q - 2.0 * p) - root), 1e-300)
    t_high = np.maximum(0.5 * ((q - 2.0 * p) + root), 1e-300)
    fail = extension_time_cdf(t_high, y) - extension_time_cdf(t_low, y)
    return float(np.clip(np.sum(w * y * np.exp(-y) * fail), 0.0, 1.0))


def dilution_success(u: float, eta: float, delta: float) -> float:
    """``1 - dilution_failure``: the probability that the extended window keeps ``snr >= eta - delta``."""
    return 1.0 - dilution_failure(u, eta, delta)


def dilution_edge(eta: float, delta: float, *, level: float = DILUTION_LEVEL) -> float:
    """``u_*`` of the dilution edge ``b = u_* / sqrt(w)`` under the law of the extension.

    The smallest ``u`` at which :func:`dilution_success` reaches ``level``, by bisection on the
    exact integral; 0 when the extension never costs the tolerance. The scatter of the
    extension's length about its mean makes this larger than :func:`dilution_edge_typical`:
    the failing extensions are long climbs that gain little.
    """
    lo, hi = 1e-3, 5.0
    if dilution_success(lo, eta, delta) >= level:
        return 0.0
    if dilution_success(hi, eta, delta) < level:
        msg = f"the extension costs the tolerance with probability above {1 - level:g} even at u={hi}"
        raise ValueError(msg)
    while hi - lo > 1e-6:
        mid = 0.5 * (lo + hi)
        if dilution_success(mid, eta, delta) >= level:
            hi = mid
        else:
            lo = mid
    return float(hi)


def dilution_edge_curve(
    etas: npt.NDArray[np.float64], delta: float, *, level: float = DILUTION_LEVEL
) -> npt.NDArray[np.float64]:
    """:func:`dilution_edge` over a grid of thresholds."""
    return np.array([dilution_edge(float(eta), delta, level=level) for eta in etas])
