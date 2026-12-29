"""Check the noise-floor formula of the manuscript (Appendix: the noise floor).

Simulates the biased maximum ``M = max_t R_t`` of Kadane's running sum with reset,
``R_t = max(0, R_{t-1} + x_t - b)``, on signal-free Gaussian streams, and compares it with the
Gumbel law ``P[M <= x] = exp(-2 b^2 N exp(-2 b (x + 2 rho)))`` whose location is manuscript
equation (noise_floor), ``c(b) = ln(2 b^2 N) / (2 b)``, with Siegmund's overshoot correction
``2 rho = 1.166`` for the discrete walk. Prints the table quoted in the appendix.
"""

from __future__ import annotations

import numpy as np

N_SAMPLES = 4096  # the calibration's stream length (256 before 2026-10-04)
N_STREAMS = 40_000
SEED = 1
SIEGMUND_SHIFT = 1.166  # 2 * 0.5826, one overshoot per barrier (reset at zero, level x)
GUMBEL_MEDIAN = 0.3665  # -ln(ln 2): median minus location, in units of the scale
BIASES = (0.688, 0.789, 1.2, 1.926)  # the FRB K <= 2 banks at N = 4096, FRB-only grid (Table 2), and Fig. B1's b = 1.2


def biased_maximum(bias: float, rng: np.random.Generator) -> np.ndarray:
    """Kadane's maximum-subarray sum of ``x_t - b`` for ``N_STREAMS`` signal-free streams."""
    x = rng.standard_normal((N_STREAMS, N_SAMPLES)) - bias
    running = np.zeros(N_STREAMS)
    maxima = np.zeros(N_STREAMS)
    for t in range(N_SAMPLES):
        running = np.maximum(0.0, running + x[:, t])
        maxima = np.maximum(maxima, running)
    return maxima


def gumbel_cdf(x: float, bias: float) -> float:
    rate = 2.0 * bias * bias * N_SAMPLES
    return float(np.exp(-rate * np.exp(-2.0 * bias * (x + SIEGMUND_SHIFT))))


def main() -> None:
    rng = np.random.default_rng(SEED)
    print(f"N={N_SAMPLES}, {N_STREAMS} streams per bias, seed {SEED}")
    print(
        f"{'b':>5} {'sim median':>10} {'c(b)':>6} {'corrected median':>16} "
        f"{'tail slope':>10} {'-2b':>6}"
    )
    for bias in BIASES:
        maxima = biased_maximum(bias, rng)
        location = np.log(2.0 * bias * bias * N_SAMPLES) / (2.0 * bias)
        corrected_median = location + GUMBEL_MEDIAN / (2.0 * bias) - SIEGMUND_SHIFT
        levels = np.quantile(maxima, [0.5, 0.7, 0.9, 0.97])
        tail = np.log([np.mean(maxima > q) for q in levels])
        slope = np.polyfit(levels, tail, 1)[0]
        print(
            f"{bias:5.2f} {np.median(maxima):10.2f} {location:6.2f} {corrected_median:16.2f} "
            f"{slope:10.2f} {-2.0 * bias:6.2f}"
        )
    bias = 0.53
    maxima = biased_maximum(bias, rng)
    print(f"\nCDF at b={bias}: level, simulated, corrected Gumbel")
    worst = 0.0
    for level in (2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 6.0):
        simulated = float(np.mean(maxima <= level))
        predicted = gumbel_cdf(level, bias)
        if simulated >= 0.4:
            worst = max(worst, abs(simulated - predicted))
        print(f"{level:6.1f} {simulated:10.3f} {predicted:10.3f}")
    print(f"largest |difference| above the 40th percentile: {worst:.3f}")


if __name__ == "__main__":
    main()
