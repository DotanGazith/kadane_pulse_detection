#!/usr/bin/env python
"""The flag rate of the single Kadane gate on noise, at the threshold 8 and widths 1..128.

The gate (``kadane_core.core.kadane_gate_snr``) is a float32 value-only Kadane pass at the bias
``gate_bias(T, W)`` = T / (1 + sqrt W). It flags every sample whose running sum reaches a cut and scores only
the flagged ends exactly, so its cost on noise is set by the fraction of samples it flags. This script measures
that fraction on unit Gaussian noise in 8 batches (seeds 1000..1007) of 1024 streams of 16384 samples each, at
two cuts:

- the stated cut, M_cut = min over w <= W of (T sqrt(w) - b w) = T sqrt(W) / (1 + sqrt W), the cut of the
  manuscript's Section 2.7 (equation gate_cut_value);
- the kernel's cut ``gate_cut``, the stated cut less the rounding allowance (0.05 at T = 8, W = 128).

Both counts come from the same float32 running sum as the kernel's (``_count_flags``); the count at the
kernel's cut is checked against ``kadane_gate_snr``'s own on every stream. Each rate is compared with two
estimates from the walk's stationary law: the diffusion estimate exp(-2 b cut), and the same with the cut
raised by rho = -zeta(1/2) / sqrt(2 pi) = 0.5826, the overshoot correction for Gaussian steps (Siegmund 1985).

Writes ``../results/gate_flag_rate/gate_flag_rate.csv`` (one row per batch and cut) and prints the summary.
A few seconds once the gate is compiled.
"""

from __future__ import annotations

import csv
import math
from pathlib import Path

import numpy as np
import numpy.typing as npt
from numba import njit

from kadane_core.core import gate_bias, gate_cut, kadane_gate_snr

THRESHOLD = 8.0
MAX_WIDTH = 128
SEEDS = tuple(range(1000, 1008))
N_STREAMS = 1024
STREAM_LENGTH = 16384
OVERSHOOT_RHO = 1.4603545088095868 / math.sqrt(2.0 * math.pi)  # -zeta(1/2) / sqrt(2 pi)
OUT_DIR = Path(__file__).resolve().parent.parent / "results" / "gate_flag_rate"


@njit("i8(f4[::1], f4, f4)", cache=True)
def _count_flags(norm_data: npt.NDArray[np.float32], bias: np.float32, cut: np.float32) -> int:
    """Samples whose float32 running sum reaches ``cut``: the value pass of ``kadane_gate_snr``, at any cut."""
    zero = np.float32(0.0)
    c = zero
    n_flagged = 0
    for i in range(len(norm_data)):
        c = c + (norm_data[i] - bias)
        if c >= cut:
            n_flagged += 1
        if not c >= zero:
            c = zero
    return n_flagged


def stated_cut(bias: np.float32) -> np.float32:
    """M_cut = min over w <= W of (T sqrt(w) - b w), rounded down to float32 as ``gate_cut`` rounds."""
    b = float(bias)
    cut = min(THRESHOLD * math.sqrt(w) - b * w for w in range(1, MAX_WIDTH + 1))
    c32 = np.float32(cut)
    if float(c32) > cut:
        c32 = np.nextafter(c32, np.float32(-np.inf))
    return c32


def batch_flags(seed: int, bias: np.float32, cuts: dict[str, np.float32]) -> dict[str, int]:
    """Samples flagged at each cut over one batch of ``N_STREAMS`` noise streams."""
    rng = np.random.default_rng(seed)
    flagged = dict.fromkeys(cuts, 0)
    for _ in range(N_STREAMS):
        noise = rng.standard_normal(STREAM_LENGTH).astype(np.float32)
        kernel_count = int(kadane_gate_snr(noise, bias, THRESHOLD, MAX_WIDTH)[3])
        for name, cut in cuts.items():
            count = _count_flags(noise, bias, cut)
            if name == "kernel" and count != kernel_count:
                raise RuntimeError(f"seed {seed}: count {count} at the kernel's cut, kernel {kernel_count}")
            flagged[name] += count
    return flagged


def main() -> None:
    bias = np.float32(gate_bias(THRESHOLD, MAX_WIDTH))
    cuts = {"stated": stated_cut(bias), "kernel": gate_cut(bias, THRESHOLD, MAX_WIDTH)}
    n_samples = N_STREAMS * STREAM_LENGTH
    rows = []
    for seed in SEEDS:
        flagged = batch_flags(seed, bias, cuts)
        for name, cut in cuts.items():
            rows.append(
                {
                    "seed": seed,
                    "n_streams": N_STREAMS,
                    "stream_length": STREAM_LENGTH,
                    "threshold": THRESHOLD,
                    "max_width": MAX_WIDTH,
                    "bias": float(bias),
                    "cut_name": name,
                    "cut": float(cut),
                    "n_flagged": flagged[name],
                    "n_samples": n_samples,
                    "flag_rate": flagged[name] / n_samples,
                }
            )
        counts = ", ".join(f"{flagged[name]} at the {name} cut" for name in cuts)
        print(f"seed {seed}: {counts} (of {n_samples} samples)", flush=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUT_DIR / "gate_flag_rate.csv", "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"bias {float(bias):.6g} (T = {THRESHOLD:g}, W = {MAX_WIDTH}), {len(SEEDS) * n_samples} samples")
    for name, cut in cuts.items():
        rates = np.array([row["flag_rate"] for row in rows if row["cut_name"] == name])
        mean = float(rates.mean())
        error = float(rates.std(ddof=1) / math.sqrt(len(rates)))
        estimate = math.exp(-2.0 * float(bias) * float(cut))
        estimate_corrected = math.exp(-2.0 * float(bias) * (float(cut) + OVERSHOOT_RHO))
        print(
            f"{name} cut {float(cut):.6g}: flag rate {mean:.4g} +- {error:.2g} (standard error over {len(rates)}"
            f" batches); diffusion estimate {estimate:.4g} ({estimate / mean:.3g} times), with the overshoot"
            f" correction {estimate_corrected:.4g}"
        )


if __name__ == "__main__":
    main()
