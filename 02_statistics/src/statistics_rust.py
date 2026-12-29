#!/usr/bin/env python
"""Recovery of the Rust kernels and of the Kadane bound gate on the trials of the width-bank comparison.

The trials are those of :func:`statistics_recovery.run_width_bank_comparison`, drawn again from its seed
(``RecoveryExperimentsConfig.seed`` = 4242, 256 per width 1..128, FRB: eta 10, delta 2; the methods draw
nothing, so the same generator gives the same signals). Each width's 256 streams are scored as one
interleaved float32 block by:

* the Rust kernels of ``kadane_rs/`` (:mod:`kadane_core.rust`): Kadane K = 1, K = 2, decimated Kadane
  f = 4 (the FRB banks of ``bias_bucket_selection.csv`` / ``decimated_bank_selection.csv``), the
  power-of-two, geometric (1.5) and dense (1..128) boxcar banks, the decimated power-of-two scan;
* the Kadane bound gate (Rust) at the FRB threshold eta - delta = 8, bias ``gate_bias(8, 128)``;
* the same kernels in Numba (:mod:`kadane_core.simd`, float32), to check trial by trial that the Rust
  ports return the same window.

A trial succeeds when the reported SNR is at least 8; ``ratio`` is the reported SNR over the dense
reference of the trial. Writes ``../results/rust_recovery/``: ``recovery_summary.csv`` (per method),
``recovery_per_width.csv`` and ``agreement.csv`` (Rust vs Numba windows), and prints the summary.
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

import kadane_core as kc
from kadane_core import rust
from kadane_core.core import gate_bias
from statistics_config import DEFAULT_CONFIG, DEFAULT_EXPERIMENTS, RESULTS
from statistics_search import rectangular_trial

OUT = RESULTS / "rust_recovery"
SCENARIO = DEFAULT_CONFIG.scenarios[0]  # FRB
THRESHOLD = SCENARIO.eta - SCENARIO.delta


def _banks(results: Path) -> dict[str, np.ndarray]:
    """The FRB banks of the last calibration run: K = 1, K = 2 biases and the decimated (f = 4) pair."""
    with (results / "bias_bucket_selection.csv").open() as fh:
        rows = [r for r in csv.DictReader(fh) if r["scenario"] == SCENARIO.name]
    k = {kk: np.asarray([float(r["selected_bias"]) for r in rows if int(r["k"]) == kk], dtype=np.float32) for kk in (1, 2)}
    with (results / "decimated_bank_selection.csv").open() as fh:
        dec = [
            r for r in csv.DictReader(fh)
            if r["scenario"] == SCENARIO.name and r["width_max"] == "128" and r["decimation_factor"] == "4"
        ]
    pair = {r["stream"]: float(r["selected_bias"]) for r in dec}
    return {"K1": k[1], "K2": k[2], "dec4": np.asarray([pair["stream"], pair["decimated"]], dtype=np.float32)}


def main() -> None:
    config = DEFAULT_CONFIG
    widths = config.widths
    n_trials = DEFAULT_EXPERIMENTS.bank_trials_per_cell
    banks = _banks(RESULTS)
    power2 = np.ascontiguousarray(kc.generate_power2_width_trials(config.width_max), dtype=np.int64)
    geometric = np.ascontiguousarray(kc.generate_geometric_width_trials(config.width_max, 1.5), dtype=np.int64)
    dense = np.ascontiguousarray(widths, dtype=np.int64)
    bias_gate = np.float32(gate_bias(THRESHOLD, config.width_max))
    s_bias, d_bias = float(banks["dec4"][0]), float(banks["dec4"][1])
    methods = {
        "kadane_K1": (lambda b: rust.kadane_bias_snr_interleaved_f32(b, banks["K1"]),
                      lambda b: kc.kadane_bias_snr_interleaved_f32(b, banks["K1"])),
        "kadane_K2": (lambda b: rust.kadane_bias_snr_interleaved_f32(b, banks["K2"]),
                      lambda b: kc.kadane_bias_snr_interleaved_f32(b, banks["K2"])),
        "kadane_K1_decimate4": (lambda b: rust.kadane_bias_snr_decimate_interleaved_f32(b, s_bias, d_bias, 4),
                                lambda b: kc.kadane_bias_snr_decimate_interleaved_f32(b, s_bias, d_bias, 4)),
        "boxcar_power2_max128": (lambda b: rust.single_pulse_snr_prefix_interleaved(b, power2),
                                 lambda b: kc.single_pulse_snr_prefix_interleaved(b, power2)),
        "boxcar_power2_decimate_max128": (lambda b: rust.single_pulse_snr_decimate_interleaved(b, 128),
                                          lambda b: kc.single_pulse_snr_decimate_interleaved(b, 128)),
        "boxcar_geometric1p5_max128": (lambda b: rust.single_pulse_snr_prefix_interleaved(b, geometric),
                                       lambda b: kc.single_pulse_snr_prefix_interleaved(b, geometric)),
        "boxcar_dense_max128": (lambda b: rust.single_pulse_snr_prefix_interleaved(b, dense),
                                lambda b: kc.single_pulse_snr_prefix_interleaved(b, dense)),
        "kadane_gate": (lambda b: rust.kadane_gate_interleaved_f32(b, bias_gate, THRESHOLD, config.width_max), None),
    }
    names = list(methods)
    snrs = np.zeros((len(names), len(widths), n_trials))
    reference = np.zeros((len(widths), n_trials))
    agree = np.zeros(len(names), dtype=np.int64)
    flagged = np.zeros((len(widths), n_trials), dtype=np.int64)
    rng = np.random.default_rng(DEFAULT_EXPERIMENTS.seed)
    for i_w, width in enumerate(widths):
        rows = np.empty((n_trials, config.nbins), dtype=np.float32)
        for t in range(n_trials):
            signal, snr_boxcar, _ = rectangular_trial(width=int(width), snr_inj=float(SCENARIO.eta), rng=rng, config=config)
            rows[t] = signal
            reference[i_w, t] = snr_boxcar
        block = kc.interleave_streams(rows)
        for i_m, name in enumerate(names):
            run_rs, run_nb = methods[name]
            got = run_rs(block)
            snrs[i_m, i_w] = got[0]
            if name == "kadane_gate":
                flagged[i_w] = got[3]
            if run_nb is not None:
                want = run_nb(block)
                agree[i_m] += int(np.sum((got[1] == want[1]) & (got[2] == want[2]) & (got[0] == want[0])))
        if (i_w + 1) % 16 == 0:
            print(f"width {int(width)} done", flush=True)

    OUT.mkdir(parents=True, exist_ok=True)
    recovered = snrs >= THRESHOLD
    ratio = snrs / reference[None]
    summary = []
    for i_m, name in enumerate(names):
        per_width = recovered[i_m].mean(axis=1)
        summary.append({
            "method": name,
            "implementation": "rust",
            "scenario": SCENARIO.name,
            "threshold_snr": THRESHOLD,
            "n_trials": int(recovered[i_m].size),
            "overall_recovery_fraction": float(recovered[i_m].mean()),
            "worst_width_recovery_fraction": float(per_width.min()),
            "worst_width": int(widths[int(np.argmin(per_width))]),
            "mean_snr_ratio": float(ratio[i_m].mean()),
            "worst_width_mean_snr_ratio": float(ratio[i_m].mean(axis=1).min()),
            "same_window_as_numba": "" if methods[name][1] is None else f"{agree[i_m]}/{recovered[i_m].size}",
            "mean_flagged_ends_per_trial": float(flagged.mean()) if name == "kadane_gate" else "",
        })
    with (OUT / "recovery_summary.csv").open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    with (OUT / "recovery_per_width.csv").open("w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["method", "width", "n_trials", "n_recovered", "recovery_fraction", "mean_snr_ratio"])
        for i_m, name in enumerate(names):
            for i_w, width in enumerate(widths):
                writer.writerow([name, int(width), n_trials, int(recovered[i_m, i_w].sum()),
                                 f"{recovered[i_m, i_w].mean():.6g}", f"{ratio[i_m, i_w].mean():.6g}"])
    for row in summary:
        print(f"{row['method']:32s} overall {row['overall_recovery_fraction']:.5f}  worst {row['worst_width_recovery_fraction']:.5f} "
              f"(w={row['worst_width']})  mean ratio {row['mean_snr_ratio']:.4f}  same window {row['same_window_as_numba']}")
    print(f"gate: flagged ends per trial {flagged.mean():.2f} (max {flagged.max()}), "
          f"trials where the gate's report differs from the dense reference by > 1e-5: "
          f"{int(np.sum(np.abs(snrs[names.index('kadane_gate')] - reference) > 1e-5 * reference))}")


if __name__ == "__main__":
    main()
