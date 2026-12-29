"""CSV and provenance writers for the statistics artifacts."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from kadane_core.noise_floor import (
    DILUTION_LEVEL,
    N_SAMPLES,
    dilution_edge,
    dilution_edge_typical,
)

from statistics_calibration import RectangularCalibration
from statistics_config import Row


def write_csv(rows: list[Row], path: Path) -> None:
    """Write dict rows as CSV; the header is the key order of the first row."""
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_run_summary(calibration: RectangularCalibration, path: Path) -> None:
    """Record the configuration the artifacts in ``results/`` were generated with."""
    config = calibration.config
    scenario_values = "; ".join(f"{s.name}: eta = `{s.eta:g}`, delta = `{s.delta:g}`" for s in config.scenarios)
    k_values = ", ".join(str(k) for k in config.k_values)
    factors = ", ".join(str(f) for f in config.decimation_factors)
    design = config.scenario(config.design_snr)
    u_typical = dilution_edge_typical(design.eta, design.delta)
    u_star = dilution_edge(design.eta, design.delta)
    if config.dense_excess_max is None:
        acceptance_line = "- Acceptance rule: none; every draw is kept."
    else:
        draws = calibration.draws
        accepted_per_snr = ", ".join(
            f"{config.scenario(float(value)).name} {draws.shape[2] * draws.shape[0] / float(draws[:, i].sum()):.1%}"
            for i, value in enumerate(calibration.snr_grid)
        )
        per_cell = draws.shape[2] / draws.sum(axis=2, dtype=np.float64)
        i_min = np.unravel_index(int(np.argmin(per_cell)), per_cell.shape)
        acceptance_line = (
            f"- Acceptance rule: a draw is kept only if the dense reference is at most `snr_inj + {config.dense_excess_max:g}`;\n"
            f"  rejected draws are redrawn from the same stream. Accepted fraction of the calibration\n"
            f"  draws: {draws.size / float(draws.sum()):.1%} overall ({accepted_per_snr}); lowest cell\n"
            f"  {per_cell[i_min]:.1%} at width `{int(calibration.width_grid[i_min[0]])}`, SNR `{calibration.snr_grid[i_min[1]]:g}`."
        )
    path.write_text(
        f"""# Rectangular statistics regeneration summary

Configuration of the artifacts in this folder, written by `02_statistics/src/make_figures.py`
(the artifacts themselves are described in `README.md`):

- Stream: `{config.nbins}` bins of unit white noise, linear (non-wrapping).
- Injected widths: every integer `1..{config.width_max}`. Scenarios (injected SNR eta, success
  tolerance delta): {scenario_values}.
- Injection: the box amplitude is set after the noise draw,
  `A = (snr_inj*sqrt(w) - sum(noise in box)) / w`, so the injected interval's boxcar SNR is
  exactly `snr_inj`; the dense reference over widths `1..{config.width_max}` therefore always
  reaches it and may exceed it on a neighbouring window.
{acceptance_line}
- Candidate biases: `{len(calibration.bias_grid)}` log-spaced values from
  `{calibration.bias_grid.min():.6g}` to `{calibration.bias_grid.max():.6g}`.
- Trials per `(width, scenario)` cell: `{config.trials_per_cell}` (seed `{config.seed}`).
- Success rule: `snr_kadane >= eta - delta` of the trial's scenario.
- Bank sizes `K = {k_values}`. Banks are calibrated separately for every scenario (no
  collapse over scenarios): for each `(scenario, K)` the width axis is partitioned into
  contiguous buckets maximizing the worst bucket success, and each bucket takes the bias with
  the best worst success over its widths. Single-panel figures are drawn for {design.name}.
- Decimated Kadane banks (`kadane_K1_decimate<f>`, f = {factors}): one bias on the stream and one
  on the stream decimated by `f` (block sums scaled by `1/sqrt(f)`), selected per scenario by the
  `K = 2` rule with the wide bucket read from the decimated-stream success table of the same
  trials.
- Guide curves of the calibration figure: the two served-width crossings of the manuscript's
  served-range equation for {design.name}, on the analytic noise floor
  `c(b) = ln(2 b^2 N) / (2 b)` (`kadane_core.noise_floor`, `N = {N_SAMPLES}`),
  evaluated on the candidate-bias grid, and the dilution edge `b = u_*/sqrt(w)` with
  `u_* = {u_typical:.2f}`, the extension at its expected size (the full law, not in the paper, puts
  the {DILUTION_LEVEL:g}-failure level at `{u_star:.2f}`). They are the Appendix B estimates, analytic
  throughout, not fits to the strip.
""",
        encoding="utf-8",
    )
