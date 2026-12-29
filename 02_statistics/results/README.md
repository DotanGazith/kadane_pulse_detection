# 02_statistics — results

Statistical-performance outputs of the rectangular-box Kadane surrogate calibration; the exact
configuration of the last run is in `run_summary.md`, the pipeline is `../src/make_figures.py`
(`make figures` runs it). The CSVs it writes are tracked, so the calibration tables can be read
without running it; the PDFs are gitignored.

Calibration (seed 42; 4096-bin linear streams, widths 1..128, one scenario — FRB: injected SNR 10, success
`snr_kadane >= 8` — 64 biases from 0.13 to 10, 256 trials per cell; a draw is kept only if the dense reference is at most `snr_inj + 0.2`,
see `acceptance_fraction`). Every CSV carries a `scenario` column next to `snr_inj`:

- `rectangular_calibration_success.csv` — full `(width, snr, bias)` single-bias success table
  with the mean/median reference and Kadane SNR per cell
- `bias_bucket_selection.csv` — contiguous width buckets and selected bias per scenario and
  K=1..8 (banks are calibrated per scenario; no collapse over scenarios)
- `bias_count_success.csv` — whole-bank overall / median-cell / worst-cell recovery vs K for every
  (calibration scenario, evaluation scenario) pair; `matched = 1` rows are own-scenario
- `fig1_calibration.pdf` — success map for FRB (eta = 10) with its K=2 bank (the manuscript's calibration figure)

Experiments on fresh injections (own seeds; rectangular boxes only):

- `width_bank_recovery.csv`, `width_bank_recovery_summary.csv`, `fig_width_bank_recovery.pdf`
  (seed 4242) — paired comparison of the dense boxcar reference, the power-of-two bank
  (8 widths), the consecutive bank (32 widths), the decimated power-of-two search
  (`boxcar_power2_decimate_max128`, `bank_kind = decimate`: the same 8 widths, each tested only at
  the starts of its own grid because the stream is halved between widths; it visits
  N + N/2 + ... < 2N samples, so `n_passes = 2`), the matched Kadane banks K=1..4 (in each
  scenario the bank calibrated for it) and the matched decimated Kadane banks
  (`kadane_K1_decimate<f>`, f = 2, 3, 4, `bank_kind = kadane_decimate`: one bias on the stream and
  one on the stream decimated by f, in one loop, so `n_passes = 1 + 1/f`), and last the
  riptide-style geometric boxcar bank `boxcar_geometric1p5_max128`
  (widths `w -> max(floor(1.5 w), w + 1)` from 1: 1, 2, 3, 4, 6, ..., 94, 12 widths, `n_passes = 12`);
  the figure is drawn from `comparators/recovery_per_width.csv` (below), on the same trials
- `decimated_bank_selection.csv` — the two buckets of each decimated Kadane bank per scenario and
  factor (`stream` = narrow widths, `decimated` = wide widths), with its whole-bank recovery on the
  calibration trials
- `excursion_probability.csv` (seed 4244) — probability that a drift `-b` random walk ever has a
  positive partial sum, for the biases of the K<=2 banks (the window-extension mechanism)

- `precision_check.csv` (seed 4246, 64 trials per (width, scenario) cell) — the float32-accumulation
  Kadane kernels (`kadane_core.simd.*_f32`, used for the run-time headline) against the exact float64
  ones on the same trials, per matched bank (K=1..3, decimated f=2, 3, 4) and scenario: identical-window
  fraction, float32 − float64 SNR differences, McNemar counts of the success rule and exact p,
  change in recovery and mean ratio, and `adopt` (p > 0.01, |Δ recovery| < 1e-3, |Δ mean ratio| < 1e-3)

Run separately from `make figures` (their outputs are tracked):

- `comparators/` — `../src/statistics_comparators.py` (needs the Rust library, `make rust`): the
  literature boxcar comparators of `kadane_core.banks.COMPARATORS` and the paper's Kadane banks on
  the trials of the width-bank comparison (`recovery_summary.csv`, `recovery_per_width.csv`), and
  `../src/statistics_sensitivity_comparators.py`: the detection sensitivity at the threshold
  (`sensitivity_summary.csv`, `noise_p99_thresholds.csv`, `calibrated_eta8_banks.json`,
  `sensitivity_run_info.txt`).
- `gate_flag_rate/` — `../src/statistics_gate_flag_rate.py`: the fraction of noise samples the
  Kadane gate flags (see its README).
- `rust_recovery/` (gitignored) — `../src/statistics_rust.py`: the Rust kernels against the Numba
  kernels on the trials of the width-bank comparison.
