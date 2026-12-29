# Baseline boxcar definitions

This context artifact defines the baseline search conventions consumed by the
statistics, timing, and publication areas.

- Boxcar SNR is `sum / sqrt(width)`.
- `single_pulse_snr_prefix` is the linear prefix-sum baseline.
- `boxcar_snr_prefix`, `boxcar_snr_naive`, and `boxcar_snr_brute` are circular
  references and preserve wrapped-window semantics.
- Prefix-sum boxcar search costs `O(N_bins * N_widths)` after prefix construction.
- `single_pulse_snr_decimate` is the decimating power-of-two baseline: width 1 is scored
  on the stream, the stream is then halved by summing adjacent pairs and scored as width 2,
  and so on. Each width is tested only at the starts of its own grid, the work is
  `N + N/2 + ... < 2N` samples for any number of widths, and every window it scores belongs
  to the power-of-two prefix bank, so it never exceeds that bank. Linear only: on a
  power-of-two stream length no aligned window straddles the wrap.
- `generate_geometric_width_trials` is the geometric bank of riptide (ratio 1.5):
  `w_0 = 1`, `w_{k+1} = max(floor(1.5 w_k), w_k + 1)`, up to the maximum width, so up to 128 it
  is 1, 2, 3, 4, 6, 9, 13, 19, 28, 42, 63, 94 (12 widths; 1..28, 9 widths, up to 32). Its
  noise-free width-mismatch efficiency `min(w, w')/sqrt(w w')` over widths 1..128 is 0.946 on
  average, at worst 0.905 inside the grid (W = 77) and 0.857 at W = 128, because the bank stops
  at 94 (power-of-two: 0.921 on average, 0.843 at worst, W = 91). Every window it scores belongs
  to the dense bank, so it never exceeds the dense reference.
- Biased Kadane is evaluated only as a surrogate in the downstream areas; every
  candidate is re-scored with true `sum / sqrt(width)`, so surrogate error is
  under-recovery relative to the boxcar optimum.

The agreement of the three circular boxcar references is asserted in
`tests/test_core.py`; `01_context/src/make_figures.py` writes the width-bank table
`baseline_definitions.csv`.
