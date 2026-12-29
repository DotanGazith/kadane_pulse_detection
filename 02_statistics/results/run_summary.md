# Rectangular statistics regeneration summary

Configuration of the artifacts in this folder, written by `02_statistics/src/make_figures.py`
(the artifacts themselves are described in `README.md`):

- Stream: `4096` bins of unit white noise, linear (non-wrapping).
- Injected widths: every integer `1..128`. Scenarios (injected SNR eta, success
  tolerance delta): FRB: eta = `10`, delta = `2`.
- Injection: the box amplitude is set after the noise draw,
  `A = (snr_inj*sqrt(w) - sum(noise in box)) / w`, so the injected interval's boxcar SNR is
  exactly `snr_inj`; the dense reference over widths `1..128` therefore always
  reaches it and may exceed it on a neighbouring window.
- Acceptance rule: a draw is kept only if the dense reference is at most `snr_inj + 0.2`;
  rejected draws are redrawn from the same stream. Accepted fraction of the calibration
  draws: 70.4% overall (FRB 70.4%); lowest cell
  56.5% at width `118`, SNR `10`.
- Candidate biases: `64` log-spaced values from
  `0.132583` to `10`.
- Trials per `(width, scenario)` cell: `256` (seed `42`).
- Success rule: `snr_kadane >= eta - delta` of the trial's scenario.
- Bank sizes `K = 1, 2, 3, 4, 5, 6, 7, 8`. Banks are calibrated separately for every scenario (no
  collapse over scenarios): for each `(scenario, K)` the width axis is partitioned into
  contiguous buckets maximizing the worst bucket success, and each bucket takes the bias with
  the best worst success over its widths. Single-panel figures are drawn for FRB.
- Decimated Kadane banks (`kadane_K1_decimate<f>`, f = 2, 3, 4): one bias on the stream and one
  on the stream decimated by `f` (block sums scaled by `1/sqrt(f)`), selected per scenario by the
  `K = 2` rule with the wide bucket read from the decimated-stream success table of the same
  trials.
- Guide curves of the calibration figure: the two served-width crossings of the manuscript's
  served-range equation for FRB, on the analytic noise floor
  `c(b) = ln(2 b^2 N) / (2 b)` (`kadane_core.noise_floor`, `N = 4096`),
  evaluated on the candidate-bias grid, and the dilution edge `b = u_*/sqrt(w)` with
  `u_* = 0.85`, the extension at its expected size (the full law, not in the paper, puts
  the 0.9-failure level at `1.17`). They are the Appendix B estimates, analytic
  throughout, not fits to the strip.
