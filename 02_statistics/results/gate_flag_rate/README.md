# 02_statistics/results/gate_flag_rate

Written by `../../src/statistics_gate_flag_rate.py` (2026-12-08, both cuts since 2026-12-22; not part of `make figures`; about 1 s on an
M-series laptop once the gate is compiled): `cd 02_statistics/src && ../../.venv/bin/python
statistics_gate_flag_rate.py`.

## What is measured

The fraction of noise samples that the single Kadane gate flags: the float32 value-only Kadane pass of
`kadane_core.core.kadane_gate_snr` at the threshold T = 8 over the widths 1..128, at the bias `gate_bias(8, 128)` =
8 / (1 + sqrt 128) = 0.649682, at two cuts on the running sum:

- **the stated cut** M_cut = min over w of (8 sqrt(w) - b w) = 8 sqrt(128) / (1 + sqrt 128) = 7.35032, the cut of the
  manuscript's Section 2.7 (equation `eq:gate_cut_value`);
- **the kernel's cut** `gate_cut` = M_cut less the rounding allowance 0.05, = 7.30032, at which the kernel flags.

Both counts come from the same float32 running sum (`_count_flags` in the script); the count at the kernel's cut
equals `kadane_gate_snr`'s own on every stream (the script checks it). The streams are unit Gaussian noise in
float32: 8 batches (seeds 1000..1007) of 1024 streams of 16384 samples each, 134 217 728 samples in all. The gate's
cost on noise is set by this fraction, since only the flagged samples are scored exactly.

The run also prints two estimates from the stationary law of the running sum (a drift -b walk reflected at 0):
the diffusion estimate exp(-2 b cut), and the same with the cut raised by rho = -zeta(1/2) / sqrt(2 pi) = 0.5826,
Siegmund's correction for the overshoot of Gaussian steps.

## Files

- `gate_flag_rate.csv` (the script writes it): one row per batch and cut (`cut_name` stated or
  kernel), with its seed, the bias and cut, and the number and fraction of samples flagged.

## Result (2026-12-22)

| seed | flagged, stated cut 7.35032 | flagged, kernel cut 7.30032 |
|---|---|---|
| 1000 | 555 | 595 |
| 1001 | 567 | 599 |
| 1002 | 512 | 547 |
| 1003 | 587 | 639 |
| 1004 | 562 | 613 |
| 1005 | 560 | 607 |
| 1006 | 586 | 636 |
| 1007 | 649 | 685 |

Each batch has 16 777 216 samples.

- **At the stated cut the gate flags 3.41e-5 of the noise samples** (3.411e-5, standard error 0.082e-5 over the
  8 batches). This is the "3.4e-5 we measured" of the manuscript's Section 2.7.
- **The diffusion estimate exp(-2 b M_cut) = 7.1e-5 is 2.09 times the measured rate** (the manuscript's "7.1e-5,
  about twice"). Its exponent is exact for Gaussian steps: 2b solves E[exp(theta (x - b))] = 1. Its prefactor is
  not, because the discrete steps overshoot the level. With the cut raised by the overshoot correction 0.5826 the
  estimate is 3.34e-5, 0.9 standard errors below the measurement.
- At the kernel's cut the rate is 3.67e-5 (3.666e-5, standard error 0.085e-5; estimate 7.59e-5, 2.07 times;
  corrected 3.56e-5). These counts are those of the first run (2026-12-08), which measured this cut only and whose
  3.7e-5 an earlier draft quoted.
