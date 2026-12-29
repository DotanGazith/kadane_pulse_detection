# Wall-E run of the capped threshold scan in float32, 2026-12-14

The threshold test of the paper's Appendix F (Algorithm F1 on blocks of W_max samples, plus the backward table of the
previous block), timed in single precision at W_max = 128 and 1024 beside its float64 port, the dense bank of widths
1..128 and the paper's Rust Kadane banks.

**Run setup**
- **Driver:** `03_timing/src/benchmark_rust.py --rust-only --threshold`, with the protocol of
  `benchmark_linear_fit.py` (`run_threshold_f32.sh`).
- **Source:** the float32 scan `kadane_rs/src/exact_f32.rs`, its entry point `kr_threshold_scan_f32` and the wrapper
  `kadane_core.rust.threshold_scan_capped_interleaved_f32`.
- **Machine:** Wall-E, AMD EPYC 9654, pinned to cpu 1 (sibling 193 idle, 1.000 at start and end); load 2.3 to 3.6
  during the run (15:00 to 15:20).
- **Toolchain:** rustc 1.100.1 with `-C target-cpu=native` (AVX-512), Python 3.14.10, NumPy 2.3.5.
- **Checks on the machine:** `tests/test_exact_rust.py` and `tests/test_rust.py` passed (1967).

**Measurement:** 64-stream float32 blocks, N = 2^12...2^20, 15 shuffled passes, threshold 8.

## The float32 kernel

The algorithm and the stream layout of `exact.rs` (streams in lockstep, each stack's top entry in registers, masked
gathers on pops and masked scatters on pushes), with 16 float32 lanes per AVX-512 vector instead of 8 float64 lanes,
four groups of 16 per loop. The arithmetic: float32
running sums, starts and ends as float32 whole numbers (exact below 2^24; the entry point refuses longer streams),
1 / eta multiplied in, correctly rounded square roots.
The window found is re-scored in float64 from the samples.

**Agreement with float64** (`f32_agreement_cpu.py`, output in `f32_agreement_cpu.log`):
- 65 536 streams at each of W = 128 and 1024, each with a box of width 1..W at SNR 6 to 10:
  0 decisions and 0 windows differ (36 148 and 37 641 detections);
- the timed noise blocks at N = 98 304 and 1 048 576: no detection in either precision.

## Result

Slopes in ns per stream-sample (± fit standard error):

| Search | N = 4096..98304 | N = 196608..1048576 |
|---|---|---|
| Threshold scan, W = 128, float32 | 18.25 ± 0.09 | 18.23 ± 0.15 |
| Threshold scan, W = 1024, float32 | 18.37 ± 0.11 | 18.31 ± 0.23 |
| Threshold scan, W = 128, float64 | 27.41 ± 0.19 | 27.41 ± 0.31 |
| Threshold scan, W = 1024, float64 | 27.57 ± 0.18 | 27.50 ± 0.25 |
| Dense bank 1..128 | 9.455 ± 0.045 | 9.39 ± 0.08 |
| Kadane K = 1 | 0.103 ± 0.001 | 0.167 ± 0.004 |
| Kadane K = 1+1^(4) | 0.145 ± 0.003 | 0.167 ± 0.002 |

- **float32 is 1.5 times faster than float64**, with twice the lanes per vector. The kernel was not profiled; the
  pops' dependent gathers, which the lane count does not shorten, are the likely limit. The cost does not grow with
  W_max in either precision.
- **The banks reproduce Table 2** (K = 1 0.101, 1+1^(4) 0.143, dense 9.45) within 2 per cent.

## Files
- `rust_linear_fit_sweep.csv`, `run_threshold_f32.log`, `run_threshold_f32.sh`: raw record and the script that made it.
- `linear_fit_table_4096-98304_196608-1048576.csv`: from `plot_linear_fit.py --range 4096:98304 --range
  196608:1048576` (the figure is not tracked).
- `f32_agreement_cpu.py`, `f32_agreement_cpu.log`: the agreement check.
