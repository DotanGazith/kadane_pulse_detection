# kadane_rs — Rust kernels and the Kadane bound gate

Rust ports of the stream-interleaved float32 search kernels of `kadane_core.simd`, plus the
**Kadane bound gate** (`kadane_core.core.kadane_gate_snr`). Built as a C-ABI library that
`kadane_core.rust` calls through ctypes. The manuscript's run times are those of these kernels.

## The kernels

All are linear, on a block of `N` rows × `S` streams (`block[t, s]`). Each returns per stream
(snr, width, start), the same as its Numba kernel.

| `kadane_core.rust` | Numba kernel | What |
|---|---|---|
| `kadane_bias_snr_interleaved_f32` | `simd.kadane_bias_snr_interleaved_f32` | Kadane bank (K = 1, 2, …) |
| `kadane_bias_snr_decimate_interleaved_f32` | `simd.kadane_bias_snr_decimate_interleaved_f32` | K = 1 on the stream + K = 1 on the stream decimated by f |
| `single_pulse_snr_prefix_interleaved` | `simd.single_pulse_snr_prefix_interleaved` | boxcar width bank on float32 prefix sums |
| `single_pulse_snr_decimate_interleaved` | `simd.single_pulse_snr_decimate_interleaved` | decimated power-of-two scan |
| `kadane_gate_interleaved_f32` | `core.kadane_gate_snr` (scalar oracle) | the bound gate; also returns flagged ends per stream |
| `threshold_scan_capped_interleaved`, `..._f32` | `capped.threshold_scan_capped_interleaved` | the exact threshold test of the manuscript's appendix, float64 and float32 (`tests/test_exact_rust.py`) |
| `single_pulse_snr_decimate_halfshift_interleaved`, `single_pulse_snr_decimated_multitap_interleaved` | `core.single_pulse_snr_decimate_halfshift`, `core.single_pulse_snr_decimated_multitap` | the literature boxcar comparators (`kadane_core.banks`, `tests/test_rust_comparators.py`) |

`tests/test_rust.py` checks the agreement stream by stream: the same window, and the same statistic
bit for bit. The cases cover:
- lengths across every chunk, tile and segment boundary;
- lane counts that are not multiples of 16;
- tie-heavy integer data;
- streams whose best is negative.

On the 32 768 FRB trials of the paper's bank comparison, every port returns its Numba kernel's
window on every trial (`02_statistics/src/statistics_rust.py`).

## The bound gate

**The bound.** Take Kadane's running biased sum `c_i` after sample `i`, before the reset. For every
window W of width w ending at `i`, `S_W − b·w ≤ c_i`. So a window with `S_W/√w ≥ T` forces
`c_i ≥ cut = min_{w ≤ W} (T√w − b·w)`.

**The gate.** It makes one value-only Kadane pass, which costs the same four vector operations per
sample as K = 1. Only the ends where `c_i` reaches the cut get the exact dense scan over widths
1..W. That scan uses float64 sums added backwards and multiplied by `1/√w`.

**Losslessness.** Wherever the dense search reaches T, the gate reports the dense result, so
recovery equals the dense search's. The cut is lowered by a float32 allowance (`GATE_MARGIN` =
0.05σ).

**The bias** is `gate_bias(T, W) = T(√W − 1)/(W − 1)`. It maximises `b·cut`, and with it the noise
rejection, which falls as about `exp(−2b·cut)`.

**Survivors.** At T = 8, W = 128 this gives b = 0.650 and a cut of 7.30. The gate then fires on
about 4·10⁻⁵ of noise samples.

**Hot loop.** It keeps, per 64-row segment, the running sum at the segment start and the maximum
of `c`. A segment whose maximum reaches the cut is replayed per stream, and its flagged ends are
rescanned four at a time.

## What made them fast (EPYC 9654)

- **Integer maxima on the float bits (`V::imax`, `vpmaxsd`).** The Kadane step
  `c += x − b; best = max(c, best); c = max(c, 0)` was limited by the float max port: measured at
  about one zmm operation per cycle. The same maxima as signed-integer maxima on the bit patterns
  run on the integer pipes, which made the step 1.7× faster. The result is identical:
  - `max(c, 0)` is exact.
  - `max(c, best)` is exact from the first positive `c` on. Before that it can only hold a lower
    value, which changes neither the best's final value nor its window when that best is positive.
  - A stream whose best is not positive is recomputed exactly. The same applies to the boxcar
    maxima.
- **Prefix bank, rebuilt band by band.** Each band of 16 lanes keeps the prefix rows of a 256-start
  tile in a small linear buffer in L1. The next row is added inside the scan loop, so the additions
  hide behind the loads. Every width's maximum stays in a register.
- **The paper's two banks compiled in.** Power-of-two and geometric 1.5 (both to 128) are built in,
  so every load is at a constant offset. Tiles run outer and bands inner, so a tile's rows are still
  in cache for every band.
- **Same algorithms as the Numba kernels.** The Kadane kernels are a value-only scan with
  chunk-history replay, ported as is. The window recovery is batched: one sweep finds the chunk
  where each lane's best last rose, and four replays run interleaved.
- **What did not help:**
  - *Software prefetch* slowed every kernel; the hardware prefetchers follow the row order.
  - *256-bit vectors, or more lanes per band,* made no difference.
  - *Compile-time biases:* the bias is a loop-invariant register, so a
    constant saves nothing.
  - *A lossy (decimated) gate:* the gate's pass already runs at about 1.2× a plain read of the
    block, so at most about 1.15× was available.
- **Alignment.** 64-byte alignment of the block is worth 5–10%. Numba's and numpy's blocks are
  64-byte aligned.

## Timing (AMD EPYC 9654, 2026-10-20)

Linear-fit slopes over N = 4096–98 304 (L3-resident blocks). Units are ns per stream-sample; the
Numba column is the same run. The manuscript's table takes its Rust slopes from the later run in
`03_timing/results/walle_comparators_2026-12-16/`, which reproduces these within 0.2 per cent.

| Kernel | Numba | Rust | Rust speed-up |
|---|---|---|---|
| Kadane K = 1 | 0.121 | 0.101 | 1.20× |
| Kadane K = 2 | 0.243 | 0.171 | 1.42× |
| Decimated Kadane f = 4 | 0.196 | 0.143 | 1.37× |
| Power-of-two boxcar | 1.236 | 0.499 | 2.48× |
| Decimated power-of-two scan | 0.137 | 0.144 | 0.95× |
| Geometric boxcar (1.5) | 1.712 | 0.595 | 2.88× |
| **Kadane bound gate** | — | **0.103** | |

## Building

`make rust` runs `cargo build --release` in `kadane_rs/` with `-C target-cpu=native`, so build on the
machine that runs it. The output is `target/release/libkadane_rs.{so,dylib}`. `KADANE_RS_LIB` points
`kadane_core.rust` at another build.

`cargo run --release --example micro` times every kernel without Python.
