# kadane_cuda — the searches on the GPU (NVIDIA L40S)

CUDA C++ ports of the linear stream-interleaved searches and the Kadane bound gate, one thread per
stream. **Work in progress, and not used in the paper**, whose run times are the CPU kernels' (`kadane_rs/`).

Each kernel returns, per stream, what its CPU kernel returns: the same window and the same
statistic, bit for bit. It runs the same float32 recurrences in the same order (`-fmad=false`,
round-to-nearest intrinsics) with the same float64 re-scoring. `tests/test_cuda.py` checks this
against the Numba kernels and the gate oracle (skipped when the library is not built).

## Files

- **`kernels.cuh`** — the device code:
  - `for_rows`: a row loop that keeps 16 rows of loads in flight. The row stride is a compile-time
    template parameter (`SC`) for S = 16384 / 65536, so loads sit at constant offsets.
  - Kadane bank with in-loop window indices, and decimated Kadane.
  - Prefix boxcar bank: `prefix_width_kernel`, one thread per (stream, width). Q lags P by w rows,
    adding the same samples in the same order, so `P − Q` is bit-exact.
  - Dense bank (consecutive widths, as 1..W): `prefix_run_kernel`, 32 consecutive widths per thread.
    One prefix chain and one chain lagging by the group's first width serve the whole group: the window of width
    w0 + g at row t is P minus the lagged chain's value g rows back, and those values sit in registers. The kernel
    runs two passes. The first keeps per width only the maximum, one max instruction per row, and the block of rows
    where it was first reached. The second runs the chains again and takes the first row in that block. Without the
    second pass, a compare and two selects per width and row saturate the L40S's ALU pipe.
    `KC_PREFIX_RUN` (8, 16, 32; 0 for one thread per width) and `KC_PREFIX_TWO_PASS=0` select the variants.
  - Decimated power-of-two scan: a binary counter of pair sums.
  - Gate:
    - **pass:** flagged ends go into per-stream linked lists;
    - **rescan:** one thread per end;
    - **select:** earliest end on a tie;
    - a one-kernel fallback when the list overflows.
  - Read kernels: one per-stream read and one bulk float4 read.
- **`launch.cuh`** — launchers on device blocks, with stride dispatch.
- **`api.cu`** — C ABI for `kadane_core/cuda.py` (ctypes).
- **`bench.cu`** — timing binary: device-resident noise block, 64 back-to-back launches per cell
  between CUDA events, median and minimum, CSV in the `plot_linear_fit.py` schema. Run as
  `build/bench --only <method> --n ... --repeats ...`.
- **`Makefile`** — `make` (nvcc 13.0, `sm_89`).

## Provisional numbers

S = 16 384 streams. Units are ps per stream-sample (minimum of 64 launches).

**Contended GPU.** Other jobs kept the L40S at 35–98% throughout. These are single-N values, not fits.

| Kernel | N = 1024 (64 MB, L2) | N = 4096 (256 MB, DRAM) |
|---|---|---|
| read, bulk float4 | 0.91 | 5.52 |
| read, per-stream threads | 1.04 | 5.34 |
| Kadane K = 1 | 1.22 | 5.46 |
| Kadane K = 2 | 1.46 | 5.55 |
| Decimated Kadane f = 4 | 1.95 | 5.55 |
| Decimated power-of-two scan | 1.40 | 5.46 |
| Power-of-two boxcar | 4.82 | 6.04 |
| Geometric boxcar (1.5) | 6.77 | 8.07 |
| Gate | 3.48 | 6.01 |

**Per call vs per sample.** The gate's 3.5 ps at N = 1024 is mostly fixed per-call cost:

| Gate kernel (Nsight, N = 1024) | µs per call |
|---|---|
| pass | about 20 (L2-hot), comparable to K = 1 |
| rescan | 19 |
| select | 13 |

The rescan is float64 bound: the L40S runs float64 at 1/64 of the float32 rate. These per-call
terms land in the intercept of a T(N) fit, not the slope.

**What made the difference.** For the Kadane family the bulk of the gain came from making the row
stride a compile-time constant: it cut K = 1 from 1.77 to 1.22 ps. The boxcar was rebuilt as one
thread per (stream, width), 24 → 4.8 ps.

## Open

1. **Timing on an idle GPU.** Not done yet. This needs a linear fit T(N) in the L2 regime (N ≤ 1024
   at S = 16384), and the L2 persisting window set by the other tenant (18.9 MB) checked.
2. **Gate per-call overhead.** Cut it with exact integer rescans (no float64).
3. **int8/int16 data.** 4× / 2× fewer bytes. The kernels (GPU and CPU), their exact integer oracles and
   the recovery cost of quantizing are still to do.
