# Timing summary (optimized kernels)

- Hardware: `Linux-5.14.0-570.18.1.el9_6.x86_64-x86_64-with-glibc2.34 x86_64` (AMD EPYC 9654 96-Core Processor), pinned to cpu 105
- Python 3.14.2, numba 0.67.0; repo commit `ca846b9`; run 2026-09-28T18:43:20Z
- Load average 220.2 at the start, 241.8 at the end; the pinned core's threads idle 1.000 / 0.050
- Rule: 10 interleaved repeats per cell (median of repeated calls each); a cell is kept if the middle four agree within 10 per cent, and its value is their mean; failing cells re-measured up to twice.
- Cells not kept after the last attempt: 8: dense128 circular float32 interleaved N=16384, dense128 linear float32 interleaved N=16384, dense128 circular float32 interleaved N=65536, decimated_power2 linear float32 interleaved N=65536, K1 circular float32 interleaved N=65536, interleave - float32 row->interleaved N=65536, K1_decimate4 circular float32 interleaved N=262144, decimated_power2 linear float32 interleaved N=1048576
- Reference (x_batched_K1): the float32 interleaved Kadane pass, linear, at the same N.

## N = 2**18, ns per stream-sample (x batched K = 1)

| family | method | boundary | precision | layout | passes | ns | x K1 | speed-up vs dense | spread |
|---|---|---|---|---|---|---|---|---|---|
| boxcar | power2 | circular | float32 | interleaved | 8 | 1.065 | 6.05 | 13.3 | 0.066 |
| boxcar | consecutive32 | circular | float32 | interleaved | 32 | 6.464 | 36.7 | 2.2 | 0.076 |
| boxcar | dense128 | circular | float32 | interleaved | 128 | 14.2 | 80.7 | 1 | 0.005 |
| boxcar | power2 | circular | float32 | row | 8 | 16.62 | 94.5 | 0.854 | 0.020 |
| boxcar | consecutive32 | circular | float32 | row | 32 | 43.1 | 245 | 0.33 | 0.007 |
| boxcar | dense128 | circular | float32 | row | 128 | 214.2 | 1.22e+03 | 0.0663 | 0.007 |
| boxcar | decimated_power2 | linear | float32 | interleaved | 2 | 0.2718 | 1.55 | 72.7 | 0.074 |
| boxcar | power2 | linear | float32 | interleaved | 8 | 1.409 | 8.01 | 14 | 0.057 |
| boxcar | consecutive32 | linear | float32 | interleaved | 32 | 4.576 | 26 | 4.32 | 0.087 |
| boxcar | dense128 | linear | float32 | interleaved | 128 | 19.76 | 112 | 1 | 0.063 |
| boxcar | decimated_power2 | linear | float32 | row | 2 | 3.382 | 19.2 | 5.84 | 0.016 |
| boxcar | power2 | linear | float32 | row | 8 | 13.71 | 77.9 | 1.44 | 0.011 |
| boxcar | consecutive32 | linear | float32 | row | 32 | 50.1 | 285 | 0.394 | 0.008 |
| boxcar | dense128 | linear | float32 | row | 128 | 194.6 | 1.11e+03 | 0.102 | 0.007 |
| kadane | K1 | circular | float32 | interleaved | 1 | 0.3686 | 2.1 | 38.5 | 0.035 |
| kadane | K1_decimate4 | circular | float32 | interleaved | 1.25 | 0.4706 | 2.68 | 30.2 | 0.126 (not kept) |
| kadane | K1_decimate3 | circular | float32 | interleaved | 1.3333 | 0.5305 | 3.02 | 26.8 | 0.021 |
| kadane | K1_decimate2 | circular | float32 | interleaved | 1.5 | 0.5893 | 3.35 | 24.1 | 0.025 |
| kadane | K2 | circular | float32 | interleaved | 2 | 0.7608 | 4.33 | 18.7 | 0.033 |
| kadane | K3 | circular | float32 | interleaved | 3 | 1.789 | 10.2 | 7.94 | 0.056 |
| kadane | K1 | circular | float64 | interleaved | 1 | 1.147 | 6.52 | 12.4 | 0.058 |
| kadane | K1_decimate4 | circular | float64 | interleaved | 1.25 | 0.8026 | 4.56 | 17.7 | 0.006 |
| kadane | K1_decimate3 | circular | float64 | interleaved | 1.3333 | 0.9487 | 5.39 | 15 | 0.038 |
| kadane | K1_decimate2 | circular | float64 | interleaved | 1.5 | 1.754 | 9.97 | 8.1 | 0.047 |
| kadane | K2 | circular | float64 | interleaved | 2 | 2.442 | 13.9 | 5.82 | 0.093 |
| kadane | K3 | circular | float64 | interleaved | 3 | 3.524 | 20 | 4.03 | 0.071 |
| kadane | K1 | circular | float64 | row | 1 | 3.982 | 22.6 | 3.57 | 0.011 |
| kadane | K1_decimate4 | circular | float64 | row | 1.25 | 4.937 | 28.1 | 2.88 | 0.024 |
| kadane | K1_decimate3 | circular | float64 | row | 1.3333 | 5.133 | 29.2 | 2.77 | 0.011 |
| kadane | K1_decimate2 | circular | float64 | row | 1.5 | 5.576 | 31.7 | 2.55 | 0.011 |
| kadane | K2 | circular | float64 | row | 2 | 7.96 | 45.3 | 1.78 | 0.005 |
| kadane | K3 | circular | float64 | row | 3 | 11.92 | 67.7 | 1.19 | 0.013 |
| kadane | K1 | linear | float32 | interleaved | 1 | 0.1759 | 1 | 112 | 0.047 |
| kadane | K1_decimate4 | linear | float32 | interleaved | 1.25 | 0.2723 | 1.55 | 72.6 | 0.007 |
| kadane | K1_decimate3 | linear | float32 | interleaved | 1.3333 | 0.2732 | 1.55 | 72.3 | 0.064 |
| kadane | K1_decimate2 | linear | float32 | interleaved | 1.5 | 0.2324 | 1.32 | 85 | 0.016 |
| kadane | K2 | linear | float32 | interleaved | 2 | 0.2505 | 1.42 | 78.9 | 0.030 |
| kadane | K3 | linear | float32 | interleaved | 3 | 0.4701 | 2.67 | 42 | 0.095 |
| kadane | K1 | linear | float64 | interleaved | 1 | 0.4033 | 2.29 | 49 | 0.021 |
| kadane | K1_decimate4 | linear | float64 | interleaved | 1.25 | 0.4953 | 2.82 | 39.9 | 0.006 |
| kadane | K1_decimate3 | linear | float64 | interleaved | 1.3333 | 0.9518 | 5.41 | 20.8 | 0.086 |
| kadane | K1_decimate2 | linear | float64 | interleaved | 1.5 | 0.6473 | 3.68 | 30.5 | 0.011 |
| kadane | K2 | linear | float64 | interleaved | 2 | 1.228 | 6.98 | 16.1 | 0.068 |
| kadane | K3 | linear | float64 | interleaved | 3 | 1.089 | 6.19 | 18.1 | 0.004 |
| kadane | K1 | linear | float64 | row | 1 | 3.365 | 19.1 | 5.87 | 0.011 |
| kadane | K1_decimate4 | linear | float64 | row | 1.25 | 3.33 | 18.9 | 5.93 | 0.012 |
| kadane | K1_decimate3 | linear | float64 | row | 1.3333 | 3.339 | 19 | 5.92 | 0.010 |
| kadane | K1_decimate2 | linear | float64 | row | 1.5 | 3.411 | 19.4 | 5.79 | 0.015 |
| kadane | K2 | linear | float64 | row | 2 | 6.701 | 38.1 | 2.95 | 0.005 |
| kadane | K3 | linear | float64 | row | 3 | 10.03 | 57 | 1.97 | 0.010 |
| layout | interleave | - | float32 | row->interleaved | 0 | 3.274 | 18.6 | 6.03 | 0.032 |

## N = 2**20, ns per stream-sample (x batched K = 1)

| family | method | boundary | precision | layout | passes | ns | x K1 | speed-up vs dense | spread |
|---|---|---|---|---|---|---|---|---|---|
| boxcar | power2 | circular | float32 | interleaved | 8 | 1.098 | 6.52 | 12.9 | 0.039 |
| boxcar | consecutive32 | circular | float32 | interleaved | 32 | 3.474 | 20.6 | 4.09 | 0.013 |
| boxcar | dense128 | circular | float32 | interleaved | 128 | 14.2 | 84.4 | 1 | 0.004 |
| boxcar | decimated_power2 | linear | float32 | interleaved | 2 | 0.291 | 1.73 | 48.8 | 0.133 (not kept) |
| boxcar | power2 | linear | float32 | interleaved | 8 | 1.077 | 6.4 | 13.2 | 0.059 |
| boxcar | consecutive32 | linear | float32 | interleaved | 32 | 3.279 | 19.5 | 4.33 | 0.071 |
| boxcar | dense128 | linear | float32 | interleaved | 128 | 14.21 | 84.4 | 1 | 0.003 |
| kadane | K1 | circular | float32 | interleaved | 1 | 0.3604 | 2.14 | 39.4 | 0.046 |
| kadane | K1_decimate4 | circular | float32 | interleaved | 1.25 | 0.4707 | 2.8 | 30.2 | 0.009 |
| kadane | K1_decimate3 | circular | float32 | interleaved | 1.3333 | 0.6072 | 3.61 | 23.4 | 0.070 |
| kadane | K1_decimate2 | circular | float32 | interleaved | 1.5 | 0.5747 | 3.41 | 24.7 | 0.019 |
| kadane | K2 | circular | float32 | interleaved | 2 | 0.6154 | 3.66 | 23.1 | 0.042 |
| kadane | K3 | circular | float32 | interleaved | 3 | 0.8978 | 5.33 | 15.8 | 0.037 |
| kadane | K1 | circular | float64 | interleaved | 1 | 0.6507 | 3.87 | 21.8 | 0.040 |
| kadane | K1_decimate4 | circular | float64 | interleaved | 1.25 | 0.8067 | 4.79 | 17.6 | 0.018 |
| kadane | K1_decimate3 | circular | float64 | interleaved | 1.3333 | 0.9282 | 5.51 | 15.3 | 0.005 |
| kadane | K1_decimate2 | circular | float64 | interleaved | 1.5 | 1.83 | 10.9 | 7.76 | 0.058 |
| kadane | K2 | circular | float64 | interleaved | 2 | 1.278 | 7.59 | 11.1 | 0.029 |
| kadane | K3 | circular | float64 | interleaved | 3 | 1.874 | 11.1 | 7.58 | 0.014 |
| kadane | K1 | linear | float32 | interleaved | 1 | 0.1683 | 1 | 84.4 | 0.009 |
| kadane | K1_decimate4 | linear | float32 | interleaved | 1.25 | 0.1917 | 1.14 | 74.1 | 0.020 |
| kadane | K1_decimate3 | linear | float32 | interleaved | 1.3333 | 0.1933 | 1.15 | 73.5 | 0.023 |
| kadane | K1_decimate2 | linear | float32 | interleaved | 1.5 | 0.1895 | 1.13 | 75 | 0.053 |
| kadane | K2 | linear | float32 | interleaved | 2 | 0.2896 | 1.72 | 49.1 | 0.031 |
| kadane | K3 | linear | float32 | interleaved | 3 | 0.3661 | 2.17 | 38.8 | 0.017 |
| kadane | K1 | linear | float64 | interleaved | 1 | 0.6247 | 3.71 | 22.7 | 0.066 |
| kadane | K1_decimate4 | linear | float64 | interleaved | 1.25 | 0.8805 | 5.23 | 16.1 | 0.098 |
| kadane | K1_decimate3 | linear | float64 | interleaved | 1.3333 | 0.5957 | 3.54 | 23.9 | 0.015 |
| kadane | K1_decimate2 | linear | float64 | interleaved | 1.5 | 0.6532 | 3.88 | 21.8 | 0.019 |
| kadane | K2 | linear | float64 | interleaved | 2 | 0.7356 | 4.37 | 19.3 | 0.006 |
| kadane | K3 | linear | float64 | interleaved | 3 | 1.088 | 6.46 | 13.1 | 0.005 |
| layout | interleave | - | float32 | row->interleaved | 0 | 3.204 | 19 | 4.43 | 0.011 |
