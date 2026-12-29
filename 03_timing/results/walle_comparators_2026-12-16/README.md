# Wall-E comparator benchmark run, 2026-12-16

- **Machine:** Wall-E, dual-socket AMD EPYC 9654 (`znver4` AVX-512, 32 MiB L3/CCD, `performance` governor).
- **Toolchain:** `rustc 1.99.1` (`-C target-cpu=native`), Python 3.14.8, NumPy 2.4.6, Numba 0.68.0 (`run_info.txt`).
- **Sweep (`comparator_linear_fit_sweep.csv`):** 13 Rust kernels × 17 lengths (`N = 4096..1048576`) × 15 shuffled passes (`S = 64` interleaved `float32`, pinned to idle cpu 12 / sibling 204).
- **Fits (`linear_fit_table_4096-98304_196608-1048576.csv`):** L3 (`4096..98304`, used in Fig. G1) and DRAM (`196608..1048576`) weighted linear fits.
- **Out-of-LLC (`comparator_rotating_llc.csv`):** 96 MiB rotating ring (`N = 4096, 8192, 16384`, >2× CCD L3), confirming Pareto ordering persists out of cache.
- **Reproducibility:** L3 slopes for `K1`, `K2`, and `K1_decimate4` match the earlier 2026-10-20 run of the same kernels within `0.2%`.
