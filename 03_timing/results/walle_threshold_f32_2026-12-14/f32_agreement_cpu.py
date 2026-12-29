"""Agreement of the float32 CPU threshold scan (kadane_rs/src/exact_f32.rs) with the float64 one (exact.rs).

1. The GPU check's streams (../walle_cuda_f32_2026-12-06/f32_agreement.py): 4 blocks of 16384 streams x 4096
   samples per W = 128, 1024, each stream noise plus a box of width uniform in 1..W at an SNR uniform in [6, 10].
2. The timed blocks: noise only, 64 streams, at the longest lengths of the timing grid, where float32 running sums
   are largest; counts of detections and decisions that differ.
"""
import numpy as np

from kadane_core import rust

ETA = 8.0
for W in (128, 1024):
    dec = win = n_tot = n_det = 0
    margins = []
    for seed in range(4):
        rng = np.random.default_rng(1000 + seed)
        s, n = 16384, 4096
        x = rng.standard_normal((n, s)).astype(np.float32)
        w = rng.integers(1, W + 1, size=s)
        st = rng.integers(0, n - w + 1)
        amp = rng.uniform(6.0, 10.0, size=s) / np.sqrt(w)
        for lane in range(s):
            x[st[lane]:st[lane] + w[lane], lane] += np.float32(amp[lane])
        a = rust.threshold_scan_capped_interleaved(x, ETA, W)
        b = rust.threshold_scan_capped_interleaved_f32(x, ETA, W)
        d = (a[1] > 0) != (b[1] > 0)
        dec += int(d.sum())
        both = (a[1] > 0) & (b[1] > 0)
        n_det += int((a[1] > 0).sum())
        win += int((both & ((a[1] != b[1]) | (a[2] != b[2]))).sum())
        if d.any():
            dense = rust.single_pulse_snr_prefix_interleaved(x, np.arange(1, W + 1, dtype=np.int64))[0]
            margins.extend((dense[d].astype(np.float64) - ETA).tolist())
        n_tot += s
    print(f"boxes W={W}: {n_tot} streams, {n_det} detected in float64; decisions differ {dec}, "
          f"windows differ {win} (both detected); dense max - eta where decisions differ: "
          f"{np.round(margins, 7).tolist()[:10]}", flush=True)

for n in (98304, 1048576):
    x = np.random.default_rng(20260930).standard_normal((n, 64)).astype(np.float32)
    for W in (128, 1024):
        a = rust.threshold_scan_capped_interleaved(x, ETA, W)
        b = rust.threshold_scan_capped_interleaved_f32(x, ETA, W)
        print(f"noise N={n} W={W}: detections float64 {int((a[1] > 0).sum())}, float32 {int((b[1] > 0).sum())}, "
              f"decisions differ {int(((a[1] > 0) != (b[1] > 0)).sum())}, windows differ "
              f"{int(((a[1] != b[1]) | (a[2] != b[2])).sum())}", flush=True)
