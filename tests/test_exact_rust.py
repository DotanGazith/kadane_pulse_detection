"""The Rust port of the capped threshold test (``kadane_rs/src/exact.rs``) against the Numba kernel.

Both the lockstep scalar code and the AVX-512 code (on a machine that has it) must return what
``kadane_core.capped.threshold_scan_capped_interleaved`` returns, bit for bit: noise with boxes, strong boxes, small integers (exact ties), stream counts that
are not a multiple of the vector groups, and caps beyond the stream.
"""

from __future__ import annotations

import numpy as np
import pytest

import kadane_core as kc
from kadane_core import rust

pytestmark = pytest.mark.skipif(not rust.available(), reason="kadane_rs is not built (make rust)")


def block(seed: int, n: int, s: int, max_width: int, kind: str) -> np.ndarray:
    rng = np.random.default_rng(seed)
    if kind == "integer":
        return rng.integers(-2, 3, size=(n, s)).astype(np.float32)
    x = rng.standard_normal((n, s)).astype(np.float32)
    amp = (2.0, 12.0) if kind == "box" else (8.0, 30.0)
    for lane in range(0, s, 2):
        w = int(rng.integers(1, min(max_width, n) + 1))
        start = int(rng.integers(0, n - w + 1))
        x[start : start + w, lane] += np.float32(rng.uniform(*amp) / np.sqrt(w))
    return x


CASES = [
    (n, s, w, kind)
    for (n, s) in ((4096, 64), (1000, 37), (300, 16), (5, 9), (1, 8))
    for w in (1, 2, 7, 128, 1024)
    for kind in ("box", "strong", "integer")
]


@pytest.mark.parametrize("n, s, max_width, kind", CASES)
@pytest.mark.parametrize("eta", [3.0, 8.0])
def test_threshold_scan(n, s, max_width, kind, eta):
    x = block(n + s + max_width, n, s, max_width, kind)
    want = kc.threshold_scan_capped_interleaved(x, eta, max_width)
    got = rust.threshold_scan_capped_interleaved(x, eta, max_width)
    for name, a, b in zip(("snr", "width", "start"), got, want):
        np.testing.assert_array_equal(a, b, err_msg=name)


# float32 (kadane_rs/src/exact_f32.rs): not bit-identical, a decision may differ only within float32 rounding
F32_CASES = [(4096, 64, 128, "box"), (4096, 64, 1024, "box"), (2000, 300, 128, "strong"), (1000, 37, 7, "box"),
             (3000, 200, 64, "integer"), (300, 16, 2, "box"), (5, 9, 128, "box"), (1, 8, 1, "strong")]


@pytest.mark.parametrize("n, s, max_width, kind", F32_CASES)
@pytest.mark.parametrize("eta", [3.0, 6.0, 8.0])
def test_threshold_scan_f32(n, s, max_width, kind, eta):
    x = block(13 * n + s + max_width, n, s, max_width, kind)
    want = rust.threshold_scan_capped_interleaved(x, eta, max_width)
    got = rust.threshold_scan_capped_interleaved_f32(x, eta, max_width)
    found_w, found_g = want[1] > 0, got[1] > 0
    differ = found_w != found_g
    # a different decision only where the dense maximum is eta to float32 rounding
    widths = np.arange(1, min(max_width, n) + 1, dtype=np.int64)
    dense = rust.single_pulse_snr_prefix_interleaved(x, widths)[0].astype(np.float64)
    assert np.all(np.abs(dense[differ] - eta) <= 1e-4 * eta), np.flatnonzero(differ)
    both = found_w & found_g
    assert np.mean((want[1] == got[1])[both] & (want[2] == got[2])[both]) >= 0.99 if both.any() else True
    # every window found passes the test to float32 rounding, within the cap
    assert np.all(got[0][found_g].astype(np.float64) > eta * (1 - 1e-5))
    assert np.all(got[1] <= max_width)
