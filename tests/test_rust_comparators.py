"""Bit-exact verification of the Rust comparator kernels against the scalar Numba oracles.

Tests ``kr_decimate_halfshift_scan`` (SIGPROC ``seek``), ``kr_decimated_multitap_scan``
(IGRID ``IG(1)``, AstroAccelerate ``BoxDIT``, strided / coarse / non-dyadic schedules), and
the upgraded ``kr_prefix_bank`` (``geometric_1p5_cap128``, ``presto_downfact``, ``dense128``)
for exact ``(snr, width, start)`` equality across boundary lengths, non-multiple-of-16 lane
counts, normal + tie-heavy integer + all-negative streams, and invalid stage specs.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pytest

from kadane_core import interleave_streams, rust
from kadane_core.banks import COMPARATORS, run_comparator_rust, run_comparator_scalar
from kadane_core.core import (
    single_pulse_snr_decimate_halfshift,
    single_pulse_snr_decimated_multitap,
)

pytestmark = pytest.mark.skipif(not rust.available(), reason="kadane_rs is not built (make rust)")

LENGTHS = [0, 1, 2, 3, 7, 32, 63, 64, 65, 128, 129, 255, 256, 257, 300, 1000, 4096, 4097, 9000]
LANES = [1, 5, 16, 17, 64, 70]
COMPARATOR_KEYS = (
    "sigproc_seek",
    "igrid_ig1",
    "astroaccelerate_boxdit",
    "geometric_1p5_cap128",
    "presto_downfact",
    "dense128",
)


def _streams(seed: int, n_streams: int, n: int, *, mode: str = "normal") -> np.ndarray:
    """Row-major streams (S, N): normal Gaussian+box, tie-heavy integer, or all-negative."""
    rng = np.random.default_rng(seed)
    if n == 0:
        return np.empty((n_streams, 0), dtype=np.float32)
    if mode == "integer":
        return rng.integers(-2, 3, size=(n_streams, n)).astype(np.float32)
    if mode == "negative":
        rows = -np.abs(rng.standard_normal((n_streams, n))).astype(np.float32) - np.float32(2.0)
        return rows
    if mode == "mixed_negative":
        rows = rng.standard_normal((n_streams, n)).astype(np.float32)
        rows[::2] = -np.abs(rows[::2]) - np.float32(3.0)
        return rows
    rows = rng.standard_normal((n_streams, n)).astype(np.float32)
    for row in rows:
        width = int(rng.integers(1, min(n, 128) + 1))
        start = int(rng.integers(0, n - width + 1))
        row[start : start + width] += np.float32(rng.uniform(0.0, 12.0) / np.sqrt(width))
    return rows


def _cases() -> list[tuple[int, int, str]]:
    out: list[tuple[int, int, str]] = []
    for i, n in enumerate(LENGTHS):
        for lanes in (LANES[i % len(LANES)], 64):
            for mode in ("normal", "integer"):
                out.append((n, lanes, mode))
    return out


CASES = _cases()


def _assert_matches_scalar(
    rows: np.ndarray,
    got: tuple[np.ndarray, np.ndarray, np.ndarray],
    oracle_fn: Callable[[np.ndarray], tuple[float, int, int]],
) -> None:
    n_streams = rows.shape[0]
    want_snr = np.empty(n_streams, dtype=np.float32)
    want_w = np.empty(n_streams, dtype=np.int64)
    want_s = np.empty(n_streams, dtype=np.int64)
    for lane in range(n_streams):
        s_val, w_val, st_val = oracle_fn(rows[lane])
        want_snr[lane] = np.float32(s_val)
        want_w[lane] = w_val
        want_s[lane] = st_val
    np.testing.assert_array_equal(got[1], want_w, err_msg="width mismatch")
    np.testing.assert_array_equal(got[2], want_s, err_msg="start mismatch")
    np.testing.assert_array_equal(got[0], want_snr, err_msg="snr mismatch")


@pytest.mark.parametrize(("n", "lanes", "mode"), CASES)
@pytest.mark.parametrize("key", COMPARATOR_KEYS)
def test_comparators_bit_exact(n: int, lanes: int, mode: str, key: str) -> None:
    rows = _streams(10_000 * n + 97 * lanes + (1 if mode == "integer" else 0), lanes, n, mode=mode)
    block = interleave_streams(rows)
    spec = COMPARATORS[key]
    got = run_comparator_rust(spec, block)
    _assert_matches_scalar(rows, got, lambda sig: run_comparator_scalar(spec, sig))


@pytest.mark.parametrize("n", [0, 1, 2, 7, 63, 64, 65, 128, 129, 257, 300, 4096])
@pytest.mark.parametrize("mode", ["negative", "mixed_negative"])
@pytest.mark.parametrize("key", tuple(COMPARATORS.keys()))
def test_comparators_negative_and_mixed(n: int, mode: str, key: str) -> None:
    rows = _streams(31415 + 13 * n, 35, n, mode=mode)
    block = interleave_streams(rows)
    spec = COMPARATORS[key]
    got = run_comparator_rust(spec, block)
    _assert_matches_scalar(rows, got, lambda sig: run_comparator_scalar(spec, sig))


@pytest.mark.parametrize("n", [1, 2, 63, 64, 65, 127, 128, 129, 192, 255, 256, 257, 513, 2000])
@pytest.mark.parametrize("max_width", [0, 1, 2, 4, 64, 128, 256, 1000])
def test_decimate_halfshift_widths_and_boundaries(n: int, max_width: int) -> None:
    rows = _streams(777 + n * 17 + max_width, 20, n, mode="normal")
    # Inject pulses straddling 64- and 128-sample boundaries to exercise cross-block carries
    if n >= 192:
        rows[0, 62:66] += np.float32(6.0)
        rows[1, 60:68] += np.float32(5.0)
        rows[2, 96:160] += np.float32(3.0)
        rows[3, 64:192] += np.float32(2.5)
    block = interleave_streams(rows)
    got = rust.single_pulse_snr_decimate_halfshift_interleaved(block, max_width)
    _assert_matches_scalar(rows, got, lambda sig: single_pulse_snr_decimate_halfshift(sig, max_width))


CUSTOM_STAGE_SPECS = [
    # Direct max_tap == 1 stages with stride == 1 and stride > 1
    ((1, (1,), 1), (2, (1,), 1), (2, (1,), 3)),
    # Strided multi-tap prefix stages
    ((1, (1, 2, 3, 5), 2), (2, (2, 4, 6), 3)),
    # Non-power-of-two decimation
    ((3, (1, 2, 4), 1), (5, (2, 3), 2)),
    # Post-tile coarse stages (d_s > MACRO_TILE_CAP = 256)
    ((1, (1, 2), 1), (4, (2, 3), 1), (32, (1, 2), 1), (2, (1, 2, 3), 1), (2, (1, 2), 1)),
    # All stages > MACRO_TILE_CAP (n_in_tile == 0)
    ((512, (1, 2), 1), (2, (1, 2), 1)),
    # Unsorted, duplicate taps, plus tap > N_s with tap == 1 still active (tests prefix ULP path)
    ((1, (4, 1, 2, 1, 500), 1), (2, (6, 2, 6, 400), 1)),
    # First stage has no fitting tap for small N, later stage or vice versa
    ((1, (200,), 1), (1, (1, 2), 1)),
]


@pytest.mark.parametrize("stages", CUSTOM_STAGE_SPECS)
@pytest.mark.parametrize("n", [0, 1, 3, 7, 64, 127, 128, 129, 255, 256, 300, 1025])
@pytest.mark.parametrize("mode", ["normal", "integer", "mixed_negative"])
def test_decimated_multitap_general_specs(stages, n: int, mode: str) -> None:
    rows = _streams(4242 + 31 * n, 19, n, mode=mode)
    block = interleave_streams(rows)
    got = rust.single_pulse_snr_decimated_multitap_interleaved(block, stages)
    _assert_matches_scalar(rows, got, lambda sig: single_pulse_snr_decimated_multitap(sig, stages))


@pytest.mark.parametrize("const_val", [0.0, -0.0, 1.0, -1.0])
def test_constant_streams(const_val: float) -> None:
    rows = np.full((17, 300), np.float32(const_val), dtype=np.float32)
    block = interleave_streams(rows)
    for key in COMPARATOR_KEYS:
        spec = COMPARATORS[key]
        got = run_comparator_rust(spec, block)
        _assert_matches_scalar(rows, got, lambda sig, s=spec: run_comparator_scalar(s, sig))


@pytest.mark.parametrize(
    "bad_stages",
    [
        (),
        ((1, (), 1),),
        ((0, (1, 2), 1),),
        ((-2, (1, 2), 1),),
        ((1, (1, 2), 0),),
        ((1, (1, 2), -1),),
        ((1, (0, 2), 1),),
        ((1, (-3,), 1),),
        ((1, (1, 2), 1), (2, (), 1)),
    ],
)
def test_decimated_multitap_invalid_specs_raise(bad_stages) -> None:
    block = np.zeros((32, 16), dtype=np.float32)
    with pytest.raises(ValueError, match="invalid stage or stride specification"):
        rust.single_pulse_snr_decimated_multitap_interleaved(block, bad_stages)


def test_decimated_multitap_invalid_c_abi_status_code() -> None:
    lib = rust._load()
    block = np.zeros((32, 16), dtype=np.float32)
    out = rust._outputs(16)
    stage_decim = np.asarray([1], dtype=np.int64)
    bad_offsets = np.asarray([1, 2], dtype=np.int64)  # tap_offsets[0] != 0
    taps = np.asarray([1, 2], dtype=np.int64)
    strides = np.asarray([1], dtype=np.int64)
    code = lib.kr_decimated_multitap_scan(block, 32, 16, 1, stage_decim, bad_offsets, taps, strides, *out)
    assert code == 3
