"""Correctness, analytical worst-case, and edge-case tests for extended boxcar comparators.

Verifies:
- exact noiseless worst-case relative SNR over all rectangular pulse widths ``w0 = 1..128`` and
  all arrival offsets for every registered comparator in :mod:`kadane_core.banks`;
- exact one-sided surrogate invariant (``snr <= dense_snr + 1e-4`` and true matched-filter SNR
  ``sum(x[start:start+width]) / sqrt(width)``) plus subset monotonicity on Gaussian streams;
- exact bit-level reference agreement for ``single_pulse_snr_decimate_halfshift`` and
  ``single_pulse_snr_decimated_multitap`` (including ``max_tap == 1``, ``stride > 1``, non-dyadic
  decimation, tie-heavy integer streams, all-negative streams, and boundary lengths);
- registry metadata and invalid-input validation.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from kadane_core import (
    COMPARATORS,
    FIGURE3_BOXCAR_KEYS,
    BoxcarComparatorSpec,
    run_comparator_scalar,
    single_pulse_snr_decimate,
    single_pulse_snr_decimate_halfshift,
    single_pulse_snr_decimated_multitap,
    single_pulse_snr_prefix,
)

LOWEST_F32 = -float(np.finfo(np.float32).max)
EDGE_LENGTHS = [0, 1, 2, 3, 7, 32, 63, 64, 65, 128, 129, 257]

# Exact analytical worst-case noiseless relative SNR over w0 in 1..128 and all arrival offsets
EXPECTED_WORST_NOISELESS: dict[str, tuple[float, int, int]] = {
    "sigproc_seek": (91.0 / math.sqrt(128 * 118), 118, 37),  # 0.740449...
    "igrid_ig1": (111.0 / math.sqrt(128 * 126), 126, 17),  # 0.874042...
    "astroaccelerate_boxdit": (math.sqrt(17.0 / 18.0), 34, 1),  # 0.971825...
    "heimdall_power2": (math.sqrt(91.0 / 128.0), 91, 0),  # 0.843171...
    "riptide_1p5": (math.sqrt(94.0 / 128.0), 128, 0),  # 0.856957...
    "geometric_1p5_cap128": (math.sqrt(77.0 / 94.0), 77, 0),  # 0.905068...
    "presto_downfact": (math.sqrt(100.0 / 128.0), 128, 0),  # 0.883883...
    "dense128": (1.0, 1, 0),  # 1.000000
    "decimated_power2": (math.sqrt(32.0 / 90.0), 90, 83),  # 0.596285...
}


def _offset_period(spec: BoxcarComparatorSpec) -> int:
    if spec.kind == "prefix":
        return 1
    if spec.kind == "decimate":
        return max(spec.effective_widths())
    if spec.kind == "decimate_halfshift":
        max_w = max(spec.effective_widths())
        return max(1, max_w // 2)
    if spec.kind == "decimated_multitap":
        assert spec.stages is not None
        period = 1
        d_cum = 1
        for decim, _taps, stride in spec.stages:
            d_cum *= decim
            period = math.lcm(period, d_cum * stride)
        return period
    raise AssertionError(f"unexpected kind {spec.kind}")


def _naive_decimate_halfshift(x: np.ndarray, max_width: int) -> tuple[float, int, int]:
    """Pure-Python reference matching the exact float32 bit-level contract."""
    n = len(x)
    best_snr = np.float32(-np.finfo(np.float32).max)
    best_w = 0
    best_start = 0
    if n == 0 or max_width < 1:
        return float(best_snr), 0, 0
    y = x.astype(np.float32, copy=True)
    for i in range(n):
        if y[i] > best_snr:
            best_snr = y[i]
            best_w = 1
            best_start = i
    level = 1
    while (1 << level) <= max_width and len(y) >= 2:
        w = 1 << level
        inv = np.float32(1.0 / math.sqrt(float(w)))
        for j in range(len(y) - 1):
            v = np.float32(y[j] + y[j + 1])
            snr = np.float32(v * inv)
            if snr > best_snr:
                best_snr = snr
                best_w = w
                best_start = j << (level - 1)
        y = np.array([np.float32(y[2 * k] + y[2 * k + 1]) for k in range(len(y) // 2)], dtype=np.float32)
        level += 1
    return float(best_snr), best_w, best_start


def _naive_decimated_multitap(
    x: np.ndarray, stages: tuple[tuple[int, tuple[int, ...], int], ...]
) -> tuple[float, int, int]:
    """Pure-Python reference matching the exact CSR float32/float64 contract."""
    lowest_f32 = np.float32(-np.finfo(np.float32).max)
    best_snr = float(lowest_f32)
    best_w = 0
    best_start = 0
    if len(x) == 0:
        return float(lowest_f32), 0, 0
    y = x.astype(np.float32, copy=True)
    d_cum = 1
    for decim, stage_taps, stride in stages:
        d_cum *= decim
        if decim > 1:
            new_len = len(y) // decim
            if new_len == 0:
                break
            nxt = np.empty(new_len, dtype=np.float32)
            for k in range(new_len):
                acc = y[k * decim]
                for r in range(1, decim):
                    acc = np.float32(acc + y[k * decim + r])
                nxt[k] = acc
            y = nxt
        if max(stage_taps) == 1:
            for t in stage_taps:
                if t > len(y):
                    continue
                tap_best = lowest_f32
                tap_at = 0
                for j in range(0, len(y), stride):
                    if y[j] > tap_best:
                        tap_best = y[j]
                        tap_at = j
                eff_w = t * d_cum
                snr = float(tap_best) * (1.0 / math.sqrt(float(eff_w)))
                if snr > best_snr:
                    best_snr = snr
                    best_w = eff_w
                    best_start = tap_at * d_cum
        else:
            prefix = np.empty(len(y) + 1, dtype=np.float32)
            prefix[0] = np.float32(0.0)
            for k in range(len(y)):
                prefix[k + 1] = np.float32(prefix[k] + y[k])
            for t in stage_taps:
                if t > len(y):
                    continue
                tap_best = lowest_f32
                tap_at = 0
                for j in range(0, len(y) - t + 1, stride):
                    v = np.float32(prefix[j + t] - prefix[j])
                    if v > tap_best:
                        tap_best = v
                        tap_at = j
                eff_w = t * d_cum
                snr = float(tap_best) * (1.0 / math.sqrt(float(eff_w)))
                if snr > best_snr:
                    best_snr = snr
                    best_w = eff_w
                    best_start = tap_at * d_cum
    return float(np.float32(best_snr)), best_w, best_start


def test_registry_metadata_and_figure3_keys():
    """Registry covers the 7-family Figure 3 ensemble plus completeness/legacy entries."""
    assert FIGURE3_BOXCAR_KEYS == (
        "sigproc_seek",
        "igrid_ig1",
        "astroaccelerate_boxdit",
        "heimdall_power2",
        "riptide_1p5",
        "geometric_1p5_cap128",
        "dense128",
    )
    assert "decimated_power2" in COMPARATORS and not COMPARATORS["decimated_power2"].in_figure3
    assert "presto_downfact" in COMPARATORS and not COMPARATORS["presto_downfact"].in_figure3
    assert len({spec.timing_key for spec in COMPARATORS.values()}) == len(COMPARATORS)
    assert len({spec.recovery_key for spec in COMPARATORS.values()}) == len(COMPARATORS)
    assert COMPARATORS["igrid_ig1"].effective_widths() == (
        1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128,
    )
    assert len(COMPARATORS["astroaccelerate_boxdit"].effective_widths()) == 64
    assert COMPARATORS["astroaccelerate_boxdit"].effective_widths()[-1] == 128
    assert COMPARATORS["sigproc_seek"].equiv_passes() == pytest.approx(3.0 - 1.0 / 64.0)
    assert COMPARATORS["igrid_ig1"].equiv_passes() == pytest.approx(6.90625)
    assert COMPARATORS["astroaccelerate_boxdit"].equiv_passes() == pytest.approx(44.0)


@pytest.mark.parametrize("key", list(EXPECTED_WORST_NOISELESS))
def test_noiseless_worst_case_relative_snr(key: str):
    """Exhaustive noiseless rectangular-pulse sweep over w0=1..128 and all arrival offsets."""
    spec = COMPARATORS[key]
    expected_rel, _exp_w0, _exp_t = EXPECTED_WORST_NOISELESS[key]
    period = _offset_period(spec)
    pad = max(128, period)
    buf = np.zeros(pad + period + 128 + pad, dtype=np.float32)

    worst_rel = 2.0
    for w0 in range(1, 129):
        inv_opt = 1.0 / math.sqrt(float(w0))
        for t in range(period):
            lo = pad + t
            hi = lo + w0
            buf[lo:hi] = np.float32(1.0)
            snr, w, start = run_comparator_scalar(spec, buf)
            buf[lo:hi] = np.float32(0.0)
            assert w >= 1 and 0 <= start <= len(buf) - w
            rel = snr * inv_opt
            worst_rel = min(worst_rel, rel)

    assert worst_rel == pytest.approx(expected_rel, abs=1e-5, rel=1e-5)


def test_one_sided_invariant_and_true_snr_on_gaussian_streams():
    """Every comparator never beats dense 1..128 and reports true sum / sqrt(width)."""
    rng = np.random.default_rng(20261216)
    n = 512
    for trial in range(16):
        x = rng.standard_normal(n).astype(np.float32)
        if trial % 2 == 1:
            w_inj = int(rng.integers(1, 129))
            s_inj = int(rng.integers(0, n - w_inj + 1))
            x[s_inj : s_inj + w_inj] += np.float32(8.0 / math.sqrt(w_inj))

        dense_snr, dense_w, dense_s = run_comparator_scalar("dense128", x)
        assert dense_w >= 1 and 0 <= dense_s <= n - dense_w

        results: dict[str, float] = {}
        for key, spec in COMPARATORS.items():
            snr, w, start = run_comparator_scalar(spec, x)
            assert 1 <= w <= n
            assert 0 <= start <= n - w
            assert w in spec.effective_widths()
            true_snr = float(np.sum(x[start : start + w], dtype=np.float64)) / math.sqrt(float(w))
            assert snr == pytest.approx(true_snr, rel=1e-4, abs=1e-4)
            assert snr <= dense_snr + 1e-4
            results[key] = snr

        # Strict subset hierarchy: aligned decimate <= half-shifted seek <= full-offset pow-2 <= dense
        assert results["decimated_power2"] <= results["sigproc_seek"] + 1e-4
        assert results["sigproc_seek"] <= results["heimdall_power2"] + 1e-4
        assert results["heimdall_power2"] <= dense_snr + 1e-4


@pytest.mark.parametrize("n", EDGE_LENGTHS)
def test_edge_lengths_and_all_negative_streams(n: int):
    """Boundary lengths (including N=0), all-negative, and constant streams behave cleanly."""
    rng = np.random.default_rng(1000 + n)
    gauss = rng.standard_normal(n).astype(np.float32)
    neg = (-np.abs(rng.standard_normal(n)) - 1.0).astype(np.float32)
    const = np.full(n, 2.0, dtype=np.float32)

    for key, spec in COMPARATORS.items():
        for arr in (gauss, neg, const):
            snr, w, start = run_comparator_scalar(spec, arr)
            if n == 0:
                assert snr == LOWEST_F32
                assert (w, start) == (0, 0)
            else:
                assert 1 <= w <= n
                assert 0 <= start <= n - w
                true_snr = float(np.sum(arr[start : start + w], dtype=np.float64)) / math.sqrt(float(w))
                assert snr == pytest.approx(true_snr, rel=1e-4, abs=1e-4)
                if key == "sigproc_seek":
                    assert (snr, w, start) == _naive_decimate_halfshift(arr, 128)
                elif spec.kind == "decimated_multitap":
                    assert spec.stages is not None
                    assert (snr, w, start) == _naive_decimated_multitap(arr, spec.stages)


@pytest.mark.parametrize("n", [0, 1, 2, 3, 7, 32, 63, 64, 65, 128, 129, 257])
def test_bit_exact_tie_heavy_integer_streams(n: int):
    """Tie-heavy small-integer streams match pure-Python reference bit-for-bit."""
    rng = np.random.default_rng(7000 + n)
    arr = rng.integers(-2, 3, size=n).astype(np.float32)

    for max_w in (0, 1, 2, 4, 64, 128):
        assert single_pulse_snr_decimate_halfshift(arr, max_w) == _naive_decimate_halfshift(arr, max_w)

    for key in ("igrid_ig1", "astroaccelerate_boxdit"):
        stages = COMPARATORS[key].stages
        assert stages is not None
        assert single_pulse_snr_decimated_multitap(arr, stages) == _naive_decimated_multitap(arr, stages)

    # Exercise max(taps_s) == 1 direct path, stride > 1, and non-dyadic decimation (decim = 3)
    custom_stages = (
        (1, (1,), 2),
        (3, (1, 2, 4), 2),
        (2, (1,), 1),
    )
    assert single_pulse_snr_decimated_multitap(arr, custom_stages) == _naive_decimated_multitap(arr, custom_stages)


def test_multitap_single_stage_matches_prefix_bank_bit_exact():
    """A single stage (1, widths, 1) matches single_pulse_snr_prefix bit-for-bit."""
    rng = np.random.default_rng(42)
    widths = np.array([1, 2, 3, 4, 6, 9, 13, 19, 28, 42, 63, 94, 128], dtype=np.int64)
    stages = ((1, tuple(int(w) for w in widths), 1),)
    for n in (0, 1, 7, 64, 257):
        x = rng.standard_normal(n).astype(np.float32)
        assert single_pulse_snr_decimated_multitap(x, stages) == single_pulse_snr_prefix(x, widths)


def test_halfshift_and_multitap_degenerate_and_invalid_inputs():
    """Empty/no-fitting windows return (-f32 max, 0, 0); invalid stages raise ValueError."""
    x = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    assert single_pulse_snr_decimate_halfshift(x, 0) == (LOWEST_F32, 0, 0)
    assert single_pulse_snr_decimate_halfshift(x, -5) == (LOWEST_F32, 0, 0)
    assert single_pulse_snr_decimate(x, 0) == (LOWEST_F32, 0, 0)

    # Valid stage spec where no tap fits N=3
    assert single_pulse_snr_decimated_multitap(x, ((1, (4, 6), 1), (2, (4,), 1))) == (LOWEST_F32, 0, 0)

    with pytest.raises(ValueError, match="non-empty"):
        single_pulse_snr_decimated_multitap(x, ())
    with pytest.raises(ValueError, match="decimation"):
        single_pulse_snr_decimated_multitap(x, ((0, (1,), 1),))
    with pytest.raises(ValueError, match="stride"):
        single_pulse_snr_decimated_multitap(x, ((1, (1,), 0),))
    with pytest.raises(ValueError, match="taps"):
        single_pulse_snr_decimated_multitap(x, ((1, (), 1),))
    with pytest.raises(ValueError, match="tap"):
        single_pulse_snr_decimated_multitap(x, ((1, (0,), 1),))
