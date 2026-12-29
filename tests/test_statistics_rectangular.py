"""Tests of the rectangular statistics pipeline on tiny deterministic configurations."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

from kadane_core import kadane_bias_snr_decimate, kadane_one, single_pulse_snr_prefix

STATS_SRC = Path(__file__).resolve().parents[1] / "02_statistics" / "src"
if str(STATS_SRC) not in sys.path:
    sys.path.insert(0, str(STATS_SRC))

from statistics_calibration import (  # noqa: E402
    build_calibration,
    select_decimated_banks,
    select_rectangular_bias_banks,
)
from statistics_config import RectangularStatisticsConfig, Scenario  # noqa: E402
from statistics_precision import mcnemar_p, precision_rows, run_precision_check  # noqa: E402
from statistics_recovery import (  # noqa: E402
    bank_recovery_rows,
    bank_recovery_summary_rows,
    method_banks,
    run_bank_recovery,
)
from statistics_search import (  # noqa: E402
    kadane_decimated_single_bias_snrs,
    kadane_single_bias_snrs,
    rectangular_box_signal,
    rectangular_trial,
)


def test_zero_noise_rectangular_injection_has_exact_boxcar_snr():
    rng = np.random.default_rng(123)
    width = 5
    snr_inj = 7.5
    signal, start = rectangular_box_signal(
        nbins=32,
        width=width,
        snr_inj=snr_inj,
        rng=rng,
        start=3,
        noise_scale=0.0,
    )
    widths = np.arange(1, 17, dtype=np.int64)

    snr_boxcar, best_width, best_start = single_pulse_snr_prefix(signal, widths)

    assert start == 3
    assert best_width == width
    assert best_start == start
    assert snr_boxcar == pytest.approx(snr_inj, rel=1e-6)


def test_noisy_rectangular_injection_has_exact_boxcar_snr_on_the_box():
    rng = np.random.default_rng(5)
    for width in (1, 7, 64):
        signal, start = rectangular_box_signal(nbins=256, width=width, snr_inj=5.0, rng=rng)
        box_snr = float(np.sum(signal[start : start + width], dtype=np.float64)) / np.sqrt(width)
        assert box_snr == pytest.approx(5.0, abs=2e-4)


def test_rectangular_trial_reference_reaches_injected_snr():
    """The box interval scores exactly snr_inj, so the dense reference reaches it (up to
    float32 round-off) and may exceed it on a neighbouring window."""
    config = RectangularStatisticsConfig(nbins=32, width_max=8, scenarios=(Scenario("A", 3.0, 1.0),), n_biases=4,
                                         trials_per_cell=2, k_values=(1,), seed=11, dense_excess_max=None)
    rng = np.random.default_rng(config.seed)

    signal, snr_boxcar, n_draws = rectangular_trial(width=4, snr_inj=3.0, rng=rng, config=config)

    assert signal.shape == (32,) and signal.dtype == np.float32
    assert snr_boxcar >= 3.0 - 1e-3
    assert n_draws == 1  # no acceptance rule: the first draw is the trial


def test_rectangular_trial_acceptance_rule_pins_the_dense_reference():
    """With ``dense_excess_max`` set, every accepted trial has snr_dense <= snr_inj + excess and
    the draw count records the rejections; the accepted stream still holds an exact box."""
    config = RectangularStatisticsConfig(nbins=256, width_max=128, scenarios=(Scenario("A", 5.0, 1.0),), n_biases=4,
                                         trials_per_cell=2, k_values=(1,), seed=11, dense_excess_max=0.2)
    rng = np.random.default_rng(config.seed)
    draws = []
    for _ in range(40):
        signal, snr_boxcar, n_draws = rectangular_trial(width=96, snr_inj=5.0, rng=rng, config=config)
        assert 5.0 - 1e-3 <= snr_boxcar <= 5.2 + 1e-6
        assert single_pulse_snr_prefix(signal, config.widths)[0] == pytest.approx(snr_boxcar)
        draws.append(n_draws)
    assert min(draws) >= 1 and max(draws) > 1  # wide boxes at SNR 5 are rejected most of the time


@pytest.mark.parametrize("seed", [0, 1, 2, 3, 4])
def test_single_bias_snrs_matches_kadane_one_rescoring(seed):
    """The statistics-local multi-bias kernel equals kadane_one + sum/sqrt(width) rescoring."""
    rng = np.random.default_rng(seed)
    signal, _ = rectangular_box_signal(nbins=256, width=int(rng.integers(1, 65)), snr_inj=6.0, rng=rng)
    biases = RectangularStatisticsConfig().biases
    local = kadane_single_bias_snrs(signal, biases)
    for bias, snr_local in zip(biases, local, strict=True):
        s, w, _ = kadane_one(signal, float(bias))
        assert snr_local == pytest.approx(s / np.sqrt(w), rel=1e-5, abs=1e-5)


def test_single_bias_snrs_a_nan_ends_the_run():
    """A NaN ends the run, as in kadane_one: the SNRs are those with -inf in its place, and kadane_one's."""
    rng = np.random.default_rng(9)
    signal, _ = rectangular_box_signal(nbins=256, width=20, snr_inj=10.0, rng=rng)
    signal = np.asarray(signal, dtype=np.float32)
    signal[[0, 3, 100]] = np.float32(np.nan)
    biases = RectangularStatisticsConfig().biases
    local = kadane_single_bias_snrs(signal, biases)
    np.testing.assert_array_equal(local, kadane_single_bias_snrs(np.where(np.isnan(signal), -np.inf, signal), biases))
    for bias, snr_local in zip(biases, local, strict=True):
        s, w, _ = kadane_one(signal, float(bias))
        assert snr_local == pytest.approx(s / np.sqrt(w), rel=1e-5, abs=1e-5)


@pytest.mark.parametrize("seed", [0, 1, 2, 3, 4])
def test_decimated_single_bias_snrs_match_the_engine_kernel(seed):
    """The calibration's two per-bias tables are the two passes of kadane_bias_snr_decimate:
    for every bias pair the engine returns the better of the two table entries."""
    rng = np.random.default_rng(seed)
    signal, _ = rectangular_box_signal(nbins=256, width=int(rng.integers(1, 129)), snr_inj=6.0, rng=rng)
    biases = RectangularStatisticsConfig().biases
    stream = kadane_single_bias_snrs(signal, biases)
    decimated = kadane_decimated_single_bias_snrs(signal, biases, 4)
    for i, j in rng.integers(0, len(biases), size=(12, 2)):
        snr = kadane_bias_snr_decimate(signal, float(biases[i]), float(biases[j]), 4)[0]
        assert snr == pytest.approx(max(stream[i], decimated[j]), rel=1e-5, abs=1e-5)


def test_synthetic_tables_select_the_decimated_bank_split():
    """The stream bias serves the narrow widths, the decimated bias the wide ones, and the split
    maximizes the worse of the two bucket scores."""
    # shape (n_widths=4, n_snr=1, n_biases=2): the stream is good up to width 2 with bias 1, the
    # decimated stream from width 3 with bias 0 (and poorly at width 2)
    stream = np.asarray([[[0.2, 0.95]], [[0.3, 0.90]], [[0.1, 0.40]], [[0.1, 0.20]]])
    decimated = np.asarray([[[0.1, 0.0]], [[0.5, 0.1]], [[0.85, 0.2]], [[0.99, 0.3]]])
    banks = select_decimated_banks(
        success_cube=stream,
        decimated_success_cube=decimated,
        success_trials=None,
        decimated_success_trials=None,
        snr_grid=np.asarray([5.0]),
        biases=np.asarray([0.1, 0.2], dtype=np.float32),
        factor=4,
    )
    bank = banks[5.0]
    assert bank["ranges"] == [(0, 1), (2, 3)]
    assert np.array_equal(bank["bias_indices"], np.asarray([1, 0]))
    assert np.allclose(bank["biases"], [0.2, 0.1])
    assert bank["selection_score"] == pytest.approx(0.85)


def test_mcnemar_p_is_the_two_sided_binomial_test():
    assert mcnemar_p(0, 0) == 1.0
    assert mcnemar_p(3, 3) == 1.0
    assert mcnemar_p(5, 0) == pytest.approx(2 / 32)  # all five discordant trials one way
    assert mcnemar_p(0, 5) == pytest.approx(2 / 32)


def test_tiny_precision_check_pairs_float32_with_float64():
    config = RectangularStatisticsConfig(
        nbins=32,
        width_max=4,
        scenarios=(Scenario("PSR", 5.0, 1.0), Scenario("FRB", 10.0, 2.0)),
        n_biases=6,
        trials_per_cell=4,
        k_values=(1, 2, 3),
        seed=3,
        decimation_factors=(2, 4),
    )
    calibration = build_calibration(config)
    check = run_precision_check(calibration, trials_per_cell=8, seed=1)
    assert check.methods == ("kadane_K1", "kadane_K2", "kadane_K3", "kadane_K1_decimate2", "kadane_K1_decimate4")
    assert check.exact_snrs.shape == (5, 4, 2, 8)
    rows = precision_rows(check, lambda s: config.scenario(s).name)
    assert len(rows) == 5 * 2
    assert {r["scenario"] for r in rows} == {"PSR", "FRB"}
    for r in rows:
        assert 0.0 <= r["same_window_fraction"] <= 1.0
        assert r["n_trials"] == 4 * 8
        assert r["mcnemar_b_exact_only"] + r["mcnemar_c_float32_only"] <= r["n_trials"]


def test_tiny_rectangular_calibration_is_reproducible():
    config = RectangularStatisticsConfig(
        nbins=24,
        width_max=3,
        scenarios=(Scenario("A", 1.5, 0.5), Scenario("B", 3.0, 1.0)),
        n_biases=4,
        trials_per_cell=3,
        k_values=(1, 2),
        seed=123,
    )

    first = build_calibration(config)
    second = build_calibration(config)

    assert np.array_equal(first.success_cube, second.success_cube)
    assert np.array_equal(first.boxcar_snrs, second.boxcar_snrs)
    assert np.array_equal(first.kadane_snrs, second.kadane_snrs)
    assert set(first.bias_sets) == {1.5, 3.0}
    for snr_inj in config.snr_grid:
        for k in config.k_values:
            a = first.bias_sets[snr_inj][k]
            b = second.bias_sets[snr_inj][k]
            assert a["ranges"] == b["ranges"]
            assert np.array_equal(a["bias_indices"], b["bias_indices"])
            assert a["cross_cell_success_rates"].shape == (config.width_max, len(config.snr_grid))
    assert set(first.decimated_banks) == set(config.decimation_factors)
    for f in config.decimation_factors:
        assert np.array_equal(first.decimated_success_cube[f], second.decimated_success_cube[f])
        assert set(first.decimated_banks[f]) == {1.5, 3.0}


def test_scenario_thresholds_follow_each_scenario():
    """Each scenario succeeds at its own eta - delta, in the calibration and in the recovery rows."""
    config = RectangularStatisticsConfig(
        nbins=24,
        width_max=3,
        scenarios=(Scenario("PSR", 5.0, 1.0), Scenario("FRB", 10.0, 2.0)),
        n_biases=4,
        trials_per_cell=3,
        k_values=(1,),
        seed=7,
        decimation_factors=(2,),
    )
    calibration = build_calibration(config)
    assert calibration.threshold(5.0) == pytest.approx(4.0)
    assert calibration.threshold(10.0) == pytest.approx(8.0)
    success = calibration.kadane_snrs >= np.asarray([4.0, 8.0])[None, :, None, None]
    assert np.array_equal(calibration.success_trials, success)
    assert config.scenario(10.0).name == "FRB" and config.margin(10.0) == 2.0
    with pytest.raises(ValueError):
        RectangularStatisticsConfig(scenarios=(Scenario("A", 5.0, 1.0), Scenario("B", 5.0, 2.0)))


def test_synthetic_success_cube_selects_banks_per_snr():
    """Each calibration SNR gets its own bank; nothing is collapsed over SNR.

    At SNR A the two biases split the width axis 2+2; at SNR B bias 0 alone covers every
    width, so the K=1 bank at B should score 0.9 while at A it is limited to 0.1.
    """
    # shape (n_widths=4, n_snr=2, n_biases=2)
    success_cube = np.asarray(
        [
            [[0.90, 0.10], [0.95, 0.30]],
            [[0.80, 0.20], [0.92, 0.40]],
            [[0.20, 0.85], [0.90, 0.50]],
            [[0.10, 0.80], [0.91, 0.60]],
        ],
        dtype=np.float64,
    )
    biases = np.asarray([0.1, 0.2], dtype=np.float32)

    banks = select_rectangular_bias_banks(
        success_cube=success_cube,
        success_trials=None,
        snr_grid=np.asarray([5.0, 7.0]),
        biases=biases,
        k_values=(1, 2),
    )

    assert set(banks) == {5.0, 7.0}
    low = banks[5.0][2]
    assert low["ranges"] == [(0, 1), (2, 3)]
    assert np.array_equal(low["bias_indices"], np.asarray([0, 1]))
    assert low["selection_score"] == pytest.approx(0.8)
    assert banks[5.0][1]["selection_score"] == pytest.approx(0.1)
    high = banks[7.0][1]
    assert np.array_equal(high["bias_indices"], np.asarray([0]))
    assert high["selection_score"] == pytest.approx(0.9)
    assert banks[7.0][2]["selection_score"] >= 0.9


def test_tiny_bank_recovery_is_paired_and_one_sided():
    # width_max == nbins: the dense reference spans every window Kadane can return, so the
    # one-sided property must hold exactly. (The production config caps the reference at
    # nbins/2; `frac_above_reference` records how often Kadane exceeds that capped reference.)
    config = RectangularStatisticsConfig(
        nbins=16,
        width_max=16,
        scenarios=(Scenario("A", 6.0, 1.0),),
        n_biases=6,
        trials_per_cell=3,
        k_values=(1, 2),
        seed=5,
    )
    calibration = build_calibration(config)
    banks = method_banks(calibration, (1, 2), consecutive_max=4)
    result = run_bank_recovery(
        banks=banks,
        snr_grid=calibration.snr_grid,
        trials_per_cell=4,
        seed=99,
        experiment="tiny",
        config=config,
    )

    assert [b.name for b in banks] == [
        "boxcar_dense",
        "boxcar_power2_max16",
        "boxcar_consecutive_max4",
        "boxcar_power2_decimate_max16",
        "kadane_K1",
        "kadane_K2",
        "kadane_K1_decimate2",
        "kadane_K1_decimate3",
        "kadane_K1_decimate4",
    ]
    assert [b.calibration_label for b in banks] == ["", "", "", ""] + ["matched"] * 5
    # the decimated boxcar search counts as 2 passes, a decimated Kadane bank as 1 + 1/f
    assert [b.n_passes for b in banks] == [16, 5, 4, 2, 1, 2, 1.5, round(4 / 3, 4), 1.25]  # as the CSVs record it
    assert [b.kind for b in banks] == ["reference", "boxcar", "boxcar", "decimate", "kadane", "kadane"] + [
        "kadane_decimate"
    ] * 3
    assert [b.decimation_factor for b in banks[6:]] == [2, 3, 4]
    assert result.method_snrs.shape == (9, 16, 1, 4)
    dense = result.method_snrs[0]
    assert np.array_equal(dense, result.reference_snrs)
    # Every method is a subset/surrogate of the dense reference: never above it.
    assert np.all(result.method_snrs <= result.reference_snrs[None] + 1e-3)
    # the decimated search scores a subset of the power-of-two bank's windows
    assert np.all(result.method_snrs[3] <= result.method_snrs[1] + 1e-3)
    rows = bank_recovery_rows(result)
    assert len(rows) == 9 * 16
    assert {r["calibration_snr"] for r in rows} == {"", "matched"}
    assert all(r["frac_above_reference"] == 0.0 for r in rows)
    dense_rows = [r for r in rows if r["method"] == "boxcar_dense"]
    assert all(r["recovery_fraction"] == 1.0 for r in dense_rows)  # exact injection guarantees it
    summary = bank_recovery_summary_rows(result)
    assert {r["snr_inj"] for r in summary} == {"6", "all"}
    assert {r["scenario"] for r in summary} == {"A", "all"}
    assert result.success_threshold(6.0) == pytest.approx(5.0)


def test_geometric_boxcar_bank_is_appended_without_touching_the_other_banks():
    """The opt-in geometric (riptide) bank goes last, draws nothing, and leaves every other bank's
    SNRs and CSV rows as they were (an exact prefix)."""
    config = RectangularStatisticsConfig(
        nbins=16,
        width_max=16,
        scenarios=(Scenario("A", 6.0, 1.0),),
        n_biases=6,
        trials_per_cell=3,
        k_values=(1, 2),
        seed=5,
    )
    calibration = build_calibration(config)
    base = method_banks(calibration, (1, 2), consecutive_max=4)
    extended = method_banks(calibration, (1, 2), consecutive_max=4, geometric_ratio=1.5)
    assert [b.name for b in extended[:-1]] == [b.name for b in base]
    geometric = extended[-1]
    assert (geometric.name, geometric.kind, geometric.calibration_label) == ("boxcar_geometric1p5_max16", "boxcar", "")
    assert geometric.trials.tolist() == [1, 2, 3, 4, 6, 9, 13] and geometric.n_passes == 7

    def run(banks):
        return run_bank_recovery(
            banks=banks, snr_grid=calibration.snr_grid, trials_per_cell=4, seed=99, experiment="tiny", config=config
        )

    a, b = run(base), run(extended)
    # bank evaluation draws nothing: injections and every other bank's SNRs are unchanged
    assert np.array_equal(b.reference_snrs, a.reference_snrs) and np.array_equal(b.draws, a.draws)
    assert np.array_equal(b.method_snrs[:-1], a.method_snrs)
    assert np.all(b.method_snrs[-1] <= b.reference_snrs + 1e-3)
    old = bank_recovery_rows(a)
    assert bank_recovery_rows(b)[: len(old)] == old
    old_summary = bank_recovery_summary_rows(a)
    assert bank_recovery_summary_rows(b)[: len(old_summary)] == old_summary
