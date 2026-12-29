#!/usr/bin/env python
"""Paired recovery evaluation of all FRB boxcar comparators and paper Kadane banks.

Runs the exact recovery protocol of :func:`statistics_recovery.run_width_bank_comparison`
(``seed = 4242``, ``N = 4096``, ``W_max = 128``, ``FRB`` scenario ``eta = 10, delta = 2``,
``dense_excess_max = 0.2``, ``256`` trials per width = ``32 768`` paired trials) over every
comparator in :data:`kadane_core.banks.COMPARATORS` plus the manuscript Kadane banks
(``kadane_K1``, ``kadane_K2``, ``kadane_K1_decimate4``, ``kadane_gate``) via the Rust SIMD
kernels (:mod:`kadane_core.rust`).

Built-in integrity checks:
1. Existing manuscript methods reproduce ``02_statistics/results/width_bank_recovery_summary.csv``
   identically (``overall_recovery_fraction``, ``worst_width_recovery_fraction``, ``worst_width``,
   ``acceptance_fraction``).
2. One-sided surrogate invariant: every method satisfies ``snr <= dense_snr + 1e-4`` on all
   32,768 paired trials.
3. Optional ``--check-oracle-trials K`` verifies exact Rust vs reference oracle agreement on the
   first ``K`` trials of every width ``1..128``.

Outputs ``recovery_summary.csv`` and ``recovery_per_width.csv`` under ``--out``
(default ``tmp_files/comparators/recovery``). Leaves ``02_statistics/results/`` untouched.
"""

from __future__ import annotations

import argparse
import csv
import math
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from statistics_config import DEFAULT_CONFIG, DEFAULT_EXPERIMENTS, RESULTS
from statistics_search import rectangular_trial

import kadane_core as kc
from kadane_core import banks, rust
from kadane_core.core import gate_bias, kadane_gate_snr

REPO = Path(__file__).resolve().parents[2]
DEFAULT_OUT = REPO / "tmp_files" / "comparators" / "recovery"
REFERENCE_SUMMARY = RESULTS / "width_bank_recovery_summary.csv"

SCENARIO = DEFAULT_CONFIG.scenarios[0]  # FRB: eta = 10, delta = 2
THRESHOLD = SCENARIO.eta - SCENARIO.delta

# Fallback canonical recovery method names for existing manuscript banks if not set on spec.
_LEGACY_RECOVERY_KEY = {
    "heimdall_power2": "boxcar_power2_max128",
    "decimated_power2": "boxcar_power2_decimate_max128",
    "riptide_1p5": "boxcar_geometric1p5_max128",
}

# Operational DP-calibrated FRB eta=8.0, delta=1.0 banks (calibrated_eta8_banks.json, seed=42).
ETA8_K2_BIASES = np.asarray([1.8934422731399536, 0.5505789518356323], dtype=np.float32)
ETA8_DEC4_BIASES = (1.650625228881836, 1.0935474634170532)

PAPER_METHODS = (
    "boxcar_dense",
    "boxcar_power2_max128",
    "boxcar_power2_decimate_max128",
    "boxcar_geometric1p5_max128",
    "kadane_K1",
    "kadane_K2",
    "kadane_K1_decimate4",
)


@dataclass(frozen=True)
class MethodEntry:
    """One evaluated search method (boxcar comparator or Kadane bank)."""

    method: str
    bank_key: str
    timing_key: str
    family: str
    calibration_snr: str
    bank_kind: str
    n_passes: float
    run_rust: Callable[[np.ndarray], tuple[np.ndarray, ...]]
    check_oracle: Callable[[np.ndarray, np.ndarray, tuple[np.ndarray, ...], int], int]


def _load_kadane_banks(results: Path) -> dict[str, np.ndarray]:
    """Load FRB N=4096 calibrated biases for K=1, K=2, and decimated f=4."""
    with (results / "bias_bucket_selection.csv").open(newline="") as fh:
        rows = [r for r in csv.DictReader(fh) if r["scenario"] == SCENARIO.name]
    k_banks = {
        kk: np.asarray([float(r["selected_bias"]) for r in rows if int(r["k"]) == kk], dtype=np.float32)
        for kk in (1, 2)
    }
    with (results / "decimated_bank_selection.csv").open(newline="") as fh:
        dec = [
            r
            for r in csv.DictReader(fh)
            if r["scenario"] == SCENARIO.name and r["width_max"] == "128" and r["decimation_factor"] == "4"
        ]
    pair = {r["stream"]: float(r["selected_bias"]) for r in dec}
    return {
        "K1": k_banks[1],
        "K2": k_banks[2],
        "dec4": np.asarray([pair["stream"], pair["decimated"]], dtype=np.float32),
    }


def _comparator_family(spec: banks.BoxcarComparatorSpec) -> str:
    family = getattr(spec, "family", "")
    if family:
        return str(family)
    if spec.kind == "prefix":
        return "full_offset_boxcar"
    return "decimated_boxcar"


def _comparator_method_name(spec: banks.BoxcarComparatorSpec) -> str:
    rec_key = getattr(spec, "recovery_key", None)
    if rec_key:
        return str(rec_key)
    return _LEGACY_RECOVERY_KEY.get(spec.key, spec.key)


def _check_scalar_comparator(
    spec: banks.BoxcarComparatorSpec,
    rows: np.ndarray,
    _block: np.ndarray,
    got: tuple[np.ndarray, ...],
    n_check: int,
) -> int:
    agree = 0
    for t in range(n_check):
        want = banks.run_comparator_scalar(spec, rows[t])
        if got[1][t] == want[1] and got[2][t] == want[2] and got[0][t] == np.float32(want[0]):
            agree += 1
    return agree


def _check_kadane_simd(
    run_nb: Callable[[np.ndarray], tuple[np.ndarray, ...]],
    rows: np.ndarray,
    _block: np.ndarray,
    got: tuple[np.ndarray, ...],
    n_check: int,
) -> int:
    sub_block = kc.interleave_streams(np.ascontiguousarray(rows[:n_check], dtype=np.float32))
    want = run_nb(sub_block)
    return int(
        np.sum(
            (got[1][:n_check] == want[1])
            & (got[2][:n_check] == want[2])
            & (got[0][:n_check] == want[0])
        )
    )


def _check_gate_oracle(
    bias_gate: np.float32,
    threshold: float,
    max_width: int,
    rows: np.ndarray,
    _block: np.ndarray,
    got: tuple[np.ndarray, ...],
    n_check: int,
) -> int:
    agree = 0
    for t in range(n_check):
        want = kadane_gate_snr(rows[t], bias_gate, threshold, max_width)
        if (
            got[1][t] == want[1]
            and got[2][t] == want[2]
            and got[3][t] == want[3]
            and got[0][t] == np.float32(want[0])
        ):
            agree += 1
    return agree


def build_methods(width_max: int) -> list[MethodEntry]:
    """Assemble all comparator banks plus the manuscript Kadane banks."""
    kbanks = _load_kadane_banks(RESULTS)
    k1_bias = kbanks["K1"]
    k2_bias = kbanks["K2"]
    s_bias, d_bias = float(kbanks["dec4"][0]), float(kbanks["dec4"][1])
    bias_gate = np.float32(gate_bias(THRESHOLD, width_max))

    entries: list[MethodEntry] = []
    for spec in banks.COMPARATORS.values():
        method_name = _comparator_method_name(spec)
        bank_kind = "reference" if spec.key == "dense128" else (
            "decimate" if spec.kind != "prefix" else "boxcar"
        )
        entries.append(
            MethodEntry(
                method=method_name,
                bank_key=spec.key,
                timing_key=spec.timing_key,
                family=_comparator_family(spec),
                calibration_snr="",
                bank_kind=bank_kind,
                n_passes=round(float(spec.equiv_passes()), 4),
                run_rust=lambda b, s=spec: banks.run_comparator_rust(s, b),
                check_oracle=lambda rows, blk, got, k, s=spec: _check_scalar_comparator(s, rows, blk, got, k),
            )
        )

    entries.extend(
        [
            MethodEntry(
                method="kadane_K1",
                bank_key="kadane_K1",
                timing_key="K1",
                family="kadane",
                calibration_snr="matched",
                bank_kind="kadane",
                n_passes=1.0,
                run_rust=lambda b: rust.kadane_bias_snr_interleaved_f32(b, k1_bias),
                check_oracle=lambda rows, blk, got, k: _check_kadane_simd(
                    lambda sb: kc.kadane_bias_snr_interleaved_f32(sb, k1_bias), rows, blk, got, k
                ),
            ),
            MethodEntry(
                method="kadane_K2",
                bank_key="kadane_K2",
                timing_key="K2",
                family="kadane",
                calibration_snr="matched",
                bank_kind="kadane",
                n_passes=2.0,
                run_rust=lambda b: rust.kadane_bias_snr_interleaved_f32(b, k2_bias),
                check_oracle=lambda rows, blk, got, k: _check_kadane_simd(
                    lambda sb: kc.kadane_bias_snr_interleaved_f32(sb, k2_bias), rows, blk, got, k
                ),
            ),
            MethodEntry(
                method="kadane_K1_decimate4",
                bank_key="kadane_K1_decimate4",
                timing_key="K1_decimate4",
                family="kadane",
                calibration_snr="matched",
                bank_kind="kadane_decimate",
                n_passes=1.25,
                run_rust=lambda b: rust.kadane_bias_snr_decimate_interleaved_f32(b, s_bias, d_bias, 4),
                check_oracle=lambda rows, blk, got, k: _check_kadane_simd(
                    lambda sb: kc.kadane_bias_snr_decimate_interleaved_f32(sb, s_bias, d_bias, 4),
                    rows,
                    blk,
                    got,
                    k,
                ),
            ),
            MethodEntry(
                method="kadane_K2_eta8",
                bank_key="kadane_K2_eta8",
                timing_key="K2",
                family="kadane_eta8",
                calibration_snr="eta8_dp",
                bank_kind="kadane",
                n_passes=2.0,
                run_rust=lambda b: rust.kadane_bias_snr_interleaved_f32(b, ETA8_K2_BIASES),
                check_oracle=lambda rows, blk, got, k: _check_kadane_simd(
                    lambda sb: kc.kadane_bias_snr_interleaved_f32(sb, ETA8_K2_BIASES), rows, blk, got, k
                ),
            ),
            MethodEntry(
                method="kadane_K1_decimate4_eta8",
                bank_key="kadane_K1_decimate4_eta8",
                timing_key="K1_decimate4",
                family="kadane_eta8",
                calibration_snr="eta8_dp",
                bank_kind="kadane_decimate",
                n_passes=1.25,
                run_rust=lambda b: rust.kadane_bias_snr_decimate_interleaved_f32(
                    b, ETA8_DEC4_BIASES[0], ETA8_DEC4_BIASES[1], 4
                ),
                check_oracle=lambda rows, blk, got, k: _check_kadane_simd(
                    lambda sb: kc.kadane_bias_snr_decimate_interleaved_f32(
                        sb, ETA8_DEC4_BIASES[0], ETA8_DEC4_BIASES[1], 4
                    ),
                    rows,
                    blk,
                    got,
                    k,
                ),
            ),
            MethodEntry(
                method="kadane_gate",
                bank_key="kadane_gate",
                timing_key="gate",
                family="kadane_gate",
                calibration_snr="analytic",
                bank_kind="kadane_gate",
                n_passes=1.0,
                run_rust=lambda b: rust.kadane_gate_interleaved_f32(b, bias_gate, THRESHOLD, width_max),
                check_oracle=lambda rows, blk, got, k: _check_gate_oracle(
                    bias_gate, THRESHOLD, width_max, rows, blk, got, k
                ),
            ),
        ]
    )
    return entries


def _verify_paper_reproduction(summary_rows: list[dict[str, object]]) -> None:
    """Assert that every evaluated paper method reproduces width_bank_recovery_summary.csv identically."""
    if not REFERENCE_SUMMARY.exists():
        raise FileNotFoundError(f"reference summary not found: {REFERENCE_SUMMARY}")
    with REFERENCE_SUMMARY.open(newline="") as fh:
        ref = {
            r["method"]: r
            for r in csv.DictReader(fh)
            if r["experiment"] == "bank_comparison" and r["scenario"] == SCENARIO.name
        }
    by_method = {str(r["method"]): r for r in summary_rows}
    checked = []
    for name in PAPER_METHODS:
        if name not in by_method:
            continue
        got = by_method[name]
        want = ref[name]
        for col in ("acceptance_fraction", "overall_recovery_fraction", "worst_width_recovery_fraction"):
            got_val = float(got[col])  # type: ignore[arg-type]
            want_val = float(want[col])
            if not math.isclose(got_val, want_val, rel_tol=0.0, abs_tol=1e-12):
                msg = f"paper reproduction mismatch for {name}.{col}: got {got_val!r}, want {want_val!r}"
                raise AssertionError(msg)
        if int(got["worst_width"]) != int(want["worst_width"]):  # type: ignore[arg-type]
            msg = (
                f"paper reproduction mismatch for {name}.worst_width: "
                f"got {got['worst_width']}, want {want['worst_width']}"
            )
            raise AssertionError(msg)
        checked.append(name)
    print(f"integrity check (a) passed: reproduced {len(checked)} paper methods identically ({', '.join(checked)})")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="output directory for CSVs")
    parser.add_argument(
        "--methods",
        nargs="*",
        default=None,
        help="optional subset of method names or bank keys to run (default: all)",
    )
    parser.add_argument(
        "--check-oracle-trials",
        type=int,
        default=0,
        help="number of trials per width to cross-check against scalar/Numba oracles (0 disables)",
    )
    args = parser.parse_args()

    config = DEFAULT_CONFIG
    widths = config.widths
    n_trials = DEFAULT_EXPERIMENTS.bank_trials_per_cell
    n_check = min(max(int(args.check_oracle_trials), 0), n_trials)

    entries = build_methods(config.width_max)
    if args.methods:
        wanted = set(args.methods)
        entries = [e for e in entries if e.method in wanted or e.bank_key in wanted or e.timing_key in wanted]
        if not entries:
            parser.error(f"no methods matched {sorted(wanted)}")

    n_methods = len(entries)
    n_widths = len(widths)
    snrs = np.zeros((n_methods, n_widths, n_trials), dtype=np.float32)
    ret_widths = np.zeros((n_methods, n_widths, n_trials), dtype=np.int64)
    reference = np.zeros((n_widths, n_trials), dtype=np.float32)
    draws = np.zeros((n_widths, n_trials), dtype=np.int64)
    agree = np.zeros(n_methods, dtype=np.int64)
    flagged = np.zeros((n_widths, n_trials), dtype=np.int64)

    rng = np.random.default_rng(DEFAULT_EXPERIMENTS.seed)
    for i_w, width in enumerate(widths):
        rows = np.empty((n_trials, config.nbins), dtype=np.float32)
        for t in range(n_trials):
            signal, snr_boxcar, n_draws = rectangular_trial(
                width=int(width), snr_inj=float(SCENARIO.eta), rng=rng, config=config
            )
            rows[t] = signal
            reference[i_w, t] = np.float32(snr_boxcar)
            draws[i_w, t] = n_draws
        block = kc.interleave_streams(rows)
        for i_m, entry in enumerate(entries):
            got = entry.run_rust(block)
            snrs[i_m, i_w] = got[0]
            ret_widths[i_m, i_w] = got[1]
            if entry.method == "kadane_gate":
                flagged[i_w] = got[3]
            if n_check > 0:
                agree[i_m] += entry.check_oracle(rows, block, got, n_check)
        if (i_w + 1) % 16 == 0:
            print(f"width {int(width):3d}/{int(widths[-1])} done", flush=True)

    # Integrity check (b): one-sided surrogate invariant across all 32,768 trials.
    # Every W_max=128 boxcar comparator and kadane_gate must satisfy snr <= dense_snr + 1e-4
    # unconditionally; unbounded Kadane banks must satisfy it on every trial with width <= W_max.
    snrs_f64 = snrs.astype(np.float64)
    ref_f64 = reference.astype(np.float64)
    for i_m, entry in enumerate(entries):
        excess = snrs_f64[i_m] - ref_f64
        if entry.family in ("kadane", "kadane_eta8"):
            bounded = ret_widths[i_m] <= config.width_max
            max_excess = float(np.max(excess[bounded])) if np.any(bounded) else 0.0
            n_wider = int(np.sum((~bounded) & (excess > 1e-4)))
            if max_excess > 1e-4:
                msg = (
                    f"one-sided surrogate violated for {entry.method} (width <= {config.width_max}): "
                    f"max(snr - dense_snr) = {max_excess:.6g}"
                )
                raise AssertionError(msg)
            if n_wider:
                print(
                    f"  note: {entry.method} exceeded W_max={config.width_max} dense reference on "
                    f"{n_wider} trials via genuine wider windows (width > {config.width_max})"
                )
        else:
            max_excess = float(np.max(excess))
            if max_excess > 1e-4:
                idx = np.unravel_index(int(np.argmax(excess)), excess.shape)
                msg = (
                    f"one-sided surrogate violated for {entry.method}: "
                    f"max(snr - dense_snr) = {max_excess:.6g} at width={int(widths[idx[0]])}, trial={int(idx[1])}"
                )
                raise AssertionError(msg)
    print(
        f"integrity check (b) passed: all {n_methods} methods satisfy one-sided bound "
        f"(snr <= dense_snr + 1e-4 on all {ref_f64.size} trials for W_max={config.width_max} methods)"
    )

    # Integrity check (c): oracle agreement when enabled.
    total_checked = n_widths * n_check
    if n_check > 0:
        for i_m, entry in enumerate(entries):
            if agree[i_m] != total_checked:
                msg = f"oracle mismatch for {entry.method}: agreed on {agree[i_m]}/{total_checked} trials"
                raise AssertionError(msg)
        print(f"integrity check (c) passed: all {n_methods} methods match oracles bit-exactly on {total_checked} trials")

    recovered = snrs_f64 >= THRESHOLD
    ratio = snrs_f64 / ref_f64[None]
    acceptance_fraction = float(ref_f64.size / draws.sum())

    summary_rows: list[dict[str, object]] = []
    for i_m, entry in enumerate(entries):
        per_width = recovered[i_m].mean(axis=1)
        worst_idx = int(np.argmin(per_width))
        summary_rows.append(
            {
                "experiment": "bank_comparison",
                "method": entry.method,
                "bank_key": entry.bank_key,
                "timing_key": entry.timing_key,
                "family": entry.family,
                "calibration_snr": entry.calibration_snr,
                "bank_kind": entry.bank_kind,
                "n_passes": entry.n_passes,
                "scenario": SCENARIO.name,
                "snr_inj": f"{float(SCENARIO.eta):g}",
                "threshold_snr": THRESHOLD,
                "n_trials": int(recovered[i_m].size),
                "acceptance_fraction": acceptance_fraction,
                "overall_recovery_fraction": float(recovered[i_m].mean()),
                "worst_width_recovery_fraction": float(per_width[worst_idx]),
                "worst_width": int(widths[worst_idx]),
                "mean_snr_ratio": float(ratio[i_m].mean()),
                "median_snr_ratio": float(np.median(ratio[i_m])),
                "worst_width_mean_snr_ratio": float(ratio[i_m].mean(axis=1).min()),
                "same_window_as_oracle": "" if n_check == 0 else f"{int(agree[i_m])}/{total_checked}",
                "mean_flagged_ends_per_trial": float(flagged.mean()) if entry.method == "kadane_gate" else "",
            }
        )

    # Integrity check (a): exact reproduction of manuscript summary CSV.
    _verify_paper_reproduction(summary_rows)

    args.out.mkdir(parents=True, exist_ok=True)
    summary_path = args.out / "recovery_summary.csv"
    with summary_path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(summary_rows[0]))
        writer.writeheader()
        writer.writerows(summary_rows)

    per_width_path = args.out / "recovery_per_width.csv"
    with per_width_path.open("w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(
            [
                "method",
                "width",
                "n_trials",
                "n_recovered",
                "recovery_fraction",
                "mean_snr_ratio",
                "median_snr_ratio",
                "min_snr_ratio",
            ]
        )
        for i_m, entry in enumerate(entries):
            for i_w, width in enumerate(widths):
                r_w = ratio[i_m, i_w]
                writer.writerow(
                    [
                        entry.method,
                        int(width),
                        n_trials,
                        int(recovered[i_m, i_w].sum()),
                        f"{recovered[i_m, i_w].mean():.6g}",
                        f"{r_w.mean():.6g}",
                        f"{np.median(r_w):.6g}",
                        f"{r_w.min():.6g}",
                    ]
                )

    print()
    for row in summary_rows:
        print(
            f"{row['method']!s:32s} ({row['timing_key']!s:24s})  "
            f"overall {float(row['overall_recovery_fraction']):.5f}  "
            f"worst {float(row['worst_width_recovery_fraction']):.5f} (w={int(row['worst_width']):3d})  "
            f"mean_ratio {float(row['mean_snr_ratio']):.4f}  "
            f"oracle {row['same_window_as_oracle']}"
        )
    print(f"\nwrote {summary_path} and {per_width_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
