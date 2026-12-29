#!/usr/bin/env python
"""Regenerate the rectangular statistics figures and tables in ``../results/`` (about 5 min)."""

from __future__ import annotations

from statistics_calibration import (
    bias_count_success_rows,
    build_calibration,
    decimated_bank_rows,
    rectangular_calibration_success_rows,
    selected_bias_bucket_rows,
)
from statistics_config import RESULTS
from statistics_excursion import excursion_rows
from statistics_figures import plot_bank_recovery_csv, plot_calibration
from statistics_outputs import write_csv, write_run_summary
from statistics_precision import precision_rows, run_precision_check
from statistics_recovery import (
    bank_recovery_rows,
    bank_recovery_summary_rows,
    run_width_bank_comparison,
)


def main() -> int:
    RESULTS.mkdir(parents=True, exist_ok=True)
    calibration = build_calibration()
    bank_result = run_width_bank_comparison(calibration)

    figures = ["fig1_calibration.pdf", "fig_width_bank_recovery.pdf"]
    plot_calibration(calibration, RESULTS / figures[0])
    # Fig. 2 since 2026-12-21: the comparators of Appendix G, from the paired comparator run on these trials
    # (run statistics_comparators.py --out results/comparators first)
    design = calibration.config.design_snr
    plot_bank_recovery_csv(RESULTS / "comparators" / "recovery_per_width.csv", RESULTS / figures[1],
                           snr_inj=design, threshold=bank_result.success_threshold(float(design)))

    tables = {
        "rectangular_calibration_success.csv": rectangular_calibration_success_rows(calibration),
        "bias_bucket_selection.csv": selected_bias_bucket_rows(calibration),
        "bias_count_success.csv": bias_count_success_rows(calibration),
        "excursion_probability.csv": excursion_rows(calibration),
        "width_bank_recovery.csv": bank_recovery_rows(bank_result),
        "width_bank_recovery_summary.csv": bank_recovery_summary_rows(bank_result),
        "decimated_bank_selection.csv": decimated_bank_rows(calibration),
        "precision_check.csv": precision_rows(run_precision_check(calibration), lambda s: calibration.config.scenario(s).name),
    }
    for name, rows in tables.items():
        write_csv(rows, RESULTS / name)
    write_run_summary(calibration, RESULTS / "run_summary.md")

    for name in [*figures, *tables, "run_summary.md"]:
        print(f"wrote {(RESULTS / name).relative_to(RESULTS.parents[1])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
