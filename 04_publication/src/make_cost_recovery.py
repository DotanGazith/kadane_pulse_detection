#!/usr/bin/env python
"""Fig. 3 of the manuscript: run time against worst-width recovery, one point per bank.

``fig_cost_recovery.pdf`` places the six banks of the manuscript's bank table (Table 2) by their measured
time per stream-sample and by their worst-width recovery in the FRB scenario
(``02_statistics/results/width_bank_recovery_summary.csv``; the boxcar comparators the pipeline does not run from
``02_statistics/results/comparators/recovery_summary.csv``, on the same trials). The time is the slope of the linear
fit ``T(N) = a + b N`` of each bank's Rust kernel over the lengths whose block fits in the L3 cache (N <= 98 304,
author choice 2026-09-30); the bar is the fit's standard error. The fits are read by ``print_tables.read_slopes``
from ``print_tables.FIT``, so Table 2 and this figure take the same numbers: since 2026-12-21 the 2026-12-16 Wall-E
comparator run, which times all six banks (author: the boxcar comparators are Appendix G's Heimdall power-of-two
bank, SIGPROC seek's half-shifted scan and the geometric 1.5x bank capped at 128, replacing the aligned decimated
scan and riptide's 1..94 bank). The recovery trials run the linear searches, so the linear kernels are the ones
timed here. Point labels are the row labels of Table 2 without "Kadane" / "boxcar", which the legend gives (author
2026-10-11).

Reads only the area results (run ``02_statistics/src/make_figures.py`` and
``03_timing/src/make_figures.py`` first), as ``print_tables.py`` does.
"""

from __future__ import annotations

import csv
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/kadane_matplotlib")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import NullFormatter, ScalarFormatter  # noqa: E402
import numpy as np  # noqa: E402

from kadane_core.figure_style import COLUMN_WIDTH_IN, apply_rc  # noqa: E402
from print_tables import FIT, read_slopes  # noqa: E402  (the Rust fits of Table 2)

apply_rc()

SRC = Path(__file__).resolve().parent
REPO = SRC.parents[1]
PUB_RESULTS = SRC.parent / "results"
RECOVERY = REPO / "02_statistics" / "results" / "width_bank_recovery_summary.csv"
# the boxcar comparators the pipeline does not run (since 2026-12-21), from the paired comparator run on the same trials
COMPARATOR_RECOVERY = REPO / "02_statistics" / "results" / "comparators" / "recovery_summary.csv"

SCENARIO = "FRB"  # author choice 2026-09-28; since 2026-09-29 the paper shows only FRB

COLOR_BOXCAR = "#b3261e"  # the colours of 03_timing/src/make_figures.py
COLOR_KADANE = "#1f5fbf"

# (timing family, timing method, statistics method, label, colour, marker, label offset in points and
# alignment: labels near the left axis start at their point and run right, so none leaves the axes)
# the banks the figure shows (author choice 2026-09-28); labels are the rows of tab:banks (author 2026-09-30)
# without "Kadane" / "boxcar", which the legend gives (author 2026-10-11)
BANKS = (
    # since 2026-12-21 (author) the boxcar comparators of Appendix G replace the aligned decimated scan and riptide's 1..94
    ("boxcar", "power2", "boxcar_power2_max128", "$\\mathtt{Heimdall}$", COLOR_BOXCAR, "o", (0, -11, "center")),
    ("boxcar", "sigproc_seek", "boxcar_sigproc_seek_max128", "$\\mathtt{SIGPROC}$ $\\mathtt{seek}$", COLOR_BOXCAR, "o", (12, 0, "left")),
    ("kadane", "K1", "kadane_K1", "$\\mathcal{K}=1$", COLOR_KADANE, "D", (7, 0, "left")),
    ("kadane", "K2", "kadane_K2", "$\\mathcal{K}=2$", COLOR_KADANE, "D", (7, 0, "left")),
    ("kadane", "K1_decimate4", "kadane_K1_decimate4", "$\\mathcal{K}=1+1^{(4)}$", COLOR_KADANE, "D", (0, -10, "center")),  # one marker for all Kadane banks (author, 2026-10-04)
    ("boxcar", "geometric1p5_cap128", "boxcar_geometric1p5_cap128", "Geometric $1.5\\times$", COLOR_BOXCAR, "o", (0, 12, "center")),
)
LEGEND = (
    ("Boxcar", COLOR_BOXCAR, "o"),
    ("Kadane", COLOR_KADANE, "D"),
)


def read(path: Path) -> list[dict[str, str]]:
    return list(csv.DictReader(path.open(newline="")))



def plot_cost_recovery(path: Path) -> None:
    slopes = read_slopes(FIT)
    recovery = {
        r["method"]: float(r["worst_width_recovery_fraction"])
        for r in read(RECOVERY)
        if r["experiment"] == "bank_comparison" and r["scenario"] == SCENARIO
    }
    for r in read(COMPARATOR_RECOVERY):
        if r["experiment"] == "bank_comparison" and r["scenario"] == SCENARIO:
            recovery.setdefault(r["method"], float(r["worst_width_recovery_fraction"]))
    fig, ax = plt.subplots(figsize=(COLUMN_WIDTH_IN, 2.6), constrained_layout=True)
    x_lo, x_hi = np.inf, 0.0
    y_min = 1.0
    for family, method, stats_method, label, color, marker, offset in BANKS:
        if method not in slopes:
            raise RuntimeError(f"no fitted slope for {method} in {FIT}")
        x, x_err = slopes[method]
        x_lo, x_hi = min(x_lo, x - x_err), max(x_hi, x + x_err)
        y = recovery[stats_method]
        y_min = min(y_min, y)
        ax.errorbar(
            [x], [y], xerr=[[x_err], [x_err]], fmt="none", ecolor=color, elinewidth=0.8, capsize=1.5
        )
        ax.plot([x], [y], linestyle="none", marker=marker, markersize=4.0, color=color, markeredgewidth=0.6,
                markeredgecolor="black", zorder=3)
        ax.annotate(label, (x, y), xytext=offset[:2], textcoords="offset points", ha=offset[2], va="center",
                    fontsize=6.5, color="0.2")
        print(f"{stats_method}: {x:.3g} ± {x_err:.2g} ns, worst-width recovery {y:.4f}")
    for label, color, marker in LEGEND:
        ax.plot([], [], linestyle="none", marker=marker, markersize=4.0, color=color, markeredgewidth=0.6,
                markeredgecolor="black", label=label)
    ax.set_xscale("log")
    x_right = 1.8 * x_hi  # room for the bars and the labels at both ends (1.5 before the riptide label, 2026-10-11)
    ax.set_xlim(0.8 * x_lo, x_right)
    ax.set_xticks([t for t in (0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50) if 0.8 * x_lo <= t <= x_right])
    ax.xaxis.set_major_formatter(ScalarFormatter())
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_ylim(max(0.0, np.floor(10 * y_min) / 10 - 0.1) - 0.02, 1.13)  # room above the top row for the riptide label (was 1.06)
    ax.set_xlabel("Time per stream-sample [ns]")
    ax.set_ylabel("Worst-width recovery")
    ax.grid(True, which="major", alpha=0.2)
    ax.legend(loc="center right", frameon=True, fontsize=6.5)
    fig.savefig(path)
    plt.close(fig)


def main() -> int:
    PUB_RESULTS.mkdir(parents=True, exist_ok=True)
    path = PUB_RESULTS / "fig_cost_recovery.pdf"
    plot_cost_recovery(path)
    print(f"wrote {path.relative_to(REPO)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
