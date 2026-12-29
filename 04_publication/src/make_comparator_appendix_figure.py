#!/usr/bin/env python
"""Appendix Fig. G1: two-panel Wall-E cost vs. sensitivity Pareto comparison across 7 boxcar families.

``fig_walle_comparators.pdf`` places the seven literature boxcar search geometries and the
biased-Kadane banks on a shared log runtime axis (Wall-E AMD EPYC 9654 AVX-512 L3 linear-fit
slopes, ``N = 4096..98304``, from ``03_timing/results/walle_comparators_2026-12-16/``):

* **Panel (a):** worst-width mean SNR retention ``R_min(10)`` on the 32,768 paired FRB trials
  (``02_statistics/results/comparators/recovery_summary.csv``).
* **Panel (b):** pinned worst-width relative detection sensitivity
  ``Q_90(T=8) = min_w [A_90,dense(w) / A_90,m(w)]`` at fixed threshold ``T = 8`` with 95% paired
  bootstrap confidence intervals (``02_statistics/results/comparators/sensitivity_summary.csv``)
  and a right-hand axis showing the radio Euclidean survey volume proxy ``Q_90^{3/2}``
  (for flux density ``S ~ L / d^2``).

Plots the operational ``eta_cal = 8, delta = 1`` Kadane banks (``K = 2``, ``K = 1 + 1^(4)``),
Table 2's ``eta = 10, delta = 2`` banks (open diamonds on Panel b showing threshold-coupled
calibration sensitivity, plus ``K = 1``), the lossless bound gate (open star at measured
white-noise end-to-end cost ``0.0993 ns``; no heuristic fallback extrapolation bar), and the
seven representative literature boxcar geometries (``SIGPROC seek``, ``Heimdall``,
``riptide 1..94``, ``Geom. 1.5x (+128)``, ``IGRID IG(1)``, ``BoxDIT``, and ``Dense 1..128``).
"""

from __future__ import annotations

import argparse
import csv
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/kadane_matplotlib")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.ticker import NullFormatter, ScalarFormatter  # noqa: E402

from kadane_core.figure_style import TEXT_WIDTH_IN, apply_rc  # noqa: E402

apply_rc()

SRC = Path(__file__).resolve().parent
REPO = SRC.parents[1]
PUB_RESULTS = SRC.parent / "results"
COMP_STATS = REPO / "02_statistics" / "results" / "comparators"
WALLE_FIT = (
    REPO
    / "03_timing"
    / "results"
    / "walle_comparators_2026-12-16"
    / "linear_fit_table_4096-98304_196608-1048576.csv"
)
FIT_N_MAX = 98304

COLOR_DECIMATED = "#d97706"  # amber squares: decimated boxcars
COLOR_FULL_BOXCAR = "#b3261e"  # red circles: full-offset boxcars
COLOR_KADANE = "#1f5fbf"  # blue diamonds / open star: Kadane K=1, K=2, gate

# (timing_key, stats_method, label, color, marker, ms, mfc, (dx, dy, ha, va, use_arrow))
PANEL_A_SPECS = (
    ("sigproc_seek", "boxcar_sigproc_seek_max128", "SIGPROC seek", COLOR_DECIMATED, "s", 4.1, COLOR_DECIMATED, (2, -9, "center", "top", False)),
    ("igrid_ig1", "boxcar_igrid_ig1_max128", "IGRID IG(1)", COLOR_DECIMATED, "s", 4.1, COLOR_DECIMATED, (6, 0, "left", "center", False)),
    ("astroaccelerate_boxdit", "boxcar_astroaccelerate_boxdit_max128", "BoxDIT", COLOR_DECIMATED, "s", 4.1, COLOR_DECIMATED, (0, -12, "center", "top", True)),
    ("power2", "boxcar_power2_max128", "Heimdall", COLOR_FULL_BOXCAR, "o", 4.1, COLOR_FULL_BOXCAR, (-2, 6, "center", "bottom", False)),
    ("geometric1p5", "boxcar_geometric1p5_max128", "$\\mathtt{riptide}$ 1..94", COLOR_FULL_BOXCAR, "o", 4.1, COLOR_FULL_BOXCAR, (3, -6, "center", "top", False)),
    ("geometric1p5_cap128", "boxcar_geometric1p5_cap128", "Geom. 1.5$\\times$\n(+128)", COLOR_FULL_BOXCAR, "o", 4.1, COLOR_FULL_BOXCAR, (8, -2, "left", "top", True)),
    ("dense128", "boxcar_dense", "Dense 1..128", COLOR_FULL_BOXCAR, "o", 4.1, COLOR_FULL_BOXCAR, (-4, 8, "center", "bottom", False)),
    ("K1", "kadane_K1", "$\\mathcal{K}=1$", COLOR_KADANE, "D", 4.1, COLOR_KADANE, (6, 0, "left", "center", False)),
    ("K1_decimate4", "kadane_K1_decimate4", "$\\mathcal{K}=1+1^{(4)}$\n($\\eta=10$)", COLOR_KADANE, "D", 3.7, "white", (-6, -1, "right", "top", False)),
    ("K2", "kadane_K2", "$\\mathcal{K}=2$ ($\\eta=10$)", COLOR_KADANE, "D", 3.7, "white", (6, -1, "left", "top", False)),
    ("K1_decimate4", "kadane_K1_decimate4_eta8", "$\\mathcal{K}=1+1^{(4)}$\n($\\eta=8$)", COLOR_KADANE, "D", 4.1, COLOR_KADANE, (-6, 1, "right", "bottom", False)),
    ("K2", "kadane_K2_eta8", "$\\mathcal{K}=2$ ($\\eta=8$)", COLOR_KADANE, "D", 4.2, COLOR_KADANE, (6, 1, "left", "bottom", False)),
    ("gate", "kadane_gate", "Gate (white noise)", COLOR_KADANE, "*", 7.2, "white", (12, 8, "center", "bottom", False)),
)

PANEL_B_SPECS = (
    ("sigproc_seek", "boxcar_sigproc_seek_max128", "SIGPROC seek", COLOR_DECIMATED, "s", 4.1, COLOR_DECIMATED, (6, 0, "left", "center", False)),
    ("igrid_ig1", "boxcar_igrid_ig1_max128", "IGRID IG(1)", COLOR_DECIMATED, "s", 4.1, COLOR_DECIMATED, (7, -5, "left", "top", True)),
    ("astroaccelerate_boxdit", "boxcar_astroaccelerate_boxdit_max128", "BoxDIT", COLOR_DECIMATED, "s", 4.1, COLOR_DECIMATED, (0, -13, "center", "top", True)),
    ("power2", "boxcar_power2_max128", "Heimdall", COLOR_FULL_BOXCAR, "o", 4.1, COLOR_FULL_BOXCAR, (-2, 6, "center", "bottom", False)),
    ("geometric1p5", "boxcar_geometric1p5_max128", "$\\mathtt{riptide}$ 1..94", COLOR_FULL_BOXCAR, "o", 4.1, COLOR_FULL_BOXCAR, (3, -6, "center", "top", False)),
    ("geometric1p5_cap128", "boxcar_geometric1p5_cap128", "Geom. 1.5$\\times$\n(+128)", COLOR_FULL_BOXCAR, "o", 4.1, COLOR_FULL_BOXCAR, (7, 7, "left", "bottom", True)),
    ("dense128", "boxcar_dense", "Dense 1..128", COLOR_FULL_BOXCAR, "o", 4.1, COLOR_FULL_BOXCAR, (-4, 8, "center", "bottom", False)),
    ("K1", "kadane_K1", "$\\mathcal{K}=1$", COLOR_KADANE, "D", 4.1, COLOR_KADANE, (6, 0, "left", "center", False)),
    ("K1_decimate4", "kadane_K1_decimate4", "$\\mathcal{K}=1+1^{(4)}$\n($\\eta=10$)", COLOR_KADANE, "D", 3.7, "white", (-6, -1, "right", "top", False)),
    ("K2", "kadane_K2", "$\\mathcal{K}=2$ ($\\eta=10$)", COLOR_KADANE, "D", 3.7, "white", (4, -6, "center", "top", False)),
    ("K1_decimate4", "kadane_K1_decimate4_eta8", "$\\mathcal{K}=1+1^{(4)}$\n($\\eta=8$)", COLOR_KADANE, "D", 4.1, COLOR_KADANE, (-6, 1, "right", "bottom", False)),
    ("K2", "kadane_K2_eta8", "$\\mathcal{K}=2$ ($\\eta=8$)", COLOR_KADANE, "D", 4.2, COLOR_KADANE, (6, 0, "left", "center", False)),
    ("gate", "kadane_gate", "Gate (white noise)", COLOR_KADANE, "*", 7.2, "white", (12, 8, "center", "bottom", False)),
)


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as fh:
        return list(csv.DictReader(fh))


def _read_l3_slopes(path: Path, n_max: int = FIT_N_MAX) -> dict[str, tuple[float, float]]:
    out: dict[str, tuple[float, float]] = {}
    for r in _read_csv(path):
        if int(r["n_max"]) != n_max or not r["method"].endswith("_rs"):
            continue
        key = r["method"].removesuffix("_rs")
        out[key] = (float(r["ns_per_stream_sample"]), float(r["ns_per_stream_sample_err"]))
    return out


def plot_walle_comparators(pdf_path: Path, png_preview: Path | None = None) -> None:
    rec = {r["method"]: r for r in _read_csv(COMP_STATS / "recovery_summary.csv")}
    sens = {r["method"]: r for r in _read_csv(COMP_STATS / "sensitivity_summary.csv")}
    slopes = _read_l3_slopes(WALLE_FIT)

    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(TEXT_WIDTH_IN, 3.15), constrained_layout=True)

    # Panel (a): Worst-width mean SNR retention R_min(10)
    x_lo, x_hi = np.inf, 0.0
    for tkey, method, label, color, marker, ms, mfc, offset in PANEL_A_SPECS:
        x, x_err = slopes[tkey]
        y = float(rec[method]["worst_width_mean_snr_ratio"])
        x_lo, x_hi = min(x_lo, x - x_err), max(x_hi, x + x_err)
        ax_a.errorbar([x], [y], xerr=[[x_err], [x_err]], fmt="none", ecolor=color, elinewidth=0.75, capsize=1.4, zorder=2)
        mec = color if mfc == "white" else "black"
        mew = 0.95 if mfc == "white" else 0.6
        ax_a.plot(
            [x],
            [y],
            linestyle="none",
            marker=marker,
            markersize=ms,
            color=color,
            markerfacecolor=mfc,
            markeredgewidth=mew,
            markeredgecolor=mec,
            zorder=3,
        )
        dx, dy, ha, va, use_arrow = offset
        arrow = {"arrowstyle": "-", "color": "0.55", "lw": 0.5, "shrinkA": 1.2, "shrinkB": 2.5} if use_arrow else None
        ax_a.annotate(
            label,
            (x, y),
            xytext=(dx, dy),
            textcoords="offset points",
            ha=ha,
            va=va,
            fontsize=5.7,
            color="0.15",
            arrowprops=arrow,
            zorder=4,
        )

    # Panel (b): Pinned worst-width relative sensitivity Q_90(T=8) + Q_90^{3/2} right axis
    for tkey, method, label, color, marker, ms, mfc, offset in PANEL_B_SPECS:
        x, x_err = slopes[tkey]
        r = sens[method]
        y = float(r["q90_t8"])
        y_lo = max(0.0, y - float(r["q90_t8_ci95_lo"]))
        y_hi = max(0.0, float(r["q90_t8_ci95_hi"]) - y)
        ax_b.errorbar(
            [x],
            [y],
            xerr=[[x_err], [x_err]],
            yerr=[[y_lo], [y_hi]],
            fmt="none",
            ecolor=color,
            elinewidth=0.75,
            capsize=1.4,
            zorder=2,
        )
        mec = color if mfc == "white" else "black"
        mew = 0.95 if mfc == "white" else 0.6
        ax_b.plot(
            [x],
            [y],
            linestyle="none",
            marker=marker,
            markersize=ms,
            color=color,
            markerfacecolor=mfc,
            markeredgewidth=mew,
            markeredgecolor=mec,
            zorder=3,
        )
        dx, dy, ha, va, use_arrow = offset
        arrow = {"arrowstyle": "-", "color": "0.55", "lw": 0.5, "shrinkA": 1.2, "shrinkB": 2.5} if use_arrow else None
        ax_b.annotate(
            label,
            (x, y),
            xytext=(dx, dy),
            textcoords="offset points",
            ha=ha,
            va=va,
            fontsize=5.4,
            color="0.15",
            arrowprops=arrow,
            zorder=4,
        )

    # Calibration shift: arrow from each Table 2 (eta = 10) bank to its eta = 8 counterpart (panel a's are too short to see).
    for ax, table, col in ((ax_b, sens, "q90_t8"),):
        for tkey, m10, m8 in (("K2", "kadane_K2", "kadane_K2_eta8"), ("K1_decimate4", "kadane_K1_decimate4", "kadane_K1_decimate4_eta8")):
            x = slopes[tkey][0]
            ax.annotate(
                "",
                xy=(x, float(table[m8][col])),
                xytext=(x, float(table[m10][col])),
                arrowprops={"arrowstyle": "-|>", "color": COLOR_KADANE, "lw": 0.8, "mutation_scale": 6, "shrinkA": 2.5, "shrinkB": 2.5},
                zorder=2.5,
            )

    x_left, x_right = 0.54 * x_lo, 1.62 * x_hi
    ticks = [t for t in (0.1, 0.2, 0.5, 1, 2, 5, 10) if x_left <= t <= x_right]
    for ax in (ax_a, ax_b):
        ax.set_xscale("log")
        ax.set_xlim(x_left, x_right)
        ax.set_xticks(ticks)
        ax.xaxis.set_major_formatter(ScalarFormatter())
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set_xlabel("Time per stream-sample [ns]")
        ax.grid(True, which="major", alpha=0.22)

    ax_a.set_ylim(0.815, 1.045)
    ax_a.set_ylabel("Worst-width mean SNR retention $R_{\\min}(10)$")
    ax_a.set_title("(a) Paired SNR retention ($\\eta = 10$)", fontsize=7.5)

    ax_b.set_ylim(0.56, 1.06)
    ax_b.set_ylabel("Worst-width relative sensitivity $Q_{90}$")
    ax_b.set_title("(b) Detection sensitivity (threshold 8)", fontsize=7.5)

    # Radio flux density S ~ L / d^2 -> Euclidean survey volume scales as Q_90^{3/2}
    ax_r = ax_b.twinx()
    ax_r.set_ylim(ax_b.get_ylim())
    r_ticks = [0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 1.00]
    ax_r.set_yticks(r_ticks)
    ax_r.set_yticklabels([f"{t**1.5:.2f}" for t in r_ticks], fontsize=6.5)
    ax_r.set_ylabel("Worst-width Euclidean volume ($Q_{90}^{3/2}$)", fontsize=7.0)

    legend_items = [
        ("Kadane banks", COLOR_KADANE, "D", 4.0, COLOR_KADANE, "black", 0.6),
        ("Table 2 banks ($\\eta=10$)", COLOR_KADANE, "D", 3.7, "white", COLOR_KADANE, 0.9),
        ("Kadane gate (white noise)", COLOR_KADANE, "*", 6.4, "white", COLOR_KADANE, 0.9),
        ("Full-offset boxcar", COLOR_FULL_BOXCAR, "o", 4.0, COLOR_FULL_BOXCAR, "black", 0.6),
        ("Decimated boxcar", COLOR_DECIMATED, "s", 4.0, COLOR_DECIMATED, "black", 0.6),
    ]
    for lbl, col, mk, ms, mfc, mec, mew in legend_items:
        ax_b.plot(
            [],
            [],
            linestyle="none",
            marker=mk,
            markersize=ms,
            color=col,
            markerfacecolor=mfc,
            markeredgecolor=mec,
            markeredgewidth=mew,
            label=lbl,
        )
    ax_b.legend(loc="lower right", frameon=True, fontsize=5.3)

    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(pdf_path)
    if png_preview is not None:
        png_preview.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(png_preview, dpi=250)
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=PUB_RESULTS / "fig_walle_comparators.pdf")
    parser.add_argument("--png-preview", type=Path, default=None)
    args = parser.parse_args()
    plot_walle_comparators(args.out, args.png_preview)
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
