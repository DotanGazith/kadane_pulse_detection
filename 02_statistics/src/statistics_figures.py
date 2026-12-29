"""The two statistics figures used by the manuscript."""

from __future__ import annotations

import csv
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/kadane_matplotlib")

import matplotlib.pyplot as plt
import numpy as np

from kadane_core.figure_style import COLUMN_WIDTH_IN, apply_rc
from kadane_core.noise_floor import dilution_edge_typical, served_width_curves
from statistics_calibration import RectangularCalibration, figure_bias_set
from statistics_config import snr_index

apply_rc()  # MNRAS type sizes; both figures are drawn at final column width

# the row labels of the manuscript's bank table (tab:banks, author 2026-09-30), shared by both result figures
_BOXCAR_LABELS = {
    "boxcar_power2_max128": "$\\mathtt{Heimdall}$",
    "boxcar_consecutive_max32": "Consecutive boxcar ($\\leq 32$ widths)",
    "boxcar_power2_decimate_max128": "Power-of-two boxcar, decimated",
    "boxcar_geometric1p5_max128": "Geometric boxcar ($\\mathtt{riptide}$)",
    "boxcar_sigproc_seek_max128": "$\\mathtt{SIGPROC}$ $\\mathtt{seek}$",
    "boxcar_geometric1p5_cap128": "Geometric $1.5\\times$",
}
_BOXCAR_COLORS = {  # fixed per bank, so a bank keeps its colour whichever others are drawn
    "boxcar_power2_max128": "tab:red",
    "boxcar_consecutive_max32": "tab:orange",
    "boxcar_power2_decimate_max128": "tab:brown",
    "boxcar_geometric1p5_max128": "#d95f02",  # Dark2 orange (2026-10-11), apart from the reds and tab:orange
    "boxcar_sigproc_seek_max128": "tab:brown",  # in the decimated scan's place since 2026-12-21
    "boxcar_geometric1p5_cap128": "#d95f02",  # in riptide's place since 2026-12-21
}
# the decimated Kadane banks, by factor: a colour family apart from the viridis K banks
_DECIMATED_COLORS = {2: "#e7298a", 3: "#7570b3", 4: "#1b9e77"}
# the banks of the bank-recovery figure, drawn in this order, the order of Table 2. Since 2026-12-21 (author) the
# boxcar comparators are those of Appendix G's Fig. G1: Heimdall's power-of-two bank, SIGPROC seek's half-shifted
# power-of-two scan and the geometric 1.5x bank capped at 128 (they replace the aligned decimated scan and
# riptide's 1..94 bank). Their curves come from the paired comparator run
# (``statistics_comparators.py`` -> ``results/comparators/recovery_per_width.csv``), on the trials of the pipeline.
FIGURE_BANKS = (
    "boxcar_power2_max128",
    "boxcar_sigproc_seek_max128",
    "boxcar_geometric1p5_cap128",
    "kadane_K1",
    "kadane_K2",
    "kadane_K1_decimate4",
)


def plot_calibration(calibration: RectangularCalibration, path: Path) -> None:
    """Single-bias success map at the design SNR with that SNR's ``K = FIGURE_K`` bank.

    Each selected bias is drawn as a bar spanning the widths of its bucket, with a circle at
    the bucket's geometric centre. The guide curves are the estimates of the manuscript's
    Appendix B drawn over the measurement they estimate, not fitted to it: dashed, the
    served-width crossings ``w_-(b)`` and ``w_+(b)`` of the served-range equation on the
    analytic noise floor (:func:`kadane_core.noise_floor.served_width_curves`); dotted, the
    dilution edge ``b = u_* / sqrt(w)`` below which the window Kadane returns, extended at its
    expected size over the neighbouring noise, falls short of the success tolerance
    (:func:`kadane_core.noise_floor.dilution_edge_typical`; the typical value since 2026-09-29,
    author choice, was the 0.1-failure level of the full law).
    """
    snr_design = calibration.config.design_snr
    table = calibration.success_cube[:, snr_index(calibration.snr_grid, snr_design), :]
    selected = figure_bias_set(calibration)
    widths = calibration.width_grid
    biases = calibration.bias_grid.astype(np.float64)
    w_minus, w_plus = served_width_curves(snr_design, biases, n_samples=calibration.config.nbins)
    u_star = dilution_edge_typical(snr_design, calibration.config.margin(snr_design))

    fig, ax = plt.subplots(figsize=(COLUMN_WIDTH_IN, 2.75), constrained_layout=True)
    mesh = ax.pcolormesh(
        widths,
        calibration.bias_grid,
        table.T,
        shading="nearest",
        vmin=0.0,
        vmax=1.0,
        cmap="viridis",
    )
    ax.set_xscale("log")
    mesh_xlim = (
        ax.get_xlim()
    )  # the mesh spans this; the guide curves leave it and must not widen it
    ax.set_yscale("log")
    fig.colorbar(mesh, ax=ax, label=r"Single-bias success rate $R(w,b)$", pad=0.02)
    ax.set_ylim(float(calibration.bias_grid.min()), float(calibration.bias_grid.max()))
    ax.set_xlabel(r"Injected box width $w$ [bins]")
    ax.set_ylabel(r"Kadane bias $b$")

    # the estimates of Section 2.3: a bias serves the widths between its two crossings, and
    # below the dilution edge the extension of the returned window costs the tolerance
    curve_style = {"color": "crimson", "linewidth": 1.5, "zorder": 3}
    ax.plot(
        w_plus,
        biases,
        linestyle="--",
        **curve_style,
        label="noise-floor limits",
    )
    ax.plot(w_minus, biases, linestyle="--", **curve_style)
    ax.plot(
        (u_star / biases) ** 2,
        biases,
        linestyle=":",
        **curve_style,
        label="dilution edge",
    )
    ax.set_xlim(*mesh_xlim)

    # bars span each bucket on the log axis with half-cell margins
    for (start, end), bias in zip(selected["ranges"], selected["biases"], strict=True):
        left = (
            widths[start] / np.sqrt(2.0)
            if start == 0
            else np.sqrt(widths[start] * widths[start - 1])
        )
        right = (
            widths[end] * np.sqrt(2.0)
            if end == len(widths) - 1
            else np.sqrt(widths[end] * widths[end + 1])
        )
        ax.hlines(bias, left, right, color="white", linewidth=1.8)
        ax.hlines(bias, left, right, color="black", linewidth=0.6)
    ax.scatter(
        [np.sqrt(widths[start] * widths[end]) for start, end in selected["ranges"]],
        selected["biases"],
        color="white",
        edgecolor="black",
        linewidth=0.5,
        s=22,
        label=rf"Kadane $\mathcal{{K}}={len(selected['biases'])}$ bank",
    )
    ax.legend(loc="upper right", frameon=True)
    fig.savefig(path)
    plt.close(fig)


def _bank_style(name: str, kadane_colors: dict[str, object]) -> tuple[dict[str, object], str]:
    """Line style and legend label of one bank, from its name (``kadane_K{k}``, ``kadane_K1_decimate{f}``
    or a boxcar bank)."""
    if name.startswith("kadane_K1_decimate"):
        factor = int(name.removeprefix("kadane_K1_decimate"))
        return ({"color": _DECIMATED_COLORS.get(factor, "0.4"), "linewidth": 1.1},
                rf"Kadane $\mathcal{{K}}=1+1^{{({factor})}}$")
    if name.startswith("kadane_K"):
        return ({"color": kadane_colors[name], "linewidth": 1.1},
                rf"Kadane $\mathcal{{K}}={int(name.removeprefix('kadane_K'))}$")
    # every line solid (author, 2026-09-29)
    return ({"linewidth": 1.0, "color": _BOXCAR_COLORS.get(name, "0.4")},
            _BOXCAR_LABELS.get(name, name.replace("boxcar_", "boxcar ")))


def draw_bank_recovery(
    curves: list[tuple[str, np.ndarray, np.ndarray, np.ndarray]],
    path: Path,
    *,
    snr_inj: float,
    threshold: float,
    recovery_offset: float = 0.02,
    recovery_ylim: tuple[float, float] = (0.3, 1.005),  # (0.8, 1.005) before 2026-10-04 (author: show the decimated scan)
) -> None:
    """Recovery fraction (top) and paired SNR ratio (bottom) versus width at one injected SNR.

    ``curves`` holds ``(bank name, widths, recovery fraction, mean SNR / dense SNR)`` per bank, drawn in that
    order. Successive top-row curves are shifted up by ``recovery_offset``, each with a faint solid line of its
    colour at its own recovery-1 level, so curves that all sit at 1 stay distinguishable. One legend serves both
    panels; it sits below the panels. Drawn at MNRAS column width, so the type sizes of
    :mod:`kadane_core.figure_style` are the printed sizes.
    """
    kadane_names = [name for name, *_ in curves if name.startswith("kadane_K") and "decimate" not in name]
    kadane_colors = dict(
        zip(kadane_names, plt.cm.viridis(np.linspace(0.1, 0.9, max(1, len(kadane_names)))), strict=False)
    )
    fig, (ax_top, ax_bottom) = plt.subplots(
        2,
        1,
        figsize=(COLUMN_WIDTH_IN, 5.3),
        sharex=True,
        sharey="row",
        constrained_layout=True,
    )
    for n_top, (name, widths, recovery, ratio) in enumerate(curves):
        style, label = _bank_style(name, kadane_colors)
        offset = recovery_offset * n_top
        if recovery_offset:
            ax_top.axhline(1.0 + offset, color=style["color"], linewidth=0.6, alpha=0.35, zorder=0)
        ax_top.plot(widths, recovery + offset, **style)
        ax_bottom.plot(widths, ratio, label=label, **style)
    n_top = len(curves)

    ax_top.set_title(rf"Injected SNR $\eta={float(snr_inj):g}$; success: SNR $\geq {threshold:g}$")
    ax_top.set_xscale("log")
    ax_bottom.set_xlabel("Injected box width [bins]")
    ax_bottom.axhline(1.0, color="0.6", linewidth=0.6, zorder=0)
    ax_bottom.set_ylabel("Mean SNR / dense SNR (paired)")
    if recovery_offset:
        ax_top.set_ylabel(f"Recovery fraction (+{recovery_offset:g} per curve)")
        ax_top.set_ylim(recovery_ylim[0], recovery_ylim[1] + recovery_offset * max(n_top - 1, 0))
    else:
        ax_top.set_ylabel("Recovery fraction")
        ax_top.set_ylim(*recovery_ylim)
    fig.legend(
        *ax_bottom.get_legend_handles_labels(),
        loc="outside lower center",
        ncol=2,
        frameon=False,
        columnspacing=0.6,
        handlelength=1.4,
        handletextpad=0.4,  # 7 pt; fits the table labels in two columns
    )
    lo = min(line.get_ydata().min() for line in ax_bottom.get_lines() if len(line.get_ydata()) > 2)
    ax_bottom.set_ylim(min(lo, 0.8) - 0.04, max(1.012, ax_bottom.get_ylim()[1]))
    fig.savefig(path)
    plt.close(fig)


def plot_bank_recovery_csv(
    per_width: Path,
    path: Path,
    *,
    snr_inj: float,
    threshold: float,
    shown_banks: tuple[str, ...] = FIGURE_BANKS,
) -> None:
    """:func:`draw_bank_recovery` from the per-width CSV of the paired comparator run (Fig. 2 since 2026-12-21).

    ``statistics_comparators.py`` runs the trials of :func:`statistics_recovery.run_width_bank_comparison`
    (same seed) and reproduces the pipeline's banks identically, so its rows hold the Kadane banks too.
    """
    rows = list(csv.DictReader(per_width.open(newline="")))
    curves = []
    for name in shown_banks:
        cells = sorted((r for r in rows if r["method"] == name), key=lambda r: int(r["width"]))
        if not cells:
            raise ValueError(f"bank {name} not in {per_width}")
        curves.append((
            name,
            np.array([float(r["width"]) for r in cells]),
            np.array([float(r["recovery_fraction"]) for r in cells]),
            np.array([float(r["mean_snr_ratio"]) for r in cells]),
        ))
    # the lowest curve since 2026-12-21 is Kadane K = 1 at w = 1 (0.58), so the panel starts at 0.5
    draw_bank_recovery(curves, path, snr_inj=snr_inj, threshold=threshold, recovery_ylim=(0.5, 1.005))
