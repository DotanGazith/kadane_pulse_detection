#!/usr/bin/env python
"""Pedagogical figures for the manuscript (rectangular pulses only).

* ``fig_bias_geometry.pdf`` -- the widths one bias serves: in the (width, sum) plane the detection
  threshold ``S = eta * sqrt(w)`` is concave and a bias ``b`` compares intervals along lines of
  equal ``S - b*w`` (drawn faint). The typical biased maximum of a signal-free stream, ``c(b)``,
  makes ``S = b*w + c`` the effective threshold of the biased search; a pulse at SNR ``eta`` is
  usually returned only between the two crossings of that line with the curve. The second
  estimate is drawn too: the dilution edge, below which a box extended by the expected extension
  of the returned window (``1/b^2`` samples carrying ``2/b`` of sum, Appendix B) re-scores under
  ``eta - delta``. The manuscript's Fig. B1 (Appendix B) since 2026-09-29. One column wide, one
  panel; drawn in the FRB scenario, the only one the paper
  shows, for the fixed bias ``GEOMETRY_BIAS``, at which both narrow limits lie below one sample and
  the wide crossing falls inside the calibrated range, where the width axis stops.
* ``fig_worked_example.pdf`` -- one noisy stream with an injected box: the biased running sums
  for a matched, a too-small and a too-large bias, and the windows each returns versus the
  dense boxcar optimum.
* ``fig_dilution_edge.pdf`` -- the dilution edge ``u_*`` against the threshold (the manuscript's
  Fig. C1 until 2026-09-29, when the author removed it; still drawn)
  ``eta`` at the paper's tolerance, with the extension at its expected size (the root of the
  appendix equation) and under the law of the extension integrated exactly
  (``kadane_core.noise_floor``); analytic throughout, no calibration input.

Imports only ``kadane_core``; the calibrated banks are read from the statistics results CSV
(run ``02_statistics/src/make_figures.py`` first) -- the same cross-area *results* dependency
that ``assemble_figures.py`` already has. Banks are calibrated per injected SNR; the worked
example uses the widest-bucket bias of the ``EXAMPLE_K`` bank calibrated at its injected SNR,
while the geometry figure uses the fixed bias ``GEOMETRY_BIAS`` at its threshold ``ETA``. The
estimates of the geometry figure are analytic, on ``N_SAMPLES``-sample streams, the stream
length of the calibration (Section 3 of the manuscript).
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
from matplotlib.ticker import NullFormatter, ScalarFormatter  # noqa: E402
import numpy as np  # noqa: E402

from kadane_core import (  # noqa: E402
    generate_consecutive_width_trials,
    kadane_one,
    single_pulse_snr_prefix,
)
from kadane_core.figure_style import COLUMN_WIDTH_IN, apply_rc  # noqa: E402
from kadane_core.noise_floor import (  # noqa: E402
    DILUTION_LEVEL,
    N_SAMPLES,
    analytic_noise_floor,
    dilution_edge_curve,
    dilution_edge_typical,
    served_widths,
)

apply_rc()  # MNRAS type sizes; both figures are drawn at their final width

SRC = Path(__file__).resolve().parent
REPO = SRC.parents[1]
PUB_RESULTS = SRC.parent / "results"
STATS_BUCKETS = REPO / "02_statistics" / "results" / "bias_bucket_selection.csv"

ETA = 10.0  # threshold of the geometry figure: the FRB scenario (the paper shows only FRB since 2026-09-29)
GEOMETRY_BIAS = 1.2  # bias of the geometry figure (author choice 2026-09-29; 0.4 at PSR, 0.2 before): at FRB
# the noise-floor crossings are at w ~ 0.08 and ~ 65 and the dilution edge at w ~ 0.5, so the bias serves
# every width up to the wide crossing, which lies inside the calibrated range
GEOMETRY_W_MAX = 128  # width axis of the geometry figure: the calibrated range
GEOMETRY_AXIS_MARGIN = (
    1.12  # with --bias the axes scale to the wide crossing by this factor
)
GEOMETRY_TICKS = (1, 2, 3, 5, 10, 20, 30, 50, 100, 200, 300, 500)  # labelled decades of the log axes
# stream length of the analytic floor: kadane_core.noise_floor, shared with the statistics
# calibration figure so both figures draw the same estimate
EXAMPLE_SNR = 10.0  # injected SNR of the worked example: the FRB scenario (PSR, 5, until 2026-10-04)
DILUTION_DELTA = 2.0  # success tolerance of the FRB scenario, the scenario of Fig. 1
DILUTION_ETAS = np.arange(
    3.0, 12.01, 0.25
)  # threshold axis of the dilution-edge figure
# the scenarios the paper shows (name, eta, delta), each marked on the curve of its own tolerance
DILUTION_SCENARIOS = (("FRB", 10.0, 2.0),)
DILUTION_COLORS = {1.0: "crimson", 2.0: "tab:blue"}
EXAMPLE_K = (
    3  # its matched bias is the widest-bucket bias of this bank (Table 1 lists K <= 3)
)
W_MAX = 128


def load_bank(
    snr_inj: float, k: int, path: Path = STATS_BUCKETS
) -> tuple[np.ndarray, list[tuple[int, int]], str]:
    """Return (biases, width buckets, source label) of the ``k``-bias bank calibrated at ``snr_inj``."""
    if not path.exists():
        msg = f"{path} missing: run 02_statistics/src/make_figures.py first (or `make figures`)"
        raise FileNotFoundError(msg)
    rows = [
        r
        for r in csv.DictReader(path.open())
        if int(r["k"]) == k and abs(float(r["snr_inj"]) - snr_inj) < 1e-9
    ]
    if not rows:
        msg = f"no K={k} bank calibrated at snr_inj={snr_inj} in {path}"
        raise RuntimeError(msg)
    rows.sort(key=lambda r: int(r["bucket_index"]))
    biases = np.asarray([float(r["selected_bias"]) for r in rows])
    buckets = [(int(r["width_start"]), int(r["width_end"])) for r in rows]
    return (
        biases,
        buckets,
        f"02_statistics/results/bias_bucket_selection.csv, K={k} calibrated at SNR {snr_inj:g}",
    )


def plot_bias_geometry(
    bias: float,
    source: str,
    path: Path,
    *,
    eta: float = ETA,
    w_max: float | None = GEOMETRY_W_MAX,
    delta: float = DILUTION_DELTA,
) -> None:
    """One column-width panel: the SNR threshold curve, the lines of equal biased score of one
    bias, the line through the typical noise maximum whose crossings bound the served widths, and
    the dilution edge below which the expected extension drags a box under ``eta - delta``.

    ``w_max=None`` scales the width axis to the wide crossing, so the panel follows the bias."""
    floor = analytic_noise_floor(bias)
    served = served_widths(eta, bias, floor)
    if served is None:
        msg = f"bias {bias} clears the SNR-{eta} curve at N={N_SAMPLES}: no served widths to draw"
        raise RuntimeError(msg)
    w_lo, w_hi = served
    fixed_axis = w_max is not None
    if w_max is None:
        w_max = GEOMETRY_AXIS_MARGIN * w_hi

    # the second estimate, in this plane (Appendix B, the extension at its expected size): the
    # window returned for a box of width w and sum S reaches 1/b^2 samples over the noise beside
    # it and picks up 2/b of sum, so it re-scores at (S + 2/b) / sqrt(w + 1/b^2). The dilution
    # edge is where that equals eta - delta; below it the returned window falls under the
    # detection level. On S = eta sqrt(w) this is the appendix's criterion in u = b sqrt(w).
    u_typ = dilution_edge_typical(eta, delta)
    w_dil = float((u_typ / bias) ** 2)
    w_start = max(w_lo, w_dil)  # the binding narrow limit of the two estimates
    print(
        f"geometry figure: bank source {source}; b={bias:.3f}, c(b)={floor:.2f} "
        f"(scatter 1/(2b) = {0.5 / bias:.2f}, not drawn); crossings {w_lo:.1f}-{w_hi:.1f}; "
        f"dilution edge (expected extension) u={u_typ:.2f} at w={w_dil:.2f}; "
        f"served widths {w_start:.1f}-{w_hi:.1f}"
    )

    color = "tab:green"
    fig, ax = plt.subplots(figsize=(COLUMN_WIDTH_IN, 2.6), constrained_layout=True)
    # both axes are logarithmic, so the corner is set by the narrowest box the panel shows
    w_min = 1.0 if fixed_axis else min(1.0, w_start / GEOMETRY_AXIS_MARGIN)
    s_min = 0.6 * eta * np.sqrt(w_min)  # 3 at the manuscript's axis
    s_max = float(
        np.ceil(GEOMETRY_AXIS_MARGIN * eta * np.sqrt(w_max))
    )  # 50 at the manuscript's axis
    w = np.logspace(np.log10(w_min), np.log10(w_max), 600)

    # lines of equal S - b*w on either side of the noise line: what the bias compares along.
    # Their intercepts are multiples of the floor, so none of them turns negative on the log axes.
    for factor in (1.5, 2.5, 4.0):
        ax.plot(
            w,
            bias * w + factor * floor,
            color=color,  # the noise line's green, faint: lines of the same slope b
            linewidth=0.6,
            alpha=0.35,
            zorder=1,
        )
    s_dil = (eta - delta) * np.sqrt(w + 1.0 / bias**2) - 2.0 / bias
    # plotted in legend order: threshold, noise line, dilution edge
    ax.plot(
        w,
        eta * np.sqrt(w),
        color="black",
        linewidth=1.4,
        label="SNR threshold",
        zorder=3,
    )
    ax.plot(
        w,
        bias * w + floor,
        color=color,
        linewidth=1.2,
        label="noise effective threshold",
        zorder=2,
    )
    ax.plot(
        w,
        s_dil,
        color="crimson",
        linewidth=1.0,
        zorder=2,
        label="diluted signal limit",
    )
    # the noise-floor crossings that fall inside the panel (green) and, where it binds, the
    # dilution crossing (crimson); a crossing beyond the axis is named in the bar label instead
    inside = [w for w in (w_lo, w_hi) if w_min <= w <= w_max]
    ax.scatter(
        inside,
        [eta * np.sqrt(w) for w in inside],
        color=color,
        edgecolor="black",
        s=18,
        zorder=4,
    )
    if w_dil > w_lo and w_min <= w_dil <= w_max:
        ax.scatter(
            [w_dil],
            [eta * np.sqrt(w_dil)],
            color="crimson",
            edgecolor="black",
            s=18,
            zorder=4,
        )
    bar_y = s_min * (s_max / s_min) ** 0.035
    # a narrow limit below the axis is shown at the axis: no box is narrower than the panel's first width
    bar_start = max(w_start, w_min)
    ax.hlines(bar_y, bar_start, min(w_hi, w_max), color=color, linewidth=3.0, zorder=3)
    # a crossing beyond the axis goes on a second line so the label stays inside the panel
    served = (
        f"{bar_start:.1f}–{w_hi:.0f}"
        if w_hi <= w_max
        else f"{bar_start:.1f}–{w_max:g}\n(wide crossing at {w_hi:.0f})"
    )
    ax.annotate(
        f"widths served: {served}",
        (bar_start, bar_y),
        xytext=(3, 4),
        textcoords="offset points",
        ha="left",
        va="bottom",
        fontsize=7,
        color="0.25",
    )
    ax.set_xlim(w_min, w_max)
    ax.set_ylim(s_min, s_max)
    ax.set_xscale("log")
    ax.set_yscale("log")
    # plain numbers on the log axes; two labelled decades would not be readable
    for axis, (lo, hi) in ((ax.xaxis, (w_min, w_max)), (ax.yaxis, (s_min, s_max))):
        axis.set_ticks([t for t in GEOMETRY_TICKS if lo <= t <= hi])
        axis.set_major_formatter(ScalarFormatter())
        axis.set_minor_formatter(NullFormatter())
    ax.set_xlabel("Interval width $w$ [bins]")
    ax.set_ylabel("Interval sum $S$")
    # the faint lines of equal S - bw carry no legend entry
    ax.legend(loc="upper left", frameon=True)
    fig.savefig(path)
    plt.close(fig)


def kadane_running_sum(signal: np.ndarray, bias: float) -> tuple[np.ndarray, int, int]:
    """Numpy trace of ``kadane_one``: running biased sum with resets; returns (trace, start, width)."""
    trace = np.empty(len(signal), dtype=np.float64)
    cur = 0.0
    best = -np.inf
    tmp_start = 0
    start = end = 0
    for i, value in enumerate(signal.astype(np.float64)):
        cur += value - bias
        trace[i] = cur
        if cur > best:
            best, start, end = cur, tmp_start, i
        if cur < 0.0:
            cur = 0.0
            tmp_start = i + 1
    width = end - start + 1
    _, w_ref, start_ref = kadane_one(
        np.ascontiguousarray(signal, dtype=np.float32), float(bias)
    )
    if (start, width) != (start_ref, w_ref):
        msg = (
            f"trace disagrees with kadane_one: {(start, width)} vs {(start_ref, w_ref)}"
        )
        raise RuntimeError(msg)
    return trace, start, width


def _fmt_bias(bias: float) -> str:
    """Two decimals with trailing zeros dropped: 0.453534 -> '0.45', 2.5 -> '2.5'."""
    return f"{bias:.2f}".rstrip("0").rstrip(".")


def plot_worked_example(
    path: Path,
    *,
    nbins: int = 256,
    width: int = 16,
    snr_inj: float = 7.0,
    seed: int = 7,
    matched_bias: float,
    small_bias: float = 0.05,
    large_bias: float = 2.5,
) -> None:
    """Stream + box, biased running sums for three biases, and the returned windows."""
    rng = np.random.default_rng(seed)
    signal = rng.standard_normal(nbins).astype(np.float32)
    start_true = int(rng.integers(0, nbins - width + 1))
    # as in the statistics area: the amplitude is set after the noise draw so that the box
    # interval's boxcar SNR is exactly snr_inj for this realization
    box_noise_sum = float(
        np.sum(signal[start_true : start_true + width], dtype=np.float64)
    )
    amplitude = (snr_inj * np.sqrt(width) - box_noise_sum) / width
    signal[start_true : start_true + width] += np.float32(amplitude)
    print(
        f"worked example: w={width}, snr_inj={snr_inj:g}, amplitude A={amplitude:.3f} (nominal {snr_inj / np.sqrt(width):.3f})"
    )
    t = np.arange(nbins)

    dense = generate_consecutive_width_trials(W_MAX)
    snr_box, w_box, s_box = single_pulse_snr_prefix(signal, dense)

    cases = [
        (matched_bias, "matched bias", "tab:green"),
        (small_bias, "too small", "tab:orange"),
        (large_bias, "too large", "tab:red"),
    ]
    fig, axes = plt.subplots(
        3,
        1,
        figsize=(COLUMN_WIDTH_IN, 4.6),
        sharex=True,
        constrained_layout=True,
        gridspec_kw={"height_ratios": [1.0, 1.4, 0.9]},
    )
    ax_sig, ax_run, ax_bar = axes

    ax_sig.plot(t, signal, color="0.25", linewidth=0.6)
    ax_sig.axvspan(
        start_true - 0.5,
        start_true + width - 0.5,
        color="tab:blue",
        alpha=0.18,
        label=rf"injected box: $w={width}$, $A={amplitude:.2f}$, SNR $={snr_inj:g}$",
    )
    ax_sig.axhline(0.0, color="black", linewidth=0.5)
    ax_sig.set_ylim(
        top=float(signal.max()) + 2.2
    )  # room for the legend above the stream
    ax_sig.set_ylabel("$x_t$")
    ax_sig.legend(loc="upper right", frameon=True)
    ax_sig.set_title("(a) Stream with one injected box")

    bars: list[tuple[str, int, int, float, str]] = [
        (
            "true box",
            start_true,
            width,
            float(signal[start_true : start_true + width].sum()) / np.sqrt(width),
            "tab:blue",
        ),
        ("dense boxcar", int(s_box), int(w_box), float(snr_box), "black"),
    ]
    for bias, label, color in cases:
        trace, s_k, w_k = kadane_running_sum(signal, bias)
        snr_k = float(signal[s_k : s_k + w_k].sum()) / np.sqrt(w_k)
        ax_run.plot(
            t,
            trace,
            color=color,
            linewidth=0.9,
            label=rf"$b={_fmt_bias(bias)}$ ({label}): $w={w_k}$, SNR $={snr_k:.2f}$",
        )
        ax_run.axvspan(s_k - 0.5, s_k + w_k - 0.5, color=color, alpha=0.10, linewidth=0)
        bars.append((f"Kadane $b={_fmt_bias(bias)}$", s_k, w_k, snr_k, color))
    ax_run.axhline(0.0, color="black", linewidth=0.5)
    ax_run.set_ylabel(r"Running sum of $x_t-b$")
    ax_run.legend(loc="upper left", frameon=True)
    ax_run.set_title("(b) Biased running sums with Kadane's reset")
    peak = max(
        line.get_ydata().max()
        for line in ax_run.get_lines()
        if len(line.get_ydata()) > 2
    )
    ax_run.set_ylim(
        top=1.6 * max(1.0, float(peak))
    )  # room for the legend above the traces

    for i, (label, s, w, snr, color) in enumerate(bars):
        y = len(bars) - 1 - i
        ax_bar.barh(y, w, left=s - 0.5, height=0.6, color=color, alpha=0.7)
        text = f"{label}: SNR {snr:.2f}"
        if (
            s + w > 0.55 * nbins
        ):  # window in the right part of the stream: label on its left
            ax_bar.text(s - 3, y, text, va="center", ha="right", fontsize=7.0)
        else:
            ax_bar.text(s + w + 2, y, text, va="center", ha="left", fontsize=7.0)
    ax_bar.set_yticks([])
    ax_bar.set_xlim(-0.5, nbins - 0.5)
    ax_bar.set_xlabel("Sample $t$")
    ax_bar.set_title("(c) Returned windows, re-scored with $S/\\sqrt{w}$")
    fig.savefig(path)
    plt.close(fig)


def plot_dilution_edge(path: Path) -> None:
    """Appendix figure: the dilution edge ``u_*`` (``b = u_* / sqrt(w)``) against the threshold.

    For the tolerance of each scenario, two curves: the root of the expected-size criterion
    (manuscript equation (dilution_typical)) and the bias at which the law of the extension,
    integrated exactly, keeps the success rule with probability ``DILUTION_LEVEL``. Both are
    analytic; nothing from the calibration enters. Each scenario is marked on its own curve.
    """
    etas = DILUTION_ETAS
    fig, ax = plt.subplots(figsize=(COLUMN_WIDTH_IN, 2.0), constrained_layout=True)
    for name, eta_mark, delta in DILUTION_SCENARIOS:
        color = DILUTION_COLORS[delta]
        typical = np.array([dilution_edge_typical(float(eta), delta) for eta in etas])
        full = dilution_edge_curve(etas, delta)
        u = float(np.interp(eta_mark, etas, full))
        print(
            f"dilution edge, {name} (eta={eta_mark:g}, delta={delta:g}): u*={u:.2f} "
            f"(expected size: {dilution_edge_typical(eta_mark, delta):.2f})"
        )
        ax.plot(
            etas,
            full,
            color=color,
            linewidth=1.2,
            label=rf"$\delta={delta:g}$: exact law, $P_{{\rm success}}={DILUTION_LEVEL:g}$",
        )
        ax.plot(
            etas,
            typical,
            color=color,
            linewidth=1.0,
            linestyle="--",
            label=rf"$\delta={delta:g}$: expected extension size",
        )
        ax.scatter([eta_mark], [u], color=color, edgecolor="black", linewidth=0.5, s=18, zorder=3)
        ax.annotate(
            f"{name}, {u:.2f}",
            (eta_mark, u),
            xytext=(0, 5),
            textcoords="offset points",
            ha="center",
            fontsize=7,
        )
    ax.set_xlabel(r"Threshold $\eta$")
    ax.set_ylabel(r"Dilution edge $u_*=b\sqrt{w}$")
    ax.set_xlim(etas.min(), etas.max())
    ax.set_ylim(0.0, None)
    ax.legend(loc="upper left", frameon=True, fontsize=6)
    fig.savefig(path)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--bias",
        type=float,
        default=None,
        help="draw only the geometry panel for this bias, to --out, leaving the manuscript "
        "figures alone; the axes scale to its wide crossing unless --w-max is given",
    )
    parser.add_argument(
        "--eta",
        type=float,
        default=ETA,
        help=f"threshold of the geometry panel (default {ETA:g})",
    )
    parser.add_argument(
        "--w-max", type=float, default=None, help="width axis of the --bias panel"
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="output file for --bias (.pdf or .png; default results/fig_bias_geometry_b<bias>.pdf)",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    PUB_RESULTS.mkdir(parents=True, exist_ok=True)
    if args.bias is not None:
        out = args.out or PUB_RESULTS / f"fig_bias_geometry_b{args.bias:g}.pdf"
        plot_bias_geometry(
            args.bias, "command line", out, eta=args.eta, w_max=args.w_max
        )
        print(f"wrote {out}")
        return 0
    example_biases, _, _ = load_bank(EXAMPLE_SNR, EXAMPLE_K)
    geometry = PUB_RESULTS / "fig_bias_geometry.pdf"
    example = PUB_RESULTS / "fig_worked_example.pdf"
    dilution = PUB_RESULTS / "fig_dilution_edge.pdf"
    plot_bias_geometry(GEOMETRY_BIAS, "GEOMETRY_BIAS (fixed, not a calibrated bank)", geometry)
    plot_worked_example(
        example, snr_inj=EXAMPLE_SNR, matched_bias=float(example_biases[-1])
    )
    plot_dilution_edge(dilution)
    for path in (geometry, example, dilution):
        print(f"wrote {path.relative_to(REPO)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
