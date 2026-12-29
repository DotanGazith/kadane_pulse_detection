#!/usr/bin/env python
"""Figures and tables from the optimized-kernel sweep, ``03_timing/results/sweep_optimized.csv``.

Read-only with respect to the CSV. For every cell (kernel, boundary, precision, layout, stream
count, stream length) the newest run is taken and the author's acceptance rule applied: the middle
four of the ten repeats of the attempt that passed (or of the last attempt) must agree within 10 %,
and the cell's value is their mean. Costs are in nanoseconds per stream-sample and are also quoted
as multiples of the reference, batched K = 1 (the float32 interleaved Kadane pass, linear).

Writes ``timing_table.csv`` (every cell; it feeds Table 4 and the manuscript's Fig. 4, drawn by
``04_publication/src/make_cost_recovery.py``), ``fig_timing_cost.pdf`` (cost against passes at the
adopted precision; an area figure since 2026-09-28), ``fig_timing_scaling.pdf`` (cost against N) and
``timing_summary.md``.
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
from collections import defaultdict
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/kadane_matplotlib")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from kadane_core.figure_style import COLUMN_WIDTH_IN
from kadane_core.figure_style import RC as MNRAS_RC

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent / "results"
CSV_PATH = RESULTS / "sweep_optimized.csv"
sys.path.insert(0, str(HERE))
from benchmark_optimized import accepted  # noqa: E402

TABLE_N = [2**18, 2**20]
COST_N_MIN = 2**14
ADOPTED = {"kadane": "float32", "boxcar": "float32"}  # 02_statistics/results/precision_check.csv
REFERENCE = ("kadane", "K1", "linear", "float32", "interleaved")  # batched K = 1
DENSE = "dense128"

COLOR_BOXCAR = "#b3261e"
COLOR_KADANE = "#1f5fbf"
COLOR_DECIMATED = "#1b9e77"
BOXCAR_LABEL = {"power2": "power-of-two", "consecutive32": "consecutive", "dense128": "dense", "decimated_power2": "power-of-two,\ndecimated"}

Key = tuple[str, str, str, str, str, int, int]  # family, method, boundary, precision, layout, n_streams, n_bins


def load_cells(csv_path: Path = CSV_PATH) -> dict[Key, dict[str, object]]:
    """Per cell of the newest run: the repeats of the deciding attempt and the rule's verdict.

    A cell is a kernel, boundary, precision, layout and stream length; its newest run decides,
    whatever the block's stream count (the 2026-09-27 sweep used 32 streams, later runs 64), and the
    returned key carries that run's stream count.
    """
    rows = list(csv.DictReader(csv_path.open(newline="")))
    by_cell: dict[tuple, list[dict[str, str]]] = defaultdict(list)
    for r in rows:
        by_cell[(r["family"], r["method"], r["boundary"], r["precision"], r["layout"], int(r["n_bins"]))].append(r)
    cells: dict[Key, dict[str, object]] = {}
    for (family, method, boundary, precision, layout, n_bins), rs in by_cell.items():
        newest = max(r["timestamp"] for r in rs)
        rs = [r for r in rs if r["timestamp"] == newest]
        key = (family, method, boundary, precision, layout, int(rs[0]["n_streams"]), n_bins)
        attempts = sorted({int(r["attempt"]) for r in rs})
        verdict = None
        for attempt in attempts:  # the first attempt that passes, else the last
            values = [float(r["ns"]) for r in rs if int(r["attempt"]) == attempt]
            verdict = (attempt, *accepted(values))
            if verdict[1]:
                break
        assert verdict is not None
        attempt, kept, ns, spread = verdict
        first = rs[0]
        cells[key] = {
            "kernel": first["kernel"],
            "passes": float(first["passes"]),
            "ns": ns,
            "spread": spread,
            "kept": kept,
            "attempt": attempt,
            "hardware": first["hardware"],
            "cpu_model": first["cpu_model"],
            "python": first["python"],
            "numba": first["numba"],
            "repo_commit": first["repo_commit"],
            "timestamp": newest,
            "load_start": first["load_start"],
            "load_end": first["load_end"],
            "idle_start": first["idle_start"],
            "idle_end": first["idle_end"],
            "cpu": first["cpu"],
        }
    return cells


def nominal(n: int) -> int:
    """The grid length of a cell: the circular f = 3 bank runs on 3 floor(N/3) samples."""
    return 1 << (n - 1).bit_length()


def _value(cells, family, method, boundary, precision, layout, n):
    for (f, m, b, p, lay, _, nb), c in cells.items():
        if (f, m, b, p, lay) == (family, method, boundary, precision, layout) and nominal(nb) == nominal(n):
            return c
    return None


def table_rows(cells) -> list[dict[str, object]]:
    rows = []
    for key in sorted(cells, key=lambda k: (nominal(k[6]), k[0], k[2], k[4], k[3], cells[k]["passes"], k[1])):
        family, method, boundary, precision, layout, n_streams, n = key
        c = cells[key]
        ref = _value(cells, *REFERENCE, n)
        dense = _value(cells, "boxcar", DENSE, boundary if boundary != "-" else "linear", "float32", "interleaved", n)
        rows.append(
            {
                "family": family,
                "method": method,
                "kernel": c["kernel"],
                "boundary": boundary,
                "precision": precision,
                "layout": layout,
                "n_streams": n_streams,
                "n_bins": n,
                "passes": c["passes"],
                "ns_per_stream_sample": f"{c['ns']:.4g}",
                "x_batched_K1": f"{c['ns'] / ref['ns']:.3g}" if ref else "",
                "ns_per_pass": f"{c['ns'] / c['passes']:.4g}" if c["passes"] else "",
                "speedup_vs_dense": f"{dense['ns'] / c['ns']:.3g}" if dense else "",
                "middle4_spread": f"{c['spread']:.3f}",
                "kept": int(c["kept"]),
                "attempt": c["attempt"],
            }
        )
    return rows


def _series(cells, family, methods, boundary, precision, layout="interleaved"):
    """(passes, median ns over N >= COST_N_MIN, min, max) per method."""
    out = []
    for method in methods:
        vals = [
            (c["passes"], c["ns"])
            for (f, m, b, p, lay, _, n), c in cells.items()
            if (f, m, b, p, lay) == (family, method, boundary, precision, layout) and n >= COST_N_MIN
        ]
        if vals:
            ns = np.asarray([v[1] for v in vals])
            out.append((vals[0][0], float(np.median(ns)), float(ns.min()), float(ns.max()), method))
    return out


def plot_cost(cells, path: Path) -> None:
    """Cost per stream-sample against passes, every optimized kernel at the adopted precision."""
    with matplotlib.rc_context(MNRAS_RC):
        fig, ax = plt.subplots(figsize=(COLUMN_WIDTH_IN, 2.9), constrained_layout=True)
        kad = ADOPTED["kadane"]
        box = ADOPTED["boxcar"]
        series = [
            ("Boxcar, linear", _series(cells, "boxcar", ["power2", "consecutive32", "dense128"], "linear", box), COLOR_BOXCAR, "o", True, True),
            ("Boxcar, circular", _series(cells, "boxcar", ["power2", "consecutive32", "dense128"], "circular", box), COLOR_BOXCAR, "o", False, True),
            ("Boxcar decimated", _series(cells, "boxcar", ["decimated_power2"], "linear", box), COLOR_BOXCAR, "s", True, False),
            ("Kadane, linear", _series(cells, "kadane", ["K1", "K2", "K3"], "linear", kad), COLOR_KADANE, "D", True, True),
            ("Kadane, circular", _series(cells, "kadane", ["K1", "K2", "K3"], "circular", kad), COLOR_KADANE, "D", False, True),
            ("Kadane + decimated, linear", _series(cells, "kadane", [f"K1_decimate{f}" for f in (2, 3, 4)], "linear", kad), COLOR_DECIMATED, "^", True, False),
            ("Kadane + decimated, circular", _series(cells, "kadane", [f"K1_decimate{f}" for f in (2, 3, 4)], "circular", kad), COLOR_DECIMATED, "^", False, False),
        ]
        for label, pts, color, marker, filled, guide in series:
            if not pts:
                continue
            xs = np.asarray([p[0] for p in pts])
            ys = np.asarray([p[1] for p in pts])
            lo = ys - np.asarray([p[2] for p in pts])
            hi = np.asarray([p[3] for p in pts]) - ys
            if guide:
                per_pass = float(ys[np.argmax(xs)] / xs.max())
                grid = np.asarray([0.8, 300.0])
                ax.plot(grid, per_pass * grid, color=color, linewidth=0.8, linestyle=":" if "circular" in label else "--", alpha=0.6)
                label = f"{label} ({per_pass:.2f} ns/pass)"
            ax.errorbar(xs, ys, yerr=[lo, hi], fmt="none", ecolor=color, elinewidth=0.8, capsize=2.0, alpha=0.9)
            ax.plot(xs, ys, linestyle="none", marker=marker, markersize=4.5, markerfacecolor=color if filled else "white",
                    markeredgecolor=color, markeredgewidth=1.0, label=label)
        for pts in (series[0][1], series[2][1]):
            for x, y, _, _, method in pts:
                left = method == "decimated_power2"  # to the left, clear of the power-of-two label
                ax.annotate(BOXCAR_LABEL[method], (x, y), xytext=(-7 if left else 7, -1), textcoords="offset points",
                            ha="right" if left else "left", va="center", fontsize=7, color="0.25")
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_xlim(0.8, 300.0)
        ax.set_xticks([1, 1.25, 1.5, 2, 3, 8, 32, 128])
        ax.set_xticklabels(["1", "", "1.5", "2", "3", "8", "32", "128"])
        ax.set_xlabel("Passes (boxcar widths; Kadane biases, or $1+1/f$)")
        ax.set_ylabel("Time per stream-sample [ns]")
        ax.grid(True, which="major", alpha=0.2)
        ax.legend(loc="upper left", frameon=True, fontsize="x-small")
        fig.savefig(path)
        plt.close(fig)


def plot_scaling(cells, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.6), sharey=True, constrained_layout=True)
    for ax, boundary in zip(axes, ("linear", "circular"), strict=True):
        by_method: dict[tuple[str, str, str], list[tuple[int, float]]] = defaultdict(list)
        for (f, m, b, p, lay, _, n), c in cells.items():
            if b == boundary and lay == "interleaved":
                by_method[(f, m, p)].append((n, c["ns"]))
        for (f, m, p), pts in sorted(by_method.items()):
            pts.sort()
            ax.plot([q[0] for q in pts], [q[1] for q in pts], marker="o", linewidth=1.2,
                    linestyle="-" if p == "float32" else ":", label=f"{m} ({p})")
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_title(boundary)
        ax.set_xlabel("$N$ (samples per stream)")
        ax.grid(True, which="both", alpha=0.25)
    axes[0].set_ylabel("time per stream-sample [ns]")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside right upper", fontsize=7)
    fig.savefig(path)
    plt.close(fig)


def write_table(rows, path: Path) -> None:
    with path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_summary(cells, rows, path: Path) -> None:
    any_cell = next(iter(cells.values()))
    failing = [r for r in rows if not r["kept"]]
    lines = [
        "# Timing summary (optimized kernels)",
        "",
        f"- Hardware: `{any_cell['hardware']}` ({any_cell['cpu_model']}), pinned to cpu {any_cell['cpu']}",
        f"- Python {any_cell['python']}, numba {any_cell['numba']}; repo commit `{any_cell['repo_commit']}`; run {any_cell['timestamp']}",
        f"- Load average {any_cell['load_start']} at the start, {any_cell['load_end']} at the end; the pinned core's "
        f"threads idle {any_cell['idle_start']} / {any_cell['idle_end']}",
        "- Rule: 10 interleaved repeats per cell (median of repeated calls each); a cell is kept if the middle four "
        "agree within 10 per cent, and its value is their mean; failing cells re-measured up to twice.",
        f"- Cells not kept after the last attempt: {len(failing)}"
        + (": " + ", ".join(f"{r['method']} {r['boundary']} {r['precision']} {r['layout']} N={r['n_bins']}" for r in failing) if failing else ""),
        "- Reference (x_batched_K1): the float32 interleaved Kadane pass, linear, at the same N.",
        "",
    ]
    for n in TABLE_N:
        lines += [f"## N = 2**{n.bit_length() - 1}, ns per stream-sample (x batched K = 1)", "",
                  "| family | method | boundary | precision | layout | passes | ns | x K1 | speed-up vs dense | spread |",
                  "|---|---|---|---|---|---|---|---|---|---|"]
        for r in rows:
            if nominal(r["n_bins"]) == n:
                lines.append(f"| {r['family']} | {r['method']} | {r['boundary']} | {r['precision']} | {r['layout']} | "
                             f"{r['passes']:g} | {r['ns_per_stream_sample']} | {r['x_batched_K1']} | {r['speedup_vs_dense']} | "
                             f"{r['middle4_spread']}{'' if r['kept'] else ' (not kept)'} |")
        lines.append("")
    path.write_text("\n".join(lines))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--csv", type=Path, default=CSV_PATH)
    parser.add_argument("--out", type=Path, default=RESULTS)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    cells = load_cells(args.csv)
    rows = table_rows(cells)
    write_table(rows, args.out / "timing_table.csv")
    plot_cost(cells, args.out / "fig_timing_cost.pdf")
    plot_scaling(cells, args.out / "fig_timing_scaling.pdf")
    write_summary(cells, rows, args.out / "timing_summary.md")
    for name in ("timing_table.csv", "fig_timing_cost.pdf", "fig_timing_scaling.pdf", "timing_summary.md"):
        print(f"wrote {args.out / name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
