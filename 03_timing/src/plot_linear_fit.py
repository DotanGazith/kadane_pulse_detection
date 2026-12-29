#!/usr/bin/env python
"""Fit ``T(N) = a + b N`` to the run of ``benchmark_linear_fit.py`` and draw the fits for inspection.

``T`` is the time of one search per stream (the time of a call on a block divided by its number of
streams); the slope ``b`` is the cost per stream-sample and ``a`` the fixed cost of a call. Each point
is the median over the passes of the run, with the half interquartile range as its error; the fit
weights each point by the inverse square of that error (with a floor of 1 per cent of the point), so a
noisy length counts less. Writes ``../results/linear_fit_table.csv`` (one row per kernel) and
``../results/fig_linear_fit.{pdf,png}``: per kernel, ``T`` against ``N`` on linear axes with the fitted
line and its residuals, and ``T / N`` against ``N``, where the fit is ``a / N + b``.

    python 03_timing/src/plot_linear_fit.py [--csv PATH] [--timestamp ISO] [--range LO:HI ...] [--out DIR]

With several ``--range`` options each range gets its own fit (e.g. blocks inside and outside the L3
cache, 32 MiB per CCD on the EPYC 9654: 64 streams x 4 bytes x N reach it at N = 2**17).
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

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent / "results"
CSV_PATH = RESULTS / "linear_fit_sweep.csv"
ORDER = (
    "K1", "K2", "K1_decimate4", "power2", "decimated_power2",
    # opt-in cells of benchmark_linear_fit.py --geometric --circular
    "geometric1p5", "K1_circular", "K2_circular", "power2_circular", "geometric1p5_circular",
    # the Rust kernels and the Kadane bound gate (benchmark_rust.py)
    "K1_rs", "K2_rs", "K1_decimate4_rs", "power2_rs", "decimated_power2_rs", "geometric1p5_rs", "gate_rs",
    # the dense bank and the threshold test (benchmark_rust.py --threshold)
    "dense128_rs", "threshold128_rs", "threshold128_f32_rs", "threshold1024_rs", "threshold1024_f32_rs",
    # the CUDA kernels (kadane_cuda/build/bench)
    "read_bulk_cu", "read_streams_cu", "K1_cu", "K2_cu", "K1_decimate4_cu", "power2_cu", "decimated_power2_cu",
    "geometric1p5_cu", "gate_cu", "gate1024_cu", "dense128_cu", "dense1024_cu",
)


def fit(n: np.ndarray, t: np.ndarray, err: np.ndarray) -> dict[str, float]:
    """Weighted least squares of t = a + b n; returns a, b, their standard errors and residual stats."""
    sigma = np.maximum(err, 0.01 * t)
    w = 1.0 / sigma**2
    design = np.column_stack([np.ones_like(n), n])
    cov = np.linalg.inv(design.T @ (design * w[:, None]))
    a, b = cov @ design.T @ (w * t)
    resid = t - (a + b * n)
    chi2 = float(np.sum(w * resid**2))
    dof = max(len(n) - 2, 1)
    scale = max(
        chi2 / dof, 1.0
    )  # inflate the errors when the scatter exceeds the error bars
    return {
        "a": float(a),
        "b": float(b),
        "a_err": float(np.sqrt(cov[0, 0] * scale)),
        "b_err": float(np.sqrt(cov[1, 1] * scale)),
        "chi2_dof": chi2 / dof,
        "max_rel_resid": float(np.max(np.abs(resid) / t)),
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--csv", type=Path, default=CSV_PATH)
    parser.add_argument("--timestamp", help="run to fit (default: the newest)")
    parser.add_argument(
        "--range",
        dest="ranges",
        action="append",
        metavar="LO:HI",
        help="fit only LO <= N <= HI; repeat for separate fits (default: one fit over all N)",
    )
    parser.add_argument("--out", type=Path, default=RESULTS, help="folder of the fit table and figure")
    args = parser.parse_args()

    rows = list(csv.DictReader(args.csv.open(newline="")))
    stamp = args.timestamp or max(r["timestamp"] for r in rows)
    rows = [r for r in rows if r["timestamp"] == stamp]
    meta = rows[0]
    labels = {r["method"]: r["label"] for r in rows}
    methods = [m for m in ORDER if m in labels] + [m for m in labels if m not in ORDER]
    all_n = sorted({int(r["n_bins"]) for r in rows})
    ranges = (
        [tuple(int(v) for v in r.split(":")) for r in args.ranges]
        if args.ranges
        else [(all_n[0], all_n[-1])]
    )
    suffix = (
        "" if not args.ranges else "_" + "_".join(f"{lo}-{hi}" for lo, hi in ranges)
    )

    fig, axes = plt.subplots(
        len(methods),
        3,
        figsize=(12, 2.6 * len(methods)),
        constrained_layout=True,
        gridspec_kw={"width_ratios": [1.3, 0.8, 1.3]},
    )
    axes = np.atleast_2d(axes)
    table = []
    for row_axes, method in zip(axes, methods, strict=True):
        cells = [r for r in rows if r["method"] == method]
        n_streams = int(cells[0]["n_streams"])
        ns = np.array(sorted({int(r["n_bins"]) for r in cells}), dtype=float)
        per_n = [
            np.array(
                [
                    float(r["seconds_per_call"]) / n_streams
                    for r in cells
                    if int(r["n_bins"]) == n
                ]
            )
            for n in ns
        ]
        t = np.array([np.median(v) for v in per_n])
        q1, q3 = (
            np.array([np.percentile(v, 25) for v in per_n]),
            np.array([np.percentile(v, 75) for v in per_n]),
        )
        err = (q3 - q1) / 2
        fits = []
        for lo, hi in ranges:
            use = (ns >= lo) & (ns <= hi)
            f = fit(ns[use], t[use], err[use])
            fits.append((use, f))
            table.append(
                {
                    "method": method,
                    "label": labels[method],
                    "n_min": int(ns[use].min()),
                    "n_max": int(ns[use].max()),
                    "n_points": int(use.sum()),
                    "ns_per_stream_sample": f"{f['b'] * 1e9:.4g}",
                    "ns_per_stream_sample_err": f"{f['b_err'] * 1e9:.2g}",
                    "call_overhead_us": f"{f['a'] * 1e6:.3g}",
                    "call_overhead_us_err": f"{f['a_err'] * 1e6:.2g}",
                    "chi2_dof": f"{f['chi2_dof']:.3g}",
                    "max_rel_resid": f"{f['max_rel_resid']:.3g}",
                    "timestamp": stamp,
                }
            )
        fitted = np.any([u for u, _ in fits], axis=0)
        color = "tab:blue" if method.startswith(("K", "gate")) else "tab:red"
        styles = [("k", "-"), ("tab:orange", "-"), ("tab:green", "-")]
        title = "; ".join(
            f"b = {f['b'] * 1e9:.3g} ± {f['b_err'] * 1e9:.1g}"
            + (f" (N {int(ns[u].min())}–{int(ns[u].max())})" if len(fits) > 1 else "")
            for u, f in fits
        )

        ax = row_axes[0]  # T against N, linear axes
        for sel, mfc in ((fitted, color), (~fitted, "white")):
            if sel.any():
                ax.errorbar(
                    ns[sel],
                    t[sel] * 1e6,
                    yerr=err[sel] * 1e6,
                    fmt="o",
                    ms=3.5,
                    color=color,
                    mfc=mfc,
                    capsize=2,
                )
        for (use, f), (c, ls) in zip(fits, styles):
            g = np.linspace(
                0 if use[0] else ns[use].min() * 0.9, ns[use].max() * 1.03, 100
            )
            ax.plot(g, (f["a"] + f["b"] * g) * 1e6, color=c, ls=ls, lw=1)
        ax.set_title(f"{labels[method]}: {title} ns/sample", fontsize=8)
        ax.set_xlabel("N [samples per stream]")
        ax.set_ylabel("time per stream [µs]")
        # ax.set_xlim(0, ns.max() * 1.03)
        # ax.set_ylim(bottom=0)
        ax.set_xscale("log", base=2)
        ax.set_yscale("log", base=10)
        ax.grid(alpha=0.3)

        ax = row_axes[1]  # residuals of each fit over its own range
        ax.axhline(0, color="k", lw=0.8)
        for (use, f), (c, _) in zip(fits, styles):
            resid = (t - (f["a"] + f["b"] * ns)) / t * 100
            ax.errorbar(
                ns[use],
                resid[use],
                yerr=err[use] / t[use] * 100,
                fmt="o",
                ms=3.5,
                color=c,
                capsize=2,
            )
        ax.set_xscale("log", base=2)
        ax.set_xlabel("N")
        ax.set_ylabel("residual [% of T]")
        ax.grid(alpha=0.3)

        ax = row_axes[2]  # T / N against N: each fit is a / N + b over its range
        ax.errorbar(
            ns,
            t / ns * 1e9,
            yerr=err / ns * 1e9,
            fmt="o",
            ms=3.5,
            color=color,
            capsize=2,
        )
        for (use, f), (c, _) in zip(fits, styles):
            g = np.geomspace(ns[use].min(), ns[use].max(), 100)
            ax.plot(g, (f["a"] / g + f["b"]) * 1e9, color=c, lw=1)
            ax.hlines(
                f["b"] * 1e9, ns[use].min(), ns[use].max(), color=c, lw=0.8, ls="--"
            )
        ax.set_xscale("log", base=2)
        ax.set_xlabel("N")
        ax.set_ylabel("time per stream-sample [ns]")
        ax.set_ylim(bottom=0)
        ax.grid(alpha=0.3)
    fig.suptitle(
        (
            f"Linear fits T(N) = a + bN, {meta['cpu_model']} cpu {meta['cpu']}, {meta['n_streams']} streams, "
            f"load {meta['load_start']}–{meta['load_end']}, idle {meta['idle_start']}–{meta['idle_end']}, {stamp}"
            if "cpu" in meta  # the GPU bench (kadane_cuda/bench.cu) records no CPU placement
            else f"Linear fits T(N) = a + bN, {meta['cpu_model']}, {meta['n_streams']} streams, {stamp}"
        ),
        fontsize=9,
    )
    args.out.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(args.out / f"fig_linear_fit{suffix}.{ext}", dpi=150)
    with (args.out / f"linear_fit_table{suffix}.csv").open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    for r in table:
        print(
            f"{r['label']:32s} N {r['n_min']}-{r['n_max']}: b = {r['ns_per_stream_sample']} ± {r['ns_per_stream_sample_err']} ns/sample, "
            f"a = {r['call_overhead_us']} µs, chi2/dof {r['chi2_dof']}, max |resid| {r['max_rel_resid']}"
        )
    print(
        f"wrote {args.out / f'fig_linear_fit{suffix}.png'} and linear_fit_table{suffix}.csv"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
