#!/usr/bin/env python
"""Print the LaTeX bodies of the manuscript's tables from the area CSVs.

The tables in ``main.tex`` stay typed text (so the author can edit them), but every number is
pasted from this script's output rather than typed: ``tab:protocol`` values and ``tab:banks``, the one
results table since 2026-09-30 (author: the former Tables 2-4 merged; linear timings only). Widths 1-128 only: the narrow-range (1-32) blocks were
removed from the paper on 2026-09-29 (author); the statistics pipeline still writes their CSVs. Run after ``make figures``:

    python 04_publication/src/print_tables.py [--fit PATH] [--timing PATH]

The ns column of ``tab:banks`` is the slope of the linear fit ``T(N) = a + b N`` of each bank's Rust kernel
(``kadane_rs``, the ``*_rs`` methods) over the lengths whose 64-stream block fits in the L3 cache (N <= 98 304; author
choice 2026-09-30). Since 2026-12-21 (author: the main-text boxcar comparators are Appendix G's Heimdall power-of-two
bank, SIGPROC seek's half-shifted scan and the geometric 1.5x bank capped at 128) all six banks come from the
2026-12-16 Wall-E comparator run (``03_timing/results/walle_comparators_2026-12-16/``), whose Kadane slopes reproduce
the 2026-10-20 run (``walle_rust_2026-10-20``, the source from 2026-11-10 to 2026-12-21) within 0.2 per cent. The
boxcar comparators' recoveries come from the paired comparator run (``02_statistics/results/comparators/``), on the
pipeline's comparison trials. Before 2026-11-10 the column held the Numba slopes of the 2026-09-30 run.
The caption numbers printed as comments (circular factors, dense reference, layout conversion) are still those of
the ca846b9 sweep in ``timing_table.csv`` at N = 2**18, which the new runs did not repeat.
"""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
STATS = REPO / "02_statistics" / "results"
TIMING = REPO / "03_timing" / "results" / "timing_table.csv"
# the Rust kernels' fits of the 2026-10-20 Wall-E run (author decision 2026-11-10); the L3-resident range
# (N <= 98 304, author 2026-09-30) is the rows with n_max == FIT_N_MAX
# since 2026-12-21 (author: the main-text comparators are those of Appendix G) the 2026-12-16 Wall-E comparator run,
# which times all six banks of tab:banks in one run (its Kadane slopes reproduce the 2026-10-20 run within 0.2 per cent)
FIT = REPO / "03_timing" / "results" / "walle_comparators_2026-12-16" / "linear_fit_table_4096-98304_196608-1048576.csv"
# the paired comparator run (statistics_comparators.py) on the comparison trials: the boxcar comparators of tab:banks
COMPARATORS = STATS / "comparators" / "recovery_summary.csv"
FIT_N_MAX = 98304
FIT_SUFFIX = "_rs"  # the Rust port of each timing method

SCENARIOS = ("FRB",)  # the paper shows only the FRB scenario (author choice 2026-09-29); the only one calibrated since 2026-10-04
# tab:banks lists the banks of the run-time figure only (author choice 2026-09-28): three boxcar comparators
# (since 2026-12-21 Heimdall's power-of-two bank, SIGPROC seek and the geometric 1.5x bank to 128), Kadane K = 1 and 2,
# and the decimated Kadane bank at f = 4
TABLE_K = (1, 2)
N_WIDTHS = 128  # widths 1-128, equal trials per width
CALIB_TRIALS_PER_WIDTH = 256  # calibration trials per (width, bias) cell (02_statistics/results/run_summary.md)
TABLE_FACTORS = (4,)


def read(path: Path) -> list[dict[str, str]]:
    return list(csv.DictReader(path.open(newline="")))


def binom_sf(k: int, n: int, p: float) -> float:
    """P[X >= k] for X ~ Binomial(n, p), summed in log space (n up to ~1e5)."""
    if k <= 0:
        return 1.0
    if p <= 0.0:
        return 0.0
    if p >= 1.0:
        return 1.0
    log_p, log_q = math.log(p), math.log1p(-p)
    lg_n1 = math.lgamma(n + 1)
    terms = [lg_n1 - math.lgamma(j + 1) - math.lgamma(n - j + 1) + j * log_p + (n - j) * log_q for j in range(k, n + 1)]
    top = max(terms)
    return math.exp(top) * sum(math.exp(t - top) for t in terms)


def cp_lower(k: int, n: int, alpha: float = 0.05) -> float:
    """Lower edge of the two-sided Clopper-Pearson interval of a binomial rate k / n."""
    if k == 0:
        return 0.0
    if k == n:
        return (alpha / 2) ** (1.0 / n)
    lo, hi = 0.0, k / n
    for _ in range(100):  # bisection on P[X >= k | p] = alpha / 2
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if binom_sf(k, n, mid) < alpha / 2 else (lo, mid)
    return 0.5 * (lo + hi)


def cp_upper(k: int, n: int, alpha: float = 0.05) -> float:
    """Upper edge of the two-sided Clopper-Pearson interval of a binomial rate k / n."""
    return 1.0 - cp_lower(n - k, n, alpha)


def sig2(x: float) -> str:
    """Two significant digits, trailing zeros kept (0.996 -> 1.0, 0.499 -> 0.50) (author 2026-12-01)."""
    if x == 0.0:
        return "0"
    decimals = 1 - math.floor(math.log10(abs(x)))
    if abs(round(x, decimals)) >= 10.0 ** (math.floor(math.log10(abs(x))) + 1):
        decimals -= 1
    return f"{x:.{max(decimals, 0)}f}"


def sci2(x: float) -> str:
    """Two significant digits in powers of ten, ``4.0\\times10^{-3}``; 0 stays 0."""
    if x <= 0.0:
        return "0"
    mantissa, exponent = f"{x:.1e}".split("e")
    return f"{mantissa}\\times10^{{{int(exponent)}}}"


def rate_ci(k: int, n: int) -> str:
    """Recovery to three decimal places with its 95 per cent Clopper-Pearson interval as ``$r^{+a}_{-b}$``.

    a and b are the distances from the unrounded rate ``p = k / n`` to the interval's edges, in powers of ten
    (a = 0 when k == n), avoiding rounding-before-subtraction skew and preventing 255/256 misses from rounding to 1.0."""
    p = k / n
    shown = f"{p:.3f}"
    plus, minus = max(cp_upper(k, n) - p, 0.0), max(p - cp_lower(k, n), 0.0)
    return f"${shown}^{{+{sci2(plus)}}}_{{-{sci2(minus)}}}$"


# ----------------------------------------------------------------------------- tab:protocol


def protocol() -> None:
    summary = read(STATS / "width_bank_recovery_summary.csv")
    per_width = read(STATS / "width_bank_recovery.csv")
    precision = read(STATS / "precision_check.csv")
    dense = {r["scenario"]: r for r in summary if r["method"] == "boxcar_dense"}
    worst = min((float(r["acceptance_fraction"]), r["scenario"], int(r["width"])) for r in per_width
                if r["method"] == "boxcar_dense" and r["scenario"] in SCENARIOS)
    print("% tab:protocol values")
    print("%   acceptance: " + ", ".join(f"{s} {100 * float(dense[s]['acceptance_fraction']):.0f} per cent" for s in SCENARIOS))
    print(f"%   worst cell: {100 * worst[0]:.0f} per cent (w = {worst[2]}, {worst[1]})")
    print(f"%   comparison trials: {sum(int(dense[s]['n_trials']) for s in SCENARIOS)}")
    print(f"%   precision-check trials per bank and scenario: {precision[0]['n_trials']}")
    print()


# ----------------------------------------------------------------------------- tab:banks


# (label, statistics method, timing method, bank cell for boxcar banks); tab:banks is the one results table
# since 2026-09-30 (author): Tables 2-4 merged, linear timings only
BANK_ROWS = [
    # since 2026-12-21 (author) the boxcar comparators of Appendix G: Heimdall's power-of-two bank, SIGPROC seek's
    # half-shifted power-of-two scan and the geometric 1.5x bank capped at 128 (were: power-of-two, its aligned
    # decimated scan and riptide's geometric 1..94)
    ("\\texttt{Heimdall}", "boxcar_power2_max128", "power2", "$w'=1,2,4,\\ldots,128$"),
    ("\\texttt{SIGPROC seek}", "boxcar_sigproc_seek_max128", "sigproc_seek", "$w'=1,2,4,\\ldots,128$, half-shifted"),
    ("Geometric $1.5\\times$", "boxcar_geometric1p5_cap128", "geometric1p5_cap128", "$w'=1,2,3,4,6,\\ldots,94,128$"),
    *[(f"Kadane $\\mathcal{{K}}={k}$", f"kadane_K{k}", f"K{k}", None) for k in TABLE_K],
    *[(f"Kadane $\\mathcal{{K}}=1+1^{{({f})}}$", f"kadane_K1_decimate{f}", f"K1_decimate{f}", None) for f in TABLE_FACTORS],
]


def read_slopes(path: Path, n_max: int = FIT_N_MAX, suffix: str = FIT_SUFFIX) -> dict[str, tuple[float, float]]:
    """Slope and its standard error (ns per stream-sample) per timing method, from the fits ending at ``n_max``,
    keyed without ``suffix``."""
    return {r["method"].removesuffix(suffix): (float(r["ns_per_stream_sample"]), float(r["ns_per_stream_sample_err"]))
            for r in read(path) if r["method"].endswith(suffix) and int(r["n_max"]) == n_max}


def bank_table(fit_path: Path, timing: Path, n_bins: int) -> None:
    """Method & bank & worst-width recovery & ns & mean recovery & mean ratio & calibration worst-width recovery
    (column order of the author, 2026-09-30)."""
    s = SCENARIOS[0]
    buckets = read(STATS / "bias_bucket_selection.csv")
    counts = read(STATS / "bias_count_success.csv")
    decimated = read(STATS / "decimated_bank_selection.csv")
    fresh = {r["method"]: r for r in read(STATS / "width_bank_recovery_summary.csv") if r["scenario"] == s}
    # the comparators the pipeline does not run, from the paired comparator run on the same trials
    fresh.update({r["method"]: r for r in read(COMPARATORS) if r["scenario"] == s and r["method"] not in fresh})
    times = read(timing) if timing.exists() else []
    slopes = {m: b for m, (b, _) in read_slopes(fit_path).items()} if fit_path.exists() else {}

    def ns(method, boundary="linear", family=None):
        for r in times:
            if (r["method"], r["boundary"], r["layout"], r["precision"], int(r["n_bins"])) == \
                    (method, boundary, "interleaved", "float32", n_bins) and (family is None or r["family"] == family):
                return float(r["ns_per_stream_sample"]), bool(int(r["kept"]))
        return None

    def bank_cell(stat_method):
        if stat_method.startswith("kadane_K1_decimate"):
            f = int(stat_method[-1])
            rows = [r for r in decimated if int(r["width_max"]) == 128 and r["scenario"] == s and int(r["decimation_factor"]) == f]
            st = next(r for r in rows if r["stream"] == "stream")
            dec = next(r for r in rows if r["stream"] == "decimated")
            text = (f"{st['width_start']}--{st['width_end']}: {float(st['selected_bias']):.3f}; \\ "
                    f"{dec['width_start']}--{dec['width_end']}: {float(dec['selected_bias']):.3f}$^{{b}}$")
            return text, float(st["worst_cell_success_rate"])
        k = int(stat_method.split("K")[1])
        rows = sorted((r for r in buckets if r["scenario"] == s and int(r["k"]) == k), key=lambda r: int(r["bucket_index"]))
        text = "; \\ ".join(f"{r['width_start']}" + ("" if r["width_start"] == r["width_end"] else f"--{r['width_end']}")
                             + f": {float(r['selected_bias']):.3f}" for r in rows)
        c = next(r for r in counts if r["calibration_scenario"] == s and r["eval_scenario"] == s and int(r["k"]) == k)
        return text, float(c["worst_cell_success_rate"])

    print(f"% tab:banks body ({s}; ns per stream-sample: slope of the Rust kernels' linear fit to N = {FIT_N_MAX} "
          f"in {fit_path.parent.name}/{fit_path.name})")
    for label, stat_method, time_method, widths in BANK_ROWS:
        r = fresh[stat_method]
        if widths is None:
            bank, calib = bank_cell(stat_method)
            calib_text = rate_ci(round(calib * CALIB_TRIALS_PER_WIDTH), CALIB_TRIALS_PER_WIDTH)
        else:
            bank, calib_text = widths, "--"
        # recoveries as "nominal (95% lower edge)" (author 2026-11-30); n_trials spans all widths equally
        n_all = int(r["n_trials"])
        n_width = n_all // N_WIDTHS
        k_worst = round(float(r["worst_width_recovery_fraction"]) * n_width)
        k_all = round(float(r["overall_recovery_fraction"]) * n_all)
        # the strut gives every row room for the interval's super- and subscripts (author 2026-12-01)
        print(f"{label}\\rule[-1.6ex]{{0pt}}{{4.0ex}} & {bank} & {rate_ci(k_worst, n_width)} & {sig2(slopes[time_method]) if time_method in slopes else '--'} & "
              f"{rate_ci(k_all, n_all)} & {float(r['mean_snr_ratio']):.3f} & {calib_text} \\\\")
    print("\\end{tabular}")
    print()
    print("\\raggedright")
    bonf_lb = cp_lower(n_width, n_width, alpha=0.05 / N_WIDTHS)
    print("\\footnotesize{$^a$ Rate to three decimal places with distances from the unrounded rate $k/n$ to the edges of its "
          f"pointwise two-sided 95 per cent Clopper--Pearson interval, from {n_width} trials per width (worst width and "
          f"calibration) and {n_all:,} trials (mean). Across all {N_WIDTHS} widths simultaneously, the Bonferroni-corrected "
          f"95 per cent lower bound for {n_width}/{n_width} is {bonf_lb:.3f}.}}".replace(f"{n_all:,}", f"{n_all:,}".replace(",", "\\,")) + " \\\\")
    print("\\footnotesize{$^b$ Bias applied to the decimated stream which is normalized to have the same variance.}")
    # numbers the text quotes, from the ca846b9 sweep at N = n_bins (not repeated by the linear-fit run)
    for m in ("K1", "K2"):
        lin, circ = ns(m), ns(m, "circular")
        if lin and circ:
            print(f"%   circular / linear, {m}: {circ[0] / lin[0]:.2f}")
    dense = ns("dense128")
    if dense:
        print(f"%   dense reference, linear: {dense[0]:.1f} ns")
    for r in times:
        if r["method"] == "interleave" and int(r["n_bins"]) == n_bins:
            print(f"%   row-major -> interleaved conversion: {float(r['ns_per_stream_sample']):.1f} ns per stream-sample")
    print()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--fit", type=Path, default=FIT, help="linear-fit table of the ns column")
    parser.add_argument("--timing", type=Path, default=TIMING, help="sweep of the circular / layout numbers")
    parser.add_argument("--n", type=int, default=2**18, help="stream length of those numbers")
    args = parser.parse_args()
    protocol()
    if not args.fit.exists():
        print(f"% no fit table at {args.fit}; the ns column prints as --")
    bank_table(args.fit, args.timing, args.n)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
