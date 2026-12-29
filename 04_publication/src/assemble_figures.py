#!/usr/bin/env python
r"""Collect the figures referenced by ``main.tex`` into ``04_publication/results/``.

Parses ``\includegraphics{...}`` from ``main.tex``, then for each figure searches the
study areas' ``results/`` folders and copies it into ``../results/`` (the manuscript
``\graphicspath`` target). Figures with a study-area source are refreshed so regenerated
statistics/timing outputs cannot leave stale publication copies. Figures only present in
``../results/`` (e.g. demonstration outputs) are kept. Missing figures are reported —
the ``latexmk`` build will fail on them, which is a content gap (figure not generated
yet), not a path bug.
"""

from __future__ import annotations

import re
import shutil
from pathlib import Path

SRC = Path(__file__).resolve().parent  # 04_publication/src
PUB_RESULTS = SRC.parent / "results"  # 04_publication/results
REPO = SRC.parents[1]
SEARCH = [REPO / a / "results" for a in ("01_context", "02_statistics", "03_timing")]
MAIN_TEX = SRC / "main.tex"

# Tables whose numbers are quoted in main.tex; copied alongside the figures for provenance.
TABLES = [
    "bias_bucket_selection.csv",
    "bias_count_success.csv",
    "excursion_probability.csv",
    "width_bank_recovery_summary.csv",
    "decimated_bank_selection.csv",
    "precision_check.csv",
    "timing_table.csv",
    "comparators/recovery_summary.csv",
    "comparators/sensitivity_summary.csv",
    "comparators/noise_p99_thresholds.csv",
]

INCLUDE_RE = re.compile(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]*)\}")


def required_figures() -> list[str]:
    text = MAIN_TEX.read_text()
    names = []
    for raw in INCLUDE_RE.findall(text):
        name = Path(raw).name
        if not Path(name).suffix:
            name += ".pdf"  # LaTeX default extension
        names.append(name)
    return sorted(set(names))


def main() -> int:
    PUB_RESULTS.mkdir(parents=True, exist_ok=True)
    missing = []
    for fig in required_figures():
        for d in SEARCH:
            cand = d / fig
            if cand.exists():
                shutil.copy2(cand, PUB_RESULTS / fig)
                print(f"updated  {fig}  <- {cand.relative_to(REPO)}")
                break
        else:
            if (PUB_RESULTS / fig).exists():
                print(f"present  {fig}")
            else:
                missing.append(fig)
                print(f"MISSING  {fig}")
    for table in TABLES:
        for d in SEARCH:
            cand = d / table
            if cand.exists():
                dest = PUB_RESULTS / Path(table).name
                shutil.copy2(cand, dest)
                print(f"updated  {dest.name}  <- {cand.relative_to(REPO)}")
                break
        else:
            print(f"absent   {table}  (no study-area source yet)")
    if missing:
        print(f"\n{len(missing)} figure(s) missing: {', '.join(missing)}")
        print("Generate them in the study areas (see `make figures`).")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
