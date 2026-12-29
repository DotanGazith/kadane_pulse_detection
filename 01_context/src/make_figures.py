#!/usr/bin/env python
"""Write the baseline width-bank table, ``results/baseline_definitions.csv``.

The baselines the Kadane surrogate is compared against are the boxcar width banks of
production single-pulse searches; their generators live in ``kadane_core``, as does the
decimating power-of-two search (the same widths, each tested only at the starts of its own
grid because the stream is halved between widths). The agreement of the three circular boxcar
references is asserted in ``tests/test_core.py``.
"""

from __future__ import annotations

import csv
from pathlib import Path

from kadane_core import (
    generate_consecutive_width_trials,
    generate_fredda_width_trials,
    generate_geometric_width_trials,
    generate_heimdall_width_trials,
    generate_power2_width_trials,
)

RESULTS = Path(__file__).resolve().parents[1] / "results"
FIELDS = ["bank", "generator", "parameters", "boundary", "n_widths", "max_width", "widths_preview", "role"]


def main() -> int:
    banks = [
        ("heimdall_power2_default", "generate_heimdall_width_trials", "boxcar_max=64",
         generate_heimdall_width_trials(64), "logarithmic production-style width bank"),
        ("fredda_consecutive_default", "generate_fredda_width_trials", "boxcar_max=32",
         generate_fredda_width_trials(32), "dense consecutive trial-width bank"),
        ("power2", "generate_power2_width_trials", "max_width=64",
         generate_power2_width_trials(64), "explicit power-of-two trial-width bank"),
        ("consecutive", "generate_consecutive_width_trials", "max_width=16",
         generate_consecutive_width_trials(16), "explicit dense trial-width bank"),
        ("power2_decimate", "single_pulse_snr_decimate", "max_width=64",
         generate_power2_width_trials(64),
         "power-of-two widths at the offsets of their own grid only; the stream is halved between widths, N + N/2 + ... < 2N work"),
        ("geometric", "generate_geometric_width_trials", "max_width=128 ratio=1.5",
         generate_geometric_width_trials(128, 1.5),
         "riptide / CoherentSearch.jl geometric trial-width bank, w -> max(floor(1.5 w), w + 1)"),
    ]
    boundary = {"power2_decimate": "linear"}  # the rest have a linear and a circular kernel
    RESULTS.mkdir(parents=True, exist_ok=True)
    path = RESULTS / "baseline_definitions.csv"
    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(FIELDS)
        for bank, generator, parameters, widths, role in banks:
            preview = " ".join(str(int(w)) for w in widths[:10]) + (" ..." if len(widths) > 10 else "")
            writer.writerow([bank, generator, parameters, boundary.get(bank, "linear_or_circular"),
                             len(widths), int(widths.max()), preview, role])
    print(f"wrote {path.relative_to(RESULTS.parents[1])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
