r"""Matplotlib geometry and type sizes for the manuscript figures (MNRAS, drawn at final size).

``mnras.cls`` sets ``\columnwidth`` = 244 pt and ``\textwidth`` = 508 pt (TeX points, 72.27 per
inch). Figures are drawn at exactly one of those widths and included with ``width=\columnwidth``
or ``width=\textwidth``, so a size chosen here is the size printed on the page: 8 pt for axis
labels and titles (MNRAS body text is 9 pt) and 7 pt for tick labels and legends.

Kept out of :mod:`kadane_core` (the package ``__init__``) so that importing the engine never
imports matplotlib, which is an optional dependency.
"""

from __future__ import annotations

_PT_PER_INCH = 72.27
COLUMN_WIDTH_IN = 244.0 / _PT_PER_INCH  # 3.38 in (86 mm): one MNRAS column
TEXT_WIDTH_IN = 508.0 / _PT_PER_INCH  # 7.03 in (179 mm): both columns

RC: dict[str, object] = {
    "font.size": 8.0,
    "axes.titlesize": 8.0,
    "axes.labelsize": 8.0,
    "xtick.labelsize": 7.0,
    "ytick.labelsize": 7.0,
    "legend.fontsize": 7.0,
    "legend.title_fontsize": 7.0,
    "legend.framealpha": 0.9,
    "legend.borderpad": 0.4,
    "legend.handlelength": 1.8,
    "legend.labelspacing": 0.3,
    "lines.linewidth": 1.0,
    "lines.markersize": 4.0,
    "axes.linewidth": 0.6,
    "axes.titlepad": 4.0,
    "axes.labelpad": 2.5,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.minor.width": 0.4,
    "ytick.minor.width": 0.4,
    "xtick.major.size": 3.0,
    "ytick.major.size": 3.0,
    "xtick.minor.size": 1.8,
    "ytick.minor.size": 1.8,
    "pdf.fonttype": 42,  # embed TrueType, not Type 3: survives journal PDF checks, text stays searchable
    "ps.fonttype": 42,
}


def apply_rc() -> None:
    """Install :data:`RC` into matplotlib's global ``rcParams``; call before creating figures."""
    import matplotlib

    matplotlib.rcParams.update(RC)
