"""Single source of truth for surveyed FRB/pulsar boxcar search comparators (W_max = 128).

All specifications are clean-room mathematical definitions extracted from published papers and
public specifications: width banks, decimation schedules, and stride rules, paired with unified
dispatchers for the scalar Numba oracles (:mod:`kadane_core.core`) and the stream-interleaved
Rust SIMD kernels (:mod:`kadane_core.rust`, imported lazily on call).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal, cast

import numpy as np
import numpy.typing as npt

from kadane_core.core import (
    single_pulse_snr_decimate,
    single_pulse_snr_decimate_halfshift,
    single_pulse_snr_decimated_multitap,
    single_pulse_snr_prefix,
)

StageSpec = tuple[int, tuple[int, ...], int]
ComparatorKind = Literal["prefix", "decimate", "decimate_halfshift", "decimated_multitap"]
ComparatorFamily = Literal["decimated", "full_offset"]
RustResult = tuple[npt.NDArray[np.float32], npt.NDArray[np.int64], npt.NDArray[np.int64]]


@dataclass(frozen=True)
class BoxcarComparatorSpec:
    """Declarative specification of a linear single-pulse boxcar search bank."""

    key: str
    timing_key: str
    recovery_key: str
    label: str
    family: ComparatorFamily
    kind: ComparatorKind
    in_figure3: bool
    citation: str
    max_width: int | None = None
    widths: tuple[int, ...] | None = None
    stages: tuple[StageSpec, ...] | None = None

    def effective_widths(self) -> tuple[int, ...]:
        """Native-sample trial widths evaluated by this bank."""
        if self.kind == "prefix":
            if self.widths is None:
                raise ValueError(f"{self.key}: prefix comparator requires widths")
            return self.widths
        if self.kind in ("decimate", "decimate_halfshift"):
            if self.max_width is None or self.max_width < 1:
                raise ValueError(f"{self.key}: {self.kind} comparator requires max_width >= 1")
            out: list[int] = []
            w = 1
            while w <= self.max_width:
                out.append(w)
                w *= 2
            return tuple(out)
        if self.kind == "decimated_multitap":
            if self.stages is None:
                raise ValueError(f"{self.key}: decimated_multitap comparator requires stages")
            out = []
            d_cum = 1
            for decim, stage_taps, _stride in self.stages:
                d_cum *= decim
                for tap in stage_taps:
                    out.append(tap * d_cum)
            return tuple(out)
        raise ValueError(f"unknown comparator kind: {self.kind}")

    def equiv_passes(self) -> float:
        """Asymptotic window evaluations per native input sample."""
        if self.kind == "prefix":
            if self.widths is None:
                raise ValueError(f"{self.key}: prefix comparator requires widths")
            return float(len(self.widths))
        if self.kind == "decimate":
            return sum(1.0 / w for w in self.effective_widths())
        if self.kind == "decimate_halfshift":
            return sum(1.0 if w == 1 else 2.0 / w for w in self.effective_widths())
        if self.kind == "decimated_multitap":
            if self.stages is None:
                raise ValueError(f"{self.key}: decimated_multitap comparator requires stages")
            total = 0.0
            d_cum = 1
            for decim, stage_taps, stride in self.stages:
                d_cum *= decim
                total += len(stage_taps) / (d_cum * stride)
            return total
        raise ValueError(f"unknown comparator kind: {self.kind}")


COMPARATORS: dict[str, BoxcarComparatorSpec] = {
    "sigproc_seek": BoxcarComparatorSpec(
        key="sigproc_seek",
        timing_key="sigproc_seek",
        recovery_key="boxcar_sigproc_seek_max128",
        label="SIGPROC seek (half-shifted pow-2)",
        family="decimated",
        kind="decimate_halfshift",
        in_figure3=True,
        citation="Lorimer & Kramer (2004); Keane & Petroff (2015); SIGPROC seek -pulse",
        max_width=128,
    ),
    "igrid_ig1": BoxcarComparatorSpec(
        key="igrid_ig1",
        timing_key="igrid_ig1",
        recovery_key="boxcar_igrid_ig1_max128",
        label="IGRID IG(1) (Adamek & Armour 2020)",
        family="decimated",
        kind="decimated_multitap",
        in_figure3=True,
        citation="Adamek & Armour (2020), ApJS 247, 56 (arXiv:1910.08324), Sec. 3.2 IG(1)",
        stages=(
            (1, (1, 2, 3, 4, 6), 1),
            (2, (4, 6), 1),
            (2, (4, 6), 1),
            (2, (4, 6), 1),
            (2, (4, 6), 1),
            (2, (4,), 1),
        ),
    ),
    "astroaccelerate_boxdit": BoxcarComparatorSpec(
        key="astroaccelerate_boxdit",
        timing_key="astroaccelerate_boxdit",
        recovery_key="boxcar_astroaccelerate_boxdit_max128",
        label="AstroAccelerate BoxDIT",
        family="decimated",
        kind="decimated_multitap",
        in_figure3=True,
        citation="Adamek & Armour (2020), ApJS 247, 56 (arXiv:1910.08324), Sec. 3.1; AstroAccelerate",
        stages=(
            (1, tuple(range(1, 33)), 1),
            (2, tuple(range(17, 33)), 1),
            (2, tuple(range(17, 33)), 1),
        ),
    ),
    "heimdall_power2": BoxcarComparatorSpec(
        key="heimdall_power2",
        timing_key="power2",
        recovery_key="boxcar_power2_max128",
        label="Heimdall / pow-2",
        family="full_offset",
        kind="prefix",
        in_figure3=True,
        citation="Barsdell et al. (2012), MNRAS 422, 379; Heimdall",
        widths=(1, 2, 4, 8, 16, 32, 64, 128),
    ),
    "riptide_1p5": BoxcarComparatorSpec(
        key="riptide_1p5",
        timing_key="geometric1p5",
        recovery_key="boxcar_geometric1p5_max128",
        label="riptide 1.5x (1..94)",
        family="full_offset",
        kind="prefix",
        in_figure3=True,
        citation="Morello et al. (2020), MNRAS 497, 4654 (riptide wtsp=1.5); CoherentSearch.jl",
        widths=(1, 2, 3, 4, 6, 9, 13, 19, 28, 42, 63, 94),
    ),
    "geometric_1p5_cap128": BoxcarComparatorSpec(
        key="geometric_1p5_cap128",
        timing_key="geometric1p5_cap128",
        recovery_key="boxcar_geometric1p5_cap128",
        label="Geometric 1.5x (+128)",
        family="full_offset",
        kind="prefix",
        in_figure3=True,
        citation="Endpoint-capped 1.5x geometric bank (1..94 plus 128)",
        widths=(1, 2, 3, 4, 6, 9, 13, 19, 28, 42, 63, 94, 128),
    ),
    "presto_downfact": BoxcarComparatorSpec(
        key="presto_downfact",
        timing_key="presto128",
        recovery_key="boxcar_presto_downfact_max128",
        label="PRESTO downfact (1..100)",
        family="full_offset",
        kind="prefix",
        in_figure3=False,
        citation="Ransom (2001, 2011), PRESTO single_pulse_search.py",
        widths=(1, 2, 3, 4, 6, 9, 14, 20, 30, 45, 70, 100),
    ),
    "dense128": BoxcarComparatorSpec(
        key="dense128",
        timing_key="dense128",
        recovery_key="boxcar_dense",
        label="Dense 1..128 (exact / scaled FREDDA)",
        family="full_offset",
        kind="prefix",
        in_figure3=True,
        citation="Exact brute-force reference; scaled FREDDA (Bannister et al. 2019)",
        widths=tuple(range(1, 129)),
    ),
    "decimated_power2": BoxcarComparatorSpec(
        key="decimated_power2",
        timing_key="decimated_power2",
        recovery_key="boxcar_power2_decimate_max128",
        label="Aligned pow-2 (legacy)",
        family="decimated",
        kind="decimate",
        in_figure3=False,
        citation="Cordes & McLaughlin (2003); dedisperse_all / AMBER aligned block averaging",
        max_width=128,
    ),
}

FIGURE3_BOXCAR_KEYS: tuple[str, ...] = tuple(
    key for key, spec in COMPARATORS.items() if spec.in_figure3
)


def _resolve_spec(spec: BoxcarComparatorSpec | str) -> BoxcarComparatorSpec:
    if isinstance(spec, str):
        return COMPARATORS[spec]
    return spec


def run_comparator_scalar(
    spec: BoxcarComparatorSpec | str,
    signal: npt.NDArray[np.float32],
) -> tuple[float, int, int]:
    """Run a registered boxcar comparator on one 1-D ``float32`` stream via its scalar oracle."""
    resolved = _resolve_spec(spec)
    sig = np.ascontiguousarray(signal, dtype=np.float32)
    if resolved.kind == "prefix":
        if resolved.widths is None:
            raise ValueError(f"{resolved.key}: missing widths")
        return single_pulse_snr_prefix(sig, np.asarray(resolved.widths, dtype=np.int64))
    if resolved.kind == "decimate":
        if resolved.max_width is None:
            raise ValueError(f"{resolved.key}: missing max_width")
        return single_pulse_snr_decimate(sig, resolved.max_width)
    if resolved.kind == "decimate_halfshift":
        if resolved.max_width is None:
            raise ValueError(f"{resolved.key}: missing max_width")
        return single_pulse_snr_decimate_halfshift(sig, resolved.max_width)
    if resolved.kind == "decimated_multitap":
        if resolved.stages is None:
            raise ValueError(f"{resolved.key}: missing stages")
        return single_pulse_snr_decimated_multitap(sig, resolved.stages)
    raise ValueError(f"unknown comparator kind: {resolved.kind}")


def run_comparator_rust(
    spec: BoxcarComparatorSpec | str,
    block: npt.NDArray[np.float32],
) -> RustResult:
    """Run a registered boxcar comparator on an interleaved ``(N, S)`` block via Rust SIMD."""
    from kadane_core import rust

    resolved = _resolve_spec(spec)
    if resolved.kind == "prefix":
        if resolved.widths is None:
            raise ValueError(f"{resolved.key}: missing widths")
        return rust.single_pulse_snr_prefix_interleaved(block, np.asarray(resolved.widths, dtype=np.int64))
    if resolved.kind == "decimate":
        if resolved.max_width is None:
            raise ValueError(f"{resolved.key}: missing max_width")
        return rust.single_pulse_snr_decimate_interleaved(block, resolved.max_width)
    if resolved.kind == "decimate_halfshift":
        if resolved.max_width is None:
            raise ValueError(f"{resolved.key}: missing max_width")
        fn_half = cast(
            Callable[[npt.NDArray[np.float32], int], RustResult],
            rust.__dict__["single_pulse_snr_decimate_halfshift_interleaved"],
        )
        return fn_half(block, resolved.max_width)
    if resolved.kind == "decimated_multitap":
        if resolved.stages is None:
            raise ValueError(f"{resolved.key}: missing stages")
        fn_mt = cast(
            Callable[[npt.NDArray[np.float32], tuple[StageSpec, ...]], RustResult],
            rust.__dict__["single_pulse_snr_decimated_multitap_interleaved"],
        )
        return fn_mt(block, resolved.stages)
    raise ValueError(f"unknown comparator kind: {resolved.kind}")
