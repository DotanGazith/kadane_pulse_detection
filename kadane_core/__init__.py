"""Kadane max-subarray surrogate for boxcar (rectangular-pulse) search.

Shared engine imported by every study area (``01_context``, ``02_statistics``,
``03_timing``) and by the paper assembly in ``04_publication``. The numerical
implementation lives in :mod:`kadane_core.core` (the scalar kernels, which are also the test
oracles) and :mod:`kadane_core.simd` (the same searches over stream-interleaved blocks, one stream
per vector lane; some written as explicit vector code with :mod:`kadane_core.vector`); this module
re-exports their public API.
"""

from __future__ import annotations

from kadane_core.banks import (
    COMPARATORS,
    FIGURE3_BOXCAR_KEYS,
    BoxcarComparatorSpec,
    run_comparator_rust,
    run_comparator_scalar,
)
from kadane_core.capped import threshold_best_capped, threshold_scan_capped, threshold_scan_capped_interleaved
from kadane_core.core import (
    boxcar_snr_brute,
    boxcar_snr_naive,
    boxcar_snr_prefix,
    generate_consecutive_width_trials,
    generate_fredda_width_trials,
    generate_geometric_width_trials,
    generate_heimdall_width_trials,
    generate_power2_width_trials,
    kadane_bias_snr,
    kadane_bias_snr_circular,
    kadane_bias_snr_decimate,
    kadane_bias_snr_decimate_circular,
    kadane_one,
    kadane_one_circular,
    single_pulse_snr_decimate,
    single_pulse_snr_decimate_halfshift,
    single_pulse_snr_decimated_multitap,
    single_pulse_snr_prefix,
)
from kadane_core.simd import (
    boxcar_snr_prefix_interleaved,
    interleave_streams,
    kadane_bias_snr_circular_interleaved,
    kadane_bias_snr_circular_interleaved_f32,
    kadane_bias_snr_decimate_circular_interleaved,
    kadane_bias_snr_decimate_circular_interleaved_f32,
    kadane_bias_snr_decimate_interleaved,
    kadane_bias_snr_decimate_interleaved_f32,
    kadane_bias_snr_interleaved,
    kadane_bias_snr_interleaved_f32,
    single_pulse_snr_decimate_interleaved,
    single_pulse_snr_prefix_interleaved,
)

__all__ = [
    # boxcar (brute-force reference) search
    "single_pulse_snr_prefix",  # linear
    "single_pulse_snr_decimate",  # linear; power-of-two widths at aligned offsets only
    "single_pulse_snr_decimate_halfshift",  # linear; half-shifted power-of-two (SIGPROC seek)
    "single_pulse_snr_decimated_multitap",  # linear; multi-stage decimated multi-tap pyramid
    "boxcar_snr_prefix",  # circular; naive/brute are its exhaustive test oracles
    "boxcar_snr_naive",
    "boxcar_snr_brute",
    # registered FRB/pulsar boxcar comparators
    "BoxcarComparatorSpec",
    "COMPARATORS",
    "FIGURE3_BOXCAR_KEYS",
    "run_comparator_scalar",
    "run_comparator_rust",
    # width-trial banks
    "generate_power2_width_trials",
    "generate_consecutive_width_trials",
    "generate_heimdall_width_trials",
    "generate_fredda_width_trials",
    "generate_geometric_width_trials",  # riptide / CoherentSearch.jl: w -> max(floor(ratio w), w + 1)
    # Kadane surrogate
    "kadane_one",
    "kadane_one_circular",
    "kadane_bias_snr",
    "kadane_bias_snr_circular",
    "kadane_bias_snr_decimate",  # linear; one bias on the stream, one on the stream decimated by a factor
    "kadane_bias_snr_decimate_circular",  # both passes wrap; factor must divide N
    # exact threshold test with the width capped at max_width (linear)
    "threshold_scan_capped",  # first window above eta (one-pass stack on blocks + backward table)
    "threshold_best_capped",  # the same scan over the whole stream, window of largest margin
    "threshold_scan_capped_interleaved",  # on every stream of an (N, S) block, one at a time
    # SIMD over stream-interleaved blocks (N, S): each equals its oracle above, per stream
    "interleave_streams",
    "single_pulse_snr_prefix_interleaved",
    "boxcar_snr_prefix_interleaved",
    "single_pulse_snr_decimate_interleaved",
    "kadane_bias_snr_interleaved",
    "kadane_bias_snr_circular_interleaved",
    "kadane_bias_snr_decimate_interleaved",
    "kadane_bias_snr_decimate_circular_interleaved",
    # the Kadane kernels with float32 accumulation; windows re-scored on the block
    "kadane_bias_snr_interleaved_f32",
    "kadane_bias_snr_circular_interleaved_f32",
    "kadane_bias_snr_decimate_interleaved_f32",
    "kadane_bias_snr_decimate_circular_interleaved_f32",
]
