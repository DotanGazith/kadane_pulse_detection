//! Rust ports of the `kadane_core` search kernels over stream-interleaved float32 blocks, and the
//! Kadane bound gate, behind a C ABI for `kadane_core.rust` (ctypes).
//!
//! Every function takes a block of `n` rows of `s` streams (`x[t * s + lane]`) and writes, per
//! stream, (snr, width, start) to `snr`, `width`, `start` (each `s` long); each returns what its
//! `kadane_core` kernel returns. Return codes: 0 ok, 1 empty streams, 2 streams too long for
//! float32 positions.

pub mod block;
pub mod boxcar;
pub mod boxcar_ext;
pub mod exact;
pub mod exact_f32;
pub mod gate;
pub mod kadane;
pub mod simd;

use block::with_block;
use std::slice::from_raw_parts_mut as out;

/// # Safety
/// `x` holds `n * s` floats, `biases` `nb`, and each output `s` items.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn kr_kadane_bank(x: *const f32, n: usize, s: usize, biases: *const f32, nb: usize,
                                        snr: *mut f32, width: *mut i64, start: *mut i64) -> i32 {
    if n == 0 {
        return 1;
    }
    if n >= kadane::F32_MAX_SAMPLES {
        return 2;
    }
    unsafe {
        let biases = std::slice::from_raw_parts(biases, nb);
        with_block(x, n, s, |blk| kadane::kadane_bank(blk, biases, out(snr, s), out(width, s), out(start, s)));
    }
    0
}

/// # Safety
/// As [`kr_kadane_bank`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn kr_kadane_decimate(x: *const f32, n: usize, s: usize, bias: f64, decimated_bias: f64,
                                            factor: i64, snr: *mut f32, width: *mut i64, start: *mut i64) -> i32 {
    if n == 0 {
        return 1;
    }
    if n >= kadane::F32_MAX_SAMPLES {
        return 2;
    }
    unsafe {
        with_block(x, n, s, |blk| {
            kadane::kadane_decimate(blk, bias, decimated_bias, factor, out(snr, s), out(width, s), out(start, s))
        });
    }
    0
}

/// # Safety
/// As [`kr_kadane_bank`], with `widths` holding `nw` items.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn kr_prefix_bank(x: *const f32, n: usize, s: usize, widths: *const i64, nw: usize,
                                        snr: *mut f32, width: *mut i64, start: *mut i64) -> i32 {
    unsafe {
        let widths = if nw == 0 { &[][..] } else { std::slice::from_raw_parts(widths, nw) };
        with_block(x, n, s, |blk| boxcar::prefix_bank(blk, widths, out(snr, s), out(width, s), out(start, s)));
    }
    0
}

/// # Safety
/// As [`kr_kadane_bank`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn kr_decimate_scan(x: *const f32, n: usize, s: usize, max_width: i64, snr: *mut f32,
                                          width: *mut i64, start: *mut i64) -> i32 {
    unsafe {
        with_block(x, n, s, |blk| boxcar::decimate_scan(blk, max_width, out(snr, s), out(width, s), out(start, s)));
    }
    0
}

/// # Safety
/// As [`kr_kadane_bank`], with `nflag` holding `s` items (flagged ends per stream).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn kr_kadane_gate(x: *const f32, n: usize, s: usize, bias: f32, threshold: f64,
                                        max_width: i64, snr: *mut f32, width: *mut i64, start: *mut i64,
                                        nflag: *mut i64) -> i32 {
    if n >= kadane::F32_MAX_SAMPLES {
        return 2;
    }
    unsafe {
        with_block(x, n, s, |blk| {
            gate::kadane_gate(blk, bias, threshold, max_width.max(0) as usize, out(snr, s), out(width, s),
                              out(start, s), out(nflag, s))
        });
    }
    0
}

/// The gate's float32 cut on the running sum (for checks against `kadane_core.core.gate_cut`).
#[unsafe(no_mangle)]
pub extern "C" fn kr_gate_cut(bias: f32, threshold: f64, max_width: i64) -> f32 {
    gate::gate_cut(bias, threshold, max_width.max(0) as usize)
}

/// # Safety
/// As [`kr_kadane_bank`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn kr_threshold_scan(x: *const f32, n: usize, s: usize, eta: f64, max_width: i64, snr: *mut f32,
                                           width: *mut i64, start: *mut i64) -> i32 {
    if n == 0 {
        return 1;
    }
    unsafe {
        with_block(x, n, s, |blk| {
            exact::threshold_scan(blk, eta, max_width.max(1) as usize, out(snr, s), out(width, s), out(start, s))
        });
    }
    0
}

/// # Safety
/// As [`kr_kadane_bank`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn kr_threshold_scan_f32(x: *const f32, n: usize, s: usize, eta: f64, max_width: i64,
                                               snr: *mut f32, width: *mut i64, start: *mut i64) -> i32 {
    if n == 0 {
        return 1;
    }
    if n >= 1 << 24 {
        return 2;
    }
    unsafe {
        with_block(x, n, s, |blk| {
            exact_f32::threshold_scan(blk, eta, max_width.max(1) as usize, out(snr, s), out(width, s), out(start, s))
        });
    }
    0
}

/// Half-shifted (50%-overlapping) decimated power-of-two scan.
///
/// # Safety
/// As [`kr_kadane_bank`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn kr_decimate_halfshift_scan(x: *const f32, n: usize, s: usize, max_width: i64,
                                                    snr: *mut f32, width: *mut i64, start: *mut i64) -> i32 {
    unsafe {
        with_block(x, n, s, |blk| {
            boxcar_ext::decimate_halfshift_scan(blk, max_width, out(snr, s), out(width, s), out(start, s))
        });
    }
    0
}

/// Generic multi-stage decimated multi-tap boxcar scan (CSR stage layout).
/// Return codes: 0 ok, 3 invalid stage/tap/stride specification.
///
/// # Safety
/// `x` holds `n * s` floats; `stage_decim` and `stage_strides` hold `n_stages` items; `tap_offsets`
/// holds `n_stages + 1` items; `taps` holds `tap_offsets[n_stages]` items; each output holds `s`.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn kr_decimated_multitap_scan(x: *const f32, n: usize, s: usize, n_stages: usize,
                                                    stage_decim: *const i64, tap_offsets: *const i64,
                                                    taps: *const i64, stage_strides: *const i64, snr: *mut f32,
                                                    width: *mut i64, start: *mut i64) -> i32 {
    if n_stages == 0 {
        return 3;
    }
    unsafe {
        let stage_decim = std::slice::from_raw_parts(stage_decim, n_stages);
        let tap_offsets = std::slice::from_raw_parts(tap_offsets, n_stages + 1);
        let stage_strides = std::slice::from_raw_parts(stage_strides, n_stages);
        if tap_offsets[0] != 0 {
            return 3;
        }
        for st in 0..n_stages {
            if tap_offsets[st + 1] <= tap_offsets[st] {
                return 3;
            }
        }
        let total_taps = tap_offsets[n_stages] as usize;
        let taps = std::slice::from_raw_parts(taps, total_taps);
        with_block(x, n, s, |blk| {
            boxcar_ext::decimated_multitap_scan(blk, stage_decim, tap_offsets, taps, stage_strides, out(snr, s),
                                                out(width, s), out(start, s))
        })
    }
}
