//! The Kadane bound gate: `kadane_core.core.kadane_gate_snr` on every stream of a block.
//!
//! For any window W of width w ending at sample i, S_W - b w <= c_i, Kadane's running biased sum
//! after sample i. A window reaching SNR T forces c_i >= cut = min_w (T sqrt(w) - b w), so a
//! value-only Kadane pass (the four vector operations of K = 1 per sample) finds every end at
//! which some window can reach T. The hot loop keeps, per segment of 64 rows, the running sum at
//! the segment's start and the maximum of c over it; a segment whose maximum reaches the cut is
//! replayed per stream, and at each end that reaches it every width 1..W is scored exactly (float64
//! sums from the end backwards). The result is the dense search's whenever that reaches T.

use crate::block::Block;
use crate::simd::{SWEEP, V, W};

pub const GATE_MARGIN: f64 = 0.05; // the smallest allowance for the float32 rounding of c, in noise sigma
pub const GATE_ROUNDING: f64 = 3.0 / 16777216.0; // 3 u, u = 2^-24: the allowance per step and unit of the sum
pub const GATE_ROUNDING_MAX_WIDTH: usize = 1 << 22; // widths up to which GATE_ROUNDING bounds the rounding
pub const SEGMENT: usize = 64; // rows per segment of the hot loop

/// `kadane_core.core.gate_allowance`: what a cut for widths up to `w_hi` is lowered by for the float32
/// rounding of c, max(GATE_MARGIN, 3 u w_hi (T sqrt(w_hi) + b)); infinite past GATE_ROUNDING_MAX_WIDTH.
/// At the end of the window of a stream's maximum M >= T, c falls short of its exact value by less.
pub fn gate_allowance(threshold: f64, bias: f64, w_hi: usize) -> f64 {
    if w_hi > GATE_ROUNDING_MAX_WIDTH {
        return f64::INFINITY;
    }
    GATE_MARGIN.max(GATE_ROUNDING * w_hi as f64 * (threshold * (w_hi as f64).sqrt() + bias))
}

/// `kadane_core.core.gate_cut`: min_w (T sqrt(w) - b w) less [`gate_allowance`], rounded down to float32.
pub fn gate_cut(bias: f32, threshold: f64, max_width: usize) -> f32 {
    let b = bias as f64;
    let mut cut = f64::INFINITY;
    for w in 1..=max_width {
        cut = cut.min(threshold * (w as f64).sqrt() - b * w as f64);
    }
    cut -= gate_allowance(threshold, b, max_width);
    let c = cut as f32;
    if (c as f64) > cut { c.next_down() } else { c }
}

/// One step of the value-only pass in group `g` of the row at `p`: c += x - bias, then the running
/// maximum m and the reset of c, as `imax` with INT and as `max_num` without.
#[inline(always)]
unsafe fn kadane_step<const INT: bool>(p: *const f32, g: usize, bv: V, zero: V, c: &mut V, m: &mut V) {
    let x = unsafe { V::load(p.add(W * g)) };
    *c = c.add(x.sub(bv));
    if INT {
        *m = c.imax(*m);
        *c = c.imax(zero);
    } else {
        *m = c.max_num(*m);
        *c = c.max_num(zero);
    }
}

/// Lanes [col0, col0 + 16 G): the segments whose running maximum reaches `cut`, as
/// (segment, lane, c at the segment's start). With INT, `imax` keeps a NaN whose sign bit is clear (the
/// float `max_num` resets every NaN): a lane whose c turns NaN in a segment goes to `rest` instead, to be
/// replayed from that segment to the end, where the replay's reset ends the run at the NaN.
#[inline(never)]
unsafe fn gate_scan<const G: usize, const INT: bool>(blk: &Block, col0: usize, bias: f32, cut: f32,
                                                     out: &mut Vec<(u32, u32, f32)>, rest: &mut Vec<(u32, u32, f32)>) {
    let (sp, n, xp) = (blk.sp, blk.n, blk.x.as_ptr());
    let zero = V::splat(0.0);
    let lowest = V::splat(-f32::MAX);
    let bv = V::splat(bias);
    let cv = V::splat(cut);
    let mut c = [zero; G];
    for seg in 0..n.div_ceil(SEGMENT) {
        let r0 = seg * SEGMENT;
        let r1 = (r0 + SEGMENT).min(n);
        let c0 = c;
        let mut m = [lowest; G];
        if G <= SWEEP {
            for row in r0..r1 {
                let p = unsafe { xp.add(row * sp + col0) };
                for g in 0..G {
                    unsafe { kadane_step::<INT>(p, g, bv, zero, &mut c[g], &mut m[g]) };
                }
            }
        } else {
            // SWEEP groups at a time, so that their running sums and maxima stay in registers (NEON)
            for g0 in (0..G).step_by(SWEEP) {
                for row in r0..r1 {
                    let p = unsafe { xp.add(row * sp + col0) };
                    for g in g0..G.min(g0 + SWEEP) {
                        unsafe { kadane_step::<INT>(p, g, bv, zero, &mut c[g], &mut m[g]) };
                    }
                }
            }
        }
        if INT {
            for g in 0..G {
                if !c[g].any_nan() {
                    continue; // the usual case, and a cheaper test than the two masks below
                }
                // NaN now (c >= c fails) and not at the segment's start: the NaN arrived in this segment
                let mut fresh = !c[g].ge_mask(c[g]) & c0[g].ge_mask(c0[g]);
                let start = c0[g].to_array();
                while fresh != 0 {
                    let i = fresh.trailing_zeros() as usize;
                    rest.push((seg as u32, (col0 + W * g + i) as u32, start[i]));
                    fresh &= fresh - 1;
                }
            }
        }
        let mut any = 0;
        for mg in &m {
            any |= mg.ge_mask(cv);
        }
        if any != 0 {
            for g in 0..G {
                let mut mask = m[g].ge_mask(cv);
                let start = c0[g].to_array();
                while mask != 0 {
                    let i = mask.trailing_zeros() as usize;
                    out.push((seg as u32, (col0 + W * g + i) as u32, start[i]));
                    mask &= mask - 1;
                }
            }
        }
    }
}

/// The best window ending at sample `i` of `lane`: widths 1..=min(W, i + 1), float64 sums added
/// from the end backwards, times 1/sqrt(w); (snr, width), the first width on a tie.
struct EndScan {
    lane: usize,
    i: usize,
    total: f64,
    best: f64,
    best_w: usize,
}

/// [`EndScan`]s of several ends, four interleaved so their addition chains overlap.
fn scan_ends(blk: &Block, inv_sqrt: &[f64], max_width: usize, ends: &mut [EndScan]) {
    #[inline(always)]
    fn step(blk: &Block, inv_sqrt: &[f64], e: &mut EndScan, w: usize) {
        e.total += blk.at(e.i + 1 - w, e.lane) as f64;
        let v = e.total * inv_sqrt[w];
        if v > e.best {
            e.best = v;
            e.best_w = w;
        }
    }
    for group in ends.chunks_mut(4) {
        let common = group.iter().map(|e| max_width.min(e.i + 1)).min().unwrap_or(0);
        if let [a, b, c, d] = group {
            for w in 1..=common {
                step(blk, inv_sqrt, a, w);
                step(blk, inv_sqrt, b, w);
                step(blk, inv_sqrt, c, w);
                step(blk, inv_sqrt, d, w);
            }
            for e in group.iter_mut() {
                for w in common + 1..=max_width.min(e.i + 1) {
                    step(blk, inv_sqrt, e, w);
                }
            }
        } else {
            for e in group.iter_mut() {
                for w in 1..=max_width.min(e.i + 1) {
                    step(blk, inv_sqrt, e, w);
                }
            }
        }
    }
}

/// Per stream (snr, width, start, flagged ends); snr = -float32 max and width 0 when nothing fires.
#[allow(clippy::too_many_arguments)]
pub fn kadane_gate(blk: &Block, bias: f32, threshold: f64, max_width: usize, snr: &mut [f32], wout: &mut [i64],
                   sout: &mut [i64], nflag: &mut [i64]) {
    let cut = gate_cut(bias, threshold, max_width);
    kadane_gate_bank(blk, &[bias], &[cut], max_width, snr, wout, sout, nflag);
}

/// One value-only pass per (bias, cut), the ends any pass flags scored over the dense widths
/// 1..=max_width (per lane in sample order); [`kadane_gate`] is the case of one pass.
#[allow(clippy::too_many_arguments)]
fn kadane_gate_bank(blk: &Block, biases: &[f32], cuts: &[f32], max_width: usize, snr: &mut [f32],
                        wout: &mut [i64], sout: &mut [i64], nflag: &mut [i64]) {
    let (n, s) = (blk.n, blk.s);
    let mut flagged: Vec<(u32, u32)> = Vec::new(); // (lane, end)
    let mut survivors = Vec::new();
    let mut rest = Vec::new();
    for (&bias, &cut) in biases.iter().zip(cuts) {
        survivors.clear();
        rest.clear();
        for (col0, g) in blk.bands() {
            unsafe {
                // with a positive cut the integer maxima decide `max c >= cut` exactly (see simd::V::imax)
                match (g, cut > 0.0) {
                    (4, true) => gate_scan::<4, true>(blk, col0, bias, cut, &mut survivors, &mut rest),
                    (2, true) => gate_scan::<2, true>(blk, col0, bias, cut, &mut survivors, &mut rest),
                    (_, true) => gate_scan::<1, true>(blk, col0, bias, cut, &mut survivors, &mut rest),
                    (4, false) => gate_scan::<4, false>(blk, col0, bias, cut, &mut survivors, &mut rest),
                    (2, false) => gate_scan::<2, false>(blk, col0, bias, cut, &mut survivors, &mut rest),
                    (_, false) => gate_scan::<1, false>(blk, col0, bias, cut, &mut survivors, &mut rest),
                }
            }
        }
        // replay the flagged segments for their flagged ends, and the lanes that turned NaN to the end
        let segments = survivors.iter().map(|&e| (e, SEGMENT)).chain(rest.iter().map(|&e| (e, n)));
        for ((seg, lane, c0), len) in segments {
            if lane as usize >= s {
                continue;
            }
            let r0 = seg as usize * SEGMENT;
            let mut c = c0;
            for i in r0..(r0 + len).min(n) {
                c += blk.at(i, lane as usize) - bias;
                if c >= cut {
                    flagged.push((lane, i as u32));
                }
                if !(c >= 0.0) {
                    // below zero or NaN: a NaN ends the run
                    c = 0.0;
                }
            }
        }
    }
    if biases.len() > 1 {
        flagged.sort_unstable();
        flagged.dedup();
    }
    let mut ends: Vec<EndScan> = flagged
        .iter()
        .map(|&(lane, i)| EndScan { lane: lane as usize, i: i as usize, total: 0.0, best: f64::MIN, best_w: 0 })
        .collect();
    let inv_sqrt: Vec<f64> = (0..=max_width).map(|w| 1.0 / (w as f64).sqrt()).collect();
    scan_ends(blk, &inv_sqrt, max_width, &mut ends);
    let mut best = vec![f64::MIN; s];
    wout[..s].fill(0);
    sout[..s].fill(0);
    nflag[..s].fill(0);
    for e in &ends {
        nflag[e.lane] += 1;
        if e.best_w > 0 && e.best > best[e.lane] {
            best[e.lane] = e.best;
            wout[e.lane] = e.best_w as i64;
            sout[e.lane] = (e.i + 1 - e.best_w) as i64;
        }
    }
    for lane in 0..s {
        snr[lane] = if wout[lane] == 0 { -f32::MAX } else { best[lane] as f32 };
    }
}
