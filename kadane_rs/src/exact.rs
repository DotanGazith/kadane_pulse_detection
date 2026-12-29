//! The exact threshold test of `kadane_core.capped` on every stream of a block, `L` streams in lockstep.
//!
//! `threshold_scan` is `threshold_scan_capped_interleaved` (the one-pass threshold test with the width
//! capped: the stack scan restarted per block of W observations, plus the backward table of the
//! previous block) and returns what it returns. The streams of a group advance through the same
//! sample together; every stack loop runs until no stream of the group needs another pop, with the
//! per-stream test as a select, so a group pays one loop branch where single streams pay one each,
//! and the arithmetic of its streams overlaps. Square roots of the integer widths come from a table
//! (the same correctly rounded values), so every comparison is the Numba kernel's.
//!
//! With AVX-512 (the EPYC 9654) the scan runs explicit vector code instead, four groups of 8
//! streams per loop: each stack keeps its top entries in registers, pops refill them with masked
//! gathers and pushes spill them with masked scatters (`avx512`). The arithmetic is the
//! same, so the results are too; `tests/test_exact_rust.py` checks both paths against Numba.

use crate::block::Block;

const L: usize = 8;

#[inline(always)]
fn crossing_forward(i: f64, s_i: f64, j: f64, s_j: f64, eta: f64) -> f64 {
    let d = (s_j - s_i) / eta;
    let r = (j - i - d * d) / (2.0 * d);
    if d <= 0.0 { f64::INFINITY } else { j - 1.0 + r * r }
}

#[inline(always)]
fn crossing_backward(a: f64, s_a: f64, i: f64, s_i: f64, eta: f64) -> f64 {
    let d = (s_i - s_a) / eta;
    let r = (i - a - d * d) / (2.0 * d);
    if d * d >= i - a { f64::NEG_INFINITY } else { i - 1.0 + r * r }
}

/// Stacks of `L` streams, entry-major (`[depth * L + lane]`). Entry 0 is a sentinel (start 0, S = +inf,
/// edge `sentinel_edge`) that no pop removes, so no loop needs an "empty" test.
struct Stack {
    start: Vec<f64>,
    s: Vec<f64>,
    edge: Vec<f64>,
    top: [usize; L],
}

impl Stack {
    fn new(depth: usize, sentinel_edge: f64) -> Stack {
        let mut st = Stack { start: vec![0.0; (depth + 2) * L], s: vec![0.0; (depth + 2) * L],
                             edge: vec![0.0; (depth + 2) * L], top: [0; L] };
        for l in 0..L {
            st.s[l] = f64::INFINITY;
            st.edge[l] = sentinel_edge;
        }
        st
    }
    /// Push where `push`, as a write above the top in every lane (a dead slot where nothing is pushed).
    #[inline(always)]
    fn push_where(&mut self, push: &[bool; L], start: f64, s: &[f64; L], edge: &[f64; L]) {
        for l in 0..L {
            let k = (self.top[l] + 1) * L + l;
            self.start[k] = start;
            self.s[k] = s[l];
            self.edge[k] = edge[l];
            self.top[l] += push[l] as usize;
        }
    }
}

/// Per stream (snr, width, start) of the first window above `eta` (at the earliest end) with width
/// <= `max_width`, or (-inf, 0, 0).
pub fn threshold_scan(blk: &Block, eta: f64, max_width: usize, snr: &mut [f32], wout: &mut [i64], sout: &mut [i64]) {
    let (n, s) = (blk.n, blk.s);
    let w = max_width.min(n).max(1);
    let sq: Vec<f64> = (0..=w + 1).map(|k| (k as f64).sqrt()).collect();
    #[cfg(all(target_arch = "x86_64", target_feature = "avx512f", target_feature = "avx512dq"))]
    let (step, groups) = (avx512::GROUPS * L, true);
    #[cfg(not(all(target_arch = "x86_64", target_feature = "avx512f", target_feature = "avx512dq")))]
    let (step, groups) = (L, false);
    for g0 in (0..s).step_by(step) {
        let lanes = (s - g0).min(step);
        let found: Vec<Option<(usize, usize)>> = if groups {
            #[cfg(all(target_arch = "x86_64", target_feature = "avx512f", target_feature = "avx512dq"))]
            {
                avx512::scan_groups::<{ avx512::GROUPS }>(blk, g0, eta, w, &sq)
            }
            #[cfg(not(all(target_arch = "x86_64", target_feature = "avx512f", target_feature = "avx512dq")))]
            {
                unreachable!()
            }
        } else {
            scan_group(blk, g0, lanes, eta, w, &sq).to_vec()
        };
        for (l, f) in found.iter().enumerate().take(lanes) {
            let lane = g0 + l;
            match *f {
                Some((i, j)) => {
                    let mut total = 0.0f64;
                    for t in i - 1..j {
                        total += blk.at(t, lane) as f64;
                    }
                    snr[lane] = (total / ((j - i + 1) as f64).sqrt()) as f32;
                    wout[lane] = (j - i + 1) as i64;
                    sout[lane] = (i - 1) as i64;
                }
                None => {
                    snr[lane] = f32::NEG_INFINITY;
                    wout[lane] = 0;
                    sout[lane] = 0;
                }
            }
        }
    }
}

/// sqrt(k) for k = width, clamped into the table (the sentinel's own width is never used: its S is
/// +inf). The stack is down to its sentinel after a block start when no start was pushed, which a
/// running sum of +inf or NaN causes (`s_prev + eta < +inf` fails). Numba pushes a start there whose
/// threshold is +inf or NaN, so neither reports a window.
#[inline(always)]
fn sqrt_of(sq: &[f64], k: f64, w: usize) -> f64 {
    sq[(k as usize).min(w)]
}

/// The scan of streams g0 .. g0 + lanes; per stream the first (i, j), 1-based, or None.
#[allow(dead_code)]
fn scan_group(blk: &Block, g0: usize, lanes: usize, eta: f64, w: usize, sq: &[f64]) -> [Option<(usize, usize)>; L] {
    let n = blk.n;
    let mut found = [None; L];
    let mut live = [false; L];
    live[..lanes].fill(true);
    let mut n_live = lanes;
    let mut h = Stack::new(w + 1, f64::INFINITY);
    let mut g = Stack::new(w + 1, f64::NEG_INFINITY);
    // backward table of the previous block: start and its S for the end table_base + r
    let mut t_start = vec![0.0f64; (w + 1) * L];
    let mut t_s = vec![0.0f64; (w + 1) * L];
    let mut has_table = false;
    let mut table_base = 0usize;
    // S over the current block: cumbuf[(t - base) * L + l] = S_t, t = base..=base + w
    let mut cumbuf = vec![0.0f64; (w + 1) * L];
    let mut base = 0usize;
    let mut s_prev = [0.0f64; L];
    let mut s_cur = [0.0f64; L];
    let mut push = [false; L];
    let mut cross = [0.0f64; L];
    let mut active;
    for j in 1..=n {
        if (j - 1) % w == 0 {
            h.top = [0; L];
            base = j - 1;
            cumbuf[..L].copy_from_slice(&s_prev);
        }
        let row = (j - 1) * blk.sp + g0;
        let jf = j as f64;
        for l in 0..L {
            let x = if l < lanes { blk.x[row + l] as f64 } else { 0.0 };
            s_cur[l] = s_prev[l] + x;
            cumbuf[(j - base) * L + l] = s_cur[l];
        }
        // pop the pieces that end at or before j
        loop {
            let mut any = false;
            for l in 0..L {
                let pop = h.edge[h.top[l] * L + l] <= jf;
                h.top[l] -= pop as usize;
                any |= pop;
            }
            if !any {
                break;
            }
        }
        // does the new start j beat the top?
        for l in 0..L {
            let k = h.top[l] * L + l;
            push[l] = s_prev[l] + eta < h.s[k] + eta * sqrt_of(sq, jf - h.start[k] + 1.0, w);
            cross[l] = f64::INFINITY;
        }
        // pop the pieces the new start covers; cross = the end of the surviving top's piece
        active = push;
        loop {
            let mut any = false;
            for l in 0..L {
                let k = h.top[l] * L + l;
                let c = crossing_forward(h.start[k], h.s[k], jf, s_prev[l], eta);
                let stop = h.top[l] == 0 || c < h.edge[k];
                cross[l] = if active[l] && stop { c } else { cross[l] };
                let pop = active[l] && !stop;
                active[l] = pop;
                h.top[l] -= pop as usize;
                any |= pop;
            }
            if !any {
                break;
            }
        }
        h.push_where(&push, jf, &s_prev, &cross);
        // the threshold at j: the stack's start, or the previous block's table
        let r = j.wrapping_sub(table_base);
        let use_table = has_table && (1..w).contains(&r);
        let mut hit = false;
        for l in 0..L {
            let k = h.top[l] * L + l;
            let i = h.start[k];
            let thr = h.s[k] + eta * sqrt_of(sq, jf - i + 1.0, w);
            let (i2, thr2) = if use_table {
                let i2 = t_start[r * L + l];
                (i2, t_s[r * L + l] + eta * sqrt_of(sq, jf - i2 + 1.0, w))
            } else {
                (0.0, f64::INFINITY)
            };
            let (i, thr) = if thr2 < thr { (i2, thr2) } else { (i, thr) };
            let above = s_cur[l] - thr > 0.0;
            cross[l] = i; // reuse: the start of the window at j
            push[l] = above && live[l];
            hit |= push[l];
        }
        if hit {
            for l in 0..lanes {
                if push[l] {
                    found[l] = Some((cross[l] as usize, j));
                    live[l] = false;
                    n_live -= 1;
                }
            }
            if n_live == 0 {
                break;
            }
        }
        if j % w == 0 && w < n {
            backward_table(eta, j, w, base, sq, &cumbuf, &mut g, &mut t_start, &mut t_s);
            has_table = true;
            table_base = j;
        }
        s_prev = s_cur;
    }
    found
}

/// Algorithm 3 for the ends hi+1 .. hi+w-1, all streams of the group in lockstep.
#[allow(clippy::too_many_arguments, dead_code)]
fn backward_table(eta: f64, hi: usize, w: usize, base: usize, sq: &[f64], cumbuf: &[f64], g: &mut Stack,
                  t_start: &mut [f64], t_s: &mut [f64]) {
    g.top = [0; L];
    let mut push = [false; L];
    let mut cross = [0.0f64; L];
    let mut s_a = [0.0f64; L];
    let mut active;
    for t in (hi + 1..hi + w).rev() {
        let tf = t as f64;
        let a = t + 1 - w;
        let af = a as f64;
        loop {
            let mut any = false;
            for l in 0..L {
                let pop = g.edge[g.top[l] * L + l] > tf;
                g.top[l] -= pop as usize;
                any |= pop;
            }
            if !any {
                break;
            }
        }
        for l in 0..L {
            s_a[l] = cumbuf[(a - 1 - base) * L + l];
            let k = g.top[l] * L + l;
            push[l] = s_a[l] + eta * sq[w] < g.s[k] + eta * sqrt_of(sq, tf - g.start[k] + 1.0, w);
            cross[l] = f64::NEG_INFINITY;
        }
        active = push;
        loop {
            let mut any = false;
            for l in 0..L {
                let k = g.top[l] * L + l;
                let c = crossing_backward(af, s_a[l], g.start[k], g.s[k], eta);
                let stop = g.top[l] == 0 || c > g.edge[k];
                cross[l] = if active[l] && stop { c } else { cross[l] };
                let pop = active[l] && !stop;
                active[l] = pop;
                g.top[l] -= pop as usize;
                any |= pop;
            }
            if !any {
                break;
            }
        }
        g.push_where(&push, af, &s_a, &cross);
        for l in 0..L {
            let k = g.top[l] * L + l;
            t_start[(t - hi) * L + l] = g.start[k];
            t_s[(t - hi) * L + l] = g.s[k];
        }
    }
}

/// The threshold scan of a group of 8 streams with AVX-512: the stack tops in one register, stack reads
/// as gathers, pushes as scatters, every per-stream decision a mask. The same arithmetic, in the same
/// order, as [`scan_group`] (no fused multiply-adds), so the same result.
#[cfg(all(target_arch = "x86_64", target_feature = "avx512f", target_feature = "avx512dq"))]
mod avx512 {
    use super::{Block, Stack, L};
    use core::arch::x86_64::*;

    /// groups of 8 streams per loop (a block of 64 streams is 2 loops of 4 groups)
    pub const GROUPS: usize = 4;


    #[inline(always)]
    unsafe fn slot(top: __m512i, iota: __m512i) -> __m512i {
        unsafe { _mm512_add_epi64(_mm512_slli_epi64::<3>(top), iota) }
    }

    /// crossing_forward on 8 lanes
    #[inline(always)]
    unsafe fn cross_fwd(i: __m512d, s_i: __m512d, j: __m512d, s_j: __m512d, eta: __m512d) -> __m512d {
        unsafe {
            let d = _mm512_div_pd(_mm512_sub_pd(s_j, s_i), eta);
            let num = _mm512_sub_pd(_mm512_sub_pd(j, i), _mm512_mul_pd(d, d));
            let r = _mm512_div_pd(num, _mm512_mul_pd(_mm512_set1_pd(2.0), d));
            let res = _mm512_add_pd(_mm512_sub_pd(j, _mm512_set1_pd(1.0)), _mm512_mul_pd(r, r));
            let nonpos = _mm512_cmp_pd_mask::<_CMP_LE_OQ>(d, _mm512_setzero_pd());
            _mm512_mask_mov_pd(res, nonpos, _mm512_set1_pd(f64::INFINITY))
        }
    }

    /// crossing_backward on 8 lanes
    #[inline(always)]
    unsafe fn cross_bwd(a: __m512d, s_a: __m512d, i: __m512d, s_i: __m512d, eta: __m512d) -> __m512d {
        unsafe {
            let d = _mm512_div_pd(_mm512_sub_pd(s_i, s_a), eta);
            let dd = _mm512_mul_pd(d, d);
            let ia = _mm512_sub_pd(i, a);
            let r = _mm512_div_pd(_mm512_sub_pd(ia, dd), _mm512_mul_pd(_mm512_set1_pd(2.0), d));
            let res = _mm512_add_pd(_mm512_sub_pd(i, _mm512_set1_pd(1.0)), _mm512_mul_pd(r, r));
            let far = _mm512_cmp_pd_mask::<_CMP_GE_OQ>(dd, ia);
            _mm512_mask_mov_pd(res, far, _mm512_set1_pd(f64::NEG_INFINITY))
        }
    }



    /// A stack of 8 lanes whose top entry is kept in registers; memory holds the entries below it
    /// (entry 0 the sentinel). A pop refills the top with masked gathers, a push spills it with
    /// masked scatters.
    struct Tos {
        top: __m512i,
        start: __m512d,
        s: __m512d,
        edge: __m512d,
    }

    impl Tos {
        #[inline(always)]
        unsafe fn reset(&mut self, sentinel_edge: f64) {
            unsafe {
                self.top = _mm512_setzero_si512();
                self.start = _mm512_setzero_pd();
                self.s = _mm512_set1_pd(f64::INFINITY);
                self.edge = _mm512_set1_pd(sentinel_edge);
            }
        }
        #[inline(always)]
        unsafe fn pop(&mut self, m: __mmask8, st: &Stack, iota: __m512i) {
            unsafe {
                self.top = _mm512_mask_sub_epi64(self.top, m, self.top, _mm512_set1_epi64(1));
                let k = slot(self.top, iota);
                self.start = _mm512_mask_i64gather_pd::<8>(self.start, m, k, st.start.as_ptr());
                self.s = _mm512_mask_i64gather_pd::<8>(self.s, m, k, st.s.as_ptr());
                self.edge = _mm512_mask_i64gather_pd::<8>(self.edge, m, k, st.edge.as_ptr());
            }
        }
        #[inline(always)]
        unsafe fn push(&mut self, m: __mmask8, st: &mut Stack, iota: __m512i, start: __m512d, s: __m512d, edge: __m512d) {
            unsafe {
                let k = slot(self.top, iota);
                _mm512_mask_i64scatter_pd::<8>(st.start.as_mut_ptr(), m, k, self.start);
                _mm512_mask_i64scatter_pd::<8>(st.s.as_mut_ptr(), m, k, self.s);
                _mm512_mask_i64scatter_pd::<8>(st.edge.as_mut_ptr(), m, k, self.edge);
                self.top = _mm512_mask_add_epi64(self.top, m, self.top, _mm512_set1_epi64(1));
                self.start = _mm512_mask_mov_pd(self.start, m, start);
                self.s = _mm512_mask_mov_pd(self.s, m, s);
                self.edge = _mm512_mask_mov_pd(self.edge, m, edge);
            }
        }
    }

    /// sqrt of a whole number held in a double: the correctly rounded root, as the scalar table holds
    #[inline(always)]
    unsafe fn root(k: __m512d) -> __m512d {
        unsafe { _mm512_sqrt_pd(k) }
    }

    /// `G` groups of 8 streams (g0 .. g0 + 8 G) in one loop, so that their chains overlap.
    pub fn scan_groups<const G: usize>(blk: &Block, g0: usize, eta: f64, w: usize, sq: &[f64]) -> Vec<Option<(usize, usize)>> {
        unsafe { scan_groups_impl::<G>(blk, g0, eta, w, sq) }
    }

    #[allow(clippy::too_many_lines)]
    unsafe fn scan_groups_impl<const G: usize>(blk: &Block, g0: usize, eta: f64, w: usize, sq: &[f64]) -> Vec<Option<(usize, usize)>> {
        unsafe {
            let n = blk.n;
            let lanes_total = (blk.s.saturating_sub(g0)).min(G * L);
            let mut found = vec![None; G * L];
            let mut live = [0u8; G];
            for (gi, lv) in live.iter_mut().enumerate() {
                let lanes = lanes_total.saturating_sub(gi * L).min(L);
                *lv = ((1u32 << lanes) - 1) as u8;
            }
            let mut n_live: u32 = live.iter().map(|v| v.count_ones()).sum();
            let mut hs: Vec<Stack> = (0..G).map(|_| Stack::new(w + 1, f64::INFINITY)).collect();
            let mut gs: Vec<Stack> = (0..G).map(|_| Stack::new(w + 1, f64::NEG_INFINITY)).collect();
            let mut t_start: Vec<Vec<f64>> = (0..G).map(|_| vec![0.0f64; (w + 1) * L]).collect();
            let mut t_s: Vec<Vec<f64>> = (0..G).map(|_| vec![0.0f64; (w + 1) * L]).collect();
            let mut cumbuf: Vec<Vec<f64>> = (0..G).map(|_| vec![0.0f64; (w + 1) * L]).collect();
            let mut has_table = false;
            let mut table_base = 0usize;
            let mut base = 0usize;
            let iota = _mm512_set_epi64(7, 6, 5, 4, 3, 2, 1, 0);
            let zero_i = _mm512_setzero_si512();
            let etav = _mm512_set1_pd(eta);
            let onev = _mm512_set1_pd(1.0);
            let mut h: [Tos; G] = core::array::from_fn(|_| Tos { top: zero_i, start: onev, s: onev, edge: onev });
            let mut g: [Tos; G] = core::array::from_fn(|_| Tos { top: zero_i, start: onev, s: onev, edge: onev });
            let mut s_prev = [_mm512_setzero_pd(); G];
            let mut s_cur = [_mm512_setzero_pd(); G];
            let mut push = [0u8; G];
            let mut cross = [_mm512_setzero_pd(); G];
            let mut active = [0u8; G];
            let mut to_block = 1usize;
            let mut since_block = 0usize;
            for j in 1..=n {
                to_block -= 1;
                if to_block == 0 {
                    for gi in 0..G {
                        h[gi].reset(f64::INFINITY);
                        _mm512_storeu_pd(cumbuf[gi].as_mut_ptr(), s_prev[gi]);
                    }
                    base = j - 1;
                    to_block = w;
                    since_block = 0;
                }
                since_block += 1;
                let jf = _mm512_set1_pd(j as f64);
                let row = blk.x.as_ptr().add((j - 1) * blk.sp + g0);
                for gi in 0..G {
                    // groups past the padded row (a stream count not a multiple of 8 G) read zeros
                    let x = if g0 + gi * L < blk.sp { _mm512_cvtps_pd(_mm256_loadu_ps(row.add(gi * L))) } else { _mm512_setzero_pd() };
                    s_cur[gi] = _mm512_add_pd(s_prev[gi], x);
                    _mm512_storeu_pd(cumbuf[gi].as_mut_ptr().add((j - base) * L), s_cur[gi]);
                }
                // pops: pieces ending at or before j
                loop {
                    let mut any = false;
                    for gi in 0..G {
                        let m = _mm512_cmp_pd_mask::<_CMP_LE_OQ>(h[gi].edge, jf);
                        if m != 0 {
                            h[gi].pop(m, &hs[gi], iota);
                            any = true;
                        }
                    }
                    if !any {
                        break;
                    }
                }
                // does the new start beat the top?
                for gi in 0..G {
                    let lhs = _mm512_add_pd(s_prev[gi], etav);
                    let rhs = _mm512_add_pd(h[gi].s, _mm512_mul_pd(etav, root(_mm512_add_pd(_mm512_sub_pd(jf, h[gi].start), onev))));
                    push[gi] = _mm512_cmp_pd_mask::<_CMP_LT_OQ>(lhs, rhs);
                    cross[gi] = _mm512_set1_pd(f64::INFINITY);
                    active[gi] = push[gi];
                }
                // the crossings
                loop {
                    let mut any = false;
                    for gi in 0..G {
                        if active[gi] == 0 {
                            continue;
                        }
                        let c = cross_fwd(h[gi].start, h[gi].s, jf, s_prev[gi], etav);
                        let at_bottom = _mm512_cmpeq_epi64_mask(h[gi].top, zero_i);
                        let below_edge = _mm512_cmp_pd_mask::<_CMP_LT_OQ>(c, h[gi].edge);
                        let stop = active[gi] & (at_bottom | below_edge);
                        cross[gi] = _mm512_mask_mov_pd(cross[gi], stop, c);
                        active[gi] &= !stop;
                        if active[gi] != 0 {
                            h[gi].pop(active[gi], &hs[gi], iota);
                            any = true;
                        }
                    }
                    if !any {
                        break;
                    }
                }
                let r = j.wrapping_sub(table_base);
                let use_table = has_table && (1..w).contains(&r);
                let mut hit = false;
                for gi in 0..G {
                    h[gi].push(push[gi], &mut hs[gi], iota, jf, s_prev[gi], cross[gi]);
                    // the threshold at j
                    let mut i = h[gi].start;
                    let mut thr = _mm512_add_pd(h[gi].s, _mm512_mul_pd(etav, root(_mm512_add_pd(_mm512_sub_pd(jf, i), onev))));
                    if use_table {
                        let i2 = _mm512_loadu_pd(t_start[gi].as_ptr().add(r * L));
                        let thr2 = _mm512_add_pd(_mm512_loadu_pd(t_s[gi].as_ptr().add(r * L)),
                                                 _mm512_mul_pd(etav, root(_mm512_add_pd(_mm512_sub_pd(jf, i2), onev))));
                        let better = _mm512_cmp_pd_mask::<_CMP_LT_OQ>(thr2, thr);
                        i = _mm512_mask_mov_pd(i, better, i2);
                        thr = _mm512_mask_mov_pd(thr, better, thr2);
                    }
                    let above = _mm512_cmp_pd_mask::<_CMP_GT_OQ>(_mm512_sub_pd(s_cur[gi], thr), _mm512_setzero_pd()) & live[gi];
                    if above != 0 {
                        let mut iv = [0.0f64; L];
                        _mm512_storeu_pd(iv.as_mut_ptr(), i);
                        for l in 0..L {
                            if above >> l & 1 == 1 {
                                found[gi * L + l] = Some((iv[l] as usize, j));
                            }
                        }
                        live[gi] &= !above;
                        n_live -= above.count_ones();
                        hit = true;
                    }
                }
                if hit && n_live == 0 {
                    break;
                }
                if since_block == w && w < n {
                    backward_tables::<G>(eta, j, w, base, sq, &cumbuf, &mut gs, &mut g, &mut t_start, &mut t_s);
                    has_table = true;
                    table_base = j;
                }
                s_prev = s_cur;
            }
            found
        }
    }

    /// Algorithm 3 for the ends hi+1 .. hi+w-1 of `G` groups at once.
    #[allow(clippy::too_many_arguments)]
    unsafe fn backward_tables<const G: usize>(eta: f64, hi: usize, w: usize, base: usize, sq: &[f64], cumbuf: &[Vec<f64>],
                                              gs: &mut [Stack], g: &mut [Tos; G], t_start: &mut [Vec<f64>],
                                              t_s: &mut [Vec<f64>]) {
        unsafe {
            let iota = _mm512_set_epi64(7, 6, 5, 4, 3, 2, 1, 0);
            let zero_i = _mm512_setzero_si512();
            let etav = _mm512_set1_pd(eta);
            let onev = _mm512_set1_pd(1.0);
            let eta_sqw = _mm512_mul_pd(etav, _mm512_set1_pd(sq[w]));
            for t in g.iter_mut() {
                t.reset(f64::NEG_INFINITY);
            }
            let mut s_a = [_mm512_setzero_pd(); G];
            let mut push = [0u8; G];
            let mut cross = [_mm512_setzero_pd(); G];
            let mut active = [0u8; G];
            for t in (hi + 1..hi + w).rev() {
                let tf = _mm512_set1_pd(t as f64);
                let a = t + 1 - w;
                let af = _mm512_set1_pd(a as f64);
                loop {
                    let mut any = false;
                    for gi in 0..G {
                        let m = _mm512_cmp_pd_mask::<_CMP_GT_OQ>(g[gi].edge, tf);
                        if m != 0 {
                            g[gi].pop(m, &gs[gi], iota);
                            any = true;
                        }
                    }
                    if !any {
                        break;
                    }
                }
                for gi in 0..G {
                    s_a[gi] = _mm512_loadu_pd(cumbuf[gi].as_ptr().add((a - 1 - base) * L));
                    let rhs = _mm512_add_pd(g[gi].s, _mm512_mul_pd(etav, root(_mm512_add_pd(_mm512_sub_pd(tf, g[gi].start), onev))));
                    push[gi] = _mm512_cmp_pd_mask::<_CMP_LT_OQ>(_mm512_add_pd(s_a[gi], eta_sqw), rhs);
                    cross[gi] = _mm512_set1_pd(f64::NEG_INFINITY);
                    active[gi] = push[gi];
                }
                loop {
                    let mut any = false;
                    for gi in 0..G {
                        if active[gi] == 0 {
                            continue;
                        }
                        let c = cross_bwd(af, s_a[gi], g[gi].start, g[gi].s, etav);
                        let at_bottom = _mm512_cmpeq_epi64_mask(g[gi].top, zero_i);
                        let above_edge = _mm512_cmp_pd_mask::<_CMP_GT_OQ>(c, g[gi].edge);
                        let stop = active[gi] & (at_bottom | above_edge);
                        cross[gi] = _mm512_mask_mov_pd(cross[gi], stop, c);
                        active[gi] &= !stop;
                        if active[gi] != 0 {
                            g[gi].pop(active[gi], &gs[gi], iota);
                            any = true;
                        }
                    }
                    if !any {
                        break;
                    }
                }
                for gi in 0..G {
                    g[gi].push(push[gi], &mut gs[gi], iota, af, s_a[gi], cross[gi]);
                    _mm512_storeu_pd(t_start[gi].as_mut_ptr().add((t - hi) * L), g[gi].start);
                    _mm512_storeu_pd(t_s[gi].as_mut_ptr().add((t - hi) * L), g[gi].s);
                }
            }
        }
    }
}
