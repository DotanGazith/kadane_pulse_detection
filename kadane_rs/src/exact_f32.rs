//! The capped threshold scan of `exact.rs` in single precision: the same algorithm (the one-pass threshold
//! test restarted per block of W observations, plus the backward table of the previous block), with the
//! arithmetic of the GPU's float32 kernel (`kadane_cuda/exact_f32.cuh`): float32 running sums, starts and
//! ends as float32 whole numbers (exact below 2**24), 1 / eta multiplied in, square roots of the widths
//! correctly rounded. The divisions are IEEE ones where the GPU uses its fast division. The window found is
//! re-scored in float64 from the samples, as in the float64 scan.
//!
//! Not bit-identical to `exact::threshold_scan`: a decision can differ from the float64 one when a window
//! and the threshold, or two candidate starts, are within float32 rounding. `tests/test_exact_rust.py`
//! measures the agreement.
//!
//! Streams run in lockstep, 16 per float32 vector. With AVX-512 (the EPYC 9654) `GROUPS` groups of 16 run
//! in one loop, each stack with its top entry in registers (masked gathers on pops, masked scatters on
//! pushes), as the float64 kernel does with 8 lanes.

use crate::block::Block;

const L: usize = 16;

#[inline(always)]
fn crossing_forward(i: f32, s_i: f32, j: f32, s_j: f32, inv_eta: f32) -> f32 {
    let d = (s_j - s_i) * inv_eta;
    let r = (j - i - d * d) / (2.0 * d);
    if d <= 0.0 { f32::INFINITY } else { j - 1.0 + r * r }
}

#[inline(always)]
fn crossing_backward(a: f32, s_a: f32, i: f32, s_i: f32, inv_eta: f32) -> f32 {
    let d = (s_i - s_a) * inv_eta;
    let dd = d * d;
    let r = (i - a - dd) / (2.0 * d);
    if dd >= i - a { f32::NEG_INFINITY } else { i - 1.0 + r * r }
}

/// Stacks of `L` streams, entry-major (`[depth * L + lane]`). Entry 0 is a sentinel (start 0, S = +inf,
/// edge `sentinel_edge`) that no pop removes.
struct Stack {
    start: Vec<f32>,
    s: Vec<f32>,
    edge: Vec<f32>,
    top: [usize; L],
}

impl Stack {
    fn new(depth: usize, sentinel_edge: f32) -> Stack {
        let mut st = Stack { start: vec![0.0; depth * L], s: vec![0.0; depth * L], edge: vec![0.0; depth * L], top: [0; L] };
        for l in 0..L {
            st.s[l] = f32::INFINITY;
            st.edge[l] = sentinel_edge;
        }
        st
    }

    #[allow(dead_code)]
    fn push_where(&mut self, push: &[bool; L], start: f32, s: &[f32; L], edge: &[f32; L]) {
        for l in 0..L {
            if !push[l] {
                continue;
            }
            let k = (self.top[l] + 1) * L + l;
            self.start[k] = start;
            self.s[k] = s[l];
            self.edge[k] = edge[l];
            self.top[l] += 1;
        }
    }
}

/// `exact::threshold_scan` in float32: per stream (snr, width, start) of the first window above `eta` (at
/// the earliest end) with width <= `max_width`, or (-inf, 0, 0). Needs `blk.n < 2**24`.
pub fn threshold_scan(blk: &Block, eta: f64, max_width: usize, snr: &mut [f32], wout: &mut [i64], sout: &mut [i64]) {
    let (n, s) = (blk.n, blk.s);
    debug_assert!(n < 1 << 24);
    let w = max_width.min(n).max(1);
    let eta = eta as f32;
    #[cfg(all(target_arch = "x86_64", target_feature = "avx512f", target_feature = "avx512dq"))]
    let (step, groups) = (avx512::GROUPS * L, true);
    #[cfg(not(all(target_arch = "x86_64", target_feature = "avx512f", target_feature = "avx512dq")))]
    let (step, groups) = (L, false);
    for g0 in (0..s).step_by(step) {
        let lanes = (s - g0).min(step);
        let found: Vec<Option<(usize, usize)>> = if groups {
            #[cfg(all(target_arch = "x86_64", target_feature = "avx512f", target_feature = "avx512dq"))]
            {
                avx512::scan_groups::<{ avx512::GROUPS }>(blk, g0, eta, w)
            }
            #[cfg(not(all(target_arch = "x86_64", target_feature = "avx512f", target_feature = "avx512dq")))]
            {
                unreachable!()
            }
        } else {
            scan_group(blk, g0, lanes, eta, w).to_vec()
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

/// The scan of streams g0 .. g0 + lanes; per stream the first (i, j), 1-based, or None.
#[allow(dead_code)]
fn scan_group(blk: &Block, g0: usize, lanes: usize, eta: f32, w: usize) -> [Option<(usize, usize)>; L] {
    let n = blk.n;
    let inv_eta = 1.0 / eta;
    let mut found = [None; L];
    let mut live = [false; L];
    live[..lanes].fill(true);
    let mut n_live = lanes;
    let mut h = Stack::new(w + 1, f32::INFINITY);
    let mut g = Stack::new(w + 1, f32::NEG_INFINITY);
    let mut t_start = vec![0.0f32; (w + 1) * L];
    let mut t_s = vec![0.0f32; (w + 1) * L];
    let mut has_table = false;
    let mut table_base = 0usize;
    let mut cumbuf = vec![0.0f32; (w + 1) * L];
    let mut base = 0usize;
    let mut s_prev = [0.0f32; L];
    let mut s_cur = [0.0f32; L];
    let mut push = [false; L];
    let mut cross = [0.0f32; L];
    let mut active;
    for j in 1..=n {
        if (j - 1) % w == 0 {
            h.top = [0; L];
            base = j - 1;
            cumbuf[..L].copy_from_slice(&s_prev);
        }
        let row = (j - 1) * blk.sp + g0;
        let jf = j as f32;
        for l in 0..L {
            let x = if l < lanes { blk.x[row + l] } else { 0.0 };
            s_cur[l] = s_prev[l] + x;
            cumbuf[(j - base) * L + l] = s_cur[l];
        }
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
        for l in 0..L {
            let k = h.top[l] * L + l;
            push[l] = s_prev[l] + eta < h.s[k] + eta * (jf - h.start[k] + 1.0).sqrt();
            cross[l] = f32::INFINITY;
        }
        active = push;
        loop {
            let mut any = false;
            for l in 0..L {
                let k = h.top[l] * L + l;
                let c = crossing_forward(h.start[k], h.s[k], jf, s_prev[l], inv_eta);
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
        let r = j.wrapping_sub(table_base);
        let use_table = has_table && (1..w).contains(&r);
        let mut hit = false;
        for l in 0..L {
            let k = h.top[l] * L + l;
            let i = h.start[k];
            let thr = h.s[k] + eta * (jf - i + 1.0).sqrt();
            let (i2, thr2) = if use_table {
                let i2 = t_start[r * L + l];
                (i2, t_s[r * L + l] + eta * (jf - i2 + 1.0).sqrt())
            } else {
                (0.0, f32::INFINITY)
            };
            let (i, thr) = if thr2 < thr { (i2, thr2) } else { (i, thr) };
            let above = s_cur[l] - thr > 0.0;
            cross[l] = i;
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
            backward_table(eta, j, w, base, &cumbuf, &mut g, &mut t_start, &mut t_s);
            has_table = true;
            table_base = j;
        }
        s_prev = s_cur;
    }
    found
}

/// The backward table for the ends hi+1 .. hi+w-1, all streams of the group in lockstep.
#[allow(clippy::too_many_arguments, dead_code)]
fn backward_table(eta: f32, hi: usize, w: usize, base: usize, cumbuf: &[f32], g: &mut Stack, t_start: &mut [f32],
                  t_s: &mut [f32]) {
    let inv_eta = 1.0 / eta;
    let eta_sqw = eta * (w as f32).sqrt();
    g.top = [0; L];
    let mut push = [false; L];
    let mut cross = [0.0f32; L];
    let mut s_a = [0.0f32; L];
    let mut active;
    for t in (hi + 1..hi + w).rev() {
        let tf = t as f32;
        let a = t + 1 - w;
        let af = a as f32;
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
            push[l] = s_a[l] + eta_sqw < g.s[k] + eta * (tf - g.start[k] + 1.0).sqrt();
            cross[l] = f32::NEG_INFINITY;
        }
        active = push;
        loop {
            let mut any = false;
            for l in 0..L {
                let k = g.top[l] * L + l;
                let c = crossing_backward(af, s_a[l], g.start[k], g.s[k], inv_eta);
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

#[cfg(all(target_arch = "x86_64", target_feature = "avx512f", target_feature = "avx512dq"))]
mod avx512 {
    use super::{Block, Stack, L};
    use core::arch::x86_64::*;

    /// groups of 16 streams per loop (a block of 64 streams is one loop of 4 groups)
    pub const GROUPS: usize = 4;

    #[inline(always)]
    unsafe fn slot(top: __m512i, iota: __m512i) -> __m512i {
        unsafe { _mm512_add_epi32(_mm512_slli_epi32::<4>(top), iota) }
    }

    #[inline(always)]
    unsafe fn cross_fwd(i: __m512, s_i: __m512, j: __m512, s_j: __m512, inv_eta: __m512) -> __m512 {
        unsafe {
            let d = _mm512_mul_ps(_mm512_sub_ps(s_j, s_i), inv_eta);
            let num = _mm512_sub_ps(_mm512_sub_ps(j, i), _mm512_mul_ps(d, d));
            let r = _mm512_div_ps(num, _mm512_mul_ps(_mm512_set1_ps(2.0), d));
            let res = _mm512_add_ps(_mm512_sub_ps(j, _mm512_set1_ps(1.0)), _mm512_mul_ps(r, r));
            let nonpos = _mm512_cmp_ps_mask::<_CMP_LE_OQ>(d, _mm512_setzero_ps());
            _mm512_mask_mov_ps(res, nonpos, _mm512_set1_ps(f32::INFINITY))
        }
    }

    #[inline(always)]
    unsafe fn cross_bwd(a: __m512, s_a: __m512, i: __m512, s_i: __m512, inv_eta: __m512) -> __m512 {
        unsafe {
            let d = _mm512_mul_ps(_mm512_sub_ps(s_i, s_a), inv_eta);
            let dd = _mm512_mul_ps(d, d);
            let ia = _mm512_sub_ps(i, a);
            let r = _mm512_div_ps(_mm512_sub_ps(ia, dd), _mm512_mul_ps(_mm512_set1_ps(2.0), d));
            let res = _mm512_add_ps(_mm512_sub_ps(i, _mm512_set1_ps(1.0)), _mm512_mul_ps(r, r));
            let far = _mm512_cmp_ps_mask::<_CMP_GE_OQ>(dd, ia);
            _mm512_mask_mov_ps(res, far, _mm512_set1_ps(f32::NEG_INFINITY))
        }
    }

    /// A stack of 16 lanes whose top entry is kept in registers; memory holds the entries below it.
    struct Tos {
        top: __m512i,
        start: __m512,
        s: __m512,
        edge: __m512,
    }

    impl Tos {
        #[inline(always)]
        unsafe fn reset(&mut self, sentinel_edge: f32) {
            unsafe {
                self.top = _mm512_setzero_si512();
                self.start = _mm512_setzero_ps();
                self.s = _mm512_set1_ps(f32::INFINITY);
                self.edge = _mm512_set1_ps(sentinel_edge);
            }
        }
        #[inline(always)]
        unsafe fn pop(&mut self, m: __mmask16, st: &Stack, iota: __m512i) {
            unsafe {
                self.top = _mm512_mask_sub_epi32(self.top, m, self.top, _mm512_set1_epi32(1));
                let k = slot(self.top, iota);
                self.start = _mm512_mask_i32gather_ps::<4>(self.start, m, k, st.start.as_ptr());
                self.s = _mm512_mask_i32gather_ps::<4>(self.s, m, k, st.s.as_ptr());
                self.edge = _mm512_mask_i32gather_ps::<4>(self.edge, m, k, st.edge.as_ptr());
            }
        }
        #[inline(always)]
        unsafe fn push(&mut self, m: __mmask16, st: &mut Stack, iota: __m512i, start: __m512, s: __m512, edge: __m512) {
            unsafe {
                let k = slot(self.top, iota);
                _mm512_mask_i32scatter_ps::<4>(st.start.as_mut_ptr(), m, k, self.start);
                _mm512_mask_i32scatter_ps::<4>(st.s.as_mut_ptr(), m, k, self.s);
                _mm512_mask_i32scatter_ps::<4>(st.edge.as_mut_ptr(), m, k, self.edge);
                self.top = _mm512_mask_add_epi32(self.top, m, self.top, _mm512_set1_epi32(1));
                self.start = _mm512_mask_mov_ps(self.start, m, start);
                self.s = _mm512_mask_mov_ps(self.s, m, s);
                self.edge = _mm512_mask_mov_ps(self.edge, m, edge);
            }
        }
    }

    /// eta * sqrt(j - start + 1)
    #[inline(always)]
    unsafe fn eta_root(eta: __m512, j: __m512, start: __m512) -> __m512 {
        unsafe { _mm512_mul_ps(eta, _mm512_sqrt_ps(_mm512_add_ps(_mm512_sub_ps(j, start), _mm512_set1_ps(1.0)))) }
    }

    /// `G` groups of 16 streams (g0 .. g0 + 16 G) in one loop, so that their chains overlap.
    pub fn scan_groups<const G: usize>(blk: &Block, g0: usize, eta: f32, w: usize) -> Vec<Option<(usize, usize)>> {
        unsafe { scan_groups_impl::<G>(blk, g0, eta, w) }
    }

    #[allow(clippy::too_many_lines)]
    unsafe fn scan_groups_impl<const G: usize>(blk: &Block, g0: usize, eta: f32, w: usize) -> Vec<Option<(usize, usize)>> {
        unsafe {
            let n = blk.n;
            let lanes_total = (blk.s.saturating_sub(g0)).min(G * L);
            let mut found = vec![None; G * L];
            let mut live = [0u16; G];
            for (gi, lv) in live.iter_mut().enumerate() {
                let lanes = lanes_total.saturating_sub(gi * L).min(L);
                *lv = ((1u32 << lanes) - 1) as u16;
            }
            let mut n_live: u32 = live.iter().map(|v| v.count_ones()).sum();
            let mut hs: Vec<Stack> = (0..G).map(|_| Stack::new(w + 1, f32::INFINITY)).collect();
            let mut gs: Vec<Stack> = (0..G).map(|_| Stack::new(w + 1, f32::NEG_INFINITY)).collect();
            let mut t_start: Vec<Vec<f32>> = (0..G).map(|_| vec![0.0f32; (w + 1) * L]).collect();
            let mut t_s: Vec<Vec<f32>> = (0..G).map(|_| vec![0.0f32; (w + 1) * L]).collect();
            let mut cumbuf: Vec<Vec<f32>> = (0..G).map(|_| vec![0.0f32; (w + 1) * L]).collect();
            let mut has_table = false;
            let mut table_base = 0usize;
            let mut base = 0usize;
            let iota = _mm512_set_epi32(15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0);
            let zero_i = _mm512_setzero_si512();
            let etav = _mm512_set1_ps(eta);
            let inv_eta = _mm512_set1_ps(1.0 / eta);
            let onev = _mm512_set1_ps(1.0);
            let mut h: [Tos; G] = core::array::from_fn(|_| Tos { top: zero_i, start: onev, s: onev, edge: onev });
            let mut g: [Tos; G] = core::array::from_fn(|_| Tos { top: zero_i, start: onev, s: onev, edge: onev });
            let mut s_prev = [_mm512_setzero_ps(); G];
            let mut s_cur = [_mm512_setzero_ps(); G];
            let mut push = [0u16; G];
            let mut cross = [_mm512_setzero_ps(); G];
            let mut active = [0u16; G];
            let mut to_block = 1usize;
            let mut since_block = 0usize;
            for j in 1..=n {
                to_block -= 1;
                if to_block == 0 {
                    for gi in 0..G {
                        h[gi].reset(f32::INFINITY);
                        _mm512_storeu_ps(cumbuf[gi].as_mut_ptr(), s_prev[gi]);
                    }
                    base = j - 1;
                    to_block = w;
                    since_block = 0;
                }
                since_block += 1;
                let jf = _mm512_set1_ps(j as f32);
                let row = blk.x.as_ptr().add((j - 1) * blk.sp + g0);
                for gi in 0..G {
                    // groups past the padded row (a stream count not a multiple of 16 G) read zeros
                    let x = if g0 + gi * L < blk.sp { _mm512_loadu_ps(row.add(gi * L)) } else { _mm512_setzero_ps() };
                    s_cur[gi] = _mm512_add_ps(s_prev[gi], x);
                    _mm512_storeu_ps(cumbuf[gi].as_mut_ptr().add((j - base) * L), s_cur[gi]);
                }
                // pops: pieces ending at or before j
                loop {
                    let mut any = false;
                    for gi in 0..G {
                        let m = _mm512_cmp_ps_mask::<_CMP_LE_OQ>(h[gi].edge, jf);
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
                    let lhs = _mm512_add_ps(s_prev[gi], etav);
                    let rhs = _mm512_add_ps(h[gi].s, eta_root(etav, jf, h[gi].start));
                    push[gi] = _mm512_cmp_ps_mask::<_CMP_LT_OQ>(lhs, rhs);
                    cross[gi] = _mm512_set1_ps(f32::INFINITY);
                    active[gi] = push[gi];
                }
                // the crossings
                loop {
                    let mut any = false;
                    for gi in 0..G {
                        if active[gi] == 0 {
                            continue;
                        }
                        let c = cross_fwd(h[gi].start, h[gi].s, jf, s_prev[gi], inv_eta);
                        let at_bottom = _mm512_cmpeq_epi32_mask(h[gi].top, zero_i);
                        let below_edge = _mm512_cmp_ps_mask::<_CMP_LT_OQ>(c, h[gi].edge);
                        let stop = active[gi] & (at_bottom | below_edge);
                        cross[gi] = _mm512_mask_mov_ps(cross[gi], stop, c);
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
                    let mut i = h[gi].start;
                    let mut thr = _mm512_add_ps(h[gi].s, eta_root(etav, jf, i));
                    if use_table {
                        let i2 = _mm512_loadu_ps(t_start[gi].as_ptr().add(r * L));
                        let thr2 = _mm512_add_ps(_mm512_loadu_ps(t_s[gi].as_ptr().add(r * L)), eta_root(etav, jf, i2));
                        let better = _mm512_cmp_ps_mask::<_CMP_LT_OQ>(thr2, thr);
                        i = _mm512_mask_mov_ps(i, better, i2);
                        thr = _mm512_mask_mov_ps(thr, better, thr2);
                    }
                    let above = _mm512_cmp_ps_mask::<_CMP_GT_OQ>(_mm512_sub_ps(s_cur[gi], thr), _mm512_setzero_ps()) & live[gi];
                    if above != 0 {
                        let mut iv = [0.0f32; L];
                        _mm512_storeu_ps(iv.as_mut_ptr(), i);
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
                    backward_tables::<G>(eta, j, w, base, &cumbuf, &mut gs, &mut g, &mut t_start, &mut t_s);
                    has_table = true;
                    table_base = j;
                }
                s_prev = s_cur;
            }
            found
        }
    }

    /// The backward tables for the ends hi+1 .. hi+w-1 of `G` groups at once.
    #[allow(clippy::too_many_arguments)]
    unsafe fn backward_tables<const G: usize>(eta: f32, hi: usize, w: usize, base: usize, cumbuf: &[Vec<f32>],
                                              gs: &mut [Stack], g: &mut [Tos; G], t_start: &mut [Vec<f32>],
                                              t_s: &mut [Vec<f32>]) {
        unsafe {
            let iota = _mm512_set_epi32(15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0);
            let zero_i = _mm512_setzero_si512();
            let etav = _mm512_set1_ps(eta);
            let inv_eta = _mm512_set1_ps(1.0 / eta);
            let eta_sqw = _mm512_set1_ps(eta * (w as f32).sqrt());
            for t in g.iter_mut() {
                t.reset(f32::NEG_INFINITY);
            }
            let mut s_a = [_mm512_setzero_ps(); G];
            let mut push = [0u16; G];
            let mut cross = [_mm512_setzero_ps(); G];
            let mut active = [0u16; G];
            for t in (hi + 1..hi + w).rev() {
                let tf = _mm512_set1_ps(t as f32);
                let a = t + 1 - w;
                let af = _mm512_set1_ps(a as f32);
                loop {
                    let mut any = false;
                    for gi in 0..G {
                        let m = _mm512_cmp_ps_mask::<_CMP_GT_OQ>(g[gi].edge, tf);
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
                    s_a[gi] = _mm512_loadu_ps(cumbuf[gi].as_ptr().add((a - 1 - base) * L));
                    let rhs = _mm512_add_ps(g[gi].s, eta_root(etav, tf, g[gi].start));
                    push[gi] = _mm512_cmp_ps_mask::<_CMP_LT_OQ>(_mm512_add_ps(s_a[gi], eta_sqw), rhs);
                    cross[gi] = _mm512_set1_ps(f32::NEG_INFINITY);
                    active[gi] = push[gi];
                }
                loop {
                    let mut any = false;
                    for gi in 0..G {
                        if active[gi] == 0 {
                            continue;
                        }
                        let c = cross_bwd(af, s_a[gi], g[gi].start, g[gi].s, inv_eta);
                        let at_bottom = _mm512_cmpeq_epi32_mask(g[gi].top, zero_i);
                        let above_edge = _mm512_cmp_ps_mask::<_CMP_GT_OQ>(c, g[gi].edge);
                        let stop = active[gi] & (at_bottom | above_edge);
                        cross[gi] = _mm512_mask_mov_ps(cross[gi], stop, c);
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
                    _mm512_storeu_ps(t_start[gi].as_mut_ptr().add((t - hi) * L), g[gi].start);
                    _mm512_storeu_ps(t_s[gi].as_mut_ptr().add((t - hi) * L), g[gi].s);
                }
            }
        }
    }
}
