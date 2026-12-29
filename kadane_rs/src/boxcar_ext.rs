//! Extended linear boxcar search kernels for apples-to-apples FRB/pulsar comparators:
//!
//! 1. [`decimate_halfshift_scan`]: half-shifted (50%-overlapping) dyadic decimated scan
//!    (SIGPROC `seek` / half-shifted pow-2 anchor), bit-exact with
//!    `kadane_core.core.single_pulse_snr_decimate_halfshift`.
//! 2. [`decimated_multitap_scan`]: generic CSR multi-stage decimated multi-tap boxcar scan
//!    (IGRID `IG(1)`, AstroAccelerate `BoxDIT`, and arbitrary `(decim, taps, stride)` trees),
//!    bit-exact with `kadane_core.core.single_pulse_snr_decimated_multitap`.

use crate::block::Block;
use crate::boxcar::{fold, tile_scan_dispatch};
use crate::simd::{V, W};

const LOWEST: f32 = -f32::MAX;

// ------------------------------------------------------------ half-shifted dyadic decimated scan

const SUB: usize = 64;
const SUB_LEVELS: usize = 7;

#[inline(always)]
fn max_tree<const N: usize>(mut v: [V; N]) -> V {
    let mut len = N;
    while len > 1 {
        for i in 0..len / 2 {
            v[i] = v[2 * i].imax(v[2 * i + 1]);
        }
        len /= 2;
    }
    v[0]
}

#[inline(always)]
fn max4(a: V, b: V, c: V, d: V) -> V {
    a.imax(b).imax(c.imax(d))
}

/// Sub-block `row0 .. row0 + 64` for `G` SIMD vectors starting at `col0`:
/// scores levels 0 (`w=1`), 1 (`w=2`, stride 1), and 2 (`w=4`, stride 2) in registers using
/// 1-vector carries `prev[0]` (last `y^(0)`) and `prev[1]` (last `y^(1)`), updates those carries,
/// and writes the 16 level-2 sums `y^(2)` into `l2`.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
unsafe fn first_stage_hs<const G: usize, const HAS_PREV: bool>(blk: &Block, row0: usize, col0: usize,
                                                               macc: &mut [f32], prev: &mut [f32], l2: &mut [f32]) {
    let (sp, xp) = (blk.sp, blk.x.as_ptr());
    unsafe {
        let mp = macc.as_mut_ptr();
        let pp = prev.as_mut_ptr();
        let lp = l2.as_mut_ptr();
        let mut m0: [V; G] = core::array::from_fn(|g| V::load(mp.add(col0 + W * g)));
        let mut m1: [V; G] = core::array::from_fn(|g| V::load(mp.add(sp + col0 + W * g)));
        let mut m2: [V; G] = core::array::from_fn(|g| V::load(mp.add(2 * sp + col0 + W * g)));
        let mut p0: [V; G] = if HAS_PREV {
            core::array::from_fn(|g| V::load(pp.add(col0 + W * g)))
        } else {
            [V::splat(0.0); G]
        };
        let mut p1: [V; G] = if HAS_PREV {
            core::array::from_fn(|g| V::load(pp.add(sp + col0 + W * g)))
        } else {
            [V::splat(0.0); G]
        };

        // q = 0 (handles !HAS_PREV without branching in the inner loop)
        for g in 0..G {
            let base = xp.add(row0 * sp + col0 + W * g);
            let a0 = V::load(base);
            let a1 = V::load(base.add(sp));
            let a2 = V::load(base.add(2 * sp));
            let a3 = V::load(base.add(3 * sp));
            let e0 = a0.add(a1);
            let e1 = a2.add(a3);
            let o1 = a1.add(a2);
            m0[g] = m0[g].imax(max4(a0, a1, a2, a3));
            if HAS_PREV {
                let o0 = p0[g].add(a0);
                m1[g] = m1[g].imax(max4(o0, e0, o1, e1));
            } else {
                m1[g] = m1[g].imax(e0.imax(o1).imax(e1));
            }
            let q2 = e0.add(e1);
            if HAS_PREV {
                m2[g] = m2[g].imax(p1[g].add(e0).imax(q2));
            } else {
                m2[g] = m2[g].imax(q2);
            }
            q2.store(lp.add(col0 + W * g));
            p0[g] = a3;
            p1[g] = e1;
        }

        // q = 1 .. 16 (carries always valid)
        for q in 1..SUB / 4 {
            let row = row0 + 4 * q;
            for g in 0..G {
                let base = xp.add(row * sp + col0 + W * g);
                let a0 = V::load(base);
                let a1 = V::load(base.add(sp));
                let a2 = V::load(base.add(2 * sp));
                let a3 = V::load(base.add(3 * sp));
                let e0 = a0.add(a1);
                let e1 = a2.add(a3);
                let o0 = p0[g].add(a0);
                let o1 = a1.add(a2);
                m0[g] = m0[g].imax(max4(a0, a1, a2, a3));
                m1[g] = m1[g].imax(max4(o0, e0, o1, e1));
                let q2 = e0.add(e1);
                let o2 = p1[g].add(e0);
                m2[g] = m2[g].imax(o2.imax(q2));
                q2.store(lp.add(q * sp + col0 + W * g));
                p0[g] = a3;
                p1[g] = e1;
            }
        }

        for g in 0..G {
            m0[g].store(mp.add(col0 + W * g));
            m1[g].store(mp.add(sp + col0 + W * g));
            m2[g].store(mp.add(2 * sp + col0 + W * g));
            p0[g].store(pp.add(col0 + W * g));
            p1[g].store(pp.add(sp + col0 + W * g));
        }
    }
}

/// Levels 3 .. 6 (`w = 8, 16, 32, 64`) of one sub-block for 16 lanes at `col` from its 16 level-2
/// rows (`y^(2)`), using and updating carries `prev[2..6]`. Returns `y^(6)` (`s6` row).
#[inline(always)]
unsafe fn second_stage_hs<const HAS_PREV: bool>(l2: &[f32], macc: &mut [f32], prev: &mut [f32], col: usize,
                                                sp: usize) -> V {
    unsafe {
        let lp = l2.as_ptr();
        let mp = macc.as_mut_ptr();
        let pp = prev.as_mut_ptr();
        let vals: [V; 16] = core::array::from_fn(|r| V::load(lp.add(r * sp + col)));

        // Level 3 (w = 8, pairs of y^(2))
        let mut acc3 = V::load(mp.add(3 * sp + col));
        if HAS_PREV {
            acc3 = acc3.imax(V::load(pp.add(2 * sp + col)).add(vals[0]));
        }
        vals[15].store(pp.add(2 * sp + col));
        let next8: [V; 8] = core::array::from_fn(|j| vals[2 * j].add(vals[2 * j + 1]));
        let odd8: [V; 8] = core::array::from_fn(|j| {
            let k = if j < 7 { j } else { 6 };
            vals[2 * k + 1].add(vals[2 * k + 2])
        });
        acc3 = acc3.imax(max_tree::<8>(next8).imax(max_tree::<8>(odd8)));
        acc3.store(mp.add(3 * sp + col));

        // Level 4 (w = 16, pairs of y^(3))
        let mut acc4 = V::load(mp.add(4 * sp + col));
        if HAS_PREV {
            acc4 = acc4.imax(V::load(pp.add(3 * sp + col)).add(next8[0]));
        }
        next8[7].store(pp.add(3 * sp + col));
        let next4: [V; 4] = core::array::from_fn(|j| next8[2 * j].add(next8[2 * j + 1]));
        let o40 = next8[1].add(next8[2]);
        let o41 = next8[3].add(next8[4]);
        let o42 = next8[5].add(next8[6]);
        acc4 = acc4.imax(max_tree::<4>(next4).imax(o40.imax(o41).imax(o42)));
        acc4.store(mp.add(4 * sp + col));

        // Level 5 (w = 32, pairs of y^(4))
        let mut acc5 = V::load(mp.add(5 * sp + col));
        if HAS_PREV {
            acc5 = acc5.imax(V::load(pp.add(4 * sp + col)).add(next4[0]));
        }
        next4[3].store(pp.add(4 * sp + col));
        let e50 = next4[0].add(next4[1]);
        let e51 = next4[2].add(next4[3]);
        let o50 = next4[1].add(next4[2]);
        acc5 = acc5.imax(e50.imax(e51).imax(o50));
        acc5.store(mp.add(5 * sp + col));

        // Level 6 (w = 64, pairs of y^(5))
        let mut acc6 = V::load(mp.add(6 * sp + col));
        if HAS_PREV {
            acc6 = acc6.imax(V::load(pp.add(5 * sp + col)).add(e50));
        }
        e51.store(pp.add(5 * sp + col));
        let s6 = e50.add(e51);
        acc6 = acc6.imax(s6);
        acc6.store(mp.add(6 * sp + col));
        s6
    }
}

#[allow(clippy::too_many_arguments)]
fn fold_levels_u32(macc: &mut [f32], inv: &[f32], n_levels: usize, best: &mut [f32], best_at: &mut [u32],
                   chunk: u32, lanes: usize, sp: usize) {
    for lv in 0..n_levels {
        let sc = inv[lv];
        for lane in 0..lanes {
            let v = macc[lv * sp + lane] * sc;
            if v > best[lv * sp + lane] {
                best[lv * sp + lane] = v;
                best_at[lv * sp + lane] = chunk;
            }
            macc[lv * sp + lane] = LOWEST;
        }
    }
}

/// Exact scalar half-shifted dyadic scan on one stream: fallback when the SIMD maximum is `<= 0`.
fn decimate_halfshift_exact(blk: &Block, lane: usize, max_width: i64) -> (f32, i64, i64) {
    let size = blk.n;
    let (mut top, mut tw, mut ts) = (LOWEST, 0i64, 0i64);
    if size == 0 || max_width < 1 {
        return (top, tw, ts);
    }
    let mut cur: Vec<f32> = (0..size).map(|i| blk.at(i, lane)).collect();
    for (i, &v) in cur.iter().enumerate() {
        if v > top {
            (top, tw, ts) = (v, 1, i as i64);
        }
    }
    let mut len = size;
    let mut level = 1usize;
    while level < 62 && (1i64 << level) <= max_width && len >= 2 {
        let width = 1i64 << level;
        let inv = (1.0f64 / (width as f64).sqrt()) as f32;
        for j in 0..len - 1 {
            let sv = (cur[j] + cur[j + 1]) * inv;
            if sv > top {
                (top, tw, ts) = (sv, width, (j as i64) << (level - 1));
            }
        }
        if level + 1 >= 62 || (1i64 << (level + 1)) > max_width || len < 4 {
            break;
        }
        let next_len = len / 2;
        for k in 0..next_len {
            cur[k] = cur[2 * k] + cur[2 * k + 1];
        }
        len = next_len;
        level += 1;
    }
    (top, tw, ts)
}

pub fn decimate_halfshift_scan(blk: &Block, max_width: i64, snr: &mut [f32], wout: &mut [i64], sout: &mut [i64]) {
    let (size, s, sp) = (blk.n, blk.s, blk.sp);
    snr[..s].fill(LOWEST);
    wout[..s].fill(0);
    sout[..s].fill(0);
    if size == 0 || max_width < 1 {
        return;
    }
    let mut n_levels = 1usize;
    while n_levels < 62 && (1i64 << n_levels) <= max_width && (1usize << n_levels) <= size {
        n_levels += 1;
    }
    let n_in = n_levels.min(SUB_LEVELS);
    let n_rows = n_levels.max(SUB_LEVELS);
    let inv: Vec<f32> = (0..n_rows).map(|l| (1.0f64 / ((1u64 << l) as f64).sqrt()) as f32).collect();
    let n_sub = size / SUB;
    let mut chunk = 2 * SUB;
    while chunk < 16 * SUB && chunk * chunk < size {
        chunk *= 2;
    }
    let k = chunk / SUB;

    let mut macc = vec![LOWEST; SUB_LEVELS * sp];
    let mut prev = vec![0.0f32; (SUB_LEVELS - 1) * sp];
    let mut best = vec![LOWEST; n_rows * sp];
    let mut best_at = vec![0u32; n_rows * sp];
    let mut s6 = vec![0.0f32; n_sub * sp];
    let mut l2 = vec![0.0f32; 16 * sp];
    let bands = blk.bands();

    for sb in 0..n_sub {
        let row0 = sb * SUB;
        if sb == 0 {
            for &(col0, g) in &bands {
                unsafe {
                    match g {
                        4 => first_stage_hs::<4, false>(blk, row0, col0, &mut macc, &mut prev, &mut l2),
                        2 => first_stage_hs::<2, false>(blk, row0, col0, &mut macc, &mut prev, &mut l2),
                        _ => first_stage_hs::<1, false>(blk, row0, col0, &mut macc, &mut prev, &mut l2),
                    }
                }
            }
            for col in (0..sp).step_by(W) {
                let v = unsafe { second_stage_hs::<false>(&l2, &mut macc, &mut prev, col, sp) };
                unsafe { v.store(s6.as_mut_ptr().add(sb * sp + col)) };
            }
        } else {
            for &(col0, g) in &bands {
                unsafe {
                    match g {
                        4 => first_stage_hs::<4, true>(blk, row0, col0, &mut macc, &mut prev, &mut l2),
                        2 => first_stage_hs::<2, true>(blk, row0, col0, &mut macc, &mut prev, &mut l2),
                        _ => first_stage_hs::<1, true>(blk, row0, col0, &mut macc, &mut prev, &mut l2),
                    }
                }
            }
            for col in (0..sp).step_by(W) {
                let v = unsafe { second_stage_hs::<true>(&l2, &mut macc, &mut prev, col, sp) };
                unsafe { v.store(s6.as_mut_ptr().add(sb * sp + col)) };
            }
        }
        if (sb + 1) % k == 0 {
            fold_levels_u32(&mut macc, &inv, n_in, &mut best, &mut best_at, (sb / k) as u32, sp, sp);
        }
    }

    // Tail rows (size % 64) + boundary-straddling pairs against `prev` when `n_sub > 0`
    let r0 = n_sub * SUB;
    if r0 < size {
        let tail = size - r0;
        let mut cur = vec![0.0f32; tail * sp];
        for t in 0..tail {
            for lane in 0..s {
                let v = blk.at(r0 + t, lane);
                cur[t * sp + lane] = v;
                if v > macc[lane] {
                    macc[lane] = v;
                }
            }
        }
        let mut cur_len = tail;
        for lv in 1..n_in {
            if cur_len == 0 {
                break;
            }
            if n_sub > 0 {
                for lane in 0..s {
                    let v = prev[(lv - 1) * sp + lane] + cur[lane];
                    if v > macc[lv * sp + lane] {
                        macc[lv * sp + lane] = v;
                    }
                }
            }
            for j in 0..cur_len - 1 {
                for lane in 0..s {
                    let v = cur[j * sp + lane] + cur[(j + 1) * sp + lane];
                    if v > macc[lv * sp + lane] {
                        macc[lv * sp + lane] = v;
                    }
                }
            }
            if lv + 1 >= n_in {
                break;
            }
            let next_len = cur_len / 2;
            for j in 0..next_len {
                for lane in 0..s {
                    cur[j * sp + lane] = cur[2 * j * sp + lane] + cur[(2 * j + 1) * sp + lane];
                }
            }
            cur_len = next_len;
        }
    }

    if n_sub % k != 0 || r0 < size {
        fold_levels_u32(&mut macc, &inv, n_in, &mut best, &mut best_at, (n_sub / k) as u32, s, sp);
    }

    // Levels >= 7 (w >= 128): scan s6 directly with exact starts (j << (level - 1))
    let mut length = n_sub;
    let mut level = SUB_LEVELS;
    while level < n_levels && length >= 2 {
        let sc = inv[level];
        for j in 0..length - 1 {
            let start = (j << (level - 1)) as u32;
            for lane in 0..s {
                let sv = (s6[j * sp + lane] + s6[(j + 1) * sp + lane]) * sc;
                if sv > best[level * sp + lane] {
                    best[level * sp + lane] = sv;
                    best_at[level * sp + lane] = start;
                }
            }
        }
        if level + 1 < n_levels {
            let next_len = length / 2;
            for j in 0..next_len {
                for lane in 0..s {
                    s6[j * sp + lane] = s6[2 * j * sp + lane] + s6[(2 * j + 1) * sp + lane];
                }
            }
            length = next_len;
        }
        level += 1;
    }

    // Per-lane winner + winning-chunk replay
    let mut h = vec![0.0f32; chunk + SUB / 2];
    for lane in 0..s {
        let mut top = LOWEST;
        let mut top_level = usize::MAX;
        for lv in 0..n_levels {
            if best[lv * sp + lane] > top {
                top = best[lv * sp + lane];
                top_level = lv;
            }
        }
        if top_level == usize::MAX || top <= 0.0 {
            (snr[lane], wout[lane], sout[lane]) = decimate_halfshift_exact(blk, lane, max_width);
            continue;
        }
        let start = if top_level < n_in {
            let c0 = best_at[top_level * sp + lane] as usize * chunk;
            let c1 = (c0 + chunk).min(size);
            if top_level == 0 {
                let mut found = c0;
                for i in c0..c1 {
                    if blk.at(i, lane) == top {
                        found = i;
                        break;
                    }
                }
                found
            } else {
                let half = 1usize << (top_level - 1);
                let r_start = c0.saturating_sub(half);
                let mut len = c1 - r_start;
                for i in 0..len {
                    h[i] = blk.at(r_start + i, lane);
                }
                for _ in 0..top_level - 1 {
                    len /= 2;
                    for j in 0..len {
                        h[j] = h[2 * j] + h[2 * j + 1];
                    }
                }
                let sc = inv[top_level];
                let mut found = r_start;
                for j in 0..len - 1 {
                    if (h[j] + h[j + 1]) * sc == top {
                        found = r_start + (j << (top_level - 1));
                        break;
                    }
                }
                found
            }
        } else {
            best_at[top_level * sp + lane] as usize
        };
        snr[lane] = top;
        wout[lane] = 1i64 << top_level;
        sout[lane] = start as i64;
    }
}

// ------------------------------------------------------------ generic decimated multi-tap scan

const MACRO_TILE_CAP: usize = 256;

struct StageSpec<'a> {
    decim: usize,
    cum_decim: usize,
    stride: usize,
    stage_n: usize,
    raw_taps: &'a [i64],
    active_taps: Vec<usize>,
    use_prefix: bool,
    tmax: usize,
}

#[inline(always)]
unsafe fn scan_chunk_strided<const K: usize>(buf: *const f32, first_i: usize, count: usize, stride: usize,
                                             widths: &[usize; K], m: &mut [V]) {
    let mut acc: [V; K] = core::array::from_fn(|j| m[j]);
    unsafe {
        let mut i = first_i;
        while i < count {
            let row = buf.add(i * W);
            let p0 = V::load(row);
            for j in 0..K {
                acc[j] = V::load(row.add(widths[j] * W)).sub(p0).imax(acc[j]);
            }
            i += stride;
        }
    }
    m[..K].copy_from_slice(&acc);
}

#[allow(clippy::too_many_arguments)]
unsafe fn tile_scan_strided(buf: *mut f32, count: usize, n_ext: usize, wmax: usize, xp: *const f32, sp: usize,
                            x_row0: usize, widths: &[usize], stride: usize, s_scored: usize, m: &mut [V]) {
    unsafe {
        let mut p = V::load(buf.add(wmax * W));
        for i in 0..n_ext {
            p = p.add(V::load(xp.add((x_row0 + i) * sp)));
            p.store(buf.add((i + wmax + 1) * W));
        }
        let first_i = (stride - (s_scored % stride)) % stride;
        if first_i >= count {
            return;
        }
        let mut off = 0;
        let chunks = widths.chunks_exact(8);
        let rem = chunks.remainder();
        for chunk in chunks {
            let w: [usize; 8] = core::array::from_fn(|j| chunk[j]);
            scan_chunk_strided::<8>(buf, first_i, count, stride, &w, &mut m[off..off + 8]);
            off += 8;
        }
        macro_rules! rem_arms {
            ($($k:literal)*) => {
                match rem.len() {
                    0 => {}
                    $($k => {
                        let w: [usize; $k] = core::array::from_fn(|j| rem[j]);
                        scan_chunk_strided::<$k>(buf, first_i, count, stride, &w, &mut m[off..off + $k]);
                    })*
                    _ => unreachable!(),
                }
            };
        }
        rem_arms!(1 2 3 4 5 6 7);
    }
}

/// Decimate `dst_rows * decim` rows at `src` (row stride `src_stride`) into `dst_rows` contiguous
/// SIMD rows (`dst`, row stride `W`) via exact left-to-right `f32` summation.
#[inline(always)]
unsafe fn decimate_rows(src: *const f32, src_stride: usize, dst: *mut f32, dst_rows: usize, decim: usize) {
    unsafe {
        if decim == 2 {
            for r in 0..dst_rows {
                let a = V::load(src.add((2 * r) * src_stride));
                let b = V::load(src.add((2 * r + 1) * src_stride));
                a.add(b).store(dst.add(r * W));
            }
        } else if decim == 1 {
            for r in 0..dst_rows {
                V::load(src.add(r * src_stride)).store(dst.add(r * W));
            }
        } else {
            for r in 0..dst_rows {
                let base = r * decim;
                let mut acc = V::load(src.add(base * src_stride));
                for k in 1..decim {
                    acc = acc.add(V::load(src.add((base + k) * src_stride)));
                }
                acc.store(dst.add(r * W));
            }
        }
    }
}

/// Push `m_new` new samples from `xp` (stride `x_stride`, starting at row `x_row0`) into an
/// un-rebased rolling `f32` prefix buffer `buf` holding `have` rows (`P[s_scored .. s_scored + have]`),
/// scanning `active_taps` into `m`. Returns `(new_have, new_s_scored)`.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn push_prefix_stage(buf: *mut f32, have: usize, s_scored: usize, tmax: usize, stride: usize,
                            active_taps: &[usize], xp: *const f32, x_stride: usize, x_row0: usize, m_new: usize,
                            m: &mut [V]) -> (usize, usize) {
    if m_new == 0 {
        return (have, s_scored);
    }
    unsafe {
        if have == tmax + 1 {
            if stride == 1 {
                tile_scan_dispatch(buf, m_new, m_new, tmax, xp, x_stride, x_row0, active_taps, m);
            } else {
                tile_scan_strided(buf, m_new, m_new, tmax, xp, x_stride, x_row0, active_taps, stride, s_scored, m);
            }
            std::ptr::copy(buf.add(m_new * W), buf, (tmax + 1) * W);
            (tmax + 1, s_scored + m_new)
        } else {
            let need = (tmax + 1 - have).min(m_new);
            let mut p = V::load(buf.add((have - 1) * W));
            for i in 0..need {
                p = p.add(V::load(xp.add((x_row0 + i) * x_stride)));
                p.store(buf.add((have + i) * W));
            }
            let new_have = have + need;
            let rem = m_new - need;
            if rem > 0 {
                if stride == 1 {
                    tile_scan_dispatch(buf, rem, rem, tmax, xp, x_stride, x_row0 + need, active_taps, m);
                } else {
                    tile_scan_strided(buf, rem, rem, tmax, xp, x_stride, x_row0 + need, active_taps, stride,
                                      s_scored, m);
                }
                std::ptr::copy(buf.add(rem * W), buf, (tmax + 1) * W);
                (tmax + 1, s_scored + rem)
            } else {
                (new_have, s_scored)
            }
        }
    }
}

/// Push `m_new` samples for a `max(taps) == 1` stage (no prefix buffer needed).
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn push_direct_stage(xp: *const f32, x_stride: usize, x_row0: usize, m_new: usize, seen: usize,
                            stride: usize, m: &mut V) -> usize {
    if m_new == 0 {
        return seen;
    }
    unsafe {
        let mut acc = *m;
        if stride == 1 {
            for i in 0..m_new {
                acc = V::load(xp.add((x_row0 + i) * x_stride)).imax(acc);
            }
        } else {
            let first_i = (stride - (seen % stride)) % stride;
            let mut i = first_i;
            while i < m_new {
                acc = V::load(xp.add((x_row0 + i) * x_stride)).imax(acc);
                i += stride;
            }
        }
        *m = acc;
    }
    seen + m_new
}

/// Decimate raw samples `blk[j0 * d_s .. (j0 + count) * d_s]` of `lane` through `decims`
/// (left-to-right `f32` sums) into `out[0..count]`.
fn decimate_lane_range(blk: &Block, lane: usize, decims: &[usize], cum_decim: usize, j0: usize, count: usize,
                       out: &mut Vec<f32>) {
    out.clear();
    if count == 0 {
        return;
    }
    if cum_decim == 1 {
        out.reserve(count);
        for k in 0..count {
            out.push(blk.at(j0 + k, lane));
        }
        return;
    }
    let raw0 = j0 * cum_decim;
    let raw_len = count * cum_decim;
    out.reserve(raw_len);
    for r in 0..raw_len {
        out.push(blk.at(raw0 + r, lane));
    }
    let mut cur_len = raw_len;
    for &d in decims {
        if d > 1 {
            let next_len = cur_len / d;
            for i in 0..next_len {
                let base = i * d;
                let mut acc = out[base];
                for r in 1..d {
                    acc += out[base + r];
                }
                out[i] = acc;
            }
            cur_len = next_len;
        }
    }
    out.truncate(cur_len);
}

/// Exact scalar scan of all requested tap indices in `need_exact` for one `(stage, lane)`.
#[allow(clippy::too_many_arguments)]
fn exact_stage_taps(blk: &Block, lane: usize, decims: &[usize], spec: &StageSpec, need_exact: &[usize],
                    best_row: &mut [f32], sp: usize, exact_starts: &mut [Option<usize>], tmp: &mut Vec<f32>,
                    prefix: &mut Vec<f32>) {
    let n_s = spec.stage_n;
    decimate_lane_range(blk, lane, decims, spec.cum_decim, 0, n_s, tmp);
    if !spec.use_prefix {
        // Only tap 1 is present
        let mut best_v = LOWEST;
        let mut best_j = 0usize;
        let mut j = 0usize;
        while j < n_s {
            let v = tmp[j];
            if v > best_v {
                best_v = v;
                best_j = j;
            }
            j += spec.stride;
        }
        for &u in need_exact {
            best_row[u * sp + lane] = best_v;
            exact_starts[u] = Some(best_j);
        }
        return;
    }
    prefix.clear();
    prefix.reserve(n_s + 1);
    prefix.push(0.0f32);
    for &v in tmp.iter() {
        let p = prefix[prefix.len() - 1] + v;
        prefix.push(p);
    }
    for &u in need_exact {
        let t = spec.active_taps[u];
        let mut best_v = LOWEST;
        let mut best_j = 0usize;
        let mut j = 0usize;
        while j + t <= n_s {
            let v = prefix[j + t] - prefix[j];
            if v > best_v {
                best_v = v;
                best_j = j;
            }
            j += spec.stride;
        }
        best_row[u * sp + lane] = best_v;
        exact_starts[u] = Some(best_j);
    }
}

/// Validate and run the generic CSR multi-stage decimated multi-tap boxcar scan.
/// Returns `0` on success, `3` on an invalid stage/tap/stride specification.
#[allow(clippy::too_many_arguments)]
pub fn decimated_multitap_scan(blk: &Block, stage_decim: &[i64], tap_offsets: &[i64], taps: &[i64],
                               stage_strides: &[i64], snr: &mut [f32], wout: &mut [i64], sout: &mut [i64]) -> i32 {
    let n_stages = stage_decim.len();
    if n_stages == 0 || tap_offsets.len() != n_stages + 1 || stage_strides.len() != n_stages || tap_offsets[0] != 0 {
        return 3;
    }
    let (n, s, sp) = (blk.n, blk.s, blk.sp);
    let mut specs: Vec<StageSpec> = Vec::with_capacity(n_stages);
    let mut cum_decim: usize = 1;
    let mut prev_n = n;
    for st in 0..n_stages {
        let d_i64 = stage_decim[st];
        let str_i64 = stage_strides[st];
        let o0 = tap_offsets[st];
        let o1 = tap_offsets[st + 1];
        if d_i64 < 1 || str_i64 < 1 || o1 <= o0 || o1 as usize > taps.len() {
            return 3;
        }
        let decim = d_i64 as usize;
        let Some(next_cum) = cum_decim.checked_mul(decim) else {
            return 3;
        };
        cum_decim = next_cum;
        let raw_taps = &taps[o0 as usize..o1 as usize];
        if raw_taps.iter().any(|&t| t < 1) {
            return 3;
        }
        let stage_n = prev_n / decim;
        prev_n = stage_n;
        let use_prefix = raw_taps.iter().any(|&t| t >= 2);
        let mut active_taps: Vec<usize> = raw_taps
            .iter()
            .filter(|&&t| (t as usize) <= stage_n)
            .map(|&t| t as usize)
            .collect();
        active_taps.sort_unstable();
        active_taps.dedup();
        let tmax = active_taps.last().copied().unwrap_or(0);
        specs.push(StageSpec {
            decim,
            cum_decim,
            stride: str_i64 as usize,
            stage_n,
            raw_taps,
            active_taps,
            use_prefix,
            tmax,
        });
    }

    snr[..s].fill(LOWEST);
    wout[..s].fill(0);
    sout[..s].fill(0);
    if n == 0 {
        return 0;
    }

    // Trim trailing stages that have no active taps
    let mut n_active_stages = 0usize;
    for (st, spc) in specs.iter().enumerate() {
        if !spc.active_taps.is_empty() {
            n_active_stages = st + 1;
        }
    }
    if n_active_stages == 0 {
        return 0;
    }

    // Split into in-tile stages (cum_decim <= MACRO_TILE_CAP) and optional post-tile coarse stages
    let mut n_in_tile = 0usize;
    while n_in_tile < n_active_stages && specs[n_in_tile].cum_decim <= MACRO_TILE_CAP {
        n_in_tile += 1;
    }
    let has_coarse = n_in_tile < n_active_stages;
    let n_bands = sp / W;

    // Storage for in-tile stage results and flat chunk replay metadata
    let mut in_best: Vec<Vec<f32>> = Vec::with_capacity(n_in_tile);
    let mut in_at: Vec<Vec<u32>> = Vec::with_capacity(n_in_tile);
    let mut chunk_s0: Vec<usize> = Vec::new();
    let mut chunk_s1: Vec<usize> = Vec::new();
    let mut pstart: Vec<f32> = Vec::new(); // flat [chunk * n_in_tile + stage][sp]
    let mut tail_chunk = 0usize;

    // Coarse buffer handed to post-tile stages (if any)
    let mut coarse: Vec<f32> = Vec::new();
    let mut coarse_len = 0usize;

    if n_in_tile > 0 {
        let d_split = specs[n_in_tile - 1].cum_decim;
        let macro_tile = (MACRO_TILE_CAP / d_split) * d_split;
        let n_tiles = n / macro_tile;
        let mut k_tiles = 1usize;
        while k_tiles < 32 && (k_tiles * macro_tile) * (k_tiles * macro_tile) < 4 * n {
            k_tiles *= 2;
        }
        let n_tile_chunks = n_tiles.div_ceil(k_tiles);
        tail_chunk = n_tile_chunks;
        let total_chunks = n_tile_chunks + 1;

        let stage_m_new: Vec<usize> = (0..n_in_tile).map(|st| macro_tile / specs[st].cum_decim).collect();
        let mut pbufs: Vec<Vec<V>> = Vec::with_capacity(n_in_tile);
        let mut pbuf_strides: Vec<usize> = Vec::with_capacity(n_in_tile);
        let mut m_acc: Vec<Vec<V>> = Vec::with_capacity(n_in_tile);
        let mut have: Vec<usize> = vec![1; n_in_tile];
        let mut s_scored: Vec<usize> = vec![0; n_in_tile];
        let mut next_have: Vec<usize> = vec![1; n_in_tile];
        let mut next_s_scored: Vec<usize> = vec![0; n_in_tile];

        for st in 0..n_in_tile {
            let nw = specs[st].active_taps.len();
            in_best.push(vec![LOWEST; nw * sp]);
            in_at.push(vec![0u32; nw * sp]);
            m_acc.push(vec![V::splat(LOWEST); n_bands * nw]);
            if specs[st].use_prefix && nw > 0 {
                let stride_rows = stage_m_new[st] + specs[st].tmax + 1;
                pbuf_strides.push(stride_rows);
                pbufs.push(vec![V::splat(0.0); n_bands * stride_rows]);
            } else {
                pbuf_strides.push(0);
                pbufs.push(Vec::new());
            }
        }

        chunk_s0 = vec![0usize; total_chunks * n_in_tile];
        chunk_s1 = vec![0usize; total_chunks * n_in_tile];
        pstart = vec![0.0f32; total_chunks * n_in_tile * sp];

        if has_coarse {
            coarse_len = specs[n_in_tile - 1].stage_n;
            coarse = vec![0.0f32; coarse_len * sp];
        }

        // Right-size L1 ping/pong decimation buffers to the largest stage writing each
        let mut ping_rows = 0usize;
        let mut pong_rows = 0usize;
        let mut use_ping = true;
        for st in 0..n_in_tile {
            if specs[st].decim > 1 {
                if use_ping {
                    ping_rows = ping_rows.max(stage_m_new[st]);
                } else {
                    pong_rows = pong_rows.max(stage_m_new[st]);
                }
                use_ping = !use_ping;
            }
        }
        let mut ping = vec![V::splat(0.0); ping_rows];
        let mut pong = vec![V::splat(0.0); pong_rows];

        // Macro-tile loop: tiles outer, 16-lane bands inner (single read of blk)
        for tile in 0..n_tiles {
            let chunk_id = tile / k_tiles;
            if tile % k_tiles == 0 {
                let c_off = chunk_id * n_in_tile;
                for st in 0..n_in_tile {
                    chunk_s0[c_off + st] = s_scored[st];
                    if specs[st].use_prefix && !specs[st].active_taps.is_empty() {
                        let bstride = pbuf_strides[st];
                        let buf0 = pbufs[st].as_ptr() as *const f32;
                        let p_off = (c_off + st) * sp;
                        for band in 0..n_bands {
                            let col0 = band * W;
                            unsafe {
                                pstart[p_off + col0..p_off + col0 + W]
                                    .copy_from_slice(std::slice::from_raw_parts(buf0.add(band * bstride * W), W));
                            }
                        }
                    }
                }
            }

            let raw_row0 = tile * macro_tile;
            next_have.copy_from_slice(&have);
            next_s_scored.copy_from_slice(&s_scored);

            for band in 0..n_bands {
                let col0 = band * W;
                let mut cur_ptr: *const f32 = unsafe { blk.x.as_ptr().add(raw_row0 * sp + col0) };
                let mut cur_stride: usize = sp;
                let mut use_ping_next = true;

                for st in 0..n_in_tile {
                    let m_new = stage_m_new[st];
                    let decim = specs[st].decim;
                    if decim > 1 {
                        let dst_ptr = if use_ping_next {
                            ping.as_mut_ptr() as *mut f32
                        } else {
                            pong.as_mut_ptr() as *mut f32
                        };
                        unsafe { decimate_rows(cur_ptr, cur_stride, dst_ptr, m_new, decim) };
                        cur_ptr = dst_ptr;
                        cur_stride = W;
                        use_ping_next = !use_ping_next;
                    }

                    let nw = specs[st].active_taps.len();
                    if nw > 0 {
                        let m_slice = &mut m_acc[st][band * nw..(band + 1) * nw];
                        if specs[st].use_prefix {
                            let bstride = pbuf_strides[st];
                            let buf = unsafe { (pbufs[st].as_mut_ptr() as *mut f32).add(band * bstride * W) };
                            let (nh, ns) = unsafe {
                                push_prefix_stage(buf, have[st], s_scored[st], specs[st].tmax, specs[st].stride,
                                                  &specs[st].active_taps, cur_ptr, cur_stride, 0, m_new, m_slice)
                            };
                            if band == 0 {
                                next_have[st] = nh;
                                next_s_scored[st] = ns;
                            }
                        } else {
                            let ns = unsafe {
                                push_direct_stage(cur_ptr, cur_stride, 0, m_new, s_scored[st], specs[st].stride,
                                                  &mut m_slice[0])
                            };
                            if band == 0 {
                                next_s_scored[st] = ns;
                            }
                        }
                    }

                    if st + 1 == n_in_tile && has_coarse {
                        let c_row0 = tile * m_new;
                        let cp = coarse.as_mut_ptr();
                        unsafe {
                            for r in 0..m_new {
                                V::load(cur_ptr.add(r * cur_stride)).store(cp.add((c_row0 + r) * sp + col0));
                            }
                        }
                    }
                }
            }

            std::mem::swap(&mut have, &mut next_have);
            std::mem::swap(&mut s_scored, &mut next_s_scored);

            if (tile + 1) % k_tiles == 0 || tile + 1 == n_tiles {
                let c_off = chunk_id * n_in_tile;
                for st in 0..n_in_tile {
                    chunk_s1[c_off + st] = s_scored[st];
                    let nw = specs[st].active_taps.len();
                    if nw > 0 {
                        for band in 0..n_bands {
                            let col0 = band * W;
                            fold(&mut m_acc[st][band * nw..(band + 1) * nw], &mut in_best[st], &mut in_at[st], col0,
                                 sp, chunk_id as u32);
                        }
                    }
                }
            }
        }

        // Tail chunk: record pstart before pushing tail rows & flushing halos
        let tc_off = tail_chunk * n_in_tile;
        for st in 0..n_in_tile {
            chunk_s0[tc_off + st] = s_scored[st];
            if specs[st].use_prefix && !specs[st].active_taps.is_empty() {
                let bstride = pbuf_strides[st];
                let buf0 = pbufs[st].as_ptr() as *const f32;
                let p_off = (tc_off + st) * sp;
                for band in 0..n_bands {
                    let col0 = band * W;
                    unsafe {
                        pstart[p_off + col0..p_off + col0 + W]
                            .copy_from_slice(std::slice::from_raw_parts(buf0.add(band * bstride * W), W));
                    }
                }
            }
        }

        let tail_raw0 = n_tiles * macro_tile;
        let tail_n = n - tail_raw0;
        if tail_n > 0 {
            let mut tail_rows = vec![0usize; n_in_tile];
            let mut prev_tail = tail_n;
            for st in 0..n_in_tile {
                prev_tail /= specs[st].decim;
                tail_rows[st] = prev_tail;
            }
            next_have.copy_from_slice(&have);
            next_s_scored.copy_from_slice(&s_scored);

            for band in 0..n_bands {
                let col0 = band * W;
                let mut cur_ptr: *const f32 = unsafe { blk.x.as_ptr().add(tail_raw0 * sp + col0) };
                let mut cur_stride: usize = sp;
                let mut use_ping_next = true;

                for st in 0..n_in_tile {
                    let m_new = tail_rows[st];
                    if m_new == 0 {
                        break;
                    }
                    let decim = specs[st].decim;
                    if decim > 1 {
                        let dst_ptr = if use_ping_next {
                            ping.as_mut_ptr() as *mut f32
                        } else {
                            pong.as_mut_ptr() as *mut f32
                        };
                        unsafe { decimate_rows(cur_ptr, cur_stride, dst_ptr, m_new, decim) };
                        cur_ptr = dst_ptr;
                        cur_stride = W;
                        use_ping_next = !use_ping_next;
                    }

                    let nw = specs[st].active_taps.len();
                    if nw > 0 {
                        let m_slice = &mut m_acc[st][band * nw..(band + 1) * nw];
                        if specs[st].use_prefix {
                            let bstride = pbuf_strides[st];
                            let buf = unsafe { (pbufs[st].as_mut_ptr() as *mut f32).add(band * bstride * W) };
                            let (nh, ns) = unsafe {
                                push_prefix_stage(buf, have[st], s_scored[st], specs[st].tmax, specs[st].stride,
                                                  &specs[st].active_taps, cur_ptr, cur_stride, 0, m_new, m_slice)
                            };
                            if band == 0 {
                                next_have[st] = nh;
                                next_s_scored[st] = ns;
                            }
                        } else {
                            let ns = unsafe {
                                push_direct_stage(cur_ptr, cur_stride, 0, m_new, s_scored[st], specs[st].stride,
                                                  &mut m_slice[0])
                            };
                            if band == 0 {
                                next_s_scored[st] = ns;
                            }
                        }
                    }

                    if st + 1 == n_in_tile && has_coarse {
                        let c_row0 = n_tiles * stage_m_new[st];
                        let cp = coarse.as_mut_ptr();
                        unsafe {
                            for r in 0..m_new {
                                V::load(cur_ptr.add(r * cur_stride)).store(cp.add((c_row0 + r) * sp + col0));
                            }
                        }
                    }
                }
            }
            std::mem::swap(&mut have, &mut next_have);
            std::mem::swap(&mut s_scored, &mut next_s_scored);
        }

        // Flush remaining unscored prefix halo rows in every in-tile stage
        for st in 0..n_in_tile {
            let nw = specs[st].active_taps.len();
            if nw == 0 {
                continue;
            }
            if specs[st].use_prefix {
                let bstride = pbuf_strides[st];
                let h_rows = have[st];
                let stride = specs[st].stride;
                let s0 = s_scored[st];
                for band in 0..n_bands {
                    let buf = unsafe { (pbufs[st].as_ptr() as *const f32).add(band * bstride * W) };
                    let m_slice = &mut m_acc[st][band * nw..(band + 1) * nw];
                    for (j, &t) in specs[st].active_taps.iter().enumerate() {
                        if h_rows > t {
                            let limit = h_rows - t;
                            let first_i = (stride - (s0 % stride)) % stride;
                            let mut acc = m_slice[j];
                            let mut i = first_i;
                            while i < limit {
                                unsafe {
                                    let row = buf.add(i * W);
                                    acc = V::load(row.add(t * W)).sub(V::load(row)).imax(acc);
                                }
                                i += stride;
                            }
                            m_slice[j] = acc;
                        }
                    }
                }
            }
            chunk_s1[tc_off + st] = specs[st].stage_n;
            for band in 0..n_bands {
                let col0 = band * W;
                fold(&mut m_acc[st][band * nw..(band + 1) * nw], &mut in_best[st], &mut in_at[st], col0, sp,
                     tail_chunk as u32);
            }
        }
    }

    // Optional post-tile coarse stages (d_s > MACRO_TILE_CAP): exact scan directly
    let n_coarse_stages = n_active_stages - n_in_tile;
    let mut coarse_best: Vec<Vec<f32>> = Vec::with_capacity(n_coarse_stages);
    let mut coarse_start: Vec<Vec<usize>> = Vec::with_capacity(n_coarse_stages);
    if has_coarse {
        let mut cur_buf: Vec<f32> = if n_in_tile > 0 {
            coarse
        } else {
            coarse_len = n;
            blk.x.to_vec()
        };
        let mut cur_len = coarse_len;
        let mut prefix_lane: Vec<f32> = Vec::new();
        for st in n_in_tile..n_active_stages {
            let decim = specs[st].decim;
            let next_len = cur_len / decim;
            if decim > 1 {
                let mut next_buf = vec![0.0f32; next_len * sp];
                for r in 0..next_len {
                    let base = r * decim;
                    for lane in 0..s {
                        let mut acc = cur_buf[base * sp + lane];
                        for k in 1..decim {
                            acc += cur_buf[(base + k) * sp + lane];
                        }
                        next_buf[r * sp + lane] = acc;
                    }
                }
                cur_buf = next_buf;
                cur_len = next_len;
            }
            let nw = specs[st].active_taps.len();
            let mut b_st = vec![LOWEST; nw * s];
            let mut j_st = vec![0usize; nw * s];
            if nw > 0 {
                let stride = specs[st].stride;
                if !specs[st].use_prefix {
                    for lane in 0..s {
                        let mut bv = LOWEST;
                        let mut bj = 0usize;
                        let mut j = 0usize;
                        while j < cur_len {
                            let v = cur_buf[j * sp + lane];
                            if v > bv {
                                bv = v;
                                bj = j;
                            }
                            j += stride;
                        }
                        b_st[lane] = bv;
                        j_st[lane] = bj;
                    }
                } else {
                    for lane in 0..s {
                        prefix_lane.clear();
                        prefix_lane.reserve(cur_len + 1);
                        prefix_lane.push(0.0f32);
                        for r in 0..cur_len {
                            let p = prefix_lane[r] + cur_buf[r * sp + lane];
                            prefix_lane.push(p);
                        }
                        for (u, &t) in specs[st].active_taps.iter().enumerate() {
                            let mut bv = LOWEST;
                            let mut bj = 0usize;
                            let mut j = 0usize;
                            while j + t <= cur_len {
                                let v = prefix_lane[j + t] - prefix_lane[j];
                                if v > bv {
                                    bv = v;
                                    bj = j;
                                }
                                j += stride;
                            }
                            b_st[u * s + lane] = bv;
                            j_st[u * s + lane] = bj;
                        }
                    }
                }
            }
            coarse_best.push(b_st);
            coarse_start.push(j_st);
        }
    }

    // Per-lane exact fallback (when best <= 0), f64-scaled winner selection, and chunk replay
    let decims_all: Vec<usize> = specs.iter().map(|spc| spc.decim).collect();
    let mut exact_starts: Vec<Vec<Option<usize>>> =
        (0..n_in_tile).map(|st| vec![None; specs[st].active_taps.len()]).collect();
    let mut need_exact: Vec<usize> = Vec::new();
    let mut tmp_y: Vec<f32> = Vec::new();
    let mut tmp_prefix: Vec<f32> = Vec::new();

    for lane in 0..s {
        for st in 0..n_in_tile {
            let nw = specs[st].active_taps.len();
            if nw == 0 {
                continue;
            }
            need_exact.clear();
            for u in 0..nw {
                exact_starts[st][u] = None;
                if in_best[st][u * sp + lane] <= 0.0 {
                    need_exact.push(u);
                }
            }
            if !need_exact.is_empty() {
                exact_stage_taps(blk, lane, &decims_all[..=st], &specs[st], &need_exact, &mut in_best[st], sp,
                                 &mut exact_starts[st], &mut tmp_y, &mut tmp_prefix);
            }
        }

        let mut top = LOWEST as f64;
        let mut top_st = usize::MAX;
        let mut top_u = usize::MAX;
        let mut top_tap = 0usize;

        for (st, spc) in specs[..n_active_stages].iter().enumerate() {
            let d_s = spc.cum_decim;
            let n_s = spc.stage_n;
            for &t_i64 in spc.raw_taps {
                let t = t_i64 as usize;
                if t > n_s {
                    continue;
                }
                let u = spc.active_taps.binary_search(&t).unwrap();
                let sum_f32 = if st < n_in_tile {
                    in_best[st][u * sp + lane]
                } else {
                    coarse_best[st - n_in_tile][u * s + lane]
                };
                let v = (sum_f32 as f64) * (1.0f64 / ((t * d_s) as f64).sqrt());
                if v > top {
                    top = v;
                    top_st = st;
                    top_u = u;
                    top_tap = t;
                }
            }
        }

        if top_st == usize::MAX {
            continue;
        }
        let d_s = specs[top_st].cum_decim;
        let start_j = if top_st >= n_in_tile {
            coarse_start[top_st - n_in_tile][top_u * s + lane]
        } else if let Some(sj) = exact_starts[top_st][top_u] {
            sj
        } else {
            let c = in_at[top_st][top_u * sp + lane] as usize;
            let idx = c * n_in_tile + top_st;
            let j0 = chunk_s0[idx];
            let j1 = if c < tail_chunk {
                chunk_s1[idx]
            } else {
                specs[top_st].stage_n - top_tap + 1
            };
            let target = in_best[top_st][top_u * sp + lane];
            let stride = specs[top_st].stride;
            let first_j = if j0 % stride == 0 { j0 } else { j0 + (stride - (j0 % stride)) };
            if !specs[top_st].use_prefix {
                decimate_lane_range(blk, lane, &decims_all[..=top_st], d_s, j0, j1 - j0, &mut tmp_y);
                let mut found = first_j;
                let mut j = first_j;
                while j < j1 {
                    if tmp_y[j - j0] == target {
                        found = j;
                        break;
                    }
                    j += stride;
                }
                found
            } else {
                let n_y = (j1 - j0) + top_tap - 1;
                decimate_lane_range(blk, lane, &decims_all[..=top_st], d_s, j0, n_y, &mut tmp_y);
                tmp_prefix.clear();
                tmp_prefix.reserve(n_y + 1);
                tmp_prefix.push(pstart[idx * sp + lane]);
                for &v in tmp_y.iter() {
                    let p = tmp_prefix[tmp_prefix.len() - 1] + v;
                    tmp_prefix.push(p);
                }
                let mut found = first_j;
                let mut j = first_j;
                while j < j1 {
                    if tmp_prefix[j - j0 + top_tap] - tmp_prefix[j - j0] == target {
                        found = j;
                        break;
                    }
                    j += stride;
                }
                found
            }
        };

        snr[lane] = top as f32;
        wout[lane] = (top_tap * d_s) as i64;
        sout[lane] = (start_j * d_s) as i64;
    }

    0
}
