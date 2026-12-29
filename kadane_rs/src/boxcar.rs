//! The linear boxcar kernels: `kadane_core.simd.single_pulse_snr_prefix_interleaved` (a width bank on
//! float32 prefix sums) and `single_pulse_snr_decimate_interleaved` (the decimated power-of-two scan),
//! with the same results.

use crate::block::Block;
use crate::simd::{V, W, prefetch};

const LOWEST: f32 = -f32::MAX;

// ------------------------------------------------------------------------------------ prefix bank
// Band by band (16 lanes), the prefix sums P (float32, added in row order from 0, as the oracle's) of
// a tile of TILE starts and the wmax rows after it sit in a small linear buffer (in L1). One loop
// walks the tile's starts, keeping the maximum of P[s + w] - P[s] for every width of the bank in
// registers, and in the same iteration adds the next prefix row to the buffer (so the additions'
// latency hides behind the loads); at the end of the tile the last wmax + 1 rows move to the front.
// The paper's banks (power-of-two and geometric 1.5, to 128) are compiled in, so every load is at a
// constant offset from the start's row. Only maxima are kept: at the end of each tile they are
// folded into a per-width best with the first tile reaching it, and the start of the winning width
// is found afterwards by recomputing that tile's prefix sums from the stored P at its first start.
// The maxima are integer maxima on the float bits (`V::imax`), exact for a positive maximum; a width
// whose best is not positive is rescanned exactly for that stream ([`exact_width`]).

const TILE: usize = 256;
const POWER2_128: [usize; 8] = [1, 2, 4, 8, 16, 32, 64, 128];
const GEOMETRIC_128: [usize; 12] = [1, 2, 3, 4, 6, 9, 13, 19, 28, 42, 63, 94];
const GEOMETRIC_128_CAP: [usize; 13] = [1, 2, 3, 4, 6, 9, 13, 19, 28, 42, 63, 94, 128];
const PRESTO_128: [usize; 12] = [1, 2, 3, 4, 6, 9, 14, 20, 30, 45, 70, 100];
const IGRID_S0: [usize; 5] = [1, 2, 3, 4, 6];
const IGRID_S1: [usize; 2] = [4, 6];
const IGRID_S5: [usize; 1] = [4];
const BOXDIT_S12: [usize; 16] = [17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32];

/// Starts [0, count) of the tile in `buf` (row i = P[s0 + i]), widths `widths` (offsets in rows),
/// maxima into `m`; for the first `n_ext` starts also row i + wmax + 1 = row i + wmax + x[x_row0 + i]
/// (x_row0 = s0 + wmax, the stream row of that addition; `xp` points at the band's first lane).
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn tile_scan<const NW: usize>(buf: *mut f32, count: usize, n_ext: usize, wmax: usize, xp: *const f32,
                                     sp: usize, x_row0: usize, widths: &[usize; NW], m: &mut [V]) {
    let mut acc: [V; NW] = core::array::from_fn(|j| m[j]);
    unsafe {
        let mut p = V::load(buf.add(wmax * W));
        for i in 0..count {
            let row = buf.add(i * W);
            if i < n_ext {
                p = p.add(V::load(xp.add((x_row0 + i) * sp)));
                p.store(row.add((wmax + 1) * W));
            }
            let p0 = V::load(row);
            for j in 0..NW {
                acc[j] = V::load(row.add(widths[j] * W)).sub(p0).imax(acc[j]);
            }
        }
    }
    m[..NW].copy_from_slice(&acc);
}

/// Scan `K` widths together over starts `[0, count)` of `buf`, loading `p0 = V::load(row)` once per
/// `K` widths instead of once per width.
#[inline(always)]
unsafe fn scan_chunk<const K: usize>(buf: *const f32, count: usize, widths: &[usize; K], m: &mut [V]) {
    let mut acc: [V; K] = core::array::from_fn(|j| m[j]);
    unsafe {
        for i in 0..count {
            let row = buf.add(i * W);
            let p0 = V::load(row);
            for j in 0..K {
                acc[j] = V::load(row.add(widths[j] * W)).sub(p0).imax(acc[j]);
            }
        }
    }
    m[..K].copy_from_slice(&acc);
}

/// Scan 8 consecutive widths `[base_w .. base_w + 8)` over starts `[0, count)` using compile-time
/// immediate offsets `0..7 * W` from `row + base_w * W` (used by `dense128` and `BoxDIT` stage 0).
#[inline(always)]
unsafe fn scan_chunk_consec8(buf: *const f32, count: usize, base_w: usize, m: &mut [V]) {
    let mut acc: [V; 8] = core::array::from_fn(|j| m[j]);
    let off_base = base_w * W;
    unsafe {
        for i in 0..count {
            let row = buf.add(i * W);
            let p0 = V::load(row);
            let hi = row.add(off_base);
            for j in 0..8 {
                acc[j] = V::load(hi.add(j * W)).sub(p0).imax(acc[j]);
            }
        }
    }
    m[..8].copy_from_slice(&acc);
}

/// Widths outer in register-tiled chunks of 8, for banks too large to keep every maximum in
/// registers (the rows are filled first).
#[allow(clippy::too_many_arguments)]
unsafe fn tile_scan_any(buf: *mut f32, count: usize, n_ext: usize, wmax: usize, xp: *const f32, sp: usize,
                        x_row0: usize, widths: &[usize], m: &mut [V]) {
    unsafe {
        let mut p = V::load(buf.add(wmax * W));
        for i in 0..n_ext {
            p = p.add(V::load(xp.add((x_row0 + i) * sp)));
            p.store(buf.add((i + wmax + 1) * W));
        }
        let mut off = 0;
        let chunks = widths.chunks_exact(8);
        let rem = chunks.remainder();
        for chunk in chunks {
            if chunk[7] == chunk[0] + 7 {
                scan_chunk_consec8(buf, count, chunk[0], &mut m[off..off + 8]);
            } else {
                let w: [usize; 8] = core::array::from_fn(|j| chunk[j]);
                scan_chunk::<8>(buf, count, &w, &mut m[off..off + 8]);
            }
            off += 8;
        }
        macro_rules! rem_arms {
            ($($k:literal)*) => {
                match rem.len() {
                    0 => {}
                    $($k => {
                        let w: [usize; $k] = core::array::from_fn(|j| rem[j]);
                        scan_chunk::<$k>(buf, count, &w, &mut m[off..off + $k]);
                    })*
                    _ => unreachable!(),
                }
            };
        }
        rem_arms!(1 2 3 4 5 6 7);
    }
}

/// The tile scan with the widths compiled in for the paper's and comparators' banks, else with up
/// to 16 widths in registers, else 8-wide chunks.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn tile_scan_dispatch(buf: *mut f32, count: usize, n_ext: usize, wmax: usize, xp: *const f32,
                                        sp: usize, x_row0: usize, widths: &[usize], m: &mut [V]) {
    unsafe {
        macro_rules! generic_arm {
            ($k:literal) => {{
                let w: [usize; $k] = core::array::from_fn(|j| widths[j]);
                tile_scan::<$k>(buf, count, n_ext, wmax, xp, sp, x_row0, &w, m)
            }};
        }
        match widths.len() {
            1 if widths == IGRID_S5 => tile_scan::<1>(buf, count, n_ext, wmax, xp, sp, x_row0, &IGRID_S5, m),
            1 => generic_arm!(1),
            2 if widths == IGRID_S1 => tile_scan::<2>(buf, count, n_ext, wmax, xp, sp, x_row0, &IGRID_S1, m),
            2 => generic_arm!(2),
            3 => generic_arm!(3),
            4 => generic_arm!(4),
            5 if widths == IGRID_S0 => tile_scan::<5>(buf, count, n_ext, wmax, xp, sp, x_row0, &IGRID_S0, m),
            5 => generic_arm!(5),
            6 => generic_arm!(6),
            7 => generic_arm!(7),
            8 if widths == POWER2_128 => tile_scan::<8>(buf, count, n_ext, wmax, xp, sp, x_row0, &POWER2_128, m),
            8 => generic_arm!(8),
            9 => generic_arm!(9),
            10 => generic_arm!(10),
            11 => generic_arm!(11),
            12 if widths == GEOMETRIC_128 => {
                tile_scan::<12>(buf, count, n_ext, wmax, xp, sp, x_row0, &GEOMETRIC_128, m)
            }
            12 if widths == PRESTO_128 => tile_scan::<12>(buf, count, n_ext, wmax, xp, sp, x_row0, &PRESTO_128, m),
            12 => generic_arm!(12),
            13 if widths == GEOMETRIC_128_CAP => {
                tile_scan::<13>(buf, count, n_ext, wmax, xp, sp, x_row0, &GEOMETRIC_128_CAP, m)
            }
            13 => generic_arm!(13),
            14 => generic_arm!(14),
            15 => generic_arm!(15),
            16 if widths == BOXDIT_S12 => tile_scan::<16>(buf, count, n_ext, wmax, xp, sp, x_row0, &BOXDIT_S12, m),
            16 => generic_arm!(16),
            _ => tile_scan_any(buf, count, n_ext, wmax, xp, sp, x_row0, widths, m),
        }
    }
}

/// Fold one band's tile maxima into the per-width best (strictly greater: the first tile wins).
pub(crate) fn fold(m: &mut [V], best: &mut [f32], at: &mut [u32], col0: usize, sp: usize, tile: u32) {
    for (j, mj) in m.iter_mut().enumerate() {
        let o = j * sp + col0;
        unsafe {
            let bp = best.as_mut_ptr().add(o);
            let b = V::load(bp);
            let mut gt = mj.gt_mask(b);
            if gt != 0 {
                b.blend(gt, *mj).store(bp);
                while gt != 0 {
                    at[o + gt.trailing_zeros() as usize] = tile;
                    gt &= gt - 1;
                }
            }
        }
        *mj = V::splat(LOWEST);
    }
}

/// The best window sum of width `w` in one stream and its first start, from float32 prefix sums
/// added in order: the exact path for a width whose best is not positive.
fn exact_width(blk: &Block, lane: usize, w: usize) -> (f32, usize) {
    let n = blk.n;
    let mut prefix = Vec::with_capacity(n + 1);
    prefix.push(0.0f32);
    for t in 0..n {
        let p = prefix[t] + blk.at(t, lane);
        prefix.push(p);
    }
    let (mut best, mut at) = (LOWEST, 0);
    for st in 0..=n - w {
        let v = prefix[st + w] - prefix[st];
        if v > best {
            best = v;
            at = st;
        }
    }
    (best, at)
}

pub fn prefix_bank(blk: &Block, widths: &[i64], snr: &mut [f32], wout: &mut [i64], sout: &mut [i64]) {
    let (n, s, sp) = (blk.n, blk.s, blk.sp);
    snr[..s].fill(LOWEST);
    wout[..s].fill(0);
    sout[..s].fill(0);
    let mut uw: Vec<usize> = widths.iter().filter(|&&w| w >= 1 && w as usize <= n).map(|&w| w as usize).collect();
    uw.sort_unstable();
    uw.dedup();
    if n == 0 || uw.is_empty() {
        return;
    }
    let (wmin, wmax, nw) = (uw[0], uw[uw.len() - 1], uw.len());
    let n_main = n - wmax + 1; // starts at which every width fits
    let n_tiles = n_main.div_ceil(TILE);
    let mut best = vec![LOWEST; nw * sp];
    let mut at = vec![0u32; nw * sp];
    let mut pstart = vec![0.0f32; (n_tiles + 1) * sp];
    let mut m = vec![V::splat(LOWEST); nw];
    // one buffer of rows per band (64-byte aligned); tiles outer, so every band of a tile reads rows
    // of the block that are still in cache
    let n_bands = sp / W;
    let stride = TILE + wmax + 1;
    let mut buf_v = vec![V::splat(0.0); n_bands * stride];
    let buf0 = buf_v.as_mut_ptr() as *mut f32;
    let band_buf = |band: usize| unsafe { buf0.add(band * stride * W) };
    let band_x = |band: usize| unsafe { blk.x.as_ptr().add(band * W) };
    for band in 0..n_bands {
        // rows P[0 ..= wmax]
        let (buf, xp) = (band_buf(band), band_x(band));
        unsafe {
            let mut p = V::splat(0.0);
            p.store(buf);
            for r in 1..=wmax {
                p = p.add(V::load(xp.add((r - 1) * sp)));
                p.store(buf.add(r * W));
            }
        }
    }
    for t in 0..n_tiles {
        let s0 = t * TILE;
        let count = (s0 + TILE).min(n_main) - s0;
        // row i + wmax + 1 = P[s0 + i + wmax + 1] exists while s0 + i + wmax + 1 <= n
        let n_ext = count.min(n - (s0 + wmax).min(n));
        for band in 0..n_bands {
            let (buf, xp, col0) = (band_buf(band), band_x(band), band * W);
            unsafe {
                pstart[t * sp + col0..t * sp + col0 + W].copy_from_slice(std::slice::from_raw_parts(buf, W));
                tile_scan_dispatch(buf, count, n_ext, wmax, xp, sp, s0 + wmax, &uw, &mut m);
            }
            fold(&mut m, &mut best, &mut at, col0, sp, t as u32);
            if t + 1 < n_tiles {
                unsafe { std::ptr::copy(buf.add(count * W), buf, (wmax + 1) * W) };
            }
        }
    }
    // the last starts, where only the narrower widths fit: rows P[n_main ..= n]
    let off = n_main - (n_tiles - 1) * TILE;
    for band in 0..n_bands {
        let (buf, col0) = (band_buf(band), band * W);
        unsafe {
            pstart[n_tiles * sp + col0..n_tiles * sp + col0 + W]
                .copy_from_slice(std::slice::from_raw_parts(buf.add(off * W), W));
        }
        if wmin < wmax {
            for (j, &w) in uw.iter().enumerate() {
                if w < wmax {
                    let mut acc = m[j];
                    for i in off..off + (n - w + 1 - n_main) {
                        unsafe {
                            let row = buf.add(i * W);
                            acc = V::load(row.add(w * W)).sub(V::load(row)).imax(acc);
                        }
                    }
                    m[j] = acc;
                }
            }
            fold(&mut m, &mut best, &mut at, col0, sp, n_tiles as u32);
        }
    }
    let mut prefix = Vec::with_capacity(TILE + wmax + 1);
    let mut exact: Vec<Option<usize>> = vec![None; nw]; // first start of a width rescanned exactly
    for lane in 0..s {
        for j in 0..nw {
            exact[j] = None;
            if best[j * sp + lane] <= 0.0 {
                let (v, at) = exact_width(blk, lane, uw[j]);
                best[j * sp + lane] = v;
                exact[j] = Some(at);
            }
        }
        let mut top = LOWEST as f64;
        let mut top_j = usize::MAX;
        for &w in widths {
            if w < 1 || w as usize > n {
                continue;
            }
            let j = uw.binary_search(&(w as usize)).unwrap();
            let v = best[j * sp + lane] as f64 * (1.0 / (w as f64).sqrt());
            if v > top {
                top = v;
                top_j = j;
            }
        }
        if top_j == usize::MAX {
            continue;
        }
        let w = uw[top_j];
        if let Some(start) = exact[top_j] {
            snr[lane] = top as f32;
            wout[lane] = w as i64;
            sout[lane] = start as i64;
            continue;
        }
        let tile = at[top_j * sp + lane] as usize;
        let (s0, s_end) = if tile < n_tiles { (tile * TILE, (tile * TILE + TILE).min(n_main)) } else { (n_main, n - w + 1) };
        prefix.clear();
        prefix.push(pstart[tile * sp + lane]);
        for r in s0 + 1..s_end + w {
            let p = prefix[prefix.len() - 1] + blk.at(r - 1, lane);
            prefix.push(p);
        }
        let target = best[top_j * sp + lane];
        let start = (s0..s_end).find(|&st| prefix[st + w - s0] - prefix[st - s0] == target).unwrap_or(s0);
        snr[lane] = top as f32;
        wout[lane] = w as i64;
        sout[lane] = start as i64;
    }
}

// ------------------------------------------------------------------------ decimated power-of-two scan
// One read of the block in row order. Inside sub-blocks of 64 rows the widths 1 .. 64 (levels 0 .. 6)
// are complete: a first stage keeps the maxima of levels 0 and 1 in registers and writes the level-2
// sums (16 rows) to a small buffer, and a second takes that buffer through levels 2 .. 6 as a pairwise
// tree. Every k sub-blocks (a chunk) the scaled maxima are folded into a per-level best with the first
// chunk reaching it; the start of the winning level is found afterwards by summing that chunk again.
// Levels 7 and up run on the level-6 sums with exact starts. The in-register maxima are integer
// maxima on the float bits (`V::imax`), exact for a positive maximum (a negative chunk maximum can
// only come out lower, so it never wins against a positive one); a stream whose best is not positive
// is recomputed exactly ([`decimate_exact`]).

const SUB: usize = 64;
const SUB_LEVELS: usize = 7;
const PREFETCH_BYTES: usize = 32768;
const PREFETCH: bool = false; // software prefetch in the first stage (slower than the hardware prefetcher on the EPYC)

/// The lane-wise maximum of a power-of-two number of vectors, as a balanced tree (pairs of
/// neighbours, then pairs of those).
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

/// Rows row0 .. row0 + 63 of lanes [col0, col0 + 16 G): the level 0 and 1 maxima into `macc`
/// rows 0 and 1, the level-2 sums into `l2` (16 rows).
#[inline(never)]
unsafe fn first_stage<const G: usize>(blk: &Block, row0: usize, col0: usize, macc: &mut [f32], l2: &mut [f32]) {
    let (sp, xp) = (blk.sp, blk.x.as_ptr());
    let ahead = PREFETCH_BYTES / 4 / sp + 4;
    unsafe {
        let mp = macc.as_mut_ptr();
        let lp = l2.as_mut_ptr();
        let mut m0: [V; G] = core::array::from_fn(|g| V::load(mp.add(col0 + W * g)));
        let mut m1: [V; G] = core::array::from_fn(|g| V::load(mp.add(sp + col0 + W * g)));
        for q in 0..SUB / 4 {
            let row = row0 + 4 * q;
            if PREFETCH {
                for r in 0..4 {
                    for g in 0..G {
                        prefetch(xp.wrapping_add((row + ahead + r) * sp + col0 + W * g));
                    }
                }
            }
            for g in 0..G {
                let base = xp.add(row * sp + col0 + W * g);
                let a0 = V::load(base);
                let a1 = V::load(base.add(sp));
                let a2 = V::load(base.add(2 * sp));
                let a3 = V::load(base.add(3 * sp));
                let p = a0.add(a1);
                let s = a2.add(a3);
                m0[g] = m0[g].imax(max4(a0, a1, a2, a3));
                m1[g] = m1[g].imax(p.imax(s));
                p.add(s).store(lp.add(q * sp + col0 + W * g));
            }
        }
        for g in 0..G {
            m0[g].store(mp.add(col0 + W * g));
            m1[g].store(mp.add(sp + col0 + W * g));
        }
    }
}

/// Levels 2 .. 6 of one sub-block for the 16 lanes at `col`, from its 16 level-2 rows; returns the
/// level-6 sum.
#[inline(always)]
unsafe fn second_stage(l2: &[f32], macc: &mut [f32], col: usize, sp: usize) -> V {
    unsafe {
        let lp = l2.as_ptr();
        let mp = macc.as_mut_ptr();
        let mut vals: [V; 16] = core::array::from_fn(|r| V::load(lp.add(r * sp + col)));
        let mut len = 16;
        for lv in 2..SUB_LEVELS {
            let o = mp.add(lv * sp + col);
            let t = match len {
                16 => max_tree::<16>(vals),
                8 => max_tree::<8>(core::array::from_fn(|i| vals[i])),
                4 => max_tree::<4>(core::array::from_fn(|i| vals[i])),
                2 => vals[0].imax(vals[1]),
                _ => vals[0],
            };
            V::load(o).imax(t).store(o);
            if lv < SUB_LEVELS - 1 {
                for j in 0..len / 2 {
                    vals[j] = vals[2 * j].add(vals[2 * j + 1]);
                }
                len /= 2;
            }
        }
        vals[0]
    }
}

/// Fold `macc * inv` (levels 0 .. n_levels - 1) into the running best, strictly greater, and reset
/// `macc`.
#[allow(clippy::too_many_arguments)]
fn fold_levels(macc: &mut [f32], inv: &[f32], n_levels: usize, best: &mut [f32], best_at: &mut [i32], chunk: i32,
               lanes: usize, sp: usize) {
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

/// `kadane_core.core.single_pulse_snr_decimate` on one stream (float32 pair sums, first start on a
/// tie): the exact path for a stream whose best is not positive.
fn decimate_exact(blk: &Block, lane: usize, max_width: i64) -> (f32, i64, i64) {
    let size = blk.n;
    let (mut top, mut tw, mut ts) = (LOWEST, 0i64, 0i64);
    for i in 0..size {
        let v = blk.at(i, lane);
        if v > top {
            (top, tw, ts) = (v, 1, i as i64);
        }
    }
    let mut length = size / 2;
    if max_width < 2 || length == 0 {
        return (top, tw, ts);
    }
    let mut h: Vec<f32> = (0..length).map(|j| blk.at(2 * j, lane) + blk.at(2 * j + 1, lane)).collect();
    let mut width = 2i64;
    loop {
        let inv = (1.0 / (width as f64).sqrt()) as f32;
        for (j, &v) in h[..length].iter().enumerate() {
            let sv = v * inv;
            if sv > top {
                (top, tw, ts) = (sv, width, j as i64 * width);
            }
        }
        if 2 * width > max_width || length < 2 {
            break;
        }
        length /= 2;
        for j in 0..length {
            h[j] = h[2 * j] + h[2 * j + 1];
        }
        width *= 2;
    }
    (top, tw, ts)
}

pub fn decimate_scan(blk: &Block, max_width: i64, snr: &mut [f32], wout: &mut [i64], sout: &mut [i64]) {
    let (size, s, sp) = (blk.n, blk.s, blk.sp);
    snr[..s].fill(LOWEST);
    wout[..s].fill(0);
    sout[..s].fill(0);
    if size == 0 || max_width < 1 {
        return;
    }
    let mut n_levels = 1usize;
    while (1i64 << n_levels) <= max_width && (1usize << n_levels) <= size {
        n_levels += 1;
    }
    let n_in = n_levels.min(SUB_LEVELS);
    let n_rows = n_levels.max(SUB_LEVELS);
    let inv: Vec<f32> = (0..n_rows).map(|l| (1.0 / ((1u64 << l) as f64).sqrt()) as f32).collect();
    let n_sub = size / SUB;
    let mut chunk = 2 * SUB;
    while chunk < 16 * SUB && chunk * chunk < size {
        chunk *= 2;
    }
    let k = chunk / SUB;
    let mut macc = vec![LOWEST; SUB_LEVELS * sp];
    let mut best = vec![LOWEST; n_rows * sp];
    let mut best_at = vec![0i32; n_rows * sp];
    let mut s6 = vec![0.0f32; n_sub * sp];
    let mut l2 = vec![0.0f32; 16 * sp];
    let bands = blk.bands();
    for sb in 0..n_sub {
        let row0 = sb * SUB;
        for &(col0, g) in &bands {
            unsafe {
                match g {
                    4 => first_stage::<4>(blk, row0, col0, &mut macc, &mut l2),
                    2 => first_stage::<2>(blk, row0, col0, &mut macc, &mut l2),
                    _ => first_stage::<1>(blk, row0, col0, &mut macc, &mut l2),
                }
            }
        }
        for col in (0..sp).step_by(W) {
            let v = unsafe { second_stage(&l2, &mut macc, col, sp) };
            unsafe { v.store(s6.as_mut_ptr().add(sb * sp + col)) };
        }
        if (sb + 1) % k == 0 {
            fold_levels(&mut macc, &inv, SUB_LEVELS, &mut best, &mut best_at, (sb / k) as i32, sp, sp);
        }
    }
    let r0 = n_sub * SUB;
    if r0 < size {
        // the last rows: whole aligned windows of widths below 64
        let tail = size - r0;
        let mut buf = vec![0.0f32; (tail / 2).max(1) * sp];
        for t in r0..size {
            for lane in 0..s {
                let v = blk.at(t, lane);
                if v > macc[lane] {
                    macc[lane] = v;
                }
            }
        }
        let mut length = tail / 2;
        if n_in >= 2 && length > 0 {
            for j in 0..length {
                for lane in 0..s {
                    buf[j * sp + lane] = blk.at(r0 + 2 * j, lane) + blk.at(r0 + 2 * j + 1, lane);
                }
            }
            let mut level = 1;
            loop {
                for j in 0..length {
                    for lane in 0..s {
                        let v = buf[j * sp + lane];
                        if v > macc[level * sp + lane] {
                            macc[level * sp + lane] = v;
                        }
                    }
                }
                if level + 1 >= n_in || length < 2 {
                    break;
                }
                length /= 2;
                for j in 0..length {
                    for lane in 0..s {
                        buf[j * sp + lane] = buf[2 * j * sp + lane] + buf[(2 * j + 1) * sp + lane];
                    }
                }
                level += 1;
            }
        }
    }
    if n_sub % k != 0 || r0 < size {
        fold_levels(&mut macc, &inv, n_in, &mut best, &mut best_at, (n_sub / k) as i32, s, sp);
    }
    // widths 128 and up: the width-64 sums halved level by level, starts exact
    let mut length = n_sub;
    let mut level = SUB_LEVELS - 1;
    while level + 1 < n_levels && length >= 2 {
        length /= 2;
        level += 1;
        let sc = inv[level];
        for j in 0..length {
            let start = (j << level) as i32;
            for lane in 0..s {
                let v = s6[2 * j * sp + lane] + s6[(2 * j + 1) * sp + lane];
                s6[j * sp + lane] = v;
                let sv = v * sc;
                if sv > best[level * sp + lane] {
                    best[level * sp + lane] = sv;
                    best_at[level * sp + lane] = start;
                }
            }
        }
    }
    let mut h = vec![0.0f32; chunk];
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
            (snr[lane], wout[lane], sout[lane]) = decimate_exact(blk, lane, max_width);
            continue;
        }
        let start = if top_level < n_in {
            let c0 = best_at[top_level * sp + lane] as usize * chunk;
            let c1 = (c0 + chunk).min(size);
            let n = c1 - c0;
            for i in 0..n {
                h[i] = blk.at(c0 + i, lane);
            }
            let mut length = n;
            for _ in 0..top_level {
                length /= 2;
                for j in 0..length {
                    h[j] = h[2 * j] + h[2 * j + 1];
                }
            }
            let mut found = c0;
            for j in 0..length {
                let v = h[j] * inv[top_level];
                if v == top {
                    found = c0 + (j << top_level);
                    top = v;
                    break;
                }
            }
            found
        } else {
            best_at[top_level * sp + lane] as usize
        };
        snr[lane] = top;
        wout[lane] = 1 << top_level;
        sout[lane] = start as i64;
    }
}
