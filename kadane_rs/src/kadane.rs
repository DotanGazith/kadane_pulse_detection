//! The linear float32 Kadane kernels: `kadane_core.simd.kadane_bias_snr_interleaved_f32` and
//! `kadane_bias_snr_decimate_interleaved_f32`, the same algorithm and arithmetic.
//!
//! The hot loop keeps only running values per pass, `c = c + (x - bias); b = max(c, b); c = max(c, 0)`,
//! for up to 64 lanes in registers, reading the block once in row order. At the start of every
//! chunk c goes to a history, and b at its end. A stream's window is recovered afterwards by
//! replaying the last chunk in which its b rose (and the chunks before it back to the reset that
//! began the run), in the same float32 arithmetic, and is re-scored on the block in float64.

use crate::block::Block;
use crate::simd::{V, W};

pub const F32_START: f32 = -3.0e38; // b before the first sample
pub const F32_MAX_SAMPLES: usize = 1 << 24; // float32 positions are exact below this

/// Rows per chunk: about sqrt(N) / 2 (64 .. 1024), a multiple of the decimation factor.
pub fn lazy_chunk(n: usize, factor: usize) -> usize {
    let mut chunk = 64;
    while chunk < 1024 && 4 * chunk * chunk < n {
        chunk *= 2;
    }
    let f = factor.max(1);
    f.max(chunk - chunk % f)
}

/// One Kadane step: `c = c + v; b = max(c, b); c = max(c, 0)`, both maxima as integer maxima on the
/// float bits. The clamp is exact; the best is exact from the first positive c on, and before that
/// can only be lower (the most negative c), which leaves the best's final value, the chunk where it
/// last rose and the replayed window unchanged whenever the final best is positive. Lanes whose final
/// best is not positive are recomputed exactly ([`exact_window`]).
#[inline(always)]
fn step(c: &mut V, b: &mut V, v: V, zero: V) {
    *c = c.add(v);
    *b = c.imax(*b);
    *c = c.imax(zero);
}

#[inline(always)]
unsafe fn load_row<const G: usize>(p: *const f32) -> [V; G] {
    core::array::from_fn(|g| unsafe { V::load(p.add(W * g)) })
}

/// The hot loop for lanes [col0, col0 + 16 G): NB biases on the samples and, with DEC, one more on
/// the sums of `factor` rows times `scale`. `state` holds (c, b) of pass p in rows 2p, 2p + 1; the
/// history row of chunk j, pass p is 2 P j + 2p (c at the start) and + 1 (b at the end).
#[inline(never)]
unsafe fn scan<const G: usize, const NB: usize, const DEC: bool>(
    blk: &Block, bias: &[f32; 3], state: &mut [f32], hist: &mut [f32], col0: usize, chunk: usize, factor: usize,
    scale: f32,
) {
    let (sp, n, xp) = (blk.sp, blk.n, blk.x.as_ptr());
    let np = NB + DEC as usize;
    let zero = V::splat(0.0);
    let bv = [V::splat(bias[0]), V::splat(bias[1]), V::splat(bias[2])];
    let scale_v = V::splat(scale);
    let mut c = [[zero; G]; 3];
    let mut b = [[zero; G]; 3];
    let sptr = state.as_mut_ptr();
    let hp = hist.as_mut_ptr();
    unsafe {
        for p in 0..np {
            c[p] = load_row::<G>(sptr.add(2 * p * sp + col0));
            b[p] = load_row::<G>(sptr.add((2 * p + 1) * sp + col0));
        }
        for ci in 0..n.div_ceil(chunk) {
            let r0 = ci * chunk;
            let r1 = (r0 + chunk).min(n);
            let hrow = ci * 2 * np;
            for p in 0..np {
                for g in 0..G {
                    c[p][g].store(hp.add((hrow + 2 * p) * sp + col0 + W * g));
                }
            }
            if !DEC {
                for row in r0..r1 {
                    let x = load_row::<G>(xp.add(row * sp + col0));
                    for p in 0..NB {
                        for g in 0..G {
                            step(&mut c[p][g], &mut b[p][g], x[g].sub(bv[p]), zero);
                        }
                    }
                }
            } else {
                let n_blocks = (r1 - r0) / factor;
                for j in 0..n_blocks {
                    let base = xp.add((r0 + j * factor) * sp + col0);
                    let mut s = load_row::<G>(base);
                    for p in 0..NB {
                        for g in 0..G {
                            step(&mut c[p][g], &mut b[p][g], s[g].sub(bv[p]), zero);
                        }
                    }
                    for r in 1..factor {
                        let x = load_row::<G>(base.add(r * sp));
                        for p in 0..NB {
                            for g in 0..G {
                                step(&mut c[p][g], &mut b[p][g], x[g].sub(bv[p]), zero);
                            }
                        }
                        for g in 0..G {
                            s[g] = s[g].add(x[g]);
                        }
                    }
                    for g in 0..G {
                        step(&mut c[NB][g], &mut b[NB][g], s[g].mul(scale_v).sub(bv[NB]), zero);
                    }
                }
                for row in (r0 + n_blocks * factor)..r1 {
                    let x = load_row::<G>(xp.add(row * sp + col0));
                    for p in 0..NB {
                        for g in 0..G {
                            step(&mut c[p][g], &mut b[p][g], x[g].sub(bv[p]), zero);
                        }
                    }
                }
            }
            for p in 0..np {
                for g in 0..G {
                    b[p][g].store(hp.add((hrow + 2 * p + 1) * sp + col0 + W * g));
                }
            }
        }
        for p in 0..np {
            for g in 0..G {
                c[p][g].store(sptr.add(2 * p * sp + col0 + W * g));
                b[p][g].store(sptr.add((2 * p + 1) * sp + col0 + W * g));
            }
        }
    }
}

/// The hot loop on every band of the block: NB biases, plus the decimated pass when `dec`.
fn scan_bands(blk: &Block, nb: usize, dec: bool, bias: &[f32; 3], state: &mut [f32], hist: &mut [f32], chunk: usize,
              factor: usize, scale: f32) {
    for (col0, g) in blk.bands() {
        unsafe {
            match (g, nb, dec) {
                (4, 1, false) => scan::<4, 1, false>(blk, bias, state, hist, col0, chunk, factor, scale),
                (2, 1, false) => scan::<2, 1, false>(blk, bias, state, hist, col0, chunk, factor, scale),
                (1, 1, false) => scan::<1, 1, false>(blk, bias, state, hist, col0, chunk, factor, scale),
                (4, 2, false) => scan::<4, 2, false>(blk, bias, state, hist, col0, chunk, factor, scale),
                (2, 2, false) => scan::<2, 2, false>(blk, bias, state, hist, col0, chunk, factor, scale),
                (1, 2, false) => scan::<1, 2, false>(blk, bias, state, hist, col0, chunk, factor, scale),
                (4, 1, true) => scan::<4, 1, true>(blk, bias, state, hist, col0, chunk, factor, scale),
                (2, 1, true) => scan::<2, 1, true>(blk, bias, state, hist, col0, chunk, factor, scale),
                (1, 1, true) => scan::<1, 1, true>(blk, bias, state, hist, col0, chunk, factor, scale),
                _ => unreachable!(),
            }
        }
    }
}

/// Sample j of a pass: the stream (factor 0), or rows j f .. j f + f - 1 summed in order, times scale.
#[inline(always)]
fn pass_sample(blk: &Block, lane: usize, j: usize, factor: usize, scale: f32) -> f32 {
    if factor == 0 {
        return blk.at(j, lane);
    }
    let mut s = blk.at(j * factor, lane);
    for r in 1..factor {
        s += blk.at(j * factor + r, lane);
    }
    s * scale
}

/// The window of the whole per-sample recurrence of one lane, by replaying the pass from its start
/// in float32: the exact path for a lane whose final best is not positive.
fn exact_window(blk: &Block, lane: usize, bias: f32, n_samples: usize, factor: usize, scale: f32) -> (usize, usize) {
    let mut r = Replay { lane, j: 0, j1: n_samples, c: 0.0, b: F32_START, en: -1, st: -1, tp: -1 };
    replay_many(blk, bias, factor, scale, std::slice::from_mut(&mut r));
    let st = r.st.max(0);
    (st as usize, (r.en - st + 1) as usize)
}

/// Per lane (the first `s`), the last chunk in which pass p's best rose; one sweep of the history.
fn last_rise(hist: &[f32], n_chunks: usize, p: usize, np: usize, sp: usize, s: usize) -> Vec<usize> {
    let mut at = vec![0usize; s];
    let mut prev = vec![F32_START; s];
    for j in 0..n_chunks {
        let row = &hist[(2 * np * j + 2 * p + 1) * sp..][..s];
        for lane in 0..s {
            if row[lane] > prev[lane] {
                at[lane] = j;
            }
            prev[lane] = row[lane];
        }
    }
    at
}

/// The replay state of one lane: the per-sample recurrence of [`replay`] over its own range.
#[derive(Clone, Copy)]
struct Replay {
    lane: usize,
    j: usize,
    j1: usize,
    c: f32,
    b: f32,
    en: i64,
    st: i64,
    tp: i64,
}

impl Replay {
    #[inline(always)]
    fn step(&mut self, blk: &Block, bias: f32, factor: usize, scale: f32) {
        self.c += pass_sample(blk, self.lane, self.j, factor, scale) - bias;
        if self.c > self.b {
            self.b = self.c;
            self.en = self.j as i64;
            self.st = self.tp;
        }
        if !(self.c >= 0.0) {
            // below zero or NaN: a NaN ends the run, as the pass's c.imax(0) does for a NaN with its sign bit
            // set (a lane whose pass kept a NaN is replayed in full, see `windows`)
            self.c = 0.0;
            self.tp = self.j as i64 + 1;
        }
        self.j += 1;
    }
}

/// [`replay`] for several lanes at once, four recurrences interleaved so their latency chains overlap.
fn replay_many(blk: &Block, bias: f32, factor: usize, scale: f32, reps: &mut [Replay]) {
    for group in reps.chunks_mut(4) {
        if let [a, b, c, d] = group {
            let common = (a.j1 - a.j).min(b.j1 - b.j).min(c.j1 - c.j).min(d.j1 - d.j);
            for _ in 0..common {
                a.step(blk, bias, factor, scale);
                b.step(blk, bias, factor, scale);
                c.step(blk, bias, factor, scale);
                d.step(blk, bias, factor, scale);
            }
        }
        for r in group.iter_mut() {
            while r.j < r.j1 {
                r.step(blk, bias, factor, scale);
            }
        }
    }
}

/// (start, width) of pass p's best window for every lane, in the pass's samples: the chunk where the
/// best last rose is replayed from its stored c, and while the run began before the replayed range,
/// the chunk before it is replayed for its last reset. A lane whose best never rose above zero, or that
/// has a NaN in its history of bests, is replayed in full instead ([`exact_window`]): `imax` keeps a NaN
/// whose sign bit is clear in c and b, and one whose sign bit is set in a b still below zero.
#[allow(clippy::too_many_arguments)]
fn windows(blk: &Block, hist: &[f32], at: &[usize], p: usize, np: usize, bias: f32, chunk: usize,
           n_samples: usize, factor: usize, scale: f32) -> Vec<(usize, usize)> {
    let sp = blk.sp;
    let h = |j: usize, which: usize, lane: usize| hist[(2 * np * j + 2 * p + which) * sp + lane];
    let n_chunks = hist.len() / (2 * np * sp);
    let mut full: Vec<bool> = (0..at.len()).map(|lane| !(h(n_chunks - 1, 1, lane) > 0.0)).collect();
    // a NaN anywhere in a lane's history of bests, read a chunk at a time (contiguous over the lanes)
    for j in 0..n_chunks {
        let bests = &hist[(2 * np * j + 2 * p + 1) * sp..][..at.len()];
        for (f, b) in full.iter_mut().zip(bests) {
            *f |= b.is_nan();
        }
    }
    let mut reps: Vec<Replay> = at
        .iter()
        .enumerate()
        .map(|(lane, &a)| {
            let j0 = a * chunk;
            let j1 = if full[lane] { j0 } else { (j0 + chunk).min(n_samples) };
            let b0 = if a > 0 { h(a - 1, 1, lane) } else { F32_START };
            Replay { lane, j: j0, j1, c: h(a, 0, lane), b: b0, en: -1, st: -1, tp: -1 }
        })
        .collect();
    replay_many(blk, bias, factor, scale, &mut reps);
    let mut out: Vec<(i64, i64)> = reps.iter().map(|r| (r.st, r.en)).collect();
    // lanes whose run began in an earlier chunk: replay chunk j (best +inf, so only resets count)
    let mut back: Vec<(usize, i64)> = out
        .iter()
        .enumerate()
        .filter(|(lane, (st, _))| *st < 0 && !full[*lane])
        .map(|(lane, _)| (lane, at[lane] as i64 - 1))
        .collect();
    while !back.is_empty() {
        let mut reps: Vec<Replay> = Vec::with_capacity(back.len());
        for &(lane, j) in &back {
            if j < 0 {
                out[lane].0 = 0;
            } else {
                let ju = j as usize;
                reps.push(Replay { lane, j: ju * chunk, j1: (ju + 1) * chunk, c: h(ju, 0, lane), b: f32::INFINITY,
                                   en: -1, st: -1, tp: -1 });
            }
        }
        replay_many(blk, bias, factor, scale, &mut reps);
        let mut next = Vec::new();
        for r in &reps {
            if r.tp >= 0 {
                out[r.lane].0 = r.tp;
            } else {
                next.push((r.lane, (r.j1 / chunk) as i64 - 2));
            }
        }
        back = next;
    }
    out.iter()
        .enumerate()
        .map(|(lane, &(st, en))| {
            if full[lane] {
                exact_window(blk, lane, bias, n_samples, factor, scale)
            } else {
                (st as usize, (en - st + 1) as usize)
            }
        })
        .collect()
}


/// The true SNR of a window inside the stream: the float64 sum in sample order over sqrt(width).
#[inline]
pub fn true_snr(blk: &Block, lane: usize, start: usize, width: usize) -> f64 {
    let mut total = 0.0f64;
    for i in start..start + width {
        total += blk.at(i, lane) as f64;
    }
    total / (width as f64).sqrt()
}

/// `kadane_bias_snr_interleaved_f32`: per stream, the best of the biases' windows by true SNR (the
/// first on a tie); the biases run two per pass over the block.
pub fn kadane_bank(blk: &Block, biases: &[f32], snr: &mut [f32], wout: &mut [i64], sout: &mut [i64]) {
    let (n, s, sp) = (blk.n, blk.s, blk.sp);
    let chunk = lazy_chunk(n, 0);
    let n_chunks = n.div_ceil(chunk);
    let mut top = vec![f64::NEG_INFINITY; s];
    snr[..s].fill(f32::NEG_INFINITY); // the reference's when no window scores above -inf (NaN or -inf)
    wout[..s].fill(1);
    sout[..s].fill(0);
    for k0 in (0..biases.len()).step_by(2) {
        let nk = (biases.len() - k0).min(2);
        let mut bias = [0.0f32; 3];
        bias[..nk].copy_from_slice(&biases[k0..k0 + nk]);
        let mut state = vec![0.0f32; 2 * nk * sp];
        for p in 0..nk {
            state[(2 * p + 1) * sp..(2 * p + 2) * sp].fill(F32_START);
        }
        let mut hist = vec![0.0f32; 2 * nk * n_chunks * sp];
        scan_bands(blk, nk, false, &bias, &mut state, &mut hist, chunk, 0, 1.0);
        for p in 0..nk {
            let at = last_rise(&hist, n_chunks, p, nk, sp, s);
            let wins = windows(blk, &hist, &at, p, nk, bias[p], chunk, n, 0, 1.0);
            for (lane, &(st, w)) in wins.iter().enumerate() {
                let v = true_snr(blk, lane, st, w);
                if v > top[lane] {
                    top[lane] = v;
                    snr[lane] = v as f32;
                    wout[lane] = w as i64;
                    sout[lane] = st as i64;
                }
            }
        }
    }
}

/// `kadane_bias_snr_decimate_interleaved_f32`: one bias on the stream and one on the stream
/// decimated by `factor` (sums of `factor` samples times 1/sqrt(factor)), in one read of the block;
/// the better re-scored window (the stream pass's on a tie).
pub fn kadane_decimate(blk: &Block, bias: f64, decimated_bias: f64, factor: i64, snr: &mut [f32], wout: &mut [i64],
                       sout: &mut [i64]) {
    let (n, s) = (blk.n, blk.s);
    let f = factor.max(1) as usize;
    let n_blocks = if factor >= 1 { n / factor as usize } else { 0 };
    let chunk = lazy_chunk(n, f);
    let n_chunks = n.div_ceil(chunk);
    let scale = (1.0 / (f as f64).sqrt()) as f32;
    let np = if n_blocks > 0 { 2 } else { 1 };
    let bias3 = [bias as f32, decimated_bias as f32, 0.0];
    let mut state = vec![0.0f32; 2 * np * blk.sp];
    for p in 0..np {
        state[(2 * p + 1) * blk.sp..(2 * p + 2) * blk.sp].fill(F32_START);
    }
    let mut hist = vec![0.0f32; 2 * np * n_chunks * blk.sp];
    scan_bands(blk, 1, np == 2, &bias3, &mut state, &mut hist, chunk, f, scale);
    let at = last_rise(&hist, n_chunks, 0, np, blk.sp, s);
    let wins = windows(blk, &hist, &at, 0, np, bias3[0], chunk, n, 0, 1.0);
    let dec_wins = if n_blocks > 0 {
        let at = last_rise(&hist, n_chunks, 1, np, blk.sp, s);
        windows(blk, &hist, &at, 1, np, bias3[1], chunk / f, n_blocks, f, scale)
    } else {
        Vec::new()
    };
    for lane in 0..s {
        let (st, w) = wins[lane];
        // (-inf, 1, 0) when no window scores above -inf (NaN or -inf), as the reference
        let (mut top, mut top_w, mut top_st) = (f64::NEG_INFINITY, 1, 0);
        let v = true_snr(blk, lane, st, w);
        if v > top {
            (top, top_w, top_st) = (v, w, st);
        }
        if n_blocks > 0 {
            let (st, w) = dec_wins[lane];
            let v = true_snr(blk, lane, st * f, w * f);
            if v > top {
                (top, top_w, top_st) = (v, w * f, st * f);
            }
        }
        snr[lane] = top as f32;
        wout[lane] = top_w as i64;
        sout[lane] = top_st as i64;
    }
}
