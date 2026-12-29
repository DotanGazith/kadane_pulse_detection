//! A stream-interleaved block: `n` rows of `s` streams, `x[t * sp + lane]` is sample `t` of stream
//! `lane` (`sp` the row stride, a multiple of 16; lanes `s .. sp` are padding).

use crate::simd::W;

pub struct Block<'a> {
    pub x: &'a [f32],
    pub n: usize,
    pub s: usize,
    pub sp: usize,
}

impl Block<'_> {
    #[inline(always)]
    pub fn at(&self, row: usize, lane: usize) -> f32 {
        debug_assert!(row < self.n && lane < self.sp);
        unsafe { *self.x.get_unchecked(row * self.sp + lane) }
    }

    /// The bands of the block: (first lane, vectors of 16 lanes), four vectors while they last.
    pub fn bands(&self) -> Vec<(usize, usize)> {
        let mut out = Vec::new();
        let mut col0 = 0;
        while col0 < self.sp {
            let g = ((self.sp - col0) / W).min(4);
            let g = if g >= 4 { 4 } else if g >= 2 { 2 } else { 1 };
            out.push((col0, g));
            col0 += g * W;
        }
        out
    }
}

/// Run `f` on the block at `x` (`n` rows of `s` streams). A stream count that is not a multiple of
/// 16 is padded with zero streams in a copy (the timed blocks need no copy).
///
/// # Safety
/// `x` must point to `n * s` readable floats.
pub unsafe fn with_block<R>(x: *const f32, n: usize, s: usize, f: impl FnOnce(&Block) -> R) -> R {
    let data = if n * s == 0 { &[][..] } else { unsafe { std::slice::from_raw_parts(x, n * s) } };
    if s % W == 0 {
        return f(&Block { x: data, n, s, sp: s });
    }
    let sp = s.next_multiple_of(W);
    let mut padded = vec![0.0f32; n * sp];
    for t in 0..n {
        padded[t * sp..t * sp + s].copy_from_slice(&data[t * s..(t + 1) * s]);
    }
    f(&Block { x: &padded, n, s, sp })
}
