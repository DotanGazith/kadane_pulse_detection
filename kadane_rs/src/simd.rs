//! A 16-lane float32 vector: one AVX-512 register where the build target has AVX-512, otherwise an
//! array the compiler maps onto the vector unit it has (two AVX2 or four NEON registers).
//!
//! `max(a, b)` is `a > b ? a : b` (the semantics of `vmaxps`), so a kernel written with these
//! operations makes exactly the float32 arithmetic of its scalar replay. `max_num` is `max` for a `b`
//! that is never NaN, one instruction on NEON where `max` takes two. `imax` compares the float
//! bits as signed integers: for floats that is the same maximum whenever one of the two is
//! non-negative (and +0 for max(x, 0) with x = -0), and on the EPYC 9654 it runs on the integer
//! pipes, beside the float additions (the float max shares their pipes and limits a Kadane step).

pub const W: usize = 16;

#[cfg(all(target_arch = "x86_64", target_feature = "avx512f"))]
mod imp {
    use super::W;

    /// Groups of `W` lanes that a hot loop keeping two vectors a group (a running sum and its maximum)
    /// sweeps at a time: a whole band (at most 4 groups), whose 8 vectors take 8 of the 32 registers.
    pub const SWEEP: usize = 4;
    use core::arch::x86_64::*;

    #[derive(Clone, Copy)]
    pub struct V(__m512);

    #[allow(unused_unsafe)]
    impl V {
        #[inline(always)]
        pub fn splat(x: f32) -> V {
            unsafe { V(_mm512_set1_ps(x)) }
        }
        /// # Safety
        /// `p .. p + 16` must be readable.
        #[inline(always)]
        pub unsafe fn load(p: *const f32) -> V {
            unsafe { V(_mm512_loadu_ps(p)) }
        }
        /// # Safety
        /// `p .. p + 16` must be writable.
        #[inline(always)]
        pub unsafe fn store(self, p: *mut f32) {
            unsafe { _mm512_storeu_ps(p, self.0) }
        }
        #[inline(always)]
        pub fn add(self, o: V) -> V {
            unsafe { V(_mm512_add_ps(self.0, o.0)) }
        }
        #[inline(always)]
        pub fn sub(self, o: V) -> V {
            unsafe { V(_mm512_sub_ps(self.0, o.0)) }
        }
        #[inline(always)]
        pub fn mul(self, o: V) -> V {
            unsafe { V(_mm512_mul_ps(self.0, o.0)) }
        }
        /// `self > o ? self : o` per lane.
        #[inline(always)]
        pub fn max(self, o: V) -> V {
            unsafe { V(_mm512_max_ps(self.0, o.0)) }
        }
        /// `max` for an `o` that is never NaN; here the same instruction.
        #[inline(always)]
        pub fn max_num(self, o: V) -> V {
            unsafe { V(_mm512_max_ps(self.0, o.0)) }
        }
        /// Whether some lane is NaN.
        #[inline(always)]
        pub fn any_nan(self) -> bool {
            unsafe { _mm512_cmp_ps_mask::<_CMP_UNORD_Q>(self.0, self.0) != 0 }
        }
        /// `o < self ? o : self` per lane (`vminps` with the operands swapped), Python's `min(self, o)`.
        #[inline(always)]
        pub fn min(self, o: V) -> V {
            unsafe { V(_mm512_min_ps(o.0, self.0)) }
        }
        /// The larger of the two as signed integers on the float bits (`vpmaxsd`, on the integer
        /// pipes): the float maximum whenever one of the two is a non-negative float.
        #[inline(always)]
        pub fn imax(self, o: V) -> V {
            unsafe { V(_mm512_castsi512_ps(_mm512_max_epi32(_mm512_castps_si512(self.0), _mm512_castps_si512(o.0)))) }
        }
        /// Bit `i` set where lane `i` of `self >= o`.
        #[inline(always)]
        pub fn ge_mask(self, o: V) -> u32 {
            unsafe { _mm512_cmp_ps_mask::<_CMP_GE_OQ>(self.0, o.0) as u32 }
        }
        /// Lane `i` of `o` where bit `i` of `mask` is set, else of `self`.
        #[inline(always)]
        pub fn blend(self, mask: u32, o: V) -> V {
            unsafe { V(_mm512_mask_blend_ps(mask as u16, self.0, o.0)) }
        }
        /// Bit `i` set where lane `i` of `self > o`.
        #[inline(always)]
        pub fn gt_mask(self, o: V) -> u32 {
            unsafe { _mm512_cmp_ps_mask::<_CMP_GT_OQ>(self.0, o.0) as u32 }
        }
        #[inline(always)]
        pub fn to_array(self) -> [f32; W] {
            let mut a = [0.0f32; W];
            unsafe { _mm512_storeu_ps(a.as_mut_ptr(), self.0) };
            a
        }
    }

    /// Hint the cache line at `p` into L2 (no fault on any address).
    #[inline(always)]
    pub fn prefetch(p: *const f32) {
        unsafe { _mm_prefetch::<_MM_HINT_T2>(p as *const i8) }
    }
}

#[cfg(target_arch = "aarch64")]
mod imp {
    use super::W;

    /// Groups of `W` lanes that a hot loop keeping two vectors a group (a running sum and its maximum)
    /// sweeps at a time: 2, whose 4 vectors take 16 of the 32 registers (4 groups' would take all 32 and spill).
    pub const SWEEP: usize = 2;
    use core::arch::aarch64::*;

    /// Four NEON registers. `max` and `min` compare and select, as `vmaxps` and `vminps` do on AVX-512:
    /// `vmaxq_f32` and `vminq_f32` would return a NaN where those return the other operand, so a NaN
    /// running sum would not be reset (a NaN ends a Kadane run).
    #[derive(Clone, Copy)]
    pub struct V([float32x4_t; 4]);

    #[allow(unused_unsafe)]
    impl V {
        #[inline(always)]
        fn map2(self, o: V, f: impl Fn(float32x4_t, float32x4_t) -> float32x4_t) -> V {
            V([f(self.0[0], o.0[0]), f(self.0[1], o.0[1]), f(self.0[2], o.0[2]), f(self.0[3], o.0[3])])
        }
        #[inline(always)]
        pub fn splat(x: f32) -> V {
            unsafe { V([vdupq_n_f32(x); 4]) }
        }
        /// # Safety
        /// `p .. p + 16` must be readable.
        #[inline(always)]
        pub unsafe fn load(p: *const f32) -> V {
            unsafe { V([vld1q_f32(p), vld1q_f32(p.add(4)), vld1q_f32(p.add(8)), vld1q_f32(p.add(12))]) }
        }
        /// # Safety
        /// `p .. p + 16` must be writable.
        #[inline(always)]
        pub unsafe fn store(self, p: *mut f32) {
            unsafe {
                vst1q_f32(p, self.0[0]);
                vst1q_f32(p.add(4), self.0[1]);
                vst1q_f32(p.add(8), self.0[2]);
                vst1q_f32(p.add(12), self.0[3]);
            }
        }
        #[inline(always)]
        pub fn add(self, o: V) -> V {
            self.map2(o, |a, b| unsafe { vaddq_f32(a, b) })
        }
        #[inline(always)]
        pub fn sub(self, o: V) -> V {
            self.map2(o, |a, b| unsafe { vsubq_f32(a, b) })
        }
        #[inline(always)]
        pub fn mul(self, o: V) -> V {
            self.map2(o, |a, b| unsafe { vmulq_f32(a, b) })
        }
        /// `self > o ? self : o` per lane.
        #[inline(always)]
        pub fn max(self, o: V) -> V {
            self.map2(o, |a, b| unsafe { vbslq_f32(vcgtq_f32(a, b), a, b) })
        }
        /// `max` for an `o` that is never NaN, in one instruction (`vmaxnmq_f32`): a NaN `self` gives `o`, as
        /// in `max` (an arithmetic result is never a signaling NaN, which would give NaN). The one difference:
        /// +0 for `self` = +0 and `o` = -0, where `max` gives -0, a zero no comparison tells apart.
        #[inline(always)]
        pub fn max_num(self, o: V) -> V {
            self.map2(o, |a, b| unsafe { vmaxnmq_f32(a, b) })
        }
        /// Whether some lane is NaN (`x == x` fails).
        #[inline(always)]
        pub fn any_nan(self) -> bool {
            let r = self.0;
            unsafe {
                let ok = vandq_u32(vandq_u32(vceqq_f32(r[0], r[0]), vceqq_f32(r[1], r[1])),
                                   vandq_u32(vceqq_f32(r[2], r[2]), vceqq_f32(r[3], r[3])));
                vminvq_u32(ok) == 0
            }
        }
        /// `o < self ? o : self` per lane, Python's `min(self, o)`.
        #[inline(always)]
        pub fn min(self, o: V) -> V {
            self.map2(o, |a, b| unsafe { vbslq_f32(vcltq_f32(b, a), b, a) })
        }
        #[inline(always)]
        pub fn imax(self, o: V) -> V {
            self.map2(o, |a, b| unsafe {
                vreinterpretq_f32_s32(vmaxq_s32(vreinterpretq_s32_f32(a), vreinterpretq_s32_f32(b)))
            })
        }
        #[inline(always)]
        pub fn ge_mask(self, o: V) -> u32 {
            let a = self.to_array();
            let b = o.to_array();
            let mut m = 0u32;
            for i in 0..W {
                m |= ((a[i] >= b[i]) as u32) << i;
            }
            m
        }
        #[inline(always)]
        pub fn gt_mask(self, o: V) -> u32 {
            let a = self.to_array();
            let b = o.to_array();
            let mut m = 0u32;
            for i in 0..W {
                m |= ((a[i] > b[i]) as u32) << i;
            }
            m
        }
        #[inline(always)]
        pub fn blend(self, mask: u32, o: V) -> V {
            let (a, b) = (self.to_array(), o.to_array());
            let mut out = [0.0f32; W];
            for i in 0..W {
                out[i] = if mask >> i & 1 == 1 { b[i] } else { a[i] };
            }
            unsafe { V::load(out.as_ptr()) }
        }
        #[inline(always)]
        pub fn to_array(self) -> [f32; W] {
            let mut a = [0.0f32; W];
            unsafe { self.store(a.as_mut_ptr()) };
            a
        }
    }

    #[inline(always)]
    pub fn prefetch(_p: *const f32) {}
}

#[cfg(not(any(all(target_arch = "x86_64", target_feature = "avx512f"), target_arch = "aarch64")))]
mod imp {
    use super::W;

    /// Groups of `W` lanes that a hot loop keeping two vectors a group sweeps at a time: a whole band.
    pub const SWEEP: usize = 4;

    #[derive(Clone, Copy)]
    #[repr(C, align(64))]
    pub struct V([f32; W]);

    impl V {
        #[inline(always)]
        pub fn splat(x: f32) -> V {
            V([x; W])
        }
        /// # Safety
        /// `p .. p + 16` must be readable.
        #[inline(always)]
        pub unsafe fn load(p: *const f32) -> V {
            unsafe { V(core::ptr::read_unaligned(p as *const [f32; W])) }
        }
        /// # Safety
        /// `p .. p + 16` must be writable.
        #[inline(always)]
        pub unsafe fn store(self, p: *mut f32) {
            unsafe { core::ptr::write_unaligned(p as *mut [f32; W], self.0) }
        }
        #[inline(always)]
        pub fn add(self, o: V) -> V {
            V(core::array::from_fn(|i| self.0[i] + o.0[i]))
        }
        #[inline(always)]
        pub fn sub(self, o: V) -> V {
            V(core::array::from_fn(|i| self.0[i] - o.0[i]))
        }
        #[inline(always)]
        pub fn mul(self, o: V) -> V {
            V(core::array::from_fn(|i| self.0[i] * o.0[i]))
        }
        #[inline(always)]
        pub fn max(self, o: V) -> V {
            V(core::array::from_fn(|i| if self.0[i] > o.0[i] { self.0[i] } else { o.0[i] }))
        }
        /// `max` for an `o` that is never NaN; here `max` itself.
        #[inline(always)]
        pub fn max_num(self, o: V) -> V {
            self.max(o)
        }
        #[inline(always)]
        pub fn any_nan(self) -> bool {
            self.0.iter().any(|x| x.is_nan())
        }
        /// `o < self ? o : self` per lane.
        #[inline(always)]
        pub fn min(self, o: V) -> V {
            V(core::array::from_fn(|i| if o.0[i] < self.0[i] { o.0[i] } else { self.0[i] }))
        }
        #[inline(always)]
        pub fn imax(self, o: V) -> V {
            V(core::array::from_fn(|i| {
                f32::from_bits((self.0[i].to_bits() as i32).max(o.0[i].to_bits() as i32) as u32)
            }))
        }
        #[inline(always)]
        pub fn ge_mask(self, o: V) -> u32 {
            let mut m = 0u32;
            for i in 0..W {
                m |= ((self.0[i] >= o.0[i]) as u32) << i;
            }
            m
        }
        #[inline(always)]
        pub fn gt_mask(self, o: V) -> u32 {
            let mut m = 0u32;
            for i in 0..W {
                m |= ((self.0[i] > o.0[i]) as u32) << i;
            }
            m
        }
        #[inline(always)]
        pub fn blend(self, mask: u32, o: V) -> V {
            let (a, b) = (self.to_array(), o.to_array());
            let mut out = [0.0f32; W];
            for i in 0..W {
                out[i] = if mask >> i & 1 == 1 { b[i] } else { a[i] };
            }
            unsafe { V::load(out.as_ptr()) }
        }
        #[inline(always)]
        pub fn to_array(self) -> [f32; W] {
            self.0
        }
    }

    #[inline(always)]
    pub fn prefetch(_p: *const f32) {}
}

pub use imp::{SWEEP, V, prefetch};
