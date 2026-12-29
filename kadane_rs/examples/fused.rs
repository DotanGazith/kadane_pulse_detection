//! The search kernels as the end stage (epilogue) of a producer kernel: what they add when the data
//! arrives in registers, row by row, instead of being read back from a stored block.
//!
//! The producer emits one row of 64 lanes (four AVX-512 registers) per time step: per-lane
//! xorshift32 noise, its four bytes summed (`vpdpbusd`) and rescaled to zero mean and unit variance
//! (Irwin-Hall n = 4 on bytes), followed by H extra dependent operations per register that feed the
//! emitted sample (emulating the arithmetic of dedispersion / an FFT):
//!   fma: y = u; H times y = y * 0.5 + u; x = y / (2 - 2^-H)      (FMA pipes)
//!   add: y = u; H times y = y +/- 1 (alternating);  x = y         (FADD pipes)
//! In STORE mode the producer also writes every row to an output block (a pipeline that keeps its
//! output); in NO-STORE mode the epilogue is the only consumer.
//!
//! Epilogues, fed the producer's row registers directly (no reload):
//!   none    the rows XOR-folded into one register (keeps the producer alive; the baseline)
//!   gate    `gate.rs` gate_scan<4, true> plus its replay and exact float64 rescan of flagged ends;
//!           in NO-STORE mode the rows also go to a 256-row ring (64 KB) the rescan reads
//!   gatehot the gate's hot loop and segment test only (no ring, no rescan)
//!   K1, K2  `kadane.rs` scan<4, NB, false>: the value-only hot loop with the chunk history stores;
//!           window recovery replays the stored block, so in NO-STORE mode it would need the block:
//!           only the hot loop is measured
//!   gatetile, K1tile, K2tile   the same hot loops deferred: the rows go to the ring (NO-STORE) or
//!           are the block rows just written (STORE), and every 64 rows the loop runs over them from L1
//!   p2row   power-of-two boxcar bank (1 .. 128), per row: prefix row to a 256-row ring, 8 maxima
//!           per register over P[t] - P[t - w] (32 accumulators: more than the register file)
//!   p2tile  the same, but the maxima are taken every 64 rows band by band from the ring with 8
//!           accumulators in registers (the tile scan of `boxcar.rs`)
//! and, on the block the STORE variants wrote (L3-resident), the library kernels standalone.
//!
//!     cargo run --release --example fused [-- N ...]       (N a multiple of 256; FUSED_REPS=r)

#[cfg(all(target_arch = "x86_64", target_feature = "avx512f"))]
#[allow(unused_unsafe, clippy::missing_safety_doc, clippy::too_many_arguments, clippy::needless_range_loop)]
mod imp {
    use core::arch::x86_64::*;
    use kadane_rs::block::Block;
    use kadane_rs::simd::{V, W};
    use kadane_rs::{boxcar, gate, kadane};
    use std::hint::black_box;
    use std::time::Instant;

    type Z = __m512;
    const G: usize = 4; // registers per row
    const S: usize = 64; // lanes per row
    const SEG: usize = 64; // rows per gate segment / boxcar tile
    const RING: usize = 256; // rows in a ring
    const MAXW: usize = 128;
    const P2: [usize; 8] = [1, 2, 4, 8, 16, 32, 64, 128];
    const T_SNR: f64 = 8.0;
    const K1: [f32; 1] = [0.7894656];
    const K2: [f32; 2] = [1.9264452, 0.6882237];
    const SEED: u64 = 20261020;
    const LOWEST: f32 = -f32::MAX;

    #[inline(always)]
    fn splat(v: f32) -> Z {
        unsafe { _mm512_set1_ps(v) }
    }
    #[inline(always)]
    fn add(a: Z, b: Z) -> Z {
        unsafe { _mm512_add_ps(a, b) }
    }
    #[inline(always)]
    fn sub(a: Z, b: Z) -> Z {
        unsafe { _mm512_sub_ps(a, b) }
    }
    /// `vpmaxsd` on the float bits, as `V::imax`.
    #[inline(always)]
    fn imax(a: Z, b: Z) -> Z {
        unsafe { _mm512_castsi512_ps(_mm512_max_epi32(_mm512_castps_si512(a), _mm512_castps_si512(b))) }
    }
    #[inline(always)]
    fn ge(a: Z, b: Z) -> u32 {
        unsafe { _mm512_cmp_ps_mask::<_CMP_GE_OQ>(a, b) as u32 }
    }
    #[inline(always)]
    unsafe fn ld(p: *const f32) -> Z {
        unsafe { _mm512_load_ps(p) }
    }
    #[inline(always)]
    unsafe fn st(p: *mut f32, v: Z) {
        unsafe { _mm512_store_ps(p, v) }
    }
    fn arr(v: Z) -> [f32; 16] {
        unsafe { core::mem::transmute::<Z, [f32; 16]>(v) }
    }

    // ------------------------------------------------------------------------------------ producer

    #[derive(Clone, Copy)]
    struct Prod {
        s: [__m512i; G],
    }

    impl Prod {
        fn new(seed: u64) -> Prod {
            let mut z = seed;
            let mut lanes = [0u32; S];
            for l in lanes.iter_mut() {
                z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
                let mut v = z;
                v = (v ^ (v >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                v = (v ^ (v >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
                v ^= v >> 31;
                *l = (v as u32) | 1;
            }
            Prod {
                s: core::array::from_fn(|g| {
                    let a: [u32; 16] = core::array::from_fn(|i| lanes[16 * g + i]);
                    unsafe { core::mem::transmute::<[u32; 16], __m512i>(a) }
                }),
            }
        }

        /// The sum of the four bytes of every 32-bit lane (0 .. 1020).
        #[inline(always)]
        fn bytesum(s: __m512i) -> __m512i {
            #[cfg(target_feature = "avx512vnni")]
            unsafe {
                _mm512_dpbusd_epi32(_mm512_setzero_si512(), s, _mm512_set1_epi8(1))
            }
            #[cfg(not(target_feature = "avx512vnni"))]
            unsafe {
                let m = _mm512_set1_epi32(0xFF);
                let a = _mm512_add_epi32(_mm512_and_si512(s, m), _mm512_and_si512(_mm512_srli_epi32::<8>(s), m));
                let b = _mm512_add_epi32(_mm512_and_si512(_mm512_srli_epi32::<16>(s), m), _mm512_srli_epi32::<24>(s));
                _mm512_add_epi32(a, b)
            }
        }

        #[inline(always)]
        fn row<const H: usize, const ADD: bool>(&mut self) -> [Z; G] {
            // four uniform bytes: mean 510, variance 4 (256^2 - 1) / 12 = 21845
            let inv = splat((1.0 / 21845f64.sqrt()) as f32);
            let off = splat((-510.0 / 21845f64.sqrt()) as f32);
            let half = splat(0.5);
            let one = splat(1.0);
            let mone = splat(-1.0);
            let scale = splat((1.0 / (2.0 - 0.5f64.powi(H as i32))) as f32);
            core::array::from_fn(|g| unsafe {
                let mut s = self.s[g];
                s = _mm512_xor_si512(s, _mm512_slli_epi32::<13>(s));
                s = _mm512_xor_si512(s, _mm512_srli_epi32::<17>(s));
                s = _mm512_xor_si512(s, _mm512_slli_epi32::<5>(s));
                self.s[g] = s;
                let u = _mm512_fmadd_ps(_mm512_cvtepi32_ps(Self::bytesum(s)), inv, off);
                let mut y = u;
                if ADD {
                    for k in 0..H {
                        y = add(y, if k % 2 == 0 { one } else { mone });
                    }
                    y
                } else if H > 0 {
                    for _ in 0..H {
                        y = _mm512_fmadd_ps(y, half, u);
                    }
                    _mm512_mul_ps(y, scale)
                } else {
                    y
                }
            })
        }
    }

    trait Epi: Copy {
        fn row(&mut self, t: usize, x: &[Z; G]);
        fn seg_end(&mut self, seg: usize);
    }

    /// The producer for `n` rows (a multiple of 64), each row stored to `out` when STORE and handed
    /// to the epilogue.
    #[inline(never)]
    fn run<const H: usize, const ADD: bool, const STORE: bool, E: Epi>(n: usize, out: *mut f32, mut e: E) -> E {
        let mut p = Prod::new(SEED);
        for seg in 0..n / SEG {
            for r in 0..SEG {
                let t = seg * SEG + r;
                let x = p.row::<H, ADD>();
                if STORE {
                    for g in 0..G {
                        unsafe { st(out.add(t * S + 16 * g), x[g]) };
                    }
                }
                e.row(t, &x);
            }
            e.seg_end(seg);
        }
        e
    }

    // ----------------------------------------------------------------------------------- epilogues

    #[derive(Clone, Copy)]
    struct NoneE {
        acc: __m512i,
    }
    impl Epi for NoneE {
        #[inline(always)]
        fn row(&mut self, _t: usize, x: &[Z; G]) {
            for g in 0..G {
                self.acc = unsafe { _mm512_xor_si512(self.acc, _mm512_castps_si512(x[g])) };
            }
        }
        #[inline(always)]
        fn seg_end(&mut self, _seg: usize) {}
    }
    impl NoneE {
        fn new() -> NoneE {
            NoneE { acc: unsafe { _mm512_setzero_si512() } }
        }
        fn check(&self) -> f64 {
            let a: [u32; 16] = unsafe { core::mem::transmute::<__m512i, [u32; 16]>(self.acc) };
            a.iter().fold(0u32, |x, &y| x ^ y) as f64
        }
    }

    #[derive(Clone, Copy)]
    struct GateStats {
        nends: u64,
        above: u64,
        best: [f64; S],
        inv_sqrt: [f64; MAXW + 1], // 1 / sqrt(w), as gate.rs
    }
    impl GateStats {
        fn new() -> GateStats {
            GateStats { nends: 0, above: 0, best: [f64::MIN; S],
                        inv_sqrt: core::array::from_fn(|w| 1.0 / (w as f64).sqrt()) }
        }
    }

    /// FULL: replay + exact rescan of flagged segments; RINGW: keep the rows in a ring (`src`) for it,
    /// else `src` is the stored block.
    #[derive(Clone, Copy)]
    struct GateE<const FULL: bool, const RINGW: bool> {
        c: [Z; G],
        c0: [Z; G],
        m: [Z; G],
        bv: Z,
        cv: Z,
        bias: f32,
        cut: f32,
        src: *mut f32,
        stats: *mut GateStats,
        nseg: u64,
    }
    impl<const FULL: bool, const RINGW: bool> GateE<FULL, RINGW> {
        fn new(bias: f32, cut: f32, src: *mut f32, stats: *mut GateStats) -> Self {
            GateE { c: [splat(0.0); G], c0: [splat(0.0); G], m: [splat(LOWEST); G], bv: splat(bias), cv: splat(cut),
                    bias, cut, src, stats, nseg: 0 }
        }
        fn check(&self) -> f64 {
            let st = unsafe { &*self.stats };
            self.nseg as f64 + st.nends as f64 * 1e-3
        }
    }
    impl<const FULL: bool, const RINGW: bool> Epi for GateE<FULL, RINGW> {
        #[inline(always)]
        fn row(&mut self, t: usize, x: &[Z; G]) {
            let zero = splat(0.0);
            for g in 0..G {
                self.c[g] = add(self.c[g], sub(x[g], self.bv));
                self.m[g] = imax(self.c[g], self.m[g]);
                self.c[g] = imax(self.c[g], zero);
                if RINGW {
                    unsafe { st(self.src.add((t & (RING - 1)) * S + 16 * g), x[g]) };
                }
            }
        }
        #[inline(always)]
        fn seg_end(&mut self, seg: usize) {
            let masks: [u32; G] = core::array::from_fn(|g| ge(self.m[g], self.cv));
            if masks.iter().fold(0, |a, &m| a | m) != 0 {
                self.nseg += masks.iter().map(|m| m.count_ones() as u64).sum::<u64>();
                if FULL {
                    rescan(self.stats, self.src, RINGW, seg, masks, self.c0, self.bias, self.cut);
                }
            }
            self.c0 = self.c;
            self.m = [splat(LOWEST); G];
        }
    }

    /// `gate.rs`: replay a flagged segment per flagged lane and score widths 1 .. 128 exactly
    /// (float64, from the end backwards) at every end whose running sum reaches the cut.
    #[cold]
    #[inline(never)]
    fn rescan(stats: *mut GateStats, src: *const f32, ring: bool, seg: usize, masks: [u32; G], c0: [Z; G], bias: f32,
              cut: f32) {
        let stats = unsafe { &mut *stats };
        let at = |i: usize, lane: usize| unsafe { *src.add((if ring { i & (RING - 1) } else { i }) * S + lane) };
        for g in 0..G {
            let start = arr(c0[g]);
            let mut mask = masks[g];
            while mask != 0 {
                let i0 = mask.trailing_zeros() as usize;
                mask &= mask - 1;
                let lane = 16 * g + i0;
                let mut c = start[i0];
                for i in seg * SEG..(seg + 1) * SEG {
                    c += at(i, lane) - bias;
                    if c >= cut {
                        stats.nends += 1;
                        let (mut total, mut best) = (0.0f64, f64::MIN);
                        for w in 1..=MAXW.min(i + 1) {
                            total += at(i + 1 - w, lane) as f64;
                            let v = total * stats.inv_sqrt[w];
                            if v > best {
                                best = v;
                            }
                        }
                        if best > stats.best[lane] {
                            stats.best[lane] = best;
                        }
                        if best >= T_SNR {
                            stats.above += 1;
                        }
                    }
                    if c < 0.0 {
                        c = 0.0;
                    }
                }
            }
        }
    }

    /// `kadane.rs` scan<4, NB, false>: c at the start of every chunk and b at its end to `hist`
    /// (row 2 NB j + 2p for c, + 1 for b).
    #[derive(Clone, Copy)]
    struct KE<const NB: usize> {
        c: [[Z; G]; NB],
        b: [[Z; G]; NB],
        bv: [Z; NB],
        hist: *mut f32,
        csegs: usize,
    }
    impl<const NB: usize> KE<NB> {
        fn new(biases: &[f32; NB], hist: *mut f32, chunk: usize) -> Self {
            let e = KE { c: [[splat(0.0); G]; NB], b: [[splat(kadane::F32_START); G]; NB],
                         bv: core::array::from_fn(|p| splat(biases[p])), hist, csegs: chunk / SEG };
            for p in 0..NB {
                for g in 0..G {
                    unsafe { st(hist.add(2 * p * S + 16 * g), e.c[p][g]) };
                }
            }
            e
        }
        fn check(&self) -> f64 {
            self.b.iter().flatten().map(|v| arr(*v).iter().map(|&x| x as f64).sum::<f64>()).sum()
        }
    }
    impl<const NB: usize> Epi for KE<NB> {
        #[inline(always)]
        fn row(&mut self, _t: usize, x: &[Z; G]) {
            let zero = splat(0.0);
            for p in 0..NB {
                for g in 0..G {
                    let v = sub(x[g], self.bv[p]);
                    self.c[p][g] = add(self.c[p][g], v);
                    self.b[p][g] = imax(self.c[p][g], self.b[p][g]);
                    self.c[p][g] = imax(self.c[p][g], zero);
                }
            }
        }
        #[inline(always)]
        fn seg_end(&mut self, seg: usize) {
            if (seg + 1) % self.csegs == 0 {
                let ci = seg / self.csegs;
                for p in 0..NB {
                    for g in 0..G {
                        unsafe {
                            st(self.hist.add(((ci * 2 * NB) + 2 * p + 1) * S + 16 * g), self.b[p][g]);
                            st(self.hist.add((((ci + 1) * 2 * NB) + 2 * p) * S + 16 * g), self.c[p][g]);
                        }
                    }
                }
            }
        }
    }

    /// The gate deferred: rows go to the ring (RINGW) or are already in the stored block, and every
    /// 64 rows the hot loop runs over them from L1 (the producer's dependency chains and the Kadane
    /// recurrence no longer share the instruction window).
    #[derive(Clone, Copy)]
    struct GateTileE<const FULL: bool, const RINGW: bool> {
        c: [Z; G],
        bv: Z,
        cv: Z,
        bias: f32,
        cut: f32,
        src: *mut f32,
        stats: *mut GateStats,
        nseg: u64,
    }
    impl<const FULL: bool, const RINGW: bool> GateTileE<FULL, RINGW> {
        fn new(bias: f32, cut: f32, src: *mut f32, stats: *mut GateStats) -> Self {
            GateTileE { c: [splat(0.0); G], bv: splat(bias), cv: splat(cut), bias, cut, src, stats, nseg: 0 }
        }
        fn check(&self) -> f64 {
            let st = unsafe { &*self.stats };
            self.nseg as f64 + st.nends as f64 * 1e-3
        }
    }
    impl<const FULL: bool, const RINGW: bool> Epi for GateTileE<FULL, RINGW> {
        #[inline(always)]
        fn row(&mut self, t: usize, x: &[Z; G]) {
            if RINGW {
                for g in 0..G {
                    unsafe { st(self.src.add((t & (RING - 1)) * S + 16 * g), x[g]) };
                }
            }
        }
        #[inline(always)]
        fn seg_end(&mut self, seg: usize) {
            let zero = splat(0.0);
            let c0 = self.c;
            let mut m = [splat(LOWEST); G];
            for r in 0..SEG {
                let t = seg * SEG + r;
                let row = unsafe { self.src.add((if RINGW { t & (RING - 1) } else { t }) * S) };
                for g in 0..G {
                    let x = unsafe { ld(row.add(16 * g)) };
                    self.c[g] = add(self.c[g], sub(x, self.bv));
                    m[g] = imax(self.c[g], m[g]);
                    self.c[g] = imax(self.c[g], zero);
                }
            }
            let masks: [u32; G] = core::array::from_fn(|g| ge(m[g], self.cv));
            if masks.iter().fold(0, |a, &m| a | m) != 0 {
                self.nseg += masks.iter().map(|m| m.count_ones() as u64).sum::<u64>();
                if FULL {
                    rescan(self.stats, self.src, RINGW, seg, masks, c0, self.bias, self.cut);
                }
            }
        }
    }

    /// The Kadane bank deferred the same way (hot loop and chunk history as [`KE`]).
    #[derive(Clone, Copy)]
    struct KTileE<const NB: usize, const RINGW: bool> {
        k: KE<NB>,
        src: *mut f32,
    }
    impl<const NB: usize, const RINGW: bool> Epi for KTileE<NB, RINGW> {
        #[inline(always)]
        fn row(&mut self, t: usize, x: &[Z; G]) {
            if RINGW {
                for g in 0..G {
                    unsafe { st(self.src.add((t & (RING - 1)) * S + 16 * g), x[g]) };
                }
            }
        }
        #[inline(always)]
        fn seg_end(&mut self, seg: usize) {
            for r in 0..SEG {
                let t = seg * SEG + r;
                let row = unsafe { self.src.add((if RINGW { t & (RING - 1) } else { t }) * S) };
                let x: [Z; G] = core::array::from_fn(|g| unsafe { ld(row.add(16 * g)) });
                self.k.row(t, &x);
            }
            self.k.seg_end(seg);
        }
    }

    /// Prefix rows P[k] at ring row k & 255; P[0] = 0, unwritten rows +MAX (so P - MAX never wins).
    fn init_ring_prefix(ring: *mut f32) {
        unsafe {
            for r in 0..RING {
                for g in 0..G {
                    st(ring.add(r * S + 16 * g), splat(if r == 0 { 0.0 } else { f32::MAX }));
                }
            }
        }
    }

    #[derive(Clone, Copy)]
    struct P2Row {
        p: [Z; G],
        acc: [[Z; G]; 8],
        ring: *mut f32,
    }
    impl P2Row {
        fn new(ring: *mut f32) -> Self {
            init_ring_prefix(ring);
            P2Row { p: [splat(0.0); G], acc: [[splat(LOWEST); G]; 8], ring }
        }
        fn maxima(&self) -> [[f32; S]; 8] {
            core::array::from_fn(|j| core::array::from_fn(|l| arr(self.acc[j][l / 16])[l % 16]))
        }
    }
    impl Epi for P2Row {
        #[inline(always)]
        fn row(&mut self, t: usize, x: &[Z; G]) {
            for g in 0..G {
                unsafe {
                    self.p[g] = add(self.p[g], x[g]);
                    st(self.ring.add(((t + 1) & (RING - 1)) * S + 16 * g), self.p[g]);
                    for j in 0..8 {
                        let q = ld(self.ring.add(((t + 1 + RING - P2[j]) & (RING - 1)) * S + 16 * g));
                        self.acc[j][g] = imax(sub(self.p[g], q), self.acc[j][g]);
                    }
                }
            }
        }
        #[inline(always)]
        fn seg_end(&mut self, _seg: usize) {}
    }

    #[derive(Clone, Copy)]
    struct P2Tile {
        p: [Z; G],
        ring: *mut f32,
        acc: *mut f32, // 8 x 64 maxima, (width j, register g) at (j G + g) 16
    }
    impl P2Tile {
        fn new(ring: *mut f32, acc: *mut f32) -> Self {
            init_ring_prefix(ring);
            for k in 0..8 * G {
                unsafe { st(acc.add(16 * k), splat(LOWEST)) };
            }
            P2Tile { p: [splat(0.0); G], ring, acc }
        }
    }
    impl Epi for P2Tile {
        #[inline(always)]
        fn row(&mut self, t: usize, x: &[Z; G]) {
            for g in 0..G {
                self.p[g] = add(self.p[g], x[g]);
                unsafe { st(self.ring.add(((t + 1) & (RING - 1)) * S + 16 * g), self.p[g]) };
            }
        }
        #[inline(always)]
        fn seg_end(&mut self, seg: usize) {
            let e0 = seg * SEG + 1; // prefix rows (ends) e0 .. e0 + 63
            for g in 0..G {
                unsafe {
                    let mut a: [Z; 8] = core::array::from_fn(|j| ld(self.acc.add((j * G + g) * 16)));
                    for e in e0..e0 + SEG {
                        let pe = ld(self.ring.add((e & (RING - 1)) * S + 16 * g));
                        for j in 0..8 {
                            let q = ld(self.ring.add(((e + RING - P2[j]) & (RING - 1)) * S + 16 * g));
                            a[j] = imax(sub(pe, q), a[j]);
                        }
                    }
                    for j in 0..8 {
                        st(self.acc.add((j * G + g) * 16), a[j]);
                    }
                }
            }
        }
    }

    // ------------------------------------------------------------------------------------- harness

    #[derive(Clone, Copy)]
    struct Bufs {
        n: usize,
        chunk: usize,
        out: *mut f32,
        ring: *mut f32,
        hist: *mut f32,
        acc: *mut f32,
        stats: *mut GateStats,
        gbias: f32,
        gcut: f32,
    }

    struct Variant {
        prod: String,
        store: bool,
        epi: &'static str,
        f: Box<dyn FnMut() -> f64>,
    }

    fn push_config<const H: usize, const ADD: bool, const STORE: bool>(b: Bufs, prod: &str, v: &mut Vec<Variant>) {
        let n = b.n;
        let mut push = |epi: &'static str, f: Box<dyn FnMut() -> f64>| {
            v.push(Variant { prod: prod.to_string(), store: STORE, epi, f })
        };
        push("none", Box::new(move || run::<H, ADD, STORE, _>(n, b.out, NoneE::new()).check()));
        push("gate", Box::new(move || {
            unsafe {
                (*b.stats).nends = 0;
                (*b.stats).above = 0;
                (*b.stats).best = [f64::MIN; S];
            }
            if STORE {
                run::<H, ADD, STORE, _>(n, b.out, GateE::<true, false>::new(b.gbias, b.gcut, b.out, b.stats)).check()
            } else {
                run::<H, ADD, STORE, _>(n, b.out, GateE::<true, true>::new(b.gbias, b.gcut, b.ring, b.stats)).check()
            }
        }));
        push("gatehot", Box::new(move || {
            run::<H, ADD, STORE, _>(n, b.out, GateE::<false, false>::new(b.gbias, b.gcut, b.out, b.stats)).check()
        }));
        push("K1", Box::new(move || run::<H, ADD, STORE, _>(n, b.out, KE::<1>::new(&K1, b.hist, b.chunk)).check()));
        push("K2", Box::new(move || run::<H, ADD, STORE, _>(n, b.out, KE::<2>::new(&K2, b.hist, b.chunk)).check()));
        push("gatetile", Box::new(move || {
            unsafe {
                (*b.stats).nends = 0;
                (*b.stats).above = 0;
                (*b.stats).best = [f64::MIN; S];
            }
            if STORE {
                run::<H, ADD, STORE, _>(n, b.out, GateTileE::<true, false>::new(b.gbias, b.gcut, b.out, b.stats)).check()
            } else {
                run::<H, ADD, STORE, _>(n, b.out, GateTileE::<true, true>::new(b.gbias, b.gcut, b.ring, b.stats)).check()
            }
        }));
        push("K1tile", Box::new(move || {
            let k = KE::<1>::new(&K1, b.hist, b.chunk);
            if STORE {
                run::<H, ADD, STORE, _>(n, b.out, KTileE::<1, false> { k, src: b.out }).k.check()
            } else {
                run::<H, ADD, STORE, _>(n, b.out, KTileE::<1, true> { k, src: b.ring }).k.check()
            }
        }));
        push("K2tile", Box::new(move || {
            let k = KE::<2>::new(&K2, b.hist, b.chunk);
            if STORE {
                run::<H, ADD, STORE, _>(n, b.out, KTileE::<2, false> { k, src: b.out }).k.check()
            } else {
                run::<H, ADD, STORE, _>(n, b.out, KTileE::<2, true> { k, src: b.ring }).k.check()
            }
        }));
        push("p2row", Box::new(move || {
            let e = run::<H, ADD, STORE, _>(n, b.out, P2Row::new(b.ring));
            e.maxima().iter().flatten().map(|&x| x as f64).sum()
        }));
        push("p2tile", Box::new(move || {
            run::<H, ADD, STORE, _>(n, b.out, P2Tile::new(b.ring, b.acc));
            (0..8 * S).map(|i| unsafe { *b.acc.add(i) } as f64).sum()
        }));
    }

    /// Fused results against scalar references on the block the STORE run wrote, and against the
    /// library kernels on that block.
    fn verify<const H: usize, const ADD: bool>(b: Bufs, prod: &str) {
        let n = b.n;
        // gate, STORE (rescan reads the block)
        unsafe { *b.stats = GateStats::new() };
        let gs = run::<H, ADD, true, _>(n, b.out, GateE::<true, false>::new(b.gbias, b.gcut, b.out, b.stats));
        let st_store = unsafe { *b.stats };
        let x: &[f32] = unsafe { std::slice::from_raw_parts(b.out, n * S) };
        let blk = Block { x, n, s: S, sp: S };
        // data moments
        let (mut m1, mut m2) = (0.0f64, 0.0f64);
        for &v in x {
            m1 += v as f64;
            m2 += (v as f64) * (v as f64);
        }
        let mean = m1 / x.len() as f64;
        let sd = (m2 / x.len() as f64 - mean * mean).sqrt();
        // scalar gate reference
        let (mut rseg, mut rends) = (0u64, 0u64);
        for lane in 0..S {
            let mut c = 0.0f32;
            for seg in 0..n / SEG {
                let mut hit = false;
                for i in seg * SEG..(seg + 1) * SEG {
                    c += blk.at(i, lane) - b.gbias;
                    if c >= b.gcut {
                        hit = true;
                        rends += 1;
                    }
                    if c < 0.0 {
                        c = 0.0;
                    }
                }
                rseg += hit as u64;
            }
        }
        // library gate on the block
        let (mut o0, mut o1, mut o2, mut o3) = (vec![0f32; S], vec![0i64; S], vec![0i64; S], vec![0i64; S]);
        gate::kadane_gate(&blk, b.gbias, T_SNR, MAXW, &mut o0, &mut o1, &mut o2, &mut o3);
        let lib_ends: i64 = o3.iter().sum();
        let lib_best_ok = (0..S).all(|l| {
            if o1[l] == 0 { st_store.best[l] == f64::MIN } else { st_store.best[l] as f32 == o0[l] }
        });
        // gate, NO-STORE (ring) and hot loop only
        unsafe { *b.stats = GateStats::new() };
        let gr = run::<H, ADD, false, _>(n, b.out, GateE::<true, true>::new(b.gbias, b.gcut, b.ring, b.stats));
        let st_ring = unsafe { *b.stats };
        let gh = run::<H, ADD, false, _>(n, b.out, GateE::<false, false>::new(b.gbias, b.gcut, b.out, b.stats));
        let ring_ok = gr.nseg == gs.nseg && st_ring.nends == st_store.nends
            && (0..S).all(|l| st_ring.best[l] == st_store.best[l]);
        unsafe { *b.stats = GateStats::new() };
        let gt = run::<H, ADD, false, _>(n, b.out, GateTileE::<true, true>::new(b.gbias, b.gcut, b.ring, b.stats));
        let st_tile = unsafe { *b.stats };
        unsafe { *b.stats = GateStats::new() };
        let gts = run::<H, ADD, true, _>(n, b.out, GateTileE::<true, false>::new(b.gbias, b.gcut, b.out, b.stats));
        let st_tiles = unsafe { *b.stats };
        let tile_ok = gt.nseg == gs.nseg && gts.nseg == gs.nseg && st_tile.nends == st_store.nends
            && st_tiles.nends == st_store.nends
            && (0..S).all(|l| st_tile.best[l] == st_store.best[l] && st_tiles.best[l] == st_store.best[l]);
        let gate_ok = gs.nseg == rseg && gh.nseg == rseg && st_store.nends == rends && rends as i64 == lib_ends
            && lib_best_ok && ring_ok && tile_ok;
        // Kadane: final best per lane against the scalar recurrence; history equal across store modes
        let mut k_ok = true;
        let hist_len = (n / b.chunk + 1) * 4 * S;
        for nb in [1usize, 2] {
            let (bs, kh): (Vec<[Z; G]>, Vec<f32>) = if nb == 1 {
                let e = run::<H, ADD, true, _>(n, b.out, KE::<1>::new(&K1, b.hist, b.chunk));
                (e.b.to_vec(), unsafe { std::slice::from_raw_parts(b.hist, hist_len) }.to_vec())
            } else {
                let e = run::<H, ADD, true, _>(n, b.out, KE::<2>::new(&K2, b.hist, b.chunk));
                (e.b.to_vec(), unsafe { std::slice::from_raw_parts(b.hist, hist_len) }.to_vec())
            };
            let kh2: Vec<f32> = if nb == 1 {
                run::<H, ADD, false, _>(n, b.out, KE::<1>::new(&K1, b.hist, b.chunk));
                unsafe { std::slice::from_raw_parts(b.hist, hist_len) }.to_vec()
            } else {
                run::<H, ADD, false, _>(n, b.out, KE::<2>::new(&K2, b.hist, b.chunk));
                unsafe { std::slice::from_raw_parts(b.hist, hist_len) }.to_vec()
            };
            k_ok &= kh.iter().zip(&kh2).all(|(a, c)| a.to_bits() == c.to_bits());
            for store in [false, true] {
                let src = if store { b.out } else { b.ring };
                let bt: Vec<[Z; G]> = match (nb, store) {
                    (1, false) => run::<H, ADD, false, _>(n, b.out, KTileE::<1, true> { k: KE::<1>::new(&K1, b.hist, b.chunk), src }).k.b.to_vec(),
                    (1, true) => run::<H, ADD, true, _>(n, b.out, KTileE::<1, false> { k: KE::<1>::new(&K1, b.hist, b.chunk), src }).k.b.to_vec(),
                    (_, false) => run::<H, ADD, false, _>(n, b.out, KTileE::<2, true> { k: KE::<2>::new(&K2, b.hist, b.chunk), src }).k.b.to_vec(),
                    (_, true) => run::<H, ADD, true, _>(n, b.out, KTileE::<2, false> { k: KE::<2>::new(&K2, b.hist, b.chunk), src }).k.b.to_vec(),
                };
                let kt = unsafe { std::slice::from_raw_parts(b.hist, hist_len) };
                k_ok &= kh.iter().zip(kt).all(|(a, c)| a.to_bits() == c.to_bits());
                k_ok &= (0..nb).all(|p| (0..S).all(|l| arr(bt[p][l / 16])[l % 16].to_bits() == arr(bs[p][l / 16])[l % 16].to_bits()));
            }
            let biases: &[f32] = if nb == 1 { &K1 } else { &K2 };
            for (p, &bias) in biases.iter().enumerate() {
                for lane in 0..S {
                    let (mut c, mut best) = (0.0f32, kadane::F32_START);
                    for i in 0..n {
                        c += blk.at(i, lane) - bias;
                        if c > best {
                            best = c;
                        }
                        if c < 0.0 {
                            c = 0.0;
                        }
                    }
                    let fused = arr(bs[p][lane / 16])[lane % 16];
                    k_ok &= best > 0.0 && fused.to_bits() == best.to_bits();
                }
            }
        }
        // the library K1 runs on the block (its windows need the stored block)
        kadane::kadane_bank(&blk, &K1, &mut o0, &mut o1, &mut o2);
        let lib_k1_snr_max = o0.iter().cloned().fold(f32::MIN, f32::max);
        // power-of-two bank: maxima of P[s + w] - P[s] per lane and width (positive: bitwise)
        let pr = run::<H, ADD, false, _>(n, b.out, P2Row::new(b.ring)).maxima();
        run::<H, ADD, false, _>(n, b.out, P2Tile::new(b.ring, b.acc));
        let mut p_ok = true;
        let mut prefix = vec![0.0f32; n + 1];
        for lane in 0..S {
            for i in 0..n {
                prefix[i + 1] = prefix[i] + blk.at(i, lane);
            }
            for (j, &w) in P2.iter().enumerate() {
                let mut best = LOWEST;
                for s0 in 0..=n - w {
                    let v = prefix[s0 + w] - prefix[s0];
                    if v > best {
                        best = v;
                    }
                }
                let tile = unsafe { *b.acc.add((j * G + lane / 16) * 16 + lane % 16) };
                p_ok &= best > 0.0 && pr[j][lane].to_bits() == best.to_bits() && tile.to_bits() == best.to_bits();
            }
        }
        let p2: Vec<i64> = P2.iter().map(|&w| w as i64).collect();
        boxcar::prefix_bank(&blk, &p2, &mut o0, &mut o1, &mut o2);
        let lib_p2_snr_max = o0.iter().cloned().fold(f32::MIN, f32::max);
        let best_flagged = st_store.best.iter().cloned().fold(f64::MIN, f64::max);
        println!(
            "check {prod:9}  mean {mean:+.4} sd {sd:.4} | gate: flagged segs {} (scalar {rseg}), flagged ends {} \
             (scalar {rends}, lib {lib_ends}) = {:.2e}/sample, ends >= T {}, best flagged-end SNR {best_flagged:.2} | \
             ring==store {} | gate {} K {} p2 {} | lib K1 max snr {lib_k1_snr_max:.2}, lib p2 max snr {lib_p2_snr_max:.2}",
            gs.nseg,
            st_store.nends,
            st_store.nends as f64 / (n * S) as f64,
            st_store.above,
            if ring_ok { "ok" } else { "MISMATCH" },
            if gate_ok { "ok" } else { "MISMATCH" },
            if k_ok { "ok" } else { "MISMATCH" },
            if p_ok { "ok" } else { "MISMATCH" },
        );
    }

    fn read(blk: &Block) -> f32 {
        let mut acc = [V::splat(0.0); 4];
        for t in 0..blk.n {
            for g in 0..4 {
                acc[g] = acc[g].add(unsafe { V::load(blk.x.as_ptr().add(t * blk.sp + W * g)) });
            }
        }
        acc.iter().map(|v| v.to_array().iter().sum::<f32>()).sum()
    }

    pub fn main() {
        let args: Vec<usize> = std::env::args().skip(1).filter_map(|a| a.parse().ok()).collect();
        let ns = if args.is_empty() { vec![16384, 98304] } else { args };
        let reps_env: Option<usize> = std::env::var("FUSED_REPS").ok().and_then(|v| v.parse().ok());
        println!("vnni {}  (cfg target_feature avx512vnni)", cfg!(target_feature = "avx512vnni"));
        for &n in &ns {
            assert!(n % 1024 == 0, "N must be a multiple of 1024");
            let chunk = kadane::lazy_chunk(n, 0);
            let zv = || unsafe { _mm512_setzero_ps() };
            let mut out_v = vec![zv(); n * G];
            let mut ring_v = vec![zv(); RING * G];
            let mut hist_v = vec![zv(); (n / chunk + 1) * 4 * G];
            let mut acc_v = vec![zv(); 8 * G];
            let mut stats = Box::new(GateStats::new());
            let gbias = (8.0 * (128f64.sqrt() - 1.0) / 127.0) as f32;
            let b = Bufs {
                n,
                chunk,
                out: out_v.as_mut_ptr() as *mut f32,
                ring: ring_v.as_mut_ptr() as *mut f32,
                hist: hist_v.as_mut_ptr() as *mut f32,
                acc: acc_v.as_mut_ptr() as *mut f32,
                stats: &mut *stats,
                gbias,
                gcut: gate::gate_cut(gbias, T_SNR, MAXW),
            };
            println!("\nN {n}  rows x 64 lanes, chunk {chunk}, gate bias {gbias:.4} cut {:.4}", b.gcut);
            verify::<0, false>(b, "H=0");
            verify::<16, false>(b, "fma H=16");
            verify::<64, false>(b, "fma H=64");
            verify::<16, true>(b, "add H=16");
            verify::<64, true>(b, "add H=64");

            let mut vs: Vec<Variant> = Vec::new();
            push_config::<0, false, false>(b, "H=0", &mut vs);
            push_config::<0, false, true>(b, "H=0", &mut vs);
            push_config::<16, false, false>(b, "fma H=16", &mut vs);
            push_config::<16, false, true>(b, "fma H=16", &mut vs);
            push_config::<64, false, false>(b, "fma H=64", &mut vs);
            push_config::<64, false, true>(b, "fma H=64", &mut vs);
            push_config::<16, true, false>(b, "add H=16", &mut vs);
            push_config::<16, true, true>(b, "add H=16", &mut vs);
            push_config::<64, true, false>(b, "add H=64", &mut vs);
            push_config::<64, true, true>(b, "add H=64", &mut vs);
            // the library kernels on the block the last STORE variant wrote (L3-resident)
            let lib = |f: Box<dyn FnMut() -> f64>, epi: &'static str| Variant { prod: "standalone".into(), store: true, epi, f };
            let blk_of = move || Block { x: unsafe { std::slice::from_raw_parts(b.out, n * S) }, n, s: S, sp: S };
            let p2: Vec<i64> = P2.iter().map(|&w| w as i64).collect();
            vs.push(lib(Box::new(move || read(&blk_of()) as f64), "read"));
            vs.push(lib(Box::new(move || {
                let (mut o0, mut o1, mut o2, mut o3) = ([0f32; S], [0i64; S], [0i64; S], [0i64; S]);
                gate::kadane_gate(&blk_of(), gbias, T_SNR, MAXW, &mut o0, &mut o1, &mut o2, &mut o3);
                o3.iter().sum::<i64>() as f64
            }), "gate"));
            vs.push(lib(Box::new(move || {
                let (mut o0, mut o1, mut o2) = ([0f32; S], [0i64; S], [0i64; S]);
                kadane::kadane_bank(&blk_of(), &K1, &mut o0, &mut o1, &mut o2);
                o0.iter().map(|&x| x as f64).sum()
            }), "K1"));
            vs.push(lib(Box::new(move || {
                let (mut o0, mut o1, mut o2) = ([0f32; S], [0i64; S], [0i64; S]);
                kadane::kadane_bank(&blk_of(), &K2, &mut o0, &mut o1, &mut o2);
                o0.iter().map(|&x| x as f64).sum()
            }), "K2"));
            vs.push(lib(Box::new(move || {
                let (mut o0, mut o1, mut o2) = ([0f32; S], [0i64; S], [0i64; S]);
                boxcar::prefix_bank(&blk_of(), &p2, &mut o0, &mut o1, &mut o2);
                o0.iter().map(|&x| x as f64).sum()
            }), "p2bank"));

            let reps = reps_env.unwrap_or(if n >= 65536 { 25 } else { 61 });
            let mut times = vec![Vec::with_capacity(reps); vs.len()];
            let mut checks = vec![0.0f64; vs.len()];
            for (k, v) in vs.iter_mut().enumerate() {
                checks[k] = black_box((v.f)());
            }
            let t_all = Instant::now();
            for _ in 0..reps {
                for (k, v) in vs.iter_mut().enumerate() {
                    let t0 = Instant::now();
                    let r = (v.f)();
                    times[k].push(t0.elapsed().as_secs_f64());
                    black_box(r);
                }
            }
            let per = (n * S) as f64;
            let stat: Vec<(f64, f64)> = times
                .iter_mut()
                .map(|t| {
                    t.sort_by(f64::total_cmp);
                    let med = t[t.len() / 2] / per * 1e9;
                    let iqr = (t[3 * t.len() / 4] - t[t.len() / 4]) / per * 1e9;
                    (med, iqr)
                })
                .collect();
            println!("timing: {reps} reps interleaved, {:.1} s; ns per stream-sample, median (IQR); +incr = total - none of the same producer & store mode", t_all.elapsed().as_secs_f64());
            let epis = ["none", "gate", "gatehot", "K1", "K2", "gatetile", "K1tile", "K2tile", "p2row", "p2tile"];
            println!("{:10} {:6} {}", "producer", "store", epis.iter().map(|e| format!("{e:>22}")).collect::<String>());
            let mut i = 0;
            while i < vs.len() && vs[i].prod != "standalone" {
                let base = stat[i].0;
                let mut line = format!("{:10} {:6}", vs[i].prod, if vs[i].store { "yes" } else { "no" });
                for k in 0..epis.len() {
                    let (med, iqr) = stat[i + k];
                    assert_eq!(vs[i + k].epi, epis[k]);
                    if k == 0 {
                        line += &format!("{:>22}", format!("{med:.4} ({iqr:.4})"));
                    } else {
                        line += &format!("{:>22}", format!("{med:.4} {:+.4} ({iqr:.3})", med - base));
                    }
                }
                println!("{line}");
                i += epis.len();
            }
            let mut line = "standalone on the stored block (L3):".to_string();
            for k in i..vs.len() {
                line += &format!("  {} {:.4} ({:.4})", vs[k].epi, stat[k].0, stat[k].1);
            }
            println!("{line}");
            let chk: Vec<String> = vs.iter().zip(&checks).map(|(v, c)| format!("{}/{}/{}={:.6e}", v.prod, if v.store {"s"} else {"n"}, v.epi, c)).collect();
            println!("checksums: {}", chk.join(" "));
        }
    }
}

fn main() {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx512f"))]
    imp::main();
    #[cfg(not(all(target_arch = "x86_64", target_feature = "avx512f")))]
    println!("fused: needs an x86_64 build with AVX-512 (target-cpu=native on an AVX-512 machine, e.g. Wall-E); nothing to do here");
}
