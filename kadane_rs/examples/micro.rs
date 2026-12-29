//! Microbenchmark of the kernels without Python: per kernel and stream length, the median time of a
//! call on a block of 64 noise streams, in ns per stream-sample, cells interleaved. `read` is one
//! vector pass over the block that only adds (the bandwidth floor of a one-read kernel).
//!
//!     cargo run --release --example micro [-- N ...]

use kadane_rs::block::Block;
use kadane_rs::simd::{V, W};
use kadane_rs::{boxcar, gate, kadane};
use std::hint::black_box;
use std::time::Instant;

fn noise(n: usize, seed: u64) -> Vec<f32> {
    let mut s = seed;
    let mut next = || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        (s >> 11) as f64 / (1u64 << 53) as f64
    };
    (0..n)
        .map(|_| {
            let (u, v) = (next().max(1e-300), next());
            ((-2.0 * u.ln()).sqrt() * (2.0 * std::f64::consts::PI * v).cos()) as f32
        })
        .collect()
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

fn main() {
    let args: Vec<usize> = std::env::args().skip(1).filter_map(|a| a.parse().ok()).collect();
    let ns = if args.is_empty() { vec![4096, 16384, 65536, 98304] } else { args };
    let s = 64;
    let k1 = [0.7894656f32];
    let k2 = [1.9264452f32, 0.6882237];
    let p2: Vec<i64> = (0..8).map(|l| 1i64 << l).collect();
    let geo: Vec<i64> = vec![1, 2, 3, 4, 6, 9, 13, 19, 28, 42, 63, 94];
    let gb = (8.0 * (128f64.sqrt() - 1.0) / 127.0) as f32;
    let names = ["read", "K1", "K2", "dec4", "power2", "geom", "decp2", "gate"];
    let off: usize = std::env::var("KR_OFFSET").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
    for &n in &ns {
        let raw = noise(n * s, 12345 + n as u64);
        // a 64-byte aligned copy, shifted by KR_OFFSET floats
        let mut store = vec![V::splat(0.0); (n * s + off).div_ceil(W) + 1];
        let base = store.as_mut_ptr() as *mut f32;
        let x: &[f32] = unsafe {
            std::ptr::copy_nonoverlapping(raw.as_ptr(), base.add(off), n * s);
            std::slice::from_raw_parts(base.add(off), n * s)
        };
        let blk = Block { x, n, s, sp: s };
        let (mut o0, mut o1, mut o2, mut o3) = (vec![0f32; s], vec![0i64; s], vec![0i64; s], vec![0i64; s]);
        let mut run = |k: usize| match k {
            0 => {
                black_box(read(&blk));
            }
            1 => kadane::kadane_bank(&blk, &k1, &mut o0, &mut o1, &mut o2),
            2 => kadane::kadane_bank(&blk, &k2, &mut o0, &mut o1, &mut o2),
            3 => kadane::kadane_decimate(&blk, 1.9264452, 1.2762797, 4, &mut o0, &mut o1, &mut o2),
            4 => boxcar::prefix_bank(&blk, &p2, &mut o0, &mut o1, &mut o2),
            5 => boxcar::prefix_bank(&blk, &geo, &mut o0, &mut o1, &mut o2),
            6 => boxcar::decimate_scan(&blk, 128, &mut o0, &mut o1, &mut o2),
            _ => gate::kadane_gate(&blk, gb, 8.0, 128, &mut o0, &mut o1, &mut o2, &mut o3),
        };
        let reps = (2_000_000_000 / (n * s)).clamp(5, 400);
        let mut times = vec![Vec::new(); names.len()];
        for k in 0..names.len() {
            run(k);
        }
        for _ in 0..reps {
            for k in 0..names.len() {
                let t0 = Instant::now();
                run(k);
                times[k].push(t0.elapsed().as_secs_f64());
            }
        }
        let cells: Vec<String> = times
            .iter_mut()
            .zip(names)
            .map(|(t, name)| {
                t.sort_by(f64::total_cmp);
                format!("{name} {:.4}", t[t.len() / 2] / (n * s) as f64 * 1e9)
            })
            .collect();
        println!("N {n:6}  {}", cells.join("  "));
    }
}
