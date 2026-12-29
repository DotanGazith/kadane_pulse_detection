#!/bin/bash
# Paper protocol on Wall-E: benchmark_rust.py --rust-only --threshold (15 shuffled passes, pinned to cpu 1).
cd ~/kadane_f32_2026-12-14
export PATH=$HOME/.cargo/bin:$PATH OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
export PYTHONPATH=$PWD KADANE_REPO_COMMIT=1f91123+f32scan.patch KADANE_TREE_DIRTY=true
echo "== $(hostname) $(date -Is) load: $(cat /proc/loadavg)"
echo "== $(rustc --version); zmm instructions: $(objdump -d kadane_rs/target/release/libkadane_rs.so | grep -c zmm)"
top -b -n 1 -o %CPU | sed -n 7,14p
mkdir -p 03_timing/results/walle_threshold_f32
echo "== timing $(date -Is)"
cd 03_timing/src && ~/kadane_gated/.venv/bin/python benchmark_rust.py --rust-only --threshold \
    --csv ../results/walle_threshold_f32/rust_linear_fit_sweep.csv
echo "== done $(date -Is) load: $(cat /proc/loadavg)"
top -b -n 1 -o %CPU | sed -n 7,14p
