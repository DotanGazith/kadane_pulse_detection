// Launchers on device-resident blocks (shared by the C-ABI library and the benchmark). Each returns
// 0, or a code: 1 empty streams (Kadane), 2 streams too long for float32/int positions, 3 bank too large.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <vector>
#include <cuda_runtime.h>
#include "kernels.cuh"

namespace kc {

constexpr int64_t MAX_SAMPLES = 1 << 24;
constexpr int GATE_MAX_WIDTH = 4096;
constexpr double GATE_MARGIN = 0.05;  // as kadane_core.core.GATE_MARGIN
constexpr double GATE_ROUNDING = 3.0 / 16777216.0;  // as kadane_core.core.GATE_ROUNDING: 3 u, u = 2^-24
constexpr int64_t GATE_ROUNDING_MAX_WIDTH = int64_t(1) << 22;  // as kadane_core.core.GATE_ROUNDING_MAX_WIDTH

inline int grid_of(int64_t S, int block) { return (int)((S + block - 1) / block); }

// The row stride as a compile-time constant for the stream counts used here (the loads of a step then
// sit at constant offsets); any other S runs the same kernels with the stride at run time.
#define KC_STRIDE_DISPATCH(S, CALL)          \
    switch (S) {                             \
        case 16384: { constexpr int64_t SC = 16384; CALL; break; } \
        case 65536: { constexpr int64_t SC = 65536; CALL; break; } \
        default: { constexpr int64_t SC = 0; CALL; break; }        \
    }

// scratch reused across calls (device): grows as needed
struct Scratch {
    void* p = nullptr;
    size_t size = 0;
    void* get(size_t want) {
        if (want > size) {
            if (p) cudaFree(p);
            cudaMalloc(&p, want);
            size = want;
        }
        return p;
    }
};
inline Scratch& scratch(int i) {
    static Scratch s[24];
    return s[i];
}

inline int kadane_bank(const float* x, int64_t n, int64_t S, const float* biases_host, int nb, float* snr, int64_t* w,
                       int64_t* st, cudaStream_t cs = 0) {
    if (n == 0) return 1;
    if (n >= MAX_SAMPLES) return 2;
    if (nb < 1 || nb > 8) return 3;
    float* b = (float*)scratch(0).get(8 * sizeof(float));
    cudaMemcpyAsync(b, biases_host, nb * sizeof(float), cudaMemcpyHostToDevice, cs);
    const int B = 128;
#define KC_BANK(K) KC_STRIDE_DISPATCH(S, (kadane_bank_kernel<K, SC><<<grid_of(S, B), B, 0, cs>>>(x, n, S, b, snr, w, st)))
    switch (nb) {
        case 1: KC_BANK(1); break;
        case 2: KC_BANK(2); break;
        case 3: KC_BANK(3); break;
        case 4: KC_BANK(4); break;
        case 5: KC_BANK(5); break;
        case 6: KC_BANK(6); break;
        case 7: KC_BANK(7); break;
        default: KC_BANK(8); break;
    }
#undef KC_BANK
    return 0;
}

inline int kadane_decimate(const float* x, int64_t n, int64_t S, double bias, double dbias, int64_t factor, float* snr,
                           int64_t* w, int64_t* st, cudaStream_t cs = 0) {
    if (n == 0) return 1;
    if (n >= MAX_SAMPLES) return 2;
    int64_t f = std::max<int64_t>(factor, 1);
    float scale = (float)(1.0 / std::sqrt((double)f));
    const int B = 128;
    const int fct = factor >= 1 ? (int)factor : 0;
    KC_STRIDE_DISPATCH(S, (kadane_decimate_kernel<SC><<<grid_of(S, B), B, 0, cs>>>(x, n, S, (float)bias, (float)dbias,
                                                                                    fct, scale, snr, w, st)));
    return 0;
}

// Host side of a prefix bank: the distinct valid widths (sorted) and, per bank entry, its index there.
struct BankPlan {
    std::vector<int> uw;
    std::vector<int> bank_j;
};
inline BankPlan plan_bank(const int64_t* widths, int nw, int64_t n) {
    BankPlan p;
    for (int i = 0; i < nw; ++i)
        if (widths[i] >= 1 && widths[i] <= n) p.uw.push_back((int)widths[i]);
    std::sort(p.uw.begin(), p.uw.end());
    p.uw.erase(std::unique(p.uw.begin(), p.uw.end()), p.uw.end());
    for (int i = 0; i < nw; ++i) {
        auto it = std::lower_bound(p.uw.begin(), p.uw.end(), (int)widths[i]);
        p.bank_j.push_back((it != p.uw.end() && *it == widths[i]) ? (int)(it - p.uw.begin()) : -1);
    }
    return p;
}

constexpr int PREFIX_U = 8;  // rows loaded ahead by the per-(stream, width) kernel
constexpr int MAX_BANK = 4096;  // widths of a prefix bank

// block size of the prefix bank: the ring is (wmax + 1) x block floats of shared memory (at most 99 KB
// per block on the L40S); 0 when even 32 threads do not fit (the ring then goes to global memory)
constexpr size_t SHARED_MAX = 99 * 1024;
inline int prefix_block(int wmax) {
    for (int b : {128, 64, 32})
        if ((size_t)(wmax + 1) * b * sizeof(float) <= SHARED_MAX && (b < 128 || wmax + 1 <= 96)) return b;
    return 0;
}

inline int prefix_bank(const float* x, int64_t n, int64_t S, const int64_t* widths_host, int nw, float* snr, int64_t* w,
                       int64_t* st, cudaStream_t cs = 0) {
    if (n >= MAX_SAMPLES) return 2;
    BankPlan p = plan_bank(widths_host, nw, n);
    int nu = (int)p.uw.size();
    if (nu > MAX_BANK) return 3;
    if (nu == 0) {  // no width fits: every stream gets the oracle's empty result
        std::vector<float> lo(S, LOWEST);
        std::vector<int64_t> z(S, 0);
        cudaMemcpyAsync(snr, lo.data(), S * sizeof(float), cudaMemcpyHostToDevice, cs);
        cudaMemcpyAsync(w, z.data(), S * sizeof(int64_t), cudaMemcpyHostToDevice, cs);
        cudaMemcpyAsync(st, z.data(), S * sizeof(int64_t), cudaMemcpyHostToDevice, cs);
        cudaStreamSynchronize(cs);
        return 0;
    }
    int wmax = p.uw.back();
    // A bank of consecutive widths, each once and in increasing order once the widths outside 1 .. n are dropped (the
    // dense bank 1 .. W): G widths per thread (prefix_run_kernel), two passes. On the L40S (2026-12-07) 32 widths per
    // thread cost the least per sample, 4.7 and 5.5 times less than one thread per width at W = 128 and 1024; 16 cost
    // less per call below N = 2048 (W = 1024) to 8192 (W = 128), pass 2's fixed cost. KC_PREFIX_RUN sets G (8, 16,
    // 32), 0 keeps one thread per (stream, width); KC_PREFIX_TWO_PASS=0 updates each width's first maximum at every row.
    static const int run_g = getenv("KC_PREFIX_RUN") ? atoi(getenv("KC_PREFIX_RUN")) : 32;
    bool consecutive = run_g > 0 && wmax - p.uw.front() + 1 == nu;
    for (int i = 0, j = 0; consecutive && i < nw; ++i) {
        if (widths_host[i] < 1 || widths_host[i] > n) continue;
        consecutive = j < nu && widths_host[i] == p.uw[j];
        ++j;
    }
    if (consecutive) {
        const int G = run_g == 8 || run_g == 16 ? run_g : 32;
        const int ng = (nu + G - 1) / G;
        static const int by_env = getenv("KC_RUN_BY") ? atoi(getenv("KC_RUN_BY")) : 8;
        const int by = std::max(1, std::min(ng, by_env));
        char* gb = (char*)scratch(21).get((size_t)ng * S * (sizeof(double) + 2 * sizeof(int)));
        double* gtop = (double*)gb;
        int* gw = (int*)(gtop + (size_t)ng * S);
        int* gs = gw + (size_t)ng * S;
        const dim3 grid(grid_of(S, 32), (ng + by - 1) / by), blk(32, by);
        const int wlo = p.uw.front();
        static const bool lazy = !(getenv("KC_PREFIX_TWO_PASS") && atoi(getenv("KC_PREFIX_TWO_PASS")) == 0);
#define KC_RUN(GG, LZ) KC_STRIDE_DISPATCH(S, (prefix_run_kernel<GG, SC, LZ><<<grid, blk, 0, cs>>>(x, n, S, wlo, wmax, gtop, gw, gs)))
        if (G == 8) { if (lazy) { KC_RUN(8, true) } else { KC_RUN(8, false) } }
        else if (G == 32) { if (lazy) { KC_RUN(32, true) } else { KC_RUN(32, false) } }
        else { if (lazy) { KC_RUN(16, true) } else { KC_RUN(16, false) } }
#undef KC_RUN
        prefix_run_select_kernel<<<grid_of(S, 128), 128, 0, cs>>>(S, ng, gtop, gw, gs, snr, w, st);
        return 0;
    }
    size_t need = MAX_BANK * sizeof(int) + 2 * nw * sizeof(int64_t) + 2 * (size_t)nu * S * sizeof(float);
    char* base = (char*)scratch(1).get(need);
    int* d_uw = (int*)base;
    int64_t* d_bank = (int64_t*)(base + MAX_BANK * sizeof(int));
    int* d_bank_j = (int*)(d_bank + nw);
    float* d_best = (float*)(base + MAX_BANK * sizeof(int) + 2 * nw * sizeof(int64_t));
    int* d_at = (int*)(d_best + (size_t)nu * S);
    cudaMemcpyAsync(d_uw, p.uw.data(), nu * sizeof(int), cudaMemcpyHostToDevice, cs);
    cudaMemcpyAsync(d_bank, widths_host, nw * sizeof(int64_t), cudaMemcpyHostToDevice, cs);
    cudaMemcpyAsync(d_bank_j, p.bank_j.data(), nw * sizeof(int), cudaMemcpyHostToDevice, cs);
    // one thread per (stream, width), 32 streams per block (blocks of up to 16 widths, the rest as grid rows):
    // 25 times faster than the shared ring at 128 widths on the L40S (2026-12-06); KC_PREFIX_WIDTH=0 keeps the
    // ring for banks of up to 128 widths
    static const bool ring = getenv("KC_PREFIX_WIDTH") && atoi(getenv("KC_PREFIX_WIDTH")) == 0;
    int B = prefix_block(wmax);
    const bool by_width = !ring || nu > 128;
    float* gring = nullptr;
    size_t shm = (size_t)(wmax + 1) * B * sizeof(float);
    if (B == 0 && !by_width) {
        B = 128;
        shm = 0;
        gring = (float*)scratch(0).get((size_t)(wmax + 1) * S * sizeof(float) + 64);  // after the biases' use
    }
    auto run = [&](auto kernel) {
        cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)shm);
        kernel<<<grid_of(S, B), B, shm, cs>>>(x, n, S, d_uw, nu, wmax, d_best, d_at, gring);
    };
    if (by_width) {
        static const int pu = getenv("KC_PREFIX_U") ? atoi(getenv("KC_PREFIX_U")) : PREFIX_U;
        const int by = std::min(nu, 16);  // at most 512 threads: 32 x 32 runs out of registers
        const dim3 grid(grid_of(S, 32), (nu + by - 1) / by), blk(32, by);
        if (pu == 4)
            KC_STRIDE_DISPATCH(S, (prefix_width_kernel<4, SC><<<grid, blk, 0, cs>>>(x, n, S, d_uw, nu, d_best, d_at)))
        else if (pu == 8)
            KC_STRIDE_DISPATCH(S, (prefix_width_kernel<8, SC><<<grid, blk, 0, cs>>>(x, n, S, d_uw, nu, d_best, d_at)))
        else
            KC_STRIDE_DISPATCH(S, (prefix_width_kernel<16, SC><<<grid, blk, 0, cs>>>(x, n, S, d_uw, nu, d_best, d_at)))
    } else if (nu <= 8) run(prefix_bank_kernel<8, 0>);
    else if (nu <= 12) run(prefix_bank_kernel<12, 0>);
    else if (nu <= 16) run(prefix_bank_kernel<16, 0>);
    else if (nu <= 32) run(prefix_bank_kernel<32, 0>);
    else run(prefix_bank_kernel<128, 0>);
    prefix_select_kernel<<<grid_of(S, 128), 128, 0, cs>>>(S, n, d_best, d_at, d_bank, d_bank_j, nw, snr, w, st);
    return 0;
}

inline int decimate_scan(const float* x, int64_t n, int64_t S, int64_t max_width, float* snr, int64_t* w, int64_t* st,
                         cudaStream_t cs = 0) {
    if (n >= MAX_SAMPLES) return 2;
    if (n == 0 || max_width < 1) {
        std::vector<float> lo(S, LOWEST);
        std::vector<int64_t> z(S, 0);
        cudaMemcpyAsync(snr, lo.data(), S * sizeof(float), cudaMemcpyHostToDevice, cs);
        cudaMemcpyAsync(w, z.data(), S * sizeof(int64_t), cudaMemcpyHostToDevice, cs);
        cudaMemcpyAsync(st, z.data(), S * sizeof(int64_t), cudaMemcpyHostToDevice, cs);
        cudaStreamSynchronize(cs);
        return 0;
    }
    int n_levels = 1;
    while ((int64_t(1) << n_levels) <= max_width && (int64_t(1) << n_levels) <= n) ++n_levels;
    float inv[MAX_LEVELS];
    for (int l = 0; l < MAX_LEVELS; ++l) inv[l] = (float)(1.0 / std::sqrt((double)(int64_t(1) << l)));
    float* d_inv = (float*)scratch(2).get(sizeof(inv));
    cudaMemcpyAsync(d_inv, inv, sizeof(inv), cudaMemcpyHostToDevice, cs);
    const int B = 128;
    if (n_levels <= 8)
        KC_STRIDE_DISPATCH(S, (decimate_scan_kernel<8, SC><<<grid_of(S, B), B, 0, cs>>>(x, n, S, n_levels, d_inv, snr, w, st)))
    else
        decimate_scan_kernel<MAX_LEVELS, 0><<<grid_of(S, B), B, 0, cs>>>(x, n, S, n_levels, d_inv, snr, w, st);
    return 0;
}

// kadane_core.core.gate_allowance: max(GATE_MARGIN, 3 u w_hi (T sqrt(w_hi) + b)), infinite past the widths the
// bound covers
inline double gate_allowance(double threshold, double b, int64_t w_hi) {
    if (w_hi > GATE_ROUNDING_MAX_WIDTH) return INFINITY;
    return std::max(GATE_MARGIN, GATE_ROUNDING * (double)w_hi * (threshold * std::sqrt((double)w_hi) + b));
}

// kadane_core.core.gate_cut: min_w (T sqrt(w) - b w) less gate_allowance, rounded down to float32
inline float gate_cut(float bias, double threshold, int64_t max_width) {
    double b = (double)bias, cut = INFINITY;
    for (int64_t w = 1; w <= max_width; ++w) cut = std::min(cut, threshold * std::sqrt((double)w) - b * (double)w);
    cut -= gate_allowance(threshold, b, max_width);
    float c = (float)cut;
    if ((double)c > cut) c = std::nextafter(c, -INFINITY);
    return c;
}

inline int kadane_gate(const float* x, int64_t n, int64_t S, float bias, double threshold, int64_t max_width, float* snr,
                       int64_t* w, int64_t* st, int64_t* nflag, cudaStream_t cs = 0) {
    if (n >= MAX_SAMPLES) return 2;
    if (max_width > GATE_MAX_WIDTH) return 3;
    int wm = (int)std::max<int64_t>(max_width, 0);
    static int inv_width = -1;  // the table on the device is for this max_width
    double* d_inv = (double*)scratch(3).get((GATE_MAX_WIDTH + 1) * sizeof(double));
    if (inv_width != wm) {
        std::vector<double> inv(wm + 1, 0.0);
        for (int i = 1; i <= wm; ++i) inv[i] = 1.0 / std::sqrt((double)i);
        cudaMemcpy(d_inv, inv.data(), inv.size() * sizeof(double), cudaMemcpyHostToDevice);
        inv_width = wm;
    }
    const int B = 128;
    const float cut = gate_cut(bias, threshold, max_width);
    // flagged-end list: 64 ends per stream, or one per 16 samples on long streams (a wide gate flags 2 per cent)
    const int capacity = (int)std::min<int64_t>(std::max<int64_t>(S * std::max<int64_t>(64, n / 16), 1 << 16), 1 << 26);
    char* base = (char*)scratch(4).get(sizeof(int) * (S + 1) + sizeof(Flag) * (size_t)capacity + 64);
    int* count = (int*)base;
    int* head = count + 1;
    Flag* flags = (Flag*)(base + ((sizeof(int) * (S + 1) + 15) / 16) * 16);
    cudaMemsetAsync(count, 0, sizeof(int), cs);
    KC_STRIDE_DISPATCH(S, (gate_pass_kernel<SC><<<grid_of(S, B), B, 0, cs>>>(x, n, S, bias, cut, flags, count, capacity, head)));
    // one warp per block, so the few flagged ends spread over many SMs (each SM's float64 pipe is narrow)
    gate_rescan_kernel<<<2048, 32, 0, cs>>>(x, S, wm, d_inv, flags, count, capacity);
    gate_select_kernel<<<grid_of(S, B), B, 0, cs>>>(x, n, S, bias, cut, wm, d_inv, flags, count, capacity, head, snr, w,
                                                    st, nflag);
    return 0;
}

}  // namespace kc
