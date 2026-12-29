// CUDA kernels of the linear searches over stream-interleaved float32 blocks, one thread per stream.
//
// A block is n rows of S streams, x[t * S + s] (the layout of kadane_core.simd); a warp reads one
// contiguous 128-byte segment per row. Each thread walks its stream in time order, with the next
// U rows already loaded into registers while it works through the current ones. Every kernel
// returns, per stream, what its CPU kernel returns (kadane_core.simd / kadane_core.core / kadane_rs):
// the same float32 recurrences in the same order (compiled with -fmad=false, so no product is fused
// into an addition) and the same float64 re-scoring. The Kadane kernels track the window indices in
// the loop (the CPU kernels replay chunks instead; the windows are the same).
#pragma once
#include <cfloat>
#include <cstdint>

namespace kc {

constexpr float F32_START = -3.0e38f;  // a Kadane best before the first sample
constexpr float LOWEST = -FLT_MAX;
constexpr int U = 16;                  // rows loaded ahead per thread

// ---------------------------------------------------------------------------------------- streaming
// f(t, x) for t = 0 .. n - 1 in order, x = x[t * S + s]; the next U rows are in flight while the
// current U are used.
// The row stride is S; with SC != 0 it is the compile-time constant SC (= S), so the U loads of a step
// are at constant offsets from one pointer (no address arithmetic per load).
template <int64_t SC, class F>
__device__ __forceinline__ void for_rows(const float* __restrict__ x, int64_t n, int64_t S_, int64_t s, F&& f) {
    const int64_t S = SC ? SC : S_;
    const float* p = x + s;
    float cur[U], nxt[U];
#pragma unroll
    for (int u = 0; u < U; ++u) cur[u] = (u < n) ? p[u * S] : 0.f;
    int64_t t0 = 0;
    for (; t0 + U <= n; t0 += U) {
        const float* q = p + U * S;
        if (t0 + 2 * U <= n) {
#pragma unroll
            for (int u = 0; u < U; ++u) nxt[u] = q[u * S];
        } else {
#pragma unroll
            for (int u = 0; u < U; ++u) nxt[u] = (t0 + U + u < n) ? q[u * S] : 0.f;
        }
#pragma unroll
        for (int u = 0; u < U; ++u) f(t0 + u, cur[u]);
#pragma unroll
        for (int u = 0; u < U; ++u) cur[u] = nxt[u];
        p = q;
    }
    for (int u = 0; t0 + u < n; ++u) f(t0 + u, cur[u]);
}

// ---------------------------------------------------------------------------------------- Kadane
struct Pass {
    float c, b, bias;
    int st, en, tp;
    __device__ __forceinline__ void init(float b_) { c = 0.f; b = F32_START; bias = b_; st = 0; en = 0; tp = 0; }
    // kadane_core.core.kadane_one's step in float32: c += v; a new best keeps the run's start; reset below 0
    // or at a NaN (a NaN ends the run)
    __device__ __forceinline__ void step(float v, int t) {
        c = __fadd_rn(c, __fsub_rn(v, bias));
        if (c > b) { b = c; st = tp; en = t; }
        if (!(c >= 0.f)) { c = 0.f; tp = t + 1; }
    }
};

// the true SNR of x[start .. start + width) of stream s: float64 sum in order over sqrt(width)
__device__ __forceinline__ double true_snr(const float* __restrict__ x, int64_t S, int64_t s, int start, int width) {
    double total = 0.0;
    for (int i = start; i < start + width; ++i) total += (double)x[(int64_t)i * S + s];
    return total / sqrt((double)width);
}

template <int K, int64_t SC>
__global__ void kadane_bank_kernel(const float* __restrict__ x, int64_t n, int64_t S, const float* __restrict__ biases,
                                   float* snr, int64_t* wout, int64_t* sout) {
    int64_t s = blockIdx.x * (int64_t)blockDim.x + threadIdx.x;
    if (s >= S) return;
    Pass p[K];
#pragma unroll
    for (int k = 0; k < K; ++k) p[k].init(biases[k]);
    for_rows<SC>(x, n, S, s, [&](int64_t t, float v) {
#pragma unroll
        for (int k = 0; k < K; ++k) p[k].step(v, (int)t);
    });
    double top = -INFINITY;
    int tw = 1, ts = 0;
#pragma unroll
    for (int k = 0; k < K; ++k) {
        int w = p[k].en - p[k].st + 1;
        double v = true_snr(x, S, s, p[k].st, w);
        if (v > top) { top = v; tw = w; ts = p[k].st; }
    }
    snr[s] = (float)top;
    wout[s] = tw;
    sout[s] = ts;
}

// one bias on the stream, one on the stream decimated by f (sums of f samples in order, times scale)
template <int64_t SC>
__global__ void kadane_decimate_kernel(const float* __restrict__ x, int64_t n, int64_t S, float bias, float dbias,
                                       int factor, float scale, float* snr, int64_t* wout, int64_t* sout) {
    int64_t s = blockIdx.x * (int64_t)blockDim.x + threadIdx.x;
    if (s >= S) return;
    Pass p, d;
    p.init(bias);
    d.init(dbias);
    float acc = 0.f;
    int fill = 0, j = 0;
    for_rows<SC>(x, n, S, s, [&](int64_t t, float v) {
        p.step(v, (int)t);
        if (factor >= 1) {
            acc = (fill == 0) ? v : __fadd_rn(acc, v);
            if (++fill == factor) {
                d.step(__fmul_rn(acc, scale), j);
                ++j;
                fill = 0;
            }
        }
    });
    double top = -INFINITY;  // (-inf, 1, 0) when no window scores above -inf (NaN or -inf), as the reference
    int tw = 1, ts = 0;
    int w = p.en - p.st + 1;
    double v0 = true_snr(x, S, s, p.st, w);
    if (v0 > top) { top = v0; tw = w; ts = p.st; }
    if (j > 0) {
        int dw = d.en - d.st + 1;
        double v = true_snr(x, S, s, d.st * factor, dw * factor);
        if (v > top) { top = v; tw = dw * factor; ts = d.st * factor; }
    }
    snr[s] = (float)top;
    wout[s] = tw;
    sout[s] = ts;
}

// ---------------------------------------------------------------------------------------- boxcar
// Width bank on float32 prefix sums: P[t + 1] = P[t] + x[t]; the last wmax + 1 prefix values of each
// thread are kept in a shared-memory ring (slot-major, so a warp touches 32 consecutive words). For
// every width w <= t + 1, P[t + 1] - P[t + 1 - w] is the window starting at t + 1 - w; per width the
// maximum and its first start are kept. widths: sorted, distinct, 1 <= w <= n; NW <= NWMAX.
// With a non-null `gring` (wmax too large for shared memory) the ring lives in global memory instead,
// (wmax + 1) x S floats.
template <int NWMAX, int64_t SC>
__global__ void prefix_bank_kernel(const float* __restrict__ x, int64_t n, int64_t S, const int* __restrict__ widths,
                                   int nw, int wmax, float* best_out, int* at_out, float* gring) {
    extern __shared__ float sring[];
    int64_t s = blockIdx.x * (int64_t)blockDim.x + threadIdx.x;
    const int R = wmax + 1;
    float* ring = gring ? gring : sring;
    const int64_t B = gring ? S : blockDim.x, tid = gring ? s : threadIdx.x;
    int w[NWMAX];
    float best[NWMAX];
    int at[NWMAX];
#pragma unroll
    for (int j = 0; j < NWMAX; ++j) {
        w[j] = (j < nw) ? widths[j] : 0;
        best[j] = LOWEST;
        at[j] = 0;
    }
    if (s >= S) return;
    float P = 0.f;
    ring[tid] = 0.f;  // P[0] at slot 0
    int slot = 0;     // slot of P[t + 1] after the step below
    for_rows<SC>(x, n, S, s, [&](int64_t t, float v) {
        P = __fadd_rn(P, v);
        slot = (slot + 1 == R) ? 0 : slot + 1;
        ring[slot * B + tid] = P;
#pragma unroll
        for (int j = 0; j < NWMAX; ++j) {
            if (j < nw && w[j] <= t + 1) {
                int64_t o = slot - w[j];
                o += (o < 0) ? R : 0;
                float val = __fsub_rn(P, ring[o * B + tid]);
                if (val > best[j]) { best[j] = val; at[j] = (int)(t + 1 - w[j]); }
            }
        }
    });
#pragma unroll
    for (int j = 0; j < NWMAX; ++j) {
        if (j < nw) {
            best_out[(int64_t)j * S + s] = best[j];
            at_out[(int64_t)j * S + s] = at[j];
        }
    }
}

// The same maxima with one thread per (stream, width): a block is 32 consecutive streams (one warp per
// width, so the warps of a block read the same rows and the lagged reads hit L1). Beside P[t + 1] the
// thread keeps Q = P[t + 1 - w], built by adding the same samples in the same order w rows later, so
// P - Q is bit for bit the CPU's P[t + 1] - P[t + 1 - w].
template <int U, int64_t SC>
__global__ void prefix_width_kernel(const float* __restrict__ x, int64_t n, int64_t S_, const int* __restrict__ widths,
                                    int nw, float* best_out, int* at_out) {
    const int64_t S = SC ? SC : S_;
    const int j = blockIdx.y * blockDim.y + threadIdx.y;  // more widths than a block holds: grid rows
    const int64_t s = blockIdx.x * 32ll + threadIdx.x;
    if (s >= S || j >= nw) return;
    const int w = widths[j];
    const float* px = x + s;  // row t of this stream at px[t * S]
    float P = 0.f, Q = 0.f, best = LOWEST;
    int at = 0;
    int64_t t = 0;
    for (; t < w - 1 && t < n; ++t) P = __fadd_rn(P, px[t * S]);  // rows before the first full window
    if (t < n) {  // the first window, P[w] - P[0]
        P = __fadd_rn(P, px[t * S]);
        float v = __fsub_rn(P, Q);
        if (v > best) { best = v; at = 0; }
        ++t;
    }
    // steady state, rows t >= w: P += x[t], Q += x[t - w] (= P[t + 1 - w]), window start t + 1 - w
    const float* pc = px + t * S;
    const float* pl = px + (t - w) * S;
    int start = (int)(t + 1 - w);
    int64_t rem = n - t;
    float c[U], l[U];
#pragma unroll
    for (int u = 0; u < U; ++u) { c[u] = (u < rem) ? pc[u * S] : 0.f; l[u] = (u < rem) ? pl[u * S] : 0.f; }
    while (rem >= U) {
        float cn[U], ln[U];
        const float* qc = pc + U * S;
        const float* ql = pl + U * S;
#pragma unroll
        for (int u = 0; u < U; ++u) {
            bool in = U + u < rem;
            cn[u] = in ? qc[u * S] : 0.f;
            ln[u] = in ? ql[u * S] : 0.f;
        }
#pragma unroll
        for (int u = 0; u < U; ++u) {
            P = __fadd_rn(P, c[u]);
            Q = __fadd_rn(Q, l[u]);
            float v = __fsub_rn(P, Q);
            if (v > best) { best = v; at = start + u; }
        }
        start += U;
        pc = qc;
        pl = ql;
        rem -= U;
#pragma unroll
        for (int u = 0; u < U; ++u) { c[u] = cn[u]; l[u] = ln[u]; }
    }
    for (int u = 0; u < rem; ++u) {
        P = __fadd_rn(P, c[u]);
        Q = __fadd_rn(Q, l[u]);
        float v = __fsub_rn(P, Q);
        if (v > best) { best = v; at = start + u; }
    }
    best_out[(int64_t)j * S + s] = best;
    at_out[(int64_t)j * S + s] = at;
}

// The dense bank (every width wlo .. whi) with G consecutive widths per thread, w0 .. w0 + G - 1. The thread keeps one
// prefix chain P and one lagged chain Q of width w0 (Q at row t is P[t + 1 - w0], built from the same samples in the
// same order w0 rows later, as in prefix_width_kernel); the window of width w0 + g ending at row t is P[t + 1] minus
// the Q of row t - g, so the last G values of Q serve the whole group, bit for bit the CPU's float32 differences.
// Rows go G at a time, so the lagged values sit in registers (qp: the previous G rows', qc: this block's). A row
// before a width's first window reads +inf (qp's start), a row past the end adds -inf to P: neither beats a maximum.
// Per width the first maximum (its end row); then the group's best in width order as prefix_select_kernel compares.
//
// TWO_PASS: the L40S's ALU pipe is the limit (a compare and two selects per width and row, 6 cycles a warp). Pass 1
// keeps per width only the maximum (one max per row) and the block of rows in which it was first reached (its block
// maximum first exceeding the maximum before it); pass 2 runs the chains again and, in that block, takes the first
// row whose window equals the maximum (one block per width and lane: the rows before it are below the maximum).
template <int G, int64_t SC, bool TWO_PASS = true>
__global__ void prefix_run_kernel(const float* __restrict__ x, int64_t n, int64_t S_, int wlo, int whi,
                                  double* __restrict__ gtop, int* __restrict__ gw, int* __restrict__ gs) {
    const int64_t S = SC ? SC : S_;
    const int gi = blockIdx.y * blockDim.y + threadIdx.y;
    const int64_t s = blockIdx.x * 32ll + threadIdx.x;
    const int w0 = wlo + gi * G;
    if (s >= S || w0 > whi) return;
    const float* px = x + s;
    float P = 0.f;
    int64_t t = 0;
    for (; t + U <= w0 - 1; t += U) {  // the rows before the first window of width w0
        float v[U];
#pragma unroll
        for (int u = 0; u < U; ++u) v[u] = px[(t + u) * S];
#pragma unroll
        for (int u = 0; u < U; ++u) P = __fadd_rn(P, v[u]);
    }
    for (; t < w0 - 1; ++t) P = __fadd_rn(P, px[t * S]);
    float best[G], qp[G];
    int at[G], blk[G];  // at: the end row of the first maximum; blk: the first row of its block (TWO_PASS, -1: none)
#pragma unroll
    for (int g = 0; g < G; ++g) { best[g] = LOWEST; at[g] = w0 + g - 1; blk[g] = -1; qp[g] = INFINITY; }
    P = __fadd_rn(P, px[t * S]);  // row w0 - 1: the first window of width w0, P[w0] - P[0]
    const float p_first = P;
    {
        const float v = __fsub_rn(P, 0.f);
        if (v > best[0]) { best[0] = v; at[0] = w0 - 1; }
    }
    qp[G - 1] = 0.f;  // Q at row w0 - 1
    float Q = 0.f;
    for (int64_t r0 = w0; r0 < n; r0 += G) {
        float c[G], l[G], qc[G], m[G];
#pragma unroll
        for (int u = 0; u < G; ++u) {
            const bool in = r0 + u < n;
            c[u] = in ? px[(r0 + u) * S] : -INFINITY;
            l[u] = in ? px[(r0 + u - w0) * S] : 0.f;
        }
#pragma unroll
        for (int u = 0; u < G; ++u) {
            P = __fadd_rn(P, c[u]);
            Q = __fadd_rn(Q, l[u]);
            qc[u] = Q;
            const int r = (int)r0 + u;
#pragma unroll
            for (int g = 0; g < G; ++g) {
                const float v = __fsub_rn(P, u >= g ? qc[u - g] : qp[G + u - g]);
                if (TWO_PASS) m[g] = u == 0 ? v : fmaxf(m[g], v);
                else if (v > best[g]) { best[g] = v; at[g] = r; }
            }
        }
        if (TWO_PASS) {
#pragma unroll
            for (int g = 0; g < G; ++g)
                if (m[g] > best[g]) { best[g] = m[g]; blk[g] = (int)r0; }
        }
#pragma unroll
        for (int u = 0; u < G; ++u) qp[u] = qc[u];
    }
    if (TWO_PASS) {
        int last = -1;  // the last block to visit
#pragma unroll
        for (int g = 0; g < G; ++g) last = max(last, blk[g]);
        P = p_first;
        Q = 0.f;
#pragma unroll
        for (int g = 0; g < G; ++g) qp[g] = INFINITY;
        qp[G - 1] = 0.f;
        for (int64_t r0 = w0; __any_sync(0xffffffffu, r0 <= last); r0 += G) {
            float c[G], l[G], qc[G], pr[G];
#pragma unroll
            for (int u = 0; u < G; ++u) {
                const bool in = r0 + u < n && r0 <= last;
                c[u] = in ? px[(r0 + u) * S] : -INFINITY;
                l[u] = in ? px[(r0 + u - w0) * S] : 0.f;
            }
#pragma unroll
            for (int u = 0; u < G; ++u) {
                P = __fadd_rn(P, c[u]);
                Q = __fadd_rn(Q, l[u]);
                qc[u] = Q;
                pr[u] = P;
            }
#pragma unroll
            for (int g = 0; g < G; ++g) {
                const bool mine = blk[g] == (int)r0;
                if (__any_sync(0xffffffffu, mine)) {
                    int a = at[g];
#pragma unroll
                    for (int u = G - 1; u >= 0; --u)
                        if (mine && __fsub_rn(pr[u], u >= g ? qc[u - g] : qp[G + u - g]) == best[g]) a = (int)r0 + u;
                    at[g] = a;
                }
            }
#pragma unroll
            for (int u = 0; u < G; ++u) qp[u] = qc[u];
        }
    }
    double top = (double)LOWEST;
    int tw = 0, ts = 0;
#pragma unroll
    for (int g = 0; g < G; ++g) {
        const int w = w0 + g;
        if (w <= whi) {
            const double v = (double)best[g] * (1.0 / sqrt((double)w));
            if (v > top) { top = v; tw = w; ts = at[g] + 1 - w; }
        }
    }
    gtop[(int64_t)gi * S + s] = top;
    gw[(int64_t)gi * S + s] = tw;
    gs[(int64_t)gi * S + s] = ts;
}

// per stream, the bank's result from the groups' bests, in width order (strictly greater)
__global__ void prefix_run_select_kernel(int64_t S, int ng, const double* __restrict__ gtop, const int* __restrict__ gw,
                                         const int* __restrict__ gs, float* snr, int64_t* wout, int64_t* sout) {
    int64_t s = blockIdx.x * (int64_t)blockDim.x + threadIdx.x;
    if (s >= S) return;
    double top = (double)LOWEST;
    int64_t tw = 0, ts = 0;
    for (int g = 0; g < ng; ++g) {
        const double v = gtop[(int64_t)g * S + s];
        if (v > top) { top = v; tw = gw[(int64_t)g * S + s]; ts = gs[(int64_t)g * S + s]; }
    }
    snr[s] = (float)top;
    wout[s] = tw;
    sout[s] = ts;
}

// per stream, the bank's result from the per-width maxima, comparing in bank order (strictly greater)
__global__ void prefix_select_kernel(int64_t S, int64_t n, const float* __restrict__ best, const int* __restrict__ at,
                                     const int64_t* __restrict__ bank, const int* __restrict__ bank_j, int n_bank,
                                     float* snr, int64_t* wout, int64_t* sout) {
    int64_t s = blockIdx.x * (int64_t)blockDim.x + threadIdx.x;
    if (s >= S) return;
    double top = (double)LOWEST;
    int64_t tw = 0, ts = 0;
    for (int i = 0; i < n_bank; ++i) {
        int64_t wi = bank[i];
        if (wi < 1 || wi > n) continue;
        int j = bank_j[i];
        double v = (double)best[(int64_t)j * S + s] * (1.0 / sqrt((double)wi));
        if (v > top) { top = v; tw = wi; ts = at[(int64_t)j * S + s]; }
    }
    snr[s] = (float)top;
    wout[s] = tw;
    sout[s] = ts;
}

// Decimated power-of-two scan: level l holds the sums of aligned blocks of 2**l samples, each the sum
// of its two halves (left + right, as the CPU's pair sums); a level-l value is scored at once,
// value * inv[l] (float32), keeping per level the first maximum, and the levels are compared in order.
constexpr int MAX_LEVELS = 24;
template <int L, int64_t SC>
__global__ void decimate_scan_kernel(const float* __restrict__ x, int64_t n, int64_t S, int n_levels,
                                     const float* __restrict__ inv, float* snr, int64_t* wout, int64_t* sout) {
    int64_t s = blockIdx.x * (int64_t)blockDim.x + threadIdx.x;
    if (s >= S) return;
    float best[L], pend[L], sc[L];
    int at[L];
#pragma unroll
    for (int l = 0; l < L; ++l) { best[l] = LOWEST; at[l] = 0; pend[l] = 0.f; sc[l] = inv[l < n_levels ? l : 0]; }
    for_rows<SC>(x, n, S, s, [&](int64_t t, float v) {
        if (v > best[0]) { best[0] = v; at[0] = (int)t; }
        int64_t j = t;  // index of v at the level being completed
#pragma unroll
        for (int l = 1; l < L; ++l) {
            if (l >= n_levels) break;
            if ((j & 1) == 0) { pend[l - 1] = v; break; }
            v = __fadd_rn(pend[l - 1], v);
            j >>= 1;
            float sv = __fmul_rn(v, sc[l]);
            if (sv > best[l]) { best[l] = sv; at[l] = (int)(j << l); }
        }
    });
    float top = LOWEST;
    int tl = -1;
#pragma unroll
    for (int l = 0; l < L; ++l)
        if (l < n_levels && best[l] > top) { top = best[l]; tl = l; }
    snr[s] = top;
    wout[s] = tl < 0 ? 0 : (int64_t)1 << tl;
    sout[s] = tl < 0 ? 0 : at[tl];
}

// ---------------------------------------------------------------------------------------- gate
// The Kadane bound gate (kadane_core.core.kadane_gate_snr) on one stream: value-only Kadane at `bias`;
// at every end whose running sum reaches `cut`, every width 1 .. min(wmax, t + 1) is scored (float64
// sums from the end backwards, times inv_sqrt[w]) and the first best kept.
template <int64_t SC>
__device__ __noinline__ void gate_stream(const float* __restrict__ x, int64_t n, int64_t S, int64_t s, float bias, float cut,
                            int wmax, const double* __restrict__ inv_sqrt, float* snr, int64_t* wout, int64_t* sout,
                            int64_t* nflag) {
    float c = 0.f;
    double best = -DBL_MAX;
    int bw = 0, bs = 0;
    int64_t flags = 0;
    for_rows<SC>(x, n, S, s, [&](int64_t t, float v) {
        c = __fadd_rn(c, __fsub_rn(v, bias));
        if (c >= cut) {
            ++flags;
            double total = 0.0;
            int top = (int)min((int64_t)wmax, t + 1);
            for (int w = 1; w <= top; ++w) {
                total += (double)x[(t - w + 1) * S + s];
                double val = total * inv_sqrt[w];
                if (val > best) { best = val; bw = w; bs = (int)(t - w + 1); }
            }
        }
        if (!(c >= 0.f)) c = 0.f;  // below zero or NaN: a NaN ends the run
    });
    snr[s] = bw == 0 ? LOWEST : (float)best;
    wout[s] = bw;
    sout[s] = bs;
    nflag[s] = flags;
}

template <int64_t SC>
__global__ void gate_kernel(const float* __restrict__ x, int64_t n, int64_t S, float bias, float cut, int wmax,
                            const double* __restrict__ inv_sqrt, float* snr, int64_t* wout, int64_t* sout,
                            int64_t* nflag) {
    int64_t s = blockIdx.x * (int64_t)blockDim.x + threadIdx.x;
    if (s < S) gate_stream<SC>(x, n, S, s, bias, cut, wmax, inv_sqrt, snr, wout, sout, nflag);
}

// The gate in three steps, so a flagged end does not stall its warp. (1) The pass: value-only Kadane;
// every end whose running sum reaches the cut is appended to a per-stream linked list (slot from a
// global counter; `next` links back to the stream's previous head). (2) One thread per flagged end
// scores widths 1 .. min(wmax, t + 1) exactly as gate_kernel. (3) Per stream, the best over its ends,
// the earliest end on a tie (the order in which gate_kernel would have met them).
struct Flag { int64_t s; int t; int next; double best; int w; };

template <int64_t SC>
__global__ void gate_pass_kernel(const float* __restrict__ x, int64_t n, int64_t S, float bias, float cut, Flag* flags,
                                 int* count, int capacity, int* head) {
    int64_t s = blockIdx.x * (int64_t)blockDim.x + threadIdx.x;
    if (s >= S) return;
    float c = 0.f;
    int h = -1;
    for_rows<SC>(x, n, S, s, [&](int64_t t, float v) {
        c = __fadd_rn(c, __fsub_rn(v, bias));
        if (c >= cut) {
            int k = atomicAdd(count, 1);
            if (k < capacity) { flags[k].s = s; flags[k].t = (int)t; flags[k].next = h; h = k; }
        }
        if (!(c >= 0.f)) c = 0.f;  // below zero or NaN: a NaN ends the run
    });
    head[s] = h;
}

__global__ void gate_rescan_kernel(const float* __restrict__ x, int64_t S, int wmax, const double* __restrict__ inv_sqrt,
                                   Flag* flags, const int* count, int capacity) {
    int total = min(*count, capacity);
    for (int k = blockIdx.x * blockDim.x + threadIdx.x; k < total; k += gridDim.x * blockDim.x) {
        const int64_t s = flags[k].s;
        const int t = flags[k].t;
        const int top = min(wmax, t + 1);
        double sum = 0.0, best = -DBL_MAX;
        int bw = 0;
        int w = 1;
        for (; w + 7 <= top; w += 8) {
            float v[8];
#pragma unroll
            for (int u = 0; u < 8; ++u) v[u] = x[(int64_t)(t - w - u + 1) * S + s];
#pragma unroll
            for (int u = 0; u < 8; ++u) {
                sum += (double)v[u];
                double val = sum * inv_sqrt[w + u];
                if (val > best) { best = val; bw = w + u; }
            }
        }
        for (; w <= top; ++w) {
            sum += (double)x[(int64_t)(t - w + 1) * S + s];
            double val = sum * inv_sqrt[w];
            if (val > best) { best = val; bw = w; }
        }
        flags[k].best = best;
        flags[k].w = bw;
    }
}

// (With more flagged ends than the list holds, every stream is rescanned by the one-kernel form.)
__global__ void gate_select_kernel(const float* __restrict__ x, int64_t n, int64_t S, float bias, float cut, int wmax,
                                   const double* __restrict__ inv_sqrt, const Flag* __restrict__ flags,
                                   const int* __restrict__ count, int capacity, const int* __restrict__ head,
                                   float* snr, int64_t* wout, int64_t* sout, int64_t* nflag) {
    int64_t s = blockIdx.x * (int64_t)blockDim.x + threadIdx.x;
    if (s >= S) return;
    if (*count > capacity) {
        gate_stream<0>(x, n, S, s, bias, cut, wmax, inv_sqrt, snr, wout, sout, nflag);
        return;
    }
    double best = -DBL_MAX;
    int bt = 0, bw = 0;
    int64_t cnt = 0;
    for (int k = head[s]; k >= 0; k = flags[k].next) {  // ends from the last to the first
        ++cnt;
        const Flag& f = flags[k];
        if (f.w > 0 && (f.best > best || (f.best == best && f.t < bt))) { best = f.best; bt = f.t; bw = f.w; }
    }
    snr[s] = bw == 0 ? LOWEST : (float)best;
    wout[s] = bw;
    sout[s] = bw == 0 ? 0 : bt - bw + 1;
    nflag[s] = cnt;
}

// ---------------------------------------------------------------------------------------- reading
// The read the searches cannot avoid, in the searches' own pattern: each thread adds its stream.
template <int64_t SC>
__global__ void read_streams_kernel(const float* __restrict__ x, int64_t n, int64_t S, float* out) {
    int64_t s = blockIdx.x * (int64_t)blockDim.x + threadIdx.x;
    if (s >= S) return;
    float a = 0.f;
    for_rows<SC>(x, n, S, s, [&](int64_t, float v) { a = __fadd_rn(a, v); });
    out[s] = a;
}

// The fastest read of the block: grid-stride float4 loads, eight in flight per thread.
__global__ void read_bulk_kernel(const float4* __restrict__ x, int64_t n4, float* out) {
    int64_t i = blockIdx.x * (int64_t)blockDim.x + threadIdx.x;
    int64_t stride = (int64_t)gridDim.x * blockDim.x;
    float a = 0.f;
    for (; i + 7 * stride < n4; i += 8 * stride) {
        float4 v[8];
#pragma unroll
        for (int k = 0; k < 8; ++k) v[k] = x[i + k * stride];
#pragma unroll
        for (int k = 0; k < 8; ++k) a += v[k].x + v[k].y + v[k].z + v[k].w;
    }
    for (; i < n4; i += stride) { float4 v = x[i]; a += v.x + v.y + v.z + v.w; }
    out[blockIdx.x * (int64_t)blockDim.x + threadIdx.x] = a;
}

}  // namespace kc
