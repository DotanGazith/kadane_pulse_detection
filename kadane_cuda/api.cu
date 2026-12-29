// C ABI for kadane_core.cuda (ctypes): host blocks in, host results out; each call copies the block to
// the device, runs the search and copies the per-stream results back. Return codes as launch.cuh, and
// 10 + the CUDA error code on a CUDA failure.
#include <cstdint>
#include <cuda_runtime.h>
#include "launch.cuh"

namespace {
struct Dev {
    float* x = nullptr;
    float* snr = nullptr;
    int64_t *w = nullptr, *st = nullptr, *nf = nullptr;
    int64_t S = 0;
    Dev(const float* xh, int64_t n, int64_t S_) : S(S_) {
        size_t bytes = (size_t)n * S * sizeof(float);
        cudaMalloc(&x, bytes > 0 ? bytes : 4);
        if (bytes) cudaMemcpy(x, xh, bytes, cudaMemcpyHostToDevice);
        cudaMalloc(&snr, (S > 0 ? S : 1) * sizeof(float));
        cudaMalloc(&w, (S > 0 ? S : 1) * sizeof(int64_t));
        cudaMalloc(&st, (S > 0 ? S : 1) * sizeof(int64_t));
        cudaMalloc(&nf, (S > 0 ? S : 1) * sizeof(int64_t));
    }
    int finish(int code, float* snr_h, int64_t* w_h, int64_t* st_h, int64_t* nf_h = nullptr) {
        cudaError_t e = cudaDeviceSynchronize();
        if (code == 0 && e == cudaSuccess && S > 0) {
            cudaMemcpy(snr_h, snr, S * sizeof(float), cudaMemcpyDeviceToHost);
            cudaMemcpy(w_h, w, S * sizeof(int64_t), cudaMemcpyDeviceToHost);
            cudaMemcpy(st_h, st, S * sizeof(int64_t), cudaMemcpyDeviceToHost);
            if (nf_h) cudaMemcpy(nf_h, nf, S * sizeof(int64_t), cudaMemcpyDeviceToHost);
            e = cudaGetLastError();
        }
        return code ? code : (e == cudaSuccess ? 0 : 10 + (int)e);
    }
    ~Dev() { cudaFree(x); cudaFree(snr); cudaFree(w); cudaFree(st); cudaFree(nf); }
};
}  // namespace

extern "C" {

int kc_kadane_bank(const float* x, int64_t n, int64_t S, const float* biases, int64_t nb, float* snr, int64_t* w,
                   int64_t* st) {
    Dev d(x, n, S);
    return d.finish(kc::kadane_bank(d.x, n, S, biases, (int)nb, d.snr, d.w, d.st), snr, w, st);
}

int kc_kadane_decimate(const float* x, int64_t n, int64_t S, double bias, double dbias, int64_t factor, float* snr,
                       int64_t* w, int64_t* st) {
    Dev d(x, n, S);
    return d.finish(kc::kadane_decimate(d.x, n, S, bias, dbias, factor, d.snr, d.w, d.st), snr, w, st);
}

int kc_prefix_bank(const float* x, int64_t n, int64_t S, const int64_t* widths, int64_t nw, float* snr, int64_t* w,
                   int64_t* st) {
    Dev d(x, n, S);
    return d.finish(kc::prefix_bank(d.x, n, S, widths, (int)nw, d.snr, d.w, d.st), snr, w, st);
}

int kc_decimate_scan(const float* x, int64_t n, int64_t S, int64_t max_width, float* snr, int64_t* w, int64_t* st) {
    Dev d(x, n, S);
    return d.finish(kc::decimate_scan(d.x, n, S, max_width, d.snr, d.w, d.st), snr, w, st);
}

int kc_kadane_gate(const float* x, int64_t n, int64_t S, float bias, double threshold, int64_t max_width, float* snr,
                   int64_t* w, int64_t* st, int64_t* nflag) {
    Dev d(x, n, S);
    return d.finish(kc::kadane_gate(d.x, n, S, bias, threshold, max_width, d.snr, d.w, d.st, d.nf), snr, w, st, nflag);
}

float kc_gate_cut(float bias, double threshold, int64_t max_width) { return kc::gate_cut(bias, threshold, max_width); }

}  // extern "C"
