// Time the CUDA searches on device-resident stream-interleaved blocks, for a linear fit T(N) = a + b N.
//
//   build/bench [--streams S] [--repeats R] [--n N ...] [--csv PATH] [--commit SHA] [--only M1,M2,...]
//
// One block of S streams x max(N) rows of unit Gaussian noise (seed 20261020) is copied to the device
// once; a cell (kernel, N) runs on its first N rows. Per pass every cell is visited in shuffled order;
// a cell warms up with one launch, then `reps` launches run back to back, each between two CUDA events
// (so a block of at most ~64 MB stays in the 96 MB L2 across them). The pass records the median and the
// minimum launch time. Rows are appended to the CSV in the schema plot_linear_fit.py reads.
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <functional>
#include <random>
#include <string>
#include <vector>
#include <cuda_runtime.h>
#include "launch.cuh"

#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { fprintf(stderr, "CUDA %s at %s:%d\n", \
    cudaGetErrorString(e), __FILE__, __LINE__); exit(1); } } while (0)

struct Cell { std::string method, label; double passes; std::function<void(int64_t)> run; };

int main(int argc, char** argv) {
    int64_t S = 16384;
    int repeats = 15;
    std::vector<int64_t> ns = {128, 192, 256, 384, 512, 768, 1024, 1536, 2048, 3072, 4096, 6144, 8192};
    std::string csv = "cuda_linear_fit_sweep.csv", commit = "unknown", only;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--streams") S = atoll(argv[++i]);
        else if (a == "--repeats") repeats = atoi(argv[++i]);
        else if (a == "--csv") csv = argv[++i];
        else if (a == "--commit") commit = argv[++i];
        else if (a == "--only") only = argv[++i];
        else if (a == "--n") { ns.clear(); while (i + 1 < argc && argv[i + 1][0] != '-') ns.push_back(atoll(argv[++i])); }
    }
    int64_t nmax = *std::max_element(ns.begin(), ns.end());
    cudaDeviceProp prop;
    CK(cudaGetDeviceProperties(&prop, 0));
    fprintf(stderr, "%s, %d SMs, L2 %d MB, block up to %.1f MB\n", prop.name, prop.multiProcessorCount,
            prop.l2CacheSize >> 20, S * nmax * 4.0 / (1 << 20));

    std::vector<float> host((size_t)S * nmax);
    std::mt19937_64 gen(20261020);
    std::normal_distribution<float> nd(0.f, 1.f);
    for (auto& v : host) v = nd(gen);
    float *x, *snr, *rd;
    int64_t *w, *st, *nf;
    CK(cudaMalloc(&x, host.size() * sizeof(float)));
    CK(cudaMemcpy(x, host.data(), host.size() * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMalloc(&snr, S * sizeof(float)));
    CK(cudaMalloc(&w, S * sizeof(int64_t)));
    CK(cudaMalloc(&st, S * sizeof(int64_t)));
    CK(cudaMalloc(&nf, S * sizeof(int64_t)));
    int bulk_threads = prop.multiProcessorCount * 1024;
    CK(cudaMalloc(&rd, std::max<int64_t>(S, bulk_threads) * sizeof(float)));

    const float K1[1] = {0.7894656f}, K2[2] = {1.9264452f, 0.6882237f};
    const int64_t P2[8] = {1, 2, 4, 8, 16, 32, 64, 128};
    const int64_t GEO[12] = {1, 2, 3, 4, 6, 9, 13, 19, 28, 42, 63, 94};
    const float gate_b = (float)(8.0 * (std::sqrt(128.0) - 1.0) / 127.0);
    std::vector<Cell> cells = {
        {"read_streams_cu", "Read, per-stream threads, CUDA", 1, [&](int64_t n) {
            KC_STRIDE_DISPATCH(S, (kc::read_streams_kernel<SC><<<kc::grid_of(S, 128), 128>>>(x, n, S, rd))); }},
        {"read_bulk_cu", "Read, bulk float4, CUDA", 1, [&](int64_t n) {
            kc::read_bulk_kernel<<<prop.multiProcessorCount * 4, 256>>>((const float4*)x, n * S / 4, rd); }},
        {"K1_cu", "Kadane K=1, CUDA", 1, [&](int64_t n) { kc::kadane_bank(x, n, S, K1, 1, snr, w, st); }},
        {"K2_cu", "Kadane K=2, CUDA", 2, [&](int64_t n) { kc::kadane_bank(x, n, S, K2, 2, snr, w, st); }},
        {"K1_decimate4_cu", "Decimated Kadane f=4, CUDA", 1.25, [&](int64_t n) {
            kc::kadane_decimate(x, n, S, 1.9264452, 1.2762797, 4, snr, w, st); }},
        {"power2_cu", "Power-of-two boxcar, CUDA", 8, [&](int64_t n) { kc::prefix_bank(x, n, S, P2, 8, snr, w, st); }},
        {"decimated_power2_cu", "Power-of-two boxcar, decimated, CUDA", 2, [&](int64_t n) {
            kc::decimate_scan(x, n, S, 128, snr, w, st); }},
        {"geometric1p5_cu", "Geometric boxcar, ratio 1.5, CUDA", 12, [&](int64_t n) {
            kc::prefix_bank(x, n, S, GEO, 12, snr, w, st); }},
        {"gate_cu", "Kadane bound gate, CUDA", 1, [&](int64_t n) {
            kc::kadane_gate(x, n, S, gate_b, 8.0, 128, snr, w, st, nf); }},
    };
    // the gate at W = 1024 (bias gate_bias(8, 1024)) and the dense banks of every width 1..128 and 1..1024
    static std::vector<int64_t> dense128(128), dense1024(1024);
    for (int i = 0; i < 1024; ++i) { dense1024[i] = i + 1; if (i < 128) dense128[i] = i + 1; }
    for (int wi = 0; wi < 2; ++wi) {
        const int64_t W = wi ? 1024 : 128;
        const std::string ws = std::to_string(W);
        if (W == 1024) {
            const float gb = 0.24242424964904785f;
            cells.push_back({"gate1024_cu", "Kadane bound gate, W=1024, CUDA", 1, [&, gb](int64_t n) {
                kc::kadane_gate(x, n, S, gb, 8.0, 1024, snr, w, st, nf); }});
        }
        cells.push_back({"dense" + ws + "_cu", "Dense boxcar 1.." + ws + ", CUDA", (double)W, [&, W](int64_t n) {
            kc::prefix_bank(x, n, S, W == 1024 ? dense1024.data() : dense128.data(), (int)W, snr, w, st); }});
    }

    char stamp[32];
    time_t now = time(nullptr);
    strftime(stamp, sizeof stamp, "%Y-%m-%dT%H:%M:%SZ", gmtime(&now));
    FILE* out = fopen(csv.c_str(), "a");
    fseek(out, 0, SEEK_END);
    if (ftell(out) == 0)
        fprintf(out, "timestamp,repo_commit,hardware,cpu_model,repeat,method,label,passes,n_streams,n_bins,reps,"
                     "seconds_per_call,seconds_min,ns_per_stream_sample,ns_per_stream_sample_min\n");

    cudaEvent_t ev[65];
    for (auto& event : ev) CK(cudaEventCreate(&event));
    std::vector<std::pair<int, int64_t>> order;
    for (int c = 0; c < (int)cells.size(); ++c)
        if (only.empty() || ("," + only + ",").find("," + cells[c].method + ",") != std::string::npos)
            for (int64_t n : ns) order.push_back({c, n});
    std::mt19937 shuffle_gen(1);
    for (int rep = 0; rep < repeats; ++rep) {
        std::shuffle(order.begin(), order.end(), shuffle_gen);
        for (auto [c, n] : order) {
            cells[c].run(n);  // warm up: the block's first N rows into L2
            CK(cudaDeviceSynchronize());
            int reps = 64;
            CK(cudaEventRecord(ev[0]));
            for (int r = 0; r < reps; ++r) {
                cells[c].run(n);
                CK(cudaEventRecord(ev[r + 1]));
            }
            CK(cudaEventSynchronize(ev[reps]));
            std::vector<double> t(reps);
            for (int r = 0; r < reps; ++r) {
                float ms;
                CK(cudaEventElapsedTime(&ms, ev[r], ev[r + 1]));
                t[r] = ms * 1e-3;
            }
            std::sort(t.begin(), t.end());
            double med = t[reps / 2], mn = t[0];
            double per = 1e9 / ((double)S * n);
            fprintf(out, "%s,%s,%s,%s,%d,%s,\"%s\",%g,%lld,%lld,%d,%.6g,%.6g,%.5g,%.5g\n", stamp, commit.c_str(),
                    "NVIDIA L40S (Wall-E)", prop.name, rep, cells[c].method.c_str(), cells[c].label.c_str(),
                    cells[c].passes, (long long)S, (long long)n, reps, med, mn, med * per, mn * per);
        }
        fflush(out);
        fprintf(stderr, "repeat %d/%d done\n", rep + 1, repeats);
    }
    fclose(out);
    CK(cudaGetLastError());
    return 0;
}
