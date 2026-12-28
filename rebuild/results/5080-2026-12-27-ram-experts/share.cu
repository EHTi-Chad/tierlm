// share.cu: can the card read RAM while the processor reads it too? A kernel copies experts from pinned memory into the card's; 7 threads read other pinned memory.
#include <cuda_runtime.h>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <thread>
#include <vector>
#include <algorithm>
#include <immintrin.h>
struct Pair16 { unsigned long long a, b; };
template<int L> __global__ void k_fetch(const uint4* __restrict__ src, uint4* __restrict__ dst, long long n) {   // L reads on their way a thread
    for (long long i = (long long) blockIdx.x * 128 * L + threadIdx.x; i < n; i += (long long) gridDim.x * 128 * L) {
        uint4 v[L];
#pragma unroll
        for (int q = 0; q < L; ++q) if (i + q * 128 < n) v[q] = src[i + q * 128];
#pragma unroll
        for (int q = 0; q < L; ++q) if (i + q * 128 < n) dst[i + q * 128] = v[q];
    }
}
static double now() { return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
int main() {
    const size_t EX = 1720320, N = 1200;                                  // an NVFP4 expert's bytes about; 2 GB of them
    char* h; if (cudaHostAlloc((void**)&h, EX * N, cudaHostAllocMapped)) return 1;
    memset(h, 1, EX * N);
    char* d; cudaMalloc((void**)&d, EX * 16); cudaStream_t s; cudaStreamCreate(&s);
    std::atomic<bool> stop{false}, on{false}; std::atomic<long long> read{0}; std::atomic<int> sink{0};
    std::vector<std::thread> th;
    for (int t = 0; t < 7; ++t) th.emplace_back([&, t] {
        size_t e = 600 + t * 80; __m256i acc = _mm256_setzero_si256();
        while (!stop) { if (!on) { _mm_pause(); continue; }
            const char* p = h + EX * e; for (size_t i = 0; i < EX; i += 128) { acc = _mm256_xor_si256(acc, _mm256_load_si256((__m256i*)(p + i))); acc = _mm256_xor_si256(acc, _mm256_load_si256((__m256i*)(p + i + 64))); }
            read += EX; e = 600 + (e - 600 + 7) % 600; }
        sink += _mm256_extract_epi32(acc, 0); });
    auto cpu = [&](double us) { on = true; read = 0; const double t = now(); while (now() - t < us) _mm_pause(); const double g = read / (now() - t) / 1000; on = false; return g; };
    printf("processor alone, 7 threads: %.1f GB/s\n", cpu(400000));
    size_t at = 0;
    for (int both = 0; both < 2; ++both) for (int kind = 0; kind < 5; ++kind) for (int m : {1, 4}) {
        std::vector<double> v; if (both) { on = true; } read = 0; const double T0 = now(); double busy = 0;
        for (int i = 0; i < 300; ++i) {
            const char* src = h + EX * at; at = (at + m) % 560; const long long n = (long long)(EX * m / 16);
            cudaStreamSynchronize(s); const double t = now();
            if (kind == 0) cudaMemcpyAsync(d, src, EX * m, cudaMemcpyHostToDevice, s);
            else if (kind == 1) k_fetch<4><<<336, 128, 0, s>>>((const uint4*)src, (uint4*)d, n);
            else if (kind == 2) k_fetch<8><<<336, 128, 0, s>>>((const uint4*)src, (uint4*)d, n);
            else if (kind == 3) k_fetch<8><<<672, 128, 0, s>>>((const uint4*)src, (uint4*)d, n);
            else k_fetch<16><<<672, 128, 0, s>>>((const uint4*)src, (uint4*)d, n);
            cudaStreamSynchronize(s); const double u = now() - t; v.push_back(u); busy += u;
        }
        const double c = read / (now() - T0) / 1000; on = false; std::sort(v.begin(), v.end());
        const char* nm[] = {"plain copy", "kernel 336x4", "kernel 336x8", "kernel 672x8", "kernel 672x16"};
        printf("%s%-14s %d expert(s): %6.1f us (middle), %5.1f GB/s", both ? "both:  " : "alone: ", nm[kind], m, v[150], EX * m / v[150] / 1000);
        if (both) printf("; processor %.1f GB/s beside it (card busy %.0f%%)", c, 100 * busy / (now() - T0)); printf("\n");
    }
    if (cudaGetLastError()) printf("CUDA error\n"); stop = true; for (auto& t : th) t.join(); return 0;
}
