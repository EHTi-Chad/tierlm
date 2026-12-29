// ramx_bus2: does a copy from pinned RAM slow down while the card computes, and does it depend on the kind of kernel and the size of a piece?
// (ramx_bus.cu's test 3 showed 41 -> 26 GB/s beside a memory-bound kernel.) Standalone; no engine code. ramx_bus.bat OUTDIR 2 builds and runs it.
#include <cuda_runtime.h>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <atomic>
#include <thread>
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::printf("CUDA error %s at line %d\n", cudaGetErrorString(e_), __LINE__); return 1; } } while (0)
// memory-bound: every thread walks its share of 1 GB
__global__ void k_mem(const float * a, float * b, size_t n) {
    const size_t i0 = (size_t) blockIdx.x * blockDim.x + threadIdx.x, step = (size_t) gridDim.x * blockDim.x;
    for (size_t i = i0; i < n; i += step) b[i] = a[i] * 1.0001f + b[i];
}
// arithmetic-bound: registers only, one write a thread
__global__ void k_math(float * out, int iters) {
    float x = 1.0f + threadIdx.x * 1e-3f;
    for (int i = 0; i < iters; ++i) x = x * 1.000001f + 1e-7f;
    out[blockIdx.x * blockDim.x + threadIdx.x] = x;
}
int main() {
    const size_t GB = 1ull << 30, SRC = 4 * GB, RING = 384ull << 20, TOTAL = 4 * GB;
    uint8_t * h = nullptr, * d = nullptr; float * a = nullptr, * b = nullptr, * o = nullptr;
    CK(cudaHostAlloc((void **) &h, SRC, cudaHostAllocDefault)); CK(cudaMalloc((void **) &d, RING));
    const size_t n = GB / 8;
    CK(cudaMalloc((void **) &a, n * 4)); CK(cudaMalloc((void **) &b, n * 4)); CK(cudaMalloc((void **) &o, 4096 * 256 * 4));
    for (size_t i = 0; i < SRC; i += 4096) h[i] = (uint8_t) (i >> 12);
    cudaStream_t sc, sk;
    CK(cudaStreamCreateWithFlags(&sc, cudaStreamNonBlocking)); CK(cudaStreamCreateWithFlags(&sk, cudaStreamNonBlocking));
    CK(cudaMemsetAsync(a, 0, n * 4, sk)); CK(cudaMemsetAsync(b, 0, n * 4, sk)); CK(cudaStreamSynchronize(sk));
    CK(cudaMemcpyAsync(d, h, RING, cudaMemcpyHostToDevice, sc)); CK(cudaStreamSynchronize(sc));
    auto pieces = [&](size_t piece) -> int {
        size_t src = 0, dst = 0;
        for (size_t done = 0; done < TOTAL; done += piece) {
            if (cudaMemcpyAsync(d + dst, h + src, piece, cudaMemcpyHostToDevice, sc) != cudaSuccess) return 1;
            src = (src + 7 * piece + 1234567) % (SRC - piece); dst += piece; if (dst + piece > RING) dst = 0;
        }
        return 0;
    };
    for (int kind = 0; kind < 3; ++kind) {              // 0 memory-bound, 1 arithmetic, 2 many small launches (memory-bound, 1/16 of the work each)
        auto kern = [&](int reps) { for (int i = 0; i < reps; ++i) { if (kind == 0) k_mem<<<4096, 256, 0, sk>>>(a, b, n); else if (kind == 1) k_math<<<4096, 256, 0, sk>>>(o, 20000); else for (int j = 0; j < 16; ++j) k_mem<<<4096, 256, 0, sk>>>(a, b, n / 16); } };
        const char * name[3] = {"memory-bound kernel", "arithmetic kernel", "small memory-bound launches"};
        kern(5); CK(cudaStreamSynchronize(sk));
        double t = now(); kern(20); CK(cudaStreamSynchronize(sk));
        const double one = (now() - t) * 1e3 / 20;
        for (size_t piece : {(size_t) 576 << 10, (size_t) 8 << 20, (size_t) 64 << 20}) {
            t = now(); if (pieces(piece)) return 1; CK(cudaStreamSynchronize(sc));
            const double c_alone = now() - t;
            const int reps = (int) (c_alone * 1e3 * 3 / one) + 4;     // (the kernels outlast the copy)
            t = now(); kern(reps);
            if (pieces(piece)) return 1;
            const double tq = now();
            CK(cudaStreamSynchronize(sc));
            const double c_with = now() - t;
            CK(cudaStreamSynchronize(sk));
            const double k_with = (now() - t) * 1e3 / reps;
            std::printf("%-28s %.2f ms a launch alone; pieces of %5zu KB: copy alone %.1f GB/s, beside it %.1f GB/s (calls queued in %.0f ms), the kernel then %.2f ms a launch on average\n",
                        name[kind], one, piece >> 10, TOTAL / c_alone / 1e9, TOTAL / c_with / 1e9, (tq - t) * 1e3, k_with);
        }
    }
    // the same with the launches made by another thread while this one queues the copies (the timing above counts the time the launches themselves
    // take to queue, which spoils its "small launches" rows): small memory-bound launches, as a prompt's thousands of kernels
    for (size_t piece : {(size_t) 576 << 10, (size_t) 8 << 20, (size_t) 64 << 20}) {
        double t = now(); if (pieces(piece)) return 1; CK(cudaStreamSynchronize(sc));
        const double c_alone = now() - t;
        std::atomic<bool> stop{false}; std::atomic<long> launched{0};
        std::thread th([&] { while (!stop.load()) { for (int j = 0; j < 64; ++j) k_mem<<<4096, 256, 0, sk>>>(a, b, n / 16); launched += 64; cudaStreamSynchronize(sk); } });
        while (launched.load() < 128) std::this_thread::yield();
        const long l0 = launched.load();
        t = now(); if (pieces(piece)) return 1;
        const double tq = now();
        CK(cudaStreamSynchronize(sc));
        const double c_with = now() - t; const long l1 = launched.load();
        stop = true; th.join();
        std::printf("beside launches from another thread: pieces of %5zu KB: copy alone %.1f GB/s, beside %.1f GB/s (calls queued in %.0f ms); %.2f ms a launch meanwhile (0.39 alone)\n",
                    piece >> 10, TOTAL / c_alone / 1e9, TOTAL / c_with / 1e9, (tq - t) * 1e3, c_with * 1e3 / (double) (l1 - l0 > 0 ? l1 - l0 : 1));
    }
    return 0;
}
