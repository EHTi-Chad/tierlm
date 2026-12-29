// ramx_bus: how fast does pinned RAM reach the card, in the shapes the prompt reader's expert copies have? Standalone; no engine code.
//   1  bursts of 256 MB (the link's top)
//   2  2 GB in pieces of 64 KB .. 64 MB from scattered places of a 4 GB pinned block into a 384 MB ring on the card (one cudaMemcpyAsync a piece)
//   3  the same at 576 KB (one expert part of Qwen4 NVFP4) while a kernel on another stream reads and writes 1 GB over and over:
//      what the copy loses, what the kernel loses
//   4  two copy streams at once
//   5  from pageable RAM
//   6  the processor: memcpy of 4 GB with 1, 4, 8 threads (what RAM can give), and 8 threads beside a copy to the card
// ramx_bus.bat OUTDIR builds and runs it. Uses the card for about 20 s and 5 GB of RAM.
#include <cuda_runtime.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::printf("CUDA error %s at line %d\n", cudaGetErrorString(e_), __LINE__); return 1; } } while (0)

__global__ void k_busy(const float * a, float * b, size_t n) {
    const size_t i0 = (size_t) blockIdx.x * blockDim.x + threadIdx.x, step = (size_t) gridDim.x * blockDim.x;
    for (size_t i = i0; i < n; i += step) b[i] = a[i] * 1.0001f + b[i];
}

int main() {
    const size_t GB = 1ull << 30, SRC = 4 * GB, RING = 384ull << 20, TOTAL = 2 * GB;
    uint8_t * h = nullptr, * d = nullptr;
    CK(cudaHostAlloc((void **) &h, SRC, cudaHostAllocDefault));
    CK(cudaMalloc((void **) &d, RING));
    for (size_t i = 0; i < SRC; i += 4096) h[i] = (uint8_t) (i >> 12);       // (every page there)
    cudaStream_t s1, s2, sk;
    CK(cudaStreamCreateWithFlags(&s1, cudaStreamNonBlocking)); CK(cudaStreamCreateWithFlags(&s2, cudaStreamNonBlocking)); CK(cudaStreamCreateWithFlags(&sk, cudaStreamNonBlocking));
    CK(cudaMemcpyAsync(d, h, RING, cudaMemcpyHostToDevice, s1)); CK(cudaStreamSynchronize(s1));

    // 1
    std::printf("1 bursts of 256 MB, GB/s:");
    double best = 0;
    for (int r = 0; r < 12; ++r) {
        const double t = now();
        CK(cudaMemcpyAsync(d, h + (size_t) r * (256u << 20), 256u << 20, cudaMemcpyHostToDevice, s1)); CK(cudaStreamSynchronize(s1));
        const double g = (256u << 20) / (now() - t) / 1e9;
        best = std::max(best, g);
        std::printf(" %.1f", g);
    }
    std::printf("  best %.1f\n", best);

    // scattered pieces: source places by a fixed stride through the block, ring places one after another
    auto pieces = [&](size_t piece, cudaStream_t st, size_t total, size_t salt) -> int {
        size_t src = salt % (SRC - piece), dst = 0;
        for (size_t done = 0; done < total; done += piece) {
            if (cudaMemcpyAsync(d + dst, h + src, piece, cudaMemcpyHostToDevice, st) != cudaSuccess) return 1;
            src = (src + 7 * piece + 1234567) % (SRC - piece);
            dst += piece; if (dst + piece > RING) dst = 0;
        }
        return 0;
    };
    // 2
    for (size_t piece : {(size_t) 64 << 10, (size_t) 256 << 10, (size_t) 576 << 10, (size_t) 1 << 20, (size_t) 4 << 20, (size_t) 16 << 20, (size_t) 64 << 20}) {
        double b2 = 0, queued = 0;
        for (int r = 0; r < 3; ++r) {
            const double t = now();
            if (pieces(piece, s1, TOTAL, (size_t) r * 999983)) { std::printf("copy failed\n"); return 1; }
            const double tq = now();
            CK(cudaStreamSynchronize(s1));
            const double g = TOTAL / (now() - t) / 1e9;
            if (g > b2) { b2 = g; queued = (tq - t) * 1e3; }
        }
        std::printf("2 pieces of %6zu KB: %.1f GB/s (best of 3; queueing the calls took %.1f ms of %.1f, %.1f us a call)\n", piece >> 10, b2, queued, TOTAL / b2 / 1e6, queued * 1e3 / (TOTAL / piece));
    }

    // 3
    {
        const size_t n = GB / 8;                         // two float arrays of 0.5 GB
        float * a = nullptr, * b = nullptr;
        if (cudaMalloc((void **) &a, n * 4) == cudaSuccess && cudaMalloc((void **) &b, n * 4) == cudaSuccess) {
            CK(cudaMemsetAsync(a, 0, n * 4, sk)); CK(cudaMemsetAsync(b, 0, n * 4, sk)); CK(cudaStreamSynchronize(sk));
            const int reps = 40;
            auto kern = [&]() { for (int i = 0; i < reps; ++i) k_busy<<<4096, 256, 0, sk>>>(a, b, n); };
            double t = now(); kern(); CK(cudaStreamSynchronize(sk));
            t = now(); kern(); CK(cudaStreamSynchronize(sk));
            const double k_alone = (now() - t) * 1e3;
            t = now();
            if (pieces((size_t) 576 << 10, s1, TOTAL, 5)) return 1;
            CK(cudaStreamSynchronize(s1));
            const double c_alone = (now() - t) * 1e3;
            t = now(); kern();
            if (pieces((size_t) 576 << 10, s1, TOTAL, 5)) return 1;
            CK(cudaStreamSynchronize(s1));
            const double c_with = (now() - t) * 1e3;
            CK(cudaStreamSynchronize(sk));
            const double k_with = (now() - t) * 1e3;
            std::printf("3 a memory-bound kernel (%d passes over 1 GB) alone %.1f ms; 2 GB in 576 KB pieces alone %.1f ms (%.1f GB/s); together: copy %.1f ms (%.1f GB/s), kernel %.1f ms\n",
                        reps, k_alone, c_alone, TOTAL / c_alone / 1e6, c_with, TOTAL / c_with / 1e6, k_with);
            cudaFree(a); cudaFree(b);
        } else std::printf("3 skipped: no room on the card\n");
    }
    // 4
    {
        uint8_t * d2 = nullptr;
        if (cudaMalloc((void **) &d2, RING) == cudaSuccess) {
            const double t = now();
            size_t src = 0, dst = 0; const size_t piece = (size_t) 576 << 10;
            for (size_t done = 0; done < TOTAL; done += 2 * piece) {
                CK(cudaMemcpyAsync(d + dst, h + src, piece, cudaMemcpyHostToDevice, s1));
                CK(cudaMemcpyAsync(d2 + dst, h + src + 2 * GB - piece, piece, cudaMemcpyHostToDevice, s2));
                src = (src + 7 * piece + 1234567) % (2 * GB - piece);
                dst += piece; if (dst + piece > RING) dst = 0;
            }
            CK(cudaStreamSynchronize(s1)); CK(cudaStreamSynchronize(s2));
            std::printf("4 two copy streams at once, 576 KB pieces: %.1f GB/s together\n", TOTAL / (now() - t) / 1e9);
            cudaFree(d2);
        }
    }
    // 5
    {
        std::vector<uint8_t> p(GB, 1);
        const double t = now();
        for (size_t o = 0; o + ((size_t) 64 << 20) <= GB; o += (size_t) 64 << 20) CK(cudaMemcpyAsync(d, p.data() + o, (size_t) 64 << 20, cudaMemcpyHostToDevice, s1));
        CK(cudaStreamSynchronize(s1));
        std::printf("5 from pageable RAM, 64 MB pieces: %.1f GB/s\n", GB / (now() - t) / 1e9);
    }
    // 6
    {
        std::vector<uint8_t> dst(GB);
        std::memset(dst.data(), 0, GB);
        auto cpu = [&](int nt, double secs_min) {
            std::atomic<size_t> bytes{0};
            std::atomic<bool> stop{false};
            std::vector<std::thread> th;
            const size_t part = GB / 8;
            for (int t = 0; t < nt; ++t) th.emplace_back([&, t] {
                size_t src = (size_t) t * 400000007ull % (SRC - part);
                while (!stop.load()) { std::memcpy(dst.data() + (size_t) t * part, h + src, part); bytes += part; src = (src + part + 4096) % (SRC - part); }
            });
            const double t0 = now();
            std::this_thread::sleep_for(std::chrono::milliseconds((int) (secs_min * 1000)));
            stop = true;
            for (auto & x : th) x.join();
            return bytes.load() / (now() - t0) / 1e9;
        };
        for (int nt : {1, 4, 8}) std::printf("6 memcpy of 128 MB blocks, %d thread%s: %.1f GB/s read (and as much written)\n", nt, nt > 1 ? "s" : "", cpu(nt, 1.0));
        // reading only (a sum), what a processor expert does: 8 threads
        auto rd = [&](int nt, bool with_copy) {
            std::atomic<size_t> bytes{0};
            std::atomic<bool> stop{false};
            std::vector<std::thread> th;
            const size_t part = GB / 8;
            for (int t = 0; t < nt; ++t) th.emplace_back([&, t] {
                size_t src = (size_t) t * 400000007ull % (SRC - part);
                uint64_t s = 0;
                while (!stop.load()) { const uint64_t * q = (const uint64_t *) (h + (src & ~(size_t) 7)); for (size_t i = 0; i < part / 8; i += 1) s += q[i]; bytes += part; src = (src + part + 4096) % (SRC - part); }
                if (s == 42) std::printf(" ");
            });
            const double t0 = now();
            double cg = 0;
            if (with_copy) {
                const double t = now();
                for (int r = 0; r < 2; ++r) pieces((size_t) 576 << 10, s1, TOTAL, 77);
                cudaStreamSynchronize(s1);
                cg = 2.0 * TOTAL / (now() - t) / 1e9;
            } else std::this_thread::sleep_for(std::chrono::milliseconds(700));
            stop = true;
            for (auto & x : th) x.join();
            std::printf("6 reading RAM (64-bit sums), %d threads%s: %.1f GB/s%s", nt, with_copy ? " beside a copy to the card" : "", bytes.load() / (now() - t0) / 1e9, with_copy ? "" : "\n");
            if (with_copy) std::printf("; the copy: %.1f GB/s\n", cg);
        };
        rd(1, false); rd(8, false); rd(8, true); rd(4, true);
    }
    cudaFreeHost(h); cudaFree(d);
    return 0;
}
