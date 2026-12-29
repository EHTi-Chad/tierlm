// ramx_stage: how fast does ordinary (not page-locked) RAM reach the card through page-locked staging buffers filled by helper threads?
// Standalone; no engine code. The source is 6 GB of ordinary RAM, read in scattered pieces as a prompt's experts are.
//   0  straight from ordinary RAM, one cudaMemcpyAsync of 64 MB at a time (what the engine does without staging)
//   1  n threads, each: wait for one of B staging buffers of S MB, memcpy into it, queue its copy to the card
//      (n = 1, 2, 4, 6, 8; S = 16 and 4; plain memcpy, and memcpy in steps of 16 KB)
//   2  the same while the 6 GB also cross from a page-locked block at the same time on a second queue (what is left for each)
// ramx_stage.bat OUTDIR builds and runs it. Uses the card for about 40 s and 9 GB of RAM.
#include <cuda_runtime.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <mutex>
#include <thread>
#include <vector>

static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::printf("CUDA error %s at line %d\n", cudaGetErrorString(e_), __LINE__); return 1; } } while (0)

int main() {
    const size_t GB = 1ull << 30, SRC = 6 * GB, RING = 384ull << 20, TOTAL = 6 * GB;
    uint8_t * src = (uint8_t *) std::malloc(SRC), * d = nullptr;
    if (!src) { std::printf("no RAM\n"); return 1; }
    for (size_t i = 0; i < SRC; i += 4096) src[i] = (uint8_t) (i >> 12);     // (every page there)
    CK(cudaMalloc((void **) &d, RING));
    cudaStream_t cs, c2;
    CK(cudaStreamCreateWithFlags(&cs, cudaStreamNonBlocking)); CK(cudaStreamCreateWithFlags(&c2, cudaStreamNonBlocking));
    {
        const double t = now();
        for (size_t o = 0; o < TOTAL; o += 64u << 20) CK(cudaMemcpyAsync(d, src + o, 64u << 20, cudaMemcpyHostToDevice, cs));
        const double tq = now();
        CK(cudaStreamSynchronize(cs));
        std::printf("0 straight from ordinary RAM, 64 MB pieces: %.1f GB/s (the calls themselves took %.0f of %.0f ms)\n", TOTAL / (now() - t) / 1e9, (tq - t) * 1e3, (now() - t) * 1e3);
    }
    const int NB = 32;
    const size_t SMAX = 16u << 20;
    uint8_t * stage = nullptr;
    CK(cudaHostAlloc((void **) &stage, NB * SMAX, cudaHostAllocDefault));
    std::memset(stage, 1, NB * SMAX);
    cudaEvent_t ev[NB];
    for (auto & e : ev) CK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
    uint8_t * locked = nullptr;
    const bool have_locked = cudaHostAlloc((void **) &locked, 2 * GB, cudaHostAllocDefault) == cudaSuccess;
    if (have_locked) std::memset(locked, 2, 2 * GB); else (void) cudaGetLastError();

    // one run: n threads, nb buffers of S bytes, steps: bytes a memcpy call (0: one call)
    auto run = [&](int n, int nb, size_t S, size_t steps, bool beside, double & other) -> double {
        std::mutex mu;
        std::deque<int> free_b;
        for (int i = 0; i < nb; ++i) free_b.push_back(i);
        std::condition_variable cv;
        std::atomic<size_t> next{0};
        const size_t chunks = TOTAL / S;
        std::atomic<bool> bad{false};
        const double t0 = now();
        std::vector<std::thread> th;
        for (int t = 0; t < n; ++t) th.emplace_back([&] {
            for (size_t c; (c = next.fetch_add(1)) < chunks;) {
                int b;
                { std::unique_lock<std::mutex> g(mu); cv.wait(g, [&] { return !free_b.empty(); }); b = free_b.front(); free_b.pop_front(); }
                if (cudaEventSynchronize(ev[b]) != cudaSuccess) bad = true;
                const uint8_t * from = src + (c * 7 * S + 1234567 * (c % 13)) % (SRC - S);
                uint8_t * to = stage + (size_t) b * SMAX;
                if (!steps) std::memcpy(to, from, S);
                else for (size_t o = 0; o < S; o += steps) std::memcpy(to + o, from + o, std::min(steps, S - o));
                if (cudaMemcpyAsync(d + (c * S) % (RING - S + 1) / 4096 * 4096, to, S, cudaMemcpyHostToDevice, cs) != cudaSuccess || cudaEventRecord(ev[b], cs) != cudaSuccess) bad = true;
                { std::lock_guard<std::mutex> g(mu); free_b.push_back(b); }
                cv.notify_one();
            }
        });
        double t_other = 0;
        if (beside && have_locked) {
            const double t = now();
            for (size_t o = 0; o < TOTAL; o += 64u << 20) cudaMemcpyAsync(d, locked + o % (2 * GB), 64u << 20, cudaMemcpyHostToDevice, c2);
            cudaStreamSynchronize(c2);
            t_other = now() - t;
        }
        for (auto & t : th) t.join();
        cudaStreamSynchronize(cs);
        const double g = TOTAL / (now() - t0) / 1e9;
        other = t_other > 0 ? TOTAL / t_other / 1e9 : 0;
        return bad ? -1 : g;
    };
    double o = 0;
    for (size_t S : {(size_t) 16 << 20, (size_t) 4 << 20})
        for (size_t steps : {(size_t) 0, (size_t) 16384})
            for (int n : {1, 2, 4, 6, 8}) {
                const int nb = S == SMAX ? 8 : 32;
                double best = 0;
                for (int r = 0; r < 2; ++r) best = std::max(best, run(n, nb, S, steps, false, o));
                std::printf("1 %d threads, %d buffers of %zu MB, memcpy %s: %.1f GB/s\n", n, nb, S >> 20, steps ? "in 16 KB steps" : "in one call", best);
            }
    for (int nb : {4, 16, 32}) { const double g = run(4, nb, SMAX, 0, false, o); std::printf("1 4 threads, %d buffers of 16 MB, one call: %.1f GB/s\n", nb, g); }
    if (have_locked) for (int n : {2, 4, 6}) {
        const double g = run(n, 8, SMAX, 0, true, o);
        std::printf("2 %d threads, 8 buffers of 16 MB, beside a copy from page-locked RAM: staged %.1f GB/s, page-locked %.1f GB/s\n", n, g, o);
    }
    return 0;
}
