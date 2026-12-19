// The MoE host mailbox's CPU side (see ggml.h, ggml_moe_mailbox): a worker thread that computes the picks that live in
// host RAM while the GPU goes on with the layer, so a split layer (its busiest experts in VRAM, the rest in RAM) costs
// no graph split, no copies through the scheduler and no thread wake-ups of the main CPU engine. (0.9.13)
//
// A job per split layer in the step's graph, made with the graph: the worker's own small CPU graph for that layer's RAM
// experts (the same function as the GPU path builds them with), its inputs in the mailbox. Each step the worker goes
// through the step's jobs in order: waits for the GPU's post, works out which picks are its own (the layer's RAM map),
// computes them (or writes zeros when every pick is in VRAM), puts the sum in the mailbox and says done.
#pragma once
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include <atomic>
#include <chrono>
#include <cstring>
#include <memory>
#include <thread>
#include <vector>
#if defined(_MSC_VER)
#include <intrin.h>
#elif defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#endif

namespace tierlm {

struct MoeJob {
    ggml_moe_mailbox* mb = nullptr;
    ggml_context* ctx = nullptr;        // the worker graph's tensors (no data of their own but the outputs, see galloc)
    ggml_cgraph* gf = nullptr;
    ggml_gallocr_t galloc = nullptr;
    ggml_tensor *ids_t = nullptr, *out_t = nullptr;
    const int32_t* map_cold = nullptr;  // each expert's place among the RAM experts (its "none" being `none`), or null: all
    int32_t none = -1;
    int n_tok = 0, n_used = 0, out_dim = 0;
    std::vector<int32_t> ids;           // the worker's picks (-1: not in RAM, skipped by the CPU kernel)
};

struct MoeJobs {
    std::vector<MoeJob> jobs;
    ~MoeJobs() {
        for (MoeJob& j : jobs) {
            if (j.galloc) ggml_gallocr_free(j.galloc);
            if (j.ctx) ggml_free(j.ctx);
        }
    }
};

static inline void moe_pause() {
#if defined(_MSC_VER) || defined(__x86_64__) || defined(__i386__)
    _mm_pause();
#endif
}

class MoeWorker {
public:
    explicit MoeWorker(ggml_backend_t cpu) : cpu_(cpu) { th_ = std::thread([this] { loop(); }); }
    ~MoeWorker() {
        stop_.store(true);
        if (th_.joinable()) th_.join();
    }
    ggml_backend_t backend() const { return cpu_; }
    // (profile: since the last take, the worker's time computing, waiting for posts, its jobs and those with no RAM picks)
    struct Stats { double busy_ms = 0, wait_ms = 0; int64_t jobs = 0, empty = 0; };
    Stats take_stats() {
        Stats s;
        s.busy_ms = busy_us_.exchange(0) / 1000.0; s.wait_ms = wait_us_.exchange(0) / 1000.0;
        s.jobs = jobs_n_.exchange(0); s.empty = empty_n_.exchange(0);
        return s;
    }
    // before a step's graph runs: the jobs it holds, in the order the GPU posts them
    void begin(MoeJobs* jobs) {
        jobs_ = jobs;
        fail_.store(false);
        gen_.fetch_add(1, std::memory_order_release);
    }
    // after it ran (the GPU waited for every job): false if a job wasn't answered in time. abort: the graph failed
    // (its posts may never come): the worker stops waiting for them.
    bool end(bool abort = false) {
        if (abort) abort_.store(true);
        const int g = gen_.load(std::memory_order_acquire);
        const auto t0 = std::chrono::steady_clock::now();
        while (fin_.load(std::memory_order_acquire) != g) {
            moe_pause();
            if (std::chrono::steady_clock::now() - t0 > std::chrono::seconds(10)) { fail_.store(true); break; }
        }
        abort_.store(false);
        bool ok = !fail_.load();
        if (jobs_) for (const MoeJob& j : jobs_->jobs) if (j.mb->failed) ok = false;
        return ok;
    }

private:
    void process(MoeJob& j) {
        ggml_moe_mailbox* mb = j.mb;
        char* base = (char*)mb;
        const int n = mb->n_tok, nu = j.n_used;
        const int32_t* sel = (const int32_t*)(base + ggml_moe_mailbox_ids_off(nu, mb->max_tok));
        bool any = false;
        for (int i = 0; i < n * nu; ++i) {
            int32_t id = sel[i];
            if (j.map_cold) { id = j.map_cold[id]; if (id == j.none) id = -1; }
            j.ids[i] = id;
            any |= id >= 0;
        }
        for (int i = n * nu; i < (int)j.ids.size(); ++i) j.ids[i] = -1;
        float* out = (float*)(base + ggml_moe_mailbox_out_off(nu, mb->max_tok, mb->x_dim));
        if (!any || n != j.n_tok) {
            empty_n_.fetch_add(1, std::memory_order_relaxed);
            std::memset(out, 0, sizeof(float) * (size_t)j.out_dim * n);
            if (n != j.n_tok) fail_.store(true);
            return;
        }
        ggml_backend_graph_compute(cpu_, j.gf);
        std::memcpy(out, j.out_t->data, sizeof(float) * (size_t)j.out_dim * n);
    }
    void loop() {
        int seen = 0;
        while (!stop_.load(std::memory_order_relaxed)) {
            const int g = gen_.load(std::memory_order_acquire);
            if (g == seen) {                             // between steps: spin a while, then let the core go
                for (int i = 0; i < 2000 && gen_.load(std::memory_order_acquire) == seen && !stop_.load(); ++i) moe_pause();
                if (gen_.load(std::memory_order_acquire) == seen) std::this_thread::yield();
                continue;
            }
            seen = g;
            MoeJobs* js = jobs_;
            for (MoeJob& j : js->jobs) {
                const auto t0 = std::chrono::steady_clock::now();
                bool posted = false;
                while (!stop_.load(std::memory_order_relaxed) && !abort_.load(std::memory_order_relaxed)) {
                    if (j.mb->posted != j.mb->done) { posted = true; break; }
                    moe_pause();
                    if (std::chrono::steady_clock::now() - t0 > std::chrono::seconds(10)) break;
                }
                if (!posted) { fail_.store(true); break; }
                std::atomic_thread_fence(std::memory_order_acquire);
                const auto t1 = std::chrono::steady_clock::now();
                process(j);
                const auto t2 = std::chrono::steady_clock::now();
                wait_us_.fetch_add(std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0).count(), std::memory_order_relaxed);
                busy_us_.fetch_add(std::chrono::duration_cast<std::chrono::microseconds>(t2 - t1).count(), std::memory_order_relaxed);
                jobs_n_.fetch_add(1, std::memory_order_relaxed);
                std::atomic_thread_fence(std::memory_order_release);
                j.mb->done = j.mb->posted;
            }
            fin_.store(g, std::memory_order_release);
        }
    }
    ggml_backend_t cpu_;
    std::thread th_;
    std::atomic<bool> stop_{false}, fail_{false}, abort_{false};
    std::atomic<int> gen_{0}, fin_{0};
    std::atomic<int64_t> busy_us_{0}, wait_us_{0}, jobs_n_{0}, empty_n_{0};
    MoeJobs* jobs_ = nullptr;
};

}  // namespace tierlm
