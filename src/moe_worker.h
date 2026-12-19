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
#include "ggml-cpu.h"
#include <atomic>
#include <chrono>
#include <algorithm>
#include <cstring>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <thread>
#include <vector>
#if defined(_MSC_VER)
#include <intrin.h>
#elif defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#endif

namespace tierlm {

// (0.9.13) The worker's fused path: a layer's RAM experts in two CPU steps (one wait between them) instead of a dozen
// ggml ops with a wait after each. A: every picked expert's gate and up rows times its token's input; B: SwiGLU, then
// each output row as the picks' down rows times their activations, weighted and summed in pick order. The CPU engine's
// own row conversion, dot product and SwiGLU (ggml_backend_cpu_type_traits, _vec_swiglu_f32), in the order its
// mul_mat_id, swiglu, mul and adds use them: the same sums as the ggml graph it replaces. Only for weights in the
// file's layout (not ggml's repacked one) and plain SwiGLU experts. TIERLM_MOE_FUSED=0: the ggml graph.
struct MoeCpuFns {
    using GemmaStep = bool (*)(const ggml_tensor*, const ggml_tensor*, const float*, const int32_t*, const float*, int, int, float*);
    GemmaStep gemma = nullptr;  // optional single-token GeGLU operation from the CPU backend
    const ggml_type_traits_cpu* (*traits)(ggml_type) = nullptr;
    void (*swiglu)(int, float*, const float*, const float*) = nullptr;
};

struct MoeFused {
    MoeCpuFns fn;
    // gate and up: one tensor of 2*ff rows (gate first) or two of ff; down: d rows of ff
    const char *gu = nullptr, *g = nullptr, *u = nullptr, *dn = nullptr;
    size_t gu_rs = 0, gu_es = 0, g_rs = 0, g_es = 0, u_rs = 0, u_es = 0, dn_rs = 0, dn_es = 0;   // row and expert strides
    ggml_type t_gu = GGML_TYPE_F32, t_g = GGML_TYPE_F32, t_u = GGML_TYPE_F32, t_dn = GGML_TYPE_F32;
    int xw = 0, ff = 0, d = 0, nu = 0;
};

static inline const char* moe_row_gu(const MoeFused& f, int e, int r, ggml_type& t) {   // row r of [gate; up]
    if (f.gu) { t = f.t_gu; return f.gu + (size_t)e * f.gu_es + (size_t)r * f.gu_rs; }
    if (r < f.ff) { t = f.t_g; return f.g + (size_t)e * f.g_es + (size_t)r * f.g_rs; }
    t = f.t_u; return f.u + (size_t)e * f.u_es + (size_t)(r - f.ff) * f.u_rs;
}

// A: dst [2 ff, nu, n_tok] = the gate and up rows of each pick times its token's input (picks < 0 skipped).
// args: x [xw, 1, n_tok], ids [nu, n_tok]
static void moe_fused_a(ggml_tensor* dst, int ith, int nth, void* ud) {
    const MoeFused& f = *(const MoeFused*)ud;
    const ggml_tensor *x = dst->src[0], *ids = dst->src[1];
    const int n_tok = (int)ids->ne[1], nu = f.nu, rows = 2 * f.ff;
    // the inputs in the dot product's type, one row per token (each thread its own: a few KB)
    thread_local std::vector<char> qx;
    const ggml_type tq = f.fn.traits(f.gu ? f.t_gu : f.t_g)->vec_dot_type;
    const ggml_type tq2 = f.fn.traits(f.gu ? f.t_gu : f.t_u)->vec_dot_type;
    const size_t rs = ggml_row_size(tq, f.xw), rs2 = ggml_row_size(tq2, f.xw);
    qx.resize((rs + rs2) * n_tok);
    for (int t = 0; t < n_tok; ++t) {
        const float* xr = (const float*)((const char*)x->data + (size_t)t * x->nb[2]);
        if (const auto ff = f.fn.traits(tq)->from_float) ff(xr, qx.data() + rs * t, f.xw); else std::memcpy(qx.data() + rs * t, xr, rs);
        if (tq2 != tq) { if (const auto ff = f.fn.traits(tq2)->from_float) ff(xr, qx.data() + rs * n_tok + rs2 * t, f.xw); else std::memcpy(qx.data() + rs * n_tok + rs2 * t, xr, rs2); }
    }
    const int32_t* id = (const int32_t*)ids->data;
    // (pick, row) pairs of the picks taken, split evenly over the threads
    int64_t active = 0;
    for (int i = 0; i < nu * n_tok; ++i) active += id[i] >= 0;
    const int64_t total = active * rows, per = (total + nth - 1) / nth, lo = per * ith, hi = std::min(total, lo + per);
    int64_t at = 0;
    for (int t = 0; t < n_tok && at < hi; ++t)
        for (int k = 0; k < nu && at < hi; ++k) {
            const int e = id[t * nu + k];
            if (e < 0) continue;
            const int64_t a0 = at, a1 = at + rows;
            at = a1;
            if (a1 <= lo) continue;
            float* out = (float*)((char*)dst->data + (size_t)t * dst->nb[2] + (size_t)k * dst->nb[1]);
            for (int64_t q = std::max(lo, a0); q < std::min(hi, a1); ++q) {
                const int r = (int)(q - a0);
                ggml_type tr;
                const char* w = moe_row_gu(f, e, r, tr);
                const bool second = !f.gu && r >= f.ff && tq2 != tq;
                f.fn.traits(tr)->vec_dot(f.xw, out + r, 0, w, 0, qx.data() + (second ? rs * n_tok + rs2 * t : rs * t), 0, 1);
            }
        }
}

// B: dst [d, n_tok] = sum over the picks, in order, of (down row . SwiGLU(gate, up)) times the pick's weight.
// args: gu (A's result), ids [nu, n_tok], w [1, nu, n_tok]
static void moe_fused_b(ggml_tensor* dst, int ith, int nth, void* ud) {
    const MoeFused& f = *(const MoeFused*)ud;
    const ggml_tensor *gu = dst->src[0], *ids = dst->src[1], *wt = dst->src[2];
    const int n_tok = (int)ids->ne[1], nu = f.nu;
    const int32_t* id = (const int32_t*)ids->data;
    const auto* tr = f.fn.traits(f.t_dn);
    const ggml_type tq = tr->vec_dot_type;
    const size_t rs = ggml_row_size(tq, f.ff);
    // each thread its own SwiGLU of every pick (whole rows, as ggml's swiglu does) and its conversion: a few KB
    thread_local std::vector<float> act;
    thread_local std::vector<char> qa;
    act.resize((size_t)f.ff);
    qa.resize(rs * (size_t)nu * n_tok);
    for (int t = 0; t < n_tok; ++t)
        for (int k = 0; k < nu; ++k) {
            if (id[t * nu + k] < 0) continue;
            const float* g = (const float*)((const char*)gu->data + (size_t)t * gu->nb[2] + (size_t)k * gu->nb[1]);
            f.fn.swiglu(f.ff, act.data(), g, g + f.ff);
            char* q = qa.data() + rs * ((size_t)t * nu + k);
            if (tr && f.fn.traits(tq)->from_float) f.fn.traits(tq)->from_float(act.data(), q, f.ff); else std::memcpy(q, act.data(), rs);
        }
    const int per = (f.d + nth - 1) / nth, r0 = per * ith, r1 = std::min(f.d, r0 + per);
    for (int t = 0; t < n_tok; ++t) {
        float* out = (float*)((char*)dst->data + (size_t)t * dst->nb[1]);
        const float* w = (const float*)((const char*)wt->data + (size_t)t * wt->nb[2]);
        for (int r = r0; r < r1; ++r) {
            float acc = 0.0f;
            for (int k = 0; k < nu; ++k) {
                const int e = id[t * nu + k];
                float v = 0.0f;
                if (e >= 0) tr->vec_dot(f.ff, &v, 0, f.dn + (size_t)e * f.dn_es + (size_t)r * f.dn_rs, 0, qa.data() + rs * ((size_t)t * nu + k), 0, 1);
                v = v * w[k];
                acc = k == 0 ? v : acc + v;
            }
            out[r] = acc;
        }
    }
}

struct MoeJob {
    ggml_moe_mailbox* mb = nullptr;
    ggml_context* ctx = nullptr;        // the worker graph's tensors (no data of their own but the outputs, see galloc)
    ggml_cgraph* gf = nullptr;
    ggml_gallocr_t galloc = nullptr;
    ggml_tensor *ids_t = nullptr, *out_t = nullptr;
    MoeCpuFns::GemmaStep gemma = nullptr;
    const ggml_tensor *gate_up = nullptr, *down = nullptr;  // eligible for the CPU backend fast path
    const int32_t* map_cold = nullptr;  // each expert's place among the RAM experts (its "none" being `none`), or null: all
    int32_t none = -1;
    int n_tok = 0, n_used = 0, n_expert = 0, out_dim = 0;
    std::vector<int32_t> ids;           // the worker's picks (-1: not in RAM, skipped by the CPU kernel)
    std::unique_ptr<MoeFused> fused;    // (the fused path's description, when the job uses it)
    bool out_direct = false;            // its result is written straight into the mailbox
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
    void begin(MoeJobs* jobs, int threads) {
        threads_ = threads;
        jobs_ = jobs;
        fail_.store(false);
        gen_.fetch_add(1, std::memory_order_release);
    }
    // Join every job before reusing the graph or mailbox. CUDA can finish all-VRAM
    // layers before the worker acknowledges them. Abort releases waits for missing posts.
    bool end(bool abort = false) {
        if (abort) abort_.store(true);
        const int g = gen_.load(std::memory_order_acquire);
        const auto t0 = std::chrono::steady_clock::now();
        while (fin_.load(std::memory_order_acquire) != g) {
            moe_pause();
            if (std::chrono::steady_clock::now() - t0 > std::chrono::seconds(10)) {
                // Do not release the graph while a slow CPU operation still uses its storage.
                fail_.store(true);
                abort_.store(true);
                while (fin_.load(std::memory_order_acquire) != g) std::this_thread::yield();
                break;
            }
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
        float* out = (float*)(base + ggml_moe_mailbox_out_off(nu, mb->max_tok, mb->x_dim));
        const size_t bytes = sizeof(float) * (size_t)j.out_dim * j.n_tok;
        if (n != j.n_tok) {
            std::memset(out, 0, bytes);
            fail_.store(true);
            return;
        }
        const int32_t* sel = (const int32_t*)(base + ggml_moe_mailbox_ids_off(nu, mb->max_tok));
        bool any = false;
        for (int i = 0; i < n * nu; ++i) {
            int32_t id = sel[i];
            if (id < 0 || id >= j.n_expert) {
                std::memset(out, 0, bytes);
                fail_.store(true);
                return;
            }
            if (j.map_cold) { id = j.map_cold[id]; if (id == j.none) id = -1; }
            j.ids[i] = id;
            any |= id >= 0;
        }
        for (int i = n * nu; i < (int)j.ids.size(); ++i) j.ids[i] = -1;
        if (!any) {
            empty_n_.fetch_add(1, std::memory_order_relaxed);
            std::memset(out, 0, bytes);
            return;
        }
        if (j.gemma && n == 1) {
            const float* x = (const float*)(base + ggml_moe_mailbox_x_off(nu, mb->max_tok));
            const float* w = (const float*)(base + ggml_moe_mailbox_w_off(nu, mb->max_tok));
            if (j.gemma(j.gate_up, j.down, x, j.ids.data(), w, nu, threads_, out)) {
                if (!reported_) {
                    reported_ = true;
                    if (std::getenv("TIERLM_PROFILE")) std::fprintf(stderr, "mailbox: compact Gemma CPU kernel active (%d threads)\n", threads_);
                }
                return;
            }
        }
        if (ggml_backend_graph_compute(cpu_, j.gf) != GGML_STATUS_SUCCESS) {
            std::memset(out, 0, bytes);
            fail_.store(true);
            return;
        }
        if (!j.out_direct) std::memcpy(out, j.out_t->data, bytes);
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
    int threads_ = 1;
    bool reported_ = false;
    ggml_backend_t cpu_;
    std::thread th_;
    std::atomic<bool> stop_{false}, fail_{false}, abort_{false};
    std::atomic<int> gen_{0}, fin_{0};
    std::atomic<int64_t> busy_us_{0}, wait_us_{0}, jobs_n_{0}, empty_n_{0};
    MoeJobs* jobs_ = nullptr;
};

}  // namespace tierlm
