// tierlm engine, CPU side: the worker (worker.h). One lead thread watches the boxes while a step is armed and runs
// each posted job on the shared pool.
#include "worker.h"
#include "../quant.h"
#include "../include/tlm/mailbox.h"
#include "../include/tlm/relay.h"
#include "../include/tlm/cpu.h"

#include <algorithm>
#include <chrono>
#include <cstring>

#if defined(_MSC_VER)
#include <intrin.h>
#elif defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#endif

namespace tlm {
namespace cpu {

namespace {
inline void relax() {
#if defined(_MSC_VER) || defined(__x86_64__) || defined(__i386__)
    _mm_pause();
#endif
}
using clk = std::chrono::steady_clock;
inline int64_t us_since(clk::time_point t) { return std::chrono::duration_cast<std::chrono::microseconds>(clk::now() - t).count(); }
enum Kind { K_EXPERTS = 0, K_ATTN = RELAY_ATTN, K_LAYERS = RELAY_LAYERS };
}

struct Worker::Job {
    int kind = K_EXPERTS;
    volatile uint32_t* posted = nullptr;
    volatile uint32_t* done = nullptr;
    volatile uint32_t* failed = nullptr;
    uint32_t refused = 0;           // the `posted` value last refused or dropped (not served again)
    bool has_refused = false;
    Mailbox* mb = nullptr;
    RelayBox* box = nullptr;
    // experts
    ExpertLayerCpu L;
    const int32_t* ram_index = nullptr;
    int n_expert = 0;
    bool per_pick = false;
    ExpertScratch es;
    std::vector<int32_t> ids;
    // attention
    AttnJob aj;
    AttnScratch as;
    std::vector<int32_t> qpos;
    // layers
    CpuLayers* layers = nullptr;
    std::vector<Status> st;
};

Worker::Worker(const Options& o) : o_(o) {
    o_.threads = std::max(1, o_.threads);
    pool_.reset(new Pool(o_.threads, o_.init, o_.init_user));
    th_ = std::thread([this] { lead(); });
}

Worker::~Worker() {
    abort_.store(true);
    stop_.store(true);
    cmd_.fetch_add(2);                  // (any change wakes the lead; parity of cmd_ no longer matters)
    cmd_.notify_all();
    if (th_.joinable()) th_.join();
    pool_.reset();
}

void Worker::set_threads(int n) {
    n = std::max(1, n);
    if (n == o_.threads || (cmd_.load() & 1)) return;       // (armed: the lead may be using the pool)
    o_.threads = n;
    pool_.reset();
    pool_.reset(new Pool(n, o_.init, o_.init_user));
    for (auto& j : jobs_) if (j->layers) j->st.resize(n);
}

static Worker::Job* new_job(std::vector<std::unique_ptr<Worker::Job>>& v) { v.emplace_back(new Worker::Job()); return v.back().get(); }

int Worker::add_experts(Mailbox* mb, const ExpertLayerCpu& L, const int32_t* ram_index, int n_expert, bool per_pick) {
    if (!mb || mb->n_used <= 0 || mb->max_tok <= 0 || mb->x_dim != L.xw || mb->out_dim != L.d || n_expert <= 0) return -1;
    if (L.xw % 32 || L.ff % 32) return -1;
    Job* j = new_job(jobs_);
    j->kind = K_EXPERTS;
    j->mb = mb;
    j->posted = &mb->posted; j->done = &mb->done; j->failed = &mb->failed;
    j->L = L; j->ram_index = ram_index; j->n_expert = n_expert; j->per_pick = per_pick;
    j->ids.reserve((size_t) mb->n_used * mb->max_tok);
    return (int) jobs_.size() - 1;
}

int Worker::add_attn(RelayBox* box, const AttnJob& a) {
    const AttnParams& p = a.p;
    if (!box || box->kind != RELAY_ATTN || box->max_tok <= 0) return -1;
    if (p.n_head <= 0 || p.n_kv_head <= 0 || p.n_head % p.n_kv_head || p.hd_k <= 0 || p.hd_v <= 0) return -1;
    if (!kv_type_ok(a.type) || ((a.type != T_F32 && a.type != T_F16) && (p.hd_k % 32 || p.hd_v % 32))) return -1;
    if (box->in_width != p.n_head * p.hd_k + p.n_kv_head * (p.hd_k + p.hd_v) || box->out_width != p.n_head * p.hd_v) return -1;
    if (a.k.empty() || a.k.size() != a.v.size()) return -1;
    for (size_t s = 0; s < a.k.size(); ++s)
        if (!a.k[s].rows || !a.v[s].rows || a.k[s].row_bytes < (size_t) p.n_kv_head * kv_head_bytes(a.type, p.hd_k) ||
            a.v[s].row_bytes < (size_t) p.n_kv_head * kv_head_bytes(a.type, p.hd_v)) return -1;
    Job* j = new_job(jobs_);
    j->kind = K_ATTN;
    j->box = box;
    j->posted = &box->posted; j->done = &box->done; j->failed = &box->failed;
    j->aj = a;
    j->aj.p.causal = true;
    j->qpos.resize(box->max_tok);
    return (int) jobs_.size() - 1;
}

int Worker::add_layers(RelayBox* box, CpuLayers* layers) {
    if (!box || !layers || box->kind != RELAY_LAYERS || box->max_tok <= 0 || box->layer_hi <= box->layer_lo) return -1;
    if (box->in_width != layers->width() || box->out_width != layers->width()) return -1;
    for (int il = box->layer_lo; il < box->layer_hi; ++il) if (!layers->can_run(il)) return -1;
    Job* j = new_job(jobs_);
    j->kind = K_LAYERS;
    j->box = box;
    j->posted = &box->posted; j->done = &box->done; j->failed = &box->failed;
    j->layers = layers;
    j->st.resize(o_.threads);
    return (int) jobs_.size() - 1;
}

void Worker::clear() {
    end(true);
    jobs_.clear();
}

void Worker::begin() {
    end(false);                         // (a step left armed is closed first)
    for (auto& j : jobs_) *j->failed = 0;        // (refused posts stay refused: never served late, against new data)
    step_err_ = err_n_.load() + cancel_n_.load();
    abort_.store(false);
    cmd_.store(cmd_.load(std::memory_order_relaxed) + 1, std::memory_order_release);   // (even after end) odd: armed
    cmd_.notify_all();
}

bool Worker::end(bool abort) {
    if (abort) abort_.store(true);
    uint32_t c = cmd_.load(std::memory_order_acquire);
    if (c & 1) { cmd_.store(c + 1, std::memory_order_release); cmd_.notify_all(); ++c; }
    for (int i = 0; ack_.load(std::memory_order_acquire) != c; ++i) {
        if (i < o_.spin) relax();
        else std::this_thread::yield();
    }
    if (abort_.load())                           // posts the lead never got to belong to the abandoned step
        for (auto& j : jobs_) if (*j->posted != *j->done) { j->refused = *j->posted; j->has_refused = true; }
    abort_.store(false);
    bool ok = err_n_.load() + cancel_n_.load() == step_err_;
    step_err_ = err_n_.load() + cancel_n_.load();
    for (auto& j : jobs_) if (*j->failed) ok = false;
    return ok;
}

WorkerStats Worker::take_stats() {
    WorkerStats s;
    s.busy_ms = busy_us_.exchange(0) / 1000.0;
    s.wait_ms = wait_us_.exchange(0) / 1000.0;
    s.jobs = jobs_n_.exchange(0);
    s.errors = err_n_.load();
    s.cancelled = cancel_n_.load();
    return s;
}

void Worker::lead() {
    if (o_.init) o_.init(0, o_.init_user);
    size_t next = 0;
    for (;;) {
        if (stop_.load()) return;
        const uint32_t c = cmd_.load(std::memory_order_acquire);
        if (!(c & 1)) {                 // disarmed: say so, sleep until begin (or shutdown)
            ack_.store(c, std::memory_order_release);
            cmd_.wait(c, std::memory_order_acquire);
            continue;
        }
        auto t0 = clk::now();
        int idle = 0;
        while (cmd_.load(std::memory_order_acquire) == c && !stop_.load(std::memory_order_relaxed)) {
            const size_t n = jobs_.size();
            bool any = false;
            for (size_t i = 0; i < n; ++i) {     // from the job after the last one served: posts come in order
                const size_t k = (next + i) % n;
                Job& j = *jobs_[k];
                const uint32_t p = *j.posted;
                if (p == *j.done || (j.has_refused && p == j.refused)) continue;
                std::atomic_thread_fence(std::memory_order_acquire);   // the arrays and step fields after `posted`
                wait_us_.fetch_add(us_since(t0), std::memory_order_relaxed);
                const auto t1 = clk::now();
                serve(j, p);
                busy_us_.fetch_add(us_since(t1), std::memory_order_relaxed);
                t0 = clk::now();
                next = k + 1;
                any = true;
                break;
            }
            if (any) { idle = 0; continue; }
            relax();
            if (++idle > o_.spin) std::this_thread::yield();
        }
        wait_us_.fetch_add(us_since(t0), std::memory_order_relaxed);
    }
}

bool Worker::serve(Job& j, uint32_t posted) {
    bool ok = true;
    Pool& pool = *pool_;
    if (j.kind == K_EXPERTS) {
        Mailbox* mb = j.mb;
        const int n = mb->n_tok, nu = mb->n_used;
        ok = n >= 1 && n <= mb->max_tok;
        if (ok) {
            const int32_t* sel = (const int32_t*) ((char*) mb + mb_ids_off(nu, mb->max_tok));
            for (int i = 0; i < n * nu && ok; ++i) ok = sel[i] < j.n_expert;   // (< 0: no pick)
        }
        if (timed_) {                                                      // (the card's times: this layer's last window)
            parts_.card_wait_ms += mb->pad2[0] / 1e6; parts_.card_read_ms += mb->pad2[1] / 1e6;
            j.es.ms = parts_.ms;
        }
        if (ok) ok = mailbox_job(pool, mb, j.L, j.ram_index, j.es, j.ids, j.per_pick);
        if (timed_ && ok) { parts_.windows++; parts_.picks += (int64_t) j.es.order.size(); parts_.experts += (int64_t) j.es.group_expert.size(); }
    } else if (j.kind == K_ATTN) {
        RelayBox* b = j.box;
        const AttnJob& a = j.aj;
        const AttnParams& p = a.p;
        const int n = b->n_tok, seq = b->seq;
        const int64_t pos0 = b->pos0, kv_rows = b->kv_rows;
        ok = n >= 1 && n <= b->max_tok && seq >= 0 && seq < (int) a.k.size() && pos0 >= 0 && kv_rows >= pos0 + n &&
             kv_rows <= INT32_MAX;
        const KvRows* kr = ok ? &a.k[seq] : nullptr;
        const KvRows* vr = ok ? &a.v[seq] : nullptr;
        if (ok) {
            if (a.ring > 0) {
                ok = a.ring <= kr->rows_mapped && a.ring <= vr->rows_mapped;
                // every token must still find its window after the step's rows are written
                // (the core sizes a ring as window + the longest step - 1)
                if (ok && p.window > 0) ok = std::max<int64_t>(0, pos0 - p.window + 1) >= std::max<int64_t>(0, kv_rows - a.ring);
            } else ok = kv_rows <= kr->rows_mapped && kv_rows <= vr->rows_mapped;
        }
        if (ok) {
            const char* base = (const char*) b;
            const float* in = (const float*) (base + rl_in_off());
            float* out = (float*) (base + rl_out_off(b->in_width, b->max_tok));
            const int qw = p.n_head * p.hd_k, kw = p.n_kv_head * p.hd_k;
            const size_t hk = kv_head_bytes(a.type, p.hd_k), hv = kv_head_bytes(a.type, p.hd_v);
            // the new rows, converted to the cache's type (rows are small: one thread)
            for (int t = 0; t < n; ++t) {
                const int64_t pos = pos0 + t, slot = a.ring > 0 ? pos % a.ring : pos;
                const float* r = in + (size_t) t * b->in_width;
                uint8_t* kd = kr->rows + (size_t) slot * kr->row_bytes;
                uint8_t* vd = vr->rows + (size_t) slot * vr->row_bytes;
                for (int h = 0; h < p.n_kv_head; ++h) {
                    kv_store(a.type, r + qw + (size_t) h * p.hd_k, p.hd_k, kd + h * hk);
                    kv_store(a.type, r + qw + kw + (size_t) h * p.hd_v, p.hd_v, vd + h * hv);
                }
                j.qpos[t] = (int32_t) pos;
            }
            KvCache kv;
            kv.type = a.type;
            kv.k = kr->rows; kv.v = vr->rows;
            kv.k_row = kr->row_bytes; kv.v_row = vr->row_bytes; kv.k_head = hk; kv.v_head = hv;
            kv.n_kv = (int) kv_rows; kv.ring = a.ring;
            attention(pool, p, kv, n, in, j.qpos.data(), out, j.as, -1, b->in_width, b->out_width);
        }
    } else {                            // K_LAYERS
        RelayBox* b = j.box;
        const int n = b->n_tok, w = b->in_width;
        ok = n >= 1 && n <= b->max_tok && b->seq >= 0 && b->pos0 >= 0;
        if (ok) {
            const char* base = (const char*) b;
            const float* in = (const float*) (base + rl_in_off());
            float* x = (float*) (base + rl_out_off(w, b->max_tok));
            std::memcpy(x, in, sizeof(float) * (size_t) w * n);
            const int threads = pool.threads(), seq = b->seq;
            const int64_t pos0 = b->pos0;
            for (int il = b->layer_lo; il < b->layer_hi && ok; ++il) {
                if (abort_.load(std::memory_order_relaxed)) break;   // dropped below
                CpuLayers* L = j.layers;
                pool.run_each([&](int th) { j.st[th] = L->run(il, il + 1, seq, pos0, n, x, th, threads); });
                for (int th = 0; th < threads; ++th) ok &= j.st[th].ok();
            }
        }
    }
    if (abort_.load(std::memory_order_acquire)) {
        cancel_n_.fetch_add(1);
        j.refused = posted; j.has_refused = true;
        return false;
    }
    if (!ok) {
        err_n_.fetch_add(1);
        j.refused = posted; j.has_refused = true;
        return false;
    }
    std::atomic_thread_fence(std::memory_order_release);     // `out` before `done`
    *j.done = posted;
    jobs_n_.fetch_add(1, std::memory_order_relaxed);
    return true;
}

} // namespace cpu
} // namespace tlm
