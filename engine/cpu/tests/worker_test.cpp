// tierlm engine, CPU worker: protocol test with a fake GPU. A "gpu" thread plays the card: it fills a box's arrays and
// step fields, fences, bumps `posted`, then spins on `done` (past a bound it sets `failed`, as the real wait kernel
// does). The main thread plays the host: begin() before the step's work, end() after the "stream sync". Every answer
// is checked against the same job run directly in the gpu thread:
//   experts : expert Mailbox (Q4_0 gate+up joined, Q8_0 down, a RAM map with VRAM experts skipped) == expert_block
//   attn    : RELAY_ATTN on a q4_0 cache with two conversations, and an f16 ring cache with a sliding window: the rows
//             the worker wrote == rows written by kv_store; out vs attention() on those rows (1e-5)
//   layers  : RELAY_LAYERS through a toy CpuLayers (SPMD over the pool's threads with a Barrier) == 1-thread run
// Steps: many back to back (1..4 tokens, alternating conversations, boxes posted in and out of order), then refusals
// (n_tok 0, expert id out of range, positions past the mapped rows, a family error: done stays behind, the gpu's wait
// fails, end() says false, the next step is fine), cancels (posts that never come; a long layers job dropped mid-way
// by end(true)), and shutdown with a step armed.
//
//   tlm_cpu_worker_test [threads, default 2] [steps, default 300]
#include "../worker.h"
#include "../../quant.h"
#include "../../include/tlm/mailbox.h"
#include "../../include/tlm/relay.h"
#include "../../include/tlm/cpu.h"

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <random>
#include <thread>
#include <vector>

using namespace tlm;
using namespace tlm::cpu;
using clk = std::chrono::steady_clock;

static std::mt19937 rng(777);
static float nrand() { return std::normal_distribution<float>(0.f, 1.f)(rng); }
static float urand(float a, float b) { return std::uniform_real_distribution<float>(a, b)(rng); }
static double ms_since(clk::time_point t) { return std::chrono::duration<double, std::milli>(clk::now() - t).count(); }

static int g_fail = 0;
static void check(const char* what, bool ok, const char* fmt = "", double v = 0) {
    if (!ok) ++g_fail;
    printf("  %-58s %s", what, ok ? "ok" : "FAIL");
    if (*fmt) printf("  "), printf(fmt, v);
    printf("\n");
}

// 256-byte aligned box memory
struct Mem {
    std::vector<uint8_t> v;
    uint8_t* p = nullptr;
    void make(size_t n) { v.assign(n + 256, 0); p = (uint8_t*) (((uintptr_t) v.data() + 255) & ~(uintptr_t) 255); }
};

// ---- the fake card's post and wait ----
static void gpu_post(volatile uint32_t* posted) {
    std::atomic_thread_fence(std::memory_order_seq_cst);           // arrays and step fields before `posted`
    *posted = *posted + 1;
}
static bool gpu_wait(volatile uint32_t* posted, volatile uint32_t* done, volatile uint32_t* failed, double bound_ms) {
    const auto t0 = clk::now();
    for (int i = 0; *done != *posted; ++i) {
        if (i > 1000) std::this_thread::yield();
        if (ms_since(t0) > bound_ms) { *failed = 1; return false; }
    }
    std::atomic_thread_fence(std::memory_order_acquire);
    return true;
}

// ---- random block rows (Q4_0 / Q8_0: a half scale then codes) ----
static void rand_rows(int t, int n, int rows, std::vector<uint8_t>& out) {
    const size_t rs = row_bytes(t, n);
    out.resize(rs * rows);
    for (auto& b : out) b = (uint8_t) rng();
    const int bb = qtype_info(t).bytes;
    for (size_t o = 0; o < out.size(); o += bb) { const uint16_t h = f32_to_f16(urand(0.002f, 0.02f)); out[o] = (uint8_t) h; out[o + 1] = (uint8_t) (h >> 8); }
}

// ---- a toy family's CPU layers: x += tanh(W_l . (x / rms(x))) per layer, rows split by thread, two meeting points
class ToyLayers : public CpuLayers {
public:
    ToyLayers(int width, int n_layer, int threads, int max_tok) : w_(width), nl_(n_layer), bar_(threads), y_((size_t) max_tok * width) {
        W_.resize((size_t) n_layer * width * width);
        std::mt19937 r(99);
        for (auto& v : W_) v = std::normal_distribution<float>(0.f, 1.f)(r) / std::sqrt((float) width);
    }
    bool can_run(int il) const override { return il >= 0 && il < nl_; }
    int width() const override { return w_; }
    Status bind_host(const TensorTable&, const ContextPool&, const std::vector<LayerHome>&) override { return Status::good(); }
    Status run(int lo, int hi, int, int64_t, int n_tok, float* x, int th, int threads) override {
        if (fail_) return Status::no(Code::NotSupported, "toy failure");
        const int r0 = w_ * th / threads, r1 = w_ * (th + 1) / threads;
        for (int il = lo; il < hi; ++il) {
            if (sleep_ms_ && th == 0) std::this_thread::sleep_for(std::chrono::milliseconds(sleep_ms_));
            for (int t = 0; t < n_tok; ++t) {
                const float* xt = x + (size_t) t * w_;
                float ss = 0;
                for (int i = 0; i < w_; ++i) ss += xt[i] * xt[i];
                const float inv = 1.0f / std::sqrt(ss / w_ + 1e-6f);
                for (int r = r0; r < r1; ++r) {
                    const float* wr = W_.data() + ((size_t) il * w_ + r) * w_;
                    float s = 0;
                    for (int i = 0; i < w_; ++i) s += wr[i] * xt[i];
                    y_[(size_t) t * w_ + r] = s * inv;
                }
            }
            bar_.wait();                                       // every row of y read the old x
            for (int t = 0; t < n_tok; ++t) for (int r = r0; r < r1; ++r) x[(size_t) t * w_ + r] += std::tanh(y_[(size_t) t * w_ + r]);
            bar_.wait();                                       // x complete before the next layer reads it
        }
        return Status::good();
    }
    void accept(int, int, int) override {}
    void reset(int) override {}
    std::atomic<bool> fail_{false};
    int sleep_ms_ = 0;
private:
    int w_, nl_;
    Barrier bar_;
    std::vector<float> y_, W_;
};

// ---------------------------------------------------------------------------------------------------------------
struct ExpertsBox {
    Mem mem;
    Mailbox* mb = nullptr;
    int E = 8, n_expert = 12, xw = 256, ff = 128, d = 256, nu = 3, mt = 4;
    std::vector<uint8_t> gu, dn;
    std::vector<int32_t> ram_index;
    ExpertLayerCpu L;
    void make() {
        mem.make(mb_size(nu, mt, xw, d));
        mb = (Mailbox*) mem.p;
        mb->n_used = nu; mb->x_dim = xw; mb->out_dim = d; mb->max_tok = mt;
        rand_rows(T_Q4_0, xw, E * 2 * ff, gu);
        rand_rows(T_Q8_0, ff, E * d, dn);
        L.xw = xw; L.ff = ff; L.d = d; L.act = Act::SwiGlu;
        L.gate_up.base = gu.data(); L.gate_up.type = T_Q4_0; L.gate_up.rs = row_bytes(T_Q4_0, xw); L.gate_up.es = L.gate_up.rs * 2 * ff;
        L.down.base = dn.data(); L.down.type = T_Q8_0; L.down.rs = row_bytes(T_Q8_0, ff); L.down.es = L.down.rs * d;
        ram_index.assign(n_expert, -1);
        for (int e = 2; e < 2 + E; ++e) ram_index[e] = e - 2;       // model experts 2..9 in RAM, 0, 1, 10, 11 on the card
    }
    char* base() { return (char*) mb; }
    int32_t* ids() { return (int32_t*) (base() + mb_ids_off(nu, mt)); }
    float* w() { return (float*) (base() + mb_w_off(nu, mt)); }
    float* x() { return (float*) (base() + mb_x_off(nu, mt)); }
    float* out() { return (float*) (base() + mb_out_off(nu, mt, xw)); }
};

struct AttnBox {
    Mem mem;
    RelayBox* b = nullptr;
    AttnJob job;
    int n_seq = 2, rows = 1024;
    std::vector<std::vector<uint8_t>> K, V, Ks, Vs;   // the worker's caches and the gpu thread's shadow copies
    void make(int type, int H, int KH, int hk, int hv, int mt, int ring, int window, int nseq, int nrows) {
        n_seq = nseq; rows = nrows;
        AttnParams& p = job.p;
        p.n_head = H; p.n_kv_head = KH; p.hd_k = hk; p.hd_v = hv; p.window = window;
        job.type = type; job.ring = ring;
        const int in_w = H * hk + KH * (hk + hv), out_w = H * hv;
        mem.make(rl_size(in_w, out_w, mt));
        b = (RelayBox*) mem.p;
        b->kind = RELAY_ATTN; b->layer_lo = 5; b->layer_hi = 6; b->in_width = in_w; b->out_width = out_w; b->max_tok = mt;
        const size_t kr = KH * kv_head_bytes(type, hk), vr = KH * kv_head_bytes(type, hv);
        K.resize(nseq); V.resize(nseq); Ks.resize(nseq); Vs.resize(nseq);
        for (int s = 0; s < nseq; ++s) {
            K[s].assign(kr * rows, 0); V[s].assign(vr * rows, 0); Ks[s] = K[s]; Vs[s] = V[s];
            job.k.push_back({K[s].data(), kr, rows});
            job.v.push_back({V[s].data(), vr, rows});
        }
    }
    float* in() { return (float*) ((char*) b + rl_in_off()); }
    float* out() { return (float*) ((char*) b + rl_out_off(b->in_width, b->max_tok)); }
};

struct LayersBox {
    Mem mem;
    RelayBox* b = nullptr;
    int width = 128, mt = 4;
    void make(int lo, int hi) {
        mem.make(rl_size(width, width, mt));
        b = (RelayBox*) mem.p;
        b->kind = RELAY_LAYERS; b->layer_lo = lo; b->layer_hi = hi; b->in_width = width; b->out_width = width; b->max_tok = mt;
    }
    float* in() { return (float*) ((char*) b + rl_in_off()); }
    float* out() { return (float*) ((char*) b + rl_out_off(width, mt)); }
};

// ---- the gpu thread's side of one job: fill, post, wait, check ----
struct Gpu {
    Pool ref_pool{1};
    ExpertScratch es;
    AttnScratch as;
    double bound_ms = 20000;            // (an overloaded box: generous; the refusal tests set it low)
    double worst_attn = 0, worst_exp = 0, worst_layers = 0;
    int64_t timeouts = 0;

    // experts: n tokens; ids drawn over every model expert (some on the card)
    bool experts(ExpertsBox& X, int n, bool post_only = false, int bad = 0) {
        Mailbox* mb = X.mb;
        mb->n_tok = bad == 1 ? 0 : n;
        for (int i = 0; i < n * X.nu; ++i) { X.ids()[i] = (int32_t) (rng() % X.n_expert); X.w()[i] = urand(0.1f, 1.f); }
        if (bad == 2) X.ids()[1] = X.n_expert + 3;
        for (int i = 0; i < n * X.xw; ++i) X.x()[i] = nrand();
        for (int i = 0; i < n * X.d; ++i) X.out()[i] = NAN;
        gpu_post(&mb->posted);
        if (post_only) return true;
        if (!gpu_wait(&mb->posted, &mb->done, &mb->failed, bound_ms)) { ++timeouts; return false; }
        experts_check(X, n);
        return true;
    }
    void experts_check(ExpertsBox& X, int n) {
        std::vector<int32_t> mapped(n * X.nu);
        for (int i = 0; i < n * X.nu; ++i) mapped[i] = X.ram_index[X.ids()[i]];
        std::vector<float> ref((size_t) n * X.d);
        expert_block(ref_pool, X.L, n, X.nu, X.x(), mapped.data(), X.w(), ref.data(), es);
        double e = 0;
        for (int i = 0; i < n * X.d; ++i) e = std::max(e, (double) std::fabs(X.out()[i] - ref[i]));
        if (!(e == e)) e = INFINITY;
        worst_exp = std::max(worst_exp, e);
    }
    // attention: rows pos0 .. pos0 + n - 1 of conversation seq; kv_rows_extra > 0 makes a bad header
    bool attn(AttnBox& A, int seq, int64_t pos0, int n, bool post_only = false, int64_t kv_rows_extra = 0) {
        RelayBox* b = A.b;
                for (int i = 0; i < n * b->in_width; ++i) A.in()[i] = nrand() * 0.7f;
        for (int i = 0; i < n * b->out_width; ++i) A.out()[i] = NAN;
        b->seq = seq; b->n_tok = n; b->pos0 = pos0; b->kv_rows = pos0 + n + kv_rows_extra;
        gpu_post(&b->posted);
        if (post_only) return true;
        if (!gpu_wait(&b->posted, &b->done, &b->failed, bound_ms)) { ++timeouts; return false; }
        attn_check(A, seq, pos0, n);
        return true;
    }
    void attn_check(AttnBox& A, int seq, int64_t pos0, int n) {
        RelayBox* b = A.b;
        const AttnParams& p = A.job.p;
        // shadow: the same rows through kv_store; the worker's rows must be identical
        const int qw = p.n_head * p.hd_k, kw = p.n_kv_head * p.hd_k;
        const size_t hk = kv_head_bytes(A.job.type, p.hd_k), hv = kv_head_bytes(A.job.type, p.hd_v);
        const size_t kr = A.job.k[seq].row_bytes, vr = A.job.v[seq].row_bytes;
        bool same = true;
        for (int t = 0; t < n; ++t) {
            const int64_t pos = pos0 + t, slot = A.job.ring > 0 ? pos % A.job.ring : pos;
            const float* r = A.in() + (size_t) t * b->in_width;
            for (int h = 0; h < p.n_kv_head; ++h) {
                kv_store(A.job.type, r + qw + h * p.hd_k, p.hd_k, A.Ks[seq].data() + slot * kr + h * hk);
                kv_store(A.job.type, r + qw + kw + h * p.hd_v, p.hd_v, A.Vs[seq].data() + slot * vr + h * hv);
            }
            same &= !memcmp(A.Ks[seq].data() + slot * kr, A.K[seq].data() + slot * kr, kr);
            same &= !memcmp(A.Vs[seq].data() + slot * vr, A.V[seq].data() + slot * vr, vr);
        }
        if (!same) worst_attn = INFINITY;
        KvCache kv;
        kv.type = A.job.type; kv.k = A.Ks[seq].data(); kv.v = A.Vs[seq].data();
        kv.k_row = kr; kv.v_row = vr; kv.k_head = hk; kv.v_head = hv; kv.n_kv = (int) (pos0 + n); kv.ring = A.job.ring;
        std::vector<int32_t> qpos(n);
        for (int t = 0; t < n; ++t) qpos[t] = (int32_t) (pos0 + t);
        std::vector<float> ref((size_t) n * b->out_width);
        attention(ref_pool, p, kv, n, A.in(), qpos.data(), ref.data(), as, -1, b->in_width, 0);
        double e = 0, m = 1e-30;
        for (size_t i = 0; i < ref.size(); ++i) { e = std::max(e, (double) std::fabs(A.out()[i] - ref[i])); m = std::max(m, (double) std::fabs(ref[i])); }
        if (!(e == e)) e = INFINITY;
        worst_attn = std::max(worst_attn, e / m);
    }
    bool layers(LayersBox& Lb, ToyLayers& ref, int n, int64_t pos0, bool post_only = false) {
        RelayBox* b = Lb.b;
        for (int i = 0; i < n * Lb.width; ++i) Lb.in()[i] = nrand();
        for (int i = 0; i < n * Lb.width; ++i) Lb.out()[i] = NAN;
        b->seq = 0; b->n_tok = n; b->pos0 = pos0; b->kv_rows = pos0 + n;
        gpu_post(&b->posted);
        if (post_only) return true;
        if (!gpu_wait(&b->posted, &b->done, &b->failed, bound_ms)) { ++timeouts; return false; }
        std::vector<float> x(Lb.in(), Lb.in() + n * Lb.width);
        ref.run(b->layer_lo, b->layer_hi, 0, pos0, n, x.data(), 0, 1);
        double e = 0;
        for (int i = 0; i < n * Lb.width; ++i) e = std::max(e, (double) std::fabs(Lb.out()[i] - x[i]));
        if (!(e == e)) e = INFINITY;
        worst_layers = std::max(worst_layers, e);
        return true;
    }
};

// the host side: begin, let the gpu thread run `step`, wait for it ("stream sync"), end
struct Host {
    std::atomic<int> go{0}, fin{0};
    std::function<void(int)> step;
    std::atomic<bool> quit{false};
    std::thread gpu;
    Host() {
        gpu = std::thread([this] {
            int seen = 0;
            for (;;) {
                int g;
                for (int i = 0; (g = go.load()) == seen && !quit.load(); ++i) if (i > 1000) std::this_thread::yield();
                if (quit.load()) return;
                seen = g;
                step(g);
                fin.store(g);
            }
        });
    }
    ~Host() { quit.store(true); gpu.join(); }
    void run(int g) { go.store(g); while (fin.load() != g) std::this_thread::yield(); }
};

int main(int argc, char** argv) {
    const int threads = argc > 1 ? std::atoi(argv[1]) : 2;
    const int steps = argc > 2 ? std::atoi(argv[2]) : 300;
    printf("CPU worker: %d threads, %d steps, level %s\n", threads, steps, level_name(cpu_level()));

    ExpertsBox X; X.make();
    AttnBox A; A.make(T_Q4_0, 8, 2, 64, 64, 4, 0, 0, 2, 1024);
    AttnBox R; R.make(T_F16, 4, 2, 64, 32, 4, 64, 61, 1, 64);       // ring 64 >= window 61 + 4 - 1
    LayersBox Lb; Lb.make(3, 7);
    ToyLayers toy(Lb.width, 8, threads, Lb.mt), toy_ref(Lb.width, 8, 1, Lb.mt);

    std::atomic<int> inits{0};
    Worker::Options o;
    o.threads = threads;
    o.init = [](int, void* u) { ((std::atomic<int>*) u)->fetch_add(1); };
    o.init_user = &inits;
    Worker W(o);
    printf("bind:\n");
    check("add_experts", W.add_experts(X.mb, X.L, X.ram_index.data(), X.n_expert) == 0);
    check("add_attn (q4_0, 2 conversations)", W.add_attn(A.b, A.job) == 1);
    check("add_attn (f16 ring 64, window 61)", W.add_attn(R.b, R.job) == 2);
    check("add_layers (toy layers 3..6)", W.add_layers(Lb.b, &toy) == 3);
    {   // inconsistent descriptions are refused
        AttnJob bad = A.job; bad.p.hd_k = 48; bad.type = T_Q8_0;
        check("add_attn refuses an inconsistent recipe", W.add_attn(A.b, bad) == -1);
        ExpertLayerCpu L2 = X.L; L2.xw = 128;
        check("add_experts refuses a width mismatch", W.add_experts(X.mb, L2, nullptr, X.n_expert) == -1);
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    check("thread init ran on every thread", inits.load() == threads, "(%g)", inits.load());

    Host H;
    Gpu G;
    // ---- back to back
    {
        int64_t pos[2] = {0, 0}, rpos = 0, lpos = 0;
        int ok_steps = 0;
        const auto t0 = clk::now();
        H.step = [&](int s) {
            const int n = 1 + s % 4, seq = s % 2;
            if (s % 5 == 4) {                       // two boxes posted before either is waited for, out of job order
                G.attn(A, seq, pos[seq], n, true);
                G.experts(X, n, true);
                const bool a = gpu_wait(&X.mb->posted, &X.mb->done, &X.mb->failed, G.bound_ms) &&
                               gpu_wait(&A.b->posted, &A.b->done, &A.b->failed, G.bound_ms);
                if (!a) ++G.timeouts;
                G.experts_check(X, n);
                G.attn_check(A, seq, pos[seq], n);
                pos[seq] += n;
                return;
            }
            G.experts(X, n);
            G.attn(A, seq, pos[seq], n); pos[seq] += n;
            G.attn(R, 0, rpos, n); rpos += n;
            G.layers(Lb, toy_ref, n, lpos); lpos += n;
        };
        for (int s = 1; s <= steps; ++s) {
            W.begin();
            H.run(s);
            ok_steps += W.end();
        }
        const double ms = ms_since(t0);
        printf("back to back (%.0f ms, %.2f ms a step on this box):\n", ms, ms / steps);
        check("every step answered (end() true)", ok_steps == steps, "(%g)", ok_steps);
        check("no gpu wait timed out", G.timeouts == 0, "(%g)", (double) G.timeouts);
        check("experts == expert_block (max abs)", G.worst_exp == 0, "(%.2e)", G.worst_exp);
        check("attention q4_0 + f16 ring: rows identical, out vs attention()", G.worst_attn <= 1e-5, "(%.2e rel)", G.worst_attn);
        check("layers == 1-thread run (max abs)", G.worst_layers == 0, "(%.2e)", G.worst_layers);
        check("conversation 1 reached its position", pos[1] > 0 && rpos > 64, "(rpos %g)", (double) rpos);
        const WorkerStats st = W.take_stats();
        printf("  stats: %lld jobs, busy %.1f ms, waiting %.1f ms\n", (long long) st.jobs, st.busy_ms, st.wait_ms);
    }

    // ---- refusals: the worker leaves done behind, the gpu's wait fails, end() is false, the next step is fine
    printf("refusals:\n");
    auto refusal = [&](const char* name, std::function<bool()> bad, std::function<bool()> good) {
        G.bound_ms = 300;
        bool waited = true;
        H.step = [&](int) { waited = bad(); };
        W.begin(); H.run(H.go.load() + 1);
        const bool e1 = W.end();
        G.bound_ms = 20000;
        bool good_ok = true;
        H.step = [&](int) { good_ok = good(); };
        W.begin(); H.run(H.go.load() + 1);
        const bool e2 = W.end();
        char buf[128];
        snprintf(buf, sizeof buf, "%s: refused, end() false, next step ok", name);
        check(buf, !waited && !e1 && good_ok && e2);
    };
    const double we = G.worst_exp, wa = G.worst_attn;
    refusal("experts n_tok 0", [&] { return G.experts(X, 2, false, 1); }, [&] { return G.experts(X, 3); });
    refusal("experts id past n_expert", [&] { return G.experts(X, 2, false, 2); }, [&] { return G.experts(X, 1); });
    refusal("attn rows past the mapped rows", [&] { return G.attn(A, 0, 1020, 2, false, 10); }, [&] { return G.attn(A, 0, 900, 2); });
    refusal("attn ring too short for the window", [&] { return G.attn(R, 0, 2000, 4, false, 2); }, [&] { return G.attn(R, 0, 2004, 4); });
    refusal("layers family error", [&] { toy.fail_ = true; const bool r = G.layers(Lb, toy_ref, 2, 0); toy.fail_ = false; return r; },
            [&] { return G.layers(Lb, toy_ref, 2, 0); });
    check("answers after refusals still exact", G.worst_exp == we && G.worst_attn <= std::max(wa, 1e-5) && G.worst_layers == 0);

    // ---- cancels
    printf("cancels:\n");
    {   // posts that never come: the card died after its first post
        H.step = [&](int) { G.experts(X, 2); };
        W.begin(); H.run(H.go.load() + 1);
        const auto t0 = clk::now();
        W.end(true);
        const double ms = ms_since(t0);
        check("end(true) with posts outstanding returns at once", ms < 200, "(%.1f ms)", ms);
        H.step = [&](int) { G.experts(X, 4); G.attn(A, 1, 950, 3); G.layers(Lb, toy_ref, 1, 9); };
        W.begin(); H.run(H.go.load() + 1);
        const int64_t to = G.timeouts;
        const bool e = W.end();
        check("the next step is answered", e && G.timeouts == to);
    }
    {   // a long layers job dropped mid-way: 4 layers of 25 ms, cancelled after ~30 ms
        toy.sleep_ms_ = 25;
        const uint32_t before = Lb.b->done;
        H.step = [&](int) { G.layers(Lb, toy_ref, 2, 0, true); };
        W.begin(); H.run(H.go.load() + 1);
        std::this_thread::sleep_for(std::chrono::milliseconds(30));
        const auto t0 = clk::now();
        const bool e = W.end(true);
        const double ms = ms_since(t0);
        toy.sleep_ms_ = 0;
        // (all 4 layers would take 100 ms; the bound is loose for a loaded machine, done below is the real check)
        check("end(true) drops a long job between layers", ms < 90 && !e, "(%.1f ms)", ms);
        check("its done was left behind (the card's wait fails)", Lb.b->done == before && Lb.b->posted != Lb.b->done);
        H.step = [&](int) { G.layers(Lb, toy_ref, 3, 5); };
        W.begin(); H.run(H.go.load() + 1);
        check("the box answers the next post", W.end() && Lb.b->done == Lb.b->posted && G.worst_layers == 0);
    }
    {   // nothing posted
        W.begin();
        check("a step with no posts ends true", W.end());
    }
    {   // shutdown with a step armed and posts outstanding
        auto* W2 = new Worker(o);
        ExpertsBox X2; X2.make();
        W2->add_experts(X2.mb, X2.L, X2.ram_index.data(), X2.n_expert);
        W2->begin();
        const auto t0 = clk::now();
        delete W2;
        check("shutdown with a step armed joins every thread", ms_since(t0) < 200, "(%.1f ms)", ms_since(t0));
    }
    printf(g_fail ? "WORKER FAIL: %d checks\n" : "WORKER PASS\n", g_fail);
    return g_fail ? 1 : 0;
}
