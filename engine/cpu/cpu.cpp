// tierlm engine, CPU side: level detection, input quantizing, the thread pool, and the drivers (dense rows, experts,
// attention) that split work over the pool and call the level's kernels.
#include "cpu.h"
#include "../quant.h"
#include "../include/tlm/mailbox.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdlib>
#include <chrono>
#include <cstring>
#include <thread>

#if defined(_MSC_VER)
#include <intrin.h>
#include <immintrin.h>
#elif defined(__x86_64__) || defined(__i386__)
#include <cpuid.h>
#include <immintrin.h>
#endif

namespace tlm {
namespace cpu {

// ---------------------------------------------------------------------------------------------------------------
// levels
const char* level_name(int l) {
    static const char* n[] = {"scalar", "avx2", "avx2-vnni", "avx512", "avx512-vnni"};
    return l >= 0 && l < L_COUNT ? n[l] : "?";
}

#if defined(__x86_64__) || defined(_M_X64)
static void cpuid(int leaf, int sub, unsigned r[4]) {
#if defined(_MSC_VER)
    int x[4];
    __cpuidex(x, leaf, sub);
    for (int i = 0; i < 4; ++i) r[i] = (unsigned) x[i];
#else
    __cpuid_count(leaf, sub, r[0], r[1], r[2], r[3]);
#endif
}
static unsigned long long xgetbv0() {
#if defined(_MSC_VER)
    return _xgetbv(0);
#else
    unsigned lo, hi;
    __asm__ volatile("xgetbv" : "=a"(lo), "=d"(hi) : "c"(0));
    return ((unsigned long long) hi << 32) | lo;
#endif
}
static int detect() {
    unsigned r[4];
    cpuid(0, 0, r);
    const unsigned max_leaf = r[0];
    if (max_leaf < 7) return L_SCALAR;
    cpuid(1, 0, r);
    const bool osxsave = r[2] >> 27 & 1, fma = r[2] >> 12 & 1, f16c = r[2] >> 29 & 1, avx = r[2] >> 28 & 1;
    if (!osxsave || !avx) return L_SCALAR;
    const unsigned long long xcr = xgetbv0();
    const bool ymm = (xcr & 6) == 6, zmm = (xcr & 0xe6) == 0xe6;
    cpuid(7, 0, r);
    const bool avx2 = r[1] >> 5 & 1, a512f = r[1] >> 16 & 1, a512dq = r[1] >> 17 & 1, a512bw = r[1] >> 30 & 1,
               a512vl = r[1] >> 31 & 1, a512vnni = r[2] >> 11 & 1;
    const unsigned sub_max = r[0];
    bool avxvnni = false;
    if (sub_max >= 1) { cpuid(7, 1, r); avxvnni = r[0] >> 4 & 1; }
    if (!(ymm && avx2 && fma && f16c)) return L_SCALAR;
    if (zmm && a512f && a512bw && a512vl && a512dq) return a512vnni ? L_AVX512_VNNI : L_AVX512;
    return avxvnni ? L_AVX2_VNNI : L_AVX2;
}
#else
static int detect() { return L_SCALAR; }
#endif

int cpu_best_level() { static const int b = detect(); return b; }
static std::atomic<int> g_forced{-1};
static int env_level() {
    const char* e = std::getenv("TLM_CPU_LEVEL");
    if (!e || !*e) return -1;
    for (int l = 0; l < L_COUNT; ++l) if (!std::strcmp(e, level_name(l))) return l;
    return std::atoi(e);
}
int cpu_level() {
    const int f = g_forced.load(std::memory_order_relaxed);
    if (f >= 0) return f;
    static const int lv = [] { const int e = env_level(); return e >= 0 ? std::min(e, cpu_best_level()) : cpu_best_level(); }();
    return lv;
}
void set_cpu_level(int l) { g_forced.store(l < 0 ? -1 : std::min(l, cpu_best_level())); }

// per-level tables (kern_*.cpp)
#define TLM_DECL(ns) namespace ns { const Kernels& table(); }
TLM_DECL(k_scalar)
#if defined(TLM_CPU_X86)
TLM_DECL(k_avx2)
TLM_DECL(k_avx2vnni)
TLM_DECL(k_avx512)
TLM_DECL(k_avx512vnni)
#endif
const Kernels& kernels(int level) {
#if defined(TLM_CPU_X86)
    switch (std::min(level, cpu_best_level())) {
        case L_AVX512_VNNI: return k_avx512vnni::table();
        case L_AVX512: return k_avx512::table();
        case L_AVX2_VNNI: return k_avx2vnni::table();
        case L_AVX2: return k_avx2::table();
        default: break;
    }
#endif
    (void) level;
    return k_scalar::table();
}

const ByteTabs& byte_tabs() {
    static const ByteTabs* t = [] {
        ByteTabs* b = new ByteTabs();
        for (int i = 0; i < 256; ++i) {
            b->ue4m3h[i] = ue4m3_half((uint8_t) i); b->e8m0h[i] = e8m0_half((uint8_t) i); b->e4m3[i] = f8e4m3((uint8_t) i);
            b->iq4p[i] = (uint16_t) ((uint8_t) k_iq4nl_h[i & 15] | (uint8_t) k_iq4nl_h[i >> 4] << 8);
            b->fp4p[i] = (uint16_t) ((uint8_t) k_fp4_h[i & 15] | (uint8_t) k_fp4_h[i >> 4] << 8);
        }
        return b;
    }();
    return *t;
}
const CodeTabs& code_tabs() {
    static const CodeTabs* t = [] {
        CodeTabs* c = new CodeTabs();
        auto row8 = [](int g, int r, int mul, int add) {
            uint64_t v = 0;
            for (int i = 0; i < 8; ++i) v |= (uint64_t) (uint8_t) (int8_t) (mul * grid_value(g, r, i) + add) << (8 * i);
            return v;
        };
        auto row4 = [](int g, int r) {
            uint32_t v = 0;
            for (int i = 0; i < 4; ++i) v |= (uint32_t) (uint8_t) grid_value(g, r, i) << (8 * i);
            return v;
        };
        for (int r = 0; r < 256; ++r) c->g2xxs[r] = row8(G_IQ2XXS, r, 1, 0);
        for (int r = 0; r < 512; ++r) c->g2xs[r] = row8(G_IQ2XS, r, 1, 0);
        for (int r = 0; r < 1024; ++r) c->g2s[r] = row8(G_IQ2S, r, 1, 0);
        for (int r = 0; r < 2048; ++r) c->g1s8[r] = row8(G_IQ1S, r, 8, 0);
        for (int r = 0; r < 256; ++r) c->g3xxs[r] = row4(G_IQ3XXS, r);
        for (int r = 0; r < 512; ++r) c->g3s[r] = row4(G_IQ3S, r);
        auto mask = [](int bits) { uint64_t m = 0; for (int i = 0; i < 8; ++i) if (bits >> i & 1) m |= (uint64_t) 0xff << (8 * i); return m; };
        for (int i = 0; i < 128; ++i) c->sign7[i] = mask(sign7(i));
        for (int i = 0; i < 256; ++i) c->sign8[i] = mask(i);
        for (int b = 0; b < 256; ++b) {
            uint64_t q = 0;
            for (int i = 0; i < 8; ++i) q |= (uint64_t) (uint8_t) (int8_t) (b >> i & 1 ? 1 : -1) << (8 * i);
            c->q1[b] = q;
            uint32_t q2 = 0;
            for (int i = 0; i < 4; ++i) q2 |= (uint32_t) (uint8_t) (int8_t) (((b >> (2 * i)) & 3) - 1) << (8 * i);
            c->q2[b] = q2;
            for (int n = 0; n < 5; ++n) c->tq1[n][b] = (int8_t) tq1_trit((uint8_t) b, n);
        }
        return c;
    }();
    return *t;
}

bool type_ok(int type) { return k_scalar::table().type_ok(type); }
void rows(int type, const uint8_t* w, size_t rs, int nrows, int n, const ActRow* a, int ntok, float* const* out) {
    kernels(cpu_level()).rows(type, w, rs, nrows, n, a, ntok, out);
}
void rows_level(int level, int type, const uint8_t* w, size_t rs, int nrows, int n, const ActRow* a, int ntok,
                float* const* out) {
    kernels(level).rows(type, w, rs, nrows, n, a, ntok, out);
}

// ---------------------------------------------------------------------------------------------------------------
// input quantizing: 32 numbers a block, d = max|x| / 127, codes rounded to nearest
void quantize_act(const float* x, int n, int8_t* q, float* d, float* ds, int16_t* s16) {
    for (int b = 0; b < n / 32; ++b) {
        const float* xb = x + 32 * b;
        float amax = 0;
        for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(xb[i]));
        const float db = amax / 127.0f, id = amax > 0 ? 127.0f / amax : 0.0f;
        int sum0 = 0, sum1 = 0;
        for (int i = 0; i < 32; ++i) {
            const int v = (int) std::nearbyint(xb[i] * id);
            q[32 * b + i] = (int8_t) v;
            (i < 16 ? sum0 : sum1) += v;
        }
        d[b] = db;
        ds[b] = db * (float) (sum0 + sum1);
        s16[2 * b] = (int16_t) sum0;
        s16[2 * b + 1] = (int16_t) sum1;
    }
}

void ActBuf::resize(int rows, int n) {
    rows_ = rows; n_ = n;
    const size_t nb = (size_t) rows * (n / 32);
    if (q_.size() < (size_t) rows * n + 64) q_.resize((size_t) rows * n + 64);
    if (d_.size() < nb) { d_.resize(nb); ds_.resize(nb); s16_.resize(2 * nb); ds16_.resize(2 * nb); d8_.resize(8 * nb + 16); }
    if (x_.size() < (size_t) rows) x_.resize(rows);
}
static bool round_fast() { static const bool on = !(std::getenv("TIERLM_RAMX_ROUND") && std::getenv("TIERLM_RAMX_ROUND")[0] == '0'); return on; }
void ActBuf::quantize(int r, const float* x) {
    const size_t nb = n_ / 32;
    x_[r] = x;
    if (n_ % 32 ) return;
    float* d = d_.data() + r * nb;
    const int16_t* s16 = s16_.data() + 2 * r * nb;
    // (the same numbers, many at a time. TIERLM_RAMX_ROUND=0: one at a time, and a reply's inputs on one core, as before)
    if (round_fast()) kernels(cpu_level()).f->quant_act(x, n_, q_.data() + (size_t) r * n_, nullptr, d, ds_.data() + r * nb, s16_.data() + 2 * r * nb);
    else quantize_act(x, n_, q_.data() + (size_t) r * n_, d, ds_.data() + r * nb, s16_.data() + 2 * r * nb);
    float* d8 = d8_.data() + 8 * r * nb;
    float* ds16 = ds16_.data() + 2 * r * nb;
    for (size_t b = 0; b < nb; ++b) {
        for (int i = 0; i < 8; ++i) d8[8 * b + i] = d[b];
        ds16[2 * b] = d[b] * s16[2 * b];
        ds16[2 * b + 1] = d[b] * s16[2 * b + 1];
    }
}
ActRow ActBuf::row(int r) const {
    const size_t nb = n_ / 32;
    ActRow a;
    a.x = x_[r];
    a.q = q_.data() + (size_t) r * n_;
    a.d = d_.data() + r * nb;
    a.ds = ds_.data() + r * nb;
    a.s16 = s16_.data() + 2 * r * nb;
    a.d8 = d8_.data() + 8 * r * nb;
    a.ds16 = ds16_.data() + 2 * r * nb;
    return a;
}

// ---------------------------------------------------------------------------------------------------------------
// pool: workers wait on an atomic generation number (spin a while, then block in atomic::wait), take tasks from a
// shared counter, and count themselves out.
static inline void cpu_relax() {
#if defined(__x86_64__) || defined(_M_X64)
    _mm_pause();
#endif
}

struct Pool::Impl {
    std::vector<std::thread> th;
    std::atomic<uint32_t> gen{0};
    std::atomic<int> next{0}, left{0};
    std::atomic<bool> stop{false};
    int n_tasks = 0;
    void (*fn)(void*, int, int) = nullptr;
    void (*each)(void*, int) = nullptr;     // run_each's job (fn null)
    void* ctx = nullptr;
    void work(int thread) {
        if (each) { each(ctx, thread); return; }
        for (;;) {
            const int t = next.fetch_add(1, std::memory_order_relaxed);
            if (t >= n_tasks) break;
            fn(ctx, t, thread);
        }
    }
    void loop(int thread) {
        uint32_t seen = 0;
        for (;;) {
            uint32_t g = gen.load(std::memory_order_acquire);
            for (int i = 0; g == seen && i < 20000; ++i) { cpu_relax(); g = gen.load(std::memory_order_acquire); }
            if (g == seen) { gen.wait(seen, std::memory_order_acquire); continue; }
            seen = g;
            if (stop.load(std::memory_order_relaxed)) return;
            work(thread);
            left.fetch_sub(1, std::memory_order_acq_rel);
        }
    }
    void go(int n) {                         // start the others, work as thread 0, wait for them
        next.store(0, std::memory_order_relaxed);
        left.store(n - 1, std::memory_order_relaxed);
        gen.fetch_add(1, std::memory_order_release);
        gen.notify_all();
        work(0);
        for (int i = 0; left.load(std::memory_order_acquire) != 0; ++i) {
            cpu_relax();
            if (i > 20000) std::this_thread::yield();    // a pool thread lost its core: let it have ours
        }
    }
};

Pool::Pool(int threads, ThreadInit init, void* init_user) : n_(std::max(1, threads)), im_(new Impl) {
    for (int i = 1; i < n_; ++i) im_->th.emplace_back([this, i, init, init_user] { if (init) init(i, init_user); im_->loop(i); });
}
Pool::~Pool() {
    im_->stop.store(true);
    im_->gen.fetch_add(1, std::memory_order_release);
    im_->gen.notify_all();
    for (auto& t : im_->th) t.join();
    delete im_;
}
void Pool::run(int n_tasks, void (*fn)(void*, int, int), void* ctx) {
    if (n_tasks <= 0) return;
    if (n_ == 1 || n_tasks == 1) { for (int t = 0; t < n_tasks; ++t) fn(ctx, t, 0); return; }
    Impl& m = *im_;
    m.fn = fn; m.each = nullptr; m.ctx = ctx; m.n_tasks = n_tasks;
    m.go(n_);
}
void Pool::run_each(void (*fn)(void*, int), void* ctx) {
    if (n_ == 1) { fn(ctx, 0); return; }
    Impl& m = *im_;
    m.fn = nullptr; m.each = fn; m.ctx = ctx; m.n_tasks = 0;
    m.go(n_);
}

void Barrier::wait() {
    if (n_ <= 1) return;
    const uint32_t ph = phase_.load(std::memory_order_acquire);
    if (count_.fetch_add(1, std::memory_order_acq_rel) == n_ - 1) {
        count_.store(0, std::memory_order_relaxed);
        phase_.fetch_add(1, std::memory_order_acq_rel);
        return;
    }
    for (int i = 0; phase_.load(std::memory_order_acquire) == ph; ++i) {
        cpu_relax();
        if (i > 2000) std::this_thread::yield();
    }
}

// ---------------------------------------------------------------------------------------------------------------
// dense rows
void gemv(Pool& pool, int type, const uint8_t* w, size_t rs, int nrows, int n, const float* x, size_t x_stride,
          int ntok, float* out, size_t out_stride, const float* bias) {
    thread_local ActBuf ab_tl;                // (the caller's; workers reach it through this reference, not their own)
    ActBuf& ab = ab_tl;
    ab.resize(ntok, n);
    for (int t = 0; t < ntok; ++t) ab.quantize(t, x + (size_t) t * x_stride);
    const Kernels& K = kernels(cpu_level());
    const int chunk = std::max(16, std::min(256, nrows / (pool.threads() * 8) / 16 * 16));
    const int n_tasks = (nrows + chunk - 1) / chunk;
    pool.run(n_tasks, [&](int task, int) {
        const int r0 = task * chunk, nr = std::min(chunk, nrows - r0);
        for (int t0 = 0; t0 < ntok; t0 += kMaxTok) {
            const int nt = std::min(kMaxTok, ntok - t0);
            ActRow a[kMaxTok];
            float* o[kMaxTok];
            for (int i = 0; i < nt; ++i) { a[i] = ab.row(t0 + i); o[i] = out + (size_t) (t0 + i) * out_stride + r0; }
            K.rows(type, w + (size_t) r0 * rs, rs, nr, n, a, nt, o);
            if (bias) for (int i = 0; i < nt; ++i) for (int r = 0; r < nr; ++r) o[i][r] += bias[r0 + r];
        }
    });
}

// ---------------------------------------------------------------------------------------------------------------
// experts
static inline float silu(float x) { return x / (1.0f + std::exp(-x)); }
static inline float sigm(float x) { return 1.0f / (1.0f + std::exp(-x)); }
void act_apply(Act a, float clamp, float alpha, float beta, int n, const float* g, const float* u, float* out) {
    switch (a) {
        case Act::SwiGlu:
            if (clamp > 0) for (int i = 0; i < n; ++i) out[i] = silu(std::min(g[i], clamp)) * std::max(-clamp, std::min(u[i], clamp));
            else for (int i = 0; i < n; ++i) out[i] = silu(g[i]) * u[i];
            break;
        case Act::GeGlu:
            for (int i = 0; i < n; ++i) {
                const float x = g[i];
                out[i] = 0.5f * x * (1.0f + std::tanh(0.79788456080286535588f * x * (1.0f + 0.044715f * x * x))) * u[i];
            }
            break;
        case Act::SwiGluOai:
            for (int i = 0; i < n; ++i) {
                const float x = std::min(g[i], clamp), y = std::max(-clamp, std::min(u[i], clamp));
                out[i] = x / (1.0f + std::exp(-alpha * x)) * (y + 1.0f);
            }
            break;
        case Act::Relu2:
            if (clamp > 0) {
                // tanh by its continued fraction (within 1e-7 of it up to 1.5), in a loop the compiler can run several
                // numbers wide; the few larger ones after it
                const float inv = 1.0f / clamp, big = 1.5f;
                float mx = 0.0f;
                for (int i = 0; i < n; ++i) {
                    const float x = (u[i] > 0.0f ? u[i] : 0.0f) * inv, x2 = x * x;
                    const float t = clamp * x * (135135.0f + x2 * (17325.0f + x2 * (378.0f + x2))) / (135135.0f + x2 * (62370.0f + x2 * (3150.0f + x2 * 28.0f)));
                    out[i] = t * t;
                    mx = mx > x ? mx : x;
                }
                if (mx > big)
                    for (int i = 0; i < n; ++i)
                        if (u[i] * inv > big) { const float t = clamp * std::tanh(u[i] * inv); out[i] = t * t; }
                break;
            }
            for (int i = 0; i < n; ++i) {
                float x = clamp > 0 ? clamp * std::tanh(u[i] / clamp) : u[i];
                x = x > 0 ? x : 0;
                out[i] = x * x;
            }
            break;
        case Act::SoftcapSwiGlu:
            for (int i = 0; i < n; ++i)
                out[i] = alpha * std::tanh(g[i] / alpha) * beta * std::tanh(u[i] / beta) * sigm(g[i]);
            break;
    }
}

static bool expert_run(Pool& pool, const ExpertLayerCpu& L, int n_tok, int nu, const float* x, const int32_t* ids,
                       const float* w, float* out, ExpertScratch& s, bool per_pick, const int32_t* tok = nullptr, int n_pairs = 0) {
    const int np = tok ? n_pairs : n_tok * nu, ff = L.ff, d = L.d;     // (tok: pick i is token tok[i]'s, packed)
    const bool relu2 = L.act == Act::Relu2, joined = L.gate_up.base != nullptr;
    const Kernels& K = kernels(cpu_level());
    const auto rows_fn = per_pick ? K.rows_same : K.rows;
    std::chrono::steady_clock::time_point tick = s.ms ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point();
    auto part = [&](int i) { if (!s.ms) return; const auto t = std::chrono::steady_clock::now(); s.ms[i] += std::chrono::duration<double, std::milli>(t - tick).count(); tick = t; };
    // group the picks by expert (stable: token, then pick order inside a group)
    s.order.clear(); s.group_start.clear(); s.group_expert.clear();
    {
        thread_local std::vector<std::pair<int, int>> v;
        v.clear();
        for (int i = 0; i < np; ++i) if (ids[i] >= 0) v.push_back({ids[i], i});
        std::stable_sort(v.begin(), v.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
        for (size_t i = 0; i < v.size(); ++i) {
            if (i == 0 || v[i].first != v[i - 1].first) { s.group_start.push_back((int) i); s.group_expert.push_back(v[i].first); }
            s.order.push_back(v[i].second);
        }
        s.group_start.push_back((int) v.size());
    }
    const int ng = (int) s.group_expert.size();
    if (ng == 0) { if (!per_pick) std::memset(out, 0, sizeof(float) * (size_t) d * n_tok); return true; }
    if (L.ahead && !L.ahead(L.ahead_user, s.group_expert.data(), ng)) return false;
    s.xin.resize(n_tok, L.xw);
    if (n_tok <= 16 && round_fast()) pool.run(n_tok, [&](int t, int) { s.xin.quantize(t, x + (size_t) t * L.xw); });
    else if (n_tok <= 16) for (int t = 0; t < n_tok; ++t) s.xin.quantize(t, x + (size_t) t * L.xw);
    else pool.run((n_tok + 7) / 8, [&](int g, int) { for (int t = g * 8; t < std::min(n_tok, g * 8 + 8); ++t) s.xin.quantize(t, x + (size_t) t * L.xw); });
    if (s.gu.size() < (size_t) np * 2 * ff) s.gu.resize((size_t) np * 2 * ff);
    if (s.act.size() < (size_t) np * ff) s.act.resize((size_t) np * ff);

    part(0);
    // A: gate and up rows of each expert group (relu2: up only). Task = (group, chunk of rows).
    const int rows_a = relu2 ? ff : 2 * ff;
    const int ca = 64, chunks_a = (rows_a + ca - 1) / ca;
    pool.run(ng * chunks_a, [&](int task, int) {
        const int g = task / chunks_a, r0 = (task % chunks_a) * ca, nr = std::min(ca, rows_a - r0);
        const int e = s.group_expert[g];
        for (int p0 = s.group_start[g]; p0 < s.group_start[g + 1]; p0 += kMaxTok) {
            const int nt = std::min(kMaxTok, s.group_start[g + 1] - p0);
            ActRow a[kMaxTok];
            float* o[kMaxTok];
            // rows [r0, r0+nr) in "gate|up" numbering; relu2: up rows stored at ff.. (gate part unused)
            int lo = r0, hi = r0 + nr;
            auto pass = [&](const ExpertMat& M, int mrow0, int nrr, int dst0, bool is_up) {
                for (int i = 0; i < nt; ++i) {
                    const int pk = s.order[p0 + i];
                    a[i] = s.xin.row(tok ? tok[pk] : pk / nu);
                    o[i] = s.gu.data() + (size_t) pk * 2 * ff + dst0;
                }
                rows_fn(M.type, M.expert(e) + (size_t) mrow0 * M.rs, M.rs, nrr, L.xw, a, nt, o);
                const ExpertMat& SB = joined ? L.gate_up : M;   // scale: per matrix (joined: one for both)
                const float sc = SB.scale ? SB.scale[e] : 1.0f;
                const ExpertMat& BM = joined ? (is_up ? L.up : L.gate) : M;   // biases: given per half
                const float* b = BM.bias ? BM.bias_row(e) + (dst0 - (is_up ? ff : 0)) : nullptr;
                if (sc != 1.0f || b) for (int i = 0; i < nt; ++i) for (int r = 0; r < nrr; ++r) o[i][r] = o[i][r] * sc + (b ? b[r] : 0.0f);
            };
            if (relu2) { pass(L.up, lo, hi - lo, ff + lo, true); continue; }
            if (joined) {
                // joined rows: gate part [lo, min(hi, ff)), up part [max(lo, ff), hi)
                if (lo < ff) pass(L.gate_up, lo, std::min(hi, ff) - lo, lo, false);
                if (hi > ff) { const int a0 = std::max(lo, ff); pass(L.gate_up, a0, hi - a0, a0, true); }
            } else {
                if (lo < ff) pass(L.gate, lo, std::min(hi, ff) - lo, lo, false);
                if (hi > ff) { const int a0 = std::max(lo, ff); pass(L.up, a0 - ff, hi - a0, a0, true); }
            }
        }
    });
    part(1);
    // B1: each pick's activation, quantized for the down rows
    s.pick.resize(np, ff);
    pool.run(ng, [&](int g, int) {
        for (int p = s.group_start[g]; p < s.group_start[g + 1]; ++p) {
            const int pk = s.order[p];
            const float* gu = s.gu.data() + (size_t) pk * 2 * ff;
            float* av = s.act.data() + (size_t) pk * ff;
            act_apply(L.act, L.clamp, L.alpha, L.beta, ff, gu, gu + ff, av);
            s.pick.quantize(pk, av);
        }
    });
    part(2);
    // B2: down rows for a chunk of outputs; each pick's product, then the weighted sum in pick order
    const int cb = 32, chunks_b = (d + cb - 1) / cb, nth = pool.threads();
    if (s.tmp.size() < (size_t) nth * np * cb) s.tmp.resize((size_t) nth * np * cb);
    pool.run(chunks_b, [&](int task, int th) {
        const int r0 = task * cb, nr = std::min(cb, d - r0);
        float* tmp = s.tmp.data() + (size_t) th * np * cb;            // [pick][row]
        for (int g = 0; g < ng; ++g) {
            const int e = s.group_expert[g];
            const ExpertMat& M = L.down;
            for (int p0 = s.group_start[g]; p0 < s.group_start[g + 1]; p0 += kMaxTok) {
                const int nt = std::min(kMaxTok, s.group_start[g + 1] - p0);
                ActRow a[kMaxTok];
                float* o[kMaxTok];
                for (int i = 0; i < nt; ++i) { const int pk = s.order[p0 + i]; a[i] = s.pick.row(pk); o[i] = tmp + (size_t) pk * cb; }
                rows_fn(M.type, M.expert(e) + (size_t) r0 * M.rs, M.rs, nr, ff, a, nt, o);
                const float sc = M.scale ? M.scale[e] : 1.0f;
                const float* b = M.bias ? M.bias_row(e) + r0 : nullptr;
                if (sc != 1.0f || b) for (int i = 0; i < nt; ++i) for (int r = 0; r < nr; ++r) o[i][r] = o[i][r] * sc + (b ? b[r] : 0.0f);
            }
        }
        if (per_pick) {                                                // each pick's own rows, as computed
            for (int pk = 0; pk < np; ++pk)
                if (ids[pk] >= 0) std::memcpy(out + (size_t) pk * d + r0, tmp + (size_t) pk * cb, sizeof(float) * nr);
            return;
        }
        for (int t = 0; t < n_tok; ++t) {
            float* ot = out + (size_t) t * d + r0;
            bool first = true;
            for (int k = 0; k < nu; ++k) {
                const int pk = t * nu + k;
                if (ids[pk] < 0) continue;
                const float wk = w[pk];
                const float* v = tmp + (size_t) pk * cb;
                if (first) for (int r = 0; r < nr; ++r) ot[r] = v[r] * wk;
                else for (int r = 0; r < nr; ++r) ot[r] += v[r] * wk;
                first = false;
            }
            if (first) for (int r = 0; r < nr; ++r) ot[r] = 0.0f;
        }
    });
    part(3);
    return true;
}

bool expert_block(Pool& pool, const ExpertLayerCpu& L, int n_tok, int nu, const float* x, const int32_t* ids,
                  const float* w, float* out, ExpertScratch& s) {
    return expert_run(pool, L, n_tok, nu, x, ids, w, out, s, false);
}

bool expert_picks(Pool& pool, const ExpertLayerCpu& L, int n_tok, int nu, const float* x, const int32_t* ids,
                  float* out, ExpertScratch& s) {
    return expert_run(pool, L, n_tok, nu, x, ids, nullptr, out, s, true);
}

bool expert_pairs(Pool& pool, const ExpertLayerCpu& L, int n_tok, const float* x, int np, const int32_t* ids, const int32_t* tok,
                  float* out, ExpertScratch& s) {
    return expert_run(pool, L, n_tok, 1, x, ids, nullptr, out, s, true, tok, np);
}

bool mailbox_job(Pool& pool, Mailbox* mb, const ExpertLayerCpu& L, const int32_t* ram_index, ExpertScratch& s,
                 std::vector<int32_t>& ids_tmp, bool per_pick) {
    char* base = (char*) mb;
    const int n = mb->n_tok, nu = mb->n_used, mt = mb->max_tok;
    const int32_t* sel = (const int32_t*) (base + mb_ids_off(nu, mt));
    const float* w = (const float*) (base + mb_w_off(nu, mt));
    const float* x = (const float*) (base + mb_x_off(nu, mt));
    float* out = (float*) (base + mb_out_off(nu, mt, mb->x_dim));
    ids_tmp.resize((size_t) n * nu);
    for (int i = 0; i < n * nu; ++i) {
        int32_t id = sel[i];
        if (ram_index && id >= 0) id = ram_index[id];
        ids_tmp[i] = id;
    }
    if (per_pick) return expert_picks(pool, L, n, nu, x, ids_tmp.data(), out, s);
    return expert_block(pool, L, n, nu, x, ids_tmp.data(), w, out, s);
}

// ---------------------------------------------------------------------------------------------------------------
// context-memory rows
uint16_t f32_to_f16(float f) {
    uint32_t x;
    memcpy(&x, &f, 4);
    const uint32_t s = (x >> 16) & 0x8000, ax = x & 0x7fffffff;
    if (ax >= 0x7f800000) return (uint16_t) (s | 0x7c00 | (ax > 0x7f800000 ? 0x200 : 0));   // inf, nan
    if (ax >= 0x477ff000) return (uint16_t) (s | 0x7c00);                                    // rounds past 65504
    if (ax < 0x38800000) {                                                                   // half subnormal or 0
        if (ax < 0x33000000) return (uint16_t) s;
        const int e = (int) (ax >> 23);
        const uint32_t m = (ax & 0x7fffff) | 0x800000;
        const int sh = 126 - e;                                                              // value / 2^-24
        uint32_t r = m >> sh;
        const uint32_t rem = m & ((1u << sh) - 1), half = 1u << (sh - 1);
        if (rem > half || (rem == half && (r & 1))) ++r;
        return (uint16_t) (s | r);
    }
    uint32_t r = ((ax >> 13) - (112u << 10));
    const uint32_t rem = ax & 0x1fff;
    if (rem > 0x1000 || (rem == 0x1000 && (r & 1))) ++r;
    return (uint16_t) (s | r);
}
bool kv_type_ok(int t) { return t == T_F32 || t == T_F16 || t == T_Q8_0 || t == T_Q5_0 || t == T_Q4_0; }
size_t kv_head_bytes(int t, int hd) {
    switch (t) {
        case T_F32: return 4 * (size_t) hd;
        case T_F16: return 2 * (size_t) hd;
        case T_Q8_0: return (size_t) hd / 32 * 34;
        case T_Q5_0: return (size_t) hd / 32 * 22;
        case T_Q4_0: return (size_t) hd / 32 * 18;
        default: return 0;
    }
}
static inline void st16(uint8_t* p, uint16_t v) { p[0] = (uint8_t) v; p[1] = (uint8_t) (v >> 8); }
void kv_store(int t, const float* x, int hd, uint8_t* dst) {
    if (t == T_F32) { memcpy(dst, x, sizeof(float) * hd); return; }
    if (t == T_F16) { for (int i = 0; i < hd; ++i) st16(dst + 2 * i, f32_to_f16(x[i])); return; }
    for (int b = 0; b < hd / 32; ++b) {
        const float* xb = x + 32 * b;
        if (t == T_Q8_0) {
            uint8_t* o = dst + 34 * b;
            float amax = 0;
            for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(xb[i]));
            const float d = amax / 127.0f, id = d != 0 ? 1.0f / d : 0.0f;
            st16(o, f32_to_f16(d));
            for (int i = 0; i < 32; ++i) o[2 + i] = (uint8_t) (int8_t) std::round(xb[i] * id);
            continue;
        }
        float amax = 0, mx = 0;                          // the number of largest magnitude, with its sign
        for (int i = 0; i < 32; ++i) if (std::fabs(xb[i]) > amax) { amax = std::fabs(xb[i]); mx = xb[i]; }
        if (t == T_Q4_0) {
            uint8_t* o = dst + 18 * b;
            const float d = mx / -8.0f, id = d != 0 ? 1.0f / d : 0.0f;
            st16(o, f32_to_f16(d));
            for (int i = 0; i < 16; ++i) {
                const int a = std::min(15, (int) (xb[i] * id + 8.5f)), c = std::min(15, (int) (xb[i + 16] * id + 8.5f));
                o[2 + i] = (uint8_t) (a | (c << 4));
            }
        } else {                                         // Q5_0
            uint8_t* o = dst + 22 * b;
            const float d = mx / -16.0f, id = d != 0 ? 1.0f / d : 0.0f;
            st16(o, f32_to_f16(d));
            uint32_t qh = 0;
            for (int i = 0; i < 16; ++i) {
                const int a = std::min(31, (int) (xb[i] * id + 16.5f)), c = std::min(31, (int) (xb[i + 16] * id + 16.5f));
                o[6 + i] = (uint8_t) ((a & 15) | ((c & 15) << 4));
                qh |= (uint32_t) (a >> 4) << i;
                qh |= (uint32_t) (c >> 4) << (i + 16);
            }
            memcpy(o + 2, &qh, 4);
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------
// attention: tasks = (kv head, run of slots); each gives partial (max, sum, value sums) for the group's queries;
// then the parts are merged per query (with the head's sink, if any).
void attention(Pool& pool, const AttnParams& p, const KvCache& kv, int n_tok, const float* q, const int32_t* qpos,
               float* out, AttnScratch& s, int level, size_t q_stride, size_t out_stride) {
    const Kernels& K = kernels(level < 0 ? cpu_level() : level);
    const int G = p.n_head / p.n_kv_head, nq = G * n_tok, hk = p.hd_k, hv = p.hd_v;
    const float scale = p.scale > 0 ? p.scale : 1.0f / std::sqrt((float) hk);
    // positions held and what each query may see
    const int first_held = kv.ring > 0 ? std::max(0, kv.n_kv - kv.ring) : 0;
    int need_lo = kv.n_kv, need_hi = -1;
    if (!q_stride) q_stride = (size_t) p.n_head * hk;
    if (!out_stride) out_stride = (size_t) p.n_head * hv;
    std::vector<int>& lo = s.lo;
    std::vector<int>& hi = s.hi;
    lo.resize(nq); hi.resize(nq);
    for (int t = 0; t < n_tok; ++t) {
        int a = first_held, b = kv.n_kv - 1;
        if (p.causal) b = std::min(b, (int) qpos[t]);
        if (p.window > 0) a = std::max(a, (int) qpos[t] - p.window + 1);
        for (int g = 0; g < G; ++g) { lo[g * n_tok + t] = a; hi[g * n_tok + t] = b; }
        if (a <= b) { need_lo = std::min(need_lo, a); need_hi = std::max(need_hi, b); }
    }
    // scaled queries, [n_head][n_tok][hk] so a group's are together
    std::vector<float>& qs = s.qs;
    qs.resize((size_t) p.n_head * n_tok * hk);
    for (int t = 0; t < n_tok; ++t)
        for (int h = 0; h < p.n_head; ++h)
            for (int i = 0; i < hk; ++i) qs[((size_t) h * n_tok + t) * hk + i] = q[t * q_stride + (size_t) h * hk + i] * scale;
    // runs of positions, contiguous in slots (a ring wraps once at most)
    struct Seg { int s0, s1, pos0; };
    thread_local std::vector<Seg> segs_tl;
    std::vector<Seg>& segs = segs_tl;
    segs.clear();
    if (need_hi >= need_lo) {
        const int span = need_hi - need_lo + 1;
        const int target = std::max(1, pool.threads() * 4 / std::max(1, p.n_kv_head));
        int run = std::max(64, (span + target - 1) / target);
        run = (run + 31) / 32 * 32;
        for (int a = need_lo; a <= need_hi; a += run) {
            const int b = std::min(need_hi + 1, a + run);
            if (kv.ring > 0) {
                const int sa = a % kv.ring, len = b - a;
                if (sa + len <= kv.ring) segs.push_back({sa, sa + len, a});
                else { const int l1 = kv.ring - sa; segs.push_back({sa, kv.ring, a}); segs.push_back({0, len - l1, a + l1}); }
            } else segs.push_back({a, b, a});
        }
    }
    const int nseg = (int) segs.size(), per = 2 + hv;
    s.part.resize((size_t) p.n_kv_head * nseg * nq * per);
    const size_t work_per = attn_scratch_floats(nq, hk, hv);
    s.work.resize(work_per * pool.threads());
    pool.run(p.n_kv_head * nseg, [&](int task, int th) {
        const int h = task / nseg, sg = task % nseg;
        const float* qp[512];
        thread_local std::vector<const float*> qv;
        const float** qq = qp;
        if (nq > 512) { qv.resize(nq); qq = qv.data(); }
        for (int i = 0; i < nq; ++i) qq[i] = qs.data() + ((size_t) (h * G) * n_tok + i) * hk;   // i = g * n_tok + t
        float* base = s.part.data() + (size_t) task * nq * per;
        AttnTile tl;
        tl.p = &p; tl.kv = &kv; tl.kvh = h;
        tl.s0 = segs[sg].s0; tl.s1 = segs[sg].s1; tl.pos0 = segs[sg].pos0;
        tl.nq = nq; tl.q = qq; tl.lo = lo.data(); tl.hi = hi.data();
        tl.m = base; tl.l = base + nq; tl.acc = base + 2 * nq;
        tl.scratch = s.work.data() + work_per * th;
        K.attn_tile(tl);
    });
    // merge
    for (int h = 0; h < p.n_kv_head; ++h)
        for (int i = 0; i < nq; ++i) {
            const int g = i / n_tok, t = i % n_tok, head = h * G + g;
            float M = -INFINITY;
            for (int sg = 0; sg < nseg; ++sg) M = std::max(M, s.part[((size_t) (h * nseg + sg) * nq) * per + i]);
            const float sink = p.sinks ? p.sinks[head] : -INFINITY;
            const float Mt = std::max(M, sink);
            float* o = out + t * out_stride + (size_t) head * hv;
            for (int j = 0; j < hv; ++j) o[j] = 0;
            if (Mt == -INFINITY) continue;                       // nothing to see: zeros
            float L = p.sinks ? std::exp(sink - Mt) : 0.0f;
            for (int sg = 0; sg < nseg; ++sg) {
                const float* base = s.part.data() + (size_t) (h * nseg + sg) * nq * per;
                const float m = base[i];
                if (m == -INFINITY) continue;
                const float f = std::exp(m - Mt);
                L += base[nq + i] * f;
                const float* a = base + 2 * nq + (size_t) i * hv;
                for (int j = 0; j < hv; ++j) o[j] += a[j] * f;
            }
            const float inv = L > 0 ? 1.0f / L : 0.0f;
            for (int j = 0; j < hv; ++j) o[j] *= inv;
        }
}

} // namespace cpu
} // namespace tlm
