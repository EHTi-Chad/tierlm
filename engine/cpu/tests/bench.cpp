// tierlm engine, CPU kernels: microbenchmarks. Weight bytes read per second against this box's own read bandwidth.
//
//   tlm_cpu_bench [MB of weights, default 512; 0: section 0 only] [reps, default 5]
//
// 0. in cache: a 1 MB matrix (stays in L2), 1 thread, every level: the kernels' own speed with no memory limit
// 1. read bandwidth: sum of a large buffer, 1..N threads (the ceiling for any row product)
// 2. gemv per type: a matrix of ~MB weights times 1 and 4 tokens, per level (scalar, avx2, best), 1..N threads
// 3. one MoE layer (Qwen-like: width 2048, expert 1024, 8 picks of 64 RAM experts), 1 and 4 tokens
// 4. attention over 32K positions of f16 / q8_0 context memory, 32 heads / 4 kv heads, hd 128
// Every figure is the median of `reps` runs (best in brackets): other work on the machine moves them.
#include "../cpu.h"
#include "../../quant.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <thread>
#include <vector>
#include <immintrin.h>

using namespace tlm;
using namespace tlm::cpu;
using clk = std::chrono::steady_clock;

static double secs(clk::time_point a, clk::time_point b) { return std::chrono::duration<double>(b - a).count(); }
static int g_reps = 5;
template <class F> static void timed(F&& f, double& med, double& best) {
    std::vector<double> t;
    f();                                                        // warm
    for (int i = 0; i < g_reps; ++i) { const auto a = clk::now(); f(); t.push_back(secs(a, clk::now())); }
    std::sort(t.begin(), t.end());
    med = t[t.size() / 2]; best = t[0];
}

static void fill_random(std::vector<uint8_t>& v, int type, int n, int rows) {
    std::mt19937 r(7);
    for (auto& b : v) b = (uint8_t) r();
    const TypeInfo ti = qtype_info(type);
    if (ti.blk == 1) {                                          // float types: small sane numbers
        for (size_t i = 0; i + 1 < v.size(); i += 2) { v[i] = 0; v[i + 1] = (uint8_t) (0x30 + (r() & 7)); }
        return;
    }
    // scale fields: plain halves near 0.01 (random bytes there would give NaNs and denormals, which time differently)
    for (size_t b = 0; b + ti.bytes <= v.size(); b += ti.bytes) {
        uint8_t* p = v.data() + b;
        auto h = [&](int off) { p[off] = (uint8_t) r(); p[off + 1] = 0x20; };
        switch (type) {
            case T_Q4_0: case T_Q5_0: case T_Q8_0: case T_IQ4_NL: case T_IQ4_XS: h(0); break;
            case T_Q4_1: case T_Q5_1: case T_Q4_K: case T_Q5_K: h(0); h(2); break;
            case T_Q6_K: h(208); break;
            case T_Q2_K: h(80); h(82); break;
            case T_Q3_K: h(108); break;
            case T_MXFP4: p[0] = (uint8_t) (120 + r() % 8); break;
            case T_NVFP4: for (int s = 0; s < 4; ++s) p[s] = (uint8_t) (0x20 + r() % 0x30); break;
            case T_IQ2_XXS: case T_IQ2_XS: case T_IQ2_S: case T_IQ3_XXS: case T_IQ3_S: case T_IQ1_S: case T_Q1_0: case T_Q2_0: h(0); break;
            case T_TQ1_0: h(52); break;
            case T_TQ2_0: h(64); break;
            case T_IQ1_M: for (int k = 0; k < 4; ++k) p[49 + 2 * k] = (uint8_t) ((p[49 + 2 * k] & 0x0f) | ((k == 3 ? 2 : 0) << 4)); break;
            default: break;
        }
    }
    (void) n; (void) rows;
}

int main(int argc, char** argv) {
    const size_t MB = argc > 1 ? (size_t) atoi(argv[1]) : 512;
    if (argc > 2) g_reps = atoi(argv[2]);
    const int hw = (int) std::thread::hardware_concurrency();
    const int best_lv = cpu_best_level();
    printf("CPU: %d threads, best level %s; weights %zu MB, median of %d runs [best]\n", hw, level_name(best_lv), MB, g_reps);

    // ---- 0. in cache
    printf("in cache (1 MB of weights, 1 thread, best of 30): GB/s of weights, tokens 1 / 4\n");
    {
        const int n = 4096;
        const int types0[] = {T_Q4_K, T_Q5_K, T_Q6_K, T_Q8_0, T_IQ4_XS, T_MXFP4, T_NVFP4, T_Q4_0, T_BF16, T_F16,
                              T_IQ2_XXS, T_IQ2_XS, T_IQ2_S, T_IQ3_XXS, T_IQ3_S, T_IQ1_S, T_IQ1_M, T_TQ1_0, T_TQ2_0,
                              T_Q1_0, T_Q2_0};
        std::vector<float> x(4 * n);
        std::mt19937 r(1);
        for (auto& v : x) v = std::normal_distribution<float>()(r);
        ActBuf ab;
        ab.resize(4, n);
        for (int k = 0; k < 4; ++k) ab.quantize(k, x.data() + (size_t) k * n);
        printf("%-8s", "type");
        for (int lv = 0; lv <= best_lv; ++lv) printf(" %13s", level_name(lv));
        printf("\n");
        for (int t : types0) {
            const size_t rs = row_bytes(t, n);
            const int nr = (int) ((1u << 20) / rs);
            std::vector<uint8_t> W(rs * nr);
            fill_random(W, t, n, nr);
            std::vector<float> out(4 * (size_t) nr);
            printf("%-8s", qtype_info(t).name);
            for (int lv = 0; lv <= best_lv; ++lv) {
                double g[2];
                for (int k = 0; k < 2; ++k) {
                    const int nt = k ? 4 : 1;
                    ActRow a[4]; float* o[4];
                    for (int i = 0; i < 4; ++i) { a[i] = ab.row(i); o[i] = out.data() + (size_t) i * nr; }
                    double bt = 1e9;
                    for (int rep = 0; rep < 30; ++rep) {
                        const auto t0 = clk::now();
                        rows_level(lv, t, W.data(), rs, nr, n, a, nt, o);
                        bt = std::min(bt, secs(t0, clk::now()));
                    }
                    g[k] = rs * (double) nr / bt / 1e9;
                }
                printf("   %5.1f /%5.1f", g[0], g[1]);
            }
            printf("\n");
        }
        printf("\n");
    }
    if (MB == 0) return 0;

    // ---- 1. read bandwidth
    std::vector<double> bw(hw + 1, 0);
    {
        const size_t n = MB * 1024 * 1024 / sizeof(float);
        std::vector<float> buf(n, 1.0f);
        for (int th = 1; th <= hw; ++th) {
            Pool pool(th);
            std::vector<float> part(th * 16);
            double med, best;
            timed([&] {
                const size_t per = n / th / 16 * 16;
                pool.run(th, [&](int task, int) {
                    const float* p = buf.data() + per * task;
                    __m128 a0 = _mm_setzero_ps(), a1 = a0, a2 = a0, a3 = a0;
                    for (size_t i = 0; i < per; i += 16) {
                        a0 = _mm_add_ps(a0, _mm_load_ps(p + i)); a1 = _mm_add_ps(a1, _mm_load_ps(p + i + 4));
                        a2 = _mm_add_ps(a2, _mm_load_ps(p + i + 8)); a3 = _mm_add_ps(a3, _mm_load_ps(p + i + 12));
                    }
                    _mm_storeu_ps(&part[task * 16], _mm_add_ps(_mm_add_ps(a0, a1), _mm_add_ps(a2, a3)));
                });
            }, med, best);
            bw[th] = n * 4.0 / med / 1e9;
            printf("read bandwidth, %d thread%s: %.1f GB/s [%.1f]\n", th, th > 1 ? "s" : "", bw[th], n * 4.0 / best / 1e9);
        }
    }

    // ---- 2. gemv per type
    printf("\ngemv: GB/s of weights read (and %% of the same thread count's read bandwidth)\n");
    printf("%-8s %-12s %5s", "type", "level", "tok");
    for (int th = 1; th <= hw; ++th) printf("   %d thr          ", th);
    printf("\n");
    const int types[] = {T_Q4_K, T_Q5_K, T_Q6_K, T_Q8_0, T_IQ4_XS, T_MXFP4, T_NVFP4, T_Q4_0, T_BF16, T_F16};
    const int n = 4096;
    for (int t : types) {
        const size_t rs = row_bytes(t, n);
        const int nrows = (int) (MB * 1024 * 1024 / rs);
        std::vector<uint8_t> W(rs * nrows);
        fill_random(W, t, n, nrows);
        std::vector<float> x(4 * n), out(4 * (size_t) nrows);
        std::mt19937 r(3);
        for (auto& v : x) v = std::normal_distribution<float>()(r);
        std::vector<int> lvls = {best_lv};
        if (t == T_Q4_K || t == T_NVFP4 || t == T_BF16) { lvls = {L_SCALAR, L_AVX2}; if (best_lv >= L_AVX2_VNNI) lvls.push_back(L_AVX2_VNNI); if (best_lv >= L_AVX512) lvls.push_back(L_AVX512); if (best_lv >= L_AVX512_VNNI) lvls.push_back(L_AVX512_VNNI); }
        for (int lv : lvls) {
            set_cpu_level(lv);
            for (int nt : {1, 4}) {
                if (lv == L_SCALAR && nt == 4) continue;
                printf("%-8s %-12s %5d", qtype_info(t).name, level_name(lv), nt);
                for (int th = 1; th <= hw; ++th) {
                    Pool pool(th);
                    double med, best;
                    timed([&] { gemv(pool, t, W.data(), rs, nrows, n, x.data(), n, nt, out.data(), nrows); }, med, best);
                    const double gbs = rs * (double) nrows / med / 1e9;
                    printf("   %5.1f (%3.0f%%) [%4.1f]", gbs, 100 * gbs / bw[th], rs * (double) nrows / best / 1e9);
                }
                printf("\n");
                fflush(stdout);
            }
        }
    }
    set_cpu_level(-1);

    // ---- 3. one MoE layer
    printf("\nMoE layer: width 2048, expert width 1024 (gate+up joined), 64 RAM experts, 8 picks a token\n");
    for (int t : {T_NVFP4, T_Q4_K, T_MXFP4}) {
        const int E = 64, xw = 2048, ff = 1024, d = 2048, nu = 8;
        const size_t rgu = row_bytes(t, xw), rdn = row_bytes(t, ff);
        std::vector<uint8_t> GU(rgu * 2 * ff * E), DN(rdn * d * E);
        fill_random(GU, t, xw, 0); fill_random(DN, t, ff, 0);
        std::vector<float> sc(E, 1.0f);
        ExpertLayerCpu L;
        L.xw = xw; L.ff = ff; L.d = d;
        L.gate_up.base = GU.data(); L.gate_up.type = t; L.gate_up.rs = rgu; L.gate_up.es = rgu * 2 * ff;
        L.down.base = DN.data(); L.down.type = t; L.down.rs = rdn; L.down.es = rdn * d;
        if (t == T_NVFP4) { L.gate_up.scale = sc.data(); L.down.scale = sc.data(); }
        ExpertScratch s;
        std::mt19937 r(5);
        for (int nt : {1, 4}) {
            std::vector<float> x((size_t) nt * xw), w(nt * nu), out((size_t) nt * d);
            for (auto& v : x) v = std::normal_distribution<float>()(r);
            for (auto& v : w) v = 0.125f;
            std::vector<int32_t> ids(nt * nu);
            int calls = 0;
            const double per_expert = (double) (rgu * 2 * ff + rdn * d);
            for (int th = 1; th <= hw; ++th) {
                Pool pool(th);
                double med, best, bytes = 0;
                timed([&] {
                    // fresh picks each call (distinct within a token, different between calls: not cached)
                    std::vector<int> used(E, 0);
                    for (int tk = 0; tk < nt; ++tk)
                        for (int k = 0; k < nu; ++k) ids[tk * nu + k] = (calls * 8 + tk * 3 + k * 5) % E;
                    ++calls;
                    for (int v : ids) used[v] = 1;
                    bytes = 0;
                    for (int e = 0; e < E; ++e) bytes += used[e] * per_expert;
                    expert_block(pool, L, nt, nu, x.data(), ids.data(), w.data(), out.data(), s);
                }, med, best);
                printf("  %-6s %d tok, %d thr: %.3f ms [%.3f], %.1f GB/s of expert weights (%.0f%% of read bw)\n",
                       qtype_info(t).name, nt, th, med * 1e3, best * 1e3, bytes / med / 1e9, 100 * bytes / med / 1e9 / bw[th]);
            }
        }
    }

    // ---- 4. attention
    printf("\nattention: 32K positions, 32 heads / 4 kv heads, hd 128, causal\n");
    for (int type : {T_F16, T_Q8_0}) {
        const int nkv = 32768, H = 32, KH = 4, hd = 128;
        const size_t hb = type == T_F16 ? 2 * hd : hd / 32 * 34;
        std::vector<uint8_t> K(hb * KH * nkv), V(hb * KH * nkv);
        std::mt19937 r(9);
        for (size_t i = 0; i < K.size(); ++i) { K[i] = (uint8_t) r(); V[i] = (uint8_t) r(); }
        if (type == T_F16) for (size_t i = 1; i < K.size(); i += 2) { K[i] = (uint8_t) (0x30 + (K[i] & 7)); V[i] = (uint8_t) (0x30 + (V[i] & 7)); }
        else for (size_t i = 0; i < K.size(); i += 34) { K[i] = 0; K[i + 1] = 0x20; V[i] = 0; V[i + 1] = 0x20; }
        KvCache kv;
        kv.type = type; kv.k = K.data(); kv.v = V.data(); kv.k_row = hb * KH; kv.k_head = hb; kv.v_row = hb * KH; kv.v_head = hb; kv.n_kv = nkv;
        AttnParams p;
        p.n_head = H; p.n_kv_head = KH; p.hd_k = hd; p.hd_v = hd;
        AttnScratch s;
        for (int nt : {1, 4}) {
            std::vector<float> q((size_t) nt * H * hd), out((size_t) nt * H * hd);
            for (auto& v : q) v = std::normal_distribution<float>()(r);
            std::vector<int32_t> qpos(nt);
            for (int t = 0; t < nt; ++t) qpos[t] = nkv - nt + t;
            for (int th = 1; th <= hw; ++th) {
                Pool pool(th);
                double med, best;
                timed([&] { attention(pool, p, kv, nt, q.data(), qpos.data(), out.data(), s); }, med, best);
                const double bytes = 2.0 * hb * KH * nkv;
                printf("  %-5s %d tok, %d thr: %.2f ms [%.2f], %.1f GB/s of context memory (%.0f%% of read bw)\n",
                       qtype_info(type).name, nt, th, med * 1e3, best * 1e3, bytes / med / 1e9, 100 * bytes / med / 1e9 / bw[th]);
            }
        }
    }
    return 0;
}
