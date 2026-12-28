// tierlm engine, CPU kernels: parity against float references built from engine/quant.h's decoder (deq), for every
// weight type the row products read and every level this CPU runs (scalar .. avx512-vnni).
//
//   rows    : per type, level and token count; error vs the exact product of the decoded weights with the
//             8-bit input as quantized (should be float rounding only: relative to sum |w x|, limit 2e-5), and
//             vs the float input (the 8-bit input's own error, reported; limit 2e-2 relative L2 over the rows)
//   gemv    : dense rows with bias, 5 tokens, 2 threads
//   experts : expert_block for several weight types and activations, picks shared between tokens, skipped picks;
//             vs a double reference that quantizes inputs the same way (limit 1e-4 rel L2), and vs pure float (5e-2)
//   mailbox : mailbox_job == expert_block through a Mailbox laid out as contracts/include/tlm/mailbox.h
//   attn    : f32 / f16 / q8_0 caches, GQA, causal, window, ring, sinks, softcap, non-causal; vs double (limit 2e-5)
// Exit 1 on any failure.
#include "../cpu.h"
#include "../../quant.h"
#include "../../include/tlm/mailbox.h"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using namespace tlm;
using namespace tlm::cpu;

static std::mt19937 rng(12345);
static float urand(float a, float b) { return std::uniform_real_distribution<float>(a, b)(rng); }
static float nrand() { return std::normal_distribution<float>(0.f, 1.f)(rng); }
static uint16_t f2h(float f) {                        // float -> IEEE half, round to nearest even (normal range)
    uint32_t x; memcpy(&x, &f, 4);
    const uint32_t s = (x >> 16) & 0x8000;
    int e = (int) ((x >> 23) & 0xff) - 127 + 15;
    uint32_t m = x & 0x7fffff;
    if (e <= 0) {                                       // subnormal
        if (e < -10) return (uint16_t) s;
        m |= 0x800000;
        const int sh = 14 - e;
        uint32_t r = m >> sh;
        const uint32_t rem = m & ((1u << sh) - 1), half = 1u << (sh - 1);
        if (rem > half || (rem == half && (r & 1))) ++r;
        return (uint16_t) (s | r);
    }
    if (e >= 31) return (uint16_t) (s | 0x7c00);
    uint32_t r = ((uint32_t) e << 10) | (m >> 13);
    const uint32_t rem = m & 0x1fff;
    if (rem > 0x1000 || (rem == 0x1000 && (r & 1))) ++r;
    return (uint16_t) (s | r);
}
static uint16_t f2bf(float f) { uint32_t x; memcpy(&x, &f, 4); return (uint16_t) ((x + 0x7fff + ((x >> 16) & 1)) >> 16); }
static void put16(uint8_t* p, uint16_t v) { p[0] = (uint8_t) v; p[1] = (uint8_t) (v >> 8); }

// a random row of `n` numbers of type t (valid scale fields)
static void random_row(int t, int n, uint8_t* out) {
    const TypeInfo ti = qtype_info(t);
    const int64_t bytes = row_bytes(t, n);
    for (int64_t i = 0; i < bytes; ++i) out[i] = (uint8_t) (rng() & 0xff);
    auto hs = [&](float a, float b) { return f2h(urand(a, b)); };
    if (t == T_F32) { for (int i = 0; i < n; ++i) { const float v = nrand(); memcpy(out + 4 * i, &v, 4); } return; }
    if (t == T_F16) { for (int i = 0; i < n; ++i) put16(out + 2 * i, f2h(nrand())); return; }
    if (t == T_BF16) { for (int i = 0; i < n; ++i) put16(out + 2 * i, f2bf(nrand())); return; }
    if (t == T_F8_E4M3) { for (int i = 0; i < n; ++i) if ((out[i] & 0x7f) == 0x7f) out[i] = 0x30; return; }
    for (int b = 0; b < n / ti.blk; ++b) {
        uint8_t* p = out + (size_t) b * ti.bytes;
        switch (t) {
            case T_Q4_0: case T_Q5_0: case T_Q8_0: case T_IQ4_NL: case T_IQ4_XS: put16(p, hs(0.001f, 0.02f)); break;
            case T_Q4_1: case T_Q5_1: put16(p, hs(0.001f, 0.02f)); put16(p + 2, hs(-0.1f, 0.1f)); break;
            case T_Q4_K: case T_Q5_K: put16(p, hs(0.0005f, 0.003f)); put16(p + 2, hs(0.0005f, 0.003f)); break;
            case T_Q6_K: put16(p + 208, hs(0.0005f, 0.003f)); break;
            case T_Q2_K: put16(p + 80, hs(0.001f, 0.01f)); put16(p + 82, hs(0.001f, 0.01f)); break;
            case T_Q3_K: put16(p + 108, hs(0.001f, 0.01f)); break;
            case T_MXFP4: p[0] = (uint8_t) (118 + rng() % 12); break;
            case T_NVFP4: for (int s = 0; s < 4; ++s) p[s] = (uint8_t) (0x18 + rng() % 0x40); break;
            case T_IQ2_XXS: case T_IQ2_XS: case T_IQ2_S: case T_IQ3_XXS: case T_IQ3_S: case T_IQ1_S: case T_Q1_0: case T_Q2_0:
                put16(p, hs(0.0005f, 0.005f)); break;
            case T_TQ1_0: put16(p + 52, hs(0.001f, 0.02f)); break;
            case T_TQ2_0: put16(p + 64, hs(0.001f, 0.02f)); break;
            case T_IQ1_M: {                             // d lives in the top nibbles of the 4 scale words
                const uint16_t h = hs(0.0005f, 0.005f);
                for (int k = 0; k < 4; ++k) p[48 + 2 * k + 1] = (uint8_t) ((p[48 + 2 * k + 1] & 0x0f) | (((h >> (4 * k)) & 15) << 4));
                break;
            }
            default: break;
        }
    }
}
static void decode_row(int t, int n, const uint8_t* row, float* out) {
    const TypeInfo ti = qtype_info(t);
    for (int i = 0; i < n; ++i) {
        const int b = i / ti.blk;
        out[i] = deq(t, row + (size_t) b * ti.bytes, i % ti.blk);
    }
}

static int g_fail = 0;
static void verdict(const char* what, double err, double lim, const std::string& info = "") {
    const bool ok = err <= lim && std::isfinite(err);
    if (!ok) ++g_fail;
    printf("  %-44s %-4s err %.2e (limit %.0e)%s%s\n", what, ok ? "ok" : "FAIL", err, lim, info.empty() ? "" : "  ", info.c_str());
}

static const int kTypes[] = {T_Q4_0, T_Q4_1, T_Q5_0, T_Q5_1, T_Q8_0, T_Q2_K, T_Q3_K, T_Q4_K, T_Q5_K, T_Q6_K,
                             T_IQ4_NL, T_IQ4_XS, T_MXFP4, T_NVFP4, T_BF16, T_F16, T_F32, T_F8_E4M3,
                             T_IQ2_XXS, T_IQ2_XS, T_IQ2_S, T_IQ3_XXS, T_IQ3_S, T_IQ1_S, T_IQ1_M, T_TQ1_0, T_TQ2_0,
                             T_Q1_0, T_Q2_0};

// ---------------------------------------------------------------------------------------------------------------
static void test_rows(int best) {
    printf("rows: n = 1024 (and 1000 for float types), 13 rows, tokens 1..4, levels scalar..%s\n", level_name(best));
    const int NR = 13;
    for (int t : kTypes) {
        const bool fl = is_float_type(t) || t == T_F8_E4M3;
        for (int n : {1024, 1000}) {
            if (n % qtype_info(t).blk) continue;
            const size_t rs = row_bytes(t, n);
            std::vector<uint8_t> W(rs * NR + 64);
            for (int r = 0; r < NR; ++r) random_row(t, n, W.data() + rs * r);
            std::vector<float> wf((size_t) NR * n);
            for (int r = 0; r < NR; ++r) decode_row(t, n, W.data() + rs * r, wf.data() + (size_t) r * n);
            // inputs: 4 tokens, a few large values
            std::vector<float> x(4 * (size_t) n), xq(4 * (size_t) n);
            for (auto& v : x) v = nrand() * (urand(0, 1) < 0.02f ? 8.f : 1.f);
            ActBuf ab;
            ab.resize(4, n);
            for (int k = 0; k < 4; ++k) ab.quantize(k, x.data() + (size_t) k * n);
            for (int k = 0; k < 4 && n % 32 == 0; ++k) {
                const ActRow a = ab.row(k);
                for (int i = 0; i < n; ++i) xq[(size_t) k * n + i] = a.d[i / 32] * a.q[i];
            }
            // references
            std::vector<double> ref_q(4 * NR), ref_f(4 * NR), mag(4 * NR);
            for (int k = 0; k < 4; ++k)
                for (int r = 0; r < NR; ++r) {
                    double sq = 0, sf = 0, m = 0;
                    for (int i = 0; i < n; ++i) {
                        const double w = wf[(size_t) r * n + i];
                        const double xi = fl ? x[(size_t) k * n + i] : xq[(size_t) k * n + i];
                        sq += w * xi; m += std::fabs(w * xi); sf += w * x[(size_t) k * n + i];
                    }
                    ref_q[k * NR + r] = sq; ref_f[k * NR + r] = sf; mag[k * NR + r] = m;
                }
            for (int lv = 0; lv <= best; ++lv) {
                double worst = 0, l2e = 0, l2r = 0;
                for (int nt = 1; nt <= 4; ++nt) {
                    std::vector<float> out((size_t) 4 * NR, NAN);
                    ActRow a[4];
                    float* o[4];
                    for (int k = 0; k < nt; ++k) { a[k] = ab.row(k); o[k] = out.data() + (size_t) k * NR; }
                    rows_level(lv, t, W.data(), rs, NR, n, a, nt, o);
                    for (int k = 0; k < nt; ++k)
                        for (int r = 0; r < NR; ++r) {
                            const double v = out[(size_t) k * NR + r];
                            worst = std::max(worst, std::fabs(v - ref_q[k * NR + r]) / (mag[k * NR + r] + 1e-30));
                            if (nt == 4) { l2e += (v - ref_f[k * NR + r]) * (v - ref_f[k * NR + r]); l2r += ref_f[k * NR + r] * ref_f[k * NR + r]; }
                        }
                }
                char name[96], info[64];
                snprintf(name, sizeof name, "%s n=%d %s", qtype_info(t).name, n, level_name(lv));
                snprintf(info, sizeof info, "vs float input: %.2e rel L2", std::sqrt(l2e / l2r));
                verdict(name, worst, fl ? 1e-5 : 2e-5, info);
                if (std::sqrt(l2e / l2r) > 2e-2) { ++g_fail; printf("    FAIL: input quantizing error too large\n"); }
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------
static void test_gemv(int best, Pool& pool) {
    printf("gemv: 300 rows x 512, 5 tokens, bias, %d threads\n", pool.threads());
    for (int t : {T_Q4_K, T_Q8_0, T_BF16}) {
        const int n = 512, NR = 300, NT = 5;
        const size_t rs = row_bytes(t, n);
        std::vector<uint8_t> W(rs * NR);
        for (int r = 0; r < NR; ++r) random_row(t, n, W.data() + rs * r);
        std::vector<float> x((size_t) NT * n), bias(NR), out((size_t) NT * NR);
        for (auto& v : x) v = nrand();
        for (auto& v : bias) v = nrand();
        std::vector<float> wf(n);
        for (int lv = 0; lv <= best; ++lv) {
            set_cpu_level(lv);
            gemv(pool, t, W.data(), rs, NR, n, x.data(), n, NT, out.data(), NR, bias.data());
            double e2 = 0, r2 = 0;
            for (int r = 0; r < NR; ++r) {
                decode_row(t, n, W.data() + rs * r, wf.data());
                for (int k = 0; k < NT; ++k) {
                    double s = bias[r];
                    for (int i = 0; i < n; ++i) s += (double) wf[i] * x[(size_t) k * n + i];
                    const double d = out[(size_t) k * NR + r] - s;
                    e2 += d * d; r2 += s * s;
                }
            }
            char name[96];
            snprintf(name, sizeof name, "gemv %s %s (vs float input, rel L2)", qtype_info(t).name, level_name(lv));
            verdict(name, std::sqrt(e2 / r2), is_float_type(t) ? 1e-6 : 2e-2);
        }
    }
    set_cpu_level(-1);
}

// ---------------------------------------------------------------------------------------------------------------
struct ExpertSet {
    int E, xw, ff, d;
    bool joined;
    int t_gu, t_dn;
    std::vector<uint8_t> gu, g, u, dn;
    std::vector<float> s_gu, s_dn, b_g, b_u, b_dn;
    std::vector<float> fgu, fdn;   // decoded: [E][2ff][xw] (gate rows, then up rows), [E][d][ff]
    ExpertLayerCpu L;
};
static void make_experts(ExpertSet& S, Act act, bool scales, bool biases) {
    const int E = S.E, xw = S.xw, ff = S.ff, d = S.d;
    const size_t rgu = row_bytes(S.t_gu, xw), rdn = row_bytes(S.t_dn, ff);
    S.fgu.assign((size_t) E * 2 * ff * xw, 0.f);
    S.fdn.assign((size_t) E * d * ff, 0.f);
    const bool relu2 = act == Act::Relu2;
    if (S.joined) {
        S.gu.resize(rgu * 2 * ff * E);
        for (int e = 0; e < E; ++e)
            for (int r = 0; r < 2 * ff; ++r) {
                uint8_t* p = S.gu.data() + (e * 2 * ff + r) * rgu;
                random_row(S.t_gu, xw, p);
                decode_row(S.t_gu, xw, p, S.fgu.data() + ((size_t) e * 2 * ff + r) * xw);
            }
    } else {
        S.g.resize(rgu * ff * E); S.u.resize(rgu * ff * E);
        for (int e = 0; e < E; ++e)
            for (int r = 0; r < ff; ++r) {
                uint8_t* pg = S.g.data() + (e * ff + r) * rgu, * pu = S.u.data() + (e * ff + r) * rgu;
                random_row(S.t_gu, xw, pg); random_row(S.t_gu, xw, pu);
                if (!relu2) decode_row(S.t_gu, xw, pg, S.fgu.data() + ((size_t) e * 2 * ff + r) * xw);
                decode_row(S.t_gu, xw, pu, S.fgu.data() + ((size_t) e * 2 * ff + ff + r) * xw);
            }
    }
    S.dn.resize(rdn * d * E);
    for (int e = 0; e < E; ++e)
        for (int r = 0; r < d; ++r) {
            uint8_t* p = S.dn.data() + (e * d + r) * rdn;
            random_row(S.t_dn, ff, p);
            decode_row(S.t_dn, ff, p, S.fdn.data() + ((size_t) e * d + r) * ff);
        }
    S.s_gu.clear(); S.s_dn.clear(); S.b_g.clear(); S.b_u.clear(); S.b_dn.clear();
    if (scales) { for (int e = 0; e < E; ++e) { S.s_gu.push_back(urand(0.5f, 2.f)); S.s_dn.push_back(urand(0.5f, 2.f)); } }
    if (biases) { for (int i = 0; i < E * ff; ++i) { S.b_g.push_back(nrand() * 0.1f); S.b_u.push_back(nrand() * 0.1f); } for (int i = 0; i < E * d; ++i) S.b_dn.push_back(nrand() * 0.1f); }
    ExpertLayerCpu& L = S.L;
    L = ExpertLayerCpu();
    L.xw = xw; L.ff = ff; L.d = d; L.act = act;
    auto mat = [&](ExpertMat& M, const std::vector<uint8_t>& v, int type, size_t rs, int rows) { M.base = v.data(); M.type = type; M.rs = rs; M.es = rs * rows; };
    if (S.joined) {
        mat(L.gate_up, S.gu, S.t_gu, rgu, 2 * ff);
        if (scales) L.gate_up.scale = S.s_gu.data();
    } else {
        mat(L.up, S.u, S.t_gu, rgu, ff);
        if (!relu2) mat(L.gate, S.g, S.t_gu, rgu, ff);
        if (scales) { L.up.scale = S.s_gu.data(); L.gate.scale = S.s_gu.data(); }
    }
    if (biases) { L.gate.bias = S.b_g.data(); L.gate.bias_es = ff; L.up.bias = S.b_u.data(); L.up.bias_es = ff; }
    mat(L.down, S.dn, S.t_dn, rdn, d);
    if (scales) L.down.scale = S.s_dn.data();
    if (biases) { L.down.bias = S.b_dn.data(); L.down.bias_es = d; }
}
// reference; mirror = quantize the inputs to 8 bits as the kernels do (for block types)
static void ref_experts(const ExpertSet& S, int n_tok, int nu, const float* x, const int32_t* ids, const float* w,
                        bool mirror, std::vector<double>& out) {
    const int xw = S.xw, ff = S.ff, d = S.d;
    const ExpertLayerCpu& L = S.L;
    out.assign((size_t) n_tok * d, 0.0);
    std::vector<float> xq(xw), gu(2 * ff), act(ff), aq(ff);
    std::vector<int8_t> q(std::max(xw, ff)); std::vector<float> dd(std::max(xw, ff) / 32), ds(dd.size()); std::vector<int16_t> s16(2 * dd.size());
    auto quant = [&](const float* src, int n, float* dst, int type) {
        if (!mirror || is_float_type(type) || type == T_F8_E4M3) { memcpy(dst, src, sizeof(float) * n); return; }
        quantize_act(src, n, q.data(), dd.data(), ds.data(), s16.data());
        for (int i = 0; i < n; ++i) dst[i] = dd[i / 32] * q[i];
    };
    for (int t = 0; t < n_tok; ++t) {
        quant(x + (size_t) t * xw, xw, xq.data(), S.t_gu);
        bool first = true;
        for (int k = 0; k < nu; ++k) {
            const int e = ids[t * nu + k];
            if (e < 0) continue;
            for (int r = 0; r < 2 * ff; ++r) {
                double s = 0;
                const float* wr = S.fgu.data() + ((size_t) e * 2 * ff + r) * xw;
                for (int i = 0; i < xw; ++i) s += (double) wr[i] * xq[i];
                if (!S.s_gu.empty()) s *= S.s_gu[e];
                if (!S.b_g.empty()) s += r < ff ? S.b_g[(size_t) e * ff + r] : S.b_u[(size_t) e * ff + r - ff];
                gu[r] = (float) s;
            }
            act_apply(L.act, L.clamp, L.alpha, L.beta, ff, gu.data(), gu.data() + ff, act.data());
            quant(act.data(), ff, aq.data(), S.t_dn);
            for (int r = 0; r < d; ++r) {
                double s = 0;
                const float* wr = S.fdn.data() + ((size_t) e * d + r) * ff;
                for (int i = 0; i < ff; ++i) s += (double) wr[i] * aq[i];
                if (!S.s_dn.empty()) s *= S.s_dn[e];
                if (!S.b_dn.empty()) s += S.b_dn[(size_t) e * d + r];
                out[(size_t) t * d + r] += w[t * nu + k] * s;
            }
            first = false;
        }
        (void) first;
    }
}

static void test_experts(int best, Pool& pool) {
    printf("experts: E=6, xw=256, ff=256 (d=256), nu=3, tokens 1..4 with shared and skipped picks, %d threads\n", pool.threads());
    struct Case { const char* name; int t_gu, t_dn; bool joined; Act act; float clamp, alpha, beta; bool scales, biases; };
    const Case cases[] = {
        {"Q4_K/Q6_K swiglu apart", T_Q4_K, T_Q6_K, false, Act::SwiGlu, 0, 0, 0, false, false},
        {"Q4_K/Q4_K swiglu joined", T_Q4_K, T_Q4_K, true, Act::SwiGlu, 0, 0, 0, false, false},
        {"NVFP4 joined + expert scales", T_NVFP4, T_NVFP4, true, Act::SwiGlu, 0, 0, 0, true, false},
        {"MXFP4 swiglu-oai + biases", T_MXFP4, T_MXFP4, false, Act::SwiGluOai, 7.0f, 1.702f, 0, false, true},
        {"Q5_K/Q8_0 geglu", T_Q5_K, T_Q8_0, false, Act::GeGlu, 0, 0, 0, false, false},
        {"IQ4_XS swiglu clamped (dsv4)", T_IQ4_XS, T_IQ4_XS, false, Act::SwiGlu, 8.0f, 0, 0, false, false},
        {"Q6_K relu2", T_Q6_K, T_Q6_K, false, Act::Relu2, 0, 0, 0, false, false},
        {"BF16/F16 softcap swiglu", T_BF16, T_F16, true, Act::SoftcapSwiGlu, 0, 2.0f, 3.0f, false, false},
    };
    ExpertScratch scr;
    for (const Case& c : cases) {
        ExpertSet S;
        S.E = 6; S.xw = 256; S.ff = 256; S.d = 256; S.joined = c.joined; S.t_gu = c.t_gu; S.t_dn = c.t_dn;
        make_experts(S, c.act, c.scales, c.biases);
        S.L.clamp = c.clamp; S.L.alpha = c.alpha; S.L.beta = c.beta;
        const int nu = 3, NT = 4;
        std::vector<float> x((size_t) NT * S.xw), w(NT * nu);
        for (auto& v : x) v = nrand();
        for (auto& v : w) v = urand(0.1f, 1.f);
        // token 0: 0 1 2; token 1: 2 -1 5 (2 shared); token 2: 0 2 1 (all shared); token 3: -1 -1 -1 (none)
        const int32_t ids[NT * 3] = {0, 1, 2, 2, -1, 5, 0, 2, 1, -1, -1, -1};
        for (int nt : {1, 4}) {
            std::vector<double> rm, rf;
            ref_experts(S, nt, nu, x.data(), ids, w.data(), true, rm);
            ref_experts(S, nt, nu, x.data(), ids, w.data(), false, rf);
            for (int lv = 0; lv <= best; ++lv) {
                set_cpu_level(lv);
                std::vector<float> out((size_t) nt * S.d, NAN);
                expert_block(pool, S.L, nt, nu, x.data(), ids, w.data(), out.data(), scr);
                double em = 0, ef = 0, r2 = 0;
                for (size_t i = 0; i < out.size(); ++i) {
                    em += (out[i] - rm[i]) * (out[i] - rm[i]); ef += (out[i] - rf[i]) * (out[i] - rf[i]); r2 += rf[i] * rf[i];
                }
                char name[96], info[64];
                snprintf(name, sizeof name, "%s t=%d %s", c.name, nt, level_name(lv));
                snprintf(info, sizeof info, "vs float: %.2e", std::sqrt(ef / r2));
                verdict(name, std::sqrt(em / r2), 1e-4, info);
                // (vs pure float is the 8-bit inputs' own error, data dependent: clamped activations on random rows with
                // |g| >> clamp magnify it; 5e-2 only catches gross mistakes, the gate is the mirror check above)
                if (std::sqrt(ef / r2) > 5e-2) { ++g_fail; printf("    FAIL: vs float too far\n"); }
            }
        }
    }
    set_cpu_level(-1);

    // mailbox: same as expert_block, ids through a RAM map
    {
        ExpertSet S;
        S.E = 6; S.xw = 256; S.ff = 256; S.d = 256; S.joined = true; S.t_gu = T_Q4_K; S.t_dn = T_Q6_K;
        make_experts(S, Act::SwiGlu, false, false);
        const int nu = 3, mt = 4, n = 2;
        std::vector<uint8_t> buf(mb_size(nu, mt, S.xw, S.d) + 256);
        uint8_t* base = (uint8_t*) (((uintptr_t) buf.data() + 255) & ~(uintptr_t) 255);
        Mailbox* mb = (Mailbox*) base;
        memset(mb, 0, sizeof(Mailbox));
        mb->n_tok = n; mb->n_used = nu; mb->x_dim = S.xw; mb->out_dim = S.d; mb->max_tok = mt;
        int32_t* sel = (int32_t*) (base + mb_ids_off(nu, mt));
        float* w = (float*) (base + mb_w_off(nu, mt));
        float* x = (float*) (base + mb_x_off(nu, mt));
        float* out = (float*) (base + mb_out_off(nu, mt, S.xw));
        // model has 10 experts; RAM holds model experts 3..8 as indices 0..5; 0,1,2,9 are in VRAM
        int32_t ram_index[10] = {-1, -1, -1, 0, 1, 2, 3, 4, 5, -1};
        const int32_t model_ids[6] = {3, 0, 7, 8, 9, 3};
        for (int i = 0; i < 6; ++i) { sel[i] = model_ids[i]; w[i] = urand(0.1f, 1.f); }
        for (int i = 0; i < n * S.xw; ++i) x[i] = nrand();
        std::vector<int32_t> tmp;
        mailbox_job(pool, mb, S.L, ram_index, scr, tmp);
        const int32_t mapped[6] = {0, -1, 4, 5, -1, 0};
        std::vector<float> ref((size_t) n * S.d);
        expert_block(pool, S.L, n, nu, x, mapped, w, ref.data(), scr);
        double e = 0;
        for (int i = 0; i < n * S.d; ++i) e = std::max(e, (double) std::fabs(out[i] - ref[i]));
        verdict("mailbox_job == expert_block (max abs)", e, 0.0);
    }
}

// ---------------------------------------------------------------------------------------------------------------
static void test_attn(int best, Pool& pool) {
    printf("attention: 8 heads / 2 kv heads (GQA 4), %d threads\n", pool.threads());
    struct Case { const char* name; int type, hk, hv, n_kv, ring, window, n_tok; bool causal, sinks; float softcap; };
    const Case cases[] = {
        {"f16 full causal hd128", T_F16, 128, 128, 300, 0, 0, 1, true, false, 0},
        {"f16 causal 3 tokens", T_F16, 128, 128, 300, 0, 0, 3, true, false, 0},
        {"q8_0 full causal hd64", T_Q8_0, 64, 64, 517, 0, 0, 2, true, false, 0},
        {"f32 window 64 + sinks", T_F32, 64, 64, 300, 0, 64, 2, true, true, 0},
        {"f16 ring 128, window 128, sinks", T_F16, 64, 64, 300, 128, 128, 3, true, true, 0},
        {"q8_0 softcap 30, hd_v 96", T_Q8_0, 128, 96, 200, 0, 0, 1, true, false, 30},
        {"f16 non-causal (encoder)", T_F16, 64, 64, 77, 0, 0, 4, false, false, 0},
        {"f16 hd256 long 4000", T_F16, 256, 256, 4000, 0, 0, 1, true, false, 0},
        {"q4_0 full causal hd128", T_Q4_0, 128, 128, 333, 0, 0, 2, true, false, 0},
        {"q5_0 window 100 + sinks", T_Q5_0, 64, 64, 300, 0, 100, 3, true, true, 0},
        {"q4_0 ring 128, 4 tokens", T_Q4_0, 64, 64, 400, 128, 128, 4, true, false, 0},
        {"q5_0 softcap, hd_v 96", T_Q5_0, 128, 96, 150, 0, 0, 1, true, false, 30},
    };
    AttnScratch scr;
    for (const Case& c : cases) {
        const int H = 8, KH = 2, G = H / KH;
        const int slots = c.ring > 0 ? c.ring : c.n_kv;
        auto rowb = [&](int hd) { return (int) kv_head_bytes(c.type, hd); };
        const size_t kh = rowb(c.hk), vh = rowb(c.hv);
        std::vector<uint8_t> K(kh * KH * slots), V(vh * KH * slots);
        std::vector<float> Kf((size_t) slots * KH * c.hk), Vf((size_t) slots * KH * c.hv);
        auto fill = [&](uint8_t* p, float* f, int hd) {
            std::vector<float> src(hd);
            for (auto& v : src) v = nrand();
            if (c.type == T_F32) { memcpy(p, src.data(), 4 * hd); memcpy(f, src.data(), 4 * hd); }
            else if (c.type == T_F16) for (int i = 0; i < hd; ++i) { put16(p + 2 * i, f2h(src[i])); f[i] = h2f(f2h(src[i])); }
            else if (c.type != T_Q8_0) {                 // q4_0 / q5_0: the library's writer, read back by deq
                kv_store(c.type, src.data(), hd, p);
                for (int i = 0; i < hd; ++i) f[i] = deq(c.type, p + kv_head_bytes(c.type, 32) * (i / 32), i % 32);
            } else for (int b = 0; b < hd / 32; ++b) {
                float amax = 0;
                for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(src[32 * b + i]));
                const uint16_t dh = f2h(amax / 127.f);
                const float d = h2f(dh);
                put16(p + 34 * b, dh);
                for (int i = 0; i < 32; ++i) { const int q = (int) std::nearbyint(src[32 * b + i] / d); p[34 * b + 2 + i] = (uint8_t) (int8_t) q; f[32 * b + i] = d * (float) (int8_t) q; }
            }
        };
        for (int s = 0; s < slots; ++s)
            for (int h = 0; h < KH; ++h) {
                fill(K.data() + (s * KH + h) * kh, Kf.data() + ((size_t) s * KH + h) * c.hk, c.hk);
                fill(V.data() + (s * KH + h) * vh, Vf.data() + ((size_t) s * KH + h) * c.hv, c.hv);
            }
        KvCache kv;
        kv.type = c.type; kv.k = K.data(); kv.v = V.data(); kv.k_row = kh * KH; kv.k_head = kh; kv.v_row = vh * KH; kv.v_head = vh;
        kv.n_kv = c.n_kv; kv.ring = c.ring;
        std::vector<float> sinks(H);
        for (auto& v : sinks) v = nrand() + 1.f;
        AttnParams p;
        p.n_head = H; p.n_kv_head = KH; p.hd_k = c.hk; p.hd_v = c.hv; p.softcap = c.softcap; p.window = c.window;
        p.causal = c.causal; p.sinks = c.sinks ? sinks.data() : nullptr;
        std::vector<float> q((size_t) c.n_tok * H * c.hk);
        for (auto& v : q) v = nrand() * 0.5f;
        std::vector<int32_t> qpos(c.n_tok);
        for (int t = 0; t < c.n_tok; ++t) qpos[t] = c.n_kv - c.n_tok + t;
        // reference
        std::vector<double> ref((size_t) c.n_tok * H * c.hv, 0.0);
        const double scale = 1.0 / std::sqrt((double) c.hk);
        for (int t = 0; t < c.n_tok; ++t)
            for (int h = 0; h < H; ++h) {
                const int kvh = h / G;
                std::vector<double> sc;
                std::vector<int> ps;
                const int first = c.ring > 0 ? std::max(0, c.n_kv - c.ring) : 0;
                for (int pp = first; pp < c.n_kv; ++pp) {
                    if (c.causal && pp > qpos[t]) continue;
                    if (c.window > 0 && pp <= qpos[t] - c.window) continue;
                    const int s = c.ring > 0 ? pp % c.ring : pp;
                    double dot = 0;
                    for (int i = 0; i < c.hk; ++i) dot += (double) q[((size_t) t * H + h) * c.hk + i] * Kf[((size_t) s * KH + kvh) * c.hk + i];
                    dot *= scale;
                    if (c.softcap > 0) dot = c.softcap * std::tanh(dot / c.softcap);
                    sc.push_back(dot); ps.push_back(s);
                }
                double m = c.sinks ? sinks[h] : -INFINITY;
                for (double v : sc) m = std::max(m, v);
                double l = c.sinks ? std::exp(sinks[h] - m) : 0.0;
                for (double v : sc) l += std::exp(v - m);
                for (size_t j = 0; j < sc.size(); ++j) {
                    const double pr = std::exp(sc[j] - m) / l;
                    for (int i = 0; i < c.hv; ++i) ref[((size_t) t * H + h) * c.hv + i] += pr * Vf[((size_t) ps[j] * KH + kvh) * c.hv + i];
                }
            }
        double rmax = 0;
        for (double v : ref) rmax = std::max(rmax, std::fabs(v));
        for (int lv = 0; lv <= best; ++lv) {
            std::vector<float> out(ref.size(), NAN);
            attention(pool, p, kv, c.n_tok, q.data(), qpos.data(), out.data(), scr, lv);
            double e = 0;
            for (size_t i = 0; i < out.size(); ++i) e = std::max(e, std::fabs(out[i] - ref[i]));
            char name[96];
            snprintf(name, sizeof name, "%s %s", c.name, level_name(lv));
            verdict(name, e / rmax, 2e-5);
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------
static void test_kv_store() {
    printf("kv_store: f16 rounding vs the test's own converter; q8_0 / q5_0 / q4_0 within half a step, the formats' rules\n");
    int bad = 0;
    for (int i = 0; i < 200000; ++i) {
        float v = nrand() * std::ldexp(1.0f, (int) (rng() % 40) - 28);
        if (i % 7 == 0) v = urand(-70000.f, 70000.f);
        if (f32_to_f16(v) != f2h(v) && std::fabs(v) < 65504.f) ++bad;
    }
    verdict("f32_to_f16 == reference (mismatches)", bad, 0);
    for (int t : {T_Q8_0, T_Q5_0, T_Q4_0}) {
        const int hd = 256;
        std::vector<float> x(hd);
        std::vector<uint8_t> b(kv_head_bytes(t, hd));
        double worst = 0;
        for (int rep = 0; rep < 200; ++rep) {
            for (auto& v : x) v = nrand() * (rep % 3 ? 1.f : 30.f);
            if (rep == 7) for (auto& v : x) v = 0;
            kv_store(t, x.data(), hd, b.data());
            const size_t bb = kv_head_bytes(t, 32);
            for (int blk = 0; blk < hd / 32; ++blk) {
                float amax = 0;
                for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(x[32 * blk + i]));
                const float step = amax / (t == T_Q8_0 ? 127.f : t == T_Q5_0 ? 16.f : 8.f);
                for (int i = 0; i < 32; ++i) {
                    const float r = deq(t, b.data() + bb * blk, i);
                    // half a step, plus the stored scale's f16 rounding (code up to 16 x 2^-11 relative); q4_0 / q5_0's
                    // top code is clipped (the positive end has one code less): a full step there
                    const double lim = step * (t == T_Q8_0 ? 0.5 : 1.0) + amax * 1e-2 + 1e-30;
                    worst = std::max(worst, std::fabs(r - x[32 * blk + i]) / lim);
                }
            }
        }
        char name[64];
        snprintf(name, sizeof name, "kv_store %s (error / bound)", qtype_info(t).name);
        verdict(name, worst, 1.0);
    }
    // the formats' rules on a hand block: q4_0 picks the signed extreme, d = max / -8
    {
        float x[32];
        for (int i = 0; i < 32; ++i) x[i] = (float) (i - 12) * 0.5f;   // -6 .. 9.5: the extreme is +9.5
        uint8_t b[18];
        kv_store(T_Q4_0, x, 32, b);
        const float d = h2f(rd16(b));
        double e = std::fabs(d - 9.5f / -8.0f) + std::fabs(deq(T_Q4_0, b, 31) - 9.5f);
        verdict("q4_0 hand block (d = max / -8, max exact)", e, 1e-3);
    }
}

int main(int argc, char** argv) {
    const int best = cpu_best_level();
    printf("CPU: best level %s, used %s\n", level_name(best), level_name(cpu_level()));
    const int threads = argc > 1 ? std::atoi(argv[1]) : 2;
    Pool pool(threads);
    test_rows(best);
    test_gemv(best, pool);
    test_experts(best, pool);
    test_attn(best, pool);
    test_kv_store();
    printf(g_fail ? "PARITY FAIL: %d checks\n" : "PARITY PASS\n", g_fail);
    return g_fail ? 1 : 0;
}
