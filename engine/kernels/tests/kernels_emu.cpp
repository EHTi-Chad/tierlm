// Host-emulated parity of the window kernels (wave 3, line m): every kernel runs as written, one fiber a GPU thread
// (kemu.h), against float / double references, for window widths 1..16.
//
//     kernels_emu FIXTURE_DIR [--quick]
//
// For every kernel:
//   ref    outputs against a double-precision reference of the same maths, with the 8-bit roundings at the points the
//          kernel makes them (tolerances below, relative to the size of the sums)
//   width  every token's outputs bit-identical for window widths 1..16, and nothing written for tokens >= n
// Weights: the parity fixtures (16 rows x 2048 numbers per format, tests/gen_fixtures.py) cut into rows of the width a
// test needs (any block type whose block fits), so every format is exercised through the window kernels.
#define TLM_HOST_EMU 1
#include "../glue.h"
#include "../attn.cuh"
#include "../gdn.cuh"
#include "fixtures.h"

#include <algorithm>
#include <cstdio>
#include <functional>
#include <map>
#include <vector>

using namespace tlm;

static int g_fail = 0, g_pass = 0;
static bool g_quick = false;

static void report(const char * name, double err, double tol, bool width_ok, const char * extra = "", bool other_ok = true) {
    const bool ok = err <= tol && width_ok && other_ok;
    std::printf("%-34s %10.2e (tol %.0e) %6s %s %s\n", name, err, tol, width_ok ? "same" : "DIFF", extra, ok ? "pass" : "FAIL");
    if (ok) ++g_pass; else ++g_fail;
}

static std::vector<float> randv(size_t n, unsigned seed, float scale = 1.0f) {
    std::mt19937 r(seed);
    std::normal_distribution<float> nd(0.0f, scale);
    std::vector<float> v(n);
    for (float & x : v) x = nd(r);
    return v;
}
static std::vector<A8g> a8v(const std::vector<float> & x) {                 // floats (a multiple of 32) to 8-bit blocks
    std::vector<A8g> a(x.size() / 32);
    for (size_t b = 0; b < a.size(); ++b) a8_quant(&x[32 * b], &a[b]);
    return a;
}
static std::vector<double> a8deq(const std::vector<A8g> & a) {
    std::vector<double> v(a.size() * 32);
    for (size_t b = 0; b < a.size(); ++b) for (int i = 0; i < 32; ++i) v[32 * b + i] = (double) a[b].q[i] * a[b].d;
    return v;
}
static std::vector<double> a8q_ref(const std::vector<float> & x) { return a8deq(a8v(x)); }
static bool IsFloatRt(int t) { return t == T_F32 || t == T_F16 || t == T_BF16 || t == T_F8_E4M3; }
static const char * type_name_rt(int t) { switch (t) { case T_F32: return "F32"; case T_BF16: return "BF16"; case T_F16: return "F16"; case T_Q8_0: return "Q8_0"; default: return "?"; } }
static double rel(double got, double want, double mag) { return std::fabs(got - want) / (mag > 1e-30 ? mag : 1e-30); }
static bool same_bits(const float * a, const float * b, size_t n) { return std::memcmp(a, b, n * 4) == 0; }

// ---- weights cut from a fixture: rows of `k` numbers (k a multiple of the block), as bytes and reference floats ----
struct Mat {
    int type = 0, rows = 0, k = 0;
    int64_t rb = 0;                     // bytes a row
    std::vector<uint8_t> raw;
    std::vector<float> ref;             // rows x k
    MatView view(int experts = 1) const {
        MatView v;
        v.data = raw.data(); v.type = (Type) type; v.ne0 = k; v.ne1 = rows / experts; v.ne2 = experts;
        v.nb1 = (size_t) rb; v.nb2 = (size_t) rb * (rows / experts);
        return v;
    }
    double dot(int r, const std::vector<double> & x, size_t off, double & mag) const {
        double s = 0; mag = 0;
        for (int i = 0; i < k; ++i) { const double p = (double) ref[(size_t) r * k + i] * x[off + i]; s += p; mag += std::fabs(p); }
        return s;
    }
};
static bool cut(const fx::Fixture & f, int rows, int k, unsigned seed, Mat & m) {
    const TypeInfo ti = qtype_info(f.type);
    const int blk = is_float_type(f.type) ? 1 : ti.blk;
    if (blk <= 0 || k % blk != 0 || f.cols % k != 0) return false;
    const int per = f.cols / k;                                     // pieces a fixture row
    const int64_t prb = (int64_t) f.row_bytes() / per;
    m.type = f.type; m.rows = rows; m.k = k; m.rb = prb;
    m.raw.resize((size_t) rows * prb);
    m.ref.resize((size_t) rows * k);
    for (int r = 0; r < rows; ++r) {
        int piece = (int) ((r * 7 + seed * 13) % (unsigned) (f.rows * per));
        for (int tries = 0; tries < f.rows * per && !f.row_finite(piece / per); ++tries) piece = (piece + 1) % (f.rows * per);
        const int fr = piece / per, fp = piece % per;
        std::memcpy(&m.raw[(size_t) r * prb], &f.raw[(size_t) fr * f.row_bytes() + (size_t) fp * prb], (size_t) prb);
        std::memcpy(&m.ref[(size_t) r * k], &f.ref[(size_t) fr * f.cols + (size_t) fp * k], (size_t) k * 4);
    }
    return true;
}
// a float32 matrix (router-like) and Q8_0 rows made here
static Mat f32mat(int rows, int k, unsigned seed, float scale) {
    Mat m; m.type = T_F32; m.rows = rows; m.k = k; m.rb = (int64_t) k * 4;
    m.ref = randv((size_t) rows * k, seed, scale);
    m.raw.resize(m.ref.size() * 4);
    std::memcpy(m.raw.data(), m.ref.data(), m.raw.size());
    return m;
}
static Mat q8mat(int rows, int k, unsigned seed, float scale) {
    Mat m; m.type = T_Q8_0; m.rows = rows; m.k = k; m.rb = (int64_t) k / 32 * 34;
    const auto v = randv((size_t) rows * k, seed, scale);
    m.raw.resize((size_t) rows * m.rb);
    m.ref.resize(v.size());
    for (size_t b = 0; b < v.size() / 32; ++b) {
        float amax = 0;
        for (int i = 0; i < 32; ++i) amax = std::fmax(amax, std::fabs(v[32 * b + i]));
        const float d = amax / 127.0f;
        const uint16_t dh = f2h_bits(d);
        const float dd = h2f(dh);
        uint8_t * blk = &m.raw[b * 34];
        std::memcpy(blk, &dh, 2);
        for (int i = 0; i < 32; ++i) {
            const int q = d == 0 ? 0 : (int) std::lround(v[32 * b + i] / d);
            blk[2 + i] = (uint8_t) (int8_t) std::max(-127, std::min(127, q));
            m.ref[32 * b + i] = dd * (float) (int8_t) blk[2 + i];
        }
    }
    return m;
}

// ---------------------------------------------------------------------------------------------------------------------
static void test_f16() {
    std::mt19937 r(5);
    std::uniform_int_distribution<uint32_t> u;
    size_t bad = 0, n = 0;
    auto one = [&](float f) {
        const uint16_t a = f2h_bits(f);
        const _Float16 h = (_Float16) f;
        uint16_t b;
        std::memcpy(&b, &h, 2);
        if (std::isnan(f)) { if ((a & 0x7c00) != 0x7c00 || !(a & 0x3ff)) ++bad; }
        else if (a != b) ++bad;
        ++n;
    };
    for (int i = 0; i < 2000000; ++i) { const uint32_t x = u(r); float f; std::memcpy(&f, &x, 4); one(f); }
    for (uint32_t e = 100; e < 145; ++e)
        for (uint32_t m = 0; m < 0x800000; m += 0x1fff) { const uint32_t x = (e << 23) | m; float f; std::memcpy(&f, &x, 4); one(f); one(-f); }
    report("f16 rounding (f2h_bits vs _Float16)", (double) bad, 0, true);
    (void) n;
}

// ---- K4: the window product with epilogues ----
static void test_wgemv_epi(const fx::Fixture & f, bool tier_t = false) {
    const int K = 256, R = 24;
    Mat m;
    if (!cut(f, R, K, 3, m)) return;
    const MatView w = m.view();
    std::vector<std::vector<float>> xf(kWinMax);
    std::vector<A8g> xa;
    std::vector<std::vector<double>> xq(kWinMax);
    for (int c = 0; c < kWinMax; ++c) {
        xf[c] = randv(K, 100 + c);
        const auto a = a8v(xf[c]);
        xa.insert(xa.end(), a.begin(), a.end());
        xq[c] = a8deq(a);
    }
    const int HC = 4;
    const std::vector<float> X0 = randv((size_t) kWinMax * HC * R, 9), inj = randv((size_t) kWinMax * HC, 10);
    // launch A: rows 0-5 store (x0.5), 6-11 silu, 12-17 2 sigmoid, 18-23 inject into 4 copies
    auto runA = [&](int n, std::vector<float> & out) {
        out.assign((size_t) kWinMax * R * 3 + (size_t) kWinMax * HC * R, -7.0f);
        std::vector<float> X = X0;
        WgemvEpiArgs p{};
        p.s[0] = wseg(w, WE_STORE, out.data(), R, 0.5f, 0, 6);
        p.s[1] = wseg(w, WE_SILU, out.data() + kWinMax * R, R, 1.0f, 6, 6);
        p.s[2] = wseg(w, WE_SIG2, out.data() + 2 * kWinMax * R, R, 1.0f, 12, 6);
        p.s[3] = wseg(w, WE_INJECT, nullptr, 0, 0.25f, 18, 6);
        p.nseg = 4; p.k = K; p.parts = 1; p.x = xa.data(); p.x_stride = K / 32; p.n_dev = &n;
        p.X = X.data(); p.X_stride = HC * R; p.E = R; p.HC = HC; p.inj = inj.data(); p.inj_stride = HC;
        wgemv_epi_emu(m.type, p, 3, tier_t);
        std::copy(X.begin(), X.end(), out.begin() + 3 * kWinMax * R);
    };
    std::vector<float> o16, o;
    runA(kWinMax, o16);
    double err = 0;
    for (int c = 0; c < kWinMax; ++c)
        for (int r = 0; r < R; ++r) {
            double mag;
            const double d = m.dot(r, xq[c], 0, mag);
            if (r < 6) err = std::max(err, rel(o16[(size_t) c * R + r], 0.5 * d, 0.5 * mag));
            else if (r < 12) err = std::max(err, rel(o16[kWinMax * R + (size_t) c * R + (r - 6)], d / (1 + std::exp(-d)), mag + std::fabs(d)));
            else if (r < 18) err = std::max(err, rel(o16[2 * kWinMax * R + (size_t) c * R + (r - 12)], 2 / (1 + std::exp(-d)), mag + 2));
            else
                for (int k = 0; k < HC; ++k) {
                    const size_t i = (size_t) c * HC * R + (size_t) k * R + (r - 18);
                    const double want = X0[i] + 0.25 * d * inj[(size_t) c * HC + k];
                    err = std::max(err, rel(o16[3 * kWinMax * R + i], want, 0.25 * mag * std::fabs(inj[(size_t) c * HC + k]) + std::fabs(want)));
                }
        }
    bool same = true;
    for (int n = 1; n < kWinMax && same; ++n) {
        runA(n, o);
        for (int part = 0; part < 3; ++part)
            for (int c = 0; c < kWinMax; ++c) {
                const float * a = &o[(size_t) part * kWinMax * R + (size_t) c * R], * b = &o16[(size_t) part * kWinMax * R + (size_t) c * R];
                if (c < n ? !same_bits(a, b, 6) : std::any_of(a, a + 6, [](float v) { return v != -7.0f; })) same = false;
            }
        for (int c = 0; c < kWinMax; ++c) {
            const float * a = &o[3 * kWinMax * R + (size_t) c * HC * R];
            const float * b = c < n ? &o16[3 * kWinMax * R + (size_t) c * HC * R] : &X0[(size_t) c * HC * R];
            if (!same_bits(a, b, (size_t) HC * R)) same = false;
        }
    }
    char nm[64];
    std::snprintf(nm, sizeof nm, "wgemv_epi %s %s", tier_t ? "T" : "P", f.name.c_str());
    report(nm, err, 2e-5, same);
}

// split-K parts and DeltaNet's convolution epilogue (and its commit)
static void test_wgemv_part_conv(const fx::Fixture & f, bool tier_t = false) {
    const int K = 512, R = 16, PARTS = 4, KC = 4, CD = 12;
    Mat m;
    if (!cut(f, R, K, 5, m) || (K / 32) % PARTS) return;
    const MatView w = m.view();
    std::vector<A8g> xa;
    std::vector<std::vector<double>> xq(kWinMax);
    for (int c = 0; c < kWinMax; ++c) { const auto a = a8v(randv(K, 200 + c)); xa.insert(xa.end(), a.begin(), a.end()); xq[c] = a8deq(a); }
    const std::vector<float> cw = randv((size_t) CD * KC, 31, 0.5f), cst = randv((size_t) CD * (KC - 1), 32);
    auto run = [&](int n, std::vector<float> & out) {
        out.assign((size_t) kWinMax * R * (PARTS + 2) + (size_t) kWinMax * CD, -7.0f);
        WgemvEpiArgs p{};
        p.s[0] = wseg(w, WE_PART, out.data(), R);
        p.nseg = 1; p.k = K; p.parts = PARTS; p.x = xa.data(); p.x_stride = K / 32; p.n_dev = &n;
        wgemv_epi_emu(m.type, p, 5, tier_t);
        WgemvEpiArgs q{};
        float * raw = out.data() + (size_t) kWinMax * R * PARTS;
        q.s[0] = wseg(w, WE_CONV, raw, R);
        q.nseg = 1; q.k = K; q.parts = 1; q.x = xa.data(); q.x_stride = K / 32; q.n_dev = &n;
        q.conv_w = cw.data(); q.conv_state = cst.data(); q.cout = raw + kWinMax * R; q.cout_stride = R; q.cd = CD; q.kc = KC;
        wgemv_epi_emu(m.type, q, 2, tier_t);
    };
    std::vector<float> o16, o;
    run(kWinMax, o16);
    double err = 0;
    const float * raw = o16.data() + (size_t) kWinMax * R * PARTS, * co = raw + kWinMax * R;
    for (int c = 0; c < kWinMax; ++c)
        for (int r = 0; r < R; ++r) {
            double mag;
            const double d = m.dot(r, xq[c], 0, mag);
            double s = 0;
            for (int q = 0; q < PARTS; ++q) s += o16[((size_t) c * PARTS + q) * R + r];
            err = std::max(err, rel(s, d, mag));
            err = std::max(err, rel(raw[(size_t) c * R + r], d, mag));
            if (r < CD) {                       // conv over [state, window inputs] with the kernel's own raw inputs
                double cv = 0, cm = 0;
                for (int j = 0; j < KC; ++j) {
                    const int src = c - (KC - 1) + j;
                    const double xin = src < 0 ? cst[(size_t) r * (KC - 1) + (KC - 1 + src)] : raw[(size_t) src * R + r];
                    cv += xin * cw[(size_t) r * KC + j]; cm += std::fabs(xin * cw[(size_t) r * KC + j]);
                }
                err = std::max(err, rel(co[(size_t) c * R + r], cv / (1 + std::exp(-cv)), cm + std::fabs(cv)));
            }
        }
    bool same = true;
    for (int n = 1; n < kWinMax && same; ++n) {
        run(n, o);
        for (int c = 0; c < kWinMax; ++c) {
            for (int q = 0; q < PARTS; ++q) {
                const float * a = &o[((size_t) c * PARTS + q) * R], * b = &o16[((size_t) c * PARTS + q) * R];
                if (c < n ? !same_bits(a, b, R) : a[0] != -7.0f) same = false;
            }
            const size_t ro = (size_t) kWinMax * R * PARTS + (size_t) c * R, cof = ro + kWinMax * R;
            if (c < n ? !(same_bits(&o[ro], &o16[ro], R) && same_bits(&o[cof], &o16[cof], CD)) : o[ro] != -7.0f || o[cof] != -7.0f) same = false;
        }
    }
    // the commit: state after a accepted tokens = the last KC - 1 of [state, raw 0..a-1]
    bool commit_ok = true;
    for (int a = 0; a <= kWinMax; ++a) {
        std::vector<float> st = cst;
        tlm_emu::launch(tlm_emu::dim(1), tlm_emu::dim(256), 0, [&] { k_gdn_conv_commit(st.data(), raw, R, CD, KC, &a); });
        for (int r = 0; r < CD; ++r)
            for (int j = 0; j < KC - 1; ++j) {
                const int src = a - (KC - 1) + j;
                const float want = src < 0 ? cst[(size_t) r * (KC - 1) + (KC - 1 + src)] : raw[(size_t) src * R + r];
                if (st[(size_t) r * (KC - 1) + j] != want) commit_ok = false;
            }
    }
    char nm[64];
    std::snprintf(nm, sizeof nm, "wgemv parts+conv %s %s", tier_t ? "T" : "P", f.name.c_str());
    report(nm, err, 2e-5, same, commit_ok ? "commit ok" : "COMMIT BAD", commit_ok);
}


// ---- K10: router product + pick ----
static void test_router(int type, const fx::Fixture * f, int mode, bool wide = false, int K = 256, int NE = 64) {
    const int TOPK = 8;
    Mat m, mg;
    if (type == T_F32) { m = f32mat(NE, K, 41, 0.1f); mg = f32mat(1, K, 42, 0.1f); }
    else if (type == T_Q8_0) { m = q8mat(NE, K, 44, 0.1f); mg = q8mat(1, K, 45, 0.1f); }
    else if (!f || !cut(*f, NE, K, 4, m) || !cut(*f, 1, K, 9, mg)) return;
    std::vector<float> h((size_t) kWinMax * K);
    std::vector<A8g> hq;
    for (int c = 0; c < kWinMax; ++c) {
        const auto v = randv(K, 300 + c);
        std::copy(v.begin(), v.end(), h.begin() + (size_t) c * K);
        const auto a = a8v(v);
        hq.insert(hq.end(), a.begin(), a.end());
    }
    const std::vector<float> bias = randv(NE, 43, 0.05f);
    const bool fl = IsFloatRt(m.type);
    struct Out { std::vector<float> logits, wsel, sg; std::vector<int> sel; int cnt; };
    auto run = [&](int n) {
        Out o;
        o.logits.assign((size_t) kWinMax * (NE + 1), 0.0f);
        o.sel.assign((size_t) kWinMax * TOPK, -1);
        o.wsel.assign((size_t) kWinMax * TOPK, -7.0f);
        o.sg.assign(kWinMax, -7.0f);
        o.cnt = 0;
        RouterArgs p{};
        const MatView wv = m.view(), gv = mg.view();
        router_weights(p, wv, &gv);
        p.h = h.data(); p.h_stride = K; p.hq = hq.data(); p.hq_stride = K / 32;
        p.topk = TOPK; p.mode = mode; p.renorm = 1; p.bias = bias.data(); p.wscale = 1.5f;
        p.logits = o.logits.data(); p.cnt = &o.cnt; p.sel = o.sel.data(); p.wsel = o.wsel.data(); p.sg = o.sg.data(); p.n_dev = &n;
        if (wide) { if (!router_x_emu(m.type, p)) o.cnt = -1; } else router_emu(m.type, p, 5);
        return o;
    };
    const Out o16 = run(kWinMax);
    double err = 0;
    bool picks_ok = o16.cnt == 0;
    for (int c = 0; c < kWinMax; ++c) {
        std::vector<double> x(K);
        if (fl) for (int i = 0; i < K; ++i) x[i] = h[(size_t) c * K + i];
        else { const auto q = a8deq(std::vector<A8g>(hq.begin() + c * (K / 32), hq.begin() + (c + 1) * (K / 32))); x = q; }
        for (int e = 0; e <= NE; ++e) {
            double mag;
            const double d = e < NE ? m.dot(e, x, 0, mag) : mg.dot(0, x, 0, mag);
            err = std::max(err, rel(o16.logits[(size_t) c * (NE + 1) + e], d, mag));
        }
        // the picks from the kernel's own logits, in double
        const float * lg = &o16.logits[(size_t) c * (NE + 1)];
        std::vector<double> pr(NE), key(NE);
        double mx = -1e300, s = 0;
        for (int e = 0; e < NE; ++e) mx = std::max(mx, (double) lg[e]);
        for (int e = 0; e < NE; ++e) {
            if (mode == RT_SOFTMAX) { pr[e] = std::exp(lg[e] - mx); s += pr[e]; }
            else { pr[e] = 1 / (1 + std::exp(-(double) lg[e])); key[e] = pr[e] + bias[e]; }
        }
        if (mode == RT_SOFTMAX) for (int e = 0; e < NE; ++e) { pr[e] /= s; key[e] = pr[e]; }
        std::vector<int> idx(NE);
        for (int e = 0; e < NE; ++e) idx[e] = e;
        std::stable_sort(idx.begin(), idx.end(), [&](int a, int b) { return key[a] > key[b]; });
        double ws = 0;
        for (int j = 0; j < TOPK; ++j) ws += pr[idx[j]];
        for (int j = 0; j < TOPK; ++j) {
            if (o16.sel[(size_t) c * TOPK + j] != idx[j]) { picks_ok = false; }
            err = std::max(err, rel(o16.wsel[(size_t) c * TOPK + j], pr[idx[j]] / ws * 1.5, 1.5));
        }
        if (o16.sg[c] != lg[NE]) picks_ok = false;
    }
    bool same = true;
    for (int n = 1; n < kWinMax && same; ++n) {
        const Out o = run(n);
        if (o.cnt != 0) same = false;
        for (int c = 0; c < kWinMax; ++c) {
            const bool in = c < n;
            for (int j = 0; j < TOPK; ++j) {
                const size_t i = (size_t) c * TOPK + j;
                if (in ? (o.sel[i] != o16.sel[i] || !same_bits(&o.wsel[i], &o16.wsel[i], 1)) : (o.sel[i] != -1 || o.wsel[i] != -7.0f)) { same = false; }
            }
            if (in ? !same_bits(&o.sg[c], &o16.sg[c], 1) : o.sg[c] != -7.0f) same = false;
        }
    }
    char nm[64];
    std::snprintf(nm, sizeof nm, "router%s %d %s %s", wide ? " x" : "", K, type_name_rt(m.type), mode == RT_SOFTMAX ? "softmax" : "sigmoid+bias");
    report(nm, err, 2e-5, same, picks_ok ? "picks ok" : "PICKS BAD", picks_ok);
}

// ---- K3: hyper-connection norm + mixer read ----
static void test_hc(const fx::Fixture & f) {
    const int E = 256, HC = 4, RANK = 64, PARTS = 2;
    const float eps = 1e-6f, s = 0.25f;
    Mat up;
    if (!cut(f, HC * E, RANK, 6, up)) return;
    const std::vector<float> X = randv((size_t) kWinMax * HC * E, 51), w = randv((size_t) HC * E, 52, 0.3f);
    std::vector<float> wn(w.size());
    for (size_t i = 0; i < w.size(); ++i) wn[i] = 1.0f + w[i];
    const std::vector<float> sd = randv((size_t) kWinMax * PARTS * RANK, 53), inj = randv((size_t) kWinMax * PARTS * HC, 54);
    struct Out { std::vector<float> xn, h, injf; std::vector<A8g> xq, hq; };
    auto run = [&](int n) {
        Out o;
        o.xn.assign((size_t) kWinMax * HC * E, -7.0f); o.h.assign((size_t) kWinMax * E, -7.0f); o.injf.assign((size_t) kWinMax * HC, -7.0f);
        A8g z{}; std::memset(&z, 0x5a, sizeof z);
        o.xq.assign((size_t) kWinMax * HC * E / 32, z); o.hq.assign((size_t) kWinMax * E / 32, z);
        HcNormArgs a{X.data(), HC * E, wn.data(), o.xn.data(), HC * E, o.xq.data(), HC * E / 32, E, HC, eps, &n};
        tlm_emu::launch(tlm_emu::dim(HC, kWinMax), tlm_emu::dim(256), 0, [&] { k_hc_norm(a); });
        HcMixArgs b{};
        hc_up_weights(b, up.view(), 0.75f);
        b.sd = sd.data(); b.sd_stride = RANK; b.inj = inj.data(); b.inj_stride = HC; b.parts = PARTS;
        b.xn = o.xn.data(); b.xn_stride = HC * E; b.h = o.h.data(); b.h_stride = E; b.hq = o.hq.data(); b.hq_stride = E / 32;
        b.injf = o.injf.data(); b.injf_stride = HC; b.E = E; b.HC = HC; b.s = s; b.n_dev = &n;
        switch (up.type) {
#define X(TT) case TT: tlm_emu::launch(tlm_emu::dim(E / 32), tlm_emu::dim(256), hc_mix_smem(TT, RANK), [&] { k_hc_mix<TT>(b); }); break;
            TLM_BLOCK_TYPES(X)
#undef X
        }
        return o;
    };
    const Out o16 = run(kWinMax);
    double err = 0;
    bool exact = true;
    for (int c = 0; c < kWinMax; ++c) {
        for (int k = 0; k < HC; ++k) {
            double ss = 0;
            for (int i = 0; i < E; ++i) { const double v = X[(size_t) c * HC * E + k * E + i]; ss += v * v; }
            const double r = 1 / std::sqrt(ss / E + eps);
            for (int i = 0; i < E; ++i) {
                const size_t j = (size_t) k * E + i;
                const double want = X[(size_t) c * HC * E + j] * r * wn[j];
                err = std::max(err, rel(o16.xn[(size_t) c * HC * E + j], want, std::fabs(want) + 1e-3));
            }
        }
        const auto xq = a8v(std::vector<float>(o16.xn.begin() + (size_t) c * HC * E, o16.xn.begin() + (size_t) (c + 1) * HC * E));
        if (std::memcmp(xq.data(), &o16.xq[(size_t) c * HC * E / 32], xq.size() * sizeof(A8g))) exact = false;
        // z as the kernel makes it (parts in order, silu, 8-bit), then the gated mean
        std::vector<float> z(RANK);
        for (int i = 0; i < RANK; ++i) { float t = 0; for (int q = 0; q < PARTS; ++q) t += sd[((size_t) c * PARTS + q) * RANK + i]; z[i] = t / (1.0f + std::exp(-t)); }
        const auto zq = a8q_ref(z);
        for (int e = 0; e < E; ++e) {
            double hv = 0, hm = 0;
            for (int k = 0; k < HC; ++k) {
                double mag;
                const double d = up.dot(k * E + e, zq, 0, mag) * 0.75;
                const double xv = o16.xn[(size_t) c * HC * E + k * E + e];
                hv += xv / (1 + std::exp(-d)); hm += std::fabs(xv) * (1 + mag);
            }
            err = std::max(err, rel(o16.h[(size_t) c * E + e], hv * s, hm * s));
        }
        const auto hq = a8v(std::vector<float>(o16.h.begin() + (size_t) c * E, o16.h.begin() + (size_t) (c + 1) * E));
        if (std::memcmp(hq.data(), &o16.hq[(size_t) c * E / 32], hq.size() * sizeof(A8g))) exact = false;
        for (int k = 0; k < HC; ++k) {
            double t = 0;
            for (int q = 0; q < PARTS; ++q) t += inj[((size_t) c * PARTS + q) * HC + k];
            err = std::max(err, rel(o16.injf[(size_t) c * HC + k], 2 / (1 + std::exp(-t)), 2));
        }
    }
    bool same = true;
    for (int n = 1; n < kWinMax && same; ++n) {
        const Out o = run(n);
        for (int c = 0; c < kWinMax; ++c) {
            const bool in = c < n;
            auto chk = [&](const float * a, const float * b, size_t len) { if (in ? !same_bits(a, b, len) : *a != -7.0f) same = false; };
            chk(&o.xn[(size_t) c * HC * E], &o16.xn[(size_t) c * HC * E], (size_t) HC * E);
            chk(&o.h[(size_t) c * E], &o16.h[(size_t) c * E], E);
            chk(&o.injf[(size_t) c * HC], &o16.injf[(size_t) c * HC], HC);
            if (in && (std::memcmp(&o.xq[(size_t) c * HC * E / 32], &o16.xq[(size_t) c * HC * E / 32], (size_t) HC * E / 32 * sizeof(A8g)) ||
                       std::memcmp(&o.hq[(size_t) c * E / 32], &o16.hq[(size_t) c * E / 32], (size_t) E / 32 * sizeof(A8g)))) same = false;
        }
    }
    char nm[64];
    std::snprintf(nm, sizeof nm, "hc norm+mix up=%s", f.name.c_str());
    report(nm, err, 2e-5, same, exact ? "8-bit exact" : "8-BIT DIFF", exact);
}

// ---- K11 + K12: grouped experts ----
static void test_experts(const fx::Fixture & f, bool widths, bool tier_t = false) {
    const int K = 256, F = 256, E = 256, NEXP = 8, TOPK = 4, HC = 4;
    Mat g, u, d, sg_, su_, sd_;
    if (!cut(f, NEXP * F, K, 11, g) || !cut(f, NEXP * F, K, 12, u) || !cut(f, NEXP * E, F, 13, d)) return;
    if (!cut(f, F, K, 14, sg_) || !cut(f, F, K, 15, su_) || !cut(f, E, F, 16, sd_)) return;
    std::mt19937 rng(77);
    std::vector<int> sel((size_t) kWinMax * TOPK);
    std::vector<float> wsel((size_t) kWinMax * TOPK);
    for (int c = 0; c < kWinMax; ++c) {
        std::vector<int> pool(NEXP);
        for (int e = 0; e < NEXP; ++e) pool[e] = e;
        std::shuffle(pool.begin(), pool.end(), rng);
        for (int j = 0; j < TOPK; ++j) { sel[(size_t) c * TOPK + j] = pool[j]; wsel[(size_t) c * TOPK + j] = 0.1f + 0.2f * (float) j; }
    }
    const std::vector<float> scg = randv(NEXP, 61, 0.2f), scu = randv(NEXP, 62, 0.2f), scd = randv(NEXP, 63, 0.2f);
    const std::vector<float> sgv = randv(kWinMax, 64), X0 = randv((size_t) kWinMax * HC * E, 65), inj = randv((size_t) kWinMax * HC, 66);
    std::vector<A8g> xa;
    std::vector<std::vector<double>> xq(kWinMax);
    for (int c = 0; c < kWinMax; ++c) { const auto a = a8v(randv(K, 400 + c)); xa.insert(xa.end(), a.begin(), a.end()); xq[c] = a8deq(a); }
    const int FB = F / 32;
    struct Out { std::vector<A8g> act; std::vector<float> X; std::vector<int> cnt; };
    auto run = [&](int n) {
        Out o;
        A8g z{}; std::memset(&z, 0x5a, sizeof z);
        o.act.assign((size_t) kWinMax * (TOPK + 1) * FB, z);
        o.X = X0;
        o.cnt.assign(E / 32, 0);
        std::vector<float> yd((size_t) kWinMax * (TOPK + 1) * E, 0.0f);
        ExpGuArgs a{};
        exp_gu_weights(a, g.view(NEXP), u.view(NEXP));
        exp_gu_shared(a, sg_.view(), su_.view(), 0.5f, 0.7f);
        a.sc_g = scg.data(); a.sc_u = scu.data(); a.topk = TOPK; a.nmax = kWinMax; a.sel = sel.data(); a.x = xa.data(); a.x_stride = K / 32;
        a.act = o.act.data(); a.n_dev = &n;
        exp_gate_up_emu(g.type, a, tier_t);
        ExpDownArgs b{};
        exp_down_weights(b, d.view(NEXP));
        exp_down_shared(b, sd_.view(), 0.9f);
        b.sc = scd.data(); b.topk = TOPK; b.nmax = kWinMax; b.sel = sel.data(); b.wsel = wsel.data(); b.sg = sgv.data();
        b.act = o.act.data(); b.yd = yd.data(); b.cnt = o.cnt.data();
        b.X = o.X.data(); b.X_stride = HC * E; b.inj = inj.data(); b.inj_stride = HC; b.HC = HC; b.n_dev = &n;
        exp_down_emu(d.type, b, tier_t);
        return o;
    };
    const Out o16 = run(kWinMax);
    double err = 0, gu = 0;
    bool cnt_ok = std::all_of(o16.cnt.begin(), o16.cnt.end(), [](int v) { return v == 0; });
    for (int c = 0; c < kWinMax; ++c) {
        std::vector<double> out(E, 0.0), mag(E, 0.0);
        for (int j = 0; j <= TOPK; ++j) {
            const bool sh = j == TOPK;
            const int e = sh ? 0 : sel[(size_t) c * TOPK + j];
            const Mat & G = sh ? sg_ : g, & U = sh ? su_ : u, & D = sh ? sd_ : d;
            const double sgs = sh ? 0.5 : scg[e], sus = sh ? 0.7 : scu[e], sds = sh ? 0.9 : scd[e];
            const int rg = sh ? 0 : e * F, rd = sh ? 0 : e * E;
            // gate / up -> a, against the kernel's 8-bit act (within half a step of each block)
            const A8g * ab = &o16.act[((size_t) c * (TOPK + 1) + j) * FB];
            for (int fi = 0; fi < F; ++fi) {
                double m1, m2;
                const double gv = G.dot(rg + fi, xq[c], 0, m1) * sgs, uv = U.dot(rg + fi, xq[c], 0, m2) * sus;
                const double a = gv / (1 + std::exp(-gv)) * uv;
                const A8g & blk = ab[fi / 32];
                const double got = (double) blk.q[fi % 32] * blk.d;
                const double step = blk.d > 0 ? blk.d : 1e-30;
                const double bound = 0.5 * step + 1e-5 * (std::fabs(m1 * sgs) + 1) * (std::fabs(m2 * sus) + 1);
                gu = std::max(gu, std::fabs(got - a) / bound);
            }
            // down, from the kernel's own act
            std::vector<double> av(F);
            for (int fi = 0; fi < F; ++fi) av[fi] = (double) ab[fi / 32].q[fi % 32] * ab[fi / 32].d;
            const double wj = sh ? 1 / (1 + std::exp(-(double) sgv[c])) : wsel[(size_t) c * TOPK + j];
            for (int r = 0; r < E; ++r) { double mm; const double y = D.dot(rd + r, av, 0, mm) * sds; out[r] += wj * y; mag[r] += std::fabs(wj * mm * sds); }
        }
        for (int k = 0; k < HC; ++k)
            for (int r = 0; r < E; ++r) {
                const size_t i = (size_t) c * HC * E + (size_t) k * E + r;
                const double want = X0[i] + out[r] * inj[(size_t) c * HC + k];
                err = std::max(err, rel(o16.X[i], want, mag[r] * std::fabs(inj[(size_t) c * HC + k]) + std::fabs(want)));
            }
    }
    bool same = true;
    for (int n = 1; n < kWinMax && same && widths; ++n) {
        const Out o = run(n);
        if (!std::all_of(o.cnt.begin(), o.cnt.end(), [](int v) { return v == 0; })) cnt_ok = false;
        for (int c = 0; c < kWinMax; ++c) {
            const size_t xo = (size_t) c * HC * E, ao = (size_t) c * (TOPK + 1) * FB;
            if (!same_bits(&o.X[xo], c < n ? &o16.X[xo] : &X0[xo], (size_t) HC * E)) same = false;
            if (c < n && std::memcmp(&o.act[ao], &o16.act[ao], (size_t) (TOPK + 1) * FB * sizeof(A8g))) same = false;
        }
    }
    char nm[64];
    std::snprintf(nm, sizeof nm, "experts %s %s%s", tier_t ? "T (int8 mma)" : "P", f.name.c_str(), widths ? "" : " (n=16 only)");
    char ex[64];
    std::snprintf(ex, sizeof ex, "gate/up %.2f of half a step%s", gu, cnt_ok ? "" : " COUNTERS BAD");
    report(nm, err, 2e-5, same, ex, cnt_ok && gu <= 1.0);
}


// ---- K7 + K8 + K9: attention prep, QSA, decode attention, combine ----
static double rope_ref(const std::vector<double> & x, int t, int n_rot, double pos, double base) {
    if (t >= n_rot) return x[t];
    const int half = n_rot / 2, i = t % half;
    const double th = pos * std::pow(base, -2.0 * i / n_rot);
    return t < half ? x[t] * std::cos(th) - x[t + half] * std::sin(th) : x[t - half] * std::sin(th) + x[t] * std::cos(th);
}
static std::vector<double> norm_ref(const float * x, int len, const float * w, double eps) {
    double ss = 0;
    for (int i = 0; i < len; ++i) ss += (double) x[i] * x[i];
    const double r = 1 / std::sqrt(ss / len + eps);
    std::vector<double> v(len);
    for (int i = 0; i < len; ++i) v[i] = x[i] * r * w[i];
    return v;
}
template <int KV>
static void test_attn(int p0) {
    constexpr int HD = 256;
    const int NH = 16, NKV = 2, NROT = 64, QH = 4, D = 128, R = 4, TOP = 3;
    const float base = 10000.0f, eps = 1e-6f;
    const int cells = p0 + kWinMax;
    const int64_t hb = kv_row_bytes(KV, HD), cell = hb * NKV;
    const int nbmax = cells / R + 1;
    // context before the window
    std::vector<uint8_t> kc0((size_t) cells * cell), vc0((size_t) cells * cell);
    std::vector<uint16_t> ic0((size_t) cells * D);
    {
        const auto kr = randv((size_t) cells * NKV * HD, 71), vr = randv((size_t) cells * NKV * HD, 72), ir = randv((size_t) cells * D, 73, 0.5f);
        for (int p = 0; p < p0; ++p)
            for (int g = 0; g < NKV; ++g)
                for (int b = 0; b < HD / 32; ++b)
                    for (int which = 0; which < 2; ++which) {
                        const float * src = &(which ? vr : kr)[((size_t) p * NKV + g) * HD + 32 * b];
                        uint8_t * row = &(which ? vc0 : kc0)[(size_t) p * cell + g * hb];
                        if (KV == KV_F16) for (int i = 0; i < 32; ++i) { const uint16_t hh = f2h_bits(src[i]); std::memcpy(row + 2 * (32 * b + i), &hh, 2); }
                        else {
                            float amax = 0;
                            for (int i = 0; i < 32; ++i) amax = std::fmax(amax, std::fabs(src[i]));
                            const float dd = amax / 127, id = dd ? 1 / dd : 0;
                            const uint16_t dh = f2h_bits(dd);
                            std::memcpy(row + 34 * b, &dh, 2);
                            for (int i = 0; i < 32; ++i) row[34 * b + 2 + i] = (uint8_t) (int8_t) std::lround(src[i] * id);
                        }
                    }
        for (int p = 0; p < p0; ++p) for (int i = 0; i < D; ++i) ic0[(size_t) p * D + i] = f2h_bits(ir[(size_t) p * D + i]);
    }
    const auto qg = randv((size_t) kWinMax * NH * 2 * HD, 74), kk = randv((size_t) kWinMax * NKV * HD, 75), vv = randv((size_t) kWinMax * NKV * HD, 76);
    const auto iq = randv((size_t) kWinMax * QH * D, 77), ik = randv((size_t) kWinMax * D, 78);
    auto mk_w = [](int n, unsigned seed) { auto v = randv(n, seed, 0.2f); for (float & x : v) x += 1.0f; return v; };
    const auto qn = mk_w(HD, 79), kn = mk_w(HD, 80), iqn = mk_w(D, 81), ikn = mk_w(D, 82);
    std::vector<int> pos(kWinMax);
    for (int c = 0; c < kWinMax; ++c) pos[c] = p0 + c;
    struct Out { std::vector<uint8_t> kc, vc; std::vector<uint16_t> ic; std::vector<float> qbuf, iqbuf, score, o; std::vector<int> sel, info; std::vector<A8g> oq; };
    auto run = [&](int n) {
        Out o;
        o.kc = kc0; o.vc = vc0; o.ic = ic0;
        o.qbuf.assign((size_t) kWinMax * NH * HD, -7.0f); o.iqbuf.assign((size_t) kWinMax * QH * D, -7.0f);
        o.score.assign((size_t) kWinMax * nbmax, -7.0f); o.o.assign((size_t) kWinMax * NH * HD, -7.0f);
        o.sel.assign((size_t) kWinMax * TOP, -1); o.info.assign((size_t) kWinMax * 2, -1);
        A8g z{}; std::memset(&z, 0x5a, sizeof z);
        o.oq.assign((size_t) kWinMax * NH * HD / 32, z);
        std::vector<float> po((size_t) kWinMax * NH * kAttSplit * HD), pm((size_t) kWinMax * NH * kAttSplit), pl(pm.size());
        AttnPrepArgs a{};
        a.qg = qg.data(); a.qg_stride = NH * 2 * HD; a.gated = 1; a.kk = kk.data(); a.kk_stride = NKV * HD; a.vv = vv.data(); a.vv_stride = NKV * HD;
        a.q_norm = qn.data(); a.k_norm = kn.data(); a.k_cache = o.kc.data(); a.v_cache = o.vc.data(); a.k_cell = cell; a.v_cell = cell; a.kv_type = KV;
        a.qbuf = o.qbuf.data(); a.qbuf_stride = NH * HD; a.n_head = NH; a.n_kv = NKV; a.hd = HD; a.n_rot = NROT;
        a.base = base; a.fscale = 1.0f; a.mscale = 1.0f; a.eps = eps; a.pos = pos.data();
        a.iq = iq.data(); a.iq_stride = QH * D; a.ik = ik.data(); a.ik_stride = D; a.iq_norm = iqn.data(); a.ik_norm = ikn.data();
        a.kc = o.ic.data(); a.iqbuf = o.iqbuf.data(); a.iqbuf_stride = QH * D; a.ik_out = nullptr; a.qsa_heads = QH; a.qsa_dim = D; a.ratio = R; a.n_dev = &n;
        tlm_emu::launch(tlm_emu::dim(NH + NKV + 1, kWinMax), tlm_emu::dim(HD), 0, [&] { k_attn_prep(a); });
        QsaArgs q{o.ic.data(), o.iqbuf.data(), QH * D, o.score.data(), nbmax, o.sel.data(), TOP, o.info.data(), QH, D, R, TOP, pos.data(), &n};
        tlm_emu::launch(tlm_emu::dim(3), tlm_emu::dim(256), qsa_score_smem(QH, D), [&] { k_qsa_score(q); });
        tlm_emu::launch(tlm_emu::dim(kWinMax), tlm_emu::dim(1024), 0, [&] { k_qsa_select(q); });
        AttArgs t{o.qbuf.data(), NH * HD, o.kc.data(), o.vc.data(), cell, cell, po.data(), pm.data(), pl.data(), NH, NKV,
                  1.0f / std::sqrt((float) HD), o.sel.data(), TOP, o.info.data(), R, pos.data(), &n};
        tlm_emu::launch(tlm_emu::dim(NKV, kAttSplit, kWinMax), tlm_emu::dim(256), 0, [&] { k_attn<HD, KV>(t); });
        AttCombArgs cb{po.data(), pm.data(), pl.data(), qg.data(), NH * 2 * HD, o.o.data(), NH * HD, o.oq.data(), NH * HD / 32, NH, HD, &n};
        tlm_emu::launch(tlm_emu::dim(NH, kWinMax), tlm_emu::dim(HD), 0, [&] { k_attn_comb(cb); });
        return o;
    };
    const Out o16 = run(kWinMax);
    double e_prep = 0, e_score = 0, e_att = 0;
    bool sel_ok = true, exact = true;
    auto kvdec = [&](const std::vector<uint8_t> & c, int p, int g, int i) { return (double) kv_get(KV, &c[(size_t) p * cell + g * hb], i); };
    for (int c = 0; c < kWinMax; ++c) {
        // prep: queries, keys and values in the cache, indexer queries
        for (int h = 0; h < NH; ++h) {
            const auto v = norm_ref(&qg[(size_t) c * NH * 2 * HD + (size_t) h * 2 * HD], HD, qn.data(), eps);
            for (int t = 0; t < HD; ++t) e_prep = std::max(e_prep, rel(o16.qbuf[(size_t) c * NH * HD + h * HD + t], rope_ref(v, t, NROT, pos[c], base), 1.0 + std::fabs(v[t])));
        }
        for (int g = 0; g < NKV; ++g) {
            const auto v = norm_ref(&kk[(size_t) c * NKV * HD + (size_t) g * HD], HD, kn.data(), eps);
            double amk = 0, amv = 0;
            for (int t = 0; t < HD; ++t) { amk = std::max(amk, std::fabs(rope_ref(v, t, NROT, pos[c], base))); amv = std::max(amv, (double) std::fabs(vv[(size_t) c * NKV * HD + g * HD + t])); }
            const double qk = KV == KV_F16 ? 1.0 / 1024 : 1.0 / 127, qv = qk;   // the cache's own rounding, relative
            for (int t = 0; t < HD; ++t) {
                const double kr = rope_ref(v, t, NROT, pos[c], base), vr = vv[(size_t) c * NKV * HD + g * HD + t];
                e_prep = std::max(e_prep, 2e-5 * std::fabs(kvdec(o16.kc, pos[c], g, t) - kr) / (qk * (KV == KV_F16 ? std::fabs(kr) : amk) + 1e-5 * amk));
                e_prep = std::max(e_prep, 2e-5 * std::fabs(kvdec(o16.vc, pos[c], g, t) - vr) / (qv * (KV == KV_F16 ? std::fabs(vr) : amv) + 1e-6 * amv));
            }
        }
        for (int h = 0; h < QH; ++h) {
            const auto v = norm_ref(&iq[(size_t) c * QH * D + (size_t) h * D], D, iqn.data(), eps);
            for (int t = 0; t < D; ++t) e_prep = std::max(e_prep, rel(o16.iqbuf[(size_t) c * QH * D + h * D + t], rope_ref(v, t, NROT, pos[c], base), 1.0 + std::fabs(v[t])));
        }
        // QSA: scores from the kernel's queries and block keys; the selection from the kernel's scores
        const int nb = (pos[c] + 1) / R;
        const bool sparse = nb > TOP;
        if (o16.info[2 * c] != (sparse ? 1 : 0)) sel_ok = false;
        std::vector<int> selr;
        if (sparse) {
            for (int b = 0; b < nb; ++b) {
                double sc = 0, mag = 0;
                for (int h = 0; h < QH; ++h) {
                    double d = 0, dm = 0;
                    for (int t = 0; t < D; ++t) { const double pr = (double) o16.iqbuf[(size_t) c * QH * D + h * D + t] * h2f(o16.ic[(size_t) (b * R + R - 1) * D + t]); d += pr; dm += std::fabs(pr); }
                    sc += std::max(d, 0.0); mag += dm;
                }
                e_score = std::max(e_score, rel(o16.score[(size_t) c * nbmax + b], sc / std::sqrt((double) D), mag / std::sqrt((double) D)));
            }
            std::vector<int> idx(nb);
            for (int b = 0; b < nb; ++b) idx[b] = b;
            const float * scv = &o16.score[(size_t) c * nbmax];
            std::stable_sort(idx.begin(), idx.end(), [&](int x, int y) { return scv[x] > scv[y]; });
            selr.assign(idx.begin(), idx.begin() + TOP);
            std::sort(selr.begin(), selr.end());
            for (int j = 0; j < TOP; ++j) if (o16.sel[(size_t) c * TOP + j] != selr[j]) sel_ok = false;
        }
        // the span, then attention over the kernel's cache with the kernel's queries
        std::vector<int> span;
        if (!sparse) for (int p = 0; p <= pos[c]; ++p) span.push_back(p);
        else { for (int b : selr) for (int i = 0; i < R; ++i) span.push_back(b * R + i); for (int p = nb * R; p <= pos[c]; ++p) span.push_back(p); }
        if (o16.info[2 * c + 1] != (int) span.size()) sel_ok = false;
        for (int h = 0; h < NH; ++h) {
            const int g = h / (NH / NKV);
            std::vector<double> sc(span.size());
            double mx = -1e300;
            for (size_t i = 0; i < span.size(); ++i) {
                double d = 0;
                for (int t = 0; t < HD; ++t) d += (double) o16.qbuf[(size_t) c * NH * HD + h * HD + t] * kvdec(o16.kc, span[i], g, t);
                sc[i] = d / std::sqrt((double) HD); mx = std::max(mx, sc[i]);
            }
            double den = 0;
            for (double & x : sc) { x = std::exp(x - mx); den += x; }
            const double gate_sig = 1 / (1 + std::exp(-(double) qg[(size_t) c * NH * 2 * HD + (size_t) h * 2 * HD + HD]));
            for (int t = 0; t < HD; ++t) {
                double num = 0, mag = 0;
                for (size_t i = 0; i < span.size(); ++i) { const double v = kvdec(o16.vc, span[i], g, t); num += sc[i] * v; mag += sc[i] * std::fabs(v); }
                const double gs = 1 / (1 + std::exp(-(double) qg[(size_t) c * NH * 2 * HD + (size_t) h * 2 * HD + HD + t]));
                e_att = std::max(e_att, rel(o16.o[(size_t) c * NH * HD + h * HD + t], num / den * gs, mag / den * gs + 1e-6));
                (void) gate_sig;
            }
        }
        const auto oq = a8v(std::vector<float>(o16.o.begin() + (size_t) c * NH * HD, o16.o.begin() + (size_t) (c + 1) * NH * HD));
        if (std::memcmp(oq.data(), &o16.oq[(size_t) c * NH * HD / 32], oq.size() * sizeof(A8g))) exact = false;
    }
    bool same = true;
    for (int n = 1; n < kWinMax && same; ++n) {
        const Out o = run(n);
        for (int c = 0; c < kWinMax; ++c) {
            const bool in = c < n;
            const size_t cb = (size_t) pos[c] * cell;
            const auto & kref = in ? o16.kc : kc0, & vref = in ? o16.vc : vc0;
            if (std::memcmp(&o.kc[cb], &kref[cb], (size_t) cell) || std::memcmp(&o.vc[cb], &vref[cb], (size_t) cell)) same = false;
            if (std::memcmp(&o.ic[(size_t) pos[c] * D], &(in ? o16.ic : ic0)[(size_t) pos[c] * D], (size_t) D * 2)) same = false;
            auto chk = [&](const std::vector<float> & a, const std::vector<float> & b, size_t off, size_t len) { if (in ? !same_bits(&a[off], &b[off], len) : a[off] != -7.0f) same = false; };
            chk(o.qbuf, o16.qbuf, (size_t) c * NH * HD, (size_t) NH * HD);
            chk(o.iqbuf, o16.iqbuf, (size_t) c * QH * D, (size_t) QH * D);
            chk(o.o, o16.o, (size_t) c * NH * HD, (size_t) NH * HD);
            if (in && (o.info[2 * c] != o16.info[2 * c] || o.info[2 * c + 1] != o16.info[2 * c + 1])) same = false;
            if (in && o16.info[2 * c] == 1) {
                const int nb = (pos[c] + 1) / R;
                if (!same_bits(&o.score[(size_t) c * nbmax], &o16.score[(size_t) c * nbmax], (size_t) nb)) same = false;
                for (int j = 0; j < TOP; ++j) if (o.sel[(size_t) c * TOP + j] != o16.sel[(size_t) c * TOP + j]) same = false;
            }
            if (in && std::memcmp(&o.oq[(size_t) c * NH * HD / 32], &o16.oq[(size_t) c * NH * HD / 32], (size_t) NH * HD / 32 * sizeof(A8g))) same = false;
        }
    }
    char nm[80], ex[80];
    std::snprintf(nm, sizeof nm, "attention %s pos %d-%d prep", KV == KV_F16 ? "f16" : "q8_0", p0, p0 + kWinMax - 1);
    report(nm, e_prep, 2e-5, same);
    std::snprintf(nm, sizeof nm, "attention %s pos %d-%d qsa", KV == KV_F16 ? "f16" : "q8_0", p0, p0 + kWinMax - 1);
    report(nm, e_score, 2e-5, same, sel_ok ? "selection ok" : "SELECTION BAD", sel_ok);
    std::snprintf(nm, sizeof nm, "attention %s pos %d-%d attn", KV == KV_F16 ? "f16" : "q8_0", p0, p0 + kWinMax - 1);
    std::snprintf(ex, sizeof ex, "%s", exact ? "8-bit exact" : "8-BIT DIFF");
    report(nm, e_att, 2e-5, same, ex, exact);
}

// ---- K5 + K6: gated DeltaNet step, gated norm, commit ----
static void test_gdn(int grouped) {
    const int S = kGdnS, HK = 2, HV = 4, CDW = 2 * HK * S + HV * S;
    const float eps = 1e-6f;
    const auto cv = randv((size_t) kWinMax * CDW, 91), ba = randv((size_t) kWinMax * 2 * HV, 92), z = randv((size_t) kWinMax * HV * S, 93);
    const auto dt = randv(HV, 94, 0.5f), al = randv(HV, 95, 0.5f), st0 = randv((size_t) HV * S * S, 96, 0.05f);
    std::vector<float> A(HV), nw(S);
    for (int i = 0; i < HV; ++i) A[i] = -std::exp(al[i]);
    { const auto w = randv(S, 97, 0.2f); for (int i = 0; i < S; ++i) nw[i] = 1 + w[i]; }
    struct Out { std::vector<float> st, o; std::vector<A8g> oq; std::vector<int> cnt; };
    auto run = [&](int n, bool out, bool write, const std::vector<float> & st_in) {
        Out r;
        r.st = st_in; r.o.assign((size_t) kWinMax * HV * S, -7.0f); r.cnt.assign(HV, 0);
        A8g zz{}; std::memset(&zz, 0x5a, sizeof zz);
        r.oq.assign((size_t) kWinMax * HV * S / 32, zz);
        GdnArgs p{r.st.data(), cv.data(), CDW, ba.data(), 2 * HV, dt.data(), A.data(), r.o.data(), HV * S, z.data(), HV * S, nw.data(),
                  r.oq.data(), HV * S / 32, r.cnt.data(), 1, HK, HV, grouped, eps, &n};
        auto go = [&](auto kern) { tlm_emu::launch(tlm_emu::dim(HV, 4), tlm_emu::dim(128), 0, [&] { kern(p); }); };
        if (out && !write) go(k_gdn<true, false>);
        else if (out) go(k_gdn<true, true>);
        else go(k_gdn<false, true>);
        return r;
    };
    // double reference, token by token; states after each token
    std::vector<std::vector<double>> Ms((size_t) kWinMax + 1);
    Ms[0].assign(st0.begin(), st0.end());
    std::vector<double> oref((size_t) kWinMax * HV * S), omag(oref.size());
    for (int c = 0; c < kWinMax; ++c) {
        Ms[c + 1] = Ms[c];
        std::vector<double> & M = Ms[c + 1];
        for (int iv = 0; iv < HV; ++iv) {
            const int kh = grouped ? iv / (HV / HK) : iv % HK;
            const float * q = &cv[(size_t) c * CDW + kh * S], * k = &cv[(size_t) c * CDW + (HK + kh) * S], * v = &cv[(size_t) c * CDW + 2 * HK * S + iv * S];
            double sq = 0, sk = 0;
            for (int i = 0; i < S; ++i) { sq += (double) q[i] * q[i]; sk += (double) k[i] * k[i]; }
            const double rq = 1 / std::sqrt(sq + eps), rk = 1 / std::sqrt(sk + eps);
            const double beta = 1 / (1 + std::exp(-(double) ba[(size_t) c * 2 * HV + iv]));
            const double x = (double) ba[(size_t) c * 2 * HV + HV + iv] + dt[iv];
            const double g = std::exp((x > 20 ? x : std::log1p(std::exp(x))) * A[iv]);
            double * m = &M[(size_t) iv * S * S];
            for (int j = 0; j < S; ++j) {
                double d = 0;
                for (int i = 0; i < S; ++i) { m[j * S + i] *= g; d += m[j * S + i] * k[i] * rk; }
                const double dl = (v[j] - d) * beta;
                double y = 0, ym = 0;
                for (int i = 0; i < S; ++i) { m[j * S + i] += dl * k[i] * rk; y += m[j * S + i] * q[i] * rq; ym += std::fabs(m[j * S + i] * q[i] * rq); }
                oref[(size_t) c * HV * S + iv * S + j] = y / std::sqrt((double) S);
                omag[(size_t) c * HV * S + iv * S + j] = ym / std::sqrt((double) S);
            }
        }
    }
    const Out o16 = run(kWinMax, true, false, st0);
    double err = 0, gn = 0;
    bool kept = same_bits(o16.st.data(), st0.data(), st0.size()) && std::all_of(o16.cnt.begin(), o16.cnt.end(), [](int v) { return v == 0; });
    for (size_t i = 0; i < oref.size(); ++i) err = std::max(err, rel(o16.o[i], oref[i], omag[i] + 1e-3));
    for (int c = 0; c < kWinMax; ++c)                   // the gated norm, from the kernel's outputs, against its 8-bit blocks
        for (int iv = 0; iv < HV; ++iv) {
            double ss = 0;
            for (int j = 0; j < S; ++j) { const double y = o16.o[(size_t) c * HV * S + iv * S + j]; ss += y * y; }
            const double r = 1 / std::sqrt(ss / S + eps);
            for (int j = 0; j < S; ++j) {
                const size_t i = (size_t) c * HV * S + iv * S + j;
                const double want = o16.o[i] * r * nw[j] / (1 + std::exp(-(double) z[i]));
                const A8g & b = o16.oq[i / 32];
                gn = std::max(gn, std::fabs((double) b.q[i % 32] * b.d - want) / (0.5 * b.d + 1e-6 * std::fabs(want) + 1e-30));
            }
        }
    bool same = true;
    for (int n = 1; n < kWinMax && same; ++n) {
        const Out o = run(n, true, false, st0);
        for (int c = 0; c < kWinMax; ++c) {
            const size_t off = (size_t) c * HV * S;
            if (c < n ? !same_bits(&o.o[off], &o16.o[off], (size_t) HV * S) || std::memcmp(&o.oq[off / 32], &o16.oq[off / 32], (size_t) HV * S / 32 * sizeof(A8g))
                      : o.o[off] != -7.0f) same = false;
        }
    }
    // commit of a accepted tokens = a step of those a tokens with the memory written (plain decode), bit for bit
    double cerr = 0;
    bool commit_same = true;
    for (int a = 0; a <= kWinMax; ++a) {
        const Out cm = run(a, false, true, st0);
        if (a > 0) {
            const Out pd = run(a, true, true, st0);
            if (!same_bits(cm.st.data(), pd.st.data(), cm.st.size())) commit_same = false;
        } else if (!same_bits(cm.st.data(), st0.data(), st0.size())) commit_same = false;
        for (size_t i = 0; i < cm.st.size(); ++i) cerr = std::max(cerr, std::fabs(cm.st[i] - Ms[(size_t) a][i]) / (std::fabs(Ms[(size_t) a][i]) + 1e-2));
    }
    char nm[64], ex[96];
    std::snprintf(nm, sizeof nm, "gdn step (%s heads)", grouped ? "grouped" : "tiled");
    std::snprintf(ex, sizeof ex, "norm %.2f of half a step, memory %s", gn, kept ? "kept" : "CHANGED");
    report(nm, err, 2e-5, same, ex, kept && gn <= 1.0);
    std::snprintf(nm, sizeof nm, "gdn commit (%s heads)", grouped ? "grouped" : "tiled");
    report(nm, cerr, 2e-5, commit_same, commit_same ? "commit = plain step" : "COMMIT != STEP", commit_same);
}

int main(int argc, char ** argv) {
    const std::string dir = argc > 1 ? argv[1] : "fixtures";
    for (int i = 2; i < argc; ++i) if (!std::strcmp(argv[i], "--quick")) g_quick = true;
    const auto names = fx::manifest(dir);
    if (names.empty()) { std::printf("no fixtures in %s\n", dir.c_str()); return 2; }
    std::map<std::string, fx::Fixture> fix;
    for (const auto & nm : names) { fx::Fixture f; if (fx::load(dir, nm, f)) fix[nm] = f; }
    std::printf("%-34s %10s %13s %6s\n", "kernel", "max err", "", "width");
    if (argc > 2 && !std::strcmp(argv[2], "--router")) {          // (the block-a-row router alone)
        test_router(T_F32, nullptr, RT_SOFTMAX, true);
        test_router(T_F32, nullptr, RT_SIGMOID, true);
        test_router(T_F32, nullptr, RT_SOFTMAX, true, 2048, 256);
        if (fix.count("BF16")) test_router(T_BF16, &fix["BF16"], RT_SOFTMAX, true);
        std::printf("%s\n", g_fail ? "FAILED" : "ok");
        return g_fail ? 1 : 0;
    }
    test_f16();
    for (auto & kv : fix) test_wgemv_epi(kv.second);
    for (auto & kv : fix) if (!IsFloatRt(kv.second.type)) test_wgemv_epi(kv.second, true);
    for (const char * nm : {"Q8_0", "NVFP4", "Q4_K", "IQ2_XS"}) if (fix.count(nm)) { test_wgemv_part_conv(fix[nm]); test_wgemv_part_conv(fix[nm], true); }
    test_router(T_F32, nullptr, RT_SOFTMAX);
    test_router(T_F32, nullptr, RT_SIGMOID);
    if (fix.count("BF16")) test_router(T_BF16, &fix["BF16"], RT_SOFTMAX);
    test_router(T_Q8_0, nullptr, RT_SOFTMAX);
    test_router(T_F32, nullptr, RT_SOFTMAX, true);
    test_router(T_F32, nullptr, RT_SIGMOID, true);
    test_router(T_F32, nullptr, RT_SOFTMAX, true, 2048, 256);
    if (fix.count("BF16")) test_router(T_BF16, &fix["BF16"], RT_SOFTMAX, true);
    for (const char * nm : {"Q8_0", "NVFP4"}) if (fix.count(nm)) test_hc(fix[nm]);
    for (auto & kv : fix) {
        if (IsFloatRt(kv.second.type)) continue;
        const bool w = kv.first == "Q8_0" || kv.first == "NVFP4" || kv.first == "Q4_K";
        if (g_quick && !w) continue;
        test_experts(kv.second, w);
        test_experts(kv.second, w, true);
    }
    test_attn<KV_F16>(4);
    test_attn<KV_Q8_0>(40);
    test_gdn(0);
    test_gdn(1);
    std::printf("\n%d checks pass, %d fail\n%s\n", g_pass, g_fail, g_fail ? "PARITY FAIL" : "PARITY PASS");
    return g_fail ? 1 : 0;
}
