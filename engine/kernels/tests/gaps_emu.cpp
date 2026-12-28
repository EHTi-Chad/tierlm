// Host-emulated parity of the wave 7 kernels (kernel gaps found by the family lines): every kernel runs as written, one
// fiber a GPU thread (kemu.h), against double references, and window widths 1..16 bit-identical.
//
//     gaps_emu FIXTURE_DIR [--quick]
//
//   step      k_step_args / k_step_keep / k_step_next
//   embed     k_embed_rows (formats as files carry embeddings) against quant.h's deq, HC copies, Y copy, ids outside the
//             vocabulary; k_a8_cols against the host's a8_quant, bit for bit
//   ffn       k_ffn_gate_up (P, T; SwiGLU, GeGLU; per-token multipliers) + the down product with WE_ADD
//   expmx     the shared expert in its own type and width in the experts' launch (P, T): reference; equal to the plain
//             kernels bit for bit when the types agree; picks < -1 skipped; plain add (inj null); no_combine
//   commit    k_gdn_commit_all over 3 layers (different head counts) == per-layer k_gdn<false,true> + k_gdn_conv_commit
//   ba_khead  k_gdn reading Qwen3-Next's per-key-head [beta | alpha] rows == the same numbers laid out [beta | alpha]
//   ple       k_ple against a double reference; a window == its tokens one at a time; undo + k_ple_commit == plain
//   attn_t    k_attn_t (f16 tiles) against a double reference and k_pf_attn (tier P); outputs independent of N
//   mrope     k_attn_prep with M-RoPE: equal components == plain NeoX bit for bit; distinct components vs reference
#define TLM_HOST_EMU 1
#include "../glue.h"
#include "../attn.cuh"
#include "../gdn.cuh"
#include "../step.cuh"
#include "../ffn.cuh"
#include "../ple.cuh"
#include "../attn_t.cuh"
#include "fixtures.h"

#include <algorithm>
#include <cstdio>
#include <map>
#include <random>
#include <vector>

using namespace tlm;

static int g_fail = 0, g_pass = 0;
static bool g_quick = false;

static void report(const char * name, double err, double tol, bool width_ok, const char * extra = "", bool other_ok = true) {
    const bool ok = err <= tol && width_ok && other_ok;
    std::printf("%-40s %10.2e (tol %.0e) %6s %s %s\n", name, err, tol, width_ok ? "same" : "DIFF", extra, ok ? "pass" : "FAIL");
    if (ok) ++g_pass; else ++g_fail;
}
static std::vector<float> randv(size_t n, unsigned seed, float scale = 1.0f) {
    std::mt19937 r(seed);
    std::normal_distribution<float> nd(0.0f, scale);
    std::vector<float> v(n);
    for (float & x : v) x = nd(r);
    return v;
}
static std::vector<A8g> a8v(const std::vector<float> & x) {
    std::vector<A8g> a(x.size() / 32);
    for (size_t b = 0; b < a.size(); ++b) a8_quant(&x[32 * b], &a[b]);
    return a;
}
static std::vector<double> a8deq(const A8g * a, size_t nb) {
    std::vector<double> v(nb * 32);
    for (size_t b = 0; b < nb; ++b) for (int i = 0; i < 32; ++i) v[32 * b + i] = (double) a[b].q[i] * a[b].d;
    return v;
}
static double rel(double got, double want, double mag) { return std::fabs(got - want) / (mag > 1e-30 ? mag : 1e-30); }
static bool same_bits(const void * a, const void * b, size_t bytes) { return std::memcmp(a, b, bytes) == 0; }
static bool is_float_rt(int t) { return t == T_F32 || t == T_F16 || t == T_BF16 || t == T_F8_E4M3; }

struct Mat {
    int type = 0, rows = 0, k = 0;
    int64_t rb = 0;
    std::vector<uint8_t> raw;
    std::vector<float> ref;
    double dot(int r, const std::vector<double> & x, double & mag) const {
        double s = 0; mag = 0;
        for (int i = 0; i < k; ++i) { const double p = (double) ref[(size_t) r * k + i] * x[i]; s += p; mag += std::fabs(p); }
        return s;
    }
};
static bool cut(const fx::Fixture & f, int rows, int k, unsigned seed, Mat & m) {
    const TypeInfo ti = tlm::qtype_info(f.type);
    const int blk = is_float_type(f.type) ? 1 : ti.blk;
    if (blk <= 0 || k % blk != 0 || f.cols % k != 0) return false;
    const int per = f.cols / k;
    const int64_t prb = (int64_t) f.row_bytes() / per;
    m.type = f.type; m.rows = rows; m.k = k; m.rb = prb;
    m.raw.resize((size_t) rows * prb);
    m.ref.resize((size_t) rows * k);
    for (int r = 0; r < rows; ++r) {
        int piece = (int) ((r * 7 + seed * 13) % (unsigned) (f.rows * per));
        for (int t = 0; t < f.rows * per && !f.row_finite(piece / per); ++t) piece = (piece + 1) % (f.rows * per);
        const int fr = piece / per, fp = piece % per;
        std::memcpy(&m.raw[(size_t) r * prb], &f.raw[(size_t) fr * f.row_bytes() + (size_t) fp * prb], (size_t) prb);
        std::memcpy(&m.ref[(size_t) r * k], &f.ref[(size_t) fr * f.cols + (size_t) fp * k], (size_t) k * 4);
    }
    return true;
}
static std::vector<A8g> xcols(int K, unsigned seed, std::vector<std::vector<double>> & xq) {
    std::vector<A8g> xa;
    xq.assign(kWinMax, {});
    for (int c = 0; c < kWinMax; ++c) { const auto a = a8v(randv(K, seed + c)); xa.insert(xa.end(), a.begin(), a.end()); xq[c] = a8deq(a.data(), a.size()); }
    return xa;
}

// ---------------------------------------------------------------------------------------------------------------------
static void test_step() {
    Step st{};
    const int32_t nt = 7, un = 1, keep = 3; const int64_t p0 = 1234567;
    tlm_emu::launch(tlm_emu::dim(1), tlm_emu::dim(1), 0, [&] { k_step_args(&st, &nt, &p0, &un, nullptr); });
    bool ok = st.n == 7 && st.pos0 == 1234567 && st.undo == 1 && st.n_keep == 0;
    for (int c = 0; c < kWinMax; ++c) ok = ok && st.pos[c] == 1234567 + c && st.one[c] == 1.0f;
    tlm_emu::launch(tlm_emu::dim(1), tlm_emu::dim(1), 0, [&] { k_step_keep(&st, &keep, 1); });
    ok = ok && st.n_keep == 4 && st.undo == 0;
    tlm_emu::launch(tlm_emu::dim(1), tlm_emu::dim(1), 0, [&] { k_step_next(&st, 1); });
    ok = ok && st.pos0 == 1234568 && st.pos[15] == 1234568 + 15;
    const int32_t big = 99, zero = 0;
    tlm_emu::launch(tlm_emu::dim(1), tlm_emu::dim(1), 0, [&] { k_step_args(&st, &big, &p0, nullptr, nullptr); });
    ok = ok && st.n == kWinMax && st.n_keep == kWinMax && st.undo == 0;
    tlm_emu::launch(tlm_emu::dim(1), tlm_emu::dim(1), 0, [&] { k_step_args(&st, &zero, &p0, &zero, &keep); });
    ok = ok && st.n == 1 && st.n_keep == 3;
    report("step args / keep / next", 0, 0, true, "", ok);
}

static void test_embed(const fx::Fixture & f) {
    const int E = 512, V = 12, HC = 3;
    Mat t;
    if (!cut(f, V, E, 21, t)) return;
    const TypeInfo ti = tlm::qtype_info(f.type);
    const int blk = is_float_type(f.type) ? 1 : ti.blk;
    const int bbytes = is_float_type(f.type) ? (f.type == T_F32 ? 4 : f.type == T_F8_E4M3 ? 1 : 2) : ti.bytes;
    std::vector<int32_t> tok(kWinMax);
    for (int c = 0; c < kWinMax; ++c) tok[c] = (c * 5 + 3) % V;
    tok[6] = V + 4; tok[9] = -1;                                    // outside the vocabulary: zero rows
    auto run = [&](int n, std::vector<float> & X, std::vector<float> & Y) {
        X.assign((size_t) kWinMax * HC * E, -7.0f); Y.assign((size_t) kWinMax * E, -7.0f);
        EmbedRowsArgs a{};
        a.X = X.data(); a.X_stride = (int64_t) HC * E; a.HC = HC; a.Y = Y.data(); a.Y_stride = E;
        a.tok = tok.data(); a.table = t.raw.data(); a.type = f.type; a.row_bytes = t.rb; a.blk = blk; a.bbytes = bbytes;
        a.vocab = V; a.scale = 1.5f; a.E = E; a.n_dev = &n;
        tlm_emu::launch(tlm_emu::dim(E / 256, kWinMax), tlm_emu::dim(256), 0, [&] { k_embed_rows(a); });
    };
    std::vector<float> X16, Y16, X, Y;
    run(kWinMax, X16, Y16);
    double err = 0;
    for (int c = 0; c < kWinMax; ++c)
        for (int i = 0; i < E; ++i) {
            const bool in = tok[c] >= 0 && tok[c] < V;
            const double want = in ? (double) t.ref[(size_t) tok[c] * E + i] * 1.5 : 0.0;
            for (int k = 0; k < HC; ++k) err = std::max(err, rel(X16[(size_t) c * HC * E + k * E + i], want, std::fabs(want) + 1e-6));
            err = std::max(err, rel(Y16[(size_t) c * E + i], want, std::fabs(want) + 1e-6));
        }
    bool same = true;
    for (int n = 1; n < kWinMax && same; ++n) {
        run(n, X, Y);
        for (int c = 0; c < kWinMax; ++c) {
            if (c < n) same = same && same_bits(&X[(size_t) c * HC * E], &X16[(size_t) c * HC * E], (size_t) HC * E * 4) && same_bits(&Y[(size_t) c * E], &Y16[(size_t) c * E], (size_t) E * 4);
            else same = same && std::all_of(&X[(size_t) c * HC * E], &X[(size_t) (c + 1) * HC * E], [](float v) { return v == -7.0f; });
        }
    }
    char nm[64];
    std::snprintf(nm, sizeof nm, "embed rows %s", f.name.c_str());
    report(nm, err, 1e-6, same);
}

static void test_a8_cols() {
    const int K = 768;
    const auto x = randv((size_t) kWinMax * K, 31);
    std::vector<A8g> want((size_t) kWinMax * K / 32);
    for (size_t b = 0; b < want.size(); ++b) a8_quant(&x[32 * b], &want[b]);
    bool ok = true, same = true;
    for (int n = 1; n <= kWinMax; ++n) {
        A8g z{}; std::memset(&z, 0x5a, sizeof z);
        std::vector<A8g> out(want.size(), z);
        tlm_emu::launch(tlm_emu::dim(3), tlm_emu::dim(128), 0, [&] { k_a8_cols(x.data(), K, K, out.data(), K / 32, &n); });
        if (!same_bits(out.data(), want.data(), (size_t) n * K / 32 * sizeof(A8g))) (n == kWinMax ? ok : same) = false;
        for (size_t b = (size_t) n * K / 32; b < out.size(); ++b) if (!same_bits(&out[b], &z, sizeof z)) same = false;
    }
    report("a8 cols (== a8_quant)", 0, 0, same, "", ok);
}

// ---- dense FFN: gate/up (P or T) then the down product with WE_ADD ----
static void test_ffn(const fx::Fixture & f, bool tier_t, int act, int mul_mode) {
    const int K = 256, F = 128, E = 64;
    Mat g, u, d;
    if (!cut(f, F, K, 41, g) || !cut(f, F, K, 42, u) || !cut(f, E, F, 43, d)) return;
    std::vector<std::vector<double>> xq;
    const auto xa = xcols(K, 500, xq);
    const auto mul = randv(kWinMax, 44), X0 = randv((size_t) kWinMax * E, 45);
    const float scg = 0.8f, scu = 1.3f, scd = 0.6f;
    struct Out { std::vector<A8g> act; std::vector<float> X; };
    auto run = [&](int n) {
        Out o;
        A8g z{}; std::memset(&z, 0x5a, sizeof z);
        o.act.assign((size_t) kWinMax * F / 32, z);
        o.X = X0;
        FfnGuArgs a{};
        a.g = g.raw.data(); a.g_row_bytes = g.rb; a.u = u.raw.data(); a.u_row_bytes = u.rb; a.sc_g = scg; a.sc_u = scu;
        a.F = F; a.K = K; a.act = act; a.mul_mode = mul_mode; a.mul = mul.data();
        a.x = xa.data(); a.x_stride = K / 32; a.act_out = o.act.data(); a.act_stride = F / 32; a.n_dev = &n;
        ffn_gate_up_emu(f.type, a, tier_t);
        WgemvEpiArgs p{};
        p.s[0] = {d.raw.data(), d.rb, E, WE_ADD, nullptr, 0, scd};
        p.nseg = 1; p.k = F; p.parts = 1; p.x = o.act.data(); p.x_stride = F / 32; p.n_dev = &n;
        p.X = o.X.data(); p.X_stride = E;
        wgemv_epi_emu(d.type, p, 3, tier_t && !is_float_rt(d.type));
        return o;
    };
    const Out o16 = run(kWinMax);
    double gu = 0, err = 0;
    for (int c = 0; c < kWinMax; ++c) {
        const A8g * ab = &o16.act[(size_t) c * F / 32];
        const double mc = mul_mode == FFN_MUL_SIG ? 1 / (1 + std::exp(-(double) mul[c])) : mul_mode == FFN_MUL_RAW ? mul[c] : 1.0;
        for (int fi = 0; fi < F; ++fi) {
            double m1, m2;
            const double gv = g.dot(fi, xq[c], m1) * scg, uv = u.dot(fi, xq[c], m2) * scu;
            const double ga = act == FFN_GEGLU ? 0.5 * gv * (1 + std::tanh(0.7978845608028654 * (gv + 0.044715 * gv * gv * gv))) : gv / (1 + std::exp(-gv));
            const double a = ga * uv * mc;
            const A8g & blk = ab[fi / 32];
            const double got = (double) blk.q[fi % 32] * blk.d;
            const double bound = 0.5 * (blk.d > 0 ? blk.d : 1e-30) + 1e-5 * (std::fabs(m1 * scg) + 1) * (std::fabs(m2 * scu) + 1) * (std::fabs(mc) + 1);
            gu = std::max(gu, std::fabs(got - a) / bound);
        }
        const auto av = a8deq(ab, F / 32);
        for (int r = 0; r < E; ++r) {
            double mm;
            const double want = X0[(size_t) c * E + r] + d.dot(r, av, mm) * scd;
            err = std::max(err, rel(o16.X[(size_t) c * E + r], want, mm * scd + std::fabs(want)));
        }
    }
    bool same = true;
    for (int n = 1; n < kWinMax && same; ++n) {
        const Out o = run(n);
        for (int c = 0; c < kWinMax; ++c) {
            if (!same_bits(&o.X[(size_t) c * E], c < n ? &o16.X[(size_t) c * E] : &X0[(size_t) c * E], (size_t) E * 4)) same = false;
            if (c < n && !same_bits(&o.act[(size_t) c * F / 32], &o16.act[(size_t) c * F / 32], (size_t) F / 32 * sizeof(A8g))) same = false;
        }
    }
    char nm[80], ex[64];
    std::snprintf(nm, sizeof nm, "ffn %s %s %s%s", tier_t ? "T" : "P", act == FFN_GEGLU ? "geglu" : "swiglu", f.name.c_str(),
                  mul_mode == FFN_MUL_SIG ? " x sig" : mul_mode == FFN_MUL_RAW ? " x mul" : "");
    std::snprintf(ex, sizeof ex, "gate/up %.2f of half a step", gu);
    report(nm, err, 2e-5, same, ex, gu <= 1.0);
}

// ---- the experts with a shared expert in its own type (TS) and width (FS) ----
struct ExpCase {
    int K = 256, F = 256, FS = 512, E = 256, NEXP = 8, TOPK = 4, HC = 2;
    Mat g, u, d, sg, su, sd;
    std::vector<int> sel; std::vector<float> wsel, scg, scu, scd, sgv, X0, inj;
    std::vector<A8g> xa; std::vector<std::vector<double>> xq;
};
static bool exp_case(ExpCase & k, const fx::Fixture & fr, const fx::Fixture & fs, int FS) {
    k.FS = FS;
    if (!cut(fr, k.NEXP * k.F, k.K, 11, k.g) || !cut(fr, k.NEXP * k.F, k.K, 12, k.u) || !cut(fr, k.NEXP * k.E, k.F, 13, k.d)) return false;
    if (!cut(fs, FS, k.K, 14, k.sg) || !cut(fs, FS, k.K, 15, k.su) || !cut(fs, k.E, FS, 16, k.sd)) return false;
    std::mt19937 rng(78);
    k.sel.resize((size_t) kWinMax * k.TOPK); k.wsel.resize(k.sel.size());
    for (int c = 0; c < kWinMax; ++c) {
        std::vector<int> pool(k.NEXP);
        for (int e = 0; e < k.NEXP; ++e) pool[e] = e;
        std::shuffle(pool.begin(), pool.end(), rng);
        for (int j = 0; j < k.TOPK; ++j) { k.sel[(size_t) c * k.TOPK + j] = pool[j]; k.wsel[(size_t) c * k.TOPK + j] = 0.1f + 0.2f * j; }
    }
    k.scg = randv(k.NEXP, 61, 0.2f); k.scu = randv(k.NEXP, 62, 0.2f); k.scd = randv(k.NEXP, 63, 0.2f);
    k.sgv = randv(kWinMax, 64); k.X0 = randv((size_t) kWinMax * k.HC * k.E, 65); k.inj = randv((size_t) kWinMax * k.HC, 66);
    k.xa = xcols(k.K, 400, k.xq);
    return true;
}
struct ExpOut { std::vector<A8g> act; std::vector<float> X, yd; std::vector<int> cnt; };
// how: 0 the mixed launches (T routed, TS shared), 1 the plain kernels (types equal), 2 plain kernels via exp_*_emu
template <int T, int TS>
static ExpOut exp_run(const ExpCase & k, int n, bool tier_t, bool plain, const std::vector<int> & sel, bool add_mode = false, bool no_comb = false) {
    ExpOut o;
    const int fbmax = (k.FS > k.F ? k.FS : k.F) / 32;
    A8g z{}; std::memset(&z, 0x5a, sizeof z);
    o.act.assign((size_t) kWinMax * (k.TOPK + 1) * fbmax, z);
    o.X = k.X0; o.cnt.assign(k.E / 32, 0); o.yd.assign((size_t) kWinMax * (k.TOPK + 1) * k.E, 0.0f);
    std::vector<float> ones((size_t) kWinMax * k.HC, 1.0f);
    ExpGuArgs a{};
    a.g = k.g.raw.data(); a.g_row_bytes = k.g.rb; a.g_exp_bytes = k.g.rb * k.F;
    a.u = k.u.raw.data(); a.u_row_bytes = k.u.rb; a.u_exp_bytes = k.u.rb * k.F;
    a.shg = k.sg.raw.data(); a.shu = k.su.raw.data(); a.sh_row_bytes = k.sg.rb; a.sh_sc_g = 0.5f; a.sh_sc_u = 0.7f;
    a.F = k.F; a.K = k.K; a.sc_g = k.scg.data(); a.sc_u = k.scu.data(); a.topk = k.TOPK; a.nmax = kWinMax; a.sel = sel.data();
    a.x = k.xa.data(); a.x_stride = k.K / 32; a.act = o.act.data(); a.n_dev = &n;
    a.Fs = k.FS == k.F ? 0 : k.FS; a.act_stride = k.FS == k.F ? 0 : fbmax;
    ExpDownArgs b{};
    b.d = k.d.raw.data(); b.row_bytes = k.d.rb; b.exp_bytes = k.d.rb * k.E; b.E = k.E; b.F = k.F;
    b.shd = k.sd.raw.data(); b.sh_row_bytes = k.sd.rb; b.sh_sc = 0.9f;
    b.sc = k.scd.data(); b.topk = k.TOPK; b.nmax = kWinMax; b.sel = sel.data(); b.wsel = k.wsel.data(); b.sg = k.sgv.data();
    b.act = o.act.data(); b.yd = o.yd.data(); b.cnt = o.cnt.data(); b.n_dev = &n;
    b.X = o.X.data(); b.X_stride = k.HC * k.E; b.inj = add_mode ? nullptr : (no_comb ? ones.data() : k.inj.data()); b.inj_stride = k.HC; b.HC = k.HC;
    b.Fs = a.Fs; b.act_stride = a.act_stride; b.no_combine = no_comb;
    if (plain) { exp_gate_up_emu(T, a, tier_t); exp_down_emu(T, b, tier_t); }
    else exp_mx_emu<T, TS>(a, b, tier_t);
    return o;
}
template <int T, int TS>
static void test_expmx(const std::map<std::string, fx::Fixture> & fix, const char * nr, const char * ns, int FS, bool tier_t) {
    if (!fix.count(nr) || !fix.count(ns)) return;
    ExpCase k;
    if (!exp_case(k, fix.at(nr), fix.at(ns), FS)) return;
    const int fbmax = (k.FS > k.F ? k.FS : k.F) / 32;
    const ExpOut o16 = exp_run<T, TS>(k, kWinMax, tier_t, false, k.sel);
    double err = 0, gu = 0;
    bool cnt_ok = std::all_of(o16.cnt.begin(), o16.cnt.end(), [](int v) { return v == 0; });
    for (int c = 0; c < kWinMax; ++c) {
        std::vector<double> out(k.E, 0.0), mag(k.E, 0.0);
        for (int j = 0; j <= k.TOPK; ++j) {
            const bool sh = j == k.TOPK;
            const int e = sh ? 0 : k.sel[(size_t) c * k.TOPK + j];
            const Mat & G = sh ? k.sg : k.g, & U = sh ? k.su : k.u, & D = sh ? k.sd : k.d;
            const int Fw = sh ? k.FS : k.F;
            const double sgs = sh ? 0.5 : k.scg[e], sus = sh ? 0.7 : k.scu[e], sds = sh ? 0.9 : k.scd[e];
            const int rg = sh ? 0 : e * k.F, rd = sh ? 0 : e * k.E;
            const A8g * ab = &o16.act[((size_t) c * (k.TOPK + 1) + j) * fbmax];
            for (int fi = 0; fi < Fw; ++fi) {
                double m1, m2;
                const double gv = G.dot(rg + fi, k.xq[c], m1) * sgs, uv = U.dot(rg + fi, k.xq[c], m2) * sus;
                const double a = gv / (1 + std::exp(-gv)) * uv;
                const A8g & blk = ab[fi / 32];
                const double got = (double) blk.q[fi % 32] * blk.d;
                const double bound = 0.5 * (blk.d > 0 ? blk.d : 1e-30) + 1e-5 * (std::fabs(m1 * sgs) + 1) * (std::fabs(m2 * sus) + 1);
                gu = std::max(gu, std::fabs(got - a) / bound);
            }
            const auto av = a8deq(ab, (size_t) Fw / 32);
            const double wj = sh ? 1 / (1 + std::exp(-(double) k.sgv[c])) : k.wsel[(size_t) c * k.TOPK + j];
            for (int r = 0; r < k.E; ++r) { double mm; const double y = D.dot(rd + r, av, mm) * sds; out[r] += wj * y; mag[r] += std::fabs(wj * mm * sds); }
        }
        for (int h = 0; h < k.HC; ++h)
            for (int r = 0; r < k.E; ++r) {
                const size_t i = (size_t) c * k.HC * k.E + (size_t) h * k.E + r;
                const double want = k.X0[i] + out[r] * k.inj[(size_t) c * k.HC + h];
                err = std::max(err, rel(o16.X[i], want, mag[r] * std::fabs(k.inj[(size_t) c * k.HC + h]) + std::fabs(want)));
            }
    }
    bool same = true;
    for (int n = 1; n < kWinMax && same; ++n) {
        if (g_quick && n % 5 != 1) continue;
        const ExpOut o = exp_run<T, TS>(k, n, tier_t, false, k.sel);
        if (!std::all_of(o.cnt.begin(), o.cnt.end(), [](int v) { return v == 0; })) cnt_ok = false;
        for (int c = 0; c < kWinMax; ++c) {
            const size_t xo = (size_t) c * k.HC * k.E, ao = (size_t) c * (k.TOPK + 1) * fbmax;
            if (!same_bits(&o.X[xo], c < n ? &o16.X[xo] : &k.X0[xo], (size_t) k.HC * k.E * 4)) same = false;
            if (c < n && !same_bits(&o.act[ao], &o16.act[ao], (size_t) (k.TOPK + 1) * fbmax * sizeof(A8g))) same = false;
        }
    }
    char nm[80], ex[80];
    std::snprintf(nm, sizeof nm, "expmx %s %s + shared %s F%d/%d", tier_t ? "T" : "P", nr, ns, k.F, FS);
    std::snprintf(ex, sizeof ex, "gate/up %.2f of half a step%s", gu, cnt_ok ? "" : " COUNTERS BAD");
    report(nm, err, 2e-5, same, ex, cnt_ok && gu <= 1.0);
}
// types equal, widths equal: the mixed launch == the plain kernels, bit for bit; plain add == inj of ones; picks < -1
template <int T>
static void test_expmx_same(const fx::Fixture & f, bool tier_t) {
    ExpCase k;
    if (!exp_case(k, f, f, 256)) return;
    bool ok = true;
    for (int n : {16, 5, 1}) {
        const ExpOut a = exp_run<T, T>(k, n, tier_t, false, k.sel), b = exp_run<T, T>(k, n, tier_t, true, k.sel);
        ok = ok && same_bits(a.X.data(), b.X.data(), a.X.size() * 4) && same_bits(a.act.data(), b.act.data(), a.act.size() * sizeof(A8g));
        // add mode (inj null) == inj of 1.0 (both with no_comb = false; the ones only via no_comb's path below)
        const ExpOut c = exp_run<T, T>(k, n, tier_t, true, k.sel, true);
        ExpCase k1 = k; k1.inj.assign(k.inj.size(), 1.0f);
        const ExpOut d = exp_run<T, T>(k1, n, tier_t, true, k.sel);
        ok = ok && same_bits(c.X.data(), d.X.data(), c.X.size() * 4);
        // no_combine: X untouched, counters untouched, yd as the combining run's
        const ExpOut e = exp_run<T, T>(k, n, tier_t, true, k.sel, false, true);
        ok = ok && same_bits(e.X.data(), k.X0.data(), e.X.size() * 4) && std::all_of(e.cnt.begin(), e.cnt.end(), [](int v) { return v == 0; });
        ok = ok && same_bits(e.yd.data(), b.yd.data(), (size_t) n * (k.TOPK + 1) * k.E * 4);
        // picks marked -2 (run elsewhere): their yd rows untouched, every other pair's yd as before
        std::vector<int> sel2 = k.sel;
        sel2[1] = -2; sel2[k.TOPK + 2] = -2;
        const ExpOut s = exp_run<T, T>(k, n, tier_t, true, sel2, false, true);
        for (int c = 0; c < n; ++c)
            for (int j = 0; j <= k.TOPK; ++j) {
                const size_t at = ((size_t) c * (k.TOPK + 1) + j) * k.E;
                const bool skipped = j < k.TOPK && sel2[(size_t) c * k.TOPK + j] == -2;
                if (skipped) ok = ok && std::all_of(&s.yd[at], &s.yd[at + k.E], [](float v) { return v == 0.0f; });
                else ok = ok && same_bits(&s.yd[at], &b.yd[at], (size_t) k.E * 4);
            }
    }
    char nm[80];
    std::snprintf(nm, sizeof nm, "expmx %s %s == plain; add; skip; nocomb", tier_t ? "T" : "P", f.name.c_str());
    report(nm, 0, 0, true, "", ok);
}

// ---- DeltaNet: commit of all layers in one launch; Qwen3-Next's ssm_ba layout ----
struct GdnLayer { int HK, HV, KC; std::vector<float> st, cs, cv, ba, raw, dt, A; int CDW, CD; };
static GdnLayer gdn_layer(int HK, int HV, int KC, unsigned seed) {
    GdnLayer L; L.HK = HK; L.HV = HV; L.KC = KC;
    const int S = kGdnS;
    L.CD = 2 * HK * S + HV * S; L.CDW = L.CD;
    L.st = randv((size_t) HV * S * S, seed, 0.05f); L.cs = randv((size_t) L.CD * (KC - 1), seed + 1);
    L.cv = randv((size_t) kWinMax * L.CDW, seed + 2); L.ba = randv((size_t) kWinMax * 2 * HV, seed + 3); L.raw = randv((size_t) kWinMax * L.CD, seed + 4);
    L.dt = randv(HV, seed + 5, 0.5f); L.A.resize(HV);
    const auto al = randv(HV, seed + 6, 0.5f);
    for (int i = 0; i < HV; ++i) L.A[i] = -std::exp(al[i]);
    return L;
}
static GdnArgs gdn_commit_args(GdnLayer & L, float * st, const int * acc, int grouped) {
    GdnArgs p{};
    p.state = st; p.cv = L.cv.data(); p.cv_stride = L.CDW; p.ba = L.ba.data(); p.ba_stride = 2 * L.HV; p.dt = L.dt.data(); p.A = L.A.data();
    p.Hk = L.HK; p.Hv = L.HV; p.grouped = grouped; p.eps = 1e-6f; p.n_dev = acc;
    return p;
}
static void test_commit_all() {
    std::vector<GdnLayer> Ls = {gdn_layer(2, 4, 4, 100), gdn_layer(1, 2, 3, 200), gdn_layer(2, 6, 4, 300)};
    bool ok = true;
    for (int acc : {0, 1, 3, 7, 16}) {
        std::vector<std::vector<float>> s1, c1, s2, c2;
        for (auto & L : Ls) { s1.push_back(L.st); c1.push_back(L.cs); s2.push_back(L.st); c2.push_back(L.cs); }
        // per layer
        for (size_t i = 0; i < Ls.size(); ++i) {
            GdnLayer & L = Ls[i];
            const GdnArgs p = gdn_commit_args(L, s1[i].data(), &acc, (int) i & 1);
            tlm_emu::launch(tlm_emu::dim(L.HV, 4), tlm_emu::dim(128), 0, [&] { k_gdn<false, true>(p); });
            tlm_emu::launch(tlm_emu::dim((L.CD + 255) / 256), tlm_emu::dim(256), 0, [&] { k_gdn_conv_commit(c1[i].data(), L.raw.data(), L.CD, L.CD, L.KC, &acc); });
        }
        // one launch
        std::vector<GdnCommitLayer> tab(Ls.size());
        int hvmax = 0;
        for (size_t i = 0; i < Ls.size(); ++i) {
            GdnLayer & L = Ls[i];
            tab[i].g = gdn_commit_args(L, s2[i].data(), &acc, (int) i & 1);
            tab[i].conv_state = c2[i].data(); tab[i].raw = L.raw.data(); tab[i].raw_stride = L.CD; tab[i].cd = L.CD; tab[i].kc = L.KC; tab[i].acc_dev = &acc;
            hvmax = std::max(hvmax, L.HV);
        }
        tlm_emu::launch(tlm_emu::dim(hvmax, 5, (unsigned) Ls.size()), tlm_emu::dim(128), 0, [&] { k_gdn_commit_all(tab.data()); });
        for (size_t i = 0; i < Ls.size(); ++i)
            ok = ok && same_bits(s1[i].data(), s2[i].data(), s1[i].size() * 4) && same_bits(c1[i].data(), c2[i].data(), c1[i].size() * 4);
        if (acc > 0) ok = ok && !same_bits(s1[0].data(), Ls[0].st.data(), s1[0].size() * 4);
    }
    report("gdn commit all layers == per layer", 0, 0, true, "3 layers, kept 0/1/3/7/16", ok);
}
static void test_ba_khead() {
    const int S = kGdnS, HK = 2, HV = 8, R = HV / HK, CDW = 2 * HK * S + HV * S;
    const auto cv = randv((size_t) kWinMax * CDW, 91), ba = randv((size_t) kWinMax * 2 * HV, 92), z = randv((size_t) kWinMax * HV * S, 93);
    const auto dt = randv(HV, 94, 0.5f), al = randv(HV, 95, 0.5f), st0 = randv((size_t) HV * S * S, 96, 0.05f);
    std::vector<float> A(HV), nw(S, 1.05f);
    for (int i = 0; i < HV; ++i) A[i] = -std::exp(al[i]);
    // the same numbers in Qwen3-Next's order: key head h: [betas of its R value heads | their alphas]
    std::vector<float> bak(ba.size());
    for (int c = 0; c < kWinMax; ++c)
        for (int iv = 0; iv < HV; ++iv) {
            const int h = iv / R, j = iv % R;
            bak[(size_t) c * 2 * HV + h * 2 * R + j] = ba[(size_t) c * 2 * HV + iv];
            bak[(size_t) c * 2 * HV + h * 2 * R + R + j] = ba[(size_t) c * 2 * HV + HV + iv];
        }
    bool ok = true;
    for (int n : {16, 3}) {
        std::vector<std::vector<float>> st(2, st0), o(2, std::vector<float>((size_t) kWinMax * HV * S));
        std::vector<std::vector<A8g>> oq(2, std::vector<A8g>((size_t) kWinMax * HV * S / 32));
        std::vector<int> cnt(HV, 0);
        for (int v = 0; v < 2; ++v) {
            GdnArgs p{st[v].data(), cv.data(), CDW, v ? bak.data() : ba.data(), 2 * HV, dt.data(), A.data(), o[v].data(), HV * S, z.data(), HV * S,
                      nw.data(), oq[v].data(), HV * S / 32, cnt.data(), 0, HK, HV, 1, 1e-6f, &n};
            p.ba_khead = v;
            tlm_emu::launch(tlm_emu::dim(HV, 4), tlm_emu::dim(128), 0, [&] { k_gdn<true, true>(p); });
        }
        ok = ok && same_bits(st[0].data(), st[1].data(), st0.size() * 4) && same_bits(o[0].data(), o[1].data(), o[0].size() * 4)
                && same_bits(oq[0].data(), oq[1].data(), oq[0].size() * sizeof(A8g));
    }
    report("gdn ssm_ba per key head == split", 0, 0, true, "", ok);
}

// ---- PLE ----
static void test_ple() {
    const int E = 256, HC = 2, K = 4, DIL = 3, SL = (K - 1) * DIL, C = HC * E;
    const float eps = 1e-6f;
    const auto key = randv((size_t) kWinMax * C, 81), val = randv((size_t) kWinMax * E, 82), X0 = randv((size_t) kWinMax * C, 83);
    auto mk = [](int n, unsigned s) { auto v = randv(n, s, 0.2f); for (float & x : v) x += 1.0f; return v; };
    const auto nk = mk(C, 84), nq = mk(C, 85), nc = mk(C, 86), conv = randv((size_t) C * K, 87, 0.5f), st0 = randv((size_t) SL * C, 88);
    struct Out { std::vector<float> X, st, g; };
    // tokens [c0, c0 + n) of the inputs as one window
    auto run = [&](int c0, int n, int undo, const std::vector<float> & X_in, const std::vector<float> & st_in) {
        Out o; o.X = X_in; o.st = st_in; o.g.assign((size_t) kWinMax * C, -7.0f);
        PleArgs p{};
        p.X = o.X.data() + (size_t) c0 * C; p.key = key.data() + (size_t) c0 * C; p.val = val.data() + (size_t) c0 * E;
        p.nk = nk.data(); p.nq = nq.data(); p.nc = nc.data(); p.conv = conv.data(); p.state = o.st.data(); p.g = o.g.data();
        p.E = E; p.HC = HC; p.K = K; p.DIL = DIL; p.eps = eps; p.n_dev = &n; p.undo_dev = &undo;
        tlm_emu::launch(tlm_emu::dim(HC), tlm_emu::dim(1024), 0, [&] { k_ple(p); });
        return o;
    };
    const Out o16 = run(0, kWinMax, 0, X0, st0);
    // double reference
    double err = 0;
    std::vector<double> hist(st0.begin(), st0.end());          // [SL][C]
    std::vector<std::vector<double>> seq(C);
    for (int ch = 0; ch < C; ++ch) for (int r = 0; r < SL; ++r) seq[ch].push_back(hist[(size_t) r * C + ch]);
    for (int c = 0; c < kWinMax; ++c)
        for (int k = 0; k < HC; ++k) {
            const size_t off = (size_t) c * C + (size_t) k * E;
            double sk = 0, sq = 0;
            for (int e = 0; e < E; ++e) { sk += (double) key[off + e] * key[off + e]; sq += (double) X0[off + e] * X0[off + e]; }
            const double rk = 1 / std::sqrt(sk / E + eps), rq = 1 / std::sqrt(sq / E + eps);
            double dot = 0;
            for (int e = 0; e < E; ++e) dot += key[off + e] * rk * nk[k * E + e] * X0[off + e] * rq * nq[k * E + e];
            dot /= std::sqrt((double) E);
            const double gt = 1 / (1 + std::exp(-(dot < 0 ? -std::sqrt(std::max(std::fabs(dot), 1e-6)) : std::sqrt(std::max(std::fabs(dot), 1e-6)))));
            double sg = 0;
            for (int e = 0; e < E; ++e) { const double gv = val[(size_t) c * E + e] * gt; sg += gv * gv; }
            const double rg = 1 / std::sqrt(sg / E + eps);
            for (int e = 0; e < E; ++e) {
                const int ch = k * E + e;
                const double gv = val[(size_t) c * E + e] * gt, gvn = gv * rg * nc[ch];
                seq[ch].push_back(gvn);
                double acc = 0, am = 0;
                for (int t = 0; t < K; ++t) { const double v = seq[ch][(size_t) c + t * DIL] * conv[(size_t) ch * K + t]; acc += v; am += std::fabs(v); }
                const double want = X0[off + e] + gv + acc / (1 + std::exp(-acc));
                err = std::max(err, rel(o16.X[off + e], want, std::fabs(X0[off + e]) + std::fabs(gv) + am + 1e-3));
            }
        }
    for (int ch = 0; ch < C; ++ch)
        for (int r = 0; r < SL; ++r) err = std::max(err, rel(o16.st[(size_t) r * C + ch], seq[ch][(size_t) kWinMax + r], std::fabs(seq[ch][(size_t) kWinMax + r]) + 1e-3));
    // a window == its tokens one at a time (X and state); undo + commit(keep) == a plain window of keep tokens
    bool same = true;
    {
        Out a{X0, st0, {}};
        for (int c = 0; c < kWinMax; ++c) { const Out b = run(c, 1, 0, a.X, a.st); a.X = b.X; a.st = b.st; }
        same = same_bits(a.X.data(), o16.X.data(), a.X.size() * 4) && same_bits(a.st.data(), o16.st.data(), a.st.size() * 4);
    }
    bool commit_ok = true;
    for (int keep : {0, 1, 5, 16}) {
        const Out u = run(0, kWinMax, 1, X0, st0);
        commit_ok = commit_ok && same_bits(u.st.data(), st0.data(), st0.size() * 4) && same_bits(u.X.data(), o16.X.data(), u.X.size() * 4);
        std::vector<float> st = u.st;
        tlm_emu::launch(tlm_emu::dim((C + 255) / 256), tlm_emu::dim(256), 0, [&] { k_ple_commit(st.data(), u.g.data(), C, SL, &keep); });
        const std::vector<float> want = keep ? run(0, keep, 0, X0, st0).st : st0;
        commit_ok = commit_ok && same_bits(st.data(), want.data(), st.size() * 4);
    }
    report("ple (n-gram block) + commit", err, 2e-5, same, commit_ok ? "undo+commit == plain" : "COMMIT DIFF", commit_ok);
}


// ---- tensor-core attention (f16 tiles) ----
template <int HD, int KV>
static void test_attn_t(int G, int p0, int N) {
    const int NKV = 2, NH = NKV * G, cells = p0 + N;
    const int64_t hb = kv_row_bytes(KV, HD), cell = hb * NKV;
    std::vector<uint8_t> kc((size_t) cells * cell), vc((size_t) cells * cell);
    const auto kr = randv((size_t) cells * NKV * HD, 71), vr = randv((size_t) cells * NKV * HD, 72);
    for (int c = 0; c < cells; ++c)
        for (int g = 0; g < NKV; ++g)
            for (int b = 0; b < HD / 32; ++b)
                for (int which = 0; which < 2; ++which) {
                    const float * src = &(which ? vr : kr)[((size_t) c * NKV + g) * HD + 32 * b];
                    uint8_t * row = &(which ? vc : kc)[(size_t) c * cell + g * hb];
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
    const auto q = randv((size_t) N * NH * HD, 74, 0.3f), qg = randv((size_t) N * NH * 2 * HD, 75);
    std::vector<int> pos(N);
    for (int c = 0; c < N; ++c) pos[c] = p0 + c;
    const float scale = 1.0f / std::sqrt((float) HD);
    struct Out { std::vector<float> o; std::vector<A8g> oq; };
    auto run = [&](bool tier_t, int c0, int n) {
        Out r; r.o.assign((size_t) N * NH * HD, -7.0f);
        A8g z{}; std::memset(&z, 0x5a, sizeof z);
        r.oq.assign((size_t) N * NH * HD / 32, z);
        PfAttArgs a{q.data() + (size_t) c0 * NH * HD, NH * HD, kc.data(), vc.data(), cell, cell, qg.data() + (size_t) c0 * NH * 2 * HD, NH * 2 * HD,
                    r.o.data() + (size_t) c0 * NH * HD, NH * HD, r.oq.data() + (size_t) c0 * NH * HD / 32, NH * HD / 32, NH, NKV, n, scale, pos.data() + c0};
        if (tier_t) {
            const int rows = AttT<HD>::ROWS;
            tlm_emu::launch(tlm_emu::dim((n * G + rows - 1) / rows, NKV), tlm_emu::dim(32 * AttT<HD>::NW), 0, [&] { k_attn_t<HD, KV>(a); });
        } else {
            const int qt = kPfAttRows / G;
            tlm_emu::launch(tlm_emu::dim((n + qt - 1) / qt, NKV), tlm_emu::dim(256), pf_attn_smem(HD), [&] { k_pf_attn<HD, KV>(a); });
        }
        return r;
    };
    const Out ot = run(true, 0, N), op = run(false, 0, N);
    double et = 0, ep = 0;
    for (int c = 0; c < N; ++c)
        for (int h = 0; h < NH; ++h) {
            const int g = h / G;
            std::vector<double> s(pos[c] + 1);
            double mx = -1e300;
            for (int t = 0; t <= pos[c]; ++t) {
                double d = 0;
                for (int i = 0; i < HD; ++i) d += (double) q[((size_t) c * NH + h) * HD + i] * kv_get(KV, &kc[(size_t) t * cell + g * hb], i);
                s[t] = d * scale; mx = std::max(mx, s[t]);
            }
            double l = 0;
            for (double & x : s) { x = std::exp(x - mx); l += x; }
            for (int i = 0; i < HD; ++i) {
                double o = 0, om = 0;
                for (int t = 0; t <= pos[c]; ++t) { const double v = kv_get(KV, &vc[(size_t) t * cell + g * hb], i); o += s[t] * v; om += s[t] * std::fabs(v); }
                const double gt = 1 / (1 + std::exp(-(double) qg[(size_t) c * NH * 2 * HD + (size_t) h * 2 * HD + HD + i]));
                const double want = o / l * gt, mag = om / l * gt + 1e-3;
                const size_t at = ((size_t) c * NH + h) * HD + i;
                et = std::max(et, rel(ot.o[at], want, mag));
                ep = std::max(ep, rel(op.o[at], want, mag));
            }
        }
    // the same tokens launched in other groupings: bit-identical (rows never depend on their neighbours)
    bool same = true;
    for (int split : {1, 3, 5}) {
        if (split >= N) continue;
        Out a = run(true, 0, split);
        const Out b = run(true, split, N - split);
        for (size_t i = (size_t) split * NH * HD; i < a.o.size(); ++i) a.o[i] = b.o[i];
        for (size_t i = (size_t) split * NH * HD / 32; i < a.oq.size(); ++i) a.oq[i] = b.oq[i];
        same = same && same_bits(a.o.data(), ot.o.data(), a.o.size() * 4) && same_bits(a.oq.data(), ot.oq.data(), a.oq.size() * sizeof(A8g));
    }
    bool q_ok = true;                                       // 8-bit blocks = the float outputs' a8 rounding
    for (size_t b = 0; b < ot.oq.size(); ++b) { A8g w; a8_quant(&ot.o[32 * b], &w); q_ok = q_ok && same_bits(&w, &ot.oq[b], sizeof w); }
    char nm[80], ex[64];
    std::snprintf(nm, sizeof nm, "attn T f16 hd%d %s G%d p0=%d N=%d", HD, KV == KV_F16 ? "f16" : "q8_0", G, p0, N);
    std::snprintf(ex, sizeof ex, "(P tier %.1e)%s", ep, q_ok ? "" : " A8 DIFF");
    report(nm, et, 4e-3, same, ex, q_ok);
}

// ---- M-RoPE ----
static void test_mrope(int inter) {
    constexpr int HD = 128;
    const int NH = 4, NKV = 2, NROT = 64, cells = 64;
    const float base = 1000000.0f, eps = 1e-6f;
    const int64_t hb = kv_row_bytes(KV_F16, HD), cell = hb * NKV;
    const auto qg = randv((size_t) kWinMax * NH * HD, 74), kk = randv((size_t) kWinMax * NKV * HD, 75), vv = randv((size_t) kWinMax * NKV * HD, 76);
    std::vector<int> pos(kWinMax), mp(4 * kWinMax), mq(4 * kWinMax);
    for (int c = 0; c < kWinMax; ++c) {
        pos[c] = 20 + c;
        for (int j = 0; j < 4; ++j) mp[j * kWinMax + c] = pos[c];                  // all equal: plain NeoX
        mq[0 * kWinMax + c] = 20; mq[1 * kWinMax + c] = 20 + c / 4; mq[2 * kWinMax + c] = 20 + c % 4; mq[3 * kWinMax + c] = 7;
    }
    const int sec[4] = {inter ? 11 : 16, inter ? 11 : 8, inter ? 10 : 8, 0};       // 32 pairs
    auto run = [&](const int * mpos, std::vector<float> & qb, std::vector<uint8_t> & kc) {
        qb.assign((size_t) kWinMax * NH * HD, -7.0f); kc.assign((size_t) cells * cell, 0);
        std::vector<uint8_t> vc((size_t) cells * cell, 0);
        AttnPrepArgs a{};
        a.qg = qg.data(); a.qg_stride = NH * HD; a.gated = 0; a.kk = kk.data(); a.kk_stride = NKV * HD; a.vv = vv.data(); a.vv_stride = NKV * HD;
        a.k_cache = kc.data(); a.v_cache = vc.data(); a.k_cell = cell; a.v_cell = cell; a.kv_type = KV_F16;
        a.qbuf = qb.data(); a.qbuf_stride = NH * HD; a.n_head = NH; a.n_kv = NKV; a.hd = HD; a.n_rot = NROT;
        a.base = base; a.fscale = 1.0f; a.mscale = 1.0f; a.eps = eps; a.pos = pos.data(); int n = kWinMax; a.n_dev = &n;
        a.mpos = mpos; a.mpos_stride = kWinMax; for (int j = 0; j < 4; ++j) a.msec[j] = sec[j]; a.mrope_inter = inter;
        tlm_emu::launch(tlm_emu::dim(NH + NKV, kWinMax), tlm_emu::dim(HD), 0, [&] { k_attn_prep(a); });
    };
    std::vector<float> q0, q1, q2; std::vector<uint8_t> k0, k1, k2;
    run(nullptr, q0, k0); run(mp.data(), q1, k1); run(mq.data(), q2, k2);
    const bool eq = same_bits(q0.data(), q1.data(), q0.size() * 4) && same_bits(k0.data(), k1.data(), k0.size());
    double err = 0;
    for (int c = 0; c < kWinMax; ++c)
        for (int h = 0; h < NH; ++h) {
            const float * x = &qg[(size_t) c * NH * HD + (size_t) h * HD];
            double ss = 0;
            for (int t = 0; t < HD; ++t) ss += (double) x[t] * x[t];
            const double r = 1 / std::sqrt(ss / HD + eps);
            for (int t = 0; t < HD; ++t) {
                double want;
                if (t >= NROT) want = x[t] * r;
                else {
                    const int half = NROT / 2, i = t % half;
                    int j;
                    if (inter) j = (i % 3 == 1 && i < 3 * sec[1]) ? 1 : (i % 3 == 2 && i < 3 * sec[2]) ? 2 : (i % 3 == 0 && i < 3 * sec[0]) ? 0 : 3;
                    else j = i < sec[0] ? 0 : i < sec[0] + sec[1] ? 1 : i < sec[0] + sec[1] + sec[2] ? 2 : 3;
                    const double th = mq[j * kWinMax + c] * std::pow((double) base, -2.0 * i / NROT);
                    want = t < half ? (x[t] * std::cos(th) - x[t + half] * std::sin(th)) * r : (x[t - half] * std::sin(th) + x[t] * std::cos(th)) * r;
                }
                err = std::max(err, rel(q2[(size_t) c * NH * HD + h * HD + t], want, 1.0 + std::fabs(x[t] * r)));
            }
        }
    char nm[64];
    std::snprintf(nm, sizeof nm, "mrope %s (equal parts == neox)", inter ? "interleaved" : "contiguous");
    report(nm, err, 2e-5, true, "", eq);
}

int main(int argc, char ** argv) {
    const std::string dir = argc > 1 ? argv[1] : "fixtures";
    for (int i = 2; i < argc; ++i) if (!std::strcmp(argv[i], "--quick")) g_quick = true;
    std::map<std::string, fx::Fixture> fix;
    for (const auto & nm : fx::manifest(dir)) { fx::Fixture f; if (fx::load(dir, nm, f)) fix[nm] = f; }
    if (fix.empty()) { std::printf("no fixtures in %s\n", dir.c_str()); return 2; }
    std::printf("%-40s %10s %13s %6s\n", "kernel", "max err", "", "width");
    test_step();
    for (const char * nm : {"F32", "F16", "BF16", "Q8_0", "Q4_K", "Q6_K", "NVFP4", "IQ2_XS", "Q4_0"}) if (fix.count(nm)) test_embed(fix[nm]);
    test_a8_cols();
    for (auto & kv : fix) {
        const bool main_t = kv.first == "Q8_0" || kv.first == "NVFP4" || kv.first == "Q4_K" || kv.first == "BF16" || kv.first == "IQ2_XS";
        if (g_quick && !main_t) continue;
        test_ffn(kv.second, false, FFN_SWIGLU, FFN_MUL_NONE);
        if (!is_float_rt(kv.second.type)) test_ffn(kv.second, true, FFN_SWIGLU, FFN_MUL_NONE);
    }
    for (const char * nm : {"Q8_0", "BF16"}) if (fix.count(nm)) { test_ffn(fix[nm], false, FFN_GEGLU, FFN_MUL_NONE); test_ffn(fix[nm], false, FFN_SWIGLU, FFN_MUL_SIG); }
    if (fix.count("Q8_0")) { test_ffn(fix["Q8_0"], true, FFN_GEGLU, FFN_MUL_RAW); test_ffn(fix["Q8_0"], true, FFN_SWIGLU, FFN_MUL_SIG); }
    for (bool tt : {false, true}) {
        test_expmx<T_NVFP4, T_Q8_0>(fix, "NVFP4", "Q8_0", 256, tt);       // NVFP4 file: shared Q8_0
        test_expmx<T_NVFP4, T_Q8_0>(fix, "NVFP4", "Q8_0", 512, tt);       // ... and twice as wide
        test_expmx<T_Q4_K, T_Q8_0>(fix, "Q4_K", "Q8_0", 256, tt);         // UD files: routed Q4_K, shared Q8_0
        test_expmx<T_IQ2_XS, T_Q6_K>(fix, "IQ2_XS", "Q6_K", 512, tt);     // code books on the routed side
        test_expmx<T_Q4_K, T_Q8_0>(fix, "Q4_K", "Q8_0", 128, tt);         // a narrower shared expert
        if (fix.count("Q8_0")) test_expmx_same<T_Q8_0>(fix["Q8_0"], tt);
        if (fix.count("NVFP4")) test_expmx_same<T_NVFP4>(fix["NVFP4"], tt);
    }
    test_expmx<T_Q4_K, T_BF16>(fix, "Q4_K", "BF16", 256, false);          // float shared expert (P only: T reads blocks)
    test_commit_all();
    test_ba_khead();
    test_ple();
    test_attn_t<128, KV_F16>(4, 5, 16);
    test_attn_t<256, KV_F16>(8, 40, 16);
    test_attn_t<128, KV_Q8_0>(2, 0, 21);
    if (!g_quick) test_attn_t<256, KV_Q8_0>(16, 17, 9);
    test_mrope(1);
    test_mrope(0);
    std::printf("\n%d checks pass, %d fail\n%s\n", g_pass, g_fail, g_fail ? "PARITY FAIL" : "PARITY PASS");
    return g_fail ? 1 : 0;
}
