// Host-emulated parity of the prompt (prefill) kernels, compartment 5: every kernel runs as written, one fiber a GPU
// thread (kemu.h), on the CPU.
//
//     gemm_emu [--quick]
//
//   gemm      every weight format quant.h has (25 block formats + F32 / F16 / BF16 / F8_E4M3), several column counts and
//             tile widths, tier T (int8 tiles) and tier P (dp4a) against a double reference of the format definition
//             (quant.h deq) times the 8-bit activations; T and P must be bit-identical, and so must every tile width
//   moe       routing plan (order, inverse, tiles), grouped gate/up + SwiGLU + grouped down + shared expert + combine in pick
//             order, against a double reference; bit-identical across tile widths and tiers
//   attn      prompt attention (prep + flash kernel) against the decode kernels (attn.cuh) reading the same tokens in
//             windows of 16: identical cache bytes, outputs within float rounding; also a prompt read in two pieces
//   gdn       chunked DeltaNet (conv, prep, scan, gated norm) against the decode kernel (gdn.cuh) token window by token
//             window from the same memory: outputs, 8-bit outputs and the final memory within tolerance; conv state exact
// Weights are random blocks (bytes at random, kept when every number decodes finite and below 1e4), so every code path
// of every format is exercised; the reference is quant.h's deq, the format's definition.
#define TLM_HOST_EMU 1
#include "../gemm.cuh"
#include "../prefill_moe.cuh"
#include "../prefill_attn.cuh"
#include "../prefill_gdn.cuh"

#include <cstdio>
#include <random>
#include <vector>

using namespace tlm;

static int g_fail = 0, g_pass = 0;
static bool g_quick = false;

static void report(const char * name, double err, double tol, bool ok_other, const char * extra = "") {
    const bool ok = err <= tol && ok_other;
    std::printf("%-44s %10.2e (tol %.0e) %s %s\n", name, err, tol, extra, ok ? "pass" : "FAIL");
    if (ok) ++g_pass; else ++g_fail;
    std::fflush(stdout);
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
static double a8x(const A8g & a, int i) { return (double) a.q[i] * a.d; }

// ---- random weights of any format: rows x k, bytes and reference floats ----
struct Mat {
    int type = 0, rows = 0, k = 0;
    int64_t rb = 0;
    std::vector<uint8_t> raw;
    std::vector<double> ref;
};
static Mat make_mat(int type, int rows, int k, unsigned seed) {
    Mat m;
    m.type = type; m.rows = rows; m.k = k;
    std::mt19937 r(seed);
    const TypeInfo ti = qtype_info(type);
    m.ref.resize((size_t) rows * k);
    if (is_float_type(type) || type == T_F8_E4M3) {
        const int es = type == T_F32 ? 4 : type == T_F8_E4M3 ? 1 : 2;
        m.rb = (int64_t) k * es;
        m.raw.resize((size_t) rows * m.rb);
        std::normal_distribution<float> nd(0.0f, 0.5f);
        for (size_t i = 0; i < (size_t) rows * k; ++i) {
            uint8_t * p = m.raw.data() + i * es;
            if (type == T_F32) { const float f = nd(r); std::memcpy(p, &f, 4); }
            else if (type == T_F16) { const uint16_t h = f2h_bits(nd(r)); std::memcpy(p, &h, 2); }
            else if (type == T_BF16) { const float f = nd(r); uint32_t b; std::memcpy(&b, &f, 4); const uint16_t h = (uint16_t) (b >> 16); std::memcpy(p, &h, 2); }
            else { uint8_t b = (uint8_t) (r() & 0xff); if ((b & 0x7f) == 0x7f) b ^= 1; *p = b; }
            m.ref[i] = (double) deq(type, m.raw.data() + (i / k) * m.rb, (int) (i % k));
        }
        return m;
    }
    const int nb = k / ti.blk;
    m.rb = (int64_t) nb * ti.bytes;
    m.raw.resize((size_t) rows * m.rb);
    for (int row = 0; row < rows; ++row)
        for (int b = 0; b < nb; ++b) {
            uint8_t * blk = m.raw.data() + row * m.rb + (int64_t) b * ti.bytes;
            for (int tries = 0;; ++tries) {
                for (int i = 0; i < ti.bytes; ++i) blk[i] = (uint8_t) (r() & 0xff);
                bool ok = true;
                for (int i = 0; i < ti.blk && ok; ++i) { const float v = deq(type, blk, i); ok = std::isfinite(v) && std::fabs(v) < 1e4f; }
                if (ok) break;
                if (tries > 10000) { std::fprintf(stderr, "no finite block for %s\n", ti.name); std::exit(2); }
            }
            for (int i = 0; i < ti.blk; ++i) m.ref[(size_t) row * k + b * ti.blk + i] = (double) deq(type, blk, i);
        }
    return m;
}

template <int T, int BN, bool MMA>
static void run_gemm(const GemmArgs & p, int nct) {
    tlm_emu::launch(tlm_emu::dim(nct, (p.M + kGemmBM - 1) / kGemmBM), tlm_emu::dim(IsFloat<T>::v ? kGemmThreads : gemm_threads(BN)), gemm_smem_bytes(T), [&] {
        if constexpr (IsFloat<T>::v) k_gemm_f<T, BN>(p); else k_gemm<T, BN, MMA>(p);
    });
}

// one format: rows M, K, columns N; tile widths: 64 always (T and P), 32 and 128 when `widths`
template <int T>
static void test_gemm(int M, int K, int N, bool widths) {
    const Mat w = make_mat(T, M, K, 1000u + T);
    const std::vector<float> xf = randv((size_t) N * K, 77u + T);
    const std::vector<A8g> x = a8v(xf);
    const float scale = T == T_NVFP4 ? 0.75f : 1.0f;
    double err = 0.0;
    std::vector<double> ref((size_t) N * M), mag((size_t) N * M);
    for (int c = 0; c < N; ++c)
        for (int r = 0; r < M; ++r) {
            double s = 0, a = 0;
            for (int k = 0; k < K; ++k) { const double t = w.ref[(size_t) r * K + k] * a8x(x[(size_t) c * (K / 32) + k / 32], k % 32); s += t; a += std::fabs(t); }
            ref[(size_t) c * M + r] = s * scale; mag[(size_t) c * M + r] = a * scale + 1e-30;
        }
    auto run = [&](auto kern_tag, int bn) {
        std::vector<float> y((size_t) N * M, -7.0f);
        GemmArgs p{};
        p.w = w.raw.data(); p.row_bytes = w.rb; p.exp_bytes = 0; p.M = M; p.K = K;
        p.x = x.data(); p.x_stride = K / 32; p.y = y.data(); p.y_stride = M; p.scale = scale; p.N = N;
        kern_tag(p, (N + bn - 1) / bn);
        return y;
    };
    const auto yT = run([](const GemmArgs & p, int n) { run_gemm<T, 64, true>(p, n); }, 64);
    const auto yP = run([](const GemmArgs & p, int n) { run_gemm<T, 64, false>(p, n); }, 64);
    bool same = std::memcmp(yT.data(), yP.data(), yT.size() * 4) == 0;
    if (widths) {
        const auto y32 = run([](const GemmArgs & p, int n) { run_gemm<T, 32, true>(p, n); }, 32);
        const auto y128 = run([](const GemmArgs & p, int n) { run_gemm<T, 128, true>(p, n); }, 128);
        same = same && std::memcmp(yT.data(), y32.data(), yT.size() * 4) == 0 && std::memcmp(yT.data(), y128.data(), yT.size() * 4) == 0;
    }
    for (size_t i = 0; i < yT.size(); ++i) err = std::max(err, std::fabs((double) yT[i] - ref[i]) / mag[i]);
    char nm[96];
    std::snprintf(nm, sizeof nm, "gemm %-8s M %d K %d N %d", qtype_info(T).name, M, K, N);
    report(nm, err, 2e-6, same, same ? (IsFloat<T>::v ? "P (float)  " : widths ? "T=P, widths" : "T=P        ") : "BITS DIFFER");
}

// ---- grouped experts ----
template <int T>
static void test_moe(int n, int E, int topk, int H, int F) {
    const Mat gu = make_mat(T, E * 2 * F, H, 300u + T), dn = make_mat(T, E * H, F, 400u + T);
    const Mat sgu = make_mat(T, 2 * F, H, 500u + T), sdn = make_mat(T, H, F, 600u + T);
    std::vector<float> esc(E);
    for (int e = 0; e < E; ++e) esc[e] = 0.5f + 0.05f * e;
    const std::vector<A8g> x = a8v(randv((size_t) n * H, 801));
    const std::vector<float> sg = randv(n, 802);
    // picks: distinct experts a token, skewed (expert 0 popular, some experts unused)
    std::mt19937 rng(803);
    std::vector<int> sel((size_t) n * topk);
    std::vector<float> wsel((size_t) n * topk);
    for (int c = 0; c < n; ++c)
        for (int j = 0; j < topk; ++j) {
            int e;
            for (;;) {
                e = (rng() % 3 == 0) ? 0 : (int) (rng() % (unsigned) (E - 2));
                bool dup = false;
                for (int i = 0; i < j; ++i) dup |= sel[(size_t) c * topk + i] == e;
                if (!dup) break;
            }
            sel[(size_t) c * topk + j] = e;
            wsel[(size_t) c * topk + j] = 0.1f + 0.2f * (float) ((rng() % 100) / 100.0);
        }
    const int P = n * topk;
    auto pipeline = [&](auto tag, int bn, std::vector<int> * plan_out) {
        constexpr bool MMA = decltype(tag)::value;
        const int maxt = moe_max_tiles(n, topk, E, bn);
        std::vector<int> cnt(E), pos_tok(P), inv(P), te(maxt, -1), tp(maxt, -1), tn(maxt, -1), ntl(1);
        MoePlan pl{cnt.data(), pos_tok.data(), inv.data(), te.data(), tp.data(), tn.data(), ntl.data()};
        tlm_emu::launch(tlm_emu::dim(E), tlm_emu::dim(256), 0, [&] { k_moe_count(sel.data(), P, cnt.data()); });
        if (bn == 32) tlm_emu::launch(tlm_emu::dim(E), tlm_emu::dim(256), 0, [&] { k_moe_fill<32>(sel.data(), P, topk, E, pl); });
        else tlm_emu::launch(tlm_emu::dim(E), tlm_emu::dim(256), 0, [&] { k_moe_fill<64>(sel.data(), P, topk, E, pl); });
        if (plan_out) {
            *plan_out = pos_tok;
            plan_out->insert(plan_out->end(), inv.begin(), inv.end());
            plan_out->push_back(ntl[0]);
            for (int t = 0; t < ntl[0]; ++t) { plan_out->push_back(te[t]); plan_out->push_back(tp[t]); plan_out->push_back(tn[t]); }
        }
        std::vector<float> ygu((size_t) P * 2 * F, -7.0f), yd((size_t) P * H, -7.0f), ysh((size_t) n * 2 * F), ydsh((size_t) n * H), out((size_t) n * H);
        std::vector<A8g> act((size_t) P * F / 32), actsh((size_t) n * F / 32);
        GemmArgs g{};
        g.w = gu.raw.data(); g.row_bytes = gu.rb; g.exp_bytes = gu.rb * 2 * F; g.M = 2 * F; g.K = H;
        g.x = x.data(); g.x_stride = H / 32; g.in_idx = pos_tok.data(); g.y = ygu.data(); g.y_stride = 2 * F;
        g.scale = 1.0f; g.exp_scale = esc.data(); g.t_exp = te.data(); g.t_p0 = tp.data(); g.t_n = tn.data(); g.ntiles = ntl.data();
        auto go = [&](const GemmArgs & a, int nct) { if (bn == 32) run_gemm<T, 32, MMA>(a, nct); else run_gemm<T, 64, MMA>(a, nct); };
        go(g, maxt);
        tlm_emu::launch(tlm_emu::dim((F / 32 + 7) / 8, P), tlm_emu::dim(256), 0, [&] { k_moe_swiglu(ygu.data(), 2 * F, F, act.data(), F / 32); });
        GemmArgs d = g;
        d.w = dn.raw.data(); d.row_bytes = dn.rb; d.exp_bytes = dn.rb * H; d.M = H; d.K = F;
        d.x = act.data(); d.x_stride = F / 32; d.in_idx = nullptr; d.y = yd.data(); d.y_stride = H;
        go(d, maxt);
        GemmArgs s{};                                           // shared expert: plain products over all tokens
        s.w = sgu.raw.data(); s.row_bytes = sgu.rb; s.M = 2 * F; s.K = H; s.x = x.data(); s.x_stride = H / 32;
        s.y = ysh.data(); s.y_stride = 2 * F; s.scale = 1.0f; s.N = n;
        go(s, (n + bn - 1) / bn);
        tlm_emu::launch(tlm_emu::dim((F / 32 + 7) / 8, n), tlm_emu::dim(256), 0, [&] { k_moe_swiglu(ysh.data(), 2 * F, F, actsh.data(), F / 32); });
        GemmArgs s2 = s;
        s2.w = sdn.raw.data(); s2.row_bytes = sdn.rb; s2.M = H; s2.K = F; s2.x = actsh.data(); s2.x_stride = F / 32; s2.y = ydsh.data(); s2.y_stride = H;
        go(s2, (n + bn - 1) / bn);
        MoeCombArgs cb{yd.data(), H, inv.data(), wsel.data(), ydsh.data(), H, sg.data(), nullptr, 0, nullptr, 0, 0, out.data(), H, H, topk};
        tlm_emu::launch(tlm_emu::dim((H + 255) / 256, n), tlm_emu::dim(256), 0, [&] { k_moe_combine(cb); });
        return out;
    };
    std::vector<int> plan;
    const auto o64 = pipeline(std::true_type{}, 64, &plan);
    const auto o32 = pipeline(std::true_type{}, 32, nullptr);
    const auto oP = pipeline(std::false_type{}, 64, nullptr);
    const bool same = !std::memcmp(o64.data(), o32.data(), o64.size() * 4) && !std::memcmp(o64.data(), oP.data(), o64.size() * 4);
    // plan check: positions grouped by expert id, (token, pick) order inside; inverse; tiles cover each group
    bool plan_ok = true;
    {
        std::vector<int> want_tok, want_inv(P);
        for (int e = 0; e < E; ++e)
            for (int i = 0; i < P; ++i) if (sel[i] == e) { want_inv[i] = (int) want_tok.size(); want_tok.push_back(i / topk); }
        for (int i = 0; i < P; ++i) plan_ok &= plan[i] == want_tok[i] && plan[P + i] == want_inv[i];
        const int nt = plan[2 * P];
        int covered = 0;
        for (int t = 0; t < nt; ++t) {
            const int e = plan[2 * P + 1 + 3 * t], p0 = plan[2 * P + 2 + 3 * t], m = plan[2 * P + 3 + 3 * t];
            plan_ok &= m >= 1 && m <= 64 && p0 == covered;
            for (int q = p0; q < p0 + m; ++q) plan_ok &= sel[(size_t) plan[q] * topk + 0] == e || sel[(size_t) plan[q] * topk + 1] == e ||
                                                       (topk > 2 && (sel[(size_t) plan[q] * topk + 2] == e || sel[(size_t) plan[q] * topk + 3] == e));
            covered += m;
        }
        plan_ok &= covered == P;
    }
    // double reference with the 8-bit rounding of the act at the same point (from the reference's own floats)
    auto expert = [&](const Mat & G, int64_t gr0, const Mat & D, int64_t dr0, float sc, int c, std::vector<double> & y) {
        std::vector<float> h(F);
        for (int f = 0; f < F; ++f) {
            double a = 0, b = 0;
            for (int k = 0; k < H; ++k) {
                const double xv = a8x(x[(size_t) c * (H / 32) + k / 32], k % 32);
                a += G.ref[(size_t) (gr0 + f) * H + k] * xv; b += G.ref[(size_t) (gr0 + F + f) * H + k] * xv;
            }
            a *= sc; b *= sc;
            h[f] = (float) (a / (1.0 + std::exp(-a)) * b);
        }
        const std::vector<A8g> hq = a8v(h);
        y.assign(H, 0.0);
        for (int r = 0; r < H; ++r) { double s = 0; for (int f = 0; f < F; ++f) s += D.ref[(size_t) (dr0 + r) * F + f] * a8x(hq[f / 32], f % 32); y[r] = s * sc; }
    };
    double err = 0.0, amax = 0.0;
    std::vector<double> ref((size_t) n * H, 0.0), y;
    for (int c = 0; c < n; ++c) {
        for (int j = 0; j < topk; ++j) {
            const int e = sel[(size_t) c * topk + j];
            expert(gu, (int64_t) e * 2 * F, dn, (int64_t) e * H, esc[e], c, y);
            for (int r = 0; r < H; ++r) ref[(size_t) c * H + r] += wsel[(size_t) c * topk + j] * y[r];
        }
        expert(sgu, 0, sdn, 0, 1.0f, c, y);
        for (int r = 0; r < H; ++r) ref[(size_t) c * H + r] += y[r] / (1.0 + std::exp(-(double) sg[c]));
    }
    for (size_t i = 0; i < ref.size(); ++i) amax = std::max(amax, std::fabs(ref[i]));
    for (size_t i = 0; i < ref.size(); ++i) err = std::max(err, std::fabs(o64[i] - ref[i]) / amax);
    char nm[96];
    std::snprintf(nm, sizeof nm, "moe %-8s n %d E %d top %d H %d F %d", qtype_info(T).name, n, E, topk, H, F);
    report(nm, err, 1e-3, same && plan_ok, plan_ok ? (same ? "plan ok, widths/tiers same" : "plan ok, BITS DIFFER") : "PLAN BAD");
}

// ---- attention: prompt kernels against the decode kernels ----
template <int KV>
static void test_attn(int NH, int NKV, int N, int split) {
    constexpr int HD = 256;
    const int NROT = 64, QH = 4, D = 128, R = 4;
    const float eps = 1e-6f, base = 1e7f;
    const auto qg = randv((size_t) N * NH * 2 * HD, 11), kk = randv((size_t) N * NKV * HD, 12), vv = randv((size_t) N * NKV * HD, 13);
    const auto qn = randv(HD, 14, 0.1f), kn = randv(HD, 15, 0.1f), ik = randv((size_t) N * D, 16), ikn = randv(D, 17, 0.1f);
    std::vector<float> qnw(HD), knw(HD), iknw(D);
    for (int i = 0; i < HD; ++i) { qnw[i] = 1 + qn[i]; knw[i] = 1 + kn[i]; }
    for (int i = 0; i < D; ++i) iknw[i] = 1 + ikn[i];
    const auto iq = randv((size_t) N * QH * D, 18);
    const int64_t cell = kv_row_bytes(KV, HD) * NKV;
    struct Res { std::vector<uint8_t> kc, vc; std::vector<uint16_t> ic; std::vector<float> o; std::vector<A8g> oq; };
    auto prep_args = [&](Res & r, int c0, std::vector<float> & qbuf, std::vector<int> & pos, std::vector<float> & iqbuf) {
        AttnPrepArgs a{};
        a.qg = qg.data() + (size_t) c0 * NH * 2 * HD; a.qg_stride = NH * 2 * HD; a.gated = 1;
        a.kk = kk.data() + (size_t) c0 * NKV * HD; a.kk_stride = NKV * HD; a.vv = vv.data() + (size_t) c0 * NKV * HD; a.vv_stride = NKV * HD;
        a.q_norm = qnw.data(); a.k_norm = knw.data(); a.k_cache = r.kc.data(); a.v_cache = r.vc.data(); a.k_cell = cell; a.v_cell = cell;
        a.kv_type = KV; a.qbuf = qbuf.data(); a.qbuf_stride = NH * HD; a.n_head = NH; a.n_kv = NKV; a.hd = HD; a.n_rot = NROT;
        a.base = base; a.fscale = 1.0f; a.mscale = 1.0f; a.eps = eps; a.pos = pos.data();
        a.iq = iq.data() + (size_t) c0 * QH * D; a.iq_stride = QH * D; a.ik = ik.data() + (size_t) c0 * D; a.ik_stride = D;
        a.iq_norm = iknw.data(); a.ik_norm = iknw.data(); a.kc = r.ic.data(); a.iqbuf = iqbuf.data(); a.iqbuf_stride = QH * D;
        a.qsa_heads = QH; a.qsa_dim = D; a.ratio = R;
        return a;
    };
    auto fresh = [&]() {
        Res r;
        r.kc.assign((size_t) N * cell, 0); r.vc.assign((size_t) N * cell, 0); r.ic.assign((size_t) N * D, 0);
        r.o.assign((size_t) N * NH * HD, -7.0f); r.oq.assign((size_t) N * NH * HD / 32, A8g{});
        return r;
    };
    // decode: windows of 16
    Res dec = fresh();
    for (int c0 = 0; c0 < N; c0 += kWinMax) {
        int n = std::min(kWinMax, N - c0);
        std::vector<float> qbuf((size_t) kWinMax * NH * HD), iqbuf((size_t) kWinMax * QH * D);
        std::vector<int> pos(kWinMax);
        for (int c = 0; c < kWinMax; ++c) pos[c] = c0 + std::min(c, n - 1);
        AttnPrepArgs a = prep_args(dec, c0, qbuf, pos, iqbuf);
        a.n_dev = &n;
        tlm_emu::launch(tlm_emu::dim(NH + NKV + 1, kWinMax), tlm_emu::dim(HD), 0, [&] { k_attn_prep(a); });
        std::vector<float> po((size_t) kWinMax * NH * kAttSplit * HD), pm((size_t) kWinMax * NH * kAttSplit), pl(pm.size());
        AttArgs t{qbuf.data(), NH * HD, dec.kc.data(), dec.vc.data(), cell, cell, po.data(), pm.data(), pl.data(), NH, NKV,
                  1.0f / std::sqrt((float) HD), nullptr, 0, nullptr, R, pos.data(), &n};
        tlm_emu::launch(tlm_emu::dim(NKV, kAttSplit, kWinMax), tlm_emu::dim(256), 0, [&] { k_attn<HD, KV>(t); });
        AttCombArgs cb{po.data(), pm.data(), pl.data(), qg.data() + (size_t) c0 * NH * 2 * HD, NH * 2 * HD, dec.o.data() + (size_t) c0 * NH * HD, NH * HD,
                       dec.oq.data() + (size_t) c0 * NH * HD / 32, NH * HD / 32, NH, HD, &n};
        tlm_emu::launch(tlm_emu::dim(NH, kWinMax), tlm_emu::dim(HD), 0, [&] { k_attn_comb(cb); });
    }
    // prompt: one read (split = 0) or two pieces (the second continues the cache)
    Res pf = fresh();
    const int G = NH / NKV, QT = kPfAttRows / G;
    for (int piece = 0; piece < (split ? 2 : 1); ++piece) {
        const int c0 = split && piece ? split : 0, c1 = split && !piece ? split : N, m = c1 - c0;
        std::vector<float> qbuf((size_t) m * NH * HD), iqbuf((size_t) m * QH * D);
        std::vector<int> pos(m);
        for (int c = 0; c < m; ++c) pos[c] = c0 + c;
        AttnPrepArgs a = prep_args(pf, c0, qbuf, pos, iqbuf);
        tlm_emu::launch(tlm_emu::dim(NH + NKV + 1, m), tlm_emu::dim(HD), 0, [&] { k_pf_attn_prep(a); });
        tlm_emu::launch(tlm_emu::dim(m), tlm_emu::dim(HD), 0, [&] { k_pf_qsa_bkeys(a); });
        PfAttArgs t{qbuf.data(), NH * HD, pf.kc.data(), pf.vc.data(), cell, cell, qg.data() + (size_t) c0 * NH * 2 * HD, NH * 2 * HD,
                    pf.o.data() + (size_t) c0 * NH * HD, NH * HD, pf.oq.data() + (size_t) c0 * NH * HD / 32, NH * HD / 32, NH, NKV, m,
                    1.0f / std::sqrt((float) HD), pos.data()};
        tlm_emu::launch(tlm_emu::dim((m + QT - 1) / QT, NKV), tlm_emu::dim(256), pf_attn_smem(HD), [&] { k_pf_attn<HD, KV>(t); });
    }
    const bool cache_same = pf.kc == dec.kc && pf.vc == dec.vc && pf.ic == dec.ic;
    double err = 0.0, amax = 0.0, qerr = 0.0;
    for (float v : dec.o) amax = std::max(amax, (double) std::fabs(v));
    for (size_t i = 0; i < dec.o.size(); ++i) err = std::max(err, std::fabs((double) pf.o[i] - dec.o[i]) / amax);
    int qdiff = 0;
    for (size_t b = 0; b < dec.oq.size(); ++b)
        for (int i = 0; i < 32; ++i) {
            const double a = a8x(pf.oq[b], i), d = a8x(dec.oq[b], i);
            qerr = std::max(qerr, std::fabs(a - d) / amax);
            qdiff += pf.oq[b].q[i] != dec.oq[b].q[i];
        }
    char nm[96], ex[96];
    std::snprintf(nm, sizeof nm, "attn %s heads %d/%d N %d%s", KV == KV_F16 ? "f16 " : "q8_0", NH, NKV, N, split ? " (2 pieces)" : "");
    std::snprintf(ex, sizeof ex, "%s, 8-bit codes differing %d/%zu (err %.1e)", cache_same ? "cache bytes same" : "CACHE DIFFERS", qdiff, dec.oq.size() * 32, qerr);
    report(nm, err, 1e-5, cache_same && qerr < 2e-2, ex);
}

// ---- gated DeltaNet: chunked prompt read against the decode kernel ----
static void test_gdn(int N, int grouped, float decay = 1.0f) {
    const int S = kGdnS, HK = 2, HV = 4, CDW = 2 * HK * S + HV * S, KC = 4;
    const float eps = 1e-6f;
    const auto raw = randv((size_t) N * CDW, 41), cw = randv((size_t) CDW * KC, 42, 0.5f), cst0 = randv((size_t) CDW * (KC - 1), 43);
    const auto ba = randv((size_t) N * 2 * HV, 44), z = randv((size_t) N * HV * S, 45);
    const auto dt = randv(HV, 46, 0.5f), al = randv(HV, 47, 0.5f), st0 = randv((size_t) HV * S * S, 48, 0.05f);
    std::vector<float> A(HV), nw(S);
    for (int i = 0; i < HV; ++i) A[i] = -std::exp(al[i]) * decay;
    { const auto w = randv(S, 49, 0.2f); for (int i = 0; i < S; ++i) nw[i] = 1 + w[i]; }
    // convolution: prompt kernel against a direct reference (the decode epilogue's maths), and the state update
    std::vector<float> cv((size_t) N * CDW), cst = cst0;
    tlm_emu::launch(tlm_emu::dim((CDW + 255) / 256, (N + 63) / 64), tlm_emu::dim(256), 0, [&] {
        k_pf_gdn_conv(raw.data(), CDW, N, CDW, KC, cw.data(), cst.data(), cv.data(), CDW); });
    tlm_emu::launch(tlm_emu::dim((CDW + 255) / 256), tlm_emu::dim(256), 0, [&] { k_pf_gdn_conv_state(cst.data(), raw.data(), CDW, N, CDW, KC); });
    bool conv_ok = true;
    for (int c = 0; c < N; ++c)
        for (int r = 0; r < CDW; ++r) {
            float s = 0.0f;
            for (int j = 0; j < KC; ++j) {
                const int src = c - (KC - 1) + j;
                s = std::fma(src >= 0 ? raw[(size_t) src * CDW + r] : cst0[(size_t) r * (KC - 1) + (KC - 1 + src)], cw[(size_t) r * KC + j], s);
            }
            conv_ok &= cv[(size_t) c * CDW + r] == k_silu(s);
        }
    for (int r = 0; r < CDW; ++r)
        for (int j = 0; j < KC - 1; ++j) {
            const int src = N - (KC - 1) + j;
            conv_ok &= cst[(size_t) r * (KC - 1) + j] == (src < 0 ? cst0[(size_t) r * (KC - 1) + (KC - 1 + src)] : raw[(size_t) src * CDW + r]);
        }
    // decode: windows of 16 from st0
    std::vector<float> sd = st0, od((size_t) N * HV * S, -7.0f);
    std::vector<A8g> oqd((size_t) N * HV * S / 32);
    std::vector<int> cnt(HV, 0);
    for (int c0 = 0; c0 < N; c0 += kWinMax) {
        int n = std::min(kWinMax, N - c0);
        GdnArgs p{sd.data(), cv.data() + (size_t) c0 * CDW, CDW, ba.data() + (size_t) c0 * 2 * HV, 2 * HV, dt.data(), A.data(),
                  od.data() + (size_t) c0 * HV * S, HV * S, z.data() + (size_t) c0 * HV * S, HV * S, nw.data(),
                  oqd.data() + (size_t) c0 * HV * S / 32, HV * S / 32, cnt.data(), 1, HK, HV, grouped, eps, &n};
        tlm_emu::launch(tlm_emu::dim(HV, 4), tlm_emu::dim(128), 0, [&] { k_gdn<true, true>(p); });
    }
    // prompt: chunked
    std::vector<float> sp = st0, op((size_t) N * HV * S, -7.0f), ctl((size_t) HV * pf_gdn_chunks(N) * kPfGdnCtl);
    std::vector<A8g> oqp((size_t) N * HV * S / 32);
    PfGdnArgs q{sp.data(), cv.data(), CDW, ba.data(), 2 * HV, dt.data(), A.data(), op.data(), HV * S, ctl.data(), HK, HV, grouped, N, 1, eps};
    tlm_emu::launch(tlm_emu::dim(HV, pf_gdn_chunks(N)), tlm_emu::dim(128), 0, [&] { k_pf_gdn_prep(q); });
    tlm_emu::launch(tlm_emu::dim(HV, S / 32), tlm_emu::dim(128), 0, [&] { k_pf_gdn_scan(q); });
    tlm_emu::launch(tlm_emu::dim(HV, N), tlm_emu::dim(128), 0, [&] {
        k_pf_gdn_norm(op.data(), HV * S, z.data(), HV * S, nw.data(), oqp.data(), HV * S / 32, 1, eps); });
    double eo = 0, omax = 0, es = 0, smax = 0, eq = 0;
    for (float v : od) omax = std::max(omax, (double) std::fabs(v));
    for (size_t i = 0; i < od.size(); ++i) eo = std::max(eo, std::fabs((double) op[i] - od[i]) / omax);
    for (float v : sd) smax = std::max(smax, (double) std::fabs(v));
    for (size_t i = 0; i < sd.size(); ++i) es = std::max(es, std::fabs((double) sp[i] - sd[i]) / smax);
    double qmax = 0;
    for (const A8g & b : oqd) for (int i = 0; i < 32; ++i) qmax = std::max(qmax, std::fabs(a8x(b, i)));
    int qdiff = 0;
    for (size_t b = 0; b < oqd.size(); ++b)
        for (int i = 0; i < 32; ++i) { eq = std::max(eq, std::fabs(a8x(oqp[b], i) - a8x(oqd[b], i)) / qmax); qdiff += oqp[b].q[i] != oqd[b].q[i]; }
    char nm[96], ex[128];
    std::snprintf(nm, sizeof nm, "gdn N %d (%d chunks) %s%s", N, pf_gdn_chunks(N), grouped ? "grouped" : "modulo", decay < 1 ? " slow decay" : "");
    std::snprintf(ex, sizeof ex, "state err %.1e, 8-bit err %.1e (%d/%zu codes differ), conv %s", es, eq, qdiff, oqd.size() * 32, conv_ok ? "exact" : "DIFF");
    report(nm, eo, 1e-4, conv_ok && es < 1e-4 && eq < 2e-2, ex);
}

int main(int argc, char ** argv) {
    for (int i = 1; i < argc; ++i) if (!std::strcmp(argv[i], "--quick")) g_quick = true;
    // every format, M 80 (a partial row tile), K 512, N 100 (a partial column tile)
#define X(TT) test_gemm<TT>(80, 512, 100, TT == T_NVFP4 || TT == T_Q4_K || TT == T_Q8_0 || TT == T_IQ2_XS);
    TLM_BLOCK_TYPES(X)
#undef X
    test_gemm<T_F32>(80, 256, 70, false);
    test_gemm<T_F16>(80, 256, 70, false);
    test_gemm<T_BF16>(80, 256, 70, false);
    test_gemm<T_F8_E4M3>(80, 256, 70, false);
    if (!g_quick) {
        test_gemm<T_NVFP4>(130, 1024, 200, false);              // more columns and rows
        test_gemm<T_Q6_K>(64, 768, 64, false);
    }
    test_moe<T_NVFP4>(70, 16, 4, 256, 256);
    test_moe<T_Q4_K>(70, 16, 4, 256, 256);
    if (!g_quick) { test_moe<T_Q8_0>(40, 8, 2, 256, 256); test_moe<T_IQ4_XS>(40, 8, 2, 256, 256); }
    test_gdn(75, 1);
    if (!g_quick) { test_gdn(32, 0); test_gdn(97, 1); test_gdn(97, 1, 0.01f); }
    test_attn<KV_F16>(8, 1, 40, 0);
    test_attn<KV_Q8_0>(16, 2, 37, 20);
    std::printf("%d passed, %d failed\n", g_pass, g_fail);
    return g_fail ? 1 : 0;
}
