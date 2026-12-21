// Bit-identity guard for the window kernels (wave 8, window speed): every token width 1..16 through the tier-P window
// products and what uses their per-lane body (wgemv_epi with every epilogue, split-K parts, the convolution; the grouped
// experts, mixed-type experts; router; dense FFN gate/up; the stream mixer), the DeltaNet window step and its commit,
// decode attention and the QSA block scoring / selection, in host emulation on fixed inputs. Prints an FNV-1a hash of
// each output (whole buffers, so columns
// past n must stay untouched too). Build it against the headers before and after a change; the listings must be equal
// line for line (Makefile: window-golden with GOLDEN_OLD = a tree of the old engine/).
//
//     window_golden FIXTURE_DIR [--quick]
#define TLM_HOST_EMU 1
#include "../glue.h"
#include "../gdn.cuh"
#include "../attn.cuh"
#include "../ffn.cuh"
#include "fixtures.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <map>
#include <random>
#include <vector>

using namespace tlm;

static uint64_t fnv(const void * p, size_t n, uint64_t h = 1469598103934665603ull) {
    const unsigned char * b = (const unsigned char *) p;
    for (size_t i = 0; i < n; ++i) { h ^= b[i]; h *= 1099511628211ull; }
    return h;
}
template <class V> static uint64_t hv(const V & v, uint64_t h = 1469598103934665603ull) { return fnv(v.data(), v.size() * sizeof(v[0]), h); }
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
static std::vector<A8g> a8cols(int k, unsigned seed) {
    std::vector<A8g> x;
    for (int i = 0; i < kWinMax; ++i) { const auto q = a8v(randv(k, seed + i)); x.insert(x.end(), q.begin(), q.end()); }
    return x;
}
struct Rows { int type = 0, rows = 0, k = 0; int64_t rb = 0; std::vector<uint8_t> raw; };
static bool cut(const fx::Fixture & f, int rows, int k, unsigned seed, Rows & m) {
    const TypeInfo ti = tlm::qtype_info(f.type);
    const int blk = is_float_type(f.type) ? 1 : ti.blk;
    if (blk <= 0 || k % blk != 0 || f.cols % k != 0) return false;
    const int per = f.cols / k;
    const int64_t prb = (int64_t) f.row_bytes() / per;
    m.type = f.type; m.rows = rows; m.k = k; m.rb = prb;
    m.raw.resize((size_t) rows * prb);
    for (int r = 0; r < rows; ++r) {
        int piece = (int) ((r * 7 + seed * 13) % (unsigned) (f.rows * per));
        for (int t = 0; t < f.rows * per && !f.row_finite(piece / per); ++t) piece = (piece + 1) % (f.rows * per);
        std::memcpy(&m.raw[(size_t) r * prb], &f.raw[(size_t) (piece / per) * f.row_bytes() + (size_t) (piece % per) * prb], (size_t) prb);
    }
    return true;
}
static void out(const char * what, const std::string & ty, const char * extra, int n, uint64_t h) {
    std::printf("%-10s %-8s %-8s n=%-2d %016llx\n", what, ty.c_str(), extra, n, (unsigned long long) h);
}

// ---- window products: 4 segments (store / silu / 2 sigmoid / inject, rows not multiples of anything), parts, conv ----
static void w_products(const fx::Fixture & f) {
    const int K = 512, HC = 2, E = 67;
    const int R0 = 37, R1 = 64, R2 = 29;
    Rows a, b, c, d;
    if (!cut(f, R0, K, 1, a) || !cut(f, R1, K, 2, b) || !cut(f, R2, K, 3, c) || !cut(f, E, K, 4, d)) return;
    const auto x = a8cols(K, 50);
    const auto inj = randv((size_t) kWinMax * HC, 60);
    const int CD = 21, KC = 4;
    const auto cw = randv((size_t) CD * KC, 70), cs0 = randv((size_t) CD * (KC - 1), 71);
    for (int n = 1; n <= kWinMax; ++n) {
        std::vector<float> o1((size_t) kWinMax * R0, -1), o2((size_t) kWinMax * R1, -1), o3((size_t) kWinMax * R2, -1);
        std::vector<float> X = randv((size_t) kWinMax * HC * E, 61);
        WgemvEpiArgs p{};
        p.s[0] = {a.raw.data(), a.rb, R0, WE_STORE, o1.data(), R0, 0.75f};
        p.s[1] = {b.raw.data(), b.rb, R1, WE_SILU, o2.data(), R1, 1.0f};
        p.s[2] = {c.raw.data(), c.rb, R2, WE_SIG2, o3.data(), R2, 1.25f};
        p.s[3] = {d.raw.data(), d.rb, E, WE_INJECT, nullptr, 0, 0.5f};
        p.nseg = 4; p.k = K; p.parts = 1; p.x = x.data(); p.x_stride = K / 32; p.n_dev = &n;
        p.X = X.data(); p.X_stride = HC * E; p.E = E; p.HC = HC; p.inj = inj.data(); p.inj_stride = HC;
        wgemv_epi_emu(f.type, p, 3);
        out("products", f.name, "epi", n, hv(X, hv(o3, hv(o2, hv(o1)))));
        // the convolution (rows < CD), split-K parts, plain add with a multiplier
        std::vector<float> oc((size_t) kWinMax * R0, -1), co((size_t) kWinMax * CD, -1), op((size_t) kWinMax * 4 * R1, -1);
        std::vector<float> Xa = randv((size_t) kWinMax * E, 62), mul = randv(kWinMax, 63);
        WgemvEpiArgs q{};
        q.s[0] = {a.raw.data(), a.rb, R0, WE_CONV, oc.data(), R0, 1.0f};
        q.nseg = 1; q.k = K; q.parts = 1; q.x = x.data(); q.x_stride = K / 32; q.n_dev = &n;
        q.conv_w = cw.data(); q.conv_state = cs0.data(); q.cout = co.data(); q.cout_stride = CD; q.cd = CD; q.kc = KC;
        wgemv_epi_emu(f.type, q, 2);
        if (!is_float_type(f.type)) {
            WgemvEpiArgs r{};
            r.s[0] = {b.raw.data(), b.rb, R1, WE_PART, op.data(), R1, 1.0f};
            r.nseg = 1; r.k = K; r.parts = 4; r.x = x.data(); r.x_stride = K / 32; r.n_dev = &n;
            wgemv_epi_emu(f.type, r, 5);
        }
        WgemvEpiArgs s{};
        s.s[0] = {d.raw.data(), d.rb, E, WE_ADD, nullptr, 0, 0.9f};
        s.nseg = 1; s.k = K; s.parts = 1; s.x = x.data(); s.x_stride = K / 32; s.n_dev = &n;
        s.X = Xa.data(); s.X_stride = E; s.E = E; s.add_mul = mul.data(); s.add_mul_mode = 1;
        wgemv_epi_emu(f.type, s, 4);
        out("products", f.name, "conv/prt", n, hv(Xa, hv(op, hv(co, hv(oc)))));
    }
}

// ---- the grouped experts: 12 experts, 4 picks a token (heavy sharing), one pick routed to the shared expert (-1),
// one run elsewhere (-2) ----
struct ExpFix { Rows g, u, d, sg, su, sd; };
static bool exp_fix(const fx::Fixture & f, int NEXP, int F, int K, int E, ExpFix & x) {
    return cut(f, NEXP * F, K, 11, x.g) && cut(f, NEXP * F, K, 12, x.u) && cut(f, NEXP * E, F, 13, x.d) && cut(f, F, K, 14, x.sg) &&
           cut(f, F, K, 15, x.su) && cut(f, E, F, 16, x.sd);
}
static void w_experts(const fx::Fixture & f, const fx::Fixture * fs) {
    const int K = 256, F = 128, E = 160, NEXP = 12, TOPK = 4, HC = 2;
    ExpFix A, S;
    if (!exp_fix(f, NEXP, F, K, E, A)) return;
    if (fs && !exp_fix(*fs, NEXP, F, K, E, S)) return;
    const ExpFix & SH = fs ? S : A;
    std::mt19937 rng(77);
    std::vector<int> sel((size_t) kWinMax * TOPK);
    std::vector<float> wsel(sel.size());
    for (int c = 0; c < kWinMax; ++c) {
        std::vector<int> pool(NEXP);
        for (int e = 0; e < NEXP; ++e) pool[e] = e;
        std::shuffle(pool.begin(), pool.end(), rng);
        for (int j = 0; j < TOPK; ++j) { sel[(size_t) c * TOPK + j] = pool[j]; wsel[(size_t) c * TOPK + j] = 0.1f + 0.2f * j; }
    }
    sel[5] = -1;
    sel[22] = -2;
    const auto scg = randv(NEXP, 61, 0.2f), scu = randv(NEXP, 62, 0.2f), scd = randv(NEXP, 63, 0.2f), sgv = randv(kWinMax, 64);
    const auto inj = randv((size_t) kWinMax * HC, 66);
    const auto xa = a8cols(K, 400);
    for (int mode = 0; mode < 2; ++mode)
        for (int n = 1; n <= kWinMax; ++n) {
            A8g z{}; std::memset(&z, 0x5a, sizeof z);
            std::vector<A8g> act((size_t) kWinMax * (TOPK + 1) * F / 32, z);
            std::vector<float> X = randv((size_t) kWinMax * HC * E, 65), y((size_t) kWinMax * E, -3), yd((size_t) kWinMax * (TOPK + 1) * E, 0);
            std::vector<int> cnt(E / 32, 0);
            ExpGuArgs a{};
            a.g = A.g.raw.data(); a.g_row_bytes = A.g.rb; a.g_exp_bytes = A.g.rb * F;
            a.u = A.u.raw.data(); a.u_row_bytes = A.u.rb; a.u_exp_bytes = A.u.rb * F;
            a.shg = SH.sg.raw.data(); a.shu = SH.su.raw.data(); a.sh_row_bytes = SH.sg.rb; a.sh_sc_g = 0.5f; a.sh_sc_u = 0.7f;
            a.F = F; a.K = K; a.sc_g = scg.data(); a.sc_u = scu.data(); a.topk = TOPK; a.nmax = kWinMax; a.sel = sel.data();
            a.x = xa.data(); a.x_stride = K / 32; a.act = act.data(); a.n_dev = &n;
            ExpDownArgs b{};
            b.d = A.d.raw.data(); b.row_bytes = A.d.rb; b.exp_bytes = A.d.rb * E; b.E = E; b.F = F;
            b.shd = SH.sd.raw.data(); b.sh_row_bytes = SH.sd.rb; b.sh_sc = 0.9f;
            b.sc = scd.data(); b.topk = TOPK; b.nmax = kWinMax; b.sel = sel.data(); b.wsel = wsel.data(); b.sg = mode ? nullptr : sgv.data();
            b.act = act.data(); b.yd = yd.data(); b.cnt = cnt.data(); b.n_dev = &n;
            if (mode == 0) { b.X = X.data(); b.X_stride = HC * E; b.inj = inj.data(); b.inj_stride = HC; b.HC = HC; }
            else { b.y = y.data(); b.y_stride = E; }
#if defined(TLM_HAS_PLAN)
            std::vector<int> plan(router_plan_ints(TOPK), -9);   // (new tree) the experts read the router's plan: same outputs
            tlm_emu::launch(tlm_emu::dim(1), tlm_emu::dim(128), 0, [&] { k_expert_plan(sel.data(), TOPK, &n, plan.data()); });
            a.plan = plan.data(); b.plan = plan.data();
#endif
            if (fs) exp_mx_emu<T_NVFP4, T_Q8_0>(a, b, false);
            else { exp_gate_up_emu(f.type, a); exp_down_emu(f.type, b); }
            out("experts", f.name, fs ? (mode ? "mx-st" : "mx-inj") : (mode ? "store" : "inject"), n, hv(cnt, hv(mode ? y : X, hv(act))));
        }
}

// ---- router (+ shared gate row), dense FFN gate/up, the stream mixer's up ----
static void w_router(const fx::Fixture & f) {
    const int K = 256, NE = 48, TOPK = 6;
    Rows m, g;
    if (!cut(f, NE, K, 21, m) || !cut(f, 1, K, 22, g)) return;
    const auto h = randv((size_t) kWinMax * K, 41);
    std::vector<A8g> hq;
    for (int c = 0; c < kWinMax; ++c) { const auto a = a8v(std::vector<float>(h.begin() + c * K, h.begin() + (c + 1) * K)); hq.insert(hq.end(), a.begin(), a.end()); }
    for (int n = 1; n <= kWinMax; ++n) {
        std::vector<float> logits((size_t) kWinMax * (NE + 1), 0.0f), wsel((size_t) kWinMax * TOPK, -7.0f), sg(kWinMax, -7.0f);
        std::vector<int> sel((size_t) kWinMax * TOPK, -1);
        int cnt = 0;
        RouterArgs p{};
        p.w = m.raw.data(); p.row_bytes = m.rb; p.wg = g.raw.data(); p.wg_row_bytes = g.rb;
        p.h = h.data(); p.h_stride = K; p.hq = hq.data(); p.hq_stride = K / 32; p.ne = NE; p.k = K;
        p.topk = TOPK; p.mode = RT_SOFTMAX; p.renorm = 1; p.wscale = 1.5f;
        p.logits = logits.data(); p.cnt = &cnt; p.sel = sel.data(); p.wsel = wsel.data(); p.sg = sg.data(); p.n_dev = &n;
        router_emu(f.type, p, 5);
        out("router", f.name, "", n, hv(sg, hv(wsel, hv(sel, hv(logits)))));
    }
}
static void w_ffn(const fx::Fixture & f) {
    const int K = 256, F = 96;
    Rows g, u;
    if (!cut(f, F, K, 31, g) || !cut(f, F, K, 32, u)) return;
    const auto x = a8cols(K, 300);
    const auto mul = randv(kWinMax, 33);
    for (int n = 1; n <= kWinMax; ++n) {
        A8g z{}; std::memset(&z, 0x5a, sizeof z);
        std::vector<A8g> act((size_t) kWinMax * F / 32, z);
        FfnGuArgs p{};
        p.g = g.raw.data(); p.g_row_bytes = g.rb; p.u = u.raw.data(); p.u_row_bytes = u.rb; p.sc_g = 0.8f; p.sc_u = 1.1f; p.F = F; p.K = K;
        p.act = FFN_SWIGLU; p.mul_mode = FFN_MUL_SIG; p.mul = mul.data(); p.x = x.data(); p.x_stride = K / 32; p.act_out = act.data(); p.act_stride = F / 32;
        p.n_dev = &n;
        ffn_gate_up_emu(f.type, p);
        out("ffn", f.name, "", n, hv(act));
    }
}
static void w_hcmix(const fx::Fixture & f) {
    const int HC = 4, E = 64, RANK = 256, PARTS = 2;
    Rows up;
    if (!cut(f, HC * E, RANK, 6, up)) return;
    const auto xn = randv((size_t) kWinMax * HC * E, 51);
    const auto sd = randv((size_t) kWinMax * PARTS * RANK, 53), inj = randv((size_t) kWinMax * PARTS * HC, 54);
    for (int n = 1; n <= kWinMax; ++n) {
        std::vector<float> h((size_t) kWinMax * E, -7.0f), injf((size_t) kWinMax * HC, -7.0f);
        A8g z{}; std::memset(&z, 0x5a, sizeof z);
        std::vector<A8g> hq((size_t) kWinMax * E / 32, z);
        HcMixArgs b{};
        b.up = up.raw.data(); b.up_row_bytes = up.rb; b.up_scale = 0.75f;
        b.sd = sd.data(); b.sd_stride = RANK; b.inj = inj.data(); b.inj_stride = HC; b.parts = PARTS;
        b.xn = xn.data(); b.xn_stride = HC * E; b.h = h.data(); b.h_stride = E; b.hq = hq.data(); b.hq_stride = E / 32;
        b.injf = injf.data(); b.injf_stride = HC; b.E = E; b.HC = HC; b.rank = RANK; b.s = 0.25f; b.n_dev = &n;
        switch (up.type) {
#define X(TT) case TT: tlm_emu::launch(tlm_emu::dim(E / 32), tlm_emu::dim(256), hc_mix_smem(TT, RANK), [&] { k_hc_mix<TT>(b); }); break;
            TLM_BLOCK_TYPES(X)
#undef X
            default: return;
        }
        out("hc_mix", f.name, "", n, hv(hq, hv(injf, hv(h))));
    }
}

// ---- DeltaNet: window (outputs, memory kept), plain (outputs + memory), commit of n tokens ----
static void w_gdn(int grouped) {
    const int S = kGdnS, HK = 2, HV = 4, CDW = 2 * HK * S + HV * S;
    const auto cv = randv((size_t) kWinMax * CDW, 91), ba = randv((size_t) kWinMax * 2 * HV, 92), z = randv((size_t) kWinMax * HV * S, 93);
    const auto dt = randv(HV, 94, 0.5f), al = randv(HV, 95, 0.5f), st0 = randv((size_t) HV * S * S, 96, 0.05f);
    std::vector<float> A(HV), nw(S, 1.1f);
    for (int i = 0; i < HV; ++i) A[i] = -std::exp(al[i]);
    for (int mode = 0; mode < 3; ++mode)
        for (int n = (mode == 2 ? 0 : 1); n <= kWinMax; ++n) {
            std::vector<float> st = st0, o((size_t) kWinMax * HV * S, -7);
            std::vector<int> cnt(HV, 0);
            A8g zz{}; std::memset(&zz, 0x5a, sizeof zz);
            std::vector<A8g> oq((size_t) kWinMax * HV * S / 32, zz);
            GdnArgs p{};
            p.state = st.data(); p.cv = cv.data(); p.cv_stride = CDW; p.ba = ba.data(); p.ba_stride = 2 * HV; p.dt = dt.data(); p.A = A.data();
            p.o = o.data(); p.o_stride = HV * S; p.z = z.data(); p.z_stride = HV * S; p.norm_w = nw.data(); p.oq = oq.data(); p.oq_stride = HV * S / 32;
            p.cnt = cnt.data(); p.sig_gate = mode == 1; p.Hk = HK; p.Hv = HV; p.grouped = grouped; p.eps = 1e-6f; p.n_dev = &n;
            auto go = [&](auto kern) { tlm_emu::launch(tlm_emu::dim(HV, 4), tlm_emu::dim(128), 0, [&] { kern(p); }); };
            if (mode == 0) go(k_gdn<true, false>); else if (mode == 1) go(k_gdn<true, true>); else go(k_gdn<false, true>);
            char m[16];
            std::snprintf(m, sizeof m, "g%d m%d", grouped, mode);
            out("gdn", "", m, n, hv(cnt, hv(oq, hv(o, hv(st)))));
        }
}

// ---- decode attention over a filled f16 / q8_0 cache (dense), and the combine with the gate ----
template <int HD, int KV>
static void w_attn() {
    const int NH = 8, NKV = 2, cells = 90;
    const int64_t hb = kv_row_bytes(KV, HD), cell = hb * NKV;
    std::vector<uint8_t> kc((size_t) (cells + kWinMax) * cell), vc(kc.size());
    {
        const auto kr = randv(kc.size(), 81), vr = randv(vc.size(), 82);
        for (size_t i = 0; i < kc.size(); ++i) { kc[i] = (uint8_t) (std::fabs(kr[i]) * 40); vc[i] = (uint8_t) (std::fabs(vr[i]) * 40); }
        if (KV == KV_F16)       // sane halves: small exponents
            for (size_t i = 0; i + 1 < kc.size(); i += 2) { kc[i + 1] = (uint8_t) (0x30 + (kc[i + 1] & 0x0f) + ((kc[i] & 1) << 7)); vc[i + 1] = (uint8_t) (0x30 + (vc[i + 1] & 0x0f) + ((vc[i] & 1) << 7)); }
        else
            for (int64_t c = 0; c < cells + kWinMax; ++c)
                for (int64_t b = 0; b < cell / 34; ++b) {
                    const uint16_t d = f2h_bits(0.01f + 0.001f * (float) ((c + b) % 7));
                    std::memcpy(&kc[(size_t) (c * cell + 34 * b)], &d, 2); std::memcpy(&vc[(size_t) (c * cell + 34 * b)], &d, 2);
                }
    }
    const auto q = randv((size_t) kWinMax * NH * HD, 83), qg = randv((size_t) kWinMax * NH * 2 * HD, 84);
    std::vector<int> pos(kWinMax);
    for (int c = 0; c < kWinMax; ++c) pos[c] = cells - 3 + c;
    for (int n = 1; n <= kWinMax; ++n) {
        std::vector<float> po((size_t) kWinMax * NH * kAttSplit * HD, -7), pm((size_t) kWinMax * NH * kAttSplit, -7), pl(pm.size(), -7);
        std::vector<float> o((size_t) kWinMax * NH * HD, -7);
        A8g z{}; std::memset(&z, 0x5a, sizeof z);
        std::vector<A8g> oq((size_t) kWinMax * NH * HD / 32, z);
        AttArgs t{q.data(), NH * HD, kc.data(), vc.data(), cell, cell, po.data(), pm.data(), pl.data(), NH, NKV,
                  1.0f / std::sqrt((float) HD), nullptr, 0, nullptr, 1, pos.data(), &n};
        tlm_emu::launch(tlm_emu::dim(NKV, kAttSplit, kWinMax), tlm_emu::dim(256), 0, [&] { k_attn<HD, KV>(t); });
        AttCombArgs cb{po.data(), pm.data(), pl.data(), qg.data(), NH * 2 * HD, o.data(), NH * HD, oq.data(), NH * HD / 32, NH, HD, &n};
        tlm_emu::launch(tlm_emu::dim(NH, kWinMax), tlm_emu::dim(HD), 0, [&] { k_attn_comb(cb); });
        char m[16];
        std::snprintf(m, sizeof m, "%d/%s", HD, KV == KV_F16 ? "f16" : "q8");
        out("attn", "", m, n, hv(oq, hv(o)));
    }
}

// ---- QSA block scoring and the top-`top` selection (sparse attention past the budget), with tied scores ----
static void w_qsa(int top) {
    const int QH = 4, D = 128, R = 4, cells = 1800;
    const int nbmax = (cells + kWinMax) / R + 1;
    std::vector<uint16_t> kc((size_t) (cells + kWinMax) * D);
    {
        const auto kr = randv(kc.size(), 101, 0.5f);
        for (size_t i = 0; i < kc.size(); ++i) kc[i] = f2h_bits(kr[i]);
        for (int b = 5; b < nbmax; b += 5)               // every 5th block's key equal to block 1's: tied scores
            std::memcpy(&kc[(size_t) (b * R + R - 1) * D], &kc[(size_t) (1 * R + R - 1) * D], (size_t) D * 2);
    }
    const auto iq = randv((size_t) kWinMax * QH * D, 102);
    std::vector<int> pos(kWinMax);
    for (int c = 0; c < kWinMax; ++c) pos[c] = cells - 7 + c;
    for (int n = 1; n <= kWinMax; ++n) {
        std::vector<float> score((size_t) kWinMax * nbmax, -7.0f);
        std::vector<int> sel((size_t) kWinMax * top, -1), info((size_t) kWinMax * 2, -1);
        QsaArgs q{kc.data(), iq.data(), QH * D, score.data(), nbmax, sel.data(), top, info.data(), QH, D, R, top, pos.data(), &n};
        tlm_emu::launch(tlm_emu::dim(3), tlm_emu::dim(256), qsa_score_smem(QH, D), [&] { k_qsa_score(q); });
        tlm_emu::launch(tlm_emu::dim(kWinMax), tlm_emu::dim(1024), 0, [&] { k_qsa_select(q); });
        char m[16];
        std::snprintf(m, sizeof m, "top %d", top);
        out("qsa", "", m, n, hv(info, hv(sel, hv(score))));
    }
}

int main(int argc, char ** argv) {
    const std::string dir = argc > 1 ? argv[1] : "fixtures";
    const bool quick = argc > 2 && std::string(argv[2]) == "--quick";
    std::map<std::string, fx::Fixture> fix;
    for (const auto & nm : fx::manifest(dir)) { fx::Fixture f; if (fx::load(dir, nm, f)) fix[nm] = f; }
    if (fix.empty()) { std::printf("no fixtures in %s\n", dir.c_str()); return 2; }
    std::vector<std::string> prod = {"Q8_0", "NVFP4", "Q4_K", "Q6_K", "MXFP4", "IQ4_XS", "IQ2_XS", "F32", "BF16"};
    if (!quick)
        for (const char * nm : {"Q4_0", "Q4_1", "Q5_0", "Q5_1", "Q2_K", "Q3_K", "Q5_K", "IQ4_NL", "IQ1_S", "IQ1_M", "IQ2_XXS", "IQ2_S",
                                "IQ3_XXS", "IQ3_S", "TQ1_0", "TQ2_0", "F16", "F8_E4M3"}) prod.push_back(nm);
    for (const auto & nm : prod) if (fix.count(nm)) w_products(fix[nm]);
    for (const char * nm : {"Q8_0", "NVFP4", "Q4_K", "IQ2_XS"}) if (fix.count(nm)) w_experts(fix[nm], nullptr);
    if (fix.count("NVFP4") && fix.count("Q8_0")) w_experts(fix["NVFP4"], &fix["Q8_0"]);
    for (const char * nm : {"Q8_0", "NVFP4", "F32", "BF16"}) if (fix.count(nm)) w_router(fix[nm]);
    for (const char * nm : {"Q8_0", "NVFP4", "Q4_K"}) if (fix.count(nm)) w_ffn(fix[nm]);
    for (const char * nm : {"Q8_0", "NVFP4"}) if (fix.count(nm)) w_hcmix(fix[nm]);
    w_gdn(0);
    w_gdn(1);
    w_attn<256, KV_F16>();
    w_attn<128, KV_Q8_0>();
    w_qsa(64);
    w_qsa(300);
    return 0;
}
