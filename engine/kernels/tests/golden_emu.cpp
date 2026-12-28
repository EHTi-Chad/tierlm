// Bit-identity guard for kernels that wave 7 extended with options (wgemv_epi, experts, gdn, conv commit, attn prep): runs them in
// host emulation on fixed inputs with every new option at its default and prints an FNV-1a hash of each output. Build it
// against the headers before and after a change; the two listings must be equal line for line (Makefile: golden-check
// with GOLDEN_OLD = a tree of the old engine/ headers).
//
//     golden_emu FIXTURE_DIR
#define TLM_HOST_EMU 1
#include "../glue.h"
#include "../gdn.cuh"
#include "../attn.cuh"
#include "fixtures.h"

#include <cstdio>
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

static void g_wgemv(const fx::Fixture & f, bool tt) {
    const int K = 512, R = 64, HC = 2, E = 64;
    Rows a, b, c, d;
    if (!cut(f, R, K, 1, a) || !cut(f, R, K, 2, b) || !cut(f, R, K, 3, c) || !cut(f, E, K, 4, d)) return;
    std::vector<A8g> x;
    for (int i = 0; i < kWinMax; ++i) { const auto q = a8v(randv(K, 50 + i)); x.insert(x.end(), q.begin(), q.end()); }
    const auto inj = randv((size_t) kWinMax * HC, 60);
    for (int n : {16, 5, 1}) {
        std::vector<float> o1((size_t) kWinMax * R, -1), o2 = o1, o3 = o1, X = randv((size_t) kWinMax * HC * E, 61);
        WgemvEpiArgs p{};
        p.s[0] = {a.raw.data(), a.rb, R, WE_STORE, o1.data(), R, 0.75f};
        p.s[1] = {b.raw.data(), b.rb, R, WE_SILU, o2.data(), R, 1.0f};
        p.s[2] = {c.raw.data(), c.rb, R, WE_SIG2, o3.data(), R, 1.25f};
        p.s[3] = {d.raw.data(), d.rb, E, WE_INJECT, nullptr, 0, 0.5f};
        p.nseg = 4; p.k = K; p.parts = 1; p.x = x.data(); p.x_stride = K / 32; p.n_dev = &n;
        p.X = X.data(); p.X_stride = HC * E; p.E = E; p.HC = HC; p.inj = inj.data(); p.inj_stride = HC;
        wgemv_epi_emu(f.type, p, 3, tt);
        std::printf("wgemv_epi %-7s %s n=%-2d %016llx\n", f.name.c_str(), tt ? "T" : "P", n, (unsigned long long) hv(X, hv(o3, hv(o2, hv(o1)))));
    }
    // split-K parts and the convolution, then the conv commit
    const int CD = 48, KC = 4;
    const auto cw = randv((size_t) CD * KC, 70), cs0 = randv((size_t) CD * (KC - 1), 71);
    for (int n : {16, 7}) {
        std::vector<float> op((size_t) kWinMax * 4 * R, -1), oc((size_t) kWinMax * R, -1), co((size_t) kWinMax * CD, -1), cs = cs0;
        WgemvEpiArgs p{};
        p.s[0] = {a.raw.data(), a.rb, R, WE_CONV, oc.data(), R, 1.0f};
        p.nseg = 1; p.k = K; p.parts = 1; p.x = x.data(); p.x_stride = K / 32; p.n_dev = &n;
        p.conv_w = cw.data(); p.conv_state = cs.data(); p.cout = co.data(); p.cout_stride = CD; p.cd = CD; p.kc = KC;
        wgemv_epi_emu(f.type, p, 2, tt);
        WgemvEpiArgs q{};
        q.s[0] = {b.raw.data(), b.rb, R, WE_PART, op.data(), R, 1.0f};
        q.nseg = 1; q.k = K; q.parts = 4; q.x = x.data(); q.x_stride = K / 32; q.n_dev = &n;
        wgemv_epi_emu(f.type, q, 5, tt);
        int acc = n - 2;
        tlm_emu::launch(tlm_emu::dim(1), tlm_emu::dim(256), 0, [&] { k_gdn_conv_commit(cs.data(), oc.data(), R, CD, KC, &acc); });
        std::printf("part/conv %-7s %s n=%-2d %016llx\n", f.name.c_str(), tt ? "T" : "P", n, (unsigned long long) hv(cs, hv(co, hv(oc, hv(op)))));
    }
}

static void g_experts(const fx::Fixture & f, bool tt) {
    const int K = 256, F = 256, E = 256, NEXP = 8, TOPK = 4, HC = 2;
    Rows g, u, d, sg_, su_, sd_;
    if (!cut(f, NEXP * F, K, 11, g) || !cut(f, NEXP * F, K, 12, u) || !cut(f, NEXP * E, F, 13, d)) return;
    if (!cut(f, F, K, 14, sg_) || !cut(f, F, K, 15, su_) || !cut(f, E, F, 16, sd_)) return;
    std::mt19937 rng(77);
    std::vector<int> sel((size_t) kWinMax * TOPK);
    std::vector<float> wsel(sel.size());
    for (int c = 0; c < kWinMax; ++c) {
        std::vector<int> pool(NEXP);
        for (int e = 0; e < NEXP; ++e) pool[e] = e;
        std::shuffle(pool.begin(), pool.end(), rng);
        for (int j = 0; j < TOPK; ++j) { sel[(size_t) c * TOPK + j] = pool[j]; wsel[(size_t) c * TOPK + j] = 0.1f + 0.2f * j; }
    }
    sel[5] = -1;                                         // a pick run as the shared expert (mailbox's -1)
    const auto scg = randv(NEXP, 61, 0.2f), scu = randv(NEXP, 62, 0.2f), scd = randv(NEXP, 63, 0.2f), sgv = randv(kWinMax, 64);
    const auto inj = randv((size_t) kWinMax * HC, 66);
    std::vector<A8g> xa;
    for (int c = 0; c < kWinMax; ++c) { const auto a = a8v(randv(K, 400 + c)); xa.insert(xa.end(), a.begin(), a.end()); }
    for (int mode = 0; mode < 2; ++mode)
        for (int n : {16, 3}) {
            A8g z{}; std::memset(&z, 0x5a, sizeof z);
            std::vector<A8g> act((size_t) kWinMax * (TOPK + 1) * F / 32, z);
            std::vector<float> X = randv((size_t) kWinMax * HC * E, 65), y((size_t) kWinMax * E, -3), yd((size_t) kWinMax * (TOPK + 1) * E, 0);
            std::vector<int> cnt(E / 32, 0);
            ExpGuArgs a{};
            a.g = g.raw.data(); a.g_row_bytes = g.rb; a.g_exp_bytes = g.rb * F;
            a.u = u.raw.data(); a.u_row_bytes = u.rb; a.u_exp_bytes = u.rb * F;
            a.shg = sg_.raw.data(); a.shu = su_.raw.data(); a.sh_row_bytes = sg_.rb; a.sh_sc_g = 0.5f; a.sh_sc_u = 0.7f;
            a.F = F; a.K = K; a.sc_g = scg.data(); a.sc_u = scu.data(); a.topk = TOPK; a.nmax = kWinMax; a.sel = sel.data();
            a.x = xa.data(); a.x_stride = K / 32; a.act = act.data(); a.n_dev = &n;
            exp_gate_up_emu(f.type, a, tt);
            ExpDownArgs b{};
            b.d = d.raw.data(); b.row_bytes = d.rb; b.exp_bytes = d.rb * E; b.E = E; b.F = F;
            b.shd = sd_.raw.data(); b.sh_row_bytes = sd_.rb; b.sh_sc = 0.9f;
            b.sc = scd.data(); b.topk = TOPK; b.nmax = kWinMax; b.sel = sel.data(); b.wsel = wsel.data(); b.sg = mode ? nullptr : sgv.data();
            b.act = act.data(); b.yd = yd.data(); b.cnt = cnt.data(); b.n_dev = &n;
            if (mode == 0) { b.X = X.data(); b.X_stride = HC * E; b.inj = inj.data(); b.inj_stride = HC; b.HC = HC; }
            else { b.y = y.data(); b.y_stride = E; }
            exp_down_emu(f.type, b, tt);
            std::vector<A8g> act_n(act.begin(), act.begin() + (size_t) n * (TOPK + 1) * F / 32);
            std::printf("experts   %-7s %s n=%-2d %s %016llx\n", f.name.c_str(), tt ? "T" : "P", n, mode ? "store " : "inject",
                        (unsigned long long) hv(cnt, hv(mode ? y : X, hv(act_n))));
        }
}

static void g_gdn(int grouped) {
    const int S = kGdnS, HK = 2, HV = 4, CDW = 2 * HK * S + HV * S;
    const auto cv = randv((size_t) kWinMax * CDW, 91), ba = randv((size_t) kWinMax * 2 * HV, 92), z = randv((size_t) kWinMax * HV * S, 93);
    const auto dt = randv(HV, 94, 0.5f), al = randv(HV, 95, 0.5f), st0 = randv((size_t) HV * S * S, 96, 0.05f);
    std::vector<float> A(HV), nw(S, 1.1f);
    for (int i = 0; i < HV; ++i) A[i] = -std::exp(al[i]);
    for (int mode = 0; mode < 3; ++mode)
        for (int n : {16, 4}) {
            std::vector<float> st = st0, o((size_t) kWinMax * HV * S, -7);
            std::vector<int> cnt(HV, 0);
            A8g zz{}; std::memset(&zz, 0x5a, sizeof zz);
            std::vector<A8g> oq((size_t) kWinMax * HV * S / 32, zz);
            GdnArgs p{st.data(), cv.data(), CDW, ba.data(), 2 * HV, dt.data(), A.data(), o.data(), HV * S, z.data(), HV * S, nw.data(),
                      oq.data(), HV * S / 32, cnt.data(), mode == 1, HK, HV, grouped, 1e-6f, &n};
            auto go = [&](auto kern) { tlm_emu::launch(tlm_emu::dim(HV, 4), tlm_emu::dim(128), 0, [&] { kern(p); }); };
            if (mode == 0) go(k_gdn<true, false>); else if (mode == 1) go(k_gdn<true, true>); else go(k_gdn<false, true>);
            std::printf("gdn       g%d mode %d n=%-2d %016llx\n", grouped, mode, n, (unsigned long long) hv(oq, hv(o, hv(st))));
        }
}

static void g_attn_prep() {
    const int HD = 256, NH = 4, NKV = 2, NROT = 64, cells = 40;
    const int64_t hb = kv_row_bytes(KV_F16, HD), cell = hb * NKV;
    const auto qg = randv((size_t) kWinMax * NH * 2 * HD, 74), kk = randv((size_t) kWinMax * NKV * HD, 75), vv = randv((size_t) kWinMax * NKV * HD, 76);
    std::vector<float> qn(HD, 1.1f), kn(HD, 0.9f);
    std::vector<int> pos(kWinMax);
    for (int c = 0; c < kWinMax; ++c) pos[c] = 9 + c;
    for (int n : {16, 6}) {
        std::vector<float> qb((size_t) kWinMax * NH * HD, -7);
        std::vector<uint8_t> kc((size_t) cells * cell, 0), vc((size_t) cells * cell, 0);
        AttnPrepArgs a{};
        a.qg = qg.data(); a.qg_stride = NH * 2 * HD; a.gated = 1; a.kk = kk.data(); a.kk_stride = NKV * HD; a.vv = vv.data(); a.vv_stride = NKV * HD;
        a.q_norm = qn.data(); a.k_norm = kn.data(); a.k_cache = kc.data(); a.v_cache = vc.data(); a.k_cell = cell; a.v_cell = cell; a.kv_type = KV_F16;
        a.qbuf = qb.data(); a.qbuf_stride = NH * HD; a.n_head = NH; a.n_kv = NKV; a.hd = HD; a.n_rot = NROT;
        a.base = 10000.0f; a.fscale = 1.0f; a.mscale = 1.0f; a.eps = 1e-6f; a.pos = pos.data(); a.n_dev = &n;
        tlm_emu::launch(tlm_emu::dim(NH + NKV, kWinMax), tlm_emu::dim(HD), 0, [&] { k_attn_prep(a); });
        std::printf("attn_prep n=%-2d %016llx\n", n, (unsigned long long) hv(vc, hv(kc, hv(qb))));
    }
}

int main(int argc, char ** argv) {
    const std::string dir = argc > 1 ? argv[1] : "fixtures";
    std::map<std::string, fx::Fixture> fix;
    for (const auto & nm : fx::manifest(dir)) { fx::Fixture f; if (fx::load(dir, nm, f)) fix[nm] = f; }
    if (fix.empty()) { std::printf("no fixtures in %s\n", dir.c_str()); return 2; }
    for (const char * nm : {"Q8_0", "NVFP4", "Q4_K", "Q6_K", "IQ2_XS", "MXFP4", "F16", "BF16"})
        if (fix.count(nm)) { g_wgemv(fix[nm], false); if (nm[0] != 'F' && nm[0] != 'B') g_wgemv(fix[nm], true); }
    for (const char * nm : {"Q8_0", "NVFP4", "Q4_K", "IQ2_XS"})
        if (fix.count(nm)) { g_experts(fix[nm], false); g_experts(fix[nm], true); }
    g_gdn(0);
    g_gdn(1);
    g_attn_prep();
    return 0;
}
