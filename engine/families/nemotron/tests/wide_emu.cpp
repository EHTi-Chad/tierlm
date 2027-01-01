// The kernels at Nemotron 3 Ultra's sizes (8,192 wide, Mamba groups of 2,048, 32 query heads a key/value head, 512 experts), run as written on
// the host emulator (kernels/kemu.h) against double precision; and at the older sizes, bit for bit what the narrower builds give.
// One argument picks a part (norm, router, attn, mamba), none runs all.  clang++ -std=c++17 -O2 -ffp-contract=off wide_emu.cpp
#define TLM_HOST_EMU 1
#include "../../../kernels/glue.h"
#include "../../../kernels/attn.cuh"
#include "../../../kernels/gdn.cuh"
#include "../nm_kernels.cuh"
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>
using namespace tlm;
using namespace tlm::q4x;
using VF = std::vector<float>;
static int bad = 0;
static VF rnd(size_t n, unsigned seed, float s = 1.0f, float m = 0.0f) { std::mt19937 g(seed); std::normal_distribution<float> d(m, s); VF v(n); for (float & x : v) x = d(g); return v; }
static void say(const char * what, double err, double tol) { const bool ok = err <= tol; std::printf("%-58s %.2e (at most %.0e) %s\n", what, err, tol, ok ? "ok" : "WRONG"); if (!ok) ++bad; std::fflush(stdout); }
static void same(const char * what, bool ok) { std::printf("%-58s %s\n", what, ok ? "the same bits" : "DIFFERENT"); if (!ok) ++bad; std::fflush(stdout); }
template <class T> static bool eq(const std::vector<T> & a, const std::vector<T> & b) { return a.size() == b.size() && !std::memcmp(a.data(), b.data(), a.size() * sizeof(T)); }
static float unq(const A8g & a, int i) { return a.d * (float) a.q[i]; }
// how far past the 8-bit rounding itself (half a step of the block's own scale) a number lies
static double past(const A8g & a, int i, double y) { return std::max(0.0, std::fabs(unq(a, i) - y) - 0.5 * a.d); }
constexpr int N = 3;                                // tokens
static int n_dev = N;
static const float one = 1.0f;

template <int PER> static void norm_run(int E, const VF & x, const VF & w, VF & out, std::vector<A8g> & q) {
    NcNormArgs a; std::memset((void *) &a, 0, sizeof a);
    a.j[0] = {x.data(), E, 1, &one, w.data(), nullptr, out.data(), E, q.data(), E / 32}; a.E = E; a.eps = 1e-5f; a.n_dev = &n_dev;
    tlm_emu::launch(tlm_emu::dim(1, 16), tlm_emu::dim(256), 0, [&] { k_nc_norm<1, PER>(a); });
}
template <int PER> static void turn_run(int E, VF & X, const VF & ya, const VF & yb, const VF & w, VF & out, std::vector<A8g> & q) {
    NcWriteArgs p; std::memset((void *) &p, 0, sizeof p);
    p.X = X.data(); p.E = E; p.ya = ya.data(); p.yb = yb.data(); p.ys = E; p.w = &one; p.m = &one; p.nj = 1; p.eps = 1e-5f; p.n_dev = &n_dev;
    p.j[0] = {X.data(), E, 1, &one, w.data(), nullptr, out.data(), E, q.data(), E / 32};
    tlm_emu::launch(tlm_emu::dim(16), tlm_emu::dim(256), 0, [&] { k_nc_turn<1, PER>(p); });
}
static void norm_err(const char * what, int E, const VF & x, const VF & w, const VF & out, const std::vector<A8g> & q) {
    double e = 0, eq8 = 0;
    for (int c = 0; c < N; ++c) {
        double ss = 0; for (int i = 0; i < E; ++i) ss += (double) x[(size_t) c * E + i] * x[(size_t) c * E + i];
        const double sc = 1 / std::sqrt(ss / E + 1e-5);
        for (int i = 0; i < E; ++i) { const double y = x[(size_t) c * E + i] * sc * w[i]; e = std::max(e, std::fabs(out[(size_t) c * E + i] - y)); eq8 = std::max(eq8, past(q[((size_t) c * E + i) / 32], i % 32, y)); }
    }
    say(what, e, 2e-5); say("    its 8-bit blocks, past their rounding", eq8, 2e-5);
    bool kept = true; for (size_t i = (size_t) N * E; i < out.size(); ++i) kept &= out[i] == -7.0f;
    same("    nothing written past the tokens", kept);
}
static void test_norm() {
    const int E = 8192;
    const VF x = rnd((size_t) 16 * E, 1, 3), w = rnd(E, 2, 0.2f, 1), ya = rnd((size_t) 16 * E, 3), yb = rnd((size_t) 16 * E, 4);
    VF o((size_t) 16 * E, -7.0f); std::vector<A8g> q((size_t) 16 * E / 32);
    norm_run<32>(E, x, w, o, q); norm_err("norm, 8192 wide", E, x, w, o, q);
    VF X = x, want = x; for (size_t i = 0; i < (size_t) N * E; ++i) want[i] = (float) ((double) ya[i] + yb[i] + x[i]);
    std::fill(o.begin(), o.end(), -7.0f); turn_run<32>(E, X, ya, yb, w, o, q);
    double e = 0; for (size_t i = 0; i < X.size(); ++i) e = std::max(e, (double) std::fabs(X[i] - want[i]));
    say("stream after a block, 8192 wide", e, 3e-6); norm_err("the next block's norm in the same launch", E, X, w, o, q);
    for (int e4 : {4096, 2048}) {
        VF a((size_t) 16 * e4, -7.0f), b = a, Xa = x, Xb = x; std::vector<A8g> qa((size_t) 16 * e4 / 32), qb = qa;
        std::memset((void *) qa.data(), 0, qa.size() * sizeof(A8g)); std::memset((void *) qb.data(), 0, qb.size() * sizeof(A8g));
        norm_run<16>(e4, x, w, a, qa); norm_run<32>(e4, x, w, b, qb); same("norm at an older width, both builds", eq(a, b) && eq(qa, qb));
        turn_run<16>(e4, Xa, ya, yb, w, a, qa); turn_run<32>(e4, Xb, ya, yb, w, b, qb); same("stream at an older width, both builds", eq(a, b) && eq(qa, qb) && eq(Xa, Xb));
    }
}

struct Rt { VF logits; std::vector<int> sel; VF wsel; };
template <int PER> static Rt router_run(int K, int NE, const VF & w, const VF & h, const VF & bias) {
    const int TK = 22; Rt r; r.logits.assign((size_t) 16 * (NE + 1), 0); r.sel.assign(16 * TK, -1); r.wsel.assign(16 * TK, 0); int cnt = 0;
    RouterArgs a; std::memset((void *) &a, 0, sizeof a);
    a.w = (const uint8_t *) w.data(); a.row_bytes = (int64_t) K * 4; a.h = h.data(); a.h_stride = K; a.ne = NE; a.k = K; a.topk = TK; a.mode = RT_SIGMOID; a.renorm = 1; a.bias = bias.data(); a.wscale = 5.0f;
    a.logits = r.logits.data(); a.cnt = &cnt; a.sel = r.sel.data(); a.wsel = r.wsel.data(); a.n_dev = &n_dev;
    tlm_emu::launch(tlm_emu::dim((unsigned) router_x_blocks(a)), tlm_emu::dim(kRxThreads), 0, [&] { k_router_x<T_F32, PER, false, kTopkWide>(a); });
    if (cnt) { std::printf("the router's counter isn't back at 0\n"); ++bad; }
    return r;
}
static void test_router() {
    const int K = 8192, NE = 512, TK = 22;
    const VF w = rnd((size_t) K * NE, 11, 0.015f), h = rnd((size_t) 16 * K, 12), bias = rnd(NE, 13, 0.05f);
    auto picks = [&](const Rt & r, const char * what) {
        int wrong = 0; double ew = 0;
        for (int c = 0; c < N; ++c) {
            std::vector<std::pair<double, int>> s; std::vector<double> p(NE);
            for (int e = 0; e < NE; ++e) { double v = 0; for (int i = 0; i < K; ++i) v += (double) w[(size_t) e * K + i] * h[(size_t) c * K + i]; p[e] = 1 / (1 + std::exp(-v)); s.push_back({-(p[e] + bias[e]), e}); }
            std::sort(s.begin(), s.end()); double sum = 0; for (int k = 0; k < TK; ++k) sum += p[s[k].second];
            for (int k = 0; k < TK; ++k) {
                int at = -1; for (int j = 0; j < TK; ++j) if (r.sel[(size_t) c * TK + j] == s[k].second) at = j;
                if (at < 0) ++wrong; else ew = std::max(ew, std::fabs(r.wsel[(size_t) c * TK + at] - p[s[k].second] / sum * 5.0));
            }
        }
        std::printf("%-58s %d of %d experts wrong, weights off by %.1e\n", what, wrong, N * TK, ew); return wrong || ew > 1e-5;
    };
    if (picks(router_run<32>(K, NE, w, h, bias), "router, 8192 wide, 22 of 512")) { ++bad; std::printf("WRONG\n"); }
    if (!picks(router_run<16>(K, NE, w, h, bias), "    (the build before: must be wrong)")) { ++bad; std::printf("THE TEST DOESN'T SEE THE OLD FAULT\n"); }
    const Rt a = router_run<16>(4096, NE, w, h, bias), b = router_run<32>(4096, NE, w, h, bias);
    same("router at 4096, both builds", eq(a.logits, b.logits) && eq(a.sel, b.sel) && eq(a.wsel, b.wsel));
}

template <int KV, int GM> static VF attn_run(int NH, int NKV, int p0, const VF & q, const std::vector<uint8_t> & kc, const std::vector<uint8_t> & vc, int64_t cell) {
    constexpr int HD = 128; std::vector<int> pos(16); for (int c = 0; c < 16; ++c) pos[c] = p0 + c;
    VF po((size_t) 16 * NH * kAttSplit * HD), pm((size_t) 16 * NH * kAttSplit), pl = pm, o((size_t) 16 * NH * HD, -7.0f); std::vector<A8g> oq((size_t) 16 * NH * HD / 32);
    AttArgs t; std::memset((void *) &t, 0, sizeof t);
    t.q = q.data(); t.q_stride = NH * HD; t.k_cache = kc.data(); t.v_cache = vc.data(); t.k_cell = t.v_cell = cell; t.part_o = po.data(); t.part_m = pm.data(); t.part_l = pl.data();
    t.n_head = NH; t.n_kv = NKV; t.scale = 1.0f / std::sqrt((float) HD); t.R = 1; t.pos = pos.data(); t.n_dev = &n_dev; t.split = kAttSplit;
    tlm_emu::launch(tlm_emu::dim((unsigned) NKV, kAttSplit, 16), tlm_emu::dim(256), 0, [&] { k_attn<HD, KV, GM>(t); });
    AttCombArgs cb; std::memset((void *) &cb, 0, sizeof cb);
    cb.part_o = po.data(); cb.part_m = pm.data(); cb.part_l = pl.data(); cb.o = o.data(); cb.o_stride = NH * HD; cb.oq = oq.data(); cb.oq_stride = NH * HD / 32; cb.n_head = NH; cb.hd = HD; cb.n_dev = &n_dev; cb.split = kAttSplit;
    tlm_emu::launch(tlm_emu::dim((unsigned) NH, 16), tlm_emu::dim(HD), 0, [&] { k_attn_comb(cb); });
    return o;
}
template <int KV> static void attn_kv(const char * nm) {
    constexpr int HD = 128; const int p0 = 150, cells = p0 + 16; const int64_t hb = kv_row_bytes(KV, HD), cell = 2 * hb;
    std::vector<uint8_t> kc((size_t) cells * cell), vc = kc; const VF kr = rnd((size_t) cells * 2 * HD, 21), vr = rnd((size_t) cells * 2 * HD, 22), q = rnd((size_t) 16 * 64 * HD, 23, 1.5f);
    for (int which = 0; which < 2; ++which) for (size_t r = 0; r < (size_t) cells * 2; ++r) for (int b = 0; b < HD / 32; ++b) {
        const float * s = &(which ? vr : kr)[r * HD + 32 * b]; uint8_t * d = &(which ? vc : kc)[r * hb];
        if (KV == KV_F16) for (int i = 0; i < 32; ++i) { const uint16_t x = f2h_bits(s[i]); std::memcpy(d + 2 * (32 * b + i), &x, 2); }
        else { float m = 0; for (int i = 0; i < 32; ++i) m = std::max(m, std::fabs(s[i])); const uint16_t x = f2h_bits(m / 127); std::memcpy(d + 34 * b, &x, 2); for (int i = 0; i < 32; ++i) d[34 * b + 2 + i] = (uint8_t) (int8_t) std::lround(s[i] * 127 / m); }
    }
    const VF o = attn_run<KV, 32>(64, 2, p0, q, kc, vc, cell); double e = 0;
    for (int c = 0; c < N; ++c) for (int h = 0; h < 64; ++h) {
        const int g = h / 32, L = p0 + c + 1; std::vector<double> s(L), y(HD); double mx = -1e300, l = 0;
        for (int p = 0; p < L; ++p) { double d = 0; for (int i = 0; i < HD; ++i) d += (double) q[((size_t) c * 64 + h) * HD + i] * kv_get(KV, &kc[(size_t) p * cell + g * hb], i); s[p] = d / std::sqrt((double) HD); mx = std::max(mx, s[p]); }
        for (int p = 0; p < L; ++p) { s[p] = std::exp(s[p] - mx); l += s[p]; for (int i = 0; i < HD; ++i) y[i] += s[p] * kv_get(KV, &vc[(size_t) p * cell + g * hb], i); }
        for (int i = 0; i < HD; ++i) e = std::max(e, std::fabs(o[((size_t) c * 64 + h) * HD + i] - y[i] / l));
    }
    char t[80]; std::snprintf(t, sizeof t, "attention, 64 heads on 2 key heads, %s", nm); say(t, e, 2e-5);
    same("attention with 16 a key head, both builds", eq(attn_run<KV, 16>(32, 2, p0, q, kc, vc, cell), attn_run<KV, 32>(32, 2, p0, q, kc, vc, cell)));
}

struct Mb { VF state, conv, cv, o; std::vector<A8g> oq; std::vector<int> cnt; };
template <int NN> static Mb mamba_run(int H, int G, const VF & st0, const VF & raw, int rs, const VF & z, const VF & dt, const VF & cw, const VF & cb, const VF & cs, const VF & db, const VF & A, const VF & D, const VF & w) {
    const int DI = H * 64, CD = DI + 2 * G * 128; Mb r; r.state = st0; r.conv = cs; r.cv.assign((size_t) 16 * CD, 0); r.o.assign((size_t) 16 * DI, 0); r.oq.resize((size_t) 16 * DI / 32); std::memset((void *) r.oq.data(), 0, r.oq.size() * sizeof(A8g)); r.cnt.assign(G, 0);
    NmArgs a; std::memset((void *) &a, 0, sizeof a);
    a.state = r.state.data(); a.raw = raw.data(); a.raw_stride = rs; a.z = z.data(); a.z_stride = DI; a.dt = dt.data(); a.dt_stride = H; a.conv_w = cw.data(); a.conv_b = cb.data(); a.conv_state = r.conv.data(); a.conv_next = r.conv.data();
    a.cv = r.cv.data(); a.cv_stride = CD; a.dt_b = db.data(); a.A = A.data(); a.D = D.data(); a.w = w.data(); a.o = r.o.data(); a.o_stride = DI; a.oq = r.oq.data(); a.oq_stride = DI / 32; a.cnt = r.cnt.data(); a.H = H; a.G = G; a.kc = 4; a.eps = 1e-5f; a.n_dev = &n_dev;
    tlm_emu::launch(tlm_emu::dim((unsigned) H, 2), tlm_emu::dim(128), 0, [&] { k_nm_mamba<true, NN>(a); });
    return r;
}
static void test_mamba() {
    const int H = 256, G = 8, S = 128, DI = H * 64, CD = DI + 2 * G * S;
    const VF st = rnd((size_t) H * 64 * S, 31, 0.3f), raw = rnd((size_t) 16 * CD, 32), z = rnd((size_t) 16 * DI, 33), dt = rnd((size_t) 16 * H, 34), cw = rnd((size_t) CD * 4, 35, 0.5f), cb = rnd(CD, 36, 0.2f), cs = rnd((size_t) CD * 3, 37), db = rnd(H, 38, 0.5f, -1), D = rnd(H, 40, 0.2f, 1), w = rnd(DI, 41, 0.2f, 1);
    VF A = rnd(H, 39, 0.5f, 2); for (float & x : A) x = -std::fabs(x);
    const Mb r = mamba_run<16>(H, G, st, raw, CD, z, dt, cw, cb, cs, db, A, D, w);
    auto silu = [](double x) { return x / (1 + std::exp(-x)); };
    auto cv = [&](int c, int ch) { double t = cb[ch]; for (int j = 0; j < 4; ++j) { const int s = c - 3 + j; t += (double) cw[(size_t) ch * 4 + j] * (s < 0 ? cs[(size_t) ch * 3 + 3 + s] : raw[(size_t) s * CD + ch]); } return silu(t); };
    std::vector<double> M(st.begin(), st.end()); double eo = 0, eq8 = 0, es = 0, ec = 0;
    for (int c = 0; c < N; ++c) {
        std::vector<double> y(DI), B((size_t) 2 * G * S); for (int i = 0; i < 2 * G * S; ++i) B[i] = cv(c, DI + i);
        for (int h = 0; h < H; ++h) {
            const int g = h / (H / G); const double d = std::log1p(std::exp((double) dt[(size_t) c * H + h] + db[h])), eg = std::exp(d * A[h]);
            for (int j = 0; j < 64; ++j) { const double x = cv(c, h * 64 + j); double v = 0; double * m = &M[((size_t) h * 64 + j) * S]; for (int s = 0; s < S; ++s) { m[s] = m[s] * eg + d * x * B[(size_t) g * S + s]; v += m[s] * B[(size_t) (G + g) * S + s]; } y[h * 64 + j] = v + D[h] * x; }
        }
        for (int i = 0; i < DI; ++i) eo = std::max(eo, std::fabs(r.o[(size_t) c * DI + i] - y[i]));
        for (int g = 0; g < G; ++g) { const int len = DI / G; double ss = 0; for (int i = g * len; i < (g + 1) * len; ++i) { y[i] *= silu(z[(size_t) c * DI + i]); ss += y[i] * y[i]; }
            for (int i = g * len; i < (g + 1) * len; ++i) eq8 = std::max(eq8, past(r.oq[((size_t) c * DI + i) / 32], i % 32, y[i] / std::sqrt(ss / len + 1e-5) * w[i])); }
    }
    for (size_t i = 0; i < M.size(); ++i) es = std::max(es, std::fabs(r.state[i] - M[i]));
    for (int ch = 0; ch < CD; ++ch) for (int k = 0; k < 3; ++k) ec = std::max(ec, (double) std::fabs(r.conv[(size_t) ch * 3 + k] - raw[(size_t) k * CD + ch]));
    say("Mamba, 256 heads in groups of 2048: its products", eo, 2e-4); say("    the group norm's 8-bit blocks, past their rounding", eq8, 2e-5); say("    the memory kept", es, 2e-5); say("    the convolution's inputs kept", ec, 0);
    same("    counters back at 0", eq(r.cnt, std::vector<int>(G, 0)));
    const Mb a = mamba_run<8>(64, 8, st, raw, CD, z, dt, cw, cb, cs, db, A, D, w), b = mamba_run<16>(64, 8, st, raw, CD, z, dt, cw, cb, cs, db, A, D, w);
    same("Mamba with groups of 512, both builds", eq(a.o, b.o) && eq(a.oq, b.oq) && eq(a.state, b.state) && eq(a.conv, b.conv));
}
int main(int argc, char ** argv) {
    auto on = [&](const char * p) { return argc < 2 || !std::strcmp(argv[1], p); };
    if (on("norm")) test_norm();
    if (on("router")) test_router();
    if (on("attn")) { attn_kv<KV_F16>("f16"); attn_kv<KV_Q8_0>("q8_0"); }
    if (on("mamba")) test_mamba();
    std::printf(bad ? "%d WRONG\n" : "all right\n", bad);
    return bad != 0;
}
