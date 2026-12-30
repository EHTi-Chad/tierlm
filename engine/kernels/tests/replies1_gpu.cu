// Two changes to a reply's check, on a card beside today's kernels, at Qwen4-35B-A3B's shapes with made-up weights. replies1_gpu.bat OUTDIR
//   experts: half-size items (k_xp_gate_up_h, k_xp_down_h) against k_xp_gate_up, k_xp_down: every output bit, windows of 1 to 16 tokens, then times;
//   attention's input: one launch (attn_in.cuh) against k_wq8_tc2 and k_wgemv_epi: every output bit, then times.
// All of it from VRAM. Arguments: [repeats = 400] [seed = 3]
#include "mma_rows.cuh"
#include "../wexp_pipe.cuh"
#include "../attn_in.cuh"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <random>
#include <vector>
using namespace tlm;
#define CK(x) do { const cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::printf("%s: %s\n", #x, cudaGetErrorString(e_)); std::exit(1); } } while (0)
template <class T> static T * dev(size_t n, const T * from = nullptr) { void * p; CK(cudaMalloc(&p, n * sizeof(T))); if (from) CK(cudaMemcpy(p, from, n * sizeof(T), cudaMemcpyHostToDevice)); else CK(cudaMemset(p, 0, n * sizeof(T))); return (T *) p; }
template <class T> static std::vector<T> host(const T * d, size_t n) { std::vector<T> v(n); CK(cudaMemcpy(v.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost)); return v; }
static std::mt19937 rng;
static uint16_t f16_of(float f) { return __half_raw(__float2half_rn(f)).x; }
static void q8_rows(std::vector<uint8_t> & v, size_t rows, int k) {
    v.resize(rows * (k / 32) * 34);
    for (size_t b = 0; b < v.size() / 34; ++b) { const uint16_t h = f16_of(0.0005f + 1e-6f * (rng() % 1000)); std::memcpy(&v[b * 34], &h, 2); for (int i = 0; i < 32; ++i) v[b * 34 + 2 + i] = (uint8_t) (int8_t) ((int) (rng() % 255) - 127); }
}
static double ms(const std::function<void()> & f, cudaStream_t st) { CK(cudaStreamSynchronize(st)); const auto t = std::chrono::steady_clock::now(); f(); CK(cudaStreamSynchronize(st)); return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count(); }

int main(int argc, char ** argv) {
    const int reps = argc > 1 ? std::atoi(argv[1]) : 400; rng.seed(argc > 2 ? std::atoi(argv[2]) : 3);
    int cc = 0, sms = 0, bad = 0; CK(cudaDeviceGetAttribute(&cc, cudaDevAttrComputeCapabilityMajor, 0)); CK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0));
    cudaStream_t st; CK(cudaStreamCreate(&st));
    const int E = 2048, F = 512, K = 8, NE = 96, HC = 4, W = 16, SETS = 32;
    std::normal_distribution<float> nd;
    // ---- experts
    const size_t gb = (size_t) E / 64 * 36, db = (size_t) F / 64 * 36;
    auto fp4 = [&](size_t bytes) { std::vector<uint8_t> v(bytes); for (size_t i = 0; i < bytes; ++i) v[i] = i % 36 < 4 ? (uint8_t) (40 + rng() % 40) : (uint8_t) rng(); return v; };
    const auto g = fp4(NE * F * gb), u = fp4(NE * F * gb), d = fp4(NE * E * db);
    std::vector<uint8_t> sg, su, sd; q8_rows(sg, F, E); q8_rows(su, F, E); q8_rows(sd, E, F);
    std::vector<float> sc(NE), x((size_t) W * E), inj((size_t) W * HC, 0.7f), raw(W, 0.3f); for (float & v : sc) v = 0.01f + 0.001f * (rng() % 10); for (float & v : x) v = nd(rng);
    XpGuArgs a; XpDownArgs b; std::memset(&a, 0, sizeof a); std::memset(&b, 0, sizeof b);
    int * nd_ = dev<int>(1);
    a.e.g = dev(g.size(), g.data()); a.e.u = dev(u.size(), u.data()); a.e.g_row_bytes = a.e.u_row_bytes = gb; a.e.g_exp_bytes = a.e.u_exp_bytes = F * gb;
    a.e.sc_g = a.e.sc_u = b.e.sc = dev(NE, sc.data()); a.e.shg = dev(sg.size(), sg.data()); a.e.shu = dev(su.size(), su.data()); a.e.sh_row_bytes = E / 32 * 34; a.e.sh_sc_g = a.e.sh_sc_u = 1;
    a.e.F = F; a.e.K = E; a.e.topk = K; a.e.n_dev = nd_; a.sh = b.sh = XP_SH_Q8; a.xf = dev(x.size(), x.data()); a.xf_stride = E;
    const size_t HN = (size_t) W * (K + 1) * F, XN = (size_t) W * HC * E;
    uint16_t * h = dev<uint16_t>(HN); a.h = h; a.h_stride = F; b.h = h; b.h_stride = F;
    b.e.d = dev(d.size(), d.data()); b.e.row_bytes = db; b.e.exp_bytes = E * db; b.e.shd = dev(sd.size(), sd.data()); b.e.sh_row_bytes = F / 32 * 34; b.e.sh_sc = 1;
    b.e.E = E; b.e.F = F; b.e.topk = K; b.e.sg = dev(raw.size(), raw.data()); b.e.yd = dev<float>((size_t) W * (K + 1) * E); b.e.cnt = dev<int>(E / 16);
    float * X = dev<float>(XN); b.e.X = X; b.e.X_stride = (int64_t) HC * E; b.e.inj = dev(inj.size(), inj.data()); b.e.inj_stride = HC; b.e.HC = HC; b.e.n_dev = nd_;
    std::vector<float> wv((size_t) W * K); for (float & v : wv) v = 0.05f + 0.01f * (rng() % 20); b.e.wsel = dev(wv.size(), wv.data());
    const size_t PI = router_plan_ints(K);
    int fit[2][2];
    auto fits = [&](const void * f, size_t sm, int th) { int v = 0; CK(cudaFuncSetAttribute(f, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) sm)); CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&v, f, th, sm)); return v; };
    fit[0][0] = fits((const void *) k_xp_gate_up, xp_gu_smem(), 256); fit[0][1] = fits((const void *) k_xp_down, xp_down_smem(), 256);
    fit[1][0] = fits((const void *) k_xp_gate_up_h, xp_gu_smem(true), 128); fit[1][1] = fits((const void *) k_xp_down_h, xp_down_smem(true), 128);
    std::printf("%d SMs; blocks an SM: gate/up %d, half-size %d; down %d, half-size %d (%d stages)\n", sms, fit[0][0], fit[1][0], fit[0][1], fit[1][1], TLM_XPH_NS);
    auto gu = [&](int H) { a.e.nmax = b.e.nmax = a.e.nmax; const dim3 gr((unsigned) xp_gu_grid(a, fit[H][0] * sms, H));
        CK(H ? tlm_launch(k_xp_gate_up_h, gr, dim3(128), xp_gu_smem(true), st, true, cc, a) : tlm_launch(k_xp_gate_up, gr, dim3(256), xp_gu_smem(), st, true, cc, a)); };
    auto dn = [&](int H) { const dim3 gr((unsigned) xp_down_grid(b, fit[H][1] * sms, H));
        CK(H ? tlm_launch(k_xp_down_h, gr, dim3(128), xp_down_smem(true), st, true, cc, b) : tlm_launch(k_xp_down, gr, dim3(256), xp_down_smem(), st, true, cc, b)); };
    for (int n : {1, 2, 3, 4, 5, 6, 8, 11, 16}) {
        std::vector<int> plans(PI * SETS, 0);
        for (int s = 0; s < SETS; ++s) {
            std::vector<std::vector<std::pair<int, int>>> by(NE); std::vector<int> order;
            for (int c = 0; c < n; ++c) { std::vector<int> e(NE); for (int i = 0; i < NE; ++i) e[i] = i; std::shuffle(e.begin(), e.end(), rng);
                if (c && rng() % 2) e[0] = order[rng() % order.size()];          // (some shared between tokens)
                std::vector<int> pick; for (int v : e) if ((int) pick.size() < K && std::find(pick.begin(), pick.end(), v) == pick.end()) pick.push_back(v);
                for (int j = 0; j < K; ++j) { if (by[pick[j]].empty()) order.push_back(pick[j]); by[pick[j]].push_back({c, j}); } }
            int * p = &plans[PI * s]; p[0] = (int) order.size();
            for (size_t i = 0; i < order.size(); ++i) { int * o = p + 1 + i * kPlanInts; const auto & m = by[order[i]]; o[0] = order[i]; o[1] = (int) m.size(); for (size_t t = 0; t < m.size(); ++t) { o[2 + t] = m[t].first; o[2 + kWinMax + t] = m[t].second; } }
        }
        int * dp = dev(plans.size(), plans.data()); CK(cudaMemcpy(nd_, &n, 4, cudaMemcpyHostToDevice)); a.e.nmax = b.e.nmax = n;
        if (n == 1 && !xp_ok(T_NVFP4, T_NVFP4, [&] { XpGuArgs t = a; t.e.plan = dp; return t; }(), [&] { XpDownArgs t = b; t.e.plan = dp; return t; }())) { std::printf("the shapes aren't the pipeline's\n"); return 1; }
        long diff = 0;
        for (int s = 0; s < SETS; ++s) {
            std::vector<uint16_t> hh[2]; std::vector<float> xx[2]; std::vector<int> cn;
            for (int H = 0; H < 2; ++H) { a.e.plan = b.e.plan = dp + PI * s; CK(cudaMemset(h, 0, HN * 2)); CK(cudaMemset(X, 0, XN * 4)); gu(H); dn(H); CK(cudaStreamSynchronize(st)); hh[H] = host(h, HN); xx[H] = host(X, XN); cn = host(b.e.cnt, E / 16); for (int v : cn) diff += v != 0; }
            for (size_t i = 0; i < HN; ++i) diff += hh[0][i] != hh[1][i];
            for (size_t i = 0; i < XN; ++i) diff += std::memcmp(&xx[0][i], &xx[1][i], 4) != 0;
            double sum = 0; for (float v : xx[0]) sum += std::fabs(v); if (!(sum > 0)) ++diff;
        }
        bad += diff != 0;
        double t[2][3] = {{1e9, 1e9, 1e9}, {1e9, 1e9, 1e9}};
        for (int r = 0; r < 6; ++r) for (int q = 0; q < 2; ++q) { const int H = (r + q) & 1; for (int w = 0; w < 3; ++w)
            t[H][w] = std::min(t[H][w], ms([&] { for (int i = 0; i < reps; ++i) { a.e.plan = b.e.plan = dp + PI * (i % SETS); if (w != 1) gu(H); if (w != 0) dn(H); } }, st) * 1000 / reps); }
        std::printf("experts, %2d tokens: %s; us a layer, best of 6: gate/up %.2f -> %.2f, down %.2f -> %.2f, both %.2f -> %.2f\n", n, diff ? "DIFFERENT" : "the same bits", t[0][0], t[1][0], t[0][1], t[1][1], t[0][2], t[1][2]);
        CK(cudaFree(dp));
    }
    // ---- attention's input products
    const int LAY = 6;                                          // (layers' worth of weights, so they don't all sit in the card's cache)
    std::vector<uint8_t> qk; q8_rows(qk, (size_t) LAY * 9216, E); uint8_t * wq = dev(qk.size(), qk.data());
    std::vector<uint16_t> bf((size_t) LAY * 640 * E); for (auto & v : bf) { const float f = 0.03f * nd(rng); uint32_t w; std::memcpy(&w, &f, 4); v = (uint16_t) (w >> 16); } uint16_t * wf_ = dev(bf.size(), bf.data());
    std::vector<A8g> xa((size_t) W * E / 32); for (auto & v : xa) { v.d = 0.01f + 0.001f * (rng() % 10); for (int i = 0; i < 32; ++i) v.q[i] = (int8_t) ((int) (rng() % 255) - 127); }
    const A8g * xq = dev(xa.size(), xa.data());
    const int os[5] = {8192, 512, 512, 512, 128}; float * out[5]; for (int i = 0; i < 5; ++i) out[i] = dev<float>((size_t) W * os[i]);
    const int cap = 9216 / 16 < sms ? 9216 / 16 : sms;
    fits((const void *) k_wq8_tc2<T_Q8_0, true>, wtc2_d2_smem(), 256); fits((const void *) k_attn_in<T_BF16>, wtc2_d2_smem(), 256);
    auto args = [&](int l) { AttnInArgs p; std::memset(&p, 0, sizeof p); const int64_t rb = E / 32 * 34; const uint8_t * w = wq + (size_t) l * 9216 * rb; const uint8_t * v = (const uint8_t *) (wf_ + (size_t) l * 640 * E);
        for (WgemvEpiArgs * e : {&p.q, &p.f}) { e->k = E; e->parts = 1; e->x = xq; e->x_stride = E / 32; e->n_dev = nd_; }
        p.q.nseg = 3; p.q.s[0] = {w, rb, 8192, WE_STORE, out[0], 8192, 1.0f, 0}; p.q.s[1] = {w + 8192 * rb, rb, 512, WE_STORE, out[1], 512, 1.0f, 0}; p.q.s[2] = {w + 8704 * rb, rb, 512, WE_STORE, out[2], 512, 1.0f, 0};
        p.f.nseg = 2; p.f.xf = a.xf; p.f.xf_stride = E; p.f.xf_wide = 1; p.f.early = 1; p.f.s[0] = {v, E * 2, 512, WE_STORE, out[3], 512, 1.0f, 0}; p.f.s[1] = {v + 512 * E * 2, E * 2, 128, WE_STORE, out[4], 128, 1.0f, 0}; return p; };
    auto go = [&](int one, int l) { const AttnInArgs p = args(l);
        if (one) { CK(tlm_launch(k_attn_in<T_BF16>, dim3((unsigned) attn_in_blocks(p, sms)), dim3(256), wtc2_d2_smem(), st, true, cc, p)); return; }
        CK(tlm_launch(k_wq8_tc2<T_Q8_0, true>, dim3((unsigned) cap), dim3(256), wtc2_d2_smem(), st, true, cc, p.q));
        CK(tlm_launch(k_wgemv_epi<T_BF16>, dim3(80), dim3(128), 0, st, true, cc, p.f)); };
    for (int n : {1, 2, 3, 4, 5, 6, 8, 16}) {
        CK(cudaMemcpy(nd_, &n, 4, cudaMemcpyHostToDevice));
        long diff = 0;
        for (int l = 0; l < LAY; ++l) { std::vector<float> r[2][5]; for (int o = 0; o < 2; ++o) { for (int i = 0; i < 5; ++i) CK(cudaMemset(out[i], 0, (size_t) W * os[i] * 4)); go(o, l); CK(cudaStreamSynchronize(st)); for (int i = 0; i < 5; ++i) r[o][i] = host(out[i], (size_t) W * os[i]); }
            for (int i = 0; i < 5; ++i) { double sum = 0; for (size_t j = 0; j < r[0][i].size(); ++j) { diff += std::memcmp(&r[0][i][j], &r[1][i][j], 4) != 0; sum += std::fabs(r[0][i][j]); } if (!(sum > 0)) ++diff; } }
        bad += diff != 0;
        double t[2] = {1e9, 1e9}; for (int r = 0; r < 6; ++r) for (int q = 0; q < 2; ++q) { const int o = (r + q) & 1; t[o] = std::min(t[o], ms([&] { for (int i = 0; i < reps; ++i) go(o, i % LAY); }, st) * 1000 / reps); }
        std::printf("attention in, %2d tokens: %s; us a layer, best of 6: two launches %.2f, one %.2f\n", n, diff ? "DIFFERENT" : "the same bits", t[0], t[1]);
    }
    std::printf(bad ? "FAILED: %d\n" : "all the same\n", bad);
    return bad != 0;
}
