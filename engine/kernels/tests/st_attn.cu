// attn_st.cuh beside today's kernels on a card: dense (k_pf_attn, AMD's of today; attn_r.cuh's), sparse (attn_u.cuh's) and the block scores; every one's distance from
// the exact sums, and the times. Made-up numbers, Qwen4-35B-A3B's shape (16 query heads, 2 key heads of 256) and one of 128. st_attn.bat OUTDIR (NVIDIA: AMD's logic, not AMD's tiles)
#include "../attn_st.cuh"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <random>
#include <set>
#include <vector>
using namespace tlm;
#if defined(TLM_HIP)
#define cudaStreamCreate hipStreamCreate
#endif
static float hh(uint16_t h) { const int e = h >> 10 & 31, m = h & 1023; const float f = e ? std::ldexp(1.0f + m / 1024.0f, e - 15) : std::ldexp((float) m, -24); return h >> 15 ? -f : f; }
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::printf("%s: %s\n", #x, cudaGetErrorString(e_)); exit(1); } } while (0)
static cudaStream_t st; static int bad = 0; static std::mt19937 rng(5);
template <typename T> static T * put(const std::vector<T> & v) { T * d; CK(cudaMalloc((void **) &d, v.size() * sizeof(T))); CK(cudaMemcpy(d, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice)); return d; }
static double ms(const std::function<void()> & f) { double b = 1e9; f(); CK(cudaGetLastError()); CK(cudaStreamSynchronize(st));
    for (int r = 0; r < 4; ++r) { const auto a = std::chrono::steady_clock::now(); for (int i = 0; i < 3; ++i) f(); CK(cudaStreamSynchronize(st)); b = std::min(b, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - a).count() / 3); } return b; }
#if !defined(TLM_HIP)
#define ROOM(k, n) CK(cudaFuncSetAttribute((const void *) k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) (n)))
#else
#define ROOM(k, n) (void) 0
#endif
template <int HD> static void run(int N, int pos0, int NH, int NKV, int win) {
    const int G = NH / NKV, QT = 64 / G, AW = NH * HD, cells = pos0 + N, TOP = 512, R = 4, tiles = (N + QT - 1) / QT;
    std::normal_distribution<float> nd;
    std::vector<float> pool(1 << 20); for (auto & v : pool) v = nd(rng);
    auto P = [&](size_t i, size_t salt) { return pool[(i * 5 + salt * 7919 + i / 3001) & 0xfffff]; };
    std::vector<uint16_t> k((size_t) cells * NKV * HD), v(k.size()); std::vector<float> q((size_t) N * AW), g((size_t) N * 2 * AW); std::vector<int> pos(N);
    for (size_t i = 0; i < k.size(); ++i) { k[i] = f2h_bits(P(i, 1) * 0.5f); v[i] = f2h_bits(P(i, 2)); } for (size_t i = 0; i < q.size(); ++i) q[i] = P(i, 3); for (size_t i = 0; i < g.size(); ++i) g[i] = P(i, 4);
    for (int c = 0; c < N; ++c) pos[c] = pos0 + c;
    // joined lists: each token takes a random half of the finished blocks (at most TOP) and its unfinished one
    const int64_t us = pf_uni_stride(G, TOP); std::vector<int> uni((size_t) tiles * us, 0); std::vector<std::vector<uint8_t>> has(N, std::vector<uint8_t>((size_t) cells / R + 2, 0));
    for (int t = 0; t < tiles; ++t) { int n = 0; int * u = &uni[(size_t) t * us]; const int nbl = (pos0 + std::min(N, (t + 1) * QT) + R - 1) / R; std::vector<int> cnt(QT, 0);
        for (int b = nbl - 1; b >= 0 && 4 + n < us - 4; --b) { unsigned bits = 0; for (int j = 0; j < QT && t * QT + j < N; ++j) { const int c = t * QT + j, nb = (pos[c] + 1) / R; const bool own = b == nb && (pos[c] + 1) % R;
                if (own || (b < nb && cnt[j] < TOP && (b == 0 || (rng() & 1)))) { bits |= 1u << j; has[c][b] = 1; cnt[j] += !own; } } if (bits) u[4 + n++] = b << 8 | (int) bits; }
        while (n % 4) u[4 + n++] = 0; u[0] = n; }
    const size_t oqn = (size_t) N * AW / 32; A8g * oq; CK(cudaMalloc((void **) &oq, oqn * sizeof(A8g)));
    UniAttArgs a; std::memset(&a, 0, sizeof a); a.a.q = put(q); a.a.q_stride = AW; a.a.k_cache = (const uint8_t *) put(k); a.a.v_cache = (const uint8_t *) put(v); a.a.k_cell = a.a.v_cell = (int64_t) NKV * HD * 2;
    a.a.qg = put(g); a.a.qg_stride = 2 * AW; a.a.oq = oq; a.a.oq_stride = AW / 32; a.a.n_head = NH; a.a.n_kv = NKV; a.a.N = N; a.a.scale = 1.0f / std::sqrt((float) HD); a.a.pos = put(pos); a.a.win = win;
    a.uni = put(uni); a.uni_stride = us; a.cells = cells; CK(cudaDeviceSynchronize());
    // the exact answers, a sample of rows
    struct Row { int c, h; std::vector<double> d, s; }; std::vector<Row> want; std::set<int> cs = {0, std::min(1, N - 1), N / 3, std::min(N / 2 + 1, N - 1), N - 1};
    for (int c : cs) for (int h : {0, NH / 2 + 1, NH - 1}) { Row r{c, h, std::vector<double>(HD), std::vector<double>(HD)}; for (int sp = 0; sp < 2; ++sp) { double m = -1e300; std::vector<double> s(pos[c] + 1);
            for (int i = 0; i <= pos[c]; ++i) { double x = 0; for (int d = 0; d < HD; ++d) x += (double) q[((size_t) c * NH + h) * HD + d] * hh(k[((size_t) i * NKV + h / G) * HD + d]); const bool see = sp ? has[c][i / R] != 0 : !win || pos[c] - i < win; s[i] = see ? x * a.a.scale : -1e300; m = std::max(m, s[i]); }
            double l = 0; std::vector<double> & o = sp ? r.s : r.d; for (int i = 0; i <= pos[c]; ++i) { if (s[i] <= -1e299) continue; const double w = std::exp(s[i] - m); l += w; for (int d = 0; d < HD; ++d) o[d] += w * hh(v[((size_t) i * NKV + h / G) * HD + d]); }
            for (int d = 0; d < HD; ++d) o[d] = o[d] / l / (1 + std::exp(-(double) g[(size_t) c * 2 * AW + (size_t) h * 2 * HD + HD + d])); } want.push_back(r); }
    auto test = [&](const char * name, int sp, const std::function<void()> & f) {
        CK(cudaMemset(oq, 0xff, oqn * sizeof(A8g))); const double t = ms(f); std::vector<A8g> o(oqn); CK(cudaMemcpy(o.data(), oq, oqn * sizeof(A8g), cudaMemcpyDeviceToHost));
        size_t wrong = 0; for (auto & b : o) { int s0 = 0, s1 = 0, m = 0; for (int i = 0; i < 32; ++i) { (i < 16 ? s0 : s1) += b.q[i]; m = std::max(m, std::abs((int) b.q[i])); } wrong += !(b.d >= 0 && b.d < 1e3f) || m != 127 || std::fabs(b.s0 - b.d * s0) > 1e-3f || std::fabs(b.s1 - b.d * s1) > 1e-3f; }
        double e = 0, n = 0, worst = 0; for (auto & r : want) { double x = 0, y = 0; for (int d = 0; d < HD; ++d) { const A8g & b = o[((size_t) r.c * NH + r.h) * HD / 32 + d / 32]; const double z = (sp ? r.s : r.d)[d], w = b.d * b.q[d % 32] - z; x += w * w; y += z * z; } e += x; n += y; worst = std::max(worst, std::sqrt(x / y)); }
        const bool no = wrong || !(std::sqrt(e / n) < 0.01); bad += no;
        std::printf("  %-28s %8.3f ms | from the exact sums %.5f (worst row %.5f) | %zu blocks not right%s\n", name, t, std::sqrt(e / n), worst, wrong, no ? "  WRONG" : ""); std::fflush(stdout); };
    std::printf("HD %d, %d heads over %d, %d tokens from %d%s\n", HD, NH, NKV, N, pos0, win ? ", a window" : "");
    ROOM((k_attn_st<HD, KV_F16, false>), attn_st_smem(HD)); ROOM((k_attn_st<HD, KV_F16, true>), attn_st_smem(HD));
    const dim3 gr(tiles, NKV);
    test("dense: k_pf_attn (today)", 0, [&] { k_pf_attn<HD, KV_F16><<<gr, 256, pf_attn_smem(HD), st>>>(a.a); });
#if defined(TLM_HAS_ATTN_R)
    ROOM((k_attn_r<HD, KV_F16>), attn_r_smem(HD)); ROOM((k_attn_u<HD, KV_F16>), attn_u_smem(HD));
    test("dense: NVIDIA's k_attn_r", 0, [&] { k_attn_r<HD, KV_F16><<<gr, 128, attn_r_smem(HD), st>>>(a.a); });
#endif
    test("dense: k_attn_st", 0, [&] { k_attn_st<HD, KV_F16, false><<<gr, kAstThreads, attn_st_smem(HD), st>>>(a); });
    if (!win && 64 / G <= 8) {
#if defined(TLM_HAS_ATTN_R)
        test("sparse: NVIDIA's k_attn_u", 1, [&] { k_attn_u<HD, KV_F16><<<gr, 128, attn_u_smem(HD), st>>>(a); });
#endif
        test("sparse: k_attn_st", 1, [&] { k_attn_st<HD, KV_F16, true><<<gr, kAstThreads, attn_st_smem(HD), st>>>(a); });
    }
    for (const void * d : {(const void *) a.a.q, (const void *) a.a.k_cache, (const void *) a.a.v_cache, (const void *) a.a.qg, (const void *) a.a.pos, (const void *) a.uni, (const void *) oq}) CK(cudaFree((void *) d));
}
static void scores(int N, int pos0) {
    const int R = 4, D = 128, nb = (pos0 + N) / R, ss = (nb + 63) / 64 * 64; std::normal_distribution<float> nd;
    std::vector<uint16_t> kc((size_t) (pos0 + N) * D); std::vector<float> iq((size_t) N * 4 * D); std::vector<int> pos(N); for (auto & x : kc) x = f2h_bits(nd(rng)); for (auto & x : iq) x = nd(rng); for (int c = 0; c < N; ++c) pos[c] = pos0 + c;
    PfQsaArgs a; std::memset(&a, 0, sizeof a); a.kc = put(kc); a.iq = put(iq); a.iq_stride = 4 * D; a.pos = put(pos); a.N = N; a.heads = 4; a.D = D; a.R = R; a.top = 512; a.G = 8; a.score_stride = ss; CK(cudaMalloc((void **) &a.score, (size_t) N * ss * 4)); CK(cudaDeviceSynchronize());
    const dim3 g(6, (N + 15) / 16);
    auto test = [&](const char * name, const std::function<void()> & f) { CK(cudaMemset(a.score, 0xff, (size_t) N * ss * 4)); const double t = ms(f); std::vector<float> h((size_t) N * ss); CK(cudaMemcpy(h.data(), a.score, h.size() * 4, cudaMemcpyDeviceToHost));
        double worst = 0; size_t past = 0; for (int c = 0; c < N; ++c) { const int n = (pos[c] + 1) / R; for (int b = 0; b < ss; ++b) if (b >= n) past += h[(size_t) c * ss + b] == h[(size_t) c * ss + b]; else if ((c * 31 + b) % 97 == 0) { double s = 0; for (int q = 0; q < 4; ++q) { double x = 0; for (int d = 0; d < D; ++d) x += (double) iq[((size_t) c * 4 + q) * D + d] * hh(kc[((size_t) b * R + R - 1) * D + d]); s += std::max(x, 0.0); } s /= std::sqrt(128.0); const double e = std::fabs(h[(size_t) c * ss + b] - s); if (!(e <= worst)) worst = e; } }
        const bool no = past || !(worst < 1e-4); bad += no; std::printf("  %-28s %8.3f ms | worst score off by %.2e | %zu written past a token's end%s\n", name, t, worst, past, no ? "  WRONG" : ""); };
    std::printf("block scores, %d tokens from %d\n", N, pos0);
#if defined(TLM_HAS_ATTN_R)
    test("NVIDIA's k_pf_qsa_score", [&] { k_pf_qsa_score<<<g, 128, pf_qsa_score_smem(), st>>>(a); });
#endif
    test("k_pf_qsa_score_st", [&] { k_pf_qsa_score_st<<<g, 128, pf_qsa_score_st_smem(), st>>>(a); });
}
int main() {
    CK(cudaStreamCreate(&st));
    run<256>(2048, 4096, 16, 2, 0); run<256>(333, 0, 16, 2, 0); run<256>(1, 6, 16, 2, 0); run<128>(1024, 3001, 32, 4, 0); run<128>(500, 2000, 12, 4, 700); run<128>(37, 5, 8, 8, 0);
    scores(1024, 8192); scores(130, 4090);
    std::printf(bad ? "%d WRONG\n" : "all right\n", bad); return bad != 0;
}
