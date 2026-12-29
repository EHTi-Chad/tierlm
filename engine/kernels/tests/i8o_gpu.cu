// gemm_i8o.cuh (every number's own scale kept) beside gemm_i8.cuh (rounded again, one scale for 128) and the old kernels (gemm_q8.cuh, gemm_u8.cuh), on a card:
// how far each is from the exact sums, whether the new one gives the old ones' bits, and their times.
//   i8o_gpu.exe                                        made-up Q8_0 numbers, i8_gpu.cu's
//   i8o_gpu.exe NAME TYPE W.bin X.f32 M K N ...        a file's own rows (TYPE q8_0, q4_k or q6_k; the first M rows of K numbers) and float inputs ([N][K]); several cases
// The exact sums: the weights as the engine's own decoder reads them (W<T>::dq, through k_gu8_unpack; Q8_0: here) by the float inputs, in doubles on the processor, for
// a sample of the outputs. Rows and columns past the end of the tiles are poisoned. i8o_gpu.bat OUTDIR
#include "../gemm_i8o.cuh"
#include <chrono>
#include <cmath>
#include <cstdio>
#include <functional>
#include <random>
#include <string>
#include <vector>
using namespace tlm;
#ifndef REPS
#define REPS 30
#endif
static uint16_t f2h(float f) { return __half_as_ushort(__float2half_rn(f)); }
static std::vector<uint8_t> blob(const char * n, size_t want) { std::vector<uint8_t> b(want); FILE * f = fopen(n, "rb"); if (!f || fread(b.data(), 1, want, f) != want) { std::printf("can't read %zu bytes of %s\n", want, n); exit(1); } fclose(f); return b; }
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::printf("%s: %s\n", #x, cudaGetErrorString(e_)); exit(1); } } while (0)
struct Case { std::string name, type, wf, xf; int M, K, N; };
static cudaStream_t st;
template <typename F> static void attr(F f, size_t n) { CK(cudaFuncSetAttribute((const void *) f, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) n)); }

template <int T> static void run(const Case & c) {
    static constexpr bool SPLIT = Split16<T>::v, OFF = W<T>::OFF, WIDE = gi8o_wide<T>(), Q8 = T == T_Q8_0;
    const int M = c.M, K = c.K, N = c.N;
    const size_t row_bytes = (size_t) K / 32 / W<T>::UPB * W<T>::BYTES;
    std::vector<float> xf((size_t) N * K); std::vector<uint8_t> w((size_t) M * row_bytes);
    if (c.wf.empty()) {
        std::mt19937 rng(7); std::normal_distribution<float> nd; std::vector<float> pool(1 << 20); for (float & v : pool) v = nd(rng);
        for (size_t i = 0; i < xf.size(); ++i) xf[i] = pool[(i * 7 + i / 977) & 0xfffff] * (i % K % 97 == 5 ? 10.0f : 1.0f);
        for (size_t b = 0; b < w.size() / 34; ++b) { float v[32], mx = 0; for (int i = 0; i < 32; ++i) { v[i] = pool[(b * 32 * 3 + i + b / 1013) & 0xfffff] * 0.02f; mx = std::max(mx, std::fabs(v[i])); }
            const uint16_t h = f2h(mx / 127); const float d = __half2float(__ushort_as_half(h)); memcpy(&w[b * 34], &h, 2);
            for (int i = 0; i < 32; ++i) { const int q = (int) std::lround(v[i] / d); w[b * 34 + 2 + i] = (uint8_t) (int8_t) std::max(-127, std::min(127, q)); } }
    } else { w = blob(c.wf.c_str(), w.size()); auto xb = blob(c.xf.c_str(), xf.size() * 4); memcpy(xf.data(), xb.data(), xb.size()); }
    enum { Y_OLD, Y_U8, Y_I8, Y_OWN, Y_OWN_NB, Y_OWN_Q8, NY };
    uint8_t * dw, * wr, * xr, * wo, * xo, * wu; float * dx, * y[NY]; A8g * xq;
    const size_t wb = (size_t) gi8_bytes(M, K), xb = (size_t) gi8_bytes(N, K), wob = (size_t) gi8o_bytes(M, K, WIDE), xob = (size_t) gi8o_bytes(N, K, WIDE), wub = (size_t) M * gu8_row_bytes(K);
    CK(cudaMalloc((void **) &dw, w.size())); CK(cudaMalloc((void **) &dx, xf.size() * 4)); CK(cudaMalloc((void **) &xq, (size_t) N * K / 32 * sizeof(A8g)));
    for (auto & v : y) { CK(cudaMalloc((void **) &v, (size_t) N * M * 4)); CK(cudaMemset(v, 0xff, (size_t) N * M * 4)); }
    CK(cudaMalloc((void **) &wr, wb)); CK(cudaMalloc((void **) &xr, xb)); CK(cudaMalloc((void **) &wo, wob)); CK(cudaMalloc((void **) &xo, xob)); CK(cudaMalloc((void **) &wu, wub));
    CK(cudaMemset(wo, 0xff, wob)); CK(cudaMemset(xo, 0xff, xob));
    CK(cudaMemcpy(dw, w.data(), w.size(), cudaMemcpyHostToDevice)); CK(cudaMemcpy(dx, xf.data(), xf.size() * 4, cudaMemcpyHostToDevice)); CK(cudaDeviceSynchronize());
    k_a8_rows<<<dim3((K / 32 + 7) / 8, N), 256, 0, st>>>(dx, K, K, xq, K / 32);
    // the weights as gemm_u8.cuh's units: the old kernel's for every type but Q8_0, and what the exact sums are made from
    std::vector<uint8_t> un(wub);
    if (Q8) { for (size_t b = 0; b < (size_t) M * K / 32; ++b) { uint16_t h; memcpy(&h, &w[b * 34], 2); const float s[2] = {__half2float(__ushort_as_half(h)), 0.0f}; memcpy(&un[b * 40], &w[b * 34 + 2], 32); memcpy(&un[b * 40 + 32], s, 8); }
        CK(cudaMemcpy(wu, un.data(), wub, cudaMemcpyHostToDevice)); }
    const dim3 g((N + 127) / 128, (M + 127) / 128, 1), gw((K / 128 + 7) / 8, M), gx((K / 128 + 7) / 8, N), gu((K / 16 + 255) / 256, M);
    auto unpack = [&] { if (!Q8) k_gu8_unpack<T><<<gu, 256, 0, st>>>(dw, (int64_t) row_bytes, K, wu); };
    unpack(); CK(cudaStreamSynchronize(st));
    if (!Q8) CK(cudaMemcpy(un.data(), wu, wub, cudaMemcpyDeviceToHost));
    auto wat = [&](int r, int k) { const uint8_t * u = &un[((size_t) r * (K / 32) + k / 32) * 40]; float s[2]; memcpy(s, u + 32, 8);
        return SPLIT ? (double) (int8_t) u[k % 32] * s[k % 32 / 16] : (double) (int8_t) u[k % 32] * s[0] + s[1]; };
    GemmArgs p; std::memset(&p, 0, sizeof p); p.w = dw; p.row_bytes = (int64_t) row_bytes; p.M = M; p.K = K; p.x = xq; p.x_stride = K / 32; p.y = y[Y_OLD]; p.y_stride = M; p.scale = 1; p.N = N;
    auto with = [&](const uint8_t * ww, int yi) { GemmArgs q = p; q.w = ww; q.y = y[yi]; return q; };
    GemmArgs pu = with(wu, Q8 ? Y_U8 : Y_OLD); pu.row_bytes = gu8_row_bytes(K);
    const GemmArgs pi = with(wr, Y_I8), po = with(wo, Y_OWN), pnb = with(wo, Y_OWN_NB), pq8 = with(wo, Y_OWN_Q8);
    const size_t so = gemm_i8o_smem(WIDE);
    attr(k_gemm_q8<true>, gemm_q8_smem(true)); attr(k_gemm_u8<SPLIT, OFF>, gemm_u8_smem()); attr(k_gemm_i8<true>, gemm_i8_smem());
    attr(k_gemm_i8o<true, false, SPLIT, OFF>, so); attr(k_gemm_i8o<false, false, SPLIT, OFF>, so); attr(k_gemm_i8o<true, true, false, false>, gemm_i8o_smem(false));
    auto u8mul = [&] { k_gemm_u8<SPLIT, OFF><<<dim3(g.x, g.y), 512, gemm_u8_smem(), st>>>(pu); };
    auto old_ = [&] { if (Q8) k_gemm_q8<true><<<g, 512, gemm_q8_smem(true), st>>>(p, 0); else { unpack(); u8mul(); } };
    auto fw = [&] { k_gi8_w<T><<<gw, 256, 0, st>>>(dw, p.row_bytes, K, wr); };
    auto fx = [&] { k_gi8_x<<<gx, 256, 0, st>>>(xq, K / 32, K, xr); };
    auto mul = [&] { k_gemm_i8<true><<<g, 512, gemm_i8_smem(), st>>>(pi, xr, 0); };
    auto ow = [&] { k_gi8o_w<T><<<gw, 256, 0, st>>>(dw, p.row_bytes, K, wo); };
    auto ox = [&] { k_gi8o_x<WIDE><<<gx, 256, 0, st>>>(xq, K / 32, K, xo); };
    auto omul = [&] { k_gemm_i8o<true, false, SPLIT, OFF><<<g, 512, so, st>>>(po, xo, 0); };
    auto onb = [&] { k_gemm_i8o<false, false, SPLIT, OFF><<<g, 512, so, st>>>(pnb, xo, 0); };
    auto oq8 = [&] { if constexpr (!WIDE) k_gemm_i8o<true, true, false, false><<<g, 512, so, st>>>(pq8, xo, 0); };
    auto time = [&](std::function<void()> f) { f(); CK(cudaStreamSynchronize(st)); const auto a = std::chrono::steady_clock::now(); for (int i = 0; i < REPS; ++i) f(); CK(cudaStreamSynchronize(st));
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - a).count() / REPS; };
    struct Tm { const char * name; std::function<void()> f; bool on; };
    const Tm fs[] = {{Q8 ? "old: k_gemm_q8<runs>" : "old: unpack + k_gemm_u8", old_, true}, {"old: k_gemm_u8 alone", u8mul, true},
        {"i8: weights rewritten", fw, true}, {"i8: inputs rewritten", fx, true}, {"i8: product", mul, true}, {"i8: all three", [&] { fw(); fx(); mul(); }, true},
        {"own: weights moved", ow, true}, {"own: inputs moved", ox, true}, {"own: product", omul, true}, {"own: all three", [&] { ow(); ox(); omul(); }, true},
        {"own: product, no bulk copies", onb, true}, {"own: all three, no bulk copies", [&] { ow(); ox(); onb(); }, true}, {"own: product, k_gemm_q8's sums", oq8, !WIDE}, {"own: all three, k_gemm_q8's sums", [&] { ow(); ox(); oq8(); }, !WIDE}};
    constexpr int NF = sizeof fs / sizeof fs[0], R = 5; double t[R][NF], best[NF];
    for (int r = 0; r < R; ++r) for (int i = 0; i < NF; ++i) if (fs[i].on) { t[r][i] = time(fs[i].f); best[i] = r ? std::min(best[i], t[r][i]) : t[r][i]; }
    std::vector<std::vector<float>> h(NY, std::vector<float>((size_t) N * M));
    for (int i = 0; i < NY; ++i) CK(cudaMemcpy(h[i].data(), y[i], h[i].size() * 4, cudaMemcpyDeviceToHost));
    double e[NY] = {}, n2 = 0; for (int j = 0; j < N; j += N / 29) for (int r = 0; r < M; r += M / 53 + 1) { double s = 0; for (int k = 0; k < K; ++k) s += wat(r, k) * xf[(size_t) j * K + k];
        for (int i = 0; i < NY; ++i) { const double a = h[i][(size_t) j * M + r] - s; e[i] += a * a; } n2 += s * s; }
    auto differ = [&](int a, int b) { size_t n = 0; for (size_t i = 0; i < h[a].size(); ++i) n += memcmp(&h[a][i], &h[b][i], 4) != 0; return n; };
    auto apart = [&](int a, int b) { double s = 0, q = 0; for (size_t i = 0; i < h[a].size(); ++i) { const double v = (double) h[a][i] - h[b][i]; s += v * v; q += (double) h[b][i] * h[b][i]; } return std::sqrt(s / q); };
    std::printf("%s (%s): M %d K %d N %d (%d repeats a time, %d rounds in turn)\n", c.name.c_str(), c.type.c_str(), M, K, N, REPS, R);
    for (int i = 0; i < NF; ++i) if (fs[i].on) { std::printf("  %-34s best %.3f ms |", fs[i].name, best[i]); for (int r = 0; r < R; ++r) std::printf(" %.3f", t[r][i]); std::printf("\n"); }
    std::printf("  error / exact sums: old %.5f, i8 %.5f, own %.5f, own without bulk copies %.5f", std::sqrt(e[Y_OLD] / n2), std::sqrt(e[Y_I8] / n2), std::sqrt(e[Y_OWN] / n2), std::sqrt(e[Y_OWN_NB] / n2));
    if (!WIDE) std::printf(", own with k_gemm_q8's sums %.5f", std::sqrt(e[Y_OWN_Q8] / n2));
    std::printf("\n  outputs of %zu that differ in any bit: own from %s %zu, own without bulk copies from own %zu", h[0].size(), Q8 ? "k_gemm_u8" : "old", differ(Y_OWN, Q8 ? Y_U8 : Y_OLD), differ(Y_OWN_NB, Y_OWN));
    if (!WIDE) std::printf(", own with k_gemm_q8's sums from k_gemm_q8 %zu; own is %.2e of the sums from k_gemm_q8", differ(Y_OWN_Q8, Y_OLD), apart(Y_OWN, Y_OLD));
    std::printf(" | %s\n", cudaGetErrorString(cudaGetLastError()));
    std::fflush(stdout);
    for (void * v : {(void *) dw, (void *) dx, (void *) xq, (void *) wr, (void *) xr, (void *) wo, (void *) xo, (void *) wu}) cudaFree(v);
    for (float * v : y) cudaFree(v);
}
int main(int argc, char ** argv) {
    CK(cudaStreamCreate(&st));
    std::vector<Case> cs;
    for (int i = 1; i + 6 < argc; i += 7) cs.push_back({argv[i], argv[i + 1], argv[i + 2], argv[i + 3], atoi(argv[i + 4]), atoi(argv[i + 5]), atoi(argv[i + 6])});
    if (cs.empty()) cs = {{"made-up", "q8_0", "", "", 8192, 2048, 4096}, {"made-up", "q8_0", "", "", 2048, 4096, 4096}, {"made-up", "q8_0", "", "", 256, 8192, 1024}, {"made-up", "q8_0", "", "", 3000, 1024, 1000}};
    for (const Case & c : cs) {
        if (c.type == "q8_0") run<T_Q8_0>(c); else if (c.type == "q4_k") run<T_Q4_K>(c); else if (c.type == "q6_k") run<T_Q6_K>(c); else std::printf("%s: type?\n", c.type.c_str());
    }
}
