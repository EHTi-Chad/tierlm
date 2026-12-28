// The native NVFP4 product (gemm_nv4.cu) on a card (RTX 50): its activations and sums against the processor's, and its time beside the f16 kernel's
// (gemm_fp4.cuh) on the same tiles. nvcc of gemm_nv4.cu for sm_120a, this file for sm_120: see nv4_gpu.bat.
#include "../gemm_fp4.cuh"
#include "../gemm_nv4.h"
#include <chrono>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>
using namespace tlm;
static const double kV[8] = {0, .5, 1, 1.5, 2, 3, 4, 6};
static double sc8(int c) { return c < 8 ? c / 512.0 : (1 + (c & 7) / 8.0) * std::ldexp(1.0, (c >> 3) - 7); }
static void row_out(const uint8_t * r0, int K, std::vector<double> & v, int terms = 1) {        // an NVFP4 row's numbers (its terms added up), without its f32 scale
    v.assign(K, 0.0);
    for (int t = 0; t < terms; ++t) for (int k = 0; k < K; ++k) {
        const uint8_t * r = r0 + t * (K / 64 * 36);
        const uint8_t * b = r + k / 64 * 36; const int q = k / 16 % 4, i = k % 16;
        const int n = b[4 + 8 * q + (i & 7)] >> (i >= 8 ? 4 : 0) & 15;
        v[k] += (n & 8 ? -1 : 1) * kV[n & 7] * sc8(b[q]);
    }
}
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::printf("%s: %s\n", #x, cudaGetErrorString(e_)); return 1; } } while (0)
template <typename T> T * up(const std::vector<T> & h) { T * d = nullptr; cudaMalloc((void **) &d, h.size() * sizeof(T) + 256); cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice); return d; }
int main() {
    int ma = 0, mi = 0; cudaDeviceGetAttribute(&ma, cudaDevAttrComputeCapabilityMajor, 0); cudaDeviceGetAttribute(&mi, cudaDevAttrComputeCapabilityMinor, 0);
    if (!nv4_can(ma, mi)) { std::printf("not an RTX 50\n"); return 1; }
    std::mt19937 rng(7); std::normal_distribution<float> nd; int bad = 0;
    const int K = 2048, M = 512, E = 64;                                        // E experts of M x K
    std::vector<uint8_t> w((size_t) E * M * (K / 64 * 36));
    for (size_t b = 0; b < w.size(); b += 36) for (int i = 0; i < 36; ++i) w[b + i] = (uint8_t) (i < 4 ? 40 + rng() % 30 : rng());
    std::vector<float> es(E); for (auto & x : es) x = 1e-3f * (1 + rng() % 7);
    uint8_t * dw = up(w); float * des = up(es);
    cudaStream_t st; cudaStreamCreate(&st);
    for (int bn : {16, 32, 64}) for (int fill : {bn, bn / 2 + 3}) {
        const int NT = 256, P = NT * fill;                                      // tiles; packed columns
        std::vector<int> te(NT), tp(NT), tn(NT, fill), one(1, NT); for (int t = 0; t < NT; ++t) { te[t] = t % E; tp[t] = t * fill; }
        std::vector<float> x((size_t) P * K); for (int j = 0; j < P; ++j) for (int k = 0; k < K; ++k) x[(size_t) j * K + k] = nd(rng) * (k % 97 == 5 ? 12.0f : 1.0f) * (1 + j % 5);
        for (int k = 0; k < 16; ++k) x[k] = 0;                                  // (an all-zero group)
        float * dx = up(x); uint8_t * dq; uint16_t * dh; float * y, * yh;
        cudaMalloc((void **) &dq, (size_t) P * nv4_row_bytes(K, kNv4Terms)); cudaMalloc((void **) &dh, (size_t) P * K * 2); cudaMalloc((void **) &y, (size_t) P * M * 4); cudaMalloc((void **) &yh, (size_t) P * M * 4);
        int * dte = up(te), * dtp = up(tp), * dtn = up(tn), * dnt = up(one);
        Nv4Args a{}; a.w = dw; a.row_bytes = K / 64 * 36; a.exp_bytes = a.row_bytes * M; a.M = M; a.K = K; a.x = dq; a.terms = 1; a.x_stride = nv4_row_bytes(K); a.y = y; a.y_stride = M; a.scale = 1; a.sc = des;
        a.t_exp = dte; a.t_p0 = dtp; a.t_n = dtn; a.ntiles = dnt;
        std::vector<uint8_t> q((size_t) P * nv4_row_bytes(K)); std::vector<float> hy((size_t) P * M), hh((size_t) P * M);
        for (int T = 1; T <= kNv4Terms; ++T) for (int tries : {1, 8}) {
            a.terms = T; a.x_stride = nv4_row_bytes(K, T); q.resize((size_t) P * a.x_stride);
            CK(nv4_quant(st, true, ma, dx, K, K, P, dq, tries, T)); CK(cudaStreamSynchronize(st)); cudaMemcpy(q.data(), dq, q.size(), cudaMemcpyDeviceToHost);
            double e2 = 0, n2 = 0; std::vector<double> v;
            for (int j = 0; j < P; ++j) { const uint8_t * r = q.data() + (size_t) j * a.x_stride; const float rs = *(const float *) (r + T * (K / 64 * 36)); row_out(r, K, v, T);
                for (int k = 0; k < K; ++k) { const double d = v[k] * rs - x[(size_t) j * K + k]; e2 += d * d; n2 += (double) x[(size_t) j * K + k] * x[(size_t) j * K + k]; } }
            CK(nv4_gemm(st, true, ma, bn, NT, a)); CK(cudaStreamSynchronize(st)); cudaMemcpy(hy.data(), y, hy.size() * 4, cudaMemcpyDeviceToHost);
            double worst = 0; std::vector<double> wr;
            for (int t = 0; t < NT; t += 37) for (int row = 0; row < M; row += 29) { row_out(w.data() + ((size_t) te[t] * M + row) * (K / 64 * 36), K, wr);
                for (int j = 0; j < fill; j += 3) { const uint8_t * r = q.data() + (size_t) (tp[t] + j) * a.x_stride; row_out(r, K, v, T); double s = 0, ab = 0; for (int k = 0; k < K; ++k) { s += wr[k] * v[k]; ab += std::fabs(wr[k] * v[k]); }
                    const double f = (double) es[te[t]] * *(const float *) (r + T * (K / 64 * 36)); worst = std::max(worst, std::fabs(hy[(size_t) (tp[t] + j) * M + row] - s * f) / (ab * f)); } }
            std::printf("bn %2d, %2d columns a tile, %d term(s), %d scale(s) tried: activations' error %.4f of their size, the sums' worst error %.1e of |terms| %s\n", bn, fill, T, tries, std::sqrt(e2 / n2), worst, worst < 1e-6 ? "ok" : "WRONG"); bad += !(worst < 1e-6);
        }
        // time, 40 launches each in turns
        GemmArgs p; std::memset(&p, 0, sizeof p); p.w = dw; p.row_bytes = a.row_bytes; p.exp_bytes = a.exp_bytes; p.M = M; p.K = K; p.y = yh; p.y_stride = M; p.scale = 1; p.exp_scale = des; p.N = P; p.t_exp = dte; p.t_p0 = dtp; p.t_n = dtn; p.ntiles = dnt;
        cudaFuncSetAttribute((const void *) k_gemm_fp4<64>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) gemm_fp4_smem<64>()); cudaFuncSetAttribute((const void *) k_gemm_fp4<32>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) gemm_fp4_smem<32>()); cudaFuncSetAttribute((const void *) k_gemm_fp4<16>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) gemm_fp4_smem<16>());
        const dim3 g((unsigned) NT, (unsigned) ((M + 127) / 128), 1);
        auto f16 = [&] { return bn == 64 ? tlm_launch(k_gemm_fp4<64>, g, dim3(512), gemm_fp4_smem<64>(), st, true, ma, p, dh, K, (const uint8_t *) nullptr, (const float *) nullptr, (float *) nullptr)
                              : bn == 32 ? tlm_launch(k_gemm_fp4<32>, g, dim3(256), gemm_fp4_smem<32>(), st, true, ma, p, dh, K, (const uint8_t *) nullptr, (const float *) nullptr, (float *) nullptr)
                                         : tlm_launch(k_gemm_fp4<16>, g, dim3(128), gemm_fp4_smem<16>(), st, true, ma, p, dh, K, (const uint8_t *) nullptr, (const float *) nullptr, (float *) nullptr); };
        CK(tlm_launch(k_pf_f16, dim3((K + 255) / 256, P), dim3(256), 0, st, true, ma, (const float *) dx, K, dh));
        double best[7] = {1e9, 1e9, 1e9, 1e9, 1e9, 1e9, 1e9};
        for (int turn = 0; turn < 5; ++turn) for (int k = 0; k < 7; ++k) {
            const int T = k == 0 ? 1 : (k - 1) % 3 + 1; a.terms = T; a.x_stride = nv4_row_bytes(K, T);
            CK(cudaStreamSynchronize(st)); const auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < 40; ++i) CK(k == 0 ? f16() : k < 4 ? nv4_gemm(st, true, ma, bn, NT, a) : nv4_quant(st, true, ma, dx, K, K, P, dq, 1, T));
            CK(cudaStreamSynchronize(st)); best[k] = std::min(best[k], std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / 40);
        }
        std::printf("    time: f16 cores %.3f ms; native 4-bit, 1 to 3 terms %.3f %.3f %.3f ms (%.2f %.2f %.2f times as fast); making the activations %.3f %.3f %.3f\n", best[0], best[1], best[2], best[3], best[0] / best[1], best[0] / best[2], best[0] / best[3], best[4], best[5], best[6]);
        for (void * d : {(void *) dx, (void *) dq, (void *) dh, (void *) y, (void *) yh, (void *) dte, (void *) dtp, (void *) dtn, (void *) dnt}) cudaFree(d);
    }
    std::printf(bad ? "%d WRONG\n" : "all right\n", bad);
    return bad != 0;
}
