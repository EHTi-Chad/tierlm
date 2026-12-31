// gemm_st.cuh beside gemm.cuh's k_gemm (what AMD's build runs today), on a card: the same bits? and the times. Rows and columns past the end are poisoned.
// NVIDIA: st_gpu.bat OUTDIR; it runs AMD's logic, not AMD's compiler or tiles. AMD: clang++ -x hip -DTLM_HIP --offload-arch=gfx1201 st_gpu.cu
#include "../gemm_st.cuh"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <functional>
#include <random>
#include <vector>
#if defined(TLM_HIP)
#define cudaStreamCreate hipStreamCreate
#endif
using namespace tlm;
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::printf("%s: %s\n", #x, cudaGetErrorString(e_)); exit(1); } } while (0)
static cudaStream_t st; static int bad = 0;
static void put_half(uint8_t * at, int i) { const uint16_t h = (uint16_t) (0x1400 + (i * 37) % 0x0800); memcpy(at, &h, 2); }     // (a sane scale: about 0.001 to 0.004)
template <int T> static void run(const char * name, int M, int K, int N) {
    static constexpr bool Q8 = T == T_Q8_0, SPLIT = Split16<T>::v, OFF = W<T>::OFF;
    const size_t rb = (size_t) K / 32 / W<T>::UPB * W<T>::BYTES;
    std::mt19937 rng(7); std::normal_distribution<float> nd;
    std::vector<uint8_t> w((size_t) M * rb); for (auto & v : w) v = (uint8_t) rng();
    for (size_t b = 0; b < w.size() / W<T>::BYTES; ++b) { uint8_t * q = &w[b * W<T>::BYTES]; if (T == T_Q6_K) put_half(q + 208, (int) b); else { put_half(q, (int) b); if (T == T_Q4_K) put_half(q + 2, (int) b * 3); } }
    std::vector<float> xf((size_t) N * K), pool(1 << 18); for (auto & v : pool) v = nd(rng); for (size_t i = 0; i < xf.size(); ++i) xf[i] = pool[(i * 7 + i / 977) & 0x3ffff];
    uint8_t * dw, * wu; float * dx, * y[2]; A8g * xq; const int ld = M + 5;
    CK(cudaMalloc((void **) &dw, w.size())); CK(cudaMalloc((void **) &wu, (size_t) M * gu8_row_bytes(K))); CK(cudaMalloc((void **) &dx, xf.size() * 4)); CK(cudaMalloc((void **) &xq, (size_t) N * K / 32 * sizeof(A8g)));
    for (auto & v : y) { CK(cudaMalloc((void **) &v, (size_t) (N + 1) * ld * 4)); CK(cudaMemset(v, 0xff, (size_t) (N + 1) * ld * 4)); }
    CK(cudaMemcpy(dw, w.data(), w.size(), cudaMemcpyHostToDevice)); CK(cudaMemcpy(dx, xf.data(), xf.size() * 4, cudaMemcpyHostToDevice)); CK(cudaDeviceSynchronize());
    k_a8_rows<<<dim3((K / 32 + 7) / 8, N), 256, 0, st>>>((const float *) dx, K, K, xq, K / 32);
    GemmArgs p; std::memset(&p, 0, sizeof p); p.w = dw; p.row_bytes = (int64_t) rb; p.M = M; p.K = K; p.x = xq; p.x_stride = K / 32; p.y = y[0]; p.y_stride = ld; p.scale = 1.5f; p.N = N;
    GemmArgs q = p; q.y = y[1]; if (!Q8) { q.w = wu; q.row_bytes = gu8_row_bytes(K); }
#if !defined(TLM_HIP)
    CK(cudaFuncSetAttribute((const void *) k_gemm_st<Q8, SPLIT, OFF>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) gemm_st_smem()));
#endif
    const dim3 g0((N + 63) / 64, (M + 63) / 64), g1((N + 127) / 128, (M + 127) / 128), gu((K / 16 + 255) / 256, M);
    auto plain = [&] { k_gemm<T, 64, false><<<g0, gemm_threads(64), gemm_smem_bytes(T), st>>>(p); };
    auto tile = [&] { k_gemm<T, 64, true><<<g0, gemm_threads(64), gemm_smem_bytes(T), st>>>(p); };
    auto strm = [&] { if constexpr (!Q8) k_gu8_unpack<T><<<gu, 256, 0, st>>>((const uint8_t *) dw, (int64_t) rb, K, wu); k_gemm_st<Q8, SPLIT, OFF><<<g1, kGstThreads, gemm_st_smem(), st>>>(q); };
    std::function<void()> f[3] = {plain, tile, strm}; double best[3] = {1e9, 1e9, 1e9};
    for (int r = 0; r < 4; ++r) for (int i = 0; i < 3; ++i) { f[i](); CK(cudaGetLastError()); CK(cudaStreamSynchronize(st)); const auto a = std::chrono::steady_clock::now(); for (int k = 0; k < 8; ++k) f[i](); CK(cudaStreamSynchronize(st));
        best[i] = std::min(best[i], std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - a).count() / 8); }
    std::vector<uint32_t> h[2]; for (int i = 0; i < 2; ++i) { h[i].resize((size_t) (N + 1) * ld); CK(cudaMemcpy(h[i].data(), y[i], h[i].size() * 4, cudaMemcpyDeviceToHost)); }
    size_t diff = 0, nan = 0; for (size_t i = 0; i < h[0].size(); ++i) { diff += h[0][i] != h[1][i]; if (i / ld < (size_t) N && i % ld < (size_t) M) nan += (h[1][i] & 0x7f800000) == 0x7f800000; }
    bad += diff != 0 || nan != 0;
    std::printf("%-5s M %5d K %5d N %5d | k_gemm plain %7.3f ms, tiles %7.3f, streamed %7.3f | %zu outputs differ, %zu not numbers%s\n", name, M, K, N, best[0], best[1], best[2], diff, nan, diff || nan ? "  WRONG" : "");
    std::fflush(stdout);
    for (void * v : {(void *) dw, (void *) wu, (void *) dx, (void *) xq, (void *) y[0], (void *) y[1]}) cudaFree(v);
}
int main() {
    CK(cudaStreamCreate(&st));
    const int c[][3] = {{8192, 2048, 4096}, {2048, 8192, 2048}, {2048, 2048, 512}, {3000, 2048, 333}, {70, 1024, 17}, {1, 2048, 130}};
    for (auto & v : c) { run<T_Q8_0>("Q8_0", v[0], v[1], v[2]); run<T_Q4_K>("Q4_K", v[0], v[1], v[2]); run<T_Q6_K>("Q6_K", v[0], v[1], v[2]); }
    std::printf(bad ? "%d cases WRONG\n" : "all the same bits\n", bad);
    return bad != 0;
}
