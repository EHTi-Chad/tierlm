// The prompt's integer products (gemm_i8.cuh) on a card beside gemm_q8.cuh's: how far each is from the exact sums, and their times. i8_gpu.bat OUTDIR
#include "../gemm_i8.cuh"
#include <chrono>
#include <cmath>
#include <cstdio>
#include <functional>
#include <random>
#include <vector>
using namespace tlm;
static uint16_t f2h(float f) { return __half_as_ushort(__float2half_rn(f)); }
int main() {
    cudaStream_t st; cudaStreamCreate(&st); std::mt19937 rng(7); std::normal_distribution<float> nd;
    cudaFuncSetAttribute((const void *) k_gemm_q8<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) gemm_q8_smem(true));
    cudaFuncSetAttribute((const void *) k_gemm_i8<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) gemm_i8_smem());
    struct C { int M, K, N; };
    for (C c : {C{8192, 2048, 4096}, C{2048, 4096, 4096}, C{256, 8192, 1024}}) {
        const int M = c.M, K = c.K, N = c.N;
        std::vector<float> xf((size_t) N * K), wf_((size_t) M * K); std::vector<uint8_t> w((size_t) M * K / 32 * 34);
        std::vector<float> pool(1 << 20); for (float & v : pool) v = nd(rng);
        for (size_t i = 0; i < xf.size(); ++i) xf[i] = pool[(i * 7 + i / 977) & 0xfffff] * (i % K % 97 == 5 ? 10.0f : 1.0f);
        for (size_t b = 0; b < w.size() / 34; ++b) { float v[32], mx = 0; for (int i = 0; i < 32; ++i) { v[i] = pool[(b * 32 * 3 + i + b / 1013) & 0xfffff] * 0.02f; mx = std::max(mx, std::fabs(v[i])); }
            const uint16_t h = f2h(mx / 127); const float d = __half2float(__ushort_as_half(h)); memcpy(&w[b * 34], &h, 2);
            for (int i = 0; i < 32; ++i) { const int q = (int) std::lround(v[i] / d); w[b * 34 + 2 + i] = (uint8_t) (int8_t) std::max(-127, std::min(127, q)); wf_[b * 32 + i] = (float) (int8_t) w[b * 34 + 2 + i] * d; } }
        uint8_t * dw, * wr, * xr; float * dx, * y0, * y1; A8g * xq;
        cudaMalloc((void **) &dw, w.size()); cudaMalloc((void **) &dx, xf.size() * 4); cudaMalloc((void **) &xq, (size_t) N * K / 32 * sizeof(A8g)); cudaMalloc((void **) &y0, (size_t) N * M * 4); cudaMalloc((void **) &y1, (size_t) N * M * 4);
        cudaMalloc((void **) &wr, (size_t) gi8_bytes(M, K)); cudaMalloc((void **) &xr, (size_t) gi8_bytes(N, K));
        cudaMemcpy(dw, w.data(), w.size(), cudaMemcpyHostToDevice); cudaMemcpy(dx, xf.data(), xf.size() * 4, cudaMemcpyHostToDevice);
        k_a8_rows<<<dim3((K / 32 + 7) / 8, N), 256, 0, st>>>(dx, K, K, xq, K / 32);
        GemmArgs p; std::memset(&p, 0, sizeof p); p.w = dw; p.row_bytes = K / 32 * 34; p.M = M; p.K = K; p.x = xq; p.x_stride = K / 32; p.y = y0; p.y_stride = M; p.scale = 1; p.N = N;
        GemmArgs q = p; q.w = wr; q.y = y1;
        const dim3 g((N + 127) / 128, (M + 127) / 128, 1), gw((K / 128 + 7) / 8, M), gx((K / 128 + 7) / 8, N);
        auto old_ = [&] { k_gemm_q8<true><<<g, 512, gemm_q8_smem(true), st>>>(p, 0); };
        auto fw = [&] { k_gi8_w<T_Q8_0><<<gw, 256, 0, st>>>(dw, p.row_bytes, K, wr); };
        auto fx = [&] { k_gi8_x<<<gx, 256, 0, st>>>(xq, K / 32, K, xr); };
        auto mul = [&] { k_gemm_i8<true><<<g, 512, gemm_i8_smem(), st>>>(q, xr, 0); };
        auto time = [&](std::function<void()> f) { f(); cudaStreamSynchronize(st); const auto a = std::chrono::steady_clock::now(); for (int i = 0; i < 30; ++i) f(); cudaStreamSynchronize(st);
            return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - a).count() / 30; };
        double t[2][4]; for (auto & r : t) { r[0] = time(old_); r[1] = time(fw); r[2] = time(fx); r[3] = time(mul); }
        std::vector<float> h0((size_t) N * M), h1(h0.size()); cudaMemcpy(h0.data(), y0, h0.size() * 4, cudaMemcpyDeviceToHost); cudaMemcpy(h1.data(), y1, h1.size() * 4, cudaMemcpyDeviceToHost);
        double e0 = 0, e1 = 0, n2 = 0; for (int j = 0; j < N; j += N / 29) for (int r = 0; r < M; r += M / 53 + 1) { double s = 0; for (int k = 0; k < K; ++k) s += (double) wf_[(size_t) r * K + k] * xf[(size_t) j * K + k];
            const double a = h0[(size_t) j * M + r] - s, b = h1[(size_t) j * M + r] - s; e0 += a * a; e1 += b * b; n2 += s * s; }
        std::printf("M %d K %d N %d: old %.3f %.3f ms | runs: weights %.3f %.3f, inputs %.3f %.3f, product %.3f %.3f ms | %.1f T products/s at best | error old %.5f, runs %.5f of the sums | %s\n", M, K, N, t[0][0], t[1][0], t[0][1], t[1][1], t[0][2], t[1][2],
                    t[0][3], t[1][3], (double) M * K * N / t[1][3] / 1e9, std::sqrt(e0 / n2), std::sqrt(e1 / n2), cudaGetErrorString(cudaGetLastError()));
        for (void * v : {(void *) dw, (void *) dx, (void *) xq, (void *) y0, (void *) y1, (void *) wr, (void *) xr}) cudaFree(v);
    }
}
