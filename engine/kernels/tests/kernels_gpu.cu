// The first GPU job for the kernel library (not run yet: no GPU where it was written). Same checks as the host
// emulation, on the card:
//
//     kernels_gpu FIXTURE_DIR            (build: make gpu-test NVCC=nvcc, or hipcc with -DTLM_HIP; CMake TLM_KERNELS_CUDA)
//
//   a8     k_quant_a8 on the GPU equals the host definition a8_quant bit for bit
//   wgemv  every format: window widths 1..16, outputs within 1e-5 of the sum of |products| of the double reference;
//          every column bit-identical across widths
//   mma    the int8 tile product (gpu.h) against a plain loop: exact
//   mmh    the f16 tile product (gpu.h, wave 7) on small integers (exact in f32) against a plain loop: exact
// Last line: PARITY PASS / PARITY FAIL.
#include "../wgemv.cuh"
#include "../kcommon.cuh"
#include "fixtures.h"
#include "compile_check.cu"

#include <algorithm>
#include <cstdio>
#include <vector>

using namespace tlm;

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::printf("%s: %s\n", #x, cudaGetErrorString(e_)); std::exit(3); } } while (0)

template <typename T> static T * dev(const std::vector<T> & h) {
    T * d = nullptr;
    CK(cudaMalloc((void **) &d, h.size() * sizeof(T) + 16));
    CK(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice));
    return d;
}

// the f16 tile: A, B (16 x 16 halves each, K-contiguous) through shared memory (pitch 24), C stored by tlm_mmh_c_at
__global__ void k_mmh_check(const uint16_t * a, const uint16_t * b, float * c) {
#if defined(TLM_HAS_MMA_F16)
    __shared__ __align__(16) uint16_t sa[16 * 24], sb[16 * 24];
    for (int i = (int) threadIdx.x; i < 256; i += TLM_WS) { sa[(i / 16) * 24 + i % 16] = a[i]; sb[(i / 16) * 24 + i % 16] = b[i]; }
    __syncthreads();
    tlm_mmh_a fa; tlm_mmh_b fb; tlm_mmh_c fc;
    tlm_mmh_zero(fc);
    tlm_mmh_load_a(fa, sa, 24);
    tlm_mmh_load_b(fb, sb, 24);
    tlm_mmh(fc, fa, fb);
    tlm_mmh(fc, fa, fb);                                    // twice: accumulates
    for (int i = 0; i < TLM_MMH_C_N; ++i) { int r, cc; tlm_mmh_c_at(i, r, cc); c[r * 16 + cc] = tlm_mmh_c_get(fc, i); }
#endif
}

int main(int argc, char ** argv) {
    const std::string dir = argc > 1 ? argv[1] : "fixtures";
    int cc = 0, sms = 0, fails = 0;
    CK(cudaDeviceGetAttribute(&cc, cudaDevAttrComputeCapabilityMajor, 0));
    CK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0));
    if (!tlm_check_wave(0)) { std::printf("device warp size differs from TLM_WS (%d)\nPARITY FAIL\n", TLM_WS); return 1; }
    cudaStream_t s;
    CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));

    // mma
    {
        std::vector<int8_t> a(512), b(512);
        for (int i = 0; i < 512; ++i) { a[i] = (int8_t) ((i * 37 + 11) % 255 - 127); b[i] = (int8_t) ((i * 53 + 5) % 255 - 127); }
        std::vector<int32_t> c(256, 0);
        std::vector<float> f(2 * TLM_WS, 1.0f);
        std::vector<uint32_t> idx(TLM_WS, 0x0f0a0501u);
        std::vector<int> out(64 + TLM_WS, 0);
        int8_t * da = dev(a), * db = dev(b);
        int32_t * dc = dev(c);
        float * df = dev(f);
        uint32_t * di = dev(idx);
        int * dout = dev(out);
        k_primitives<<<1, TLM_WS, 0, s>>>(da, db, dc, df, di, dout);
        CK(cudaStreamSynchronize(s));
        CK(cudaMemcpy(c.data(), dc, 256 * 4, cudaMemcpyDeviceToHost));
        int bad = 0;
        for (int m = 0; m < 16; ++m)
            for (int n = 0; n < 16; ++n) {
                int32_t r = 0;
                for (int k = 0; k < 32; ++k) r += a[m * 32 + k] * b[n * 32 + k];
                if (r != c[m * 16 + n]) ++bad;
            }
        std::printf("mma int8 16x16x32: %s (%d wrong)\n", bad ? "FAIL" : "pass", bad);
        fails += bad != 0;
    }

    // mmh
    {
        std::vector<uint16_t> a(256), b(256);
        std::vector<float> af(256), bf(256), c(256, -1.0f);
        for (int i = 0; i < 256; ++i) {
            af[i] = (float) ((i * 37 + 11) % 17 - 8); bf[i] = (float) ((i * 53 + 5) % 15 - 7);
            a[i] = f2h_bits(af[i]); b[i] = f2h_bits(bf[i]);
        }
        uint16_t * da = dev(a), * db = dev(b);
        float * dc = dev(c);
        k_mmh_check<<<1, TLM_WS, 0, s>>>(da, db, dc);
        CK(cudaStreamSynchronize(s));
        CK(cudaMemcpy(c.data(), dc, 256 * 4, cudaMemcpyDeviceToHost));
        int bad = 0;
        for (int m = 0; m < 16; ++m)
            for (int n = 0; n < 16; ++n) {
                float r = 0;
                for (int k = 0; k < 16; ++k) r += af[m * 16 + k] * bf[n * 16 + k];
                if (2 * r != c[m * 16 + n]) ++bad;
            }
        std::printf("mma f16 16x16x16: %s (%d wrong)\n", bad ? "FAIL" : "pass", bad);
        fails += bad != 0;
    }

    const auto names = fx::manifest(dir);
    std::printf("%-8s %10s %7s  %s\n", "format", "ref err", "width", "result");
    for (const auto & name : names) {
        fx::Fixture f;
        if (!fx::load(dir, name, f)) continue;
        const int K = f.cols, R = f.rows, per = K / 32;
        std::vector<float> xf((size_t) kWinMax * K);
        std::vector<std::vector<float>> xq(kWinMax);
        std::vector<A8g> xa_h((size_t) kWinMax * per);
        for (int c = 0; c < kWinMax; ++c) {
            const auto x = fx::activation(K, 100 + c);
            std::copy(x.begin(), x.end(), xf.begin() + (size_t) c * K);
            fx::quantize(x, xq[c]);
            for (int b = 0; b < per; ++b) a8_quant(&x[32 * b], &xa_h[(size_t) c * per + b]);
        }
        uint8_t * dw = dev(f.raw);
        float * dx = dev(xf);
        std::vector<A8g> xa_g(xa_h.size());
        A8g * dxa = dev(xa_g);
        std::vector<int> nv(1, kWinMax);
        int * dn = dev(nv);
        std::vector<float> y16((size_t) kWinMax * R), y(y16.size());
        float * dy = dev(y16);
        // a8 on the GPU
        k_quant_a8<<<16, 128, 0, s>>>(dx, K, K, dn, dxa, per);
        CK(cudaMemcpyAsync(xa_g.data(), dxa, xa_g.size() * sizeof(A8g), cudaMemcpyDeviceToHost, s));
        CK(cudaStreamSynchronize(s));
        const bool a8_ok = std::memcmp(xa_g.data(), xa_h.data(), xa_g.size() * sizeof(A8g)) == 0;
        if (!a8_ok) { std::printf("%-8s a8 on the GPU differs from a8_quant: FAIL\n", name.c_str()); ++fails; }
        WgemvArgs p{dw, (int64_t) f.row_bytes(), R, K, dxa, per, dy, R, dn, 1.0f};
        if (!wgemv_launch(f.type, p, s, cc, sms, true)) { std::printf("%-8s launch failed: FAIL\n", name.c_str()); ++fails; continue; }
        CK(cudaMemcpyAsync(y16.data(), dy, y16.size() * 4, cudaMemcpyDeviceToHost, s));
        CK(cudaStreamSynchronize(s));
        double err = 0;
        for (int c = 0; c < kWinMax; ++c)
            for (int r = 0; r < R; ++r) {
                if (!f.row_finite(r)) continue;
                double d, mag;
                f.ref_dot(r, xq[c], d, mag);
                err = std::max(err, std::fabs(y16[(size_t) c * R + r] - d) / (mag > 0 ? mag : 1.0));
            }
        bool width = true;
        for (int n = 1; n < kWinMax; ++n) {
            CK(cudaMemcpyAsync(dn, &n, 4, cudaMemcpyHostToDevice, s));
            wgemv_launch(f.type, p, s, cc, sms, true);
            CK(cudaMemcpyAsync(y.data(), dy, y.size() * 4, cudaMemcpyDeviceToHost, s));
            CK(cudaStreamSynchronize(s));
            for (int c = 0; c < n; ++c)
                if (std::memcmp(&y[(size_t) c * R], &y16[(size_t) c * R], (size_t) R * 4) != 0) width = false;
        }
        const bool ok = err <= fx::kDotTol && width && a8_ok;
        std::printf("%-8s %10.2e %7s  %s\n", name.c_str(), err, width ? "same" : "DIFF", ok ? "pass" : "FAIL");
        fails += !ok;
        cudaFree(dw); cudaFree(dx); cudaFree(dxa); cudaFree(dn); cudaFree(dy);
    }
    std::printf("%s\n", fails ? "PARITY FAIL" : "PARITY PASS");
    return fails ? 1 : 0;
}
