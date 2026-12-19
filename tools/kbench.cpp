// tierlm-kbench (developers): times the GPU's matrix products a reply's steps use, against the CPU's answers.
//
//   tierlm-kbench [iterations]
//
// For Q8_0 weights of the shapes below times 1, 4 and 8 f32 columns: microseconds a product, the weights' GB/s,
// and the largest difference from the CPU (relative to the largest value). The GPU's time is per product inside one
// graph of many products, each with its own copy of the weights (so the card's L2 cache doesn't hold them), as a
// reply's step runs them. GGML_CUDA_TQ8=1 times tierlm's Q8_0 kernel (third_party/ggml/src/ggml-cuda/tq8.cu).
#include "backends.h"
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

using namespace tierlm;

int main(int argc, char** argv) {
    const int iters = argc > 1 ? std::max(1, std::atoi(argv[1])) : 200;
    load_backends();
    ggml_backend_dev_t gdev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
    if (!gdev) { std::fprintf(stderr, "no GPU\n"); return 1; }
    ggml_backend_t gpu = ggml_backend_dev_init(gdev, nullptr);
    ggml_backend_t cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    if (!gpu || !cpu) { std::fprintf(stderr, "couldn't start the backends\n"); return 1; }
    std::printf("%s (%s), %s path, %d iterations\n", ggml_backend_dev_name(gdev), ggml_backend_dev_description(gdev),
                std::getenv("GGML_CUDA_TQ8") ? "tierlm's" : "ggml's", iters);
    std::printf("%6s %6s %4s %10s %9s %10s\n", "K", "M", "cols", "us", "GB/s", "max diff");
    // (Qwen4-35B-A3B's Q8_0 tensors: attn_qkv_gate, ssm_out / attn_output, the shared expert's, attn_q, the
    // hyper-connections' down_inject and up, ssm_beta_alpha)
    const int shapes[][2] = { {2048, 12288}, {4096, 2048}, {2048, 512}, {512, 2048}, {2048, 8192}, {8192, 260}, {256, 8192}, {2048, 64} };
    std::mt19937 rng(1234);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (const auto& sh : shapes) {
        const int K = sh[0], M = sh[1];
        std::vector<float> wf((size_t)K * M);
        for (float& v : wf) v = nd(rng) * 0.05f;
        std::vector<uint8_t> wq(ggml_row_size(GGML_TYPE_Q8_0, K) * M);
        ggml_quantize_chunk(GGML_TYPE_Q8_0, wf.data(), wq.data(), 0, M, K, nullptr);
        for (int cols : {1, 4, 8}) {
            std::vector<float> xf((size_t)K * cols);
            for (float& v : xf) v = nd(rng);
            std::vector<float> outs[2];
            double us = 0;
            for (int side = 0; side < 2; ++side) {                 // 0: CPU, 1: GPU
                ggml_backend_t be = side ? gpu : cpu;
                const size_t wbytes = wq.size();
                const int R = side ? (int)std::min<size_t>(128, std::max<size_t>(8, ((size_t)384 << 20) / wbytes + 1)) : 1;
                ggml_init_params ip{ (size_t)(3 * R + 8) * ggml_tensor_overhead() + ggml_graph_overhead_custom(4 * R + 16, false), nullptr, true };
                ggml_context* c = ggml_init(ip);
                ggml_tensor* x = ggml_new_tensor_2d(c, GGML_TYPE_F32, K, cols);
                std::vector<ggml_tensor*> ws, ys;
                ggml_cgraph* gf = ggml_new_graph_custom(c, 4 * R + 16, false);
                for (int r = 0; r < R; ++r) {
                    ws.push_back(ggml_new_tensor_2d(c, GGML_TYPE_Q8_0, K, M));
                    ys.push_back(ggml_mul_mat(c, ws.back(), x));
                    ggml_build_forward_expand(gf, ys.back());
                }
                ggml_tensor* y = ys[0];
                ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(c, be);
                for (ggml_tensor* w : ws) ggml_backend_tensor_set(w, wq.data(), 0, wq.size());
                ggml_backend_tensor_set(x, xf.data(), 0, xf.size() * sizeof(float));
                ggml_backend_graph_compute(be, gf);
                if (side) {
                    for (int i = 0; i < 5; ++i) ggml_backend_graph_compute(be, gf);
                    ggml_backend_synchronize(be);
                    const int n = std::max(3, iters / R * 8);
                    const auto t0 = std::chrono::steady_clock::now();
                    for (int i = 0; i < n; ++i) ggml_backend_graph_compute(be, gf);
                    ggml_backend_synchronize(be);
                    us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / ((double)n * R);
                }
                outs[side].resize((size_t)M * cols);
                ggml_backend_tensor_get(y, outs[side].data(), 0, outs[side].size() * sizeof(float));
                ggml_backend_buffer_free(buf);
                ggml_free(c);
            }
            double mx = 0, md = 0;
            for (size_t i = 0; i < outs[0].size(); ++i) {
                mx = std::max(mx, (double)std::fabs(outs[0][i]));
                md = std::max(md, (double)std::fabs(outs[0][i] - outs[1][i]));
            }
            std::printf("%6d %6d %4d %10.1f %9.0f %10.2e\n", K, M, cols, us, wq.size() / (us * 1e3), mx > 0 ? md / mx : md);
        }
    }
    ggml_backend_free(gpu);
    ggml_backend_free(cpu);
    return 0;
}
