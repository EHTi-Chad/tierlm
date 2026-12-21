// Kernel parity on the GPU (NVIDIA with nvcc, AMD with hipcc / clang -x hip): the same fixtures as parity_cpu, the
// same checks, run by the GPU. NOT YET BUILT OR RUN (written where there is no GPU or CUDA toolkit).
//
//     parity_gpu FIXTURE_DIR
//
// (1) tlm::deq on the device for every number: equal to the reference within kDeqTol of the row's largest value;
// (2) every row's dot product through W<T>::half (one thread block a row, threads striding over half units, a
//     shared-memory sum) with the 8-bit activation the host made: within kDotTol of the reference's double dot.
// New kernels (fused products, several columns, the expert products) get the same shape of test: a CPU reference
// from the fixtures, the kernel's output, a stated tolerance (README "Kernel parity").
#include "wdot.cuh"
#include "parity_common.h"

#include <algorithm>
#include <cstdlib>

using namespace tlm;

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::printf("GPU error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); std::exit(3); } } while (0)

constexpr int kThreads = 128;

template <int T>
__global__ void k_dot(const uint8_t* w, size_t row_bytes, int cols, const A8g* a, float* out) {
    __shared__ float red[kThreads];
    const uint8_t* row = w + (size_t) blockIdx.x * row_bytes;
    float s = 0.0f;
    for (int hu = threadIdx.x; hu < cols / 16; hu += blockDim.x) s += row_half<T>(row, hu, a[hu / 2]);
    red[threadIdx.x] = s;
    __syncthreads();
    for (int o = blockDim.x / 2; o > 0; o >>= 1) {
        if ((int) threadIdx.x < o) red[threadIdx.x] += red[threadIdx.x + o];
        __syncthreads();
    }
    if (threadIdx.x == 0) out[blockIdx.x] = red[0];
}

__global__ void k_deq(int t, const uint8_t* w, size_t row_bytes, int cols, int blk, int bytes, float* out) {
    const int k = blockIdx.x * blockDim.x + threadIdx.x, r = blockIdx.y;
    if (k >= cols) return;
    const uint8_t* row = w + (size_t) r * row_bytes;
    const bool blocks = blk >= 32;
    out[(size_t) r * cols + k] = deq(t, blocks ? row + (size_t) (k / blk) * bytes : row, blocks ? k % blk : k);
}

static bool launch_dot(int t, const uint8_t* w, size_t rb, int rows, int cols, const A8g* a, float* out) {
    switch (t) {
#define X(TT) case TT: k_dot<TT><<<rows, kThreads>>>(w, rb, cols, a, out); return true;
        TLM_BLOCK_TYPES(X)
#undef X
        default: return false;
    }
}

int main(int argc, char** argv) {
    const std::string dir = argc > 1 ? argv[1] : "fixtures";
    const auto names = parity::manifest(dir);
    if (names.empty()) { std::printf("no fixtures in %s (run engine/kernels/tests/gen_fixtures.py first)\n", dir.c_str()); return 2; }
    int ndev = 0;
    CK(cudaGetDeviceCount(&ndev));
    if (ndev == 0) { std::printf("no GPU\n"); return 2; }
    CK(cudaSetDevice(0));
    int fails = 0, passed = 0, missing = 0;
    std::printf("%-8s %5s %12s %12s  %s\n", "format", "type", "deq max err", "dot max err", "result");
    for (const auto& name : names) {
        parity::Fixture f;
        if (!parity::load(dir, name, f)) { ++fails; continue; }
        const TypeInfo ti = tlm::qtype_info(f.type);
        if (!ti.supported) { ++missing; std::printf("%-8s %5d %12s\n", name.c_str(), f.type, "MISSING"); continue; }
        uint8_t* dw = nullptr; float* dq = nullptr; float* dd = nullptr; A8g* da = nullptr;
        CK(cudaMalloc((void**) &dw, f.raw.size()));
        CK(cudaMalloc((void**) &dq, f.ref.size() * sizeof(float)));
        CK(cudaMalloc((void**) &dd, f.rows * sizeof(float)));
        CK(cudaMemcpy(dw, f.raw.data(), f.raw.size(), cudaMemcpyHostToDevice));
        // (1) decoding
        dim3 g((f.cols + 255) / 256, f.rows);
        k_deq<<<g, 256>>>(f.type, dw, f.row_bytes(), f.cols, ti.blk, ti.bytes, dq);
        CK(cudaGetLastError());
        std::vector<float> got(f.ref.size());
        CK(cudaMemcpy(got.data(), dq, got.size() * sizeof(float), cudaMemcpyDeviceToHost));
        double deq_err = 0;
        for (int r = 0; r < f.rows; ++r) {
            double rmax = 0;
            for (int k = 0; k < f.cols; ++k) { const float v = f.ref[(size_t) r * f.cols + k]; if (std::isfinite(v)) rmax = std::max(rmax, (double) std::fabs(v)); }
            for (int k = 0; k < f.cols; ++k) {
                const size_t i = (size_t) r * f.cols + k;
                if (std::isfinite(f.ref[i])) deq_err = std::max(deq_err, std::fabs((double) got[i] - f.ref[i]) / (rmax > 0 ? rmax : 1.0));
            }
        }
        bool ok = deq_err <= parity::kDeqTol;
        // (2) dot products
        double dot_err = -1;
        if (is_block_type(f.type)) {
            const auto x = parity::activation(f.cols);
            std::vector<float> xq;
            const auto a = parity::quantize_a8(x, xq);
            CK(cudaMalloc((void**) &da, a.size() * sizeof(A8g)));
            CK(cudaMemcpy(da, a.data(), a.size() * sizeof(A8g), cudaMemcpyHostToDevice));
            if (launch_dot(f.type, dw, f.row_bytes(), f.rows, f.cols, da, dd)) {
                CK(cudaGetLastError());
                std::vector<float> out(f.rows);
                CK(cudaMemcpy(out.data(), dd, out.size() * sizeof(float), cudaMemcpyDeviceToHost));
                dot_err = 0;
                for (int r = 0; r < f.rows; ++r) {
                    if (!f.row_finite(r)) continue;
                    double d, mag;
                    parity::ref_dot(f, r, xq, d, mag);
                    dot_err = std::max(dot_err, std::fabs(out[r] - d) / (mag > 0 ? mag : 1.0));
                }
            } else dot_err = 1e9;
            ok = ok && dot_err <= parity::kDotTol;
            CK(cudaFree(da));
        }
        CK(cudaFree(dw)); CK(cudaFree(dq)); CK(cudaFree(dd));
        char de[32] = "-";
        if (dot_err >= 0) std::snprintf(de, sizeof de, "%.2e", dot_err);
        std::printf("%-8s %5d %12.2e %12s  %s\n", name.c_str(), f.type, deq_err, de, ok ? "pass" : "FAIL");
        if (ok) ++passed; else ++fails;
    }
    std::printf("\n%d formats pass, %d fail, %d not in engine/quant.h\n%s\n", passed, fails, missing, fails ? "PARITY FAIL" : "PARITY PASS");
    return fails ? 1 : 0;
}
