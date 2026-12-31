// q4x_hc_st.cuh (the mixer in two launches) beside q4x_hcread.cuh's k_hc_read (one launch, NVIDIA) on a card: the same bits? and the times. What lies past the window is poisoned.
// NVIDIA: hc_st_gpu.bat OUTDIR. AMD: compiled only (-DTLM_HIP), for its machine code
#include "../../families/qwen4exp/q4x_hc_st.cuh"
#include <chrono>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>
using namespace tlm; using namespace tlm::q4x;
#if !defined(TLM_HIP)
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::printf("%s: %s\n", #x, cudaGetErrorString(e_)); exit(1); } } while (0)
template <class T> static T * dev(const std::vector<T> & v) { T * p; CK(cudaMalloc((void **) &p, v.size() * sizeof(T))); CK(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice)); return p; }
int main() {
    constexpr int E = 2048, HC = 4, R = 256, NC = 16;
    std::mt19937 rng(5); std::normal_distribution<float> nd;
    auto rows = [&](int64_t blocks) { std::vector<uint8_t> w((size_t) blocks * 34); for (auto & b : w) b = (uint8_t) rng(); for (int64_t i = 0; i < blocks; ++i) { const uint16_t h = (uint16_t) (0x1400 + rng() % 0x0800); std::memcpy(&w[(size_t) i * 34], &h, 2); } return w; };
    uint8_t * down = dev(rows((int64_t) R * HC * E / 32)), * inj = dev(rows((int64_t) HC * HC * E / 32)), * up = dev(rows((int64_t) HC * E * R / 32));
    std::vector<float> xv((size_t) (NC + 1) * HC * E), wv((size_t) HC * E); for (auto & f : xv) f = nd(rng) * 3.0f; for (auto & f : wv) f = 0.5f + 0.2f * nd(rng);
    float * X = dev(xv), * gain = dev(wv);
    const std::vector<float> bad((size_t) (NC + 1) * E, -7.0f), badp((size_t) NC * 8 * (R + 8), 0.0f);
    int * gave, * nd_; CK(cudaMallocHost((void **) &gave, 4)); *gave = 0; CK(cudaMalloc((void **) &nd_, 4));
    std::vector<unsigned> z(8 * kHcrApart, 0u); unsigned * ctr = dev(z);
    CK(cudaFuncSetAttribute((const void *) k_hc_read<E, R, 16>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) hcr_smem<E, R>(16)));
    CK(cudaFuncSetAttribute((const void *) k_hc_read<E, R, 8>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) hcr_smem<E, R>(8)));
    CK(cudaFuncSetAttribute((const void *) k_hc_dn_st, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) hc_dn_st_smem()));
    CK(cudaFuncSetAttribute((const void *) k_hc_up_st, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) hc_up_st_smem()));
    int wrong = 0;
    for (int n : {1, 3, 8, 11, 16}) for (int in = 0; in < 2; ++in) {
        CK(cudaMemcpy(nd_, &n, 4, cudaMemcpyHostToDevice));
        struct Out { float * h, * hq, * inj, * part, * ssq; } o[2]; HcReadArgs a[2]; double ms[2] = {1e9, 1e9};
        for (int i = 0; i < 2; ++i) {
            o[i] = {dev(bad), dev(bad), dev(bad), dev(badp), dev(badp)};
            std::memset(&a[i], 0, sizeof a[i]);
            a[i].X = X; a[i].X_stride = HC * E; a[i].w = gain; a[i].down = down; a[i].inject = in ? inj : nullptr; a[i].up = up; a[i].part = o[i].part; a[i].ssq = o[i].ssq; a[i].h = o[i].h; a[i].h_stride = E;
            a[i].hq = (A8g *) o[i].hq; a[i].hq_stride = E / 32; a[i].injf = in ? o[i].inj : nullptr; a[i].injf_stride = HC; a[i].s = 0.25f; a[i].up_scale = 1.0f; a[i].eps = 1e-6f; a[i].n_dev = nd_; a[i].ctr = ctr; a[i].gave_up = gave;
        }
        const int blocks = hcr_blocks(Hcr<E, R, 16>::items(in != 0), 84);
        for (int r = 0; r < 5; ++r) for (int i = 0; i < 2; ++i) {
            CK(cudaDeviceSynchronize()); const auto t = std::chrono::steady_clock::now();
            for (int k = 0; k < 80; ++k) {
                if (i) { k_hc_dn_st<<<dim3(8, R / 32 + in), 256, hc_dn_st_smem()>>>(a[1], R); k_hc_up_st<<<E / 32, 256, hc_up_st_smem()>>>(a[1], R); }
                else if (n <= 8) k_hc_read<E, R, 8><<<blocks, 256, hcr_smem<E, R>(8)>>>(a[0]);
                else k_hc_read<E, R, 16><<<blocks, 256, hcr_smem<E, R>(16)>>>(a[0]);
            }
            CK(cudaGetLastError()); CK(cudaDeviceSynchronize());
            const double d = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count(); if (d < ms[i]) ms[i] = d;
        }
        auto differ = [&](float * p, float * q, size_t c) { std::vector<uint32_t> u(c), v(c); CK(cudaMemcpy(u.data(), p, c * 4, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(v.data(), q, c * 4, cudaMemcpyDeviceToHost)); size_t d = 0; for (size_t i = 0; i < c; ++i) d += u[i] != v[i]; return d; };
        const size_t dh = differ(o[0].h, o[1].h, bad.size()), dq = differ(o[0].hq, o[1].hq, bad.size()), di = differ(o[0].inj, o[1].inj, bad.size());
        std::vector<float> h(E); CK(cudaMemcpy(h.data(), o[1].h, E * 4, cudaMemcpyDeviceToHost)); double m = 0; int nan = 0; for (float f : h) { m += fabs(f); nan += !(f == f); }
        wrong += dh || dq || di || nan || *gave || m == 0;
        std::printf("%2d tokens, %s: one launch %.3f ms for 80 mixers, two %.3f | differ: h %zu, 8-bit h %zu, inject %zu; not numbers %d, mean |h| %.3f%s\n", n, in ? "injects" : "plain  ", ms[0], ms[1], dh, dq, di, nan, m / E, dh || dq || di || nan || *gave ? "  WRONG" : "");
        for (auto & x : o) for (float * p : {x.h, x.hq, x.inj, x.part, x.ssq}) cudaFree(p);
    }
    std::printf(wrong ? "%d cases WRONG\n" : "all the same bits\n", wrong);
    return wrong != 0;
}
#else
int main() { return 0; }
#endif
