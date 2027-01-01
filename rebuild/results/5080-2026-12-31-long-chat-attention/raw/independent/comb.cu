// setting 2's accuracy: k_attn + k_attn_comb at 32 parts and k_attn_w + comb at S parts, each against a double-precision answer
#include "C:/dev/tierlm-rebuild/engine/kernels/attn.cuh"
#include <cstdio>
#include <vector>
#include <random>
#include <cmath>
#include <cstring>
#include <algorithm>
using namespace tlm;
#define CK(x) do { auto e_ = (x); if ((int) e_ != 0) { std::printf("ERROR %d line %d\n", (int) e_, __LINE__); return; } } while (0)
static cudaStream_t s;
template <int HD, int KV, int GM> static void run(const char * nm, int NH, int NKV, int L, float amp) {
    const int64_t hb = kv_row_bytes(KV, HD), cell = hb * NKV; std::mt19937 r(L + (int) amp); std::normal_distribution<float> nd; const int W = 16, G = NH / NKV;
    std::vector<uint8_t> k(cell * (L + 16)), v(k.size()); auto fill = [&](std::vector<uint8_t> & c) { if (KV == KV_F16) for (size_t i = 0; i < c.size() / 2; ++i) ((uint16_t *) c.data())[i] = __half_as_ushort(__float2half(nd(r))); else { for (auto & b : c) b = (uint8_t) r(); for (size_t b = 0; b + 34 <= c.size(); b += 34) *(uint16_t *) &c[b] = __half_as_ushort(__float2half(0.01f)); } }; fill(k); fill(v);
    std::vector<float> q(W * NH * HD); for (auto & x : q) x = amp * nd(r); std::vector<int> pos(W); for (int c = 0; c < W; ++c) pos[c] = L - 1 + c; int n = W;
    uint8_t * dk, * dv; float * dq; int * dp, * dn; CK(cudaMalloc(&dk, k.size())); CK(cudaMalloc(&dv, v.size())); CK(cudaMalloc(&dq, q.size() * 4)); CK(cudaMalloc(&dp, 64)); CK(cudaMalloc(&dn, 4));
    CK(cudaMemcpy(dk, k.data(), k.size(), cudaMemcpyHostToDevice)); CK(cudaMemcpy(dv, v.data(), v.size(), cudaMemcpyHostToDevice)); CK(cudaMemcpy(dq, q.data(), q.size() * 4, cudaMemcpyHostToDevice)); CK(cudaMemcpy(dp, pos.data(), 64, cudaMemcpyHostToDevice)); CK(cudaMemcpy(dn, &n, 4, cudaMemcpyHostToDevice));
    auto num = [&](const uint8_t * row, int i) -> double { if (KV == KV_F16) return __half2float(__ushort_as_half(((const uint16_t *) row)[i])); const uint8_t * b = row + i / 32 * 34; return (double) __half2float(__ushort_as_half(*(const uint16_t *) b)) * (int8_t) b[2 + i % 32]; };
    const int cs[] = {0, 15}; std::vector<double> ex(2 * NH * HD); const float scale = 1.0f / std::sqrt((float) HD);
    for (int ci = 0; ci < 2; ++ci) for (int h = 0; h < std::min(NH, 4); ++h) { const int g = h / G, Lc = pos[cs[ci]] + 1; std::vector<double> sc(Lc); double M = -1e300; for (int i = 0; i < Lc; ++i) { double d = 0; const uint8_t * row = &k[i * cell + g * hb]; for (int j = 0; j < HD; ++j) d += num(row, j) * q[(size_t) cs[ci] * NH * HD + h * HD + j]; sc[i] = d * scale; M = std::max(M, sc[i]); } double den = 0; double * o = &ex[(ci * NH + h) * HD]; for (int i = 0; i < Lc; ++i) { const double w = std::exp(sc[i] - M); den += w; const uint8_t * row = &v[i * cell + g * hb]; if (w > 1e-30) for (int j = 0; j < HD; ++j) o[j] += w * num(row, j); } for (int j = 0; j < HD; ++j) o[j] /= den; }
    std::printf("%-14s L %6d q x%-3g", nm, L, amp);
    for (int S : {0, 32, 60, 84, 170, 512}) { const int S1 = S ? S : 32; float * po, * o; A8g * oq; const size_t nm_ = (size_t) W * NH * S1; CK(cudaMalloc(&po, nm_ * (HD + 2) * 4)); CK(cudaMalloc(&o, W * NH * HD * 4)); CK(cudaMalloc(&oq, sizeof(A8g) * W * NH * HD / 32)); CK(cudaMemset(po, 0xCD, nm_ * (HD + 2) * 4));
        AttArgs a; std::memset(&a, 0, sizeof a); a.q = dq; a.q_stride = NH * HD; a.k_cache = dk; a.v_cache = dv; a.k_cell = a.v_cell = cell; a.part_o = po; a.part_m = po + nm_ * HD; a.part_l = a.part_m + nm_; a.n_head = NH; a.n_kv = NKV; a.scale = scale; a.R = 1; a.pos = dp; a.n_dev = dn; a.split = S1; a.min_chunk = S1 != 32 ? 64 : 0;
        if (S) k_attn_w<HD, KV, GM><<<dim3(NKV, S1, W), 256, 0, s>>>(a); else k_attn<HD, KV><<<dim3(NKV, S1, W), 256, 0, s>>>(a);
        AttCombArgs c; std::memset(&c, 0, sizeof c); c.part_o = a.part_o; c.part_m = a.part_m; c.part_l = a.part_l; c.o = o; c.o_stride = NH * HD; c.oq = oq; c.oq_stride = NH * HD / 32; c.n_head = NH; c.hd = HD; c.n_dev = dn; c.split = S1; k_attn_comb<<<dim3(NH, W), HD, 0, s>>>(c); CK(cudaStreamSynchronize(s));
        std::vector<float> ho(W * NH * HD); CK(cudaMemcpy(ho.data(), o, ho.size() * 4, cudaMemcpyDeviceToHost)); double e2 = 0, n2 = 0; for (int ci = 0; ci < 2; ++ci) for (int h = 0; h < std::min(NH, 4); ++h) for (int j = 0; j < HD; ++j) { const double x = ex[(ci * NH + h) * HD + j], d = ho[(size_t) (cs[ci] * NH + h) * HD + j] - x; e2 += d * d; n2 += x * x; }
        std::printf(" | %s%d %.2e", S ? "new " : "old ", S1, std::sqrt(e2 / n2)); cudaFree(po); cudaFree(o); cudaFree(oq); }
    std::puts(""); cudaFree(dk); cudaFree(dv); cudaFree(dq); cudaFree(dp); cudaFree(dn);
}
int main() { cudaStreamCreate(&s); std::puts("relative error (RMS) against double precision");
    for (int L : {500, 6000, 30000, 100000}) for (float a : {0.2f, 1.0f, 8.0f}) { run<128, KV_F16, 4>("128 f16", 6, 2, L, a); run<256, KV_Q8_0, 4>("256 q8_0", 4, 1, L, a); run<256, KV_F16, 8>("256 f16 8", 8, 1, L, a); } }
