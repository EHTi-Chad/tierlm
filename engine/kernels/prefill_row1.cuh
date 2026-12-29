// tierlm engine, kernel library: one float row against every token of a prompt (the shared expert's gate row: 1 x K against N x K floats).
//
//   k_pf_row1<T>   out[c * stride] = sum_k w[k] h[c][k], floats throughout. prefill_hc.cuh's k_pf_router does this as a 64-row product in K / 64
//                  pieces with a second launch to add them (0.15 ms for 4,096 tokens of 2,048 on an RTX 5080: 63 of its 64 rows are empty); here a
//                  warp takes a token, the row lies in shared memory once a block, and there is nothing to add afterwards.
//
// The sum's order: lane l adds its numbers k = l, l + 32, .. in rising order, then the 32 lanes are added pairwise (tlm_warp_sum). Not bit for bit
// k_pf_router's (64 at a time, then the pieces): as near the exact sum.
#pragma once
#include "wgemv.cuh"
#include "wexp_pipe.cuh"

namespace tlm {

constexpr int kPfRow1K = 8192;                                  // widest row
static inline size_t pf_row1_smem(int K) { return (size_t) K * sizeof(float); }

// Grid ceil(N / 8); 256 threads; dynamic shared memory pf_row1_smem(K). K a multiple of 32, at most kPfRow1K. T: T_F32, T_F16, T_BF16
template <int T>
__global__ void __launch_bounds__(256) k_pf_row1(const uint8_t * w, const float * h, int64_t h_stride, int K, int N, float * out, int64_t stride) {
    TLM_DYN_SMEM(float, ws);
    const int tid = (int) threadIdx.x, lane = tid & 31, c = (int) blockIdx.x * 8 + (tid >> 5);
    for (int k = tid; k < K; k += 256) ws[k] = wf<T>(w, k);     // (weights: before the wait)
    tlm_pdl_wait();
    __syncthreads();
    if (c < N) {
        const float * x = h + (size_t) c * h_stride;
        float a0 = 0.0f, a1 = 0.0f;                             // (two sums: an addition doesn't wait for the one before)
        int k = lane;
        for (; k + 32 < K; k += 64) { a0 = tlm_fma(ws[k], x[k], a0); a1 = tlm_fma(ws[k + 32], x[k + 32], a1); }
        if (k < K) a0 = tlm_fma(ws[k], x[k], a0);
        const float s = tlm_warp_sum(a0 + a1);
        if (lane == 0) out[(size_t) c * stride] = s;
    }
    tlm_pdl_trigger();
}

// rows r0 .. r0 + rows of a product made in pieces (k_gemm_h16's or k_pf_router's out [piece][c][ne]) added up: out [c * stride + e] = the pieces' sums of
// row r0 + e, in k_pf_router_sum's order. For one product whose rows belong to two outputs (the indexer's queries and keys). Grid (ceil(rows / 256), N); 256 threads
__global__ void __launch_bounds__(256) k_pf_pieces_sum(const float * in, int pieces, int ne, int N, int r0, int rows, float * out, int64_t stride) {
    tlm_pdl_wait();
    const int e = (int) (blockIdx.x * 256 + threadIdx.x), c = (int) blockIdx.y;
    if (e < rows) {
        float s = 0.0f;
        for (int q = 0; q < pieces; ++q) s += in[((size_t) q * N + c) * ne + r0 + e];
        out[(size_t) c * stride + e] = s;
    }
    tlm_pdl_trigger();
}

// rows of a float matrix (T_F32, T_F16, T_BF16) as f16 at xp_pos, for k_gemm_h16 (k_pf_f16 for weights of any float type). Grid (ceil(K / 256), rows); 256 threads
template <int T>
__global__ void __launch_bounds__(256) k_pf_w16(const uint8_t * w, int64_t row_bytes, int K, uint16_t * out) {
    tlm_pdl_wait();
    const int i = (int) (blockIdx.x * 256 + threadIdx.x);
    if (i < K) out[(size_t) blockIdx.y * K + xp_pos(i)] = (uint16_t) f2h_bits(wf<T>(w + (int64_t) blockIdx.y * row_bytes, i));
    tlm_pdl_trigger();
}

} // namespace tlm
