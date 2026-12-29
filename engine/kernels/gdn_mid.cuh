// tierlm engine, kernel library: DeltaNet's middle for a check's window of up to 16 tokens, a block a value head.
//
//   k_gdn_one   k_gdn<true, false>'s job (gdn.cuh), arguments and results: q and k normed, beta, decay, the tokens run through the memory in order,
//               the gated norm, the 8-bit blocks for the output product. The memory is only read.
//
// The same bits as that kernel: every number comes from the same operations in the same order. What is different:
//   - A block is a whole head (128 rows of the memory, 16 warps of 8), so the gated norm finds the outputs in shared memory. k_gdn's 4 blocks a head
//     meet through a counter and card memory, and the last one starts the norm only then.
//   - A warp stages one token (q, k, v, the gate's input, beta, decay): one round of loads for the window.
//   - A warp's 8 row sums are taken together (gdn_sum8): 9 exchanges between lanes, not 40. Adding a pair gives the same bits from either side, and the
//     pairs are tlm_warp_sum's, so the sums are too.
//
// UNDO. It writes the 8-bit blocks and nothing else: not the memory, not the convolution's state, not its inputs. So a refused token has left nothing to
// take back, and the commit (k_gdn_commit_all, or k_gdn<false, true> and k_gdn_conv_commit) replays the kept tokens afterwards, unchanged.
//
// Tried on an RTX 5080 and dropped (rebuild/results/5080-2026-12-29-replies-kernels): every token's delta left for a commit without dot products (the
// commit waits for the card's memory, not for sums), and a plain step's memory and convolution state written by this kernel (no faster than k_gdn's pair).
#pragma once
#include "gdn.cuh"

namespace tlm {

static_assert(kGdnS == 128 && kWinMax == 16, "gdn_mid.cuh: a head of 128 is 16 warps of 8 rows, a warp a token");

// lane l of 32 holds a share of 8 sums; afterwards it holds the whole sum gdn_sum8_row(l), as tlm_warp_sum gives it
static __device__ __forceinline__ int gdn_sum8_row(int lane) { return ((lane >> 4) & 1) * 4 + ((lane >> 3) & 1) * 2 + ((lane >> 2) & 1); }
static __device__ __forceinline__ int gdn_sum8_lane(int row) { return ((row >> 2) & 1) * 16 + ((row >> 1) & 1) * 8 + (row & 1) * 4; }   // (the first of the 4 that hold it)
static __device__ __forceinline__ float gdn_sum8(const float (&d)[8], int lane) {
    const bool a = (lane & 16) != 0, b = (lane & 8) != 0, c = (lane & 4) != 0;
    float t[4], u[2];
#pragma unroll
    for (int i = 0; i < 4; ++i) t[i] = (a ? d[i + 4] : d[i]) + tlm_shfl_xor(a ? d[i] : d[i + 4], 16);
#pragma unroll
    for (int i = 0; i < 2; ++i) u[i] = (b ? t[i + 2] : t[i]) + tlm_shfl_xor(b ? t[i] : t[i + 2], 8);
    float v = (c ? u[1] : u[0]) + tlm_shfl_xor(c ? u[0] : u[1], 4);
    v += tlm_shfl_xor(v, 2);
    v += tlm_shfl_xor(v, 1);
    return v;
}

// Grid (Hv); 512 threads. Not used of GdnArgs: o and cnt (neither is written), gdn_v, early. sh (several conversations) must be null: k_gdn_sh runs those.
__global__ void TLM_LB1(512) k_gdn_one(const GdnArgs p) {
    constexpr int S = kGdnS, RW = 8;
    TLM_SHARED float qn[kWinMax][S], kn[kWinMax][S], vs[kWinMax][S], ys[kWinMax][S];     // 32 KB
    TLM_SHARED float bts[kWinMax], egs[kWinMax];
    const int iv = (int) blockIdx.x, kh = p.grouped ? iv / (p.Hv / p.Hk) : iv % p.Hk;
    const int lane = tlm_lane(), wk = (int) threadIdx.x / TLM_WS, j0 = wk * RW;
    const float * M = p.state + (size_t) iv * S * S;
    float m[RW][4];                                 // (its own memory, constants: read before the dependency wait)
#pragma unroll
    for (int r = 0; r < RW; ++r)
#pragma unroll
        for (int i = 0; i < 4; ++i) m[r][i] = M[(size_t) (j0 + r) * S + 4 * lane + i];
    float nw[4];
#pragma unroll
    for (int g = 0; g < 4; ++g) nw[g] = p.norm_w[32 * g + lane];
    const float dt = p.dt[iv], A = p.A[iv];
    tlm_pdl_wait();
    tlm_pdl_trigger();                              // (the next launch may take its place now; it waits for this one's end)
    const int n = win_n(p.n_dev), c0 = wk;          // this warp's token
    const float qs = k_rsqrt((float) S);
    float z[4];
#pragma unroll
    for (int g = 0; g < 4; ++g) z[g] = 0.0f;
    if (c0 < n) {
        const float * cv = p.cv + (size_t) c0 * p.cv_stride, * ba = p.ba + (size_t) c0 * p.ba_stride;
        const float * zp = p.z + (size_t) c0 * p.z_stride + (size_t) iv * S;
        float q[4], k[4], v[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            q[i] = cv[(size_t) kh * S + 4 * lane + i];
            k[i] = cv[(size_t) (p.Hk + kh) * S + 4 * lane + i];
            v[i] = cv[(size_t) 2 * p.Hk * S + (size_t) iv * S + 4 * lane + i];
            z[i] = zp[32 * i + lane];
        }
        const float br = ba[gdn_beta_at(p, iv)], ar = ba[gdn_alpha_at(p, iv)];
        float sq = 0.0f, sk = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) { sq = tlm_fma(q[i], q[i], sq); sk = tlm_fma(k[i], k[i], sk); }
        const float rq = k_rsqrt(tlm_warp_sum(sq) + p.eps), rk = k_rsqrt(tlm_warp_sum(sk) + p.eps);
#pragma unroll
        for (int i = 0; i < 4; ++i) { qn[c0][4 * lane + i] = q[i] * rq; kn[c0][4 * lane + i] = k[i] * rk; vs[c0][4 * lane + i] = v[i]; }
        if (lane == 0) {
            bts[c0] = k_sigm(br);
            egs[c0] = k_exp(k_softplus(ar + dt) * A);
        }
    }
    __syncthreads();
    const int mine = gdn_sum8_row(lane);            // the row whose sums this lane ends up with
    const bool put = (lane & 3) == 0;
    for (int c = 0; c < n; ++c) {
        float q[4], k[4], d[RW], y[RW];
#pragma unroll
        for (int i = 0; i < 4; ++i) { q[i] = qn[c][4 * lane + i]; k[i] = kn[c][4 * lane + i]; }
        const float bt = bts[c], eg = egs[c];
#pragma unroll
        for (int r = 0; r < RW; ++r) {
            d[r] = 0.0f;
#pragma unroll
            for (int i = 0; i < 4; ++i) { m[r][i] *= eg; d[r] = tlm_fma(m[r][i], k[i], d[r]); }
        }
        const float dm = (vs[c][j0 + mine] - gdn_sum8(d, lane)) * bt;
#pragma unroll
        for (int r = 0; r < RW; ++r) {
            const float dl = tlm_shfl(dm, gdn_sum8_lane(r));
            y[r] = 0.0f;
#pragma unroll
            for (int i = 0; i < 4; ++i) { m[r][i] = tlm_fma(dl, k[i], m[r][i]); y[r] = tlm_fma(m[r][i], q[i], y[r]); }
        }
        const float ym = gdn_sum8(y, lane) * qs;
        if (put) ys[c][j0 + mine] = ym;
    }
    __syncthreads();
    if (c0 < n) {                                   // the gated norm of this warp's token
        float y[4], s[4];
#pragma unroll
        for (int g = 0; g < 4; ++g) { y[g] = ys[c0][32 * g + lane]; s[g] = tlm_warp_sum(y[g] * y[g]); }
        const float ss = (s[0] + s[2]) + (s[1] + s[3]);         // (block_sum's order over 4 warps)
        const float rs = k_rsqrt(ss / (float) S + p.eps);
#pragma unroll
        for (int g = 0; g < 4; ++g)
            a8_put(p.oq + (size_t) c0 * p.oq_stride + ((size_t) iv * S) / 32 + g, y[g] * rs * nw[g] * (p.sig_gate ? k_sigm(z[g]) : k_silu(z[g])));
    }
}

#define TLM_HAS_GDN_ONE 1

} // namespace tlm
