// NemoChonk: a whole prompt's kernels (nc_prefill.inc launches them). The maths is nc_kernels.cuh's; what differs is how many tokens a launch
// takes: all N of the prompt's piece, not a window of 16. The norms, stream writes and context memory rows are nc_kernels.cuh's own kernels
// with n_dev null (every column of the grid). One source for CUDA and HIP.
#pragma once
#include "nc_kernels.cuh"

namespace tlm {
namespace q4x {

// GDP over N tokens, in order, 16 at a time through shared memory; the head's rows of the memory stay in registers from the first token to the last.
// g.state is read and written; g.o [N][H Dv] gets the raw outputs (k_pf_nc_gdp_out norms them). g.oq, g.cnt, g.n_dev unused.
// Grid (H, Dv / 32), 128 threads.
__global__ void TLM_LB1(128) k_pf_nc_gdp(const GdpArgs p, int N) {
    constexpr int S = kNcS, RW = 8, CH = kWinMax;
    TLM_SHARED GdpStage st;
    const int h = (int) blockIdx.x, by = (int) blockIdx.y, lane = tlm_lane(), wk = (int) threadIdx.x / TLM_WS, nw = (int) blockDim.x / TLM_WS;
    const int j0 = by * 32 + wk * RW;
    float * M = p.state + (size_t) h * S * S;
    float m[RW][4];
    tlm_pdl_wait();
#pragma unroll
    for (int r = 0; r < RW; ++r)
#pragma unroll
        for (int i = 0; i < 4; ++i) m[r][i] = M[(size_t) (j0 + r) * S + 4 * lane + i];
    const float qs = k_rsqrt((float) S);
    for (int c0 = 0; c0 < N; c0 += CH) {
        const int n = N - c0 < CH ? N - c0 : CH;
        __syncthreads();                            // (every warp is done with the 16 before)
        for (int c = wk; c < n; c += nw) {
            const float * cv = p.cv + (size_t) (c0 + c) * p.cv_stride;
            const float * raw_b = p.beta + (size_t) (c0 + c) * p.raw_stride, * raw_a = p.alpha + (size_t) (c0 + c) * p.raw_stride;
            const float * qk = cv + (size_t) h * S + 4 * lane;
#pragma unroll
            for (int u = -1; u < kNcU; ++u) {
                if (u >= p.U) continue;
                float x[4], ss = 0.0f;
#pragma unroll
                for (int i = 0; i < 4; ++i) { x[i] = qk[(size_t) (u + 1) * p.H * S + i]; ss = tlm_fma(x[i], x[i], ss); }
                const float rn = k_rsqrt(tlm_warp_sum(ss) + 1e-6f);
                float * to = (u < 0 ? st.q[c] : st.k[c][u < 0 ? 0 : u]) + 4 * lane;
#pragma unroll
                for (int i = 0; i < 4; ++i) to[i] = x[i] * rn;
            }
            const float * v = cv + (size_t) p.H * S * (1 + p.U) + (size_t) h * p.Dv + by * 32 + lane;
            for (int u = 0; u < p.U; ++u) st.v[c][u][lane] = v[(size_t) u * p.H * p.Dv];
            if (lane < p.U) st.bt[c][lane] = k_sigm(raw_b[(size_t) lane * p.H + h]);
            if (lane == 0) st.eg[c] = k_exp(k_softplus(raw_a[h] + p.dt[h]) * p.A[h]);
        }
        __syncthreads();
        for (int c = 0; c < n; ++c) {
            const float eg = st.eg[c];
#pragma unroll
            for (int r = 0; r < RW; ++r)
#pragma unroll
                for (int i = 0; i < 4; ++i) m[r][i] *= eg;
            for (int u = 0; u < p.U; ++u) {
                float k[4];
#pragma unroll
                for (int i = 0; i < 4; ++i) k[i] = st.k[c][u][4 * lane + i];
                const float bt = st.bt[c][u];
#pragma unroll
                for (int r = 0; r < RW; ++r) {
                    float d = 0.0f;
#pragma unroll
                    for (int i = 0; i < 4; ++i) d = tlm_fma(m[r][i], k[i], d);
                    const float dl = (st.v[c][u][wk * RW + r] - tlm_warp_sum(d)) * bt;
#pragma unroll
                    for (int i = 0; i < 4; ++i) m[r][i] = tlm_fma(dl, k[i], m[r][i]);
                }
            }
            float q[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) q[i] = st.q[c][4 * lane + i];
#pragma unroll
            for (int r = 0; r < RW; ++r) {
                float y = 0.0f;
#pragma unroll
                for (int i = 0; i < 4; ++i) y = tlm_fma(m[r][i], q[i], y);
                y = tlm_warp_sum(y);
                if (lane == 0) p.o[(size_t) (c0 + c) * p.o_stride + (size_t) h * p.Dv + j0 + r] = y * qs;
            }
        }
    }
#pragma unroll
    for (int r = 0; r < RW; ++r)
#pragma unroll
        for (int i = 0; i < 4; ++i) M[(size_t) (j0 + r) * S + 4 * lane + i] = m[r][i];
    tlm_pdl_trigger();
}
// rms_norm(o silu(z)) w over a head's Dv numbers, as 8-bit blocks: a warp a (token, head). Grid ceil(N H / 4), 128 threads.
__global__ void __launch_bounds__(128) k_pf_nc_gdp_out(const GdpArgs p, int N) {
    tlm_pdl_wait();
    const int at = (int) blockIdx.x * 4 + (int) threadIdx.x / TLM_WS, c = at / p.H, h = at % p.H, lane = tlm_lane(), gy = p.Dv / 32;
    if (at < N * p.H) {
        float y[4], ss = 0.0f;
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            y[g] = 0.0f;
            if (g < gy) {
                const size_t i = (size_t) h * p.Dv + 32 * g + lane;
                y[g] = p.o[(size_t) c * p.o_stride + i] * k_silu(p.z[(size_t) c * p.raw_stride + i]);
                ss = tlm_fma(y[g], y[g], ss);
            }
        }
        const float sc = k_rsqrt(tlm_warp_sum(ss) / (float) p.Dv + p.eps);
#pragma unroll
        for (int g = 0; g < 4; ++g)
            if (g < gy) {
                const size_t i = (size_t) h * p.Dv + 32 * g + lane;
                a8_put(p.oq + (size_t) c * p.oq_stride + i / 32, y[g] * sc * p.w[i]);
            }
    }
    tlm_pdl_trigger();
}
// rows of K numbers through the activation, as 8-bit blocks. Grid ceil(rows K / 32 / 8), 256 threads, a warp a block.
__global__ void __launch_bounds__(256) k_pf_nc_act(const float * x, int K, int rows, A8g * out, float clamp) {
    tlm_pdl_wait();
    const int64_t b = (int64_t) blockIdx.x * 8 + threadIdx.x / TLM_WS;
    if (b < (int64_t) rows * (K / 32)) a8_put(out + b, nc_act(x[b * 32 + tlm_lane()], clamp));
    tlm_pdl_trigger();
}

} // namespace q4x
} // namespace tlm
