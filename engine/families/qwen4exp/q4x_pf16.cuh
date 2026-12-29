// tierlm engine, Qwen4's prompt reader: the n-gram step's two kernels that touch the streams, for streams kept as BF16 (prefill_hc16.cuh;
// TIERLM_Q4X_PREFILL_BF16=1). k_pf_ple_gate and k_pf_ple_conv of q4x_kernels.cuh with X16 in place of p.X: the same sums in the same order, the
// streams read as the BF16 numbers they are and what the convolution adds rounded to BF16.
#pragma once
#if defined(TLM_HAS_PF16)

namespace tlm {
namespace q4x {

// Grid N; 1024 threads (HC E up to 16,384, E a multiple of 32, HC up to 4)
__global__ void __launch_bounds__(1024) k_pf16_ple_gate(const PfPleP p, const uint16_t * X16) {
    TLM_SHARED float part[32][16];
    TLM_SHARED float gs[4], rg[4];
    tlm_pdl_wait();
    const int c = blockIdx.x, tid = threadIdx.x, T = blockDim.x, KH = p.HC * p.E, lane = tlm_lane();
    const float * key = p.key + (int64_t) c * KH, * val = p.val + (int64_t) c * p.E;
    const uint16_t * x = X16 + (int64_t) c * KH;
    float s[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) s[i] = 0.0f;
    for (int i = tid; i < KH; i += T) {
        const int k = i / p.E;
        const float a = key[i], b = bf16_f(x[i]), v = val[i % p.E], ab = a * p.nk[i] * b * p.nq[i];
#pragma unroll
        for (int m = 0; m < 4; ++m) if (m == k) { s[4 * m] += a * a; s[4 * m + 1] += b * b; s[4 * m + 2] += ab; s[4 * m + 3] += v * v; }
    }
#pragma unroll
    for (int i = 0; i < 16; ++i) { const float v = tlm_warp_sum(s[i]); if (lane == 0) part[tid / TLM_WS][i] = v; }
    __syncthreads();
    if (tid < TLM_WS) {
        float t[16];
#pragma unroll
        for (int i = 0; i < 16; ++i) t[i] = tlm_warp_sum(lane < T / TLM_WS ? part[lane][i] : 0.0f);
        if (lane < p.HC) {
            float q[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
            for (int m = 0; m < 4; ++m) if (m == lane) { q[0] = t[4 * m]; q[1] = t[4 * m + 1]; q[2] = t[4 * m + 2]; q[3] = t[4 * m + 3]; }
            const float dot = q[2] * k_rsqrt(q[0] / p.E + p.eps) * k_rsqrt(q[1] / p.E + p.eps) / sqrtf((float) p.E);
            const float r = sqrtf(fmaxf(fabsf(dot), 1e-6f)), gt = sigm_f(dot < 0.0f ? -r : r);
            gs[lane] = gt; rg[lane] = k_rsqrt(gt * gt * q[3] / p.E + p.eps);
            p.gt[(int64_t) c * p.HC + lane] = gt;
        }
    }
    __syncthreads();
    for (int i = tid; i < KH; i += T) p.g[(int64_t) c * KH + i] = val[i % p.E] * gs[i / p.E] * rg[i / p.E] * p.nc[i];
    tlm_pdl_trigger();
}
// Grid (ceil(HC E / 256), ceil(N / 32)); 256 threads
__global__ void __launch_bounds__(256) k_pf16_ple_conv(const PfPleP p, uint16_t * X16) {
    tlm_pdl_wait();
    const int KH = p.HC * p.E, ch = blockIdx.x * 256 + threadIdx.x, SL = (p.K - 1) * p.DIL, c1 = blockIdx.y * 32 + 32 < p.N ? blockIdx.y * 32 + 32 : p.N;
    if (ch < KH) {
        const int e = ch % p.E, k = ch / p.E;
        for (int c = blockIdx.y * 32; c < c1; ++c) {
            float acc = 0.0f;
            for (int t = 0; t < p.K; ++t) {
                const int src = c + t * p.DIL - SL;
                acc += (src < 0 ? p.state[(int64_t) (src + SL) * KH + ch] : p.g[(int64_t) src * KH + ch]) * p.conv[(int64_t) ch * p.K + t];
            }
            uint16_t * x = X16 + (int64_t) c * KH + ch;
            *x = (uint16_t) bf16_of(bf16_f(*x) + (p.val[(int64_t) c * p.E + e] * p.gt[(int64_t) c * p.HC + k] + silu_f(acc)));
        }
    }
    tlm_pdl_trigger();
}

} // namespace q4x
} // namespace tlm
#endif
