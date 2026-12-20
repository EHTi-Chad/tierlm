// tierlm engine, kernel library tier P: the gated DeltaNet memory for a window of tokens (KERNEL_LIST K5, K6).
// Reference maths: src/model/build.cpp (Gated DeltaNet layers: ggml_gated_delta_net after the convolution), the token
// engine's k_dnrec (fused) / k_dngate.
//
// Inputs per token c (the convolution already applied by wgemv_epi.cuh's WE_CONV): q, k (Hk heads of S) and v (Hv heads
// of S) after silu; beta_raw, alpha_raw (Hv each) from the beta/alpha product. Per value head iv (key head kh = iv / (Hv /
// Hk) when grouped, else iv % Hk), with the memory M (S x S, kept transposed: M[j S + i] = S[i][j], as ggml keeps it):
//
//   q, k normed to length 1: x / sqrt(sum x^2 + eps);  beta = sigmoid(beta_raw);  g = exp(softplus(alpha_raw + dt) * A)
//   M *= g;  delta[j] = (v[j] - M[j] . k) beta;  M[j] += delta[j] k;  o[j] = M[j] . q / sqrt(S)
//
// tokens in order. The window step (k_gdn<true, false>) starts from the committed memory, runs the n tokens and writes
// only the outputs, leaving the memory as it was; after the check, k_gdn<false, true> replays the accepted tokens (count
// from device memory) from the same kept inputs and writes the memory: the same operations in the same order, so the
// memory is exactly what a step over the accepted tokens alone would leave. Plain decode (always accepted): <true, true>.
//
// With outputs, the last of a head's 4 blocks also makes the gated norm for every token: rms_norm(o) * w * sigmoid(z)
// (Qwen4 / Flash-Next) or silu(z), as 8-bit blocks for the out product.
//
// Block: a value head's quarter of the rows (4 warps x 8 rows); a lane holds 4 of a row's S = 128 numbers.
#pragma once
#include "kcommon.cuh"

namespace tlm {

constexpr int kGdnS = 128;

struct GdnArgs {
    float * state;                                  // [Hv][S][S], transposed
    const float * cv; int cv_stride;                // per token: [q Hk*S | k Hk*S | v Hv*S], after the convolution's silu
    const float * ba; int ba_stride;                // per token: [beta_raw Hv | alpha_raw Hv]
    const float * dt, * A;                          // [Hv]: the decay's bias, A (= -exp(A_log))
    float * o; int o_stride;                        // [Hv * S] per token
    const float * z; int z_stride;                  // the output gate's input [Hv * S] per token
    const float * norm_w;                           // [S]
    A8g * oq; int oq_stride;                        // [Hv * S / 32] per token
    int * cnt;                                      // [Hv] counters, 0 before and after
    int sig_gate;                                   // 1: sigmoid(z), 0: silu(z)
    int Hk, Hv, grouped;
    float eps;
    const int * n_dev;                              // OUT: the window width; commit: the accepted count
};

// Grid (Hv, 4); 128 threads.
template <bool OUT, bool WRITE>
__global__ void __launch_bounds__(128) k_gdn(const GdnArgs p) {
    constexpr int S = kGdnS, RW = 8;
    TLM_SHARED int last;
    TLM_SHARED float scratch[32];
    const int iv = (int) blockIdx.x;
    const int kh = p.grouped ? iv / (p.Hv / p.Hk) : iv % p.Hk;
    const int lane = tlm_lane(), wk = (int) threadIdx.x / TLM_WS;
    const int j0 = (int) blockIdx.y * 32 + wk * RW;
    float * M = p.state + (size_t) iv * S * S;
    float m[RW][4];                                 // (its own memory: read before the dependency wait)
#pragma unroll
    for (int r = 0; r < RW; ++r)
#pragma unroll
        for (int i = 0; i < 4; ++i) m[r][i] = M[(size_t) (j0 + r) * S + 4 * lane + i];
    tlm_pdl_wait();
    int n;
    if (OUT) n = win_n(p.n_dev);
    else n = *p.n_dev < 0 ? 0 : *p.n_dev > kWinMax ? kWinMax : *p.n_dev;
    const float qs = k_rsqrt((float) S);
    for (int c = 0; c < n; ++c) {
        const float * cv = p.cv + (size_t) c * p.cv_stride;
        float q[4], k[4];
        float sq = 0.0f, sk = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            q[i] = cv[(size_t) kh * S + 4 * lane + i];
            k[i] = cv[(size_t) (p.Hk + kh) * S + 4 * lane + i];
            sq = tlm_fma(q[i], q[i], sq);
            sk = tlm_fma(k[i], k[i], sk);
        }
        const float rq = k_rsqrt(tlm_warp_sum(sq) + p.eps), rk = k_rsqrt(tlm_warp_sum(sk) + p.eps);
#pragma unroll
        for (int i = 0; i < 4; ++i) { q[i] *= rq; k[i] *= rk; }
        const float * ba = p.ba + (size_t) c * p.ba_stride;
        const float bt = k_sigm(ba[iv]);
        const float eg = k_exp(k_softplus(ba[p.Hv + iv] + p.dt[iv]) * p.A[iv]);
        const float * v = cv + (size_t) 2 * p.Hk * S + (size_t) iv * S;
#pragma unroll
        for (int r = 0; r < RW; ++r) {
            float d = 0.0f;
#pragma unroll
            for (int i = 0; i < 4; ++i) { m[r][i] *= eg; d = tlm_fma(m[r][i], k[i], d); }
            const float dl = (v[j0 + r] - tlm_warp_sum(d)) * bt;
            float y = 0.0f;
#pragma unroll
            for (int i = 0; i < 4; ++i) { m[r][i] = tlm_fma(dl, k[i], m[r][i]); y = tlm_fma(m[r][i], q[i], y); }
            if (OUT) {
                y = tlm_warp_sum(y);
                if (lane == 0) p.o[(size_t) c * p.o_stride + (size_t) iv * S + j0 + r] = y * qs;
            }
        }
    }
    if (WRITE)
#pragma unroll
        for (int r = 0; r < RW; ++r)
#pragma unroll
            for (int i = 0; i < 4; ++i) M[(size_t) (j0 + r) * S + 4 * lane + i] = m[r][i];
    if (OUT) {
        __threadfence();
        __syncthreads();
        if (threadIdx.x == 0) {
            last = atomicAdd(p.cnt + iv, 1) == (int) gridDim.y - 1;
            if (last) p.cnt[iv] = 0;
        }
        __syncthreads();
        if (last) {
            __threadfence();
            const int j = (int) threadIdx.x;
            for (int c = 0; c < n; ++c) {
                const float y = ((const volatile float *) p.o)[(size_t) c * p.o_stride + (size_t) iv * S + j];
                const float ss = block_sum(y * y, scratch);
                const float zz = p.z[(size_t) c * p.z_stride + (size_t) iv * S + j];
                const float val = y * k_rsqrt(ss / (float) S + p.eps) * p.norm_w[j] * (p.sig_gate ? k_sigm(zz) : k_silu(zz));
                a8_put(p.oq + (size_t) c * p.oq_stride + ((size_t) iv * S + j) / 32, val);
            }
        }
    }
    tlm_pdl_trigger();
}

} // namespace tlm
