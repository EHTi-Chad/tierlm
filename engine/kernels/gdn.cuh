// tierlm engine, kernel library tier P: the gated DeltaNet memory for a window of tokens (KERNEL_LIST K5, K6).
// Reference maths: src/model/build.cpp (Gated DeltaNet layers: after the convolution), the token
// engine's k_dnrec (fused) / k_dngate.
//
// Inputs per token c (the convolution already applied by wgemv_epi.cuh's WE_CONV): q, k (Hk heads of S) and v (Hv heads
// of S) after silu; beta_raw, alpha_raw (Hv each) from the beta/alpha product. Per value head iv (key head kh = iv / (Hv /
// Hk) when grouped, else iv % Hk), with the memory M (S x S, kept transposed: M[j S + i] = S[i][j]):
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
// Block: a value head's quarter of the rows (4 warps x 8 rows); a lane holds 4 of a row's S = 128 numbers. 128 threads
// (the gated norm's sum is the 128-thread block sum's order).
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
    // (wave 7) 1: ba holds beta and alpha per key head, Qwen3-Next's ssm_ba as the file has it: key head h's rows
    // [R betas | R alphas] (R = Hv / Hk; value head iv belongs to key head iv / R): one WE_STORE segment for the matrix
    int ba_khead;
    // (wave 8) which body runs: 0 (callers that zero the struct): by width, the pre-computed inputs (v2) from a window of
    // kGdnV2From tokens on, the token-by-token body (v1) below it; 1: always v1; 2: always v2. Both give the same bits.
    int gdn_v;
    int early;                                      // 1: v2 lets the next launch start loading right after its own wait, as v1 does
    const ShCols * sh; int64_t sh_stride;           // several conversations in the window (k_gdn_sh): their columns, the numbers between their memories
};
constexpr int kGdnV2From = 4;

// where value head iv's beta and alpha sit in a token's ba row
// (P: GdnArgs, or a prompt's PfGdnArgs)
template <class P> static __device__ __forceinline__ int gdn_beta_at(const P & p, int iv) {
    if (!p.ba_khead) return iv;
    const int R = p.Hv / p.Hk;
    return (iv / R) * 2 * R + iv % R;
}
template <class P> static __device__ __forceinline__ int gdn_alpha_at(const P & p, int iv) {
    if (!p.ba_khead) return p.Hv + iv;
    const int R = p.Hv / p.Hk;
    return (iv / R) * 2 * R + R + iv % R;
}

// One block's work: value head iv, rows quarter `by` (of gy = 4 blocks a head). 128 threads.
//
// (wave 8) What doesn't depend on the memory is done for every token first, spread over the block's warps: q and k normed,
// beta, the decay and the block's 32 rows of v, into shared memory. The token-by-token part then only carries the memory's
// own chain (decay, the delta's dot, update, read-out). The gated norm takes one warp a token. Every number is computed by
// the same operations in the same order as before (bit-identical); a window of n tokens no longer waits on 2n rounds of
// global reads and norm sums in its serial part.
// the per-token staging both recurrence versions use: one shared-memory copy a kernel (a kernel that can run either
// version, k_gdn_mid with its own buffers, stays under the 48 KB static limit)
struct GdnStage { float q[kWinMax][kGdnS], k[kWinMax][kGdnS], v[kWinMax][32], bt[kWinMax], eg[kWinMax]; };
static __device__ __forceinline__ GdnStage & gdn_stage() { TLM_SHARED GdnStage st; return st; }

// SH: the window holds several conversations' tokens; each one's columns run on its own memory, kept at its last one
template <bool OUT, bool WRITE, bool SH = false>
static __device__ __forceinline__ void gdn_run_v2(const GdnArgs & p, int iv, int by, int gy) {
    constexpr int S = kGdnS, RW = 8;
    TLM_SHARED int last;
    GdnStage & st_ = gdn_stage();                          // (one copy a kernel, shared with gdn_run_v1's staging)
    auto & qn_s = st_.q; auto & kn_s = st_.k;              // normed q, k per token (16 KB)
    auto & bt_s = st_.bt; auto & eg_s = st_.eg;            // beta, decay per token
    auto & v_s = st_.v;                                    // the block's 32 rows of v per token
    const int kh = p.grouped ? iv / (p.Hv / p.Hk) : iv % p.Hk;
    const int lane = tlm_lane(), wk = (int) threadIdx.x / TLM_WS;
    const int j0 = by * 32 + wk * RW;
    float * M = p.state + (size_t) iv * S * S;
    float m[RW][4];                                 // (its own memory: read before the dependency wait)
    if (!SH)
#pragma unroll
    for (int r = 0; r < RW; ++r)
#pragma unroll
        for (int i = 0; i < 4; ++i) m[r][i] = M[(size_t) (j0 + r) * S + 4 * lane + i];
    tlm_pdl_wait();
    if (p.early) tlm_pdl_trigger();
    int n;
    if (OUT) n = win_n(p.n_dev);
    else n = *p.n_dev < 0 ? 0 : *p.n_dev > kWinMax ? kWinMax : *p.n_dev;
    const float qs = k_rsqrt((float) S);
    // every token's inputs: warp wk takes tokens wk, wk + 4, ... (all lanes of a warp do a token alike)
    for (int c = wk; c < n; c += (int) blockDim.x / TLM_WS) {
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
        for (int i = 0; i < 4; ++i) { qn_s[c][4 * lane + i] = q[i] * rq; kn_s[c][4 * lane + i] = k[i] * rk; }
        const float * ba = p.ba + (size_t) c * p.ba_stride;
        if (lane == 0) {
            bt_s[c] = k_sigm(ba[gdn_beta_at(p, iv)]);
            eg_s[c] = k_exp(k_softplus(ba[gdn_alpha_at(p, iv)] + p.dt[iv]) * p.A[iv]);
        }
        v_s[c][lane] = cv[(size_t) 2 * p.Hk * S + (size_t) iv * S + by * 32 + lane];
    }
    __syncthreads();
    for (int c = 0; c < n; ++c) {
        float q[4], k[4];
        if (SH && p.sh->start[c] == c) {
            const float * Mc = M + p.sh->seq[c] * p.sh_stride;
#pragma unroll
            for (int r = 0; r < RW; ++r)
#pragma unroll
                for (int i = 0; i < 4; ++i) m[r][i] = Mc[(size_t) (j0 + r) * S + 4 * lane + i];
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) { q[i] = qn_s[c][4 * lane + i]; k[i] = kn_s[c][4 * lane + i]; }
        const float bt = bt_s[c], eg = eg_s[c];
#pragma unroll
        for (int r = 0; r < RW; ++r) {
            float d = 0.0f;
#pragma unroll
            for (int i = 0; i < 4; ++i) { m[r][i] *= eg; d = tlm_fma(m[r][i], k[i], d); }
            const float dl = (v_s[c][wk * RW + r] - tlm_warp_sum(d)) * bt;
            float y = 0.0f;
#pragma unroll
            for (int i = 0; i < 4; ++i) { m[r][i] = tlm_fma(dl, k[i], m[r][i]); y = tlm_fma(m[r][i], q[i], y); }
            if (OUT) {
                y = tlm_warp_sum(y);
                if (lane == 0) p.o[(size_t) c * p.o_stride + (size_t) iv * S + j0 + r] = y * qs;
            }
        }
        if (SH && WRITE && p.sh->end[c] == c + 1) {
            float * Mc = M + p.sh->seq[c] * p.sh_stride;
#pragma unroll
            for (int r = 0; r < RW; ++r)
#pragma unroll
                for (int i = 0; i < 4; ++i) Mc[(size_t) (j0 + r) * S + 4 * lane + i] = m[r][i];
        }
    }
    if (WRITE && !SH)
#pragma unroll
        for (int r = 0; r < RW; ++r)
#pragma unroll
            for (int i = 0; i < 4; ++i) M[(size_t) (j0 + r) * S + 4 * lane + i] = m[r][i];
    if (OUT) {
        __threadfence();
        __syncthreads();
        if (threadIdx.x == 0) {
            last = atomicAdd(p.cnt + iv, 1) == gy - 1;
            if (last) p.cnt[iv] = 0;
        }
        __syncthreads();
        if (last) {
            __threadfence();
            // the gated norm, a warp a token: the head's 128 outputs as 4 groups of 32 (number 32 g + lane), their squares
            // summed as a 128-thread block sum does it (each group's butterfly, then a butterfly over the 4 sums)
            for (int c = wk; c < n; c += (int) blockDim.x / TLM_WS) {
                float y[4], s[4];
#pragma unroll
                for (int g = 0; g < 4; ++g) {
                    y[g] = ((const volatile float *) p.o)[(size_t) c * p.o_stride + (size_t) iv * S + 32 * g + lane];
                    s[g] = tlm_warp_sum(y[g] * y[g]);
                }
                const float ss = tlm_warp_sum(lane == 0 ? s[0] : lane == 1 ? s[1] : lane == 2 ? s[2] : lane == 3 ? s[3] : 0.0f);
#pragma unroll
                for (int g = 0; g < 4; ++g) {
                    const int j = 32 * g + lane;
                    const float zz = p.z[(size_t) c * p.z_stride + (size_t) iv * S + j];
                    const float val = y[g] * k_rsqrt(ss / (float) S + p.eps) * p.norm_w[j] * (p.sig_gate ? k_sigm(zz) : k_silu(zz));
                    a8_put(p.oq + (size_t) c * p.oq_stride + ((size_t) iv * S + j) / 32, val);
                }
            }
        }
    }
}

// the original body: every token's inputs read and normed inside the token loop
template <bool OUT, bool WRITE>
static __device__ __forceinline__ void gdn_run_v1(const GdnArgs & p, int iv, int by, int gy) {
    constexpr int S = kGdnS, RW = 8;
    TLM_SHARED int last;
    const int kh = p.grouped ? iv / (p.Hv / p.Hk) : iv % p.Hk;
    const int lane = tlm_lane(), wk = (int) threadIdx.x / TLM_WS;
    const int j0 = by * 32 + wk * RW;
    float * M = p.state + (size_t) iv * S * S;
    float m[RW][4];                                 // (its own memory: read before the dependency wait)
#pragma unroll
    for (int r = 0; r < RW; ++r)
#pragma unroll
        for (int i = 0; i < 4; ++i) m[r][i] = M[(size_t) (j0 + r) * S + 4 * lane + i];
    tlm_pdl_wait();
    tlm_pdl_trigger();                              // (early: the next launch is scheduled now; it waits for this one to finish)
    int n;
    if (OUT) n = win_n(p.n_dev);
    else n = *p.n_dev < 0 ? 0 : *p.n_dev > kWinMax ? kWinMax : *p.n_dev;
    const float qs = k_rsqrt((float) S);
    // Every token's inputs staged before the recurrence (the loop below then waits on no global load): warp w forms
    // tokens w, w + 4, ...: q and k normed (the same lane mapping and sums as before), beta and the decay; and this
    // block's 32 rows of v. Same operations, same order: bit-identical.
    GdnStage & st_ = gdn_stage();
    auto & gq = st_.q; auto & gk = st_.k; auto & gv = st_.v; auto & gbt = st_.bt; auto & geg = st_.eg;
    {
        const int nwg = (int) blockDim.x / TLM_WS;
        for (int c = wk; c < n; c += nwg) {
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
            for (int i = 0; i < 4; ++i) { gq[c][4 * lane + i] = q[i] * rq; gk[c][4 * lane + i] = k[i] * rk; }
            gv[c][lane] = cv[(size_t) 2 * p.Hk * S + (size_t) iv * S + by * 32 + lane];
            if (lane == 0) {
                const float * ba = p.ba + (size_t) c * p.ba_stride;
                gbt[c] = k_sigm(ba[gdn_beta_at(p, iv)]);
                geg[c] = k_exp(k_softplus(ba[gdn_alpha_at(p, iv)] + p.dt[iv]) * p.A[iv]);
            }
        }
        __syncthreads();
    }
    for (int c = 0; c < n; ++c) {
        float q[4], k[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) { q[i] = gq[c][4 * lane + i]; k[i] = gk[c][4 * lane + i]; }
        const float bt = gbt[c], eg = geg[c];
        const float * v = gv[c] - (size_t) (by * 32);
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
            last = atomicAdd(p.cnt + iv, 1) == gy - 1;
            if (last) p.cnt[iv] = 0;
        }
        __syncthreads();
        if (last) {
            __threadfence();
            // every token's norm in one round of barriers: per token the same operations as block_sum (warp butterfly,
            // then the butterfly over the warps' partials), so the same numbers as one block_sum a token
            TLM_SHARED float gpart[kWinMax][32];
            const int j = (int) threadIdx.x, nwb = (int) blockDim.x / TLM_WS;
            float yv[kWinMax], sv[kWinMax];
#pragma unroll
            for (int c = 0; c < kWinMax; ++c) {
                yv[c] = c < n ? ((const volatile float *) p.o)[(size_t) c * p.o_stride + (size_t) iv * S + j] : 0.0f;
                sv[c] = c < n ? tlm_warp_sum(yv[c] * yv[c]) : 0.0f;
            }
            if (lane == 0)
#pragma unroll
                for (int c = 0; c < kWinMax; ++c) if (c < n) gpart[c][wk] = sv[c];
            __syncthreads();
#pragma unroll
            for (int c = 0; c < kWinMax; ++c) {
                if (c < n) {
                    const float ss = tlm_warp_sum(lane < nwb ? gpart[c][lane] : 0.0f);
                    const float zz = p.z[(size_t) c * p.z_stride + (size_t) iv * S + j];
                    const float val = yv[c] * k_rsqrt(ss / (float) S + p.eps) * p.norm_w[j] * (p.sig_gate ? k_sigm(zz) : k_silu(zz));
                    a8_put(p.oq + (size_t) c * p.oq_stride + ((size_t) iv * S + j) / 32, val);
                }
            }
        }
    }
}

// the body for this launch (the window width from device memory; both bodies give the same bits)
template <bool OUT, bool WRITE>
static __device__ __forceinline__ void gdn_run(const GdnArgs & p, int iv, int by, int gy) {
    if (p.gdn_v == 1) { gdn_run_v1<OUT, WRITE>(p, iv, by, gy); return; }
    if (p.gdn_v == 2) { gdn_run_v2<OUT, WRITE>(p, iv, by, gy); return; }
    tlm_pdl_wait();
    const int n = *p.n_dev;
    if (n >= kGdnV2From) gdn_run_v2<OUT, WRITE>(p, iv, by, gy);
    else gdn_run_v1<OUT, WRITE>(p, iv, by, gy);
}

// Grid (Hv, 4); 128 threads.
template <bool OUT, bool WRITE>
__global__ void __launch_bounds__(128) k_gdn(const GdnArgs p) {
    gdn_run<OUT, WRITE>(p, (int) blockIdx.x, (int) blockIdx.y, (int) gridDim.y);
    tlm_pdl_trigger();
}

// A window of several conversations (plain steps: every token kept). Grid (Hv, 4); 128 threads.
__global__ void __launch_bounds__(128) k_gdn_sh(const GdnArgs p) {
    gdn_run_v2<true, true, true>(p, (int) blockIdx.x, (int) blockIdx.y, (int) gridDim.y);
    tlm_pdl_trigger();
}

// ---- (wave 7) the commit of every DeltaNet layer in one launch, after a check ----
// Per layer: the memory replay of k_gdn<false, true> (the accepted count from g.n_dev) and the convolution state's
// advance of k_gdn_conv_commit (same count: acc_dev, normally g.n_dev). The same operations per element as the per-layer
// launches, so the state is bit-identical to them. The layer table lives in device memory (written once at bind).
struct GdnCommitLayer {
    GdnArgs g;                                      // state, cv, ba, dt, A, Hk, Hv, grouped, ba_khead, eps, n_dev
    float * conv_state; const float * raw; int raw_stride, cd, kc;
    const int * acc_dev;
};
// Grid (max Hv, 5, layers), 128 threads: y < 4 the memory rows of value head x (x < that layer's Hv), y = 4 the
// convolution rows x * 128 + thread, stepping by max Hv * 128.
__global__ void TLM_LB1(128) k_gdn_commit_all(const GdnCommitLayer * layers) {
    const GdnCommitLayer & L = layers[blockIdx.z];
    if (blockIdx.y < 4) {
        const GdnArgs g = L.g;
        if ((int) blockIdx.x < g.Hv) gdn_run<false, true>(g, (int) blockIdx.x, (int) blockIdx.y, 4);
        else tlm_pdl_wait();
    } else {
        tlm_pdl_wait();
        const int a = *L.acc_dev < 0 ? 0 : *L.acc_dev > kWinMax ? kWinMax : *L.acc_dev;
        if (a > 0)
            for (int r = (int) (blockIdx.x * blockDim.x + threadIdx.x); r < L.cd; r += (int) (gridDim.x * blockDim.x))
                gdn_conv_commit_row(L.conv_state, L.raw, L.raw_stride, L.kc, a, r);
    }
    tlm_pdl_trigger();
}

} // namespace tlm
