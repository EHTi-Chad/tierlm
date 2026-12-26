// tierlm engine, kernel library: the gated DeltaNet memory for a prompt, in chunks (compartment 5; the prompt-sized
// counterpart of gdn.cuh's K5, same maths and memory layout).
//
// Per value head, token t (q, k normed to length 1 as gdn.cuh does; beta_t = sigmoid; log g_t = softplus(a_t + dt) A):
//   decode:   M <- g_t M;  u_t = beta_t (v_t - M k_t);  M <- M + u_t k_t^T;  o_t = M q_t / sqrt(S)
// Over a chunk of C tokens starting from M0, with L_t = sum_{s<=t} log g_s and G_ts = exp(L_t - L_s) <= 1 (s <= t), the
// same recurrence unrolls to
//   u_t + beta_t sum_{s<t} G_ts (k_t . k_s) u_s = beta_t (v_t - e^{L_t} M0 k_t)       (a unit lower triangular solve)
//   o_t = (e^{L_t} M0 q_t + sum_{s<=t} G_ts (q_t . k_s) u_s) / sqrt(S)
//   M_C = e^{L_C} M0 + sum_s G_Cs u_s k_s^T
// so U = T diag(beta) R with T = (I + A)^-1, A_ts = beta_t G_ts k_t . k_s (s < t), R_t = v_t - e^{L_t} M0 k_t. Only
// ratios of decays appear (all <= 1), so nothing overflows however small g gets.
//
//   k_pf_gdn_conv        the 4-tap causal convolution over the prompt + silu (wgemv_epi.cuh WE_CONV's maths, per token)
//   k_pf_gdn_conv_state  the convolution state advanced over the prompt (k_gdn_conv_commit's rule)
//   k_pf_gdn_prep        per (value head, chunk), independent of the memory, all chunks at once: L, beta, T diag(beta),
//                        the decayed q.k products, e^{L_t}, G_Cs
//   k_pf_gdn_scan        per (value head, 32 value rows): the chunks in order, the memory slice in registers (rows of M are
//                        independent given q, k, beta, g): M0 k, M0 q, R, U, the outputs, the next M
//   k_pf_gdn_norm        the gated norm -> 8-bit blocks (gdn.cuh's last-block code, bit for bit given o)
//
// The memory stays [Hv][S][S] transposed (M[j S + i] = row j), as gdn.cuh keeps it, so decode continues from it.
#pragma once
#include "gdn.cuh"

namespace tlm {

constexpr int kPfGdnC = 32;                                     // tokens a chunk
constexpr int kPfGdnCtl = 2 * kPfGdnC * kPfGdnC + 2 * kPfGdnC;  // floats a (head, chunk) control record

struct PfGdnArgs {
    float * state;                                  // [Hv][S][S], transposed; read, and written when write_state
    const float * cv; int64_t cv_stride;            // per token: [q Hk*S | k Hk*S | v Hv*S] after the convolution's silu
    const float * ba; int64_t ba_stride;            // per token: [beta_raw Hv | alpha_raw Hv]
    const float * dt, * A;                          // [Hv]
    float * o; int64_t o_stride;                    // [Hv * S] per token
    float * ctl;                                    // scratch [Hv][chunks][kPfGdnCtl]
    int Hk, Hv, grouped, N, write_state;
    int unit;                                       // 1: q and k in cv are already normed (k_pf_gdn_unit)
    float eps;
    int ba_khead;                                   // 1: ba holds beta and alpha per key head (gdn.cuh's gdn_beta_at)
};

// Convolution: cout[c][r] = silu(sum_j w[r][j] in(c - (kc - 1) + j)), in(s) = raw[s][r] or, before the prompt, the state.
// Grid (ceil(cd / 256), ceil(N / 64)); 256 threads.
__global__ void __launch_bounds__(256) k_pf_gdn_conv(const float * raw, int64_t raw_stride, int N, int cd, int kc, const float * conv_w,
                                                     const float * conv_state, float * cout, int64_t cout_stride) {
    tlm_pdl_wait();
    const int r = (int) (blockIdx.x * blockDim.x + threadIdx.x);
    if (r < cd) {
        const float * cw = conv_w + (size_t) r * kc;
        const int ce = (int) blockIdx.y * 64 + 64 < N ? (int) blockIdx.y * 64 + 64 : N;
        for (int c = (int) blockIdx.y * 64; c < ce; ++c) {
            float cv = 0.0f;
            for (int j = 0; j < kc; ++j) {
                const int src = c - (kc - 1) + j;
                const float in = src >= 0 ? raw[(size_t) src * raw_stride + r] : conv_state[(size_t) r * (kc - 1) + (kc - 1 + src)];
                cv = tlm_fma(in, cw[j], cv);
            }
            cout[(size_t) c * cout_stride + r] = k_silu(cv);
        }
    }
    tlm_pdl_trigger();
}
// After k_pf_gdn_conv: state = the last kc - 1 of [state, raw 0..N-1]. Grid ceil(cd / 256); 256 threads.
__global__ void __launch_bounds__(256) k_pf_gdn_conv_state(float * conv_state, const float * raw, int64_t raw_stride, int N, int cd, int kc) {
    tlm_pdl_wait();
    const int r = (int) (blockIdx.x * blockDim.x + threadIdx.x);
    if (r < cd) {
        float * st = conv_state + (size_t) r * (kc - 1);
        for (int j = 0; j < kc - 1; ++j) {          // in place, ascending j (a source is never left of its target)
            const int src = N + j;
            st[j] = src < kc - 1 ? st[src] : raw[(size_t) (src - (kc - 1)) * raw_stride + r];
        }
    }
    tlm_pdl_trigger();
}

static __device__ __forceinline__ int pf_gdn_kh(const PfGdnArgs & p, int iv) { return p.grouped ? iv / (p.Hv / p.Hk) : iv % p.Hk; }

// q and k of tokens [c0, c0 + nv) of key head kh, normed as gdn.cuh does (lane: numbers 4 lane..4 lane + 3, sum of
// squares by fma in that order, then the warp's butterfly), into shared rows of pitch `pitch` (number i at
// i / 32 * qp + i % 32: padded quarters). 4 warps.
static __device__ __forceinline__ void pf_gdn_qk(const PfGdnArgs & p, int kh, int c0, int nv, float * qn, float * kn, int pitch, int qp) {
    constexpr int S = kGdnS;
    const int lane = tlm_lane(), wk = (int) threadIdx.x / TLM_WS;
    for (int t = wk; t < kPfGdnC; t += (int) blockDim.x / TLM_WS) {
        float q[4], k[4], sq = 0.0f, sk = 0.0f;
        const float * cv = p.cv + (size_t) (c0 + (t < nv ? t : 0)) * p.cv_stride;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            q[i] = cv[(size_t) kh * S + 4 * lane + i];
            k[i] = cv[(size_t) (p.Hk + kh) * S + 4 * lane + i];
            sq = tlm_fma(q[i], q[i], sq);
            sk = tlm_fma(k[i], k[i], sk);
        }
        const float rq = p.unit ? 1.0f : k_rsqrt(tlm_warp_sum(sq) + p.eps), rk = p.unit ? 1.0f : k_rsqrt(tlm_warp_sum(sk) + p.eps);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int n = 4 * lane + i, at = t * pitch + n / 32 * qp + n % 32;
            qn[at] = t < nv ? q[i] * rq : 0.0f;
            kn[at] = t < nv ? k[i] * rk : 0.0f;
        }
    }
}

// q and k in cv normed in place, once, for prep and scan (the same numbers pf_gdn_qk makes). Grid ceil(N 2 Hk / 8); 256 threads, a warp a head's row.
__global__ void __launch_bounds__(256) k_pf_gdn_unit(float * cv, int64_t cv_stride, int Hk, int N, float eps) {
    constexpr int S = kGdnS;
    tlm_pdl_wait();
    const int i = (int) (blockIdx.x * 8 + threadIdx.x / TLM_WS), lane = tlm_lane();
    if (i < N * 2 * Hk) {
        float * r = cv + (size_t) (i / (2 * Hk)) * cv_stride + (size_t) (i % (2 * Hk)) * S + 4 * lane;
        float v[4], s = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) { v[j] = r[j]; s = tlm_fma(v[j], v[j], s); }
        const float f = k_rsqrt(tlm_warp_sum(s) + eps);
#pragma unroll
        for (int j = 0; j < 4; ++j) r[j] = v[j] * f;
    }
    tlm_pdl_trigger();
}

// Grid (Hv, chunks); 128 threads.
__global__ void __launch_bounds__(128) k_pf_gdn_prep(const PfGdnArgs p) {
    constexpr int S = kGdnS, C = kPfGdnC;
    constexpr int SP = S + 1;                       // (rows a number apart in their banks: 32 lanes read 32 rows at once)
    TLM_SHARED float qn[C * SP], kn[C * SP];
    TLM_SHARED float lam[C], beta[C], A[C][C + 1], T[C][C + 1];
    tlm_pdl_wait();
    const int iv = (int) blockIdx.x, ch = (int) blockIdx.y, tid = (int) threadIdx.x;
    const int c0 = ch * C, nv = p.N - c0 < C ? p.N - c0 : C;
    float * ctl = p.ctl + ((size_t) iv * gridDim.y + ch) * kPfGdnCtl;
    pf_gdn_qk(p, pf_gdn_kh(p, iv), c0, nv, qn, kn, SP, 32);
    if (tid < C) {
        const float * ba = p.ba + (size_t) (c0 + (tid < nv ? tid : 0)) * p.ba_stride;
        beta[tid] = tid < nv ? k_sigm(ba[gdn_beta_at(p, iv)]) : 0.0f;
        lam[tid] = tid < nv ? k_softplus(ba[gdn_alpha_at(p, iv)] + p.dt[iv]) * p.A[iv] : 0.0f;
    }
    __syncthreads();
    if (tid == 0) for (int t = 1; t < C; ++t) lam[t] += lam[t - 1];          // cumulative, in token order
    __syncthreads();
    float * qk_out = ctl + C * C;
    for (int i = tid; i < C * C; i += 128) {
        const int t = i / C, s = i % C;
        float kk = 0.0f, qk = 0.0f;
        if (s <= t && t < nv) {
            for (int n = 0; n < S; ++n) { kk = tlm_fma(kn[t * SP + n], kn[s * SP + n], kk); qk = tlm_fma(qn[t * SP + n], kn[s * SP + n], qk); }
            const float gm = k_exp(lam[t] - lam[s]);
            kk *= gm * beta[t];
            qk *= gm;
        }
        A[t][s] = s < t ? kk : 0.0f;
        qk_out[i] = qk;
    }
    __syncthreads();
    if (tid < TLM_WS) {                             // T = (I + A)^-1, row by row (warp 0, lane s)
        const int s = tid;
        for (int t = 0; t < C; ++t) {
            float v = s == t ? 1.0f : 0.0f;
            if (s < t) for (int r = s; r < t; ++r) v = tlm_fma(-A[t][r], T[r][s], v);
            T[t][s] = v;
            tlm_warp_barrier();
        }
    }
    __syncthreads();
    for (int i = tid; i < C * C; i += 128) ctl[i] = T[i / C][i % C] * beta[i % C];
    if (tid < C) {
        ctl[2 * C * C + tid] = tid < nv ? k_exp(lam[tid]) : 0.0f;
        ctl[2 * C * C + C + tid] = tid < nv ? k_exp(lam[nv - 1] - lam[tid]) : 0.0f;
    }
    tlm_pdl_trigger();
}

// Grid (Hv, S / 32); 128 threads: 32 value rows a block; a thread holds 8 of the S numbers of 4 rows, so q and k are read from shared memory once for
// four rows (a thread a row slice read them 32 times over: that traffic was the kernel's time, 27 ms of 2,000 tokens on the 5090, Dec 23). The
// 16 slices' sums are added by halving: each step sends half of what is left, and thread qd ends with the sums of tokens qd and qd + 16.
__global__ void __launch_bounds__(128) k_pf_gdn_scan(const PfGdnArgs p) {
    constexpr int S = kGdnS, C = kPfGdnC, QP = 34, PITCH = 4 * QP, RB = 32, TR = 16, NN = S / TR, NR = 4;
    static_assert(C == 32 && S % TR == 0 && 3 * RB * (C + 1) <= C * PITCH, "R, M0 q and U fit in q's space");
    TLM_SHARED float qn[C * PITCH], kn[C * PITCH];
    TLM_SHARED float tb[C][C + 1], qk[C][C + 1], gam[C], gend[C];
    tlm_pdl_wait();
    const int iv = (int) blockIdx.x, tid = (int) threadIdx.x, jj = tid / TR * NR, qd = tid % TR, at = qd * NN / 32 * QP + qd * NN % 32;
    const int j = (int) blockIdx.y * RB + jj, kh = pf_gdn_kh(p, iv);
    const int nch = (p.N + C - 1) / C;
    float * M = p.state + (size_t) iv * S * S + (size_t) j * S + qd * NN;
    float m[NR][NN];
#pragma unroll
    for (int r = 0; r < NR; ++r)
#pragma unroll
        for (int i = 0; i < NN; ++i) m[r][i] = M[r * S + i];
    const float qs = k_rsqrt((float) S);
    float * Rs = qn, * Qs = qn + RB * (C + 1), * Us = qn + 2 * RB * (C + 1);
    for (int ch = 0; ch < nch; ++ch) {
        const int c0 = ch * C, nv = p.N - c0 < C ? p.N - c0 : C;
        __syncthreads();
        pf_gdn_qk(p, kh, c0, nv, qn, kn, PITCH, QP);
        const float * ctl = p.ctl + ((size_t) iv * nch + ch) * kPfGdnCtl;
        for (int i = tid; i < C * C; i += (int) blockDim.x) { tb[i / C][i % C] = ctl[i]; qk[i / C][i % C] = ctl[C * C + i]; }
        if (tid < C) { gam[tid] = ctl[2 * C * C + tid]; gend[tid] = ctl[2 * C * C + C + tid]; }
        const float * vr = p.cv + (size_t) c0 * p.cv_stride + (size_t) 2 * p.Hk * S + (size_t) iv * S + j;
        float v[2][NR];                             // this thread's two tokens' value rows
#pragma unroll
        for (int h = 0; h < 2; ++h)
#pragma unroll
            for (int r = 0; r < NR; ++r) { const int t = qd + 16 * h; v[h][r] = t < nv ? vr[(size_t) t * p.cv_stride + r] : 0.0f; }
        __syncthreads();
        float a[2][NR], b[2][NR];                   // M0 k and M0 q of the thread's tokens
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            float za[NR][16], zb[NR][16];
#pragma unroll
            for (int t = 0; t < 16; ++t) {
                const float * kr = kn + (t + 16 * h) * PITCH + at, * qr = qn + (t + 16 * h) * PITCH + at;
#pragma unroll
                for (int r = 0; r < NR; ++r) za[r][t] = zb[r][t] = 0.0f;
#pragma unroll
                for (int i = 0; i < NN; ++i) {
                    const float kv = kr[i], qv = qr[i];
#pragma unroll
                    for (int r = 0; r < NR; ++r) { za[r][t] = tlm_fma(m[r][i], kv, za[r][t]); zb[r][t] = tlm_fma(m[r][i], qv, zb[r][t]); }
                }
            }
#pragma unroll
            for (int r = 0; r < NR; ++r) {
#pragma unroll
                for (int o = 8; o > 0; o >>= 1) {
                    const bool hi = (qd & o) != 0;
#pragma unroll
                    for (int i = 0; i < o; ++i) {
                        const float ka = hi ? za[r][i + o] : za[r][i], sa = hi ? za[r][i] : za[r][i + o];
                        const float kb = hi ? zb[r][i + o] : zb[r][i], sb = hi ? zb[r][i] : zb[r][i + o];
                        za[r][i] = ka + tlm_shfl_xor(sa, o, TR);
                        zb[r][i] = kb + tlm_shfl_xor(sb, o, TR);
                    }
                }
                a[h][r] = za[r][0]; b[h][r] = zb[r][0];
            }
        }
        __syncthreads();                            // (q is dead: its space holds R, M0 q and U from here)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int t = qd + 16 * h;
#pragma unroll
            for (int r = 0; r < NR; ++r) {
                Rs[(jj + r) * (C + 1) + t] = t < nv ? v[h][r] - gam[t] * a[h][r] : 0.0f;
                Qs[(jj + r) * (C + 1) + t] = b[h][r];
            }
        }
        __syncthreads();
#pragma unroll
        for (int h = 0; h < 2; ++h) {               // U = T diag(beta) R (rows past nv of tb are 0)
            const int t = qd + 16 * h;
            float u[NR] = {0.0f, 0.0f, 0.0f, 0.0f};
            for (int s = 0; s <= t; ++s) {
                const float w = tb[t][s];
#pragma unroll
                for (int r = 0; r < NR; ++r) u[r] = tlm_fma(w, Rs[(jj + r) * (C + 1) + s], u[r]);
            }
#pragma unroll
            for (int r = 0; r < NR; ++r) Us[(jj + r) * (C + 1) + t] = u[r];
        }
        __syncthreads();
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int t = qd + 16 * h;
            if (t >= nv) continue;
            float u[NR];
#pragma unroll
            for (int r = 0; r < NR; ++r) u[r] = gam[t] * Qs[(jj + r) * (C + 1) + t];
            for (int s = 0; s <= t; ++s) {
                const float w = qk[t][s];
#pragma unroll
                for (int r = 0; r < NR; ++r) u[r] = tlm_fma(w, Us[(jj + r) * (C + 1) + s], u[r]);
            }
#pragma unroll
            for (int r = 0; r < NR; ++r) p.o[(size_t) (c0 + t) * p.o_stride + (size_t) iv * S + j + r] = u[r] * qs;
        }
        const float gC = gam[nv - 1];
#pragma unroll
        for (int r = 0; r < NR; ++r)
#pragma unroll
            for (int i = 0; i < NN; ++i) m[r][i] *= gC;
        for (int s = 0; s < nv; ++s) {
            const float * kr = kn + s * PITCH + at;
            const float ge = gend[s];
            float w[NR];
#pragma unroll
            for (int r = 0; r < NR; ++r) w[r] = ge * Us[(jj + r) * (C + 1) + s];
#pragma unroll
            for (int i = 0; i < NN; ++i) {
                const float kv = kr[i];
#pragma unroll
                for (int r = 0; r < NR; ++r) m[r][i] = tlm_fma(w[r], kv, m[r][i]);
            }
        }
    }
    if (p.write_state)
#pragma unroll
        for (int r = 0; r < NR; ++r)
#pragma unroll
            for (int i = 0; i < NN; ++i) M[r * S + i] = m[r][i];
    tlm_pdl_trigger();
}

// The gated norm: oq = 8-bit rms_norm(o) * w * sigmoid(z) (or silu(z)) per (value head, token). Grid (Hv, N); 128 threads.
__global__ void __launch_bounds__(128) k_pf_gdn_norm(const float * o, int64_t o_stride, const float * z, int64_t z_stride, const float * norm_w,
                                                     A8g * oq, int64_t oq_stride, int sig_gate, float eps) {
    constexpr int S = kGdnS;
    TLM_SHARED float scratch[32];
    tlm_pdl_wait();
    const int iv = (int) blockIdx.x, c = (int) blockIdx.y, jn = (int) threadIdx.x;
    const float y = o[(size_t) c * o_stride + (size_t) iv * S + jn];
    const float ss = block_sum(y * y, scratch);
    const float zz = z[(size_t) c * z_stride + (size_t) iv * S + jn];
    const float val = y * k_rsqrt(ss / (float) S + eps) * norm_w[jn] * (sig_gate ? k_sigm(zz) : k_silu(zz));
    a8_put(oq + (size_t) c * oq_stride + ((size_t) iv * S + jn) / 32, val);
    tlm_pdl_trigger();
}

static inline int pf_gdn_chunks(int N) { return (N + kPfGdnC - 1) / kPfGdnC; }

} // namespace tlm
