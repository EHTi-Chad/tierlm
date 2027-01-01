// NemoChonk (Mistral 5 Nano, GGUF "nemochonk"): the decode step's own kernels. The step itself is the qwen4exp family's
// (engine/families/qwen4exp: windows, graphs, checks on the card, experts in RAM); nc_recipe.inc is the order the layers
// run in. Reference maths: src/model/build.cpp (nc_read, nc_write, nc_gdp, nc_block), src/model/attn.cpp attn_nc, and
// src/model/ffn.cpp. Taken from the library as they are: the products (wgemv_epi, wtc), the router (RT_SIGMOID), the
// top-k over positions (k_qsa_select with blocks of one), the attention and its combine, the down half of the experts,
// the mailbox. One source for CUDA, HIP and the host emulator; every kernel takes n token columns (1..16) from device
// memory and gives a token the same numbers whatever n is.
#pragma once
#include "../../kernels/kcommon.cuh"
#include "../../kernels/experts.cuh"

namespace tlm {
namespace q4x {

// the columns a launch works on: the window's, or (n_dev null: a whole prompt, nc_prefill.inc) every one of the grid
static __device__ __forceinline__ int nc_cols(const int * n_dev) { return n_dev ? win_n(n_dev) : 0x7fffffff; }

// relu(c tanh(x / c))^2: every feed-forward part's activation
static __device__ __forceinline__ float nc_act(float x, float c) {
    if (x <= 0.0f) return 0.0f;
    const float t = c > 0.0f ? c * tanhf(x / c) : x;
    return t * t;
}

// ---- a read of the streams (or a plain vector) and its norm: floats and 8-bit blocks ----
// v = sum over s < ns of r[s] x[s E ..] (r null: x), then RMS norm x w, or LayerNorm x w + b.
struct NcNormJob {
    const float * x; int64_t xs;                    // token c's at x + c xs
    int ns; const float * r;
    const float * w, * b;
    float * out; int os;                            // or null
    A8g * q; int qs;                                // or null
};
struct NcNormArgs { NcNormJob j[2]; int E, ln; float eps; const int * n_dev; };
constexpr int kNcNormPer = 16, kNcStreams = 4;      // E up to 4096 (256 PER: 8192 with one stream, Nemotron 3 Ultra); up to 4 streams
// the norm of v (a thread's numbers 256 i + tid, i < per) and where it goes
template <int PER>
static __device__ __forceinline__ void nc_norm_put(const NcNormJob & J, int c, int E, int per, bool ln, float eps, float * v, float * scratch) {
    const int tid = (int) threadIdx.x;
    float a = 0.0f;
#pragma unroll
    for (int i = 0; i < PER; ++i) if (i < per) a += ln ? v[i] : v[i] * v[i];
    a = block_sum(a, scratch);
    if (ln) {
        const float mean = a / (float) E;
        a = 0.0f;
#pragma unroll
        for (int i = 0; i < PER; ++i) if (i < per) { v[i] -= mean; a += v[i] * v[i]; }
        __syncthreads();
        a = block_sum(a, scratch);
    }
    const float sc = k_rsqrt(a / (float) E + eps);
#pragma unroll
    for (int i = 0; i < PER; ++i) {
        if (i < per) {
            const int j = 256 * i + tid;
            const float y = v[i] * sc * J.w[j] + (J.b ? J.b[j] : 0.0f);
            if (J.out) J.out[(size_t) c * J.os + j] = y;
            if (J.q) a8_put(J.q + (size_t) c * J.qs + j / 32, y);
        }
    }
}
// Grid (jobs, W), 256 threads; E a multiple of 256. NS: the streams of every job (1: plain vectors). All loads first.
template <int NS, int PER = kNcNormPer>
__global__ void __launch_bounds__(256) k_nc_norm(const NcNormArgs p) {
    TLM_SHARED float scratch[32];
    tlm_pdl_wait();
    tlm_pdl_trigger();
    const int n = nc_cols(p.n_dev), c = (int) blockIdx.y, tid = (int) threadIdx.x, per = p.E / 256;
    if (c >= n) return;
    const NcNormJob & J = p.j[blockIdx.x];
    const float * x = J.x + (int64_t) c * J.xs;
    float xv[NS][PER], v[PER];
#pragma unroll
    for (int s = 0; s < NS; ++s)
#pragma unroll
        for (int i = 0; i < PER; ++i) xv[s][i] = i < per ? x[(size_t) s * p.E + 256 * i + tid] : 0.0f;
#pragma unroll
    for (int i = 0; i < PER; ++i) {
        v[i] = J.r ? 0.0f : xv[0][i];
        if (J.r)
#pragma unroll
            for (int s = 0; s < NS; ++s) v[i] = tlm_fma(J.r[s], xv[s][i], v[i]);
    }
    nc_norm_put<PER>(J, c, p.E, per, p.ln != 0, p.eps, v, scratch);
}

// ---- a block's output written to the streams, and the reads that follow it, in one launch ----
// x_s = x_s keep_s + (ya + yb) w_s (keep: the diagonal of m [NS][NS]); then up to two reads (NcNormJob's r, w, out, q) of
// the new streams, RMS-normed. Grid (W), 256 threads.
struct NcWriteArgs {
    float * X; int E;
    const float * ya, * yb; int ys;                 // yb may be null
    const float * w, * m;
    float * sum; int sums;                          // (traces) ya + yb, or null
    NcNormJob j[2]; int nj; float eps;
    const int * n_dev;
};
template <int NS, int PER = kNcNormPer>
__global__ void __launch_bounds__(256) k_nc_turn(const NcWriteArgs p) {
    TLM_SHARED float scratch[32];
    tlm_pdl_wait();
    tlm_pdl_trigger();
    const int n = nc_cols(p.n_dev), c = (int) blockIdx.x, tid = (int) threadIdx.x, per = p.E / 256;
    if (c >= n) return;
    float * X = p.X + (size_t) c * NS * p.E;
    float xv[NS][PER], y[PER];
#pragma unroll
    for (int i = 0; i < PER; ++i) {
        const size_t j = 256 * i + tid;
        y[i] = i < per ? p.ya[(size_t) c * p.ys + j] : 0.0f;
        if (p.yb && i < per) y[i] += p.yb[(size_t) c * p.ys + j];
#pragma unroll
        for (int s = 0; s < NS; ++s) xv[s][i] = i < per ? X[(size_t) s * p.E + j] : 0.0f;
    }
#pragma unroll
    for (int s = 0; s < NS; ++s) {
        const float keep = p.m[(size_t) s * (NS + 1)], w = p.w[s];
#pragma unroll
        for (int i = 0; i < PER; ++i)
            if (i < per) { xv[s][i] = tlm_fma(y[i], w, xv[s][i] * keep); X[(size_t) s * p.E + 256 * i + tid] = xv[s][i]; }
    }
    if (p.sum)
        for (int i = 0; i < per; ++i) p.sum[(size_t) c * p.sums + 256 * i + tid] = y[i];
    for (int k = 0; k < p.nj; ++k) {
        const NcNormJob & J = p.j[k];
#pragma unroll
        for (int i = 0; i < PER; ++i) {
            y[i] = 0.0f;
#pragma unroll
            for (int s = 0; s < NS; ++s) y[i] = tlm_fma(J.r[s], xv[s][i], y[i]);
        }
        __syncthreads();
        nc_norm_put<PER>(J, c, p.E, per, false, p.eps, y, scratch);
    }
}

// ---- floats to 8-bit blocks, through the activation (act) or as they are ----
__global__ void __launch_bounds__(128) k_nc_act(const float * x, int xs, int k, A8g * out, int os, int act, float clamp, const int * n_dev) {
    tlm_pdl_wait();
    tlm_pdl_trigger();
    const int n = win_n(n_dev), per = k / 32, lane = tlm_lane();
    const int warp = (int) (blockIdx.x * blockDim.x + threadIdx.x) / TLM_WS, warps = (int) (gridDim.x * blockDim.x) / TLM_WS;
    for (int i = warp; i < n * per; i += warps) {
        const int c = i / per, b = i % per;
        const float v = x[(size_t) c * xs + 32 * b + lane];
        a8_put(out + (size_t) c * os + b, act ? nc_act(v, clamp) : v);
    }
}

// ---- GDP: Gated DeltaNet with U delta-rule steps a token ----
// Per head h with the memory M (S x S, transposed: M[j S + i]; rows j >= Dv stay zero), per token:
//   M *= exp(softplus(alpha + dt) A);  for u < U: d = (v_u - M k_u) sigmoid(beta_u);  M += d k_u';  o = M q / sqrt(S)
// q, k normed to length 1 (x / sqrt(sum x^2 + 1e-6)). Then rms_norm(o silu(z)) w over the head's Dv numbers, as 8-bit blocks.
// OUT: the window's outputs, tokens in order from the committed memory. WRITE: the memory kept (the commit: no OUT, the
// count from g.n_dev). The commit repeats the window's operations in the same order, so it leaves the same memory.
constexpr int kNcS = 128, kNcU = 3;
struct GdpArgs {
    float * state;                                  // [H][S][S]
    const float * cv; int cv_stride;                // after the convolution: [q H S | k U H S | v U H Dv]
    const float * z, * beta, * alpha; int raw_stride;   // [H Dv], [U H], [H]
    const float * dt, * A;                          // [H]
    const float * w;                                // [H Dv]
    float * o; int o_stride;                        // scratch [H Dv]
    A8g * oq; int oq_stride;
    int * cnt;                                      // [H], 0 before and after
    int H, U, Dv;
    float eps;
    const int * n_dev;
    const ShCols * sh; int64_t sh_stride;           // several conversations in the window (SH): their columns, the numbers between their memories
};
struct GdpStage { float q[kWinMax][kNcS], k[kWinMax][kNcU][kNcS], v[kWinMax][kNcU][32], bt[kWinMax][kNcU], eg[kWinMax]; };

template <bool OUT, bool WRITE, bool SH = false>
static __device__ __forceinline__ void gdp_run(const GdpArgs & p, int h, int by) {
    constexpr int S = kNcS, RW = 8;
    TLM_SHARED GdpStage st;
    TLM_SHARED int last;
    const int lane = tlm_lane(), wk = (int) threadIdx.x / TLM_WS, nw = (int) blockDim.x / TLM_WS;
    const int j0 = by * 32 + wk * RW;
    float * M = p.state + (size_t) h * S * S;
    float m[RW][4];
    if (!SH)
#pragma unroll
    for (int r = 0; r < RW; ++r)
#pragma unroll
        for (int i = 0; i < 4; ++i) m[r][i] = M[(size_t) (j0 + r) * S + 4 * lane + i];
    tlm_pdl_wait();
    int n;
    if (OUT) n = win_n(p.n_dev);
    else n = *p.n_dev < 0 ? 0 : *p.n_dev > kWinMax ? kWinMax : *p.n_dev;
    const float qs = k_rsqrt((float) S);
    // every token's inputs first, a warp a token
    for (int c = wk; c < n; c += nw) {
        const float * cv = p.cv + (size_t) c * p.cv_stride;
        const float * qk = cv + (size_t) h * S + 4 * lane;          // u = -1: the query, then each step's key, H S apart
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
        if (lane < p.U) st.bt[c][lane] = k_sigm(p.beta[(size_t) c * p.raw_stride + (size_t) lane * p.H + h]);
        if (lane == 0) st.eg[c] = k_exp(k_softplus(p.alpha[(size_t) c * p.raw_stride + h] + p.dt[h]) * p.A[h]);
    }
    __syncthreads();
    for (int c = 0; c < n; ++c) {
        const float eg = st.eg[c];
        if (SH && p.sh->start[c] == c) {
            const float * Mc = M + p.sh->seq[c] * p.sh_stride;
#pragma unroll
            for (int r = 0; r < RW; ++r)
#pragma unroll
                for (int i = 0; i < 4; ++i) m[r][i] = Mc[(size_t) (j0 + r) * S + 4 * lane + i];
        }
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
        if (OUT) {
            float q[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) q[i] = st.q[c][4 * lane + i];
#pragma unroll
            for (int r = 0; r < RW; ++r) {
                float y = 0.0f;
#pragma unroll
                for (int i = 0; i < 4; ++i) y = tlm_fma(m[r][i], q[i], y);
                y = tlm_warp_sum(y);
                if (lane == 0) p.o[(size_t) c * p.o_stride + (size_t) h * p.Dv + j0 + r] = y * qs;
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
        const int gy = p.Dv / 32;
        __threadfence();
        __syncthreads();
        if (threadIdx.x == 0) {
            last = atomicAdd(p.cnt + h, 1) == gy - 1;
            if (last) p.cnt[h] = 0;
        }
        __syncthreads();
        if (last) {
            __threadfence();
            for (int c = wk; c < n; c += nw) {      // a warp a token: the head's numbers as groups of 32
                float y[4], ss = 0.0f;
#pragma unroll
                for (int g = 0; g < 4; ++g) {
                    y[g] = 0.0f;
                    if (g < gy) {
                        const size_t at = (size_t) h * p.Dv + 32 * g + lane;
                        y[g] = ((const volatile float *) p.o)[(size_t) c * p.o_stride + at] * k_silu(p.z[(size_t) c * p.raw_stride + at]);
                        ss = tlm_fma(y[g], y[g], ss);
                    }
                }
                const float sc = k_rsqrt(tlm_warp_sum(ss) / (float) p.Dv + p.eps);
#pragma unroll
                for (int g = 0; g < 4; ++g)
                    if (g < gy) {
                        const size_t at = (size_t) h * p.Dv + 32 * g + lane;
                        a8_put(p.oq + (size_t) c * p.oq_stride + at / 32, y[g] * sc * p.w[at]);
                    }
            }
        }
    }
}
template <bool OUT, bool WRITE>
__global__ void TLM_LB1(128) k_nc_gdp(const GdpArgs p) {                       // grid (H, Dv / 32), 128 threads
    gdp_run<OUT, WRITE>(p, (int) blockIdx.x, (int) blockIdx.y);
    tlm_pdl_trigger();
}
__global__ void TLM_LB1(128) k_nc_gdp_sh(const GdpArgs p) {                    // a window of several conversations, all of it kept
    gdp_run<true, true, true>(p, (int) blockIdx.x, (int) blockIdx.y);
    tlm_pdl_trigger();
}
// Every GDP layer's memory and convolution inputs advanced by the kept tokens, in one launch. Grid (H, Dv / 32 + 1, layers).
struct GdpCommitLayer { GdpArgs g; float * conv_state; const float * raw; int cd, kc; };
__global__ void TLM_LB1(128) k_nc_commit(const GdpCommitLayer * layers) {
    const GdpCommitLayer & L = layers[blockIdx.z];
    const GdpArgs g = L.g;
    if ((int) blockIdx.y < g.Dv / 32) gdp_run<false, true>(g, (int) blockIdx.x, (int) blockIdx.y);
    else {
        tlm_pdl_wait();
        const int a = *g.n_dev < 0 ? 0 : *g.n_dev > kWinMax ? kWinMax : *g.n_dev;
        if (a > 0)
            for (int r = (int) (blockIdx.x * blockDim.x + threadIdx.x); r < L.cd; r += (int) (gridDim.x * blockDim.x))
                gdn_conv_commit_row(L.conv_state, L.raw, g.raw_stride, L.kc, a, r);
    }
    tlm_pdl_trigger();
}

// ---- sparse MQA: the window's keys, values and indexer keys into the context memory ----
// A key row: [hd] the key, then [ID] the indexer's key, LayerNormed. One block a token, 256 threads.
struct NcKvArgs {
    const float * kk, * vv, * ik; int hd, ID;       // [hd], [hd], [ID] a token
    const float * w, * b; float eps;
    uint8_t * k_cache, * v_cache; int64_t k_cell, v_cell;
    const int * pos; const int * n_dev;
    int kv_type;                                    // kcommon.cuh's CtxType
    const int * base_c;                             // several conversations: each token's first cell (null: 0)
};
__global__ void __launch_bounds__(256) k_nc_kv(const NcKvArgs p) {
    TLM_SHARED float scratch[32];
    tlm_pdl_wait();
    const int n = nc_cols(p.n_dev), c = (int) blockIdx.x, t = (int) threadIdx.x;
    if (c >= n) return;
    const int64_t cell = cell0(p.base_c, c) + p.pos[c];
    uint8_t * kr = p.k_cache + cell * p.k_cell, * vr = p.v_cache + cell * p.v_cell;
    if (t < p.hd) {
        kv_put32(p.kv_type, kr, t & ~31, p.kk[(size_t) c * p.hd + t]);
        kv_put32(p.kv_type, vr, t & ~31, p.vv[(size_t) c * p.hd + t]);
    }
    float x = t < p.ID ? p.ik[(size_t) c * p.ID + t] : 0.0f;
    const float mean = block_sum(x, scratch) / (float) p.ID;
    x = t < p.ID ? x - mean : 0.0f;
    __syncthreads();
    const float sc = k_rsqrt(block_sum(x * x, scratch) / (float) p.ID + p.eps);
    if (t < p.ID) kv_put32(p.kv_type, kr + kv_row_bytes(p.kv_type, p.hd), t & ~31, x * sc * p.w[t] + p.b[t]);
    tlm_pdl_trigger();
}
// The indexer's score of every position a token sees: sum over heads of w[h] relu(q[h] . key) x scale. Only past `top`
// positions (else every one is attended). Grid (any, W), 256 threads.
constexpr int kNcIdxMax = 1024;                     // IH x ID
struct NcScoreArgs {
    const uint8_t * k_cache; int64_t k_cell; int hd, ID, IH;
    const float * iq; const float * w; float scale; // [IH ID], [IH] a token
    float * score; int score_stride;
    int top; const int * pos; const int * n_dev;
    const int * base_c;                             // (NcKvArgs::base_c)
};
template <int KV>
__global__ void __launch_bounds__(256) k_nc_score(const NcScoreArgs p) {
    TLM_SHARED float q[kNcIdxMax], wh[32];
    tlm_pdl_wait();
    tlm_pdl_trigger();
    const int n = win_n(p.n_dev), c = (int) blockIdx.y;
    if (c >= n) return;
    const int nb = p.pos[c] + 1, lane = tlm_lane(), wk = (int) threadIdx.x / TLM_WS, nw = (int) blockDim.x / TLM_WS;
    if (nb <= p.top) return;
    const int Q = p.IH * p.ID, per = p.ID / 32;
    const uint8_t * k_cache = p.k_cache + (int64_t) cell0(p.base_c, c) * p.k_cell;
    for (int i = (int) threadIdx.x; i < Q; i += (int) blockDim.x) q[i] = p.iq[(size_t) c * Q + i];
    if ((int) threadIdx.x < p.IH) wh[threadIdx.x] = p.w[(size_t) c * p.IH + threadIdx.x];
    __syncthreads();
    for (int r = (int) blockIdx.x * nw + wk; r < nb; r += (int) gridDim.x * nw) {
        const uint8_t * row = k_cache + (int64_t) r * p.k_cell + kv_row_bytes(KV, p.hd);
        float k[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) k[i] = i < per ? kv_get(KV, row, 32 * i + lane) : 0.0f;
        float s = 0.0f;
        for (int h = 0; h < p.IH; ++h) {
            float d = 0.0f;
#pragma unroll
            for (int i = 0; i < 8; ++i) if (i < per) d = tlm_fma(k[i], q[h * p.ID + 32 * i + lane], d);
            d = tlm_warp_sum(d);
            s = tlm_fma(wh[h], d > 0.0f ? d : 0.0f, s);
        }
        if (lane == 0) p.score[(size_t) c * p.score_stride + r] = s * p.scale;
    }
}

// ---- the routed experts' up half (no gate): act(up_e x_c), grouped by expert as experts.cuh's k_exp_gate_up ----
// Uses ExpGuArgs' u / u_row_bytes / u_exp_bytes / sc_u, F, K, topk, nmax, sel, x, act, n_dev, plan. Grid (F / 32, W topk).
template <int T>
__global__ void TLM_LB1(256) k_nc_exp_up(const ExpGuArgs p, float clamp) {
    TLM_DYN_SMEM(uint32_t, smem);
    TLM_SHARED int tl[kWinMax], jl[kWinMax];
    TLM_SHARED float as[kWinMax][32];
    const Tabs t = tabs_setup<T>(smem);
    tlm_pdl_wait();
    const int n = win_n(p.n_dev) < p.nmax ? win_n(p.n_dev) : p.nmax;
    int e, m;
    exp_group(p.sel, p.topk, p.nmax, n, (int) blockIdx.y, e, m, tl, jl, p.plan);
    if (m == 0 || e < 0) return;
    const uint8_t * uw = p.u + (int64_t) e * p.u_exp_bytes;
    const float su = p.sc_u ? p.sc_u[e] : 1.0f;
    int coff[kWinMax];
#pragma unroll
    for (int c = 0; c < kWinMax; ++c) coff[c] = c < m ? tl[c] * p.x_stride : 0;
    const int lane = tlm_lane(), wid = (int) threadIdx.x / TLM_WS, nw = (int) blockDim.x / TLM_WS, f0 = (int) blockIdx.x * 32;
    for (int i = 0; i < 32 / nw; i += 2) {
        const int fl = wid * (32 / nw) + i;
        const uint8_t * ra = uw + (int64_t) (f0 + fl) * p.u_row_bytes;
        float aa[kWinMax], ab[kWinMax];
#pragma unroll
        for (int c = 0; c < kWinMax; ++c) { aa[c] = 0.0f; ab[c] = 0.0f; }
        WLane2<T, TLM_WS>::run(ra, ra + p.u_row_bytes, 0, p.K / 32, lane, m, p.x, coff, t, aa, ab);
        wreduce2<TLM_WS>(aa, ab, m);
        const float va = lane_pick(aa, lane), vb = lane_pick(ab, lane);
        if (lane < m) { as[lane][fl] = nc_act(va * su, clamp); as[lane][fl + 1] = nc_act(vb * su, clamp); }
    }
    __syncthreads();
    for (int c = wid; c < m; c += nw)
        a8_put(p.act + ((size_t) tl[c] * (p.topk + 1) + jl[c]) * (p.F / 32) + blockIdx.x, as[c][lane]);
    tlm_pdl_trigger();
}

} // namespace q4x
} // namespace tlm
