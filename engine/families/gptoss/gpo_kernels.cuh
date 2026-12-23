// gpt-oss family: the kernels its step needs that engine/kernels has no shared version of yet (KERNELS_NEEDED.md lists
// them for the kernel library). Everything else is the library's: k_wgemv_epi (q, k, v, out and head products),
// k_hc_norm (RMS norm, one copy), k_router (the router product), k_attn (attention in 32 parts; the sliding window
// rides on its block-list input with blocks of one cell, see k_gpo_args), and from experts.cuh exp_group /
// exp_down_finish (grouping by expert, the last block's weighted sum).
//
// On engine/kernels/kcommon.cuh: CUDA, HIP and the host emulator (kemu.h) from one source. Every kernel reads the window
// width (1..16) from device memory, and a token's numbers never depend on the width or the other tokens of the window.
#pragma once
#include "../../kernels/kcommon.cuh"
#include "../../kernels/experts.cuh"
#include "../../kernels/router.cuh"

namespace tlm {
namespace gpo {

constexpr int WMAX = 16;                                   // widest window (columns)
constexpr int kRotMax = 128;                               // rotated numbers a head (64 frequencies)

// The step's numbers in device memory. The library's kernels read &n (window width) and pos (each token's position).
struct Step {
    int n;          // tokens in the window (1..16)
    int pos0;       // position of the first
    int pos[WMAX];  // pos0 + c
    float one[WMAX];   // 1.0 for every column: the multiplier of the library's inject epilogue with one stream copy
};

static __device__ __forceinline__ int step_n(const Step * s) { const int n = s->n; return n < 1 ? 1 : n > WMAX ? WMAX : n; }
static __device__ __forceinline__ int cell_of(int pos, int ring) { return ring > 0 ? pos % ring : pos; }

// The core's StepArgs (or the standalone host's Step) into the kernels' Step, and the sliding window's cell lists:
// token c sees positions max(0, pos - n_swa + 1) .. pos, given to k_attn as its "selected blocks" with blocks of one cell
// (AttArgs::R = 1, info = {1, count}): its span is then exactly those cells in position order. Grid WMAX (a block a
// column), 128 threads. n_tok / pos0 null: the Step was copied from the host (standalone), only the lists are made.
__global__ void __launch_bounds__(128) k_gpo_args(Step * st, const int32_t * n_tok, const int64_t * pos0, int * sel, int * info,
                                                  int n_swa, int ring) {
    tlm_pdl_wait();
    const int c = (int) blockIdx.x;
    const int p0 = n_tok ? (int) *pos0 : st->pos0;         // (standalone: nobody writes st here)
    if (n_tok && c == 0 && threadIdx.x == 0) {
        const int n = *n_tok < 1 ? 1 : *n_tok > WMAX ? WMAX : *n_tok;
        st->n = n;
        st->pos0 = p0;
        for (int k = 0; k < WMAX; ++k) { st->pos[k] = p0 + k; st->one[k] = 1.0f; }
    }
    if (n_swa > 0) {
        const int pos = p0 + c, L = pos + 1 < n_swa ? pos + 1 : n_swa, lo = pos - L + 1;
        for (int i = (int) threadIdx.x; i < L; i += (int) blockDim.x) sel[(size_t) c * n_swa + i] = cell_of(lo + i, ring);
        if (threadIdx.x == 0) { info[2 * c] = 1; info[2 * c + 1] = L; }
    }
    tlm_pdl_trigger();
}

// (inside Qwen4's engine, gpo_recipe.inc) the engine's own step numbers into this family's, and the sliding window's cell lists as
// k_gpo_args makes them. n, pos: the window's width and each token's position. Grid WMAX, 128 threads.
__global__ void __launch_bounds__(128) k_gpo_begin(Step * st, const int * n, const int * pos, int * sel, int * info, int n_swa, int ring) {
    tlm_pdl_wait();
    const int c = (int) blockIdx.x;
    if (threadIdx.x == 0) {
        if (c == 0) { st->n = *n < 1 ? 1 : *n > WMAX ? WMAX : *n; st->pos0 = pos[0]; }
        st->pos[c] = pos[c]; st->one[c] = 1.0f;
    }
    if (n_swa > 0) {
        const int p = pos[c], L = p + 1 < n_swa ? p + 1 : n_swa, lo = p - L + 1;
        for (int i = (int) threadIdx.x; i < L; i += (int) blockDim.x) sel[(size_t) c * n_swa + i] = cell_of(lo + i, ring);
        if (threadIdx.x == 0) { info[2 * c] = 1; info[2 * c + 1] = L; }
    }
    tlm_pdl_trigger();
}

// The residual stream X [c][E] starts as the token's embedding row: read here from the table by token id (any format
// engine/quant.h decodes), or copied from floats the host made.
struct EmbedArgs {
    float * X;
    const float * rows;         // [c][E] floats, or null
    const int32_t * tok;        // token ids
    const uint8_t * table; int type; int64_t row_bytes; int blk, bbytes;
    int E;
    const Step * st;
};
__global__ void __launch_bounds__(256) k_gpo_embed(const EmbedArgs p) {
    tlm_pdl_wait();
    tlm_pdl_trigger();
    const int c = (int) blockIdx.y;
    if (c >= step_n(p.st)) return;
    const int i = (int) (blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= p.E) return;
    float v;
    if (p.rows) v = p.rows[(int64_t) c * p.E + i];
    else {
        const uint8_t * row = p.table + (int64_t) p.tok[c] * p.row_bytes;
        v = deq(p.type, row + (int64_t) (i / p.blk) * p.bbytes, i % p.blk);
    }
    p.X[(int64_t) c * p.E + i] = v;
}

// Attention prep: per token c and head: the projection's bias added; q and k rotated (NeoX pairs (i, i + n_rot / 2),
// angle pos x inv[i], cos and sin times mscale: YaRN as per-pair frequencies, computed on the host); q -> qbuf; k and v
// (v with its bias, not rotated) into the context memory at the token's cell (f16 or q8_0). Grid (n_head + n_kv, WMAX),
// hd threads (64..256). The window's tokens are written at their own cells, so later tokens of the window see earlier ones.
struct PrepArgs {
    const float * q; int q_stride;                  // [n_head][hd] per token (raw products)
    const float * k; const float * v; int kv_stride;  // [n_kv][hd] per token
    const float * bq, * bk, * bv;                   // biases or null
    uint8_t * k_cache, * v_cache; int64_t k_cell, v_cell;
    int kv_type, ring;
    float * qbuf; int qbuf_stride;
    int n_head, n_kv, hd, n_rot;
    float mscale;
    float inv[kRotMax / 2];                         // rotation frequency of pair i (radians a position)
    const Step * st;
};

static __device__ __forceinline__ float gpo_rope(const float * sh, int t, const PrepArgs & p, float pos) {
    if (t >= p.n_rot) return sh[t];
    const int half = p.n_rot / 2, i = t % half;
    const float th = pos * p.inv[i];
    const float cs = k_cos(th) * p.mscale, sn = k_sin(th) * p.mscale;
    return t < half ? sh[t] * cs - sh[t + half] * sn : sh[t - half] * sn + sh[t] * cs;
}

__global__ void __launch_bounds__(256) k_gpo_prep(const PrepArgs p) {
    TLM_SHARED float sh[256];
    tlm_pdl_wait();
    const int c = (int) blockIdx.y, h = (int) blockIdx.x, t = (int) threadIdx.x;
    if (c >= step_n(p.st)) return;
    const int pos = p.st->pos[c];
    if (h < p.n_head) {
        const float x = p.q[(size_t) c * p.q_stride + (size_t) h * p.hd + t] + (p.bq ? p.bq[h * p.hd + t] : 0.0f);
        sh[t] = x;
        __syncthreads();
        p.qbuf[(size_t) c * p.qbuf_stride + (size_t) h * p.hd + t] = gpo_rope(sh, t, p, (float) pos);
    } else {
        const int g = h - p.n_head, cell = cell_of(pos, p.ring);
        const int64_t hb = kv_row_bytes(p.kv_type, p.hd);
        const float x = p.k[(size_t) c * p.kv_stride + (size_t) g * p.hd + t] + (p.bk ? p.bk[g * p.hd + t] : 0.0f);
        sh[t] = x;
        __syncthreads();
        const float r = gpo_rope(sh, t, p, (float) pos);
        kv_put32(p.kv_type, p.k_cache + (int64_t) cell * p.k_cell + g * hb, t / 32 * 32, r);
        const float v = p.v[(size_t) c * p.kv_stride + (size_t) g * p.hd + t] + (p.bv ? p.bv[g * p.hd + t] : 0.0f);
        kv_put32(p.kv_type, p.v_cache + (int64_t) cell * p.v_cell + g * hb, t / 32 * 32, v);
    }
    tlm_pdl_trigger();
}

// k_attn's 32 parts combined with the head's sink: one more score s_h in the softmax that weighs no value,
// o = sum_s e^(m_s - M) o_s / (sum_s e^(m_s - M) l_s + e^(s_h - M)), M = max(m_s, s_h); -> floats (optional) and the 8-bit
// blocks the out product reads. Grid (n_head, WMAX), hd threads.
struct CombArgs {
    const float * part_o, * part_m, * part_l;
    const float * sinks;                            // [n_head] or null
    float * o; int o_stride;
    A8g * oq; int oq_stride;
    int n_head, hd, split;
    const Step * st;
};
__global__ void __launch_bounds__(256) k_gpo_comb(const CombArgs p) {
    tlm_pdl_wait();
    const int h = (int) blockIdx.x, c = (int) blockIdx.y, d = (int) threadIdx.x;
    if (c >= step_n(p.st)) return;
    const size_t po = (size_t) c * p.n_head * p.split + (size_t) h * p.split;
    const float sk = p.sinks ? p.sinks[h] : -INFINITY;
    float M = sk;
    for (int s = 0; s < p.split; ++s) M = k_fmax(M, p.part_m[po + s]);
    float num = 0.0f, den = 0.0f;
    for (int s = 0; s < p.split; ++s) {
        const float m = p.part_m[po + s];
        if (m == -INFINITY) continue;
        const float w = k_exp(m - M);
        num = tlm_fma(w, p.part_o[(po + s) * p.hd + d], num);
        den = tlm_fma(w, p.part_l[po + s], den);
    }
    if (p.sinks) den += k_exp(sk - M);
    const float o = den > 0.0f ? num / den : 0.0f;
    if (p.o) p.o[(size_t) c * p.o_stride + (size_t) h * p.hd + d] = o;
    a8_put(p.oq + (size_t) c * p.oq_stride + ((size_t) h * p.hd + d) / 32, o);
    tlm_pdl_trigger();
}

// gpt-oss's router pick from k_router's logits (run there with topk 0: the product only): score = logit + bias, the
// top k scores (ties to the lower expert id, as the library's router), weights = softmax over just those k (the same
// experts as softmax first: softmax keeps the order). One warp a token; grid 1, 128 threads.
struct PickArgs {
    const float * logits; int stride;               // [c][stride] (k_router's scratch: ne + 1)
    const float * bias;                             // [ne] or null
    int ne, topk;
    int * sel; float * wsel;                        // [c][topk]
    const Step * st;
};
__global__ void __launch_bounds__(128) k_gpo_pick(const PickArgs p) {
    tlm_pdl_wait();
    const int n = step_n(p.st), lane = tlm_lane(), warps = (int) blockDim.x / TLM_WS;
    constexpr int PER = kExpertsMax / 32;
    for (int c = (int) threadIdx.x / TLM_WS; c < n; c += warps) {
        const float * lg = p.logits + (size_t) c * p.stride;
        float key[PER];
#pragma unroll
        for (int i = 0; i < PER; ++i) { const int e = 32 * i + lane; key[i] = e < p.ne ? lg[e] + (p.bias ? p.bias[e] : 0.0f) : -INFINITY; }
        float wv[kTopkMax];
        int at[kTopkMax];
#pragma unroll
        for (int j = 0; j < kTopkMax; ++j) {
            wv[j] = -INFINITY; at[j] = 0;
            if (j < p.topk) {                                              // (the same for every lane)
                float best = -INFINITY;
                int bi = 0x7fffffff;
#pragma unroll
                for (int i = 0; i < PER; ++i)
                    if (key[i] > best) { best = key[i]; bi = 32 * i + lane; }  // (ascending ids: the first wins ties)
                for (int o = TLM_WS / 2; o > 0; o >>= 1) {
                    const float ob = tlm_shfl_xor(best, o);
                    const int oi = tlm_shfl_xor(bi, o);
                    if (ob > best || (ob == best && oi < bi)) { best = ob; bi = oi; }
                }
                wv[j] = best; at[j] = bi;
#pragma unroll
                for (int i = 0; i < PER; ++i)
                    if (32 * i + lane == bi) key[i] = -INFINITY;
            }
        }
        if (lane == 0) {
            const float mx = wv[0];
            float e[kTopkMax], s = 0.0f;
#pragma unroll
            for (int j = 0; j < kTopkMax; ++j) { e[j] = j < p.topk ? k_exp(wv[j] - mx) : 0.0f; s += e[j]; }
#pragma unroll
            for (int j = 0; j < kTopkMax; ++j)
                if (j < p.topk) { p.sel[(size_t) c * p.topk + j] = at[j]; p.wsel[(size_t) c * p.topk + j] = e[j] / s; }
        }
    }
    tlm_pdl_trigger();
}

// gpt-oss's clamped SwiGLU ("swiglu_oai"): x = min(gate, limit), y = clamp(up, -limit, limit), x sigma(alpha x) (y + 1),
// written as ggml writes it.
static __device__ __forceinline__ float gpo_swiglu(float g, float u, float alpha, float limit) {
    const float x = g < limit ? g : limit;
    const float y = u < -limit ? -limit : u > limit ? limit : u;
    return x / (1.0f + k_exp(alpha * (-x))) * (y + 1.0f);
}

// Experts, gate and up: the library's k_exp_gate_up (grouped by expert inside the kernel: each picked expert read once
// for its tokens) with each expert's gate and up biases added after the product (and its scale) and gpt-oss's clamped
// SwiGLU in place of silu(g) u. act[(c * (topk + 1) + j)][F / 32] as 8-bit blocks (the library's layout). Grid
// (F / 32, nmax * topk): no shared-expert slot. 256 threads.
struct GuArgs {
    ExpGuArgs a;
    const float * bg, * bu; int64_t b_stride;       // [expert][b_stride] or null
    float alpha, limit;
    const int32_t * eid;                            // experts split between VRAM and RAM: the expert in each VRAM slot (the biases go by
                                                    // expert, the weights by slot); null: slot = expert
};
template <int T>
__global__ void __launch_bounds__(256) k_gpo_gate_up(const GuArgs q) {
    const ExpGuArgs & p = q.a;
    TLM_DYN_SMEM(uint32_t, smem);
    TLM_SHARED int tl[kWinMax], jl[kWinMax];
    TLM_SHARED float as[kWinMax][32];
    const Tabs t = tabs_setup<T>(smem);
    tlm_pdl_wait();
    const int n = win_n(p.n_dev) < p.nmax ? win_n(p.n_dev) : p.nmax;
    int e, m;
    exp_group(p.sel, p.topk, p.nmax, n, (int) blockIdx.y, e, m, tl, jl);       // (its barrier also covers the code books)
    if (m == 0 || e < 0) return;
    const uint8_t * gw = p.g + (int64_t) e * p.g_exp_bytes;
    const uint8_t * uw = p.u + (int64_t) e * p.u_exp_bytes;
    const float sg = p.sc_g ? p.sc_g[e] : 1.0f, su = p.sc_u ? p.sc_u[e] : 1.0f;
    const int be = q.eid ? q.eid[e] : e;
    const float * bg = q.bg ? q.bg + (int64_t) be * q.b_stride : nullptr;
    const float * bu = q.bu ? q.bu + (int64_t) be * q.b_stride : nullptr;
    int coff[kWinMax];
#pragma unroll
    for (int c = 0; c < kWinMax; ++c) coff[c] = c < m ? tl[c] * p.x_stride : 0;
    const int lane = tlm_lane(), wid = (int) threadIdx.x / TLM_WS, nw = (int) blockDim.x / TLM_WS;
    const int f0 = (int) blockIdx.x * 32;
    for (int i = 0; i < 32 / nw; ++i) {
        const int fl = wid * (32 / nw) + i, f = f0 + fl;
        float acc[kWinMax];
#pragma unroll
        for (int c = 0; c < kWinMax; ++c) acc[c] = 0.0f;
        WLane<T, TLM_WS>::run(gw + (int64_t) f * p.g_row_bytes, 0, p.K / 32, lane, m, p.x, coff, t, acc);
        wreduce<TLM_WS>(acc, m);
        const float gv = lane_pick(acc, lane) * sg + (bg ? bg[f] : 0.0f);
#pragma unroll
        for (int c = 0; c < kWinMax; ++c) acc[c] = 0.0f;
        WLane<T, TLM_WS>::run(uw + (int64_t) f * p.u_row_bytes, 0, p.K / 32, lane, m, p.x, coff, t, acc);
        wreduce<TLM_WS>(acc, m);
        const float uv = lane_pick(acc, lane) * su + (bu ? bu[f] : 0.0f);
        if (lane < m) as[lane][fl] = gpo_swiglu(gv, uv, q.alpha, q.limit);
    }
    __syncthreads();
    for (int c = wid; c < m; c += nw)
        a8_put(p.act + ((size_t) tl[c] * (p.topk + 1) + jl[c]) * (p.F / 32) + blockIdx.x, as[c][lane]);
    tlm_pdl_trigger();
}

// Experts, down: the library's k_exp_down with each expert's down bias added to its output row (after its scale), then
// the library's finish (the last block of a 32-row span sums wsel[c][j] yd[c][j] in pick order and adds it to X or
// stores it). Grid (E / 32, nmax * topk), 128 threads.
struct DownArgs {
    ExpDownArgs a;
    const float * bd; int64_t b_stride;             // [expert][b_stride] or null
    const int32_t * eid;                            // (as GuArgs')
};
template <int T>
__global__ void __launch_bounds__(128) k_gpo_down(const DownArgs q) {
    const ExpDownArgs & p = q.a;
    TLM_DYN_SMEM(uint32_t, smem);
    TLM_SHARED int tl[kWinMax], jl[kWinMax];
    const Tabs t = tabs_setup<T>(smem);
    tlm_pdl_wait();
    const int n = win_n(p.n_dev) < p.nmax ? win_n(p.n_dev) : p.nmax;
    int e, m;
    exp_group(p.sel, p.topk, p.nmax, n, (int) blockIdx.y, e, m, tl, jl);
    const int lane = tlm_lane(), wid = (int) threadIdx.x / TLM_WS, nw = (int) blockDim.x / TLM_WS;
    const int r0 = (int) blockIdx.x * 32;
    const int fb = p.F / 32;
    if (m > 0 && e >= 0) {
        const uint8_t * dw = p.d + (int64_t) e * p.exp_bytes;
        const float sc = p.sc ? p.sc[e] : 1.0f;
        const float * bd = q.bd ? q.bd + (int64_t) (q.eid ? q.eid[e] : e) * q.b_stride : nullptr;
        int coff[kWinMax];
#pragma unroll
        for (int c = 0; c < kWinMax; ++c) coff[c] = c < m ? (tl[c] * (p.topk + 1) + jl[c]) * fb : 0;
        const int half = lane / 16, sub = lane % 16;
        for (int i = 0; i < 32 / nw / 2; ++i) {
            const int r = r0 + wid * (32 / nw) + 2 * i + half;
            float acc[kWinMax];
#pragma unroll
            for (int c = 0; c < kWinMax; ++c) acc[c] = 0.0f;
            WLane<T, 16>::run(dw + (int64_t) r * p.row_bytes, 0, fb, sub, m, p.act, coff, t, acc);
            wreduce<16>(acc, m);
            const float v = lane_pick(acc, sub);
            if (sub < m) p.yd[((size_t) tl[sub] * (p.topk + 1) + jl[sub]) * p.E + r] = v * sc + (bd ? bd[r] : 0.0f);
        }
    }
    exp_down_finish(p, n, r0);
    tlm_pdl_trigger();
}

// A block's output y [c][E] (+ bias [E]) written back (the trace point) and added to the stream X. Grid (E / 256, WMAX).
__global__ void __launch_bounds__(256) k_gpo_add(float * X, float * y, const float * bias, int E, const Step * st) {
    tlm_pdl_wait();
    tlm_pdl_trigger();
    const int c = (int) blockIdx.y;
    if (c >= step_n(st)) return;
    const int i = (int) (blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= E) return;
    const int64_t j = (int64_t) c * E + i;
    float s = y[j];
    if (bias) { s += bias[i]; y[j] = s; }
    X[j] += s;
}

} // namespace gpo
} // namespace tlm
