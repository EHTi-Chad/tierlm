// tierlm engine, kernel library: attention for a prompt (compartment 5): flash-style, causal, grouped query heads,
// the same maths as attn.cuh's decode path (K7 prep, K9 attention + combine) over N tokens at once.
//
//   k_pf_attn_prep   per token c at cell pos[c]: q heads RMS-normed and rotated -> qbuf; k heads normed and rotated and v
//                    into the context memory (f16 or q8_0); the QSA indexer's raw key into its f16 cache. Same code as
//                    k_attn_prep (attn.cuh's head_norm / rope_neox / kv_put32), so the cache bytes are identical to a
//                    token-by-token read.
//   k_pf_qsa_bkeys   the indexer's block key (mean of the block's R raw keys, normed, rotated to the block's first cell)
//                    for every block the prompt finishes, after every raw key is in (as k_attn_prep's second pass)
//   k_pf_attn        per (64 query rows, KV head): rows are QT = 64 / G tokens x the G query heads of the KV head (head
//                    fastest), so each K/V tile is read once for the whole group. Keys stream in tiles of 32 cells through
//                    shared memory as floats (exact from f16 / q8_0); 4 threads a row, each holding a quarter of the
//                    row's q and output (HD / 4 numbers) in registers; scores summed over the quarters with two
//                    shuffles; online softmax in FP32 (running max and sum, as the decode parts). Output divided by the
//                    sum, times sigmoid(gate), as floats and 8-bit blocks (a8_quant's rounding, bit for bit).
//
// Span: dense, cells 0..pos[c]. That is the decode path's span while a token sees at most `top` finished QSA blocks
// (2,048 cells for Qwen4), which covers Y1's prompt; longer prompts need the QSA selection per query (not here yet:
// the caller reads the tail of a longer prompt through the decode path or a later sparse kernel). Positions must be
// ascending within a launch (a prompt's tokens are).
#pragma once
#include "attn.cuh"

namespace tlm {

// Grid (n_head + n_kv + (indexer ? 1 : 0), N); hd threads. p.n_dev is not read: N is the launch's.
__global__ void __launch_bounds__(256) k_pf_attn_prep(const AttnPrepArgs p) {
    TLM_SHARED float sh[512];
    TLM_SHARED float scratch[32];
    tlm_pdl_wait();
    const int b = (int) blockIdx.x, c = (int) blockIdx.y, t = (int) threadIdx.x, hd = p.hd;
    const float pos = (float) p.pos[c];
    if (b < p.n_head) {
        const float x = p.qg[(size_t) c * p.qg_stride + (size_t) b * hd * (p.gated ? 2 : 1) + t];
        sh[t] = p.whole ? row_in(p.qg + (size_t) c * p.qg_stride, b, t, p.n_head, hd, p.bq, p.q_norm, p.eps, scratch) : head_in(x, t, hd, p.bq ? p.bq + b * hd : nullptr, p.q_norm, p.q_norm || p.gated, p.eps, scratch);
        __syncthreads();
        p.qbuf[(size_t) c * p.qbuf_stride + (size_t) b * hd + t] = rope_any(p, sh, t, pos);
    } else if (b < p.n_head + p.n_kv) {
        const int g = b - p.n_head;
        const float x = p.kk[(size_t) c * p.kk_stride + (size_t) g * hd + t];
        sh[t] = p.whole ? row_in(p.kk + (size_t) c * p.kk_stride, g, t, p.n_kv, hd, p.bk, p.k_norm, p.eps, scratch) : head_in(x, t, hd, p.bk ? p.bk + g * hd : nullptr, p.k_norm, p.k_norm || p.gated, p.eps, scratch);
        __syncthreads();
        const float kr = rope_any(p, sh, t, pos);
        const int64_t hb = kv_row_bytes(p.kv_type, hd);
        kv_put32(p.kv_type, p.k_cache + (int64_t) p.pos[c] * p.k_cell + g * hb, t & ~31, kr);
        kv_put32(p.kv_type, p.v_cache + (int64_t) p.pos[c] * p.v_cell + g * hb, t & ~31, p.vv[(size_t) c * p.vv_stride + (size_t) g * hd + t] + (p.bv ? p.bv[g * hd + t] : 0.0f));
    } else if (p.iq && t < p.qsa_dim) {
        const float raw = p.ik[(size_t) c * p.ik_stride + t];
        p.kc[(size_t) p.pos[c] * p.qsa_dim + t] = f2h_bits(raw);
        if (p.ik_out) p.ik_out[(size_t) c * p.ik_out_stride + t] = raw;
    }
    tlm_pdl_trigger();
}
// The indexer's query heads, normed and rotated -> iqbuf (needed past QSA's budget only, for k_qsa_score). Grid (heads, n); hd threads (>= qsa_dim)
__global__ void __launch_bounds__(256) k_pf_qsa_q(const AttnPrepArgs p) {
    TLM_SHARED float sh[512];
    TLM_SHARED float scratch[32];
    tlm_pdl_wait();
    const int h = (int) blockIdx.x, c = (int) blockIdx.y, t = (int) threadIdx.x, D = p.qsa_dim;
    const float v = head_norm(t < D ? p.iq[(size_t) c * p.iq_stride + (size_t) h * D + t] : 0.0f, t, D, p.iq_norm, p.eps, scratch);
    if (t < D) sh[t] = v;
    __syncthreads();
    if (t < D) p.iqbuf[(size_t) c * p.iqbuf_stride + (size_t) h * D + t] = rope_neox(sh, t, p.n_rot, (float) p.pos[c], p.base, 1.0f, 1.0f);
    tlm_pdl_trigger();
}

// Grid N (blocks for tokens that do not end a block leave at once); hd threads (>= qsa_dim, a multiple of 32).
__global__ void __launch_bounds__(256) k_pf_qsa_bkeys(const AttnPrepArgs p) {
    TLM_SHARED float sh[512];
    TLM_SHARED float scratch[32];
    tlm_pdl_wait();
    const int c = (int) blockIdx.x, t = (int) threadIdx.x, D = p.qsa_dim, R = p.ratio;
    const int pc = p.pos[c];
    if (!p.iq || (pc + 1) % R != 0) return;
    float m = 0.0f;
    if (t < D) {
        for (int j = 0; j < R; ++j) m += h2f_d(p.kc[(size_t) (pc - R + 1 + j) * D + t]);
        m /= (float) R;
    }
    const float v = head_norm(m, t, D, p.ik_norm, p.eps, scratch);
    if (t < D) sh[t] = v;
    __syncthreads();
    const float r = t < D ? rope_neox(sh, t, p.n_rot, (float) (pc - R + 1), p.base, 1.0f, 1.0f) : 0.0f;
    __syncthreads();                                // (every lane has read the raw keys before any is replaced)
    if (t < D) p.kc[(size_t) pc * D + t] = f2h_bits(r);
    tlm_pdl_trigger();
}

struct PfAttArgs {
    const float * q; int64_t q_stride;              // normed, rotated queries [n_head][hd] per token (k_pf_attn_prep)
    const uint8_t * k_cache, * v_cache; int64_t k_cell, v_cell;
    const float * qg; int64_t qg_stride;            // gates: head h's at qg + c * qg_stride + h * 2 hd + hd (null: none)
    float * o; int64_t o_stride;                    // [n_head * hd] per token, or null
    A8g * oq; int64_t oq_stride;                    // [n_head * hd / 32] per token
    int n_head, n_kv, N;
    float scale;
    const int * pos;                                // [N], ascending
    int win;                                        // a token sees its last `win` cells only (0: all; Gemma's sliding layers)
    // keys and values that come a slice of cells at a time (they lie in RAM): this launch sees cells [lo, hi) only (hi 0: all) and takes the rows'
    // running sums from the slice before it, or hands them on: [N][n_head][hd + 2], the output's numbers, then the largest score and the sum
    int lo, hi, more;                               // more: not the last slice, nothing is written but carry
    float * carry;
};
// the first cell a block reads (its first token's), and how far back a token sees
static __device__ __forceinline__ int pf_att_first(const PfAttArgs & p, int c0) { const int f = p.win > 0 ? p.pos[c0] - p.win + 1 : 0; return f > p.lo ? f : p.lo; }
static __device__ __forceinline__ int pf_att_end(const PfAttArgs & p, int clast) { const int e = p.pos[clast] + 1; return p.hi > 0 && p.hi < e ? p.hi : e; }
static __device__ __forceinline__ float * pf_att_carry(const PfAttArgs & p, int c, int h, int hd) { return p.carry + ((size_t) c * p.n_head + h) * (hd + 2); }
static __device__ __forceinline__ unsigned pf_att_span(const PfAttArgs & p) { return p.win > 0 ? (unsigned) p.win : 0x7fffffffu; }

constexpr int kPfAttRows = 64, kPfAttKT = 32;

static inline size_t pf_attn_smem(int hd) { return (size_t) kPfAttKT * 4 * (hd / 4 + 4) * sizeof(float); }

// Grid (ceil(N / (64 / G)), n_kv); 256 threads; dynamic shared memory pf_attn_smem(HD). G = n_head / n_kv, up to 64 (one that doesn't divide 64, as Llama's 3:
// the last 64 % G rows stay empty). HD 64: a thread has 16 numbers, two threads an 8-bit block.
template <int HD, int KV>
__global__ void __launch_bounds__(256) k_pf_attn(const PfAttArgs p) {
    constexpr int Q4 = HD / 4, QP = Q4 + 4, PITCH = 4 * QP, KT = kPfAttKT;
    static_assert(HD == 64 || HD == 128 || HD == 256, "HD: 64, 128 or 256");
    TLM_DYN_SMEM(float, kv);
    tlm_pdl_wait();
    const int G = p.n_head / p.n_kv, QT = kPfAttRows / G;
    const int g = (int) blockIdx.y, c0 = (int) blockIdx.x * QT;
    const int tid = (int) threadIdx.x, row = tid >> 2, qd = tid & 3;
    const int clast = (c0 + QT < p.N ? c0 + QT : p.N) - 1;
    const int tc = c0 + row / G, h = g * G + row % G;
    const bool valid = tc < p.N && row < QT * G;
    const int pos = p.pos[valid ? tc : clast];
    const int nkeys = pf_att_end(p, clast), first = pf_att_first(p, c0);
    const unsigned span = pf_att_span(p);
    const int64_t hb = kv_row_bytes(KV, HD);
    float q[Q4], o[Q4];
#pragma unroll
    for (int i = 0; i < Q4; ++i) { q[i] = valid ? p.q[(size_t) tc * p.q_stride + (size_t) h * HD + qd * Q4 + i] : 0.0f; o[i] = 0.0f; }
    float m = -1e30f, l = 0.0f;                     // (finite: a window may begin after a row's first tile)
    if (p.carry && p.lo > 0 && valid) {
        const float * r = pf_att_carry(p, tc, h, HD);
#pragma unroll
        for (int i = 0; i < Q4; ++i) o[i] = r[qd * Q4 + i];
        m = r[HD]; l = r[HD + 1];
    }
    for (int t0 = first; t0 < nkeys; t0 += KT) {
        const int nt = KT < nkeys - t0 ? KT : nkeys - t0;
        __syncthreads();
        for (int i = tid; i < nt * HD; i += 256) {
            const int k = i / HD, d = i % HD;
            kv[k * PITCH + (d / Q4) * QP + d % Q4] = kv_get(KV, p.k_cache + (int64_t) (t0 + k) * p.k_cell + g * hb, d);
        }
        __syncthreads();
        float s[KT];
        float mx = m;
#pragma unroll
        for (int k = 0; k < KT; ++k) {
            const float * kr = kv + k * PITCH + qd * QP;
            float d = 0.0f;
#pragma unroll
            for (int i = 0; i < Q4; ++i) d = tlm_fma(q[i], kr[i], d);
            d += tlm_shfl_xor(d, 1, 4);
            d += tlm_shfl_xor(d, 2, 4);
            s[k] = (k < nt && (unsigned) (pos - t0 - k) < span) ? d * p.scale : -INFINITY;
            mx = k_fmax(mx, s[k]);
        }
        const float a = k_exp(m - mx);              // (mx is finite: m is)
        l *= a;
#pragma unroll
        for (int k = 0; k < KT; ++k) { s[k] = k_exp(s[k] - mx); l += s[k]; }
        m = mx;
#pragma unroll
        for (int i = 0; i < Q4; ++i) o[i] *= a;
        __syncthreads();
        for (int i = tid; i < nt * HD; i += 256) {
            const int k = i / HD, d = i % HD;
            kv[k * PITCH + (d / Q4) * QP + d % Q4] = kv_get(KV, p.v_cache + (int64_t) (t0 + k) * p.v_cell + g * hb, d);
        }
        __syncthreads();
#pragma unroll
        for (int k = 0; k < KT; ++k) {
            if (k < nt) {
                const float * vr = kv + k * PITCH + qd * QP;
#pragma unroll
                for (int i = 0; i < Q4; ++i) o[i] = tlm_fma(s[k], vr[i], o[i]);
            }
        }
    }
    if (p.more) {
        if (valid) {
            float * r = pf_att_carry(p, tc, h, HD);
#pragma unroll
            for (int i = 0; i < Q4; ++i) r[qd * Q4 + i] = o[i];
            if (qd == 0) { r[HD] = m; r[HD + 1] = l; }
        }
    } else if (valid) {
        const float inv = l > 0.0f ? 1.0f / l : 0.0f;
        const size_t d0 = (size_t) h * HD + (size_t) qd * Q4;
#pragma unroll
        for (int i = 0; i < Q4; ++i) {
            o[i] *= inv;
            if (p.qg) o[i] *= k_sigm(p.qg[(size_t) tc * p.qg_stride + (size_t) h * 2 * HD + HD + qd * Q4 + i]);
            if (p.o) p.o[(size_t) tc * p.o_stride + d0 + i] = o[i];
        }
        if constexpr (Q4 == 16) {                   // (two threads a block: the same rounding)
            float amax = 0.0f;
#pragma unroll
            for (int i = 0; i < Q4; ++i) amax = k_fmax(amax, fabsf(o[i]));
            amax = k_fmax(amax, tlm_shfl_xor(amax, 1, 4));
            const float d = amax / 127.0f;
            A8g * r = p.oq + (size_t) tc * p.oq_stride + d0 / 32;
            int s = 0;
#pragma unroll
            for (int i = 0; i < Q4; ++i) { const int qq = amax == 0.0f ? 0 : (int) roundf(o[i] / d); r->q[(qd & 1) * 16 + i] = (int8_t) qq; s += qq; }
            if (qd & 1) r->s1 = d * (float) s; else { r->d = d; r->s0 = d * (float) s; r->pad = 0.0f; }
        }
#pragma unroll
        for (int b = 0; b < Q4 / 32; ++b) {         // 8-bit blocks: wdot.cuh a8_quant's rounding, one thread a block
            float amax = 0.0f;
#pragma unroll
            for (int i = 0; i < 32; ++i) amax = k_fmax(amax, fabsf(o[32 * b + i]));
            const float d = amax / 127.0f;
            A8g r;
            int s0 = 0, s1 = 0;
#pragma unroll
            for (int i = 0; i < 32; ++i) {
                const int qq = amax == 0.0f ? 0 : (int) roundf(o[32 * b + i] / d);
                r.q[i] = (int8_t) qq;
                if (i < 16) s0 += qq; else s1 += qq;
            }
            r.d = d; r.s0 = d * (float) s0; r.s1 = d * (float) s1; r.pad = 0.0f;
            p.oq[(size_t) tc * p.oq_stride + d0 / 32 + b] = r;
        }
    }
    tlm_pdl_trigger();
}

} // namespace tlm
