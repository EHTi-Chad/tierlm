// tierlm engine, kernel library tier P: gated attention with QSA for a window of tokens (KERNEL_LIST K7, K8, K9).
// Reference maths: src/model/attn.cpp attn_block (Qwen3.5 / Flash-Next gated attention, per-head q/k norms, NeoX
// rotation of the first n_rot numbers), the token engine's k_attprep / k_qsa_* / k_attn / k_attcomb.
//
//   k_attn_prep   per token c at position pos[c] (its cell): q heads RMS-normed (x q_norm) and rotated -> qbuf; k heads
//                 normed and rotated, v as is, both into the context memory (f16 or q8_0); the QSA indexer: its raw key
//                 into its f16 cache, its query heads normed and rotated, and when the token ends a block of R cells the
//                 block key (mean of the block's R raw keys, normed, rotated to the block's first position) kept where the
//                 block's last raw key was. The window's tokens are written at their own cells, so later tokens of the
//                 window see earlier ones (causal inside the window).
//   k_qsa_score   past the budget (more than `top` finished blocks): every finished block's score per token,
//                 sum over the indexer's heads of relu(q_h . block key) / sqrt(D)
//   k_qsa_select  per token: the `top` best blocks (radix select on the scores' bits), listed in ascending block order;
//                 ties at the threshold taken lowest block first, so the list (and the attention's sum order) is fixed
//   k_attn        per token: attention over its span (positions 0..pos, or the selected blocks then its own unfinished
//                 block) in kAttSplit parts; a block per (KV head, part, token) with the head's G query heads together
//   k_attn_comb   per token and head: the parts combined, times sigmoid(gate) -> floats (optional) and 8-bit blocks
//
// A token's results depend only on its own query, its position and the cells it sees, never on the window width.
#pragma once
#include "kcommon.cuh"

namespace tlm {

// NeoX rotation of the first n_rot numbers of a head held one a thread (t) in sh[]: pairs (i, i + n_rot / 2)
static __device__ __forceinline__ float rope_neox(const float * sh, int t, int n_rot, float pos, float base, float fscale, float mscale) {
    if (t >= n_rot) return sh[t];
    const int half = n_rot / 2, i = t % half;
    const float theta = fscale * pos * k_pow(base, -2.0f * (float) i / (float) n_rot);
    const float cs = k_cos(theta) * mscale, sn = k_sin(theta) * mscale;
    return t < half ? sh[t] * cs - sh[t + half] * sn : sh[t - half] * sn + sh[t] * cs;
}

struct AttnPrepArgs {
    const float * qg; int qg_stride; int gated;     // token c's queries at qg + c * qg_stride; head h at h * hd * (gated ? 2 : 1)
    const float * kk; int kk_stride;                // [n_kv][hd] per token
    const float * vv; int vv_stride;
    const float * q_norm, * k_norm;                 // [hd], or null (no norm)
    uint8_t * k_cache, * v_cache; int64_t k_cell, v_cell;   // bytes a cell (all KV heads)
    int kv_type;                                    // KV_F16 / KV_Q8_0
    float * qbuf; int qbuf_stride;                  // [n_head][hd] per token
    int n_head, n_kv, hd, n_rot;
    float base, fscale, mscale, eps;
    const int * pos;                                // [n] each token's position (= its cell)
    // the QSA indexer (iq null: none)
    const float * iq; int iq_stride; const float * ik; int ik_stride;
    const float * iq_norm, * ik_norm;
    uint16_t * kc;                                  // [cells][D] f16
    float * iqbuf; int iqbuf_stride;                // [heads][D] per token
    float * ik_out; int ik_out_stride;              // the raw key per token (for the host), or null
    int qsa_heads, qsa_dim, ratio;
    const int * n_dev;
    // (wave 7) M-RoPE for image / video tokens (mpos null: plain NeoX by pos[]): component j (0 time, 1 height, 2 width,
    // 3 extra) of token c's position at mpos[j * mpos_stride + c]; msec[4]: the sections in rotation pairs. Rotation pair
    // i takes its position from the section it falls in: interleaved (mrope_inter = 1, Qwen3-VL / Qwen3.5: i % 3 picks
    // t / h / w while i < 3 x that section, else the extra) or contiguous (0, Qwen2-VL: [s0 t | s1 h | s2 w | rest e]).
    // With all components equal this is plain NeoX, bit for bit. The cell written stays pos[c]. q and k heads only (not
    // the QSA indexer).
    const int * mpos; int mpos_stride; int msec[4]; int mrope_inter;
    // rotary positions of their own (null: pos[], the cells): token c's 3 parts (start, row, column) at r3[j * r3_stride + c], and
    // at b3 those of the first cell of the QSA block that ends with token c. Pair i takes part 1 when i % 3 == 1 and i < 3 sec1, part
    // 2 when i % 3 == 2 and i < 3 sec2, else part 0: for text, whose parts are equal, plain NeoX. The indexer's rotations too
    // (unlike mpos). A picture's words have 3 different parts, and text after one a position that isn't its cell.
    const int * r3, * b3; int r3_stride, sec1, sec2;
    const int * base_c;                             // several conversations: each token's first cell (its cell: base_c[c] + pos[c]); null: 0
    // the plain transformers (Llama, Qwen2, Qwen3): biases on q, k and v [heads * hd] (null: none); pairs: Llama's rotation of numbers next to each
    // other (2 i, 2 i + 1), not NeoX's halves; ff: each pair's frequency divided by ff[i] (Llama 3.1's rope_freqs; null: none)
    const float * bq, * bk, * bv;
    int pairs;
    const float * ff;
    int whole;                                      // q_norm and k_norm over the token's whole row of heads (OLMoE), not head by head
};
static __device__ __forceinline__ int cell0(const int * base_c, int c) { return base_c ? base_c[c] : 0; }

static __device__ __forceinline__ float r3_pos(const AttnPrepArgs & p, const int * r, int c, int t) {
    const int i = t % (p.n_rot / 2 > 0 ? p.n_rot / 2 : 1);      // (Llama's pairs have one part: whatever i)
    const int j = i % 3 == 1 && i < 3 * p.sec1 ? 1 : i % 3 == 2 && i < 3 * p.sec2 ? 2 : 0;
    return (float) r[(size_t) j * p.r3_stride + c];
}

// the position rotation pair i (of n_rot / 2) of token c uses
static __device__ __forceinline__ float mrope_pos(const AttnPrepArgs & p, int c, int i) {
    const int sd = p.msec[0] + p.msec[1] + p.msec[2] + p.msec[3];
    const int s = sd > 0 ? i % sd : i;
    int j;
    if (p.mrope_inter) j = (s % 3 == 1 && s < 3 * p.msec[1]) ? 1 : (s % 3 == 2 && s < 3 * p.msec[2]) ? 2 : (s % 3 == 0 && s < 3 * p.msec[0]) ? 0 : 3;
    else j = s < p.msec[0] ? 0 : s < p.msec[0] + p.msec[1] ? 1 : s < p.msec[0] + p.msec[1] + p.msec[2] ? 2 : 3;
    return (float) p.mpos[(size_t) j * p.mpos_stride + c];
}

// RMS norm of one head held one a thread (t < len; the rest pass 0), times w (or 1)
static __device__ __forceinline__ float head_norm(float x, int t, int len, const float * w, float eps, float * scratch) {
    const float ss = block_sum(t < len ? x * x : 0.0f, scratch);
    return t < len ? x * k_rsqrt(ss / (float) len + eps) * (w ? w[t] : 1.0f) : 0.0f;
}

// a query or key head's rotation, whichever the model has
static __device__ __forceinline__ float rope_any(const AttnPrepArgs & p, const float * sh, int t, float pos) {
    if (!p.pairs && !p.ff) return rope_neox(sh, t, p.n_rot, pos, p.base, p.fscale, p.mscale);
    if (t >= p.n_rot) return sh[t];
    const int half = p.n_rot / 2, i = p.pairs ? t >> 1 : t % half, a = p.pairs ? t & ~1 : i, b = p.pairs ? t | 1 : i + half;
    const float theta = p.fscale * pos * k_pow(p.base, -2.0f * (float) i / (float) p.n_rot) / (p.ff ? p.ff[i] : 1.0f);
    const float cs = k_cos(theta) * p.mscale, sn = k_sin(theta) * p.mscale;
    return t == a ? sh[a] * cs - sh[b] * sn : sh[a] * sn + sh[b] * cs;
}
// a query or key head's number ready to rotate: with its bias, and normed if the model norms it
static __device__ __forceinline__ float head_in(float x, int t, int hd, const float * b, const float * w, bool norm, float eps, float * scratch) {
    if (b) x += b[t];
    return norm ? head_norm(x, t, hd, w, eps, scratch) : x;
}

// the same for a norm over all n heads of a token's row (OLMoE): every head's block adds the row up for itself (the row lies in the card's cache),
// so it needs no launch of its own
static __device__ __forceinline__ float row_in(const float * row, int h, int t, int n, int hd, const float * b, const float * w, float eps, float * scratch) {
    const int len = n * hd, nt = (int) blockDim.x;
    float s = 0.0f;
    for (int i = t; i < len; i += nt) { const float x = row[i] + (b ? b[i] : 0.0f); s += x * x; }
    const float f = k_rsqrt(block_sum(s, scratch) / (float) len + eps);
    if (t >= hd) return 0.0f;
    const int i = h * hd + t;
    return (row[i] + (b ? b[i] : 0.0f)) * f * (w ? w[i] : 1.0f);
}

// Grid (n_head + n_kv + (indexer ? 1 : 0), kWinMax); hd threads (a multiple of 32, >= qsa_dim).
__global__ void __launch_bounds__(256) k_attn_prep(const AttnPrepArgs p) {
    TLM_SHARED float sh[512];
    TLM_SHARED float scratch[32];
    tlm_pdl_wait();
    tlm_pdl_trigger();                              // (early: the next launch is scheduled now; it waits for this one to finish)
    const int n = win_n(p.n_dev);
    const int b = (int) blockIdx.x, c = (int) blockIdx.y, t = (int) threadIdx.x, hd = p.hd;
    if (b < p.n_head + p.n_kv) {
        if (c >= n) return;
        const float pos = p.mpos ? mrope_pos(p, c, t % (p.n_rot / 2 > 0 ? p.n_rot / 2 : 1)) : p.r3 ? r3_pos(p, p.r3, c, t) : (float) p.pos[c];
        if (b < p.n_head) {
            const float x = p.qg[(size_t) c * p.qg_stride + (size_t) b * hd * (p.gated ? 2 : 1) + t];
            sh[t] = p.whole ? row_in(p.qg + (size_t) c * p.qg_stride, b, t, p.n_head, hd, p.bq, p.q_norm, p.eps, scratch)
                            : head_in(x, t, hd, p.bq ? p.bq + b * hd : nullptr, p.q_norm, p.q_norm || p.gated, p.eps, scratch);
            __syncthreads();
            p.qbuf[(size_t) c * p.qbuf_stride + (size_t) b * hd + t] = rope_any(p, sh, t, pos);
            return;
        }
        const int g = b - p.n_head;
        const float x = p.kk[(size_t) c * p.kk_stride + (size_t) g * hd + t];
        sh[t] = p.whole ? row_in(p.kk + (size_t) c * p.kk_stride, g, t, p.n_kv, hd, p.bk, p.k_norm, p.eps, scratch)
                        : head_in(x, t, hd, p.bk ? p.bk + g * hd : nullptr, p.k_norm, p.k_norm || p.gated, p.eps, scratch);
        __syncthreads();
        const float kr = rope_any(p, sh, t, pos);
        const int64_t hb = kv_row_bytes(p.kv_type, hd);
        uint8_t * krow = p.k_cache + (int64_t) (cell0(p.base_c, c) + p.pos[c]) * p.k_cell + g * hb;
        uint8_t * vrow = p.v_cache + (int64_t) (cell0(p.base_c, c) + p.pos[c]) * p.v_cell + g * hb;
        kv_put32(p.kv_type, krow, t & ~31, kr);
        kv_put32(p.kv_type, vrow, t & ~31, p.vv[(size_t) c * p.vv_stride + (size_t) g * hd + t] + (p.bv ? p.bv[g * hd + t] : 0.0f));
        return;
    }
    // the indexer: one block (y = 0) for all the window's tokens, in order
    if (c != 0 || !p.iq) return;
    const int D = p.qsa_dim, R = p.ratio;
    for (int cc = 0; cc < n; ++cc) {
        if (t < D) {
            const float raw = p.ik[(size_t) cc * p.ik_stride + t];
            p.kc[(size_t) (cell0(p.base_c, cc) + p.pos[cc]) * D + t] = f2h_bits(raw);
            if (p.ik_out) p.ik_out[(size_t) cc * p.ik_out_stride + t] = raw;
        }
        for (int h = 0; h < p.qsa_heads; ++h) {
            const float x = t < D ? p.iq[(size_t) cc * p.iq_stride + (size_t) h * D + t] : 0.0f;
            const float v = head_norm(x, t, D, p.iq_norm, p.eps, scratch);
            if (t < D) sh[t] = v;
            __syncthreads();
            if (t < D) p.iqbuf[(size_t) cc * p.iqbuf_stride + (size_t) h * D + t] = rope_neox(sh, t, p.n_rot, p.r3 ? r3_pos(p, p.r3, cc, t) : (float) p.pos[cc], p.base, 1.0f, 1.0f);
            __syncthreads();
        }
    }
    __threadfence();
    __syncthreads();
    for (int cc = 0; cc < n; ++cc) {                    // block keys, after every raw key of the window is in
        const int pc = p.pos[cc], pw = cell0(p.base_c, cc) + pc;
        if ((pc + 1) % R != 0) continue;
        float m = 0.0f;
        if (t < D) {
            for (int j = 0; j < R; ++j) m += h2f_d(((const volatile uint16_t *) p.kc)[(size_t) (pw - R + 1 + j) * D + t]);
            m /= (float) R;
        }
        const float v = head_norm(m, t, D, p.ik_norm, p.eps, scratch);
        if (t < D) sh[t] = v;
        __syncthreads();
        const float r = t < D ? rope_neox(sh, t, p.n_rot, p.b3 ? r3_pos(p, p.b3, cc, t) : (float) (pc - R + 1), p.base, 1.0f, 1.0f) : 0.0f;
        __syncthreads();
        if (t < D) p.kc[(size_t) pw * D + t] = f2h_bits(r);
    }
    tlm_pdl_trigger();
}

struct QsaArgs {
    const uint16_t * kc;                            // the indexer's cache (block keys at each block's last cell)
    const float * iq; int iq_stride;                // normed, rotated queries [heads][D] per token
    float * score; int score_stride;                // [blocks] per token
    int * sel; int sel_stride;                      // [top] per token: the kept blocks, ascending
    int * info;                                     // [2] per token: sparse (1) or not, the span's length
    int heads, D, R, top;
    const int * pos;
    const int * n_dev;
    const int * base_c;                             // (AttnPrepArgs::base_c)
};

// Grid: any (e.g. 2-4 blocks an SM); 256 threads; dynamic shared memory kWinMax * heads * D floats.
__global__ void __launch_bounds__(256) k_qsa_score(const QsaArgs p) {
    TLM_DYN_SMEM(float, qs);
    tlm_pdl_wait();
    tlm_pdl_trigger();                              // (early: the next launch is scheduled now; it waits for this one to finish)
    const int n = win_n(p.n_dev);
    int nbmax = 0;
    for (int c = 0; c < n; ++c) { const int nb = (p.pos[c] + 1) / p.R; if (nb > p.top && nb > nbmax) nbmax = nb; }
    if (nbmax == 0) return;
    const int hD = p.heads * p.D;
    for (int i = (int) threadIdx.x; i < n * hD; i += (int) blockDim.x) qs[i] = p.iq[(size_t) (i / hD) * p.iq_stride + i % hD];
    __syncthreads();
    const int lane = tlm_lane(), per = p.D / TLM_WS;
    const int warps = (int) gridDim.x * ((int) blockDim.x / TLM_WS);
    const float inv = k_rsqrt((float) p.D);
    for (int b = (int) blockIdx.x * ((int) blockDim.x / TLM_WS) + (int) threadIdx.x / TLM_WS; b < nbmax; b += warps) {
        int bs = cell0(p.base_c, 0);
        const uint16_t * k = p.kc + (size_t) (bs + b * p.R + p.R - 1) * p.D;
        float kv[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) kv[j] = j < per ? h2f_d(k[lane * per + j]) : 0.0f;
        for (int c = 0; c < n; ++c) {
            const int nb = (p.pos[c] + 1) / p.R;
            if (nb <= p.top || b >= nb) continue;                       // (the same for every lane)
            if (p.base_c && p.base_c[c] != bs) {                        // (another conversation's keys)
                bs = p.base_c[c];
                k = p.kc + (size_t) (bs + b * p.R + p.R - 1) * p.D;
#pragma unroll
                for (int j = 0; j < 8; ++j) kv[j] = j < per ? h2f_d(k[lane * per + j]) : 0.0f;
            }
            float s = 0.0f;
            for (int h = 0; h < p.heads; ++h) {
                float d = 0.0f;
#pragma unroll
                for (int j = 0; j < 8; ++j) if (j < per) d = tlm_fma(kv[j], qs[c * hD + h * p.D + lane * per + j], d);
                d = tlm_warp_sum(d);
                s += k_fmax(d, 0.0f);
            }
            if (lane == 0) p.score[(size_t) c * p.score_stride + b] = s * inv;
        }
    }
    tlm_pdl_trigger();
}

static __device__ __forceinline__ uint32_t f_key(float f) {         // order-preserving key of a float
    uint32_t u;
    memcpy(&u, &f, 4);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

// Inclusive prefix sum of v over the block's threads in thread order (blockDim.x a multiple of 32, at most 1024); every
// thread gets its own prefix and *total the block's sum. ws: 32 words of shared memory. Integers: any order of additions
// gives the same result as a serial pass.
static __device__ __forceinline__ unsigned qsa_block_scan(unsigned v, unsigned * ws, unsigned * total) {
    const int lane = tlm_lane(), w = (int) threadIdx.x / TLM_WS, nw = (int) blockDim.x / TLM_WS;
#pragma unroll
    for (int o = 1; o < TLM_WS; o <<= 1) {
        const unsigned t = tlm_shfl((int) v, lane >= o ? lane - o : lane);
        if (lane >= o) v += t;
    }
    __syncthreads();
    if (lane == TLM_WS - 1) ws[w] = v;
    __syncthreads();
    unsigned before = 0, all = 0;
    for (int i = 0; i < nw; ++i) { const unsigned x = ws[i]; if (i < w) before += x; all += x; }
    *total = all;
    return before + v;
}

// one token's choice, by a block of 1024 threads
// (wave 8) The digit search and the list offsets are block-wide scans instead of one thread's serial passes over 256 bins
// and 1024 counts (those took most of the kernel's time once a chat passes the budget); the kept list is the same.
static __device__ __forceinline__ void qsa_select_row(const float * sc, int pos, int R, int top, int * sel, int * info) {
    TLM_SHARED unsigned hist[256], suf[257];
    TLM_SHARED unsigned ws[32];
    TLM_SHARED unsigned prefix, mask_hi, want;
    const int tid = (int) threadIdx.x, nt = (int) blockDim.x, nb = (pos + 1) / R;
    if (nb <= top) {
        if (tid == 0) { info[0] = 0; info[1] = pos + 1; }
        return;
    }
    if (tid == 0) { prefix = 0; mask_hi = 0; want = (unsigned) top; }
    __syncthreads();
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (int i = tid; i < 256; i += nt) hist[i] = 0;
        __syncthreads();
        for (int b = tid; b < nb; b += nt) {
            const uint32_t k = f_key(sc[b]);
            if ((k & mask_hi) == prefix) atomicAdd(&hist[(k >> shift) & 0xff], 1u);
        }
        __syncthreads();
        // the digit where the top `want` end: the largest d >= 1 whose suffix count sum_{d' >= d} hist[d'] reaches want
        // (0 if none), and the count above it. suf[d] = that suffix sum, from a scan over the bins in falling order.
        {
            unsigned tot;
            const unsigned sv = qsa_block_scan(tid < 256 ? hist[255 - tid] : 0u, ws, &tot);
            if (tid < 256) suf[255 - tid] = sv;
            if (tid == 0) suf[256] = 0;
            __syncthreads();
            const unsigned wnt = want;
            unsigned hits;
            (void) qsa_block_scan(tid >= 1 && tid < 256 && suf[tid] >= wnt ? 1u : 0u, ws, &hits);
            if (tid == 0) {                                         // (suf falls as d rises: the hits are d = 1..hits)
                const int d = (int) hits;
                want = wnt - suf[d + 1];
                prefix |= (uint32_t) d << shift;
                mask_hi |= 0xffu << shift;
            }
        }
        __syncthreads();
    }
    // prefix: the top-th largest key. Keep every block above it and the first `want` (lowest ids) equal to it, in order.
    const uint32_t thr = prefix;
    const int chunk = (nb + nt - 1) / nt, b0 = tid * chunk, b1 = b0 + chunk < nb ? b0 + chunk : nb;
    unsigned na = 0, ntie = 0;
    for (int b = b0; b < b1; ++b) { const uint32_t k = f_key(sc[b]); na += k > thr; ntie += k == thr; }
    unsigned tot;
    unsigned ab = qsa_block_scan(na, ws, &tot) - na;               // exclusive prefix sums, in thread order
    __syncthreads();
    unsigned tb = qsa_block_scan(ntie, ws, &tot) - ntie;
    for (int b = b0; b < b1; ++b) {
        const uint32_t k = f_key(sc[b]);
        const unsigned at = ab + (tb < want ? tb : want);
        if (k > thr) { sel[at] = b; ++ab; }
        else if (k == thr) { if (tb < want) sel[at] = b; ++tb; }
    }
    if (tid == 0) { info[0] = 1; info[1] = top * R + (pos - nb * R + 1); }
}

// Grid kWinMax (a block a token); 1024 threads.
__global__ void __launch_bounds__(1024) k_qsa_select(const QsaArgs p) {
    tlm_pdl_wait();
    tlm_pdl_trigger();                              // (early: the next launch is scheduled now; it waits for this one to finish)
    const int c = (int) blockIdx.x;
    if (c >= win_n(p.n_dev)) return;
    qsa_select_row(p.score + (size_t) c * p.score_stride, p.pos[c], p.R, p.top, p.sel + (size_t) c * p.sel_stride, p.info + 2 * c);
    tlm_pdl_trigger();
}

constexpr int kAttSplit = 32;                       // parts a token's span is cut into
constexpr int kAttGMax = 16;                        // query heads a KV head

struct AttArgs {
    const float * q; int q_stride;                  // normed, rotated queries [n_head][hd] per token
    const uint8_t * k_cache, * v_cache; int64_t k_cell, v_cell;
    float * part_o, * part_m, * part_l;             // per token: [n_head][kAttSplit][hd], [n_head][kAttSplit] x 2
    int n_head, n_kv;
    float scale;
    const int * sel; int sel_stride; const int * info;     // k_qsa_select's lists (info null: always dense)
    int R;
    const int * pos;
    const int * n_dev;
    // parts sized to the span (0, 0: kAttSplit parts of ceil(L / kAttSplit) cells, as before): `split` parts at most
    // (the part buffers' stride), each at least `min_chunk` cells, so a long span fills the card and a short one isn't cut
    // into slivers. Depends only on the token's span, never on the window.
    int split, min_chunk;
    const int * base_c;                             // (AttnPrepArgs::base_c)
    int group;                                      // 1: a tile's values are read together, then summed in the same order
};

// Grid (n_kv, split or kAttSplit, kWinMax); 256 threads (HD <= 256).
template <int HD, int KV, int GM = kAttGMax>                // (GM: query heads a KV head at most)
__global__ void __launch_bounds__(256) k_attn(const AttArgs p) {
    constexpr int NW = 8, TILE = 32, PER = HD / 32;
    TLM_SHARED float qs[GM * HD];
    TLM_SHARED float sc[TILE][GM];
    TLM_SHARED float mrun[GM], lrun[GM], alpha[GM];
    TLM_SHARED int pidx[TILE];
    tlm_pdl_wait();
    tlm_pdl_trigger();                              // (early: the next launch is scheduled now; it waits for this one to finish)
    const int n = win_n(p.n_dev);
    const int g = (int) blockIdx.x, split = (int) blockIdx.y, c = (int) blockIdx.z;
    if (c >= n) return;
    const int G = p.n_head / p.n_kv;
    const int pos = p.pos[c];
    const int64_t bs = cell0(p.base_c, c);
    const uint8_t * k_cache = p.k_cache + bs * p.k_cell, * v_cache = p.v_cache + bs * p.v_cell;
    const bool sparse = p.info && p.info[2 * c];
    const int L = sparse ? p.info[2 * c + 1] : pos + 1;
    const int S = p.split > 0 ? p.split : kAttSplit;
    int chunk = (L + S - 1) / S;
    if (p.min_chunk > chunk) chunk = p.min_chunk;
    const int c0 = split * chunk, c1 = L < c0 + chunk ? L : c0 + chunk;
    const int64_t hb = kv_row_bytes(KV, HD);
    for (int i = (int) threadIdx.x; i < G * HD; i += (int) blockDim.x) qs[i] = p.q[(size_t) c * p.q_stride + (size_t) g * G * HD + i];
    if ((int) threadIdx.x < GM) { mrun[threadIdx.x] = -INFINITY; lrun[threadIdx.x] = 0.0f; }
    float acc[GM];
#pragma unroll
    for (int h = 0; h < GM; ++h) acc[h] = 0.0f;
    __syncthreads();
    const int lane = tlm_lane(), wk = (int) threadIdx.x / TLM_WS;
    const int nb = (pos + 1) / p.R, top_span = sparse ? L - (pos - nb * p.R + 1) : 0;
    const int * sel = p.sel ? p.sel + (size_t) c * p.sel_stride : nullptr;
    for (int t0 = c0; t0 < c1; t0 += TILE) {
        const int nt = TILE < c1 - t0 ? TILE : c1 - t0;
        if ((int) threadIdx.x < nt) {
            const int i = t0 + (int) threadIdx.x;
            pidx[threadIdx.x] = !sparse ? i : i < top_span ? sel[i / p.R] * p.R + i % p.R : nb * p.R + (i - top_span);
        }
        __syncthreads();
        for (int tt = wk; tt < nt; tt += NW) {
            const uint8_t * kr = k_cache + (int64_t) pidx[tt] * p.k_cell + g * hb;
            float kv[PER];
#pragma unroll
            for (int j = 0; j < PER; ++j) kv[j] = kv_get(KV, kr, lane * PER + j);
            for (int h = 0; h < G; ++h) {
                float d = 0.0f;
#pragma unroll
                for (int j = 0; j < PER; ++j) d = tlm_fma(kv[j], qs[h * HD + lane * PER + j], d);
                d = tlm_warp_sum(d);
                if (lane == 0) sc[tt][h] = d * p.scale;
            }
        }
        __syncthreads();
        if ((int) threadIdx.x < G) {                                   // running max and sum, each score's weight
            const int h = (int) threadIdx.x;
            float mx = mrun[h];
            for (int tt = 0; tt < nt; ++tt) mx = k_fmax(mx, sc[tt][h]);
            const float a = k_exp(mrun[h] - mx);
            float l = lrun[h] * a;
            for (int tt = 0; tt < nt; ++tt) { const float e = k_exp(sc[tt][h] - mx); sc[tt][h] = e; l += e; }
            mrun[h] = mx; lrun[h] = l; alpha[h] = a;
        }
        __syncthreads();
        const int d = (int) threadIdx.x;                               // (256 threads >= HD: one number a thread)
        if (d < HD) {
#pragma unroll
            for (int h = 0; h < GM; ++h) if (h < G) acc[h] *= alpha[h];
            float vv[TILE];
            if (p.group)
#pragma unroll
                for (int tt = 0; tt < TILE; ++tt) vv[tt] = tt < nt ? kv_get(KV, v_cache + (int64_t) pidx[tt] * p.v_cell + g * hb, d) : 0.0f;
            for (int tt = 0; tt < nt; ++tt) {
                const float v = p.group ? vv[tt] : kv_get(KV, v_cache + (int64_t) pidx[tt] * p.v_cell + g * hb, d);
#pragma unroll
                for (int h = 0; h < GM; ++h) if (h < G) acc[h] = tlm_fma(sc[tt][h], v, acc[h]);
            }
        }
        __syncthreads();
    }
    const size_t po = (size_t) c * p.n_head * S;
    if ((int) threadIdx.x < HD) {
#pragma unroll
        for (int h = 0; h < GM; ++h)
            if (h < G) p.part_o[((po + (size_t) (g * G + h) * S + split)) * HD + threadIdx.x] = acc[h];
    }
    if ((int) threadIdx.x < G) {
        p.part_m[po + (size_t) (g * G + threadIdx.x) * S + split] = mrun[threadIdx.x];
        p.part_l[po + (size_t) (g * G + threadIdx.x) * S + split] = lrun[threadIdx.x];
    }
    tlm_pdl_trigger();
}

// PER numbers in a row from i0 (a multiple of PER; PER 2, 4 or 8), read with as few loads as their alignment allows: kv_get's numbers
template <int KV, int PER>
static __device__ __forceinline__ void kv_run(const uint8_t * row, int i0, float * out) {
    if (KV == KV_F16) {
#pragma unroll
        for (int j = 0; j < PER; j += 2) {
            const uint32_t w = *(const uint32_t *) (row + 2 * (i0 + j));
            out[j] = h2f_d((uint16_t) (w & 0xffffu)); out[j + 1] = h2f_d((uint16_t) (w >> 16));
        }
    } else if (KV == KV_Q8_0) {
        const uint8_t * b = row + (i0 / 32) * 34;
        const float s = h2f_d(ld16(b));
#pragma unroll
        for (int j = 0; j < PER; j += 2) {
            const uint32_t w = ld16(b + 2 + i0 % 32 + j);
            out[j] = s * (float) (int8_t) (w & 0xffu); out[j + 1] = s * (float) (int8_t) (w >> 8);
        }
    } else if (KV == KV_Q4_0) {
        const uint8_t * b = row + (i0 / 32) * 18;
        const float s = h2f_d(ld16(b));
        const int l = i0 % 32, sh = l < 16 ? 0 : 4;
#pragma unroll
        for (int j = 0; j < PER; j += 2) {
            const uint32_t w = (uint32_t) ld16(b + 2 + l % 16 + j) >> sh;
            out[j] = s * (float) ((int) (w & 15u) - 8); out[j + 1] = s * (float) ((int) ((w >> 8) & 15u) - 8);
        }
    } else
#pragma unroll
        for (int j = 0; j < PER; ++j) out[j] = kv_get(KV, row, i0 + j);
}

// k_attn for groups of at most GM query heads (4 or 8; 16 works, but is slower), known when it is compiled: the sums stay in registers, and numbers are read several at
// once. The same operations in the same order as k_attn: the same bits.
template <int HD, int KV, int GM>
__global__ void __launch_bounds__(256) k_attn_w(const AttArgs p) {
    constexpr int NW = 8, TILE = 32, PER = HD / 32;
    TLM_SHARED float qs[GM * HD];
    TLM_SHARED float sc[TILE][GM];
    TLM_SHARED float mrun[GM], lrun[GM], alpha[GM];
    TLM_SHARED int pidx[TILE];
    tlm_pdl_wait();
    tlm_pdl_trigger();                              // (early: the next launch is scheduled now; it waits for this one to finish)
    const int n = win_n(p.n_dev);
    const int g = (int) blockIdx.x, split = (int) blockIdx.y, c = (int) blockIdx.z;
    if (c >= n) return;
    const int G = p.n_head / p.n_kv;
    const int pos = p.pos[c];
    const int64_t bs = cell0(p.base_c, c);
    const uint8_t * k_cache = p.k_cache + bs * p.k_cell, * v_cache = p.v_cache + bs * p.v_cell;
    const bool sparse = p.info && p.info[2 * c];
    const int L = sparse ? p.info[2 * c + 1] : pos + 1;
    const int S = p.split > 0 ? p.split : kAttSplit;
    int chunk = (L + S - 1) / S;
    if (p.min_chunk > chunk) chunk = p.min_chunk;
    const int c0 = split * chunk, c1 = L < c0 + chunk ? L : c0 + chunk;
    const int64_t hb = kv_row_bytes(KV, HD);
    for (int i = (int) threadIdx.x; i < G * HD; i += (int) blockDim.x) qs[i] = p.q[(size_t) c * p.q_stride + (size_t) g * G * HD + i];
    if ((int) threadIdx.x < GM) { mrun[threadIdx.x] = -INFINITY; lrun[threadIdx.x] = 0.0f; }
    float acc[GM];
#pragma unroll
    for (int h = 0; h < GM; ++h) acc[h] = 0.0f;
    __syncthreads();
    const int lane = tlm_lane(), wk = (int) threadIdx.x / TLM_WS;
    const int nb = (pos + 1) / p.R, top_span = sparse ? L - (pos - nb * p.R + 1) : 0;
    const int * sel = p.sel ? p.sel + (size_t) c * p.sel_stride : nullptr;
    for (int t0 = c0; t0 < c1; t0 += TILE) {
        const int nt = TILE < c1 - t0 ? TILE : c1 - t0;
        if ((int) threadIdx.x < nt) {
            const int i = t0 + (int) threadIdx.x;
            pidx[threadIdx.x] = !sparse ? i : i < top_span ? sel[i / p.R] * p.R + i % p.R : nb * p.R + (i - top_span);
        }
        __syncthreads();
        {                                                              // the warp's 4 cells read together
            float ks[TILE / NW][PER];
#pragma unroll
            for (int r = 0; r < TILE / NW; ++r) if (wk + r * NW < nt) kv_run<KV, PER>(k_cache + (int64_t) pidx[wk + r * NW] * p.k_cell + g * hb, lane * PER, ks[r]);
#pragma unroll
            for (int h = 0; h < GM; ++h) {
                if (h >= G) break;
                float q[PER];
#pragma unroll
                for (int j = 0; j < PER; ++j) q[j] = qs[h * HD + lane * PER + j];
#pragma unroll
                for (int r = 0; r < TILE / NW; ++r)
                    if (wk + r * NW < nt) {
                        float d = 0.0f;
#pragma unroll
                        for (int j = 0; j < PER; ++j) d = tlm_fma(ks[r][j], q[j], d);
                        d = tlm_warp_sum(d);
                        if (lane == 0) sc[wk + r * NW][h] = d * p.scale;
                    }
            }
        }
        __syncthreads();
        if ((int) threadIdx.x < G) {                                   // running max and sum, each score's weight
            const int h = (int) threadIdx.x;
            float mx = mrun[h];
            for (int tt = 0; tt < nt; ++tt) mx = k_fmax(mx, sc[tt][h]);
            const float a = k_exp(mrun[h] - mx);
            float l = lrun[h] * a;
            for (int tt = 0; tt < nt; ++tt) { const float e = k_exp(sc[tt][h] - mx); sc[tt][h] = e; l += e; }
            mrun[h] = mx; lrun[h] = l; alpha[h] = a;
        }
        __syncthreads();
        const int d = (int) threadIdx.x;                               // (256 threads >= HD: one number a thread)
        if (d < HD) {
#pragma unroll
            for (int h = 0; h < GM; ++h) if (h < G) acc[h] *= alpha[h];
            constexpr int GS = GM <= 4 ? 32 : GM <= 8 ? 16 : 8;        // cells read together, as many as the registers hold
#pragma unroll 1
            for (int r0 = 0; r0 < nt; r0 += GS) {
                float vv[GS];
#pragma unroll
                for (int r = 0; r < GS; ++r) vv[r] = r0 + r < nt ? kv_get(KV, v_cache + (int64_t) pidx[r0 + r] * p.v_cell + g * hb, d) : 0.0f;
#pragma unroll
                for (int r = 0; r < GS; ++r)
                    if (r0 + r < nt) {
#pragma unroll
                        for (int h = 0; h < GM; ++h) if (h < G) acc[h] = tlm_fma(sc[r0 + r][h], vv[r], acc[h]);
                    }
            }
        }
        __syncthreads();
    }
    const size_t po = (size_t) c * p.n_head * S;
    if ((int) threadIdx.x < HD) {
#pragma unroll
        for (int h = 0; h < GM; ++h)
            if (h < G) p.part_o[((po + (size_t) (g * G + h) * S + split)) * HD + threadIdx.x] = acc[h];
    }
    if ((int) threadIdx.x < G) {
        p.part_m[po + (size_t) (g * G + threadIdx.x) * S + split] = mrun[threadIdx.x];
        p.part_l[po + (size_t) (g * G + threadIdx.x) * S + split] = lrun[threadIdx.x];
    }
    tlm_pdl_trigger();
}

struct AttCombArgs {
    const float * part_o, * part_m, * part_l;
    const float * qg; int qg_stride;                // the gates: head h's at qg + c * qg_stride + h * 2 hd + hd (null: no gate)
    float * o; int o_stride;                        // [n_head * hd] per token, or null
    A8g * oq; int oq_stride;                        // [n_head * hd / 32] per token
    int n_head, hd;
    const int * n_dev;
    int split;                                      // AttArgs::split (0: kAttSplit)
    int group;                                      // 1: up to 32 parts read together, then summed in the same order
    int qg_plain;                                   // 1: the gates in a buffer of their own, head h's at qg + c * qg_stride + h * hd (Muse Glimmer)
};

// Grid (n_head, kWinMax); hd threads.
__global__ void __launch_bounds__(256) k_attn_comb(const AttCombArgs p) {
    tlm_pdl_wait();
    tlm_pdl_trigger();                              // (early: the next launch is scheduled now; it waits for this one to finish)
    const int n = win_n(p.n_dev);
    const int h = (int) blockIdx.x, c = (int) blockIdx.y, d = (int) threadIdx.x;
    if (c >= n) return;
    const int S = p.split > 0 ? p.split : kAttSplit;
    const size_t po = (size_t) c * p.n_head * S + (size_t) h * S;
    float M = -INFINITY;
    float num = 0.0f, den = 0.0f;
    constexpr int GS = 32;
    const bool group = p.group && S <= GS;
    if (group) {
        float pm[GS], pl[GS], pv[GS];
#pragma unroll
        for (int s = 0; s < GS; ++s) {
            const bool in = s < S;
            pm[s] = in ? p.part_m[po + s] : -INFINITY; pl[s] = in ? p.part_l[po + s] : 0.0f; pv[s] = in ? p.part_o[(po + s) * p.hd + d] : 0.0f;
        }
#pragma unroll
        for (int s = 0; s < GS; ++s) M = k_fmax(M, pm[s]);
#pragma unroll
        for (int s = 0; s < GS; ++s)
            if (pm[s] != -INFINITY) { const float w = k_exp(pm[s] - M); num = tlm_fma(w, pv[s], num); den = tlm_fma(w, pl[s], den); }
    } else
    for (int s = 0; s < S; ++s) M = k_fmax(M, p.part_m[po + s]);
    for (int s = 0; s < S && !group; ++s) {
        const float m = p.part_m[po + s];
        if (m == -INFINITY) continue;
        const float w = k_exp(m - M);
        num = tlm_fma(w, p.part_o[(po + s) * p.hd + d], num);
        den = tlm_fma(w, p.part_l[po + s], den);
    }
    float o = den > 0.0f ? num / den : 0.0f;
    if (p.qg) o *= k_sigm(p.qg[(size_t) c * p.qg_stride + (p.qg_plain ? (size_t) h * p.hd : (size_t) h * 2 * p.hd + p.hd) + d]);
    if (p.o) p.o[(size_t) c * p.o_stride + (size_t) h * p.hd + d] = o;
    a8_put(p.oq + (size_t) c * p.oq_stride + ((size_t) h * p.hd + d) / 32, o);
    tlm_pdl_trigger();
}

static inline size_t qsa_score_smem(int heads, int D) { return (size_t) kWinMax * heads * D * sizeof(float); }

} // namespace tlm
