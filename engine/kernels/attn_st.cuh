// tierlm engine, kernel library: a prompt's attention on f16 tiles for every card that has them: AMD's RX 7000 and 9000 first of all.
//
//   k_attn_st<HD, KV, SP>  SP false: attn_r.cuh's work (the dense span); true: attn_u.cuh's (a joined list of blocks). Same inputs and outputs
//   k_pf_qsa_score_st      attn_u.cuh's k_pf_qsa_score: every query against every finished block's key, a query as two f16 numbers
//
// NVIDIA's kernels (attn_r, attn_u) stand on where its tiles keep their numbers: a lane has 2 rows of the scores, which is also how the weights go into the next
// product. AMD's tiles keep them the other way round: a lane has one COLUMN of a product, 8 of its 16 rows, and takes one row of each input. So on AMD both
// products are turned over (K Q^T, then V^T P^T): a lane then owns one query row, its scores are the weights the next product wants from it (gfx12: exactly
// those; gfx11: those and its neighbour's), and its sums stay in its registers from the first cell to the last. The `at_` functions below hide the difference.
//
//   - 64 rows a block, 16 a warp, 16 cells a stage. Q lies in shared memory (34 KB at HD 256), the stage's K and V beside it (V turned over: numbers x cells).
//   - AMD has no copy that fills shared memory by itself: the next stage's keys and values are asked for before this one is multiplied and wait in registers.
//   - Rounded to f16: Q, P. The sum of a row's weights is of the rounded ones. Not bit for bit attn_r's or attn_u's: the tiles add in another order.
#pragma once
#include "attn_u.cuh"

namespace tlm {

constexpr int kAstT = 16, kAstThreads = 128;                    // cells a stage; 4 warps
static constexpr size_t attn_st_smem(int hd) { return (size_t) (kPfAttRows + kAstT) * (2 * hd + 16) + (size_t) hd * 2 * kAstT; }
static_assert(attn_st_smem(256) < 64 * 1024, "AMD: 64 KB of shared memory a kernel");
constexpr int kQstB = 32;                                       // blocks a stage of the scores
#if defined(TLM_HAS_ATTN_R)
static_assert(kQstB == kQsScB, "the engine cuts both score kernels' work the same way");
#endif
static constexpr size_t pf_qsa_score_st_smem() { return (size_t) kQstB * (2 * 128 + 16); }

#if defined(TLM_HAS_MMA_F16) && !defined(TLM_HOST_EMU)
#define TLM_AST_BODY 1                                          // (the kernels below have a body only for a card with the tiles)
// Who holds what of C [16 query rows x 16 others]: lane entry i (of 8) belongs to the lane's row number at_ri(i), query row at_row(r) of the warp's 16
#if defined(TLM_HIP)
constexpr int kAtR = 1;                                         // query rows a lane owns
typedef tlm_mmh_b at_q; typedef tlm_mmh_a at_o;
static __device__ __forceinline__ void at_load_q(at_q & q, const uint16_t * p, int ld) { tlm_mmh_load_b(q, p, ld); }
static __device__ __forceinline__ void at_load_o(at_o & o, const uint16_t * p, int ld) { tlm_mmh_load_a(o, p, ld); }
static __device__ __forceinline__ void at_mul(tlm_mmh_c & c, const at_q & q, const at_o & o) { tlm_mmh(c, o, q); }
static __device__ __forceinline__ constexpr int at_ri(int) { return 0; }
static __device__ __forceinline__ int at_row(int) { return tlm_lane() & 15; }
static __device__ __forceinline__ int at_col(int i) { int r, c; tlm_mmh_c_at(i, r, c); return r; }
static __device__ __forceinline__ float at_max(float x) { return k_fmax(x, tlm_shfl_xor(x, 16, 32)); }          // over the lanes that share a query row
template <typename T> static __device__ __forceinline__ T at_sum(T x) { return x + tlm_shfl_xor(x, 16, 32); }
static __device__ __forceinline__ bool at_first() { return tlm_lane() < 16; }                                   // one lane a query row
static __device__ __forceinline__ float at_4rows(float x) { x += tlm_shfl_xor(x, 1, 4); return x + tlm_shfl_xor(x, 2, 4); }     // over 4 query rows next to each other
// the weights (f16) of a lane's own entries as the next product's rows
static __device__ __forceinline__ void at_weights(at_q & q, const uint16_t (&h)[8]) {
#if defined(TLM_MMA_GFX11)
    // (a lane has the even or the odd cells; its neighbour the others)
    const bool hi = (tlm_lane() >> 4) != 0;
    union { uint16_t h[16]; tlm_v16h v; } u;
#pragma unroll
    for (int w = 0; w < 4; ++w) {
        const uint32_t a = (uint32_t) h[2 * w] | (uint32_t) h[2 * w + 1] << 16, b = tlm_shfl_xor(a, 16, 32), e = hi ? b : a, o = hi ? a : b;
        u.h[4 * w] = (uint16_t) e; u.h[4 * w + 1] = (uint16_t) o; u.h[4 * w + 2] = (uint16_t) (e >> 16); u.h[4 * w + 3] = (uint16_t) (o >> 16);
    }
    q.k = u.v;
#else
    union { uint16_t h[8]; tlm_v8h v; } u;
#pragma unroll
    for (int i = 0; i < 8; ++i) u.h[i] = h[i];
    q.k = u.v;
#endif
}
#else
constexpr int kAtR = 2;
typedef tlm_mmh_a at_q; typedef tlm_mmh_b at_o;
static __device__ __forceinline__ void at_load_q(at_q & q, const uint16_t * p, int ld) { tlm_mmh_load_a(q, p, ld); }
static __device__ __forceinline__ void at_load_o(at_o & o, const uint16_t * p, int ld) { tlm_mmh_load_b(o, p, ld); }
static __device__ __forceinline__ void at_mul(tlm_mmh_c & c, const at_q & q, const at_o & o) { tlm_mmh(c, q, o); }
static __device__ __forceinline__ constexpr int at_ri(int i) { return (i >> 1) & 1; }
static __device__ __forceinline__ int at_row(int r) { return (tlm_lane() >> 2) + 8 * r; }
static __device__ __forceinline__ int at_col(int i) { int r, c; tlm_mmh_c_at(i, r, c); return c; }
static __device__ __forceinline__ float at_max(float x) { x = k_fmax(x, tlm_shfl_xor(x, 1, 4)); return k_fmax(x, tlm_shfl_xor(x, 2, 4)); }
template <typename T> static __device__ __forceinline__ T at_sum(T x) { x += tlm_shfl_xor(x, 1, 4); return x + tlm_shfl_xor(x, 2, 4); }
static __device__ __forceinline__ bool at_first() { return (tlm_lane() & 3) == 0; }
static __device__ __forceinline__ float at_4rows(float x) { x += tlm_shfl_xor(x, 4, 16); return x + tlm_shfl_xor(x, 8, 16); }
static __device__ __forceinline__ void at_weights(at_q & q, const uint16_t (&h)[8]) {
#pragma unroll
    for (int w = 0; w < 4; ++w) q.r[w] = (uint32_t) h[2 * w] | (uint32_t) h[2 * w + 1] << 16;
}
#endif
#endif // f16 tiles

// the entry (block << 8 | tokens' bits) that cell k of a stage lies in. By value: a choice between addresses would put the four in AMD's scratch memory
static __device__ __forceinline__ int ast_ent(int4 e, int k) { const int x = e.x, y = e.y, z = e.z, w = e.w, lo = k < 4 ? x : y, hi = k < 12 ? z : w; return k < 8 ? lo : hi; }

// Grid (ceil(N / (64 / G)), n_kv); 128 threads; dynamic shared memory attn_st_smem(HD). G = n_head / n_kv (one that doesn't divide 64: the last 64 % G rows stay empty).
template <int HD, int KV, bool SP>
__global__ void TLM_LB1(128) k_attn_st(const UniAttArgs up) {
#if defined(TLM_AST_BODY)
    constexpr int KT = kAstT, QP = HD + 8, NJ = HD / 16, PC = HD / 8;       // pitches in halves; tiles of 16 numbers; pieces of 8 numbers
    static_assert(HD % 128 == 0 && HD <= 256, "HD: 128 or 256");
    TLM_DYN_SMEM(uint16_t, sm);
    uint16_t * const sq = sm, * const sk = sm + kPfAttRows * QP, * const sv = sk + KT * QP;     // [row][QP], [cell][QP], [number][KT]
    const PfAttArgs & p = up.a;
    tlm_pdl_wait();
    const int G = p.n_head / p.n_kv, QT = kPfAttRows / G;
    const int kvh = (int) blockIdx.y, tile = SP ? (int) blockIdx.x : (int) (gridDim.x - 1 - blockIdx.x), c0 = tile * QT;     // (dense: the longest spans first)
    const int tid = (int) threadIdx.x, warp = tid / TLM_WS;
    const int clast = (c0 + QT < p.N ? c0 + QT : p.N) - 1;
    const int64_t hb = kv_row_bytes(KV, HD);
    const int * uni = SP ? up.uni + (size_t) tile * up.uni_stride : nullptr;
    const int4 * ent = SP ? (const int4 *) (uni + 4) : nullptr;
    const int nkeys = SP ? 0 : pf_att_end(p, clast), first = SP ? 0 : pf_att_first(p, c0);
    const int nst = SP ? uni[0] / 4 : nkeys > first ? (nkeys - first + KT - 1) / KT : 0;
    const unsigned span = pf_att_span(p);
    // Q as f16
    for (int i = tid; i < kPfAttRows * HD; i += kAstThreads) {
        const int row = i / HD, d = i % HD, t = c0 + row / G;
        sq[row * QP + d] = t < p.N && row < QT * G ? f2h_bits(p.q[(size_t) t * p.q_stride + (size_t) (kvh * G + row % G) * HD + d]) : (uint16_t) 0;
    }
    // a thread carries 8 cells of 8 numbers a stage: half of them keys, half values
    const int part = tid / 32, pc = tid % 32, k0 = 8 * (part & 1);
    const bool vals = part >= 2, carries = pc < PC;
    auto cell_of = [&](const int4 & e, int s, int k) {          // stage s's cell k
        if (SP) { const int at = (ast_ent(e, k) >> 8) * 4 + (k & 3); return at < up.cells ? at : up.cells - 1; }
        const int at = first + s * KT + k; return at < nkeys ? at : nkeys - 1;
    };
    int4 load[8];
    auto get = [&](const int4 & e, int s) {
        if (!carries) return;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int64_t at = cell_of(e, s, k0 + k);
            const uint8_t * r = (vals ? p.v_cache + at * p.v_cell : p.k_cache + at * p.k_cell) + kvh * hb;
            if constexpr (KV == KV_F16) load[k] = *(const int4 *) (r + 16 * pc);
            else {
                uint32_t w[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) w[j] = (uint32_t) f2h_bits(kv_get(KV, r, 8 * pc + 2 * j)) | (uint32_t) f2h_bits(kv_get(KV, r, 8 * pc + 2 * j + 1)) << 16;
                load[k] = int4{(int) w[0], (int) w[1], (int) w[2], (int) w[3]};
            }
        }
    };
    auto put = [&] {
        if (!carries) return;
        if (!vals) {
#pragma unroll
            for (int k = 0; k < 8; ++k) *(int4 *) (sk + (k0 + k) * QP + 8 * pc) = load[k];
        } else {                                                // (8 x 8 numbers turned over)
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                uint32_t lo[4], hi[4];
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const uint32_t a = (uint32_t) (j == 0 ? load[2 * k].x : j == 1 ? load[2 * k].y : j == 2 ? load[2 * k].z : load[2 * k].w);
                    const uint32_t b = (uint32_t) (j == 0 ? load[2 * k + 1].x : j == 1 ? load[2 * k + 1].y : j == 2 ? load[2 * k + 1].z : load[2 * k + 1].w);
                    lo[k] = (a & 0xffffu) | b << 16; hi[k] = a >> 16 | (b & 0xffff0000u);
                }
                *(int4 *) (sv + (8 * pc + 2 * j) * KT + k0) = int4{(int) lo[0], (int) lo[1], (int) lo[2], (int) lo[3]};
                *(int4 *) (sv + (8 * pc + 2 * j + 1) * KT + k0) = int4{(int) hi[0], (int) hi[1], (int) hi[2], (int) hi[3]};
            }
        }
    };
    int4 e0 = {0, 0, 0, 0}, e1 = e0;
    if (nst > 0) { if (SP) e0 = ent[0]; get(e0, 0); }
    if (SP && nst > 1) e1 = ent[1];
    unsigned mine = 0;                                          // the tokens of this warp's rows
    for (int t = 16 * warp / G; t <= (16 * warp + 15) / G && t < QT; ++t) mine |= 1u << t;
    int tk[kAtR], tc[kAtR], hh[kAtR], pos[kAtR];
    bool ok[kAtR];
    float m[kAtR], l[kAtR];
#pragma unroll
    for (int r = 0; r < kAtR; ++r) {
        const int row = 16 * warp + at_row(r);
        tk[r] = row / G; tc[r] = c0 + row / G; hh[r] = kvh * G + row % G; ok[r] = tc[r] < p.N && row < QT * G;
        pos[r] = ok[r] ? p.pos[tc[r]] : -1;                     // (an empty row sees nothing)
        m[r] = -1e30f; l[r] = 0.0f;
    }
    int col[8];                                                 // where the lane's entries lie across a tile: the cell, or the number
#pragma unroll
    for (int i = 0; i < 8; ++i) col[i] = at_col(i);
    tlm_mmh_c o[NJ];
#pragma unroll
    for (int j = 0; j < NJ; ++j) tlm_mmh_zero(o[j]);
    if (!SP && p.carry && p.lo > 0) {
#pragma unroll
        for (int r = 0; r < kAtR; ++r) if (ok[r]) {
            const float * y = pf_att_carry(p, tc[r], hh[r], HD);
#pragma unroll
            for (int j = 0; j < NJ; ++j)
#pragma unroll
                for (int i = 0; i < 8; ++i) if (at_ri(i) == r) tlm_mmh_c_set(o[j], i, y[16 * j + col[i]]);
            m[r] = y[HD]; l[r] = y[HD + 1];
        }
    }
    for (int st = 0; st < nst; ++st) {
        put();
        __syncthreads();
        const int4 e = e0;
        if (st + 1 < nst) { get(e1, st + 1); e0 = e1; if (SP && st + 2 < nst) e1 = ent[st + 2]; }           // on their way while this stage is multiplied
        if (!SP || ((unsigned) (e.x | e.y | e.z | e.w) & mine)) {
            tlm_mmh_c s;
            tlm_mmh_zero(s);
#pragma unroll
            for (int j = 0; j < NJ; ++j) {
                at_q q; at_o k;
                at_load_q(q, sq + 16 * warp * QP + 16 * j, QP);
                at_load_o(k, sk + 16 * j, QP);
                at_mul(s, q, k);
            }
            float x[8], mx[kAtR], a[kAtR], sum[kAtR];
#pragma unroll
            for (int r = 0; r < kAtR; ++r) { mx[r] = m[r]; sum[r] = 0.0f; }
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int r = at_ri(i), k = col[i];
                bool see;
                if (SP) { const int b = ast_ent(e, k); see = (b >> tk[r] & 1) != 0 && (b >> 8) * 4 + (k & 3) <= pos[r]; }
                else see = ok[r] && first + st * KT + k < nkeys && (unsigned) (pos[r] - first - st * KT - k) < span;
                x[i] = see ? tlm_mmh_c_get(s, i) * p.scale : -INFINITY;
                mx[r] = k_fmax(mx[r], x[i]);
            }
#pragma unroll
            for (int r = 0; r < kAtR; ++r) { mx[r] = at_max(mx[r]); a[r] = k_exp(m[r] - mx[r]); m[r] = mx[r]; }     // (finite: m is)
            uint16_t h[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) { const int r = at_ri(i); h[i] = f2h_bits(k_exp(x[i] - mx[r])); sum[r] += h2f_d(h[i]); }
#pragma unroll
            for (int r = 0; r < kAtR; ++r) l[r] = l[r] * a[r] + at_sum(sum[r]);
            at_q w;
            at_weights(w, h);
#pragma unroll
            for (int j = 0; j < NJ; ++j) {
#pragma unroll
                for (int i = 0; i < 8; ++i) tlm_mmh_c_set(o[j], i, tlm_mmh_c_get(o[j], i) * a[at_ri(i)]);
                at_o v;
                at_load_o(v, sv + 16 * j * KT, KT);
                at_mul(o[j], w, v);
            }
        }
        __syncthreads();                                        // (everyone is done with this stage)
    }
    if (!SP && p.more) {
#pragma unroll
        for (int r = 0; r < kAtR; ++r) if (ok[r]) {
            float * y = pf_att_carry(p, tc[r], hh[r], HD);
#pragma unroll
            for (int j = 0; j < NJ; ++j)
#pragma unroll
                for (int i = 0; i < 8; ++i) if (at_ri(i) == r) y[16 * j + col[i]] = tlm_mmh_c_get(o[j], i);
            if (at_first()) { y[HD] = m[r]; y[HD + 1] = l[r]; }
        }
        tlm_pdl_trigger();
        return;
    }
    // out: / the sum, x sigmoid(gate); a block of 32 numbers is two tiles. wdot.cuh a8_quant's rounding
#pragma unroll
    for (int r = 0; r < kAtR; ++r) {
        const float inv = l[r] > 0.0f ? 1.0f / l[r] : 0.0f;
        const size_t d0 = (size_t) hh[r] * HD, t = (size_t) (ok[r] ? tc[r] : clast);
        const float * gt = p.qg ? p.qg + t * p.qg_stride + 2 * d0 + HD : nullptr;
#pragma unroll
        for (int b = 0; b < HD / 32; ++b) {
            float v[2][8], amax = 0.0f;
#pragma unroll
            for (int j = 0; j < 2; ++j)
#pragma unroll
                for (int i = 0; i < 8; ++i) if (at_ri(i) == r) {
                    const int d = 32 * b + 16 * j + col[i];
                    float y = tlm_mmh_c_get(o[2 * b + j], i) * inv;
                    if (gt) y *= k_sigm(gt[d]);
                    v[j][i] = y;
                    amax = k_fmax(amax, fabsf(y));
                    if (p.o && ok[r]) p.o[t * p.o_stride + d0 + d] = y;
                }
            amax = at_max(amax);
            const float dl = amax / 127.0f;
            A8g * out = p.oq + t * p.oq_stride + d0 / 32 + b;
            int n[2] = {0, 0};
#pragma unroll
            for (int j = 0; j < 2; ++j)
#pragma unroll
                for (int i = 0; i < 8; ++i) if (at_ri(i) == r) {
                    const int qq = amax == 0.0f ? 0 : (int) roundf(v[j][i] / dl);
                    if (ok[r]) out->q[16 * j + col[i]] = (int8_t) qq;
                    n[j] += qq;
                }
            const int s0 = at_sum(n[0]), s1 = at_sum(n[1]);
            if (at_first() && ok[r]) { out->d = dl; out->s0 = dl * (float) s0; out->s1 = dl * (float) s1; out->pad = 0.0f; }
        }
    }
    tlm_pdl_trigger();
#endif
}

// 4 heads of 128. Grid (stripes over the blocks, ceil(N / 16)); 128 threads: 16 queries x 4 heads are 64 rows, 16 a warp. Dynamic shared memory pf_qsa_score_st_smem()
__global__ void TLM_LB1(128) k_pf_qsa_score_st(const PfQsaArgs p) {
#if defined(TLM_AST_BODY)
    constexpr int NJ = 8, KP = 128 + 8;
    TLM_DYN_SMEM(uint16_t, sk);
    TLM_SHARED __align__(16) uint16_t sq[2][64][KP];            // [the f16 part, the rest]
    tlm_pdl_wait();
    const int q0 = 16 * (int) blockIdx.y, ql = (q0 + 16 < p.N ? q0 + 16 : p.N) - 1, nbmax = (p.pos[ql] + 1) / p.R;
    const int tid = (int) threadIdx.x, warp = tid / TLM_WS;
    const int all = (nbmax + kQstB - 1) / kQstB, s0 = all * (int) blockIdx.x / (int) gridDim.x, s1 = all * ((int) blockIdx.x + 1) / (int) gridDim.x;
    if (nbmax <= p.top || s0 >= s1) return;
    for (int i = tid; i < 64 * 128; i += 128) {
        const int row = i / 128, d = i % 128, t = q0 + row / 4;
        const float x = p.iq[(size_t) (t < p.N ? t : ql) * p.iq_stride + (row % 4) * 128 + d];
        const uint16_t h = f2h_bits(x);
        sq[0][row][d] = h; sq[1][row][d] = f2h_bits(x - h2f_d(h));
    }
    const int k0 = 4 * (tid / 16), pc = tid % 16;               // a thread: 4 blocks' piece of 8 numbers
    auto get = [&](int s, int k) {
        const int b = s * kQstB + k0 + k, blk = b < nbmax ? b : nbmax - 1;
        return *(const int4 *) (p.kc + ((size_t) blk * p.R + p.R - 1) * 128 + 8 * pc);
    };
    int qi[kAtR], nb[kAtR], col[8];
#pragma unroll
    for (int r = 0; r < kAtR; ++r) {
        qi[r] = q0 + (16 * warp + at_row(r)) / 4; nb[r] = qi[r] < p.N ? (p.pos[qi[r]] + 1) / p.R : 0;
        if (nb[r] <= p.top) nb[r] = 0;
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) col[i] = at_col(i);
    const float inv = k_rsqrt(128.0f);
    int4 l0 = get(s0, 0), l1 = get(s0, 1), l2 = get(s0, 2), l3 = get(s0, 3);
    for (int st = s0; st < s1; ++st) {
        uint16_t * const to = sk + k0 * KP + 8 * pc;
        *(int4 *) to = l0; *(int4 *) (to + KP) = l1; *(int4 *) (to + 2 * KP) = l2; *(int4 *) (to + 3 * KP) = l3;
        __syncthreads();
        if (st + 1 < s1) { l0 = get(st + 1, 0); l1 = get(st + 1, 1); l2 = get(st + 1, 2); l3 = get(st + 1, 3); }
#pragma unroll
        for (int n = 0; n < kQstB / 16; ++n) {
            tlm_mmh_c s;
            tlm_mmh_zero(s);
#pragma unroll
            for (int h = 1; h >= 0; --h)                        // (the small part first)
#pragma unroll
                for (int j = 0; j < NJ; ++j) {
                    at_q q; at_o k;
                    at_load_q(q, &sq[h][16 * warp][16 * j], KP);
                    at_load_o(k, sk + 16 * n * KP + 16 * j, KP);
                    at_mul(s, q, k);
                }
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float x = at_4rows(k_fmax(tlm_mmh_c_get(s, i), 0.0f));                // the 4 heads are 4 rows next to each other
                const int r = at_ri(i), b = st * kQstB + 16 * n + col[i];
                if ((at_row(r) & 3) == 0 && b < nb[r]) p.score[(size_t) qi[r] * p.score_stride + b] = x * inv;
            }
        }
        __syncthreads();
    }
    tlm_pdl_trigger();
#endif
}

} // namespace tlm
