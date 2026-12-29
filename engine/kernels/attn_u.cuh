// tierlm engine, kernel library: QSA's sparse attention for a whole piece of a prompt (past the budget: every token sees its `top` best finished
// blocks and its own unfinished one). The rule and the ties are attn.cuh's (k_qsa_score, k_qsa_select); what differs is how it is worked out.
//
//   k_pf_qsa_score   every query against every finished block's key on the f16 tensor cores. The keys are f16 as they lie; a query is split into two
//                    f16 numbers (its f16, and what that left out), so the scores, and with them the choice, stay as near a reply's as f32 sums get
//   k_pf_qsa_select  k_qsa_select's choice, a block a token, any number of tokens
//   k_pf_qsa_union   QT neighbouring tokens' lists joined: each block once, with a bit a token that chose it. Sorted by which warps of k_attn_u want
//                    it, so that a warp has nothing at all to do in most of the stages the others need
//   k_attn_u         attn_r.cuh's attention over a joined list, 4 blocks (16 cells) a stage: keys and values are loaded once for QT tokens, a cell a
//                    token didn't choose is worth nothing to it, a warp none of whose tokens want a stage skips it
//
// A union's entry: block << 8 | tokens' bits. A tile: [0] the number of entries (a multiple of 4; the last ones may have no bits), entries from [4].
#pragma once
#include "attn_r.cuh"

namespace tlm {

struct PfQsaArgs {
    const uint16_t * kc;                            // block keys at each block's last cell
    const float * iq; int64_t iq_stride;            // normed, rotated queries [heads][D] a token
    float * score; int64_t score_stride;            // [blocks] a token
    int * sel; int64_t sel_stride;                  // [top] a token, ascending
    int * info;                                     // [2] a token: sparse or not, the span's length
    const int * pos;                                // [N], ascending
    int N, heads, D, R, top;
    int G;                                          // query heads a KV head: 64 / G tokens a tile
    int * uni; int64_t uni_stride;
};
static inline int64_t pf_uni_stride(int G, int top) { return 4 + (int64_t) ((64 / G) * (top + 1) + 3) / 4 * 4; }
static inline size_t pf_uni_smem(int G, int top) { return (size_t) 2 * (64 / G) * (top + 1) * sizeof(int); }

// Grid N; 1024 threads.
__global__ void __launch_bounds__(1024) k_pf_qsa_select(const PfQsaArgs p) {
    tlm_pdl_wait();
    qsa_select_row(p.score + (size_t) blockIdx.x * p.score_stride, p.pos[blockIdx.x], p.R, p.top, p.sel + (size_t) blockIdx.x * p.sel_stride, p.info + 2 * (size_t) blockIdx.x);
    tlm_pdl_trigger();
}

// is v in the ascending list?
static __device__ __forceinline__ bool uni_has(const int * a, int n, int v) {
    int lo = 0;
    while (n > 0) { const int h = n >> 1; if (a[lo + h] < v) { lo += h + 1; n -= h + 1; } else n = h; }
    return a[lo] == v;                              // (every list has a place after its end, never a block's number)
}
// the warps of k_attn_u (16 rows each) that hold rows of token t
static __device__ __forceinline__ unsigned uni_warps(int t, int G) {
    unsigned m = 0;
    for (int w = t * G / 16; w <= (t * G + G - 1) / 16; ++w) m |= 1u << w;
    return m;
}

// Grid ceil(N / (64 / G)); 256 threads; dynamic shared memory pf_uni_smem.
__global__ void __launch_bounds__(256) k_pf_qsa_union(const PfQsaArgs p) {
    TLM_DYN_SMEM(int, sh);
    TLM_SHARED unsigned ws[32];
    TLM_SHARED int len[8];
    tlm_pdl_wait();
    const int QT = 64 / p.G, L1 = p.top + 1, tid = (int) threadIdx.x, nt = (int) blockDim.x, c0 = (int) blockIdx.x * QT;
    int * list = sh, * mark = sh + QT * L1;
    if (tid < QT) {
        const int c = c0 + tid;
        len[tid] = c < p.N ? (p.info[2 * c] ? p.top : (p.pos[c] + 1) / p.R) + ((p.pos[c] + 1) % p.R ? 1 : 0) : 0;
    }
    __syncthreads();
    for (int i = tid; i < QT * L1; i += nt) {
        const int t = i / L1, j = i % L1, c = c0 + t;
        int v = 0x7fffffff;
        if (j < len[t]) {
            const int nb = (p.pos[c] + 1) / p.R, whole = p.info[2 * c] ? p.top : nb;
            v = j >= whole ? nb : p.info[2 * c] ? p.sel[(size_t) c * p.sel_stride + j] : j;
        }
        list[i] = v;
    }
    __syncthreads();
    for (int i = tid; i < QT * L1; i += nt) {       // who has it: the first token that does writes it
        const int t = i / L1, v = list[i];
        unsigned bits = 0, warps = 0;
        if (i % L1 < len[t]) {
            bool first = true;
            for (int u = 0; u < t && first; ++u) first = !(len[u] > 0 && uni_has(list + u * L1, len[u] - 1, v));
            if (first) {
                bits = 1u << t; warps = uni_warps(t, p.G);
                for (int u = t + 1; u < QT; ++u) if (len[u] > 0 && uni_has(list + u * L1, len[u] - 1, v)) { bits |= 1u << u; warps |= uni_warps(u, p.G); }
            }
        }
        mark[i] = (int) (warps << 8 | bits);
    }
    __syncthreads();
    int * out = p.uni + (size_t) blockIdx.x * p.uni_stride;
    // (a thread takes a run of entries, not every 256th: within a class the blocks then come nearly in their own order, as they do in the next tile's,
    // which reads much the same cells a moment later)
    const int per = (QT * L1 + nt - 1) / nt, i0 = tid * per, i1 = i0 + per < QT * L1 ? i0 + per : QT * L1;
    unsigned at = 4;
    for (int o = 0; o < 15; ++o) {                  // all four warps first, then three, two, one
        const int cls = (int) (0x8421CA9653EDB7Full >> (4 * o) & 15);
        unsigned n = 0, tot;
        for (int i = i0; i < i1; ++i) n += (mark[i] >> 8) == cls;
        unsigned k = at + qsa_block_scan(n, ws, &tot) - n;
        for (int i = i0; i < i1; ++i) if ((mark[i] >> 8) == cls) out[k++] = list[i] << 8 | (mark[i] & 255);
        at += tot;
        __syncthreads();
    }
    if (tid == 0) {
        for (; at % 4; ++at) out[at] = 0;           // (block 0, nobody's)
        out[0] = (int) at - 4;
    }
    tlm_pdl_trigger();
}

struct UniAttArgs {
    PfAttArgs a;
    const int * uni; int64_t uni_stride;
    int cells;                                      // cells the context memory has (an unfinished block's last ones may lie past it)
};

#if defined(TLM_HAS_ATTN_R)
constexpr int kQsScB = 32, kQsScPitch = 2 * 128 + 16;           // blocks a stage of k_pf_qsa_score
static inline size_t pf_qsa_score_smem() { return (size_t) 2 * kQsScB * kQsScPitch; }

// 4 heads of 128. Grid (stripes over the blocks, ceil(N / 16)); 128 threads: 16 queries x 4 heads are 64 rows, 16 a warp.
__global__ void TLM_LB1(128) k_pf_qsa_score(const PfQsaArgs p) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    constexpr int NB = kQsScB / 8, NU = 4, PITCH = kQsScPitch;
    TLM_DYN_SMEM(uint8_t, sm);
    tlm_pdl_wait();
    const int q0 = 16 * (int) blockIdx.y, ql = (q0 + 16 < p.N ? q0 + 16 : p.N) - 1, nbmax = (p.pos[ql] + 1) / p.R;
    const int tid = (int) threadIdx.x, lane = tlm_lane(), warp = tid / 32, g = lane >> 2, c = lane & 3;
    const int all = (nbmax + kQsScB - 1) / kQsScB, s0 = all * (int) blockIdx.x / (int) gridDim.x, s1 = all * ((int) blockIdx.x + 1) / (int) gridDim.x;
    if (nbmax <= p.top || s0 >= s1) return;
    auto issue = [&](int s) {
        uint8_t * b = sm + (size_t) (s & 1) * kQsScB * PITCH;
        for (int i = tid; i < kQsScB * 16; i += 128) {
            const int k = i / 16, pc = i % 16, blk = s * kQsScB + k < nbmax ? s * kQsScB + k : nbmax - 1;
            tlm_cp_async16(b + k * PITCH + 16 * pc, (const uint8_t *) (p.kc + ((size_t) blk * p.R + p.R - 1) * 128) + 16 * pc);
        }
    };
    issue(s0);
    tlm_cp_async_commit();
    if (s0 + 1 < s1) issue(s0 + 1);
    tlm_cp_async_commit();
    int qi[2], nb[2];
    uint32_t q[2][NU][2][4];                                    // [the f16 part, the rest]
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        const int row = 16 * warp + g + 8 * r, w0 = q0 + row / 4;
        qi[r] = w0; nb[r] = w0 < p.N ? (p.pos[w0] + 1) / p.R : 0;
        if (nb[r] <= p.top) nb[r] = 0;
        const float * qr = p.iq + (size_t) (w0 < p.N ? w0 : ql) * p.iq_stride + (row % 4) * 128 + 8 * c;
#pragma unroll
        for (int u = 0; u < NU; ++u)
#pragma unroll
            for (int w = 0; w < 4; ++w) {
                const float x = qr[32 * u + 2 * w], y = qr[32 * u + 2 * w + 1];
                const uint32_t h = ar_pack(x, y);
                q[0][u][w >> 1][2 * (w & 1) + r] = h;
                q[1][u][w >> 1][2 * (w & 1) + r] = ar_pack(x - ar_lo(h), y - ar_hi(h));
            }
    }
    const float inv = k_rsqrt(128.0f);
    for (int st = s0; st < s1; ++st) {
        tlm_cp_async_wait<1>();
        __syncthreads();
        const uint8_t * kb = sm + (size_t) (st & 1) * kQsScB * PITCH;
        float s[NB][4];
#pragma unroll
        for (int n = 0; n < NB; ++n) s[n][0] = s[n][1] = s[n][2] = s[n][3] = 0.0f;
#pragma unroll
        for (int u = 0; u < NU; ++u)
#pragma unroll
            for (int n = 0; n < NB; ++n) {
                const int4 k = *(const int4 *) (kb + (8 * n + g) * PITCH + 64 * u + 16 * c);
#pragma unroll
                for (int h = 1; h >= 0; --h) {
                    ar_mma(s[n], q[h][u][0], (uint32_t) k.x, (uint32_t) k.y);
                    ar_mma(s[n], q[h][u][1], (uint32_t) k.z, (uint32_t) k.w);
                }
            }
#pragma unroll
        for (int n = 0; n < NB; ++n)
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float x = k_fmax(s[n][j], 0.0f);                // the 4 heads are 4 rows next to each other
                x += tlm_shfl_xor(x, 4, 16);
                x += tlm_shfl_xor(x, 8, 16);
                const int r = j >> 1, b = st * kQsScB + 8 * n + 2 * c + (j & 1);
                if ((g & 3) == 0 && b < nb[r]) p.score[(size_t) qi[r] * p.score_stride + b] = x * inv;
            }
        __syncthreads();
        if (st + 2 < s1) issue(st + 2);
        tlm_cp_async_commit();
    }
    tlm_cp_async_wait<0>();
    tlm_pdl_trigger();
#endif
}

constexpr int kAttUT = 16;                                      // cells a stage: 4 blocks of 4
static inline size_t attn_u_smem(int hd) { return (size_t) 2 * 2 * kAttUT * (2 * hd + 16); }

// X = 0: every weight by expf, the outputs rescaled every stage (as since Dec 27). Bits of X, each a cheaper way to the same sums (attn2_gpu.cu times them):
//   1  scores kept in powers of 2, so a weight is one instruction of the card (2^x, about 1e-6 off expf's e^x; the weights are rounded to f16 anyway)
//   2  the outputs' rescale left out in the stages where none of the warp's rows found a larger score (the factor is then exactly 1)
template <int X> static __device__ __forceinline__ float au_exp(float x) {
#if defined(__CUDA_ARCH__)
    if (X & 1) { float y; asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
#endif
    return k_exp(x);
}
// Blocks of 4 cells. Grid (ceil(N / (64 / G)), n_kv); 128 threads; dynamic shared memory attn_u_smem(HD). Rows, registers and output as k_attn_r.
template <int HD, int KV, int X = 0>
__global__ void __launch_bounds__(128, 2) k_attn_u(const UniAttArgs up) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    constexpr int KT = kAttUT, PITCH = 2 * HD + 16, NB = KT / 8, NJ = HD / 8, NU = HD / 32;
    static_assert(HD % 128 == 0 && HD <= 256, "HD: 128 or 256");
    TLM_DYN_SMEM(uint8_t, sm);                                  // [stage][K, V][cell][PITCH]
    const PfAttArgs & p = up.a;
    tlm_pdl_wait();
    const int G = p.n_head / p.n_kv, QT = kPfAttRows / G;
    const int kvh = (int) blockIdx.y, tile = (int) blockIdx.x, c0 = tile * QT;
    const int tid = (int) threadIdx.x, lane = tlm_lane(), warp = tid / 32, g = lane >> 2, c = lane & 3;
    const int clast = (c0 + QT < p.N ? c0 + QT : p.N) - 1;
    const int * uni = up.uni + (size_t) tile * up.uni_stride;
    const int nst = uni[0] / 4;
    const int4 * ent = (const int4 *) (uni + 4);
    const int64_t hb = kv_row_bytes(KV, HD);
    // the stage's 4 blocks: warp w copies cell w of each, a lane 16 bytes of every one
    auto issue = [&](int s, const int4 & e4) {
        uint8_t * b = sm + (size_t) (s & 1) * 2 * KT * PITCH;
        const int e[4] = {e4.x, e4.y, e4.z, e4.w};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int at = (e[j] >> 8) * 4 + warp, cell = at < up.cells ? at : up.cells - 1, k = 4 * j + warp;
            const uint8_t * kr = p.k_cache + (int64_t) cell * p.k_cell + kvh * hb, * vr = p.v_cache + (int64_t) cell * p.v_cell + kvh * hb;
            if constexpr (KV == KV_F16) {
                if (lane < HD / 8) {
                    tlm_cp_async16(b + k * PITCH + 16 * lane, kr + 16 * lane);
                    tlm_cp_async16(b + (KT + k) * PITCH + 16 * lane, vr + 16 * lane);
                }
            } else {
#pragma unroll
                for (int d = lane; d < HD; d += 32) {
                    *(uint16_t *) (b + k * PITCH + 2 * d) = (uint16_t) f2h_bits(kv_get(KV, kr, d));
                    *(uint16_t *) (b + (KT + k) * PITCH + 2 * d) = (uint16_t) f2h_bits(kv_get(KV, vr, d));
                }
            }
        }
    };
    int4 e0 = {0, 0, 0, 0}, e1 = e0, e2 = e0;
    if (nst > 0) { e0 = ent[0]; issue(0, e0); }
    tlm_cp_async_commit();
    if (nst > 1) { e1 = ent[1]; issue(1, e1); }
    tlm_cp_async_commit();
    if (nst > 2) e2 = ent[2];
    unsigned mine = 0;                                          // the tokens of this warp's rows
    for (int t = 16 * warp / G; t <= (16 * warp + 15) / G && t < QT; ++t) mine |= 1u << t;
    int tc[2], hh[2], pos[2], tk[2];
    bool ok[2];
    uint32_t q[NU][2][4];
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        const int row = 16 * warp + g + 8 * r;
        tk[r] = row / G; tc[r] = c0 + row / G; hh[r] = kvh * G + row % G; ok[r] = tc[r] < p.N && row < QT * G;
        pos[r] = ok[r] ? p.pos[tc[r]] : -1;                     // (an empty row sees nothing)
        const float * qr = p.q + (size_t) (ok[r] ? tc[r] : clast) * p.q_stride + (size_t) hh[r] * HD + 8 * c;
#pragma unroll
        for (int u = 0; u < NU; ++u)
#pragma unroll
            for (int w = 0; w < 4; ++w) q[u][w >> 1][2 * (w & 1) + r] = ar_pack(qr[32 * u + 2 * w], qr[32 * u + 2 * w + 1]);
    }
    float o[NJ][4], m[2] = {-1e30f, -1e30f}, l[2] = {0.0f, 0.0f};
#pragma unroll
    for (int j = 0; j < NJ; ++j) o[j][0] = o[j][1] = o[j][2] = o[j][3] = 0.0f;
    const float sc = X & 1 ? p.scale * 1.4426950408889634f : p.scale;
    for (int st = 0; st < nst; ++st) {
        tlm_cp_async_wait<1>();
        __syncthreads();
        if ((unsigned) (e0.x | e0.y | e0.z | e0.w) & mine) {
            const uint8_t * kb = sm + (size_t) (st & 1) * 2 * KT * PITCH, * vb = kb + KT * PITCH;
            float s[NB][4];
#pragma unroll
            for (int n = 0; n < NB; ++n) s[n][0] = s[n][1] = s[n][2] = s[n][3] = 0.0f;
#pragma unroll
            for (int u = 0; u < NU; ++u)
#pragma unroll
                for (int n = 0; n < NB; ++n) {
                    const int4 k = *(const int4 *) (kb + (8 * n + g) * PITCH + 64 * u + 16 * c);
                    ar_mma(s[n], q[u][0], (uint32_t) k.x, (uint32_t) k.y);
                    ar_mma(s[n], q[u][1], (uint32_t) k.z, (uint32_t) k.w);
                }
            // a lane's cells 2c, 2c + 1 of each 8 lie in one block: the first or the second of that 8's two
            const int en[NB] = {c < 2 ? e0.x : e0.y, c < 2 ? e0.z : e0.w};
            uint32_t pw[4];
            float a[2];
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                float mx = m[r];
#pragma unroll
                for (int n = 0; n < NB; ++n) {
                    const bool want = (en[n] >> tk[r] & 1) != 0;
#pragma unroll
                    for (int e = 0; e < 2; ++e) {
                        float & x = s[n][2 * r + e];
                        x = want && (en[n] >> 8) * 4 + 2 * (c & 1) + e <= pos[r] ? x * sc : -INFINITY;
                        mx = k_fmax(mx, x);
                    }
                }
                mx = k_fmax(mx, tlm_shfl_xor(mx, 1, 4));
                mx = k_fmax(mx, tlm_shfl_xor(mx, 2, 4));        // (finite: m is)
                float sum = 0.0f;
#pragma unroll
                for (int n = 0; n < NB; ++n) {
                    const uint32_t w = ar_pack(au_exp<X>(s[n][2 * r] - mx), au_exp<X>(s[n][2 * r + 1] - mx));
                    pw[2 * n + r] = w;
                    sum += ar_lo(w) + ar_hi(w);
                }
                sum += tlm_shfl_xor(sum, 1, 4);
                sum += tlm_shfl_xor(sum, 2, 4);
                a[r] = au_exp<X>(m[r] - mx);
                l[r] = l[r] * a[r] + sum;
                m[r] = mx;
            }
            bool rise = true;
#if defined(__CUDA_ARCH__)
            if (X & 2) rise = __any_sync(0xffffffffu, a[0] != 1.0f || a[1] != 1.0f) != 0;
#endif
            if (rise)
#pragma unroll
                for (int j = 0; j < NJ; ++j) { o[j][0] *= a[0]; o[j][1] *= a[0]; o[j][2] *= a[1]; o[j][3] *= a[1]; }
#pragma unroll
            for (int j = 0; j < NJ; j += 2) {
                uint32_t v[4];
                ar_ldm4t(v, vb + (lane & 15) * PITCH + 16 * (j + (lane >> 4)));
                ar_mma(o[j], pw, v[0], v[1]);
                ar_mma(o[j + 1], pw, v[2], v[3]);
            }
        }
        __syncthreads();
        e0 = e1;
        if (st + 2 < nst) { e1 = e2; issue(st + 2, e1); }
        tlm_cp_async_commit();
        if (st + 3 < nst) e2 = ent[st + 3];             // (read now, needed only a stage later)
    }
    tlm_cp_async_wait<0>();
    // out: / the sum, x sigmoid(gate); a block of 32 numbers is 8 of each of the quad's lanes (as k_attn_r)
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        const float inv = l[r] > 0.0f ? 1.0f / l[r] : 0.0f;
        const size_t d0 = (size_t) hh[r] * HD;
        const float * gt = p.qg ? p.qg + (size_t) (ok[r] ? tc[r] : clast) * p.qg_stride + 2 * d0 + HD : nullptr;
        for (int b = 0; b < HD / 32; ++b) {
            float v[4][2], amax = 0.0f;
#pragma unroll
            for (int j = 0; j < 4; ++j)
#pragma unroll
                for (int e = 0; e < 2; ++e) {
                    const int d = 32 * b + 8 * j + 2 * c + e;
                    float x = 0.0f;
#pragma unroll
                    for (int jj = 0; jj < HD / 32; ++jj) if (jj == b) x = o[4 * jj + j][2 * r + e];
                    x *= inv;
                    if (gt) x *= k_sigm(gt[d]);
                    v[j][e] = x;
                    amax = k_fmax(amax, fabsf(x));
                }
            amax = k_fmax(amax, tlm_shfl_xor(amax, 1, 4));
            amax = k_fmax(amax, tlm_shfl_xor(amax, 2, 4));
            const float dl = amax / 127.0f;
            A8g * out = p.oq + (size_t) (ok[r] ? tc[r] : clast) * p.oq_stride + d0 / 32 + b;
            int s0 = 0, s1 = 0;
#pragma unroll
            for (int j = 0; j < 4; ++j)
#pragma unroll
                for (int e = 0; e < 2; ++e) {
                    const int qq = amax == 0.0f ? 0 : (int) roundf(v[j][e] / dl);
                    if (ok[r]) out->q[8 * j + 2 * c + e] = (int8_t) qq;
                    if (j < 2) s0 += qq; else s1 += qq;
                }
            s0 += tlm_shfl_xor(s0, 1, 4); s0 += tlm_shfl_xor(s0, 2, 4);
            s1 += tlm_shfl_xor(s1, 1, 4); s1 += tlm_shfl_xor(s1, 2, 4);
            if (c == 0 && ok[r]) { out->d = dl; out->s0 = dl * (float) s0; out->s1 = dl * (float) s1; out->pad = 0.0f; }
        }
    }
    tlm_pdl_trigger();
#endif
}
#endif // NVIDIA

} // namespace tlm
