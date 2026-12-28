// tierlm engine, kernel library: multi-head latent attention (DeepSeek V2 / V3, Kimi K2, Moonlight, GLM-4.7-Flash).
//
// A token leaves ONE row in the context memory for all of its heads: [c (512 numbers, RMS-normed) | k_rot (64, rotated)]. A head's keys are
// K_b c and its values V_b c, both plain matrices, so nothing is ever unpacked per cell:
//   score(h, cell) = (K_b' q_nope) . c + q_rot . k_rot        the query is turned once, not every key
//   out(h)         = V_b (sum over cells of weight x c)       the sum is taken in the packed space, then unpacked once
// Every head reads the same rows, and a row's first 512 numbers are its keys and its values both, so each is read once for both.
//
//   k_mla_prep    q's first half normed -> 8-bit blocks (the input of q's second product); the token's row into the context memory
//   k_mla_heads   y[c][h] = W[h] x[c][h] for every head, floats (K_b, with the query's rotated part beside it, or V_b -> 8-bit blocks)
//   k_mla_attn    a reply's attention: 4 heads, one part of the span, one token a block. A warp takes every 8th cell and keeps its own
//                 running softmax and sums in registers, so a cell passes no barrier; the 8 warps are joined at the end
//   k_mla_comb    a head's parts joined
//   k_mla_attn_r  a prompt's: 64 rows a block on the f16 tensor cores (NVIDIA sm_80+), attn_r.cuh's method. 512 sums a row don't fit in one
//                 warp's registers, so two warps share 16 rows: each works out half of the scores' terms, they swap, each sums half the numbers
#pragma once
#include "attn_r.cuh"

namespace tlm {

constexpr int kMlaR = 512, kMlaRot = 64, kMlaHD = kMlaR + kMlaRot;    // the only sizes these models have
constexpr int kMlaG = 4;                                              // heads a block (k_mla_attn)

struct MlaPrepArgs {
    const float * qa; int qa_stride, ql; const float * qa_norm;       // [c][ql]; ql 0: q in one product, nothing to do
    A8g * qaq; int qaq_stride;
    const float * kv; int kv_stride; const float * kv_norm;           // [c][576]
    uint8_t * cache; int64_t cell; int kv_type;
    const int * pos; const float * ff;                                // ff: each pair's frequency divisor (YaRN), or null
    float base, fscale, eps;
    const int * n_dev; int N;                                         // n_dev null: N tokens
};
// numbers next to each other rotated together (2 i, 2 i + 1)
static __device__ __forceinline__ float mla_rot(const float * q, int t, float pos, float base, float fscale, const float * ff) {
    const int i = t >> 1;
    const float th = fscale * pos * k_pow(base, -2.0f * (float) i / (float) kMlaRot) / (ff ? ff[i] : 1.0f);
    const float cs = k_cos(th), sn = k_sin(th);
    return t & 1 ? q[t - 1] * sn + q[t] * cs : q[t] * cs - q[t + 1] * sn;
}
// Grid (2, tokens); 256 threads. Block (0, c): q; (1, c): the cache row
__global__ void __launch_bounds__(256) k_mla_prep(const MlaPrepArgs p) {
    TLM_SHARED float scratch[32];
    tlm_pdl_wait();
    const int n = p.n_dev ? win_n(p.n_dev) : p.N, c = (int) blockIdx.y, tid = (int) threadIdx.x;
    const bool kv = blockIdx.x == 1;
    if (c >= n || (!kv && p.ql <= 0)) return;
    const float * x = kv ? p.kv + (size_t) c * p.kv_stride : p.qa + (size_t) c * p.qa_stride, * w = kv ? p.kv_norm : p.qa_norm;
    const int len = kv ? kMlaR : p.ql, all = kv ? kMlaHD : p.ql;
    float ss = 0.0f;
    for (int i = tid; i < len; i += 256) ss = tlm_fma(x[i], x[i], ss);
    const float f = k_rsqrt(block_sum(ss, scratch) / (float) len + p.eps);
    const float pos = (float) p.pos[c];
    uint8_t * row = kv ? p.cache + (int64_t) p.pos[c] * p.cell : nullptr;
    for (int i = tid; i < all; i += 256) {                            // (whole warps: every width is a multiple of 32)
        const float v = i < len ? x[i] * f * w[i] : mla_rot(x + len, i - len, pos, p.base, p.fscale, p.ff);
        if (kv) kv_put32(p.kv_type, row, i & ~31, v);
        else a8_put(p.qaq + (size_t) c * p.qaq_stride + i / 32, v);
    }
    tlm_pdl_trigger();
}

struct MlaHeadsArgs {
    const uint8_t * w; int K, M;                                      // [head][M rows][K], K up to 512 and a multiple of 32, M of 64
    const float * x; int64_t x_stride; int x_head;                    // token c's, head h's input at x + c x_stride + h x_head
    float * y; int64_t y_stride; int y_head;                          // floats, or
    A8g * oq; int64_t oq_stride;                                      // (y null) 8-bit blocks, head h's M numbers at h M / 32
    int rot; const int * pos; const float * ff; float base, fscale;   // rot: the input's last 64 numbers (at K) rotated, to y at M (one more block row)
    const int * n_dev; int N;
};
// Grid (heads, M / 64 + rot, ceil(tokens / 16)); 256 threads. A warp has 8 rows, two at a time
template <int T>
__global__ void __launch_bounds__(256) k_mla_heads(const MlaHeadsArgs p) {
    TLM_SHARED float xs[kWinMax][512];
    TLM_SHARED float ys[kWinMax][64];
    tlm_pdl_wait();
    const int c0 = (int) blockIdx.z * kWinMax, left = (p.n_dev ? win_n(p.n_dev) : p.N) - c0, n = left < kWinMax ? left : kWinMax;
    const int h = (int) blockIdx.x, r0 = (int) blockIdx.y * 64, tid = (int) threadIdx.x, lane = tlm_lane(), warp = tid / TLM_WS;
    if (n <= 0) return;
    const float * x = p.x + (size_t) c0 * p.x_stride + (size_t) h * p.x_head;
    if (r0 >= p.M) {
        for (int i = tid; i < n * kMlaRot; i += 256) {
            const int c = i / kMlaRot, t = i % kMlaRot;
            p.y[(size_t) (c0 + c) * p.y_stride + (size_t) h * p.y_head + p.M + t] =
                mla_rot(x + (size_t) c * p.x_stride + p.K, t, (float) p.pos[c0 + c], p.base, p.fscale, p.ff);
        }
        tlm_pdl_trigger();
        return;
    }
    for (int i = tid; i < n * p.K; i += 256) xs[i / p.K][i % p.K] = x[(size_t) (i / p.K) * p.x_stride + i % p.K];
    __syncthreads();
    const int per = p.K / 32;
    const int64_t rb = (int64_t) p.K * (T == T_F32 ? 4 : 2);
    const uint8_t * w = p.w + ((int64_t) h * p.M + r0 + 8 * warp) * rb;
    for (int i = 0; i < 8; i += 2) {
        float a[2][16];
#pragma unroll
        for (int r = 0; r < 2; ++r)
#pragma unroll
            for (int j = 0; j < 16; ++j) a[r][j] = j < per ? wf<T>(w + (i + r) * rb, 32 * j + lane) : 0.0f;
        for (int c = 0; c < n; ++c) {
            float d0 = 0.0f, d1 = 0.0f;
#pragma unroll
            for (int j = 0; j < 16; ++j)
                if (j < per) { const float v = xs[c][32 * j + lane]; d0 = tlm_fma(a[0][j], v, d0); d1 = tlm_fma(a[1][j], v, d1); }
            d0 = tlm_warp_sum(d0); d1 = tlm_warp_sum(d1);
            if (lane == 0) { ys[c][8 * warp + i] = d0; ys[c][8 * warp + i + 1] = d1; }
        }
    }
    __syncthreads();
    if (p.y) {
        for (int i = tid; i < n * 64; i += 256) p.y[(size_t) (c0 + i / 64) * p.y_stride + (size_t) h * p.y_head + r0 + i % 64] = ys[i / 64][i % 64];
    } else {
        for (int k = warp; k < 2 * n; k += 8)
            a8_put(p.oq + (size_t) (c0 + k / 2) * p.oq_stride + ((size_t) h * p.M + r0) / 32 + (k & 1), ys[k / 2][32 * (k & 1) + lane]);
    }
    tlm_pdl_trigger();
}

struct MlaAttArgs {
    const float * q; int64_t q_stride;                                // [c][head][576]
    const uint8_t * cache; int64_t cell;
    float * part_o, * part_m, * part_l;                               // [c][head][split][512], [c][head][split] x 2
    float * o; int64_t o_stride;                                      // k_mla_comb's: [c][head][512]
    int n_head, split, min_chunk;
    float scale;
    const int * pos;
    const int * n_dev; int N;
};
// which number of a row lane l's j-th is: 16-bit ones two to a load, the packed types a block of 32 a round
template <int KV>
static __device__ __forceinline__ int mla_at(int lane, int j) { return KV == KV_F16 ? 64 * (j >> 1) + 2 * lane + (j & 1) : 32 * j + lane; }

// Grid (ceil(heads / 4), split, tokens); 256 threads
template <int KV>
__global__ void __launch_bounds__(256) k_mla_attn(const MlaAttArgs p) {
    constexpr int JK = kMlaHD / 32, JV = kMlaR / 32;
    TLM_SHARED float qs[kMlaG][kMlaHD], os[kMlaG][kMlaR];
    TLM_SHARED float mw[8][kMlaG], lw[8][kMlaG];
    tlm_pdl_wait();
    const int n = p.n_dev ? win_n(p.n_dev) : p.N, c = (int) blockIdx.z, split = (int) blockIdx.y, h0 = (int) blockIdx.x * kMlaG;
    if (c >= n) return;
    const int tid = (int) threadIdx.x, lane = tlm_lane(), warp = tid / TLM_WS, G = p.n_head - h0 < kMlaG ? p.n_head - h0 : kMlaG;
    const int L = p.pos[c] + 1, S = p.split;
    int chunk = (L + S - 1) / S;
    if (chunk < p.min_chunk) chunk = p.min_chunk;
    const int a0 = split * chunk, a1 = L < a0 + chunk ? L : a0 + chunk;
    const float * q = p.q + (size_t) c * p.q_stride + (size_t) h0 * kMlaHD;
    for (int i = tid; i < G * kMlaHD; i += 256) qs[i / kMlaHD][i % kMlaHD] = q[i];
    __syncthreads();
    float acc[kMlaG][JV], m[kMlaG], l[kMlaG];
#pragma unroll
    for (int h = 0; h < kMlaG; ++h) {
        m[h] = -1e30f; l[h] = 0.0f;
#pragma unroll
        for (int j = 0; j < JV; ++j) acc[h][j] = 0.0f;
    }
    for (int cell = a0 + warp; cell < a1; cell += 8) {
        const uint8_t * row = p.cache + (int64_t) cell * p.cell;
        float k[JK];
        if constexpr (KV == KV_F16) {
#pragma unroll
            for (int j = 0; j < JK; j += 2) {
                const uint32_t u = *(const uint32_t *) (row + 2 * mla_at<KV>(lane, j));
                k[j] = h2f_d((uint16_t) u); k[j + 1] = h2f_d((uint16_t) (u >> 16));
            }
        } else {
#pragma unroll
            for (int j = 0; j < JK; ++j) k[j] = kv_get(KV, row, mla_at<KV>(lane, j));
        }
#pragma unroll
        for (int h = 0; h < kMlaG; ++h) {
            if (h >= G) continue;
            float d = 0.0f;
#pragma unroll
            for (int j = 0; j < JK; ++j) d = tlm_fma(k[j], qs[h][mla_at<KV>(lane, j)], d);
            d = tlm_warp_sum(d) * p.scale;
            if (d > m[h]) {                                           // (the same for the whole warp)
                const float a = k_exp(m[h] - d);
                m[h] = d; l[h] *= a;
#pragma unroll
                for (int j = 0; j < JV; ++j) acc[h][j] *= a;
            }
            const float e = k_exp(d - m[h]);
            l[h] += e;
#pragma unroll
            for (int j = 0; j < JV; ++j) acc[h][j] = tlm_fma(e, k[j], acc[h][j]);
        }
    }
    // the warps joined, in order
#pragma unroll
    for (int h = 0; h < kMlaG; ++h) if (lane == 0) { mw[warp][h] = m[h]; lw[warp][h] = l[h]; }
    __syncthreads();
    float M[kMlaG], f[kMlaG], sum[kMlaG];
#pragma unroll
    for (int h = 0; h < kMlaG; ++h) {
        M[h] = -1e30f; sum[h] = 0.0f;
        for (int w = 0; w < 8; ++w) M[h] = k_fmax(M[h], mw[w][h]);
        for (int w = 0; w < 8; ++w) sum[h] += lw[w][h] * k_exp(mw[w][h] - M[h]);
        f[h] = k_exp(m[h] - M[h]);
    }
    for (int w = 0; w < 8; ++w) {
        if (w == warp)
#pragma unroll
            for (int h = 0; h < kMlaG; ++h)
#pragma unroll
                for (int j = 0; j < JV; ++j) { float & o = os[h][mla_at<KV>(lane, j)]; o = (w ? o : 0.0f) + acc[h][j] * f[h]; }
        __syncthreads();
    }
    for (int i = tid; i < G * kMlaR; i += 256) {
        const int h = i / kMlaR;
        p.part_o[(((size_t) c * p.n_head + h0 + h) * S + split) * kMlaR + i % kMlaR] = os[h][i % kMlaR];
    }
#pragma unroll
    for (int h = 0; h < kMlaG; ++h)
        if (tid == h && h < G) { const size_t at = ((size_t) c * p.n_head + h0 + h) * S + split; p.part_m[at] = M[h]; p.part_l[at] = sum[h]; }
    tlm_pdl_trigger();
}
// Grid (heads, tokens); 256 threads
__global__ void __launch_bounds__(256) k_mla_comb(const MlaAttArgs p) {
    tlm_pdl_wait();
    const int n = p.n_dev ? win_n(p.n_dev) : p.N, h = (int) blockIdx.x, c = (int) blockIdx.y, S = p.split;
    if (c >= n) return;
    const size_t at = ((size_t) c * p.n_head + h) * S;
    float M = -1e30f;
    for (int s = 0; s < S; ++s) M = k_fmax(M, p.part_m[at + s]);
    for (int d = (int) threadIdx.x; d < kMlaR; d += 256) {
        float num = 0.0f, den = 0.0f;
        for (int s = 0; s < S; ++s) {
            const float l = p.part_l[at + s];
            if (l <= 0.0f) continue;                                  // (a part past the span)
            const float w = k_exp(p.part_m[at + s] - M);
            num = tlm_fma(w, p.part_o[(at + s) * kMlaR + d], num);
            den = tlm_fma(w, l, den);
        }
        p.o[(size_t) c * p.o_stride + (size_t) h * kMlaR + d] = den > 0.0f ? num / den : 0.0f;
    }
    tlm_pdl_trigger();
}

#if defined(TLM_HAS_ATTN_R)
#define TLM_HAS_MLA_R 1
constexpr int kMlaRowBytes = 2 * kMlaHD + 16;
static inline size_t mla_r_smem() { return (size_t) 2 * kAttRT * kMlaRowBytes + (size_t) 8 * 16 * 32 * sizeof(float); }
static inline int mla_r_tokens(int n_head) { return kPfAttRows / (n_head < kPfAttRows ? n_head : kPfAttRows); }     // tokens a block

// Causal attention of N tokens (p.pos ascending) over cells 0..pos[c], to p.o. Grid (ceil(N / mla_r_tokens), ceil(heads / 64)); 256 threads;
// dynamic shared memory mla_r_smem(). Any context memory; its numbers are rounded to f16 here, as Q and the weights are
template <int KV>
__global__ void TLM_LB1(256) k_mla_attn_r(const MlaAttArgs p) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    constexpr int KT = kAttRT, PITCH = kMlaRowBytes, NB = KT / 8, NU = kMlaHD / 64, NJ = kMlaR / 16;     // NU: units of 32 terms, NJ: of 8 sums, a warp
    TLM_DYN_SMEM(uint8_t, sm);                                        // [stage][cell][PITCH], then the scores' halves
    float * const ex = (float *) (sm + (size_t) 2 * KT * PITCH);
    const int gh = p.n_head < kPfAttRows ? p.n_head : kPfAttRows, QT = kPfAttRows / gh, c0 = (int) (gridDim.x - 1 - blockIdx.x) * QT;
    const int tid = (int) threadIdx.x, lane = tlm_lane(), warp = tid / 32, g = lane >> 2, c = lane & 3, half = warp & 1;
    const int clast = (c0 + QT < p.N ? c0 + QT : p.N) - 1, nkeys = p.pos[clast] + 1, nst = (nkeys + KT - 1) / KT;
    auto issue = [&](int s) {
        uint8_t * b = sm + (size_t) (s & 1) * KT * PITCH;
        if constexpr (KV == KV_F16) {
            for (int i = tid; i < KT * (kMlaHD / 8); i += 256) {
                const int k = i / (kMlaHD / 8), pc = i % (kMlaHD / 8), cell = s * KT + k < nkeys ? s * KT + k : nkeys - 1;
                tlm_cp_async16(b + k * PITCH + 16 * pc, p.cache + (int64_t) cell * p.cell + 16 * pc);
            }
        } else {
            for (int i = tid; i < KT * kMlaHD; i += 256) {
                const int k = i / kMlaHD, d = i % kMlaHD, cell = s * KT + k < nkeys ? s * KT + k : nkeys - 1;
                *(uint16_t *) (b + k * PITCH + 2 * d) = (uint16_t) f2h_bits(kv_get(KV, p.cache + (int64_t) cell * p.cell, d));
            }
        }
    };
    tlm_pdl_wait();
    issue(0);
    tlm_cp_async_commit();
    if (nst > 1) issue(1);
    tlm_cp_async_commit();
    int tc[2], hh[2], pos[2];
    bool ok[2];
    uint32_t q[NU][2][4];                                             // the lane's 8 numbers of every 32 of its warp's half of the terms
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        const int row = 16 * (warp >> 1) + g + 8 * r;
        tc[r] = c0 + row / gh; hh[r] = (int) blockIdx.y * kPfAttRows + row % gh; ok[r] = tc[r] < p.N && row < QT * gh && hh[r] < p.n_head;
        pos[r] = p.pos[ok[r] ? tc[r] : clast];
        const float * qr = p.q + (size_t) (ok[r] ? tc[r] : clast) * p.q_stride + (size_t) (ok[r] ? hh[r] : 0) * kMlaHD + half * (kMlaHD / 2) + 8 * c;
#pragma unroll
        for (int u = 0; u < NU; ++u)
#pragma unroll
            for (int w = 0; w < 4; ++w) q[u][w >> 1][2 * (w & 1) + r] = ar_pack(qr[32 * u + 2 * w], qr[32 * u + 2 * w + 1]);
    }
    float o[NJ][4], m[2] = {-1e30f, -1e30f}, l[2] = {0.0f, 0.0f};
#pragma unroll
    for (int j = 0; j < NJ; ++j) o[j][0] = o[j][1] = o[j][2] = o[j][3] = 0.0f;
    for (int st = 0; st < nst; ++st) {
        tlm_cp_async_wait<1>();
        __syncthreads();
        const uint8_t * kb = sm + (size_t) (st & 1) * KT * PITCH;
        float s[NB][4];
#pragma unroll
        for (int n = 0; n < NB; ++n) s[n][0] = s[n][1] = s[n][2] = s[n][3] = 0.0f;
#pragma unroll
        for (int u = 0; u < NU; ++u)
#pragma unroll
            for (int n = 0; n < NB; ++n) {
                const int4 k = *(const int4 *) (kb + (8 * n + g) * PITCH + half * kMlaHD + 64 * u + 16 * c);
                ar_mma(s[n], q[u][0], (uint32_t) k.x, (uint32_t) k.y);
                ar_mma(s[n], q[u][1], (uint32_t) k.z, (uint32_t) k.w);
            }
#pragma unroll
        for (int n = 0; n < NB; ++n) *(float4 *) (ex + ((size_t) warp * NB + n) * 128 + 4 * lane) = make_float4(s[n][0], s[n][1], s[n][2], s[n][3]);
        __syncthreads();
#pragma unroll
        for (int n = 0; n < NB; ++n) {
            const float4 v = *(const float4 *) (ex + ((size_t) (warp ^ 1) * NB + n) * 128 + 4 * lane);
            s[n][0] += v.x; s[n][1] += v.y; s[n][2] += v.z; s[n][3] += v.w;      // (a sum of two: the same in either order, so both warps agree)
        }
        uint32_t pw[NB / 2][4];
        float a[2];
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            float mx = m[r];
#pragma unroll
            for (int n = 0; n < NB; ++n)
#pragma unroll
                for (int e = 0; e < 2; ++e) {
                    float & x = s[n][2 * r + e];
                    x = st * KT + 8 * n + 2 * c + e <= pos[r] ? x * p.scale : -INFINITY;
                    mx = k_fmax(mx, x);
                }
            mx = k_fmax(mx, tlm_shfl_xor(mx, 1, 4));
            mx = k_fmax(mx, tlm_shfl_xor(mx, 2, 4));
            float sum = 0.0f;
#pragma unroll
            for (int n = 0; n < NB; ++n) {
                const uint32_t w = ar_pack(k_exp(s[n][2 * r] - mx), k_exp(s[n][2 * r + 1] - mx));
                pw[n >> 1][2 * (n & 1) + r] = w;
                sum += ar_lo(w) + ar_hi(w);
            }
            sum += tlm_shfl_xor(sum, 1, 4);
            sum += tlm_shfl_xor(sum, 2, 4);
            a[r] = k_exp(m[r] - mx);
            l[r] = l[r] * a[r] + sum;
            m[r] = mx;
        }
#pragma unroll
        for (int j = 0; j < NJ; j += 2) {
#pragma unroll
            for (int e = 0; e < 2; ++e) { o[j + e][0] *= a[0]; o[j + e][1] *= a[0]; o[j + e][2] *= a[1]; o[j + e][3] *= a[1]; }
#pragma unroll
            for (int h = 0; h < NB / 2; ++h) {
                uint32_t v[4];
                ar_ldm4t(v, kb + (16 * h + (lane & 15)) * PITCH + half * kMlaR + 16 * (j + (lane >> 4)));
                ar_mma(o[j], pw[h], v[0], v[1]);
                ar_mma(o[j + 1], pw[h], v[2], v[3]);
            }
        }
        __syncthreads();
        if (st + 2 < nst) issue(st + 2);
        tlm_cp_async_commit();
    }
    tlm_cp_async_wait<0>();
#pragma unroll
    for (int r = 0; r < 2; ++r) if (ok[r]) {
        const float inv = l[r] > 0.0f ? 1.0f / l[r] : 0.0f;
        float * y = p.o + (size_t) tc[r] * p.o_stride + (size_t) hh[r] * kMlaR + half * (kMlaR / 2) + 2 * c;
#pragma unroll
        for (int j = 0; j < NJ; ++j) { y[8 * j] = o[j][2 * r] * inv; y[8 * j + 1] = o[j][2 * r + 1] * inv; }
    }
    tlm_pdl_trigger();
#endif
}
#endif // TLM_HAS_ATTN_R

} // namespace tlm
