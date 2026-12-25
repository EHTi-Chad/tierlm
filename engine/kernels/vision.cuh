// tierlm engine, kernel library: reading a picture (a vision transformer over all of its patches at once).
//
//   k_vis_gemm   y[n][m] = sum_k W[m][k] x[n][k] + bias[m], W and x as f16, sums in f32 on the f16 tensor cores, then what the
//                step after it needs, in the same launch: as is (f16 or f32), added to the running sum, or through GELU
//   k_vis_norm   LayerNorm of a row, times its weight, plus its bias -> f16
//   k_vis_embed  the learned position table, resampled to the picture's grid (4 rows and weights a patch), added
//   k_vis_rope   2D rotary positions (rows on the first half of the angles, columns on the second) on q and k; k and v laid out in tiles
//   k_vis_attn   attention over the whole picture, no mask: 128 query rows of one head a block (AMD: 64), tiles of 64 (32) patches, online softmax in f32
//
// Every matrix is K-contiguous, K a multiple of 16; rows start on 16 bytes. Cards without f16 tensor cores (RX 5000, RX 6000) run the
// same kernels with the tile product written out (Vt* below).
#pragma once
#include "mma_rows.cuh"

namespace tlm {

#if defined(TLM_HAS_MMA_F16) && !defined(TLM_VIS_NO_TILES)
typedef tlm_mmh_a VtA; typedef tlm_mmh_b VtB; typedef tlm_mmh_c VtC;
constexpr int kVtN = TLM_MMH_C_N;
static __device__ __forceinline__ void vt_zero(VtC & c) { tlm_mmh_zero(c); }
static __device__ __forceinline__ void vt_a(VtA & a, const uint16_t * p, int ld) { tlm_mmh_load_a(a, p, ld); }
static __device__ __forceinline__ void vt_b(VtB & b, const uint16_t * p, int ld) { tlm_mmh_load_b(b, p, ld); }
static __device__ __forceinline__ void vt_mul(VtC & c, const VtA & a, const VtB & b) { tlm_mmh(c, a, b); }
static __device__ __forceinline__ void vt_at(int i, int & r, int & c) { tlm_mmh_c_at(i, r, c); }
static __device__ __forceinline__ float vt_get(const VtC & c, int i) { return tlm_mmh_c_get(c, i); }
static __device__ __forceinline__ void vt_set(VtC & c, int i, float v) { tlm_mmh_c_set(c, i, v); }
#else
struct VtA { const uint16_t * p; int ld; };
typedef VtA VtB;
struct VtC { float r[8]; };
constexpr int kVtN = 8;                             // a lane's 8 of the 16 x 16: row lane / 2, columns 8 (lane % 2) + i
static __device__ __forceinline__ void vt_at(int i, int & r, int & c) { r = tlm_lane() >> 1; c = 8 * (tlm_lane() & 1) + i; }
static __device__ __forceinline__ void vt_zero(VtC & c) { for (int i = 0; i < 8; ++i) c.r[i] = 0.0f; }
static __device__ __forceinline__ void vt_a(VtA & a, const uint16_t * p, int ld) { a.p = p; a.ld = ld; }
static __device__ __forceinline__ void vt_b(VtB & b, const uint16_t * p, int ld) { b.p = p; b.ld = ld; }
static __device__ __forceinline__ void vt_mul(VtC & c, const VtA & a, const VtB & b) {
    for (int k = 0; k < 16; ++k) {
        int r, cc;
        vt_at(0, r, cc);
        const float x = h2f_d(a.p[r * a.ld + k]);
        for (int i = 0; i < 8; ++i) c.r[i] = tlm_fma(x, h2f_d(b.p[(cc + i) * b.ld + k]), c.r[i]);
    }
}
static __device__ __forceinline__ float vt_get(const VtC & c, int i) { return c.r[i]; }
static __device__ __forceinline__ void vt_set(VtC & c, int i, float v) { c.r[i] = v; }
#endif

enum VisOut { VIS_F16 = 0, VIS_F32 = 1, VIS_ADD = 2, VIS_GELU_TANH = 3, VIS_GELU_ERF = 4, VIS_TIMES_SILU = 5 };   // VIS_ADD: into y as f32; VIS_TIMES_SILU: y (f16) times it
struct VisGemm {
    const uint16_t * w; const float * b;            // [M][K]; [M] or null
    const uint16_t * x; void * y;                   // [N][K]; [N][M]
    int M, K, N, out;
};

// Grid (ceil(N / 64), ceil(M / 64)); 128 threads: a warp 16 rows of W x 64 of x. K streams in units of 64, the next one copied while this one is multiplied.
__global__ void __launch_bounds__(128) k_vis_gemm(const VisGemm p) {
    constexpr int LD = 72;
    __align__(16) TLM_SHARED uint16_t w[2][64 * LD];
    __align__(16) TLM_SHARED uint16_t x[2][64 * LD];
    const int tid = (int) threadIdx.x, wid = tid / TLM_WS, n0 = 64 * (int) blockIdx.x, m0 = 64 * (int) blockIdx.y;
    auto fetch = [&](int buf, int k0) {
        for (int i = tid; i < 512; i += 128) {      // 16-byte pieces: row i / 8, piece i % 8
            const int r = i / 8, c = 8 * (i % 8);
            if (k0 + c >= p.K) continue;
            if (m0 + r < p.M) tlm_cp_async16(&w[buf][r * LD + c], p.w + (size_t) (m0 + r) * p.K + k0 + c);
            if (n0 + r < p.N) tlm_cp_async16(&x[buf][r * LD + c], p.x + (size_t) (n0 + r) * p.K + k0 + c);
        }
        tlm_cp_async_commit();
    };
    if (m0 + 64 > p.M || n0 + 64 > p.N) {           // rows that aren't there: zeros, once
        for (int i = tid; i < 64 * LD; i += 128) w[0][i] = w[1][i] = x[0][i] = x[1][i] = 0;
        __syncthreads();
    }
    fetch(0, 0);
    VtC c[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) vt_zero(c[j]);
    for (int k0 = 0, buf = 0; k0 < p.K; k0 += 64, buf ^= 1) {
        tlm_cp_async_wait<0>();
        __syncthreads();
        if (k0 + 64 < p.K) fetch(buf ^ 1, k0 + 64);
#pragma unroll
        for (int d = 0; d < 64; d += 16) {
            if (k0 + d >= p.K) break;
            VtA a;
            vt_a(a, w[buf] + 16 * wid * LD + d, LD);
#pragma unroll
            for (int j = 0; j < 4; ++j) { VtB b; vt_b(b, x[buf] + 16 * j * LD + d, LD); vt_mul(c[j], a, b); }
        }
        __syncthreads();
    }
#pragma unroll
    for (int j = 0; j < 4; ++j)
#pragma unroll
        for (int i = 0; i < kVtN; ++i) {
            int r, cc;
            vt_at(i, r, cc);
            const int m = m0 + 16 * wid + r, n = n0 + 16 * j + cc;
            if (m >= p.M || n >= p.N) continue;
            float v = vt_get(c[j], i) + (p.b ? p.b[m] : 0.0f);
            const size_t at = (size_t) n * p.M + m;
            if (p.out == VIS_ADD) { ((float *) p.y)[at] += v; continue; }
            if (p.out == VIS_F32) { ((float *) p.y)[at] = v; continue; }
            if (p.out == VIS_GELU_TANH) v = 0.5f * v * (1.0f + tanhf(0.7978845608028654f * (v + 0.044715f * v * v * v)));
            else if (p.out == VIS_GELU_ERF) v = 0.5f * v * (1.0f + erff(v * 0.70710678118654752f));
            else if (p.out == VIS_TIMES_SILU) v = h2f_d(((const uint16_t *) p.y)[at]) * v / (1.0f + expf(-v));
            ((uint16_t *) p.y)[at] = f2h_bits(v);
        }
}

// floats -> f16. Grid ceil(n / 256 / 64); 256 threads.
__global__ void __launch_bounds__(256) k_vis_half(const float * x, uint16_t * y, int64_t n) {
    for (int k = 0; k < 64; ++k) {
        const int64_t i = ((int64_t) blockIdx.x * 64 + k) * 256 + threadIdx.x;
        if (i < n) y[i] = f2h_bits(x[i]);
    }
}

// Grid N; 128 threads. back: also there, as floats (null: not; may be x)
__global__ void __launch_bounds__(128) k_vis_norm(const float * x, const float * w, const float * b, float eps, uint16_t * y, int E, float * back) {
    TLM_SHARED float part[4];
    const int t = (int) threadIdx.x, wid = t / TLM_WS;
    const float * r = x + (size_t) blockIdx.x * E;
    auto total = [&](float v) {
        v = tlm_warp_sum(v);
        if (tlm_lane() == 0) part[wid] = v;
        __syncthreads();
        const float s = part[0] + part[1] + part[2] + part[3];
        __syncthreads();
        return s;
    };
    float s = 0.0f;
    for (int i = t; i < E; i += 128) s += r[i];
    const float mean = total(s) / (float) E;
    s = 0.0f;
    for (int i = t; i < E; i += 128) { const float d = r[i] - mean; s += d * d; }
    const float inv = 1.0f / sqrtf(total(s) / (float) E + eps);
    for (int i = t; i < E; i += 128) {
        const float v = (r[i] - mean) * inv * w[i] + (b ? b[i] : 0.0f);
        y[(size_t) blockIdx.x * E + i] = f2h_bits(v);
        if (back) back[(size_t) blockIdx.x * E + i] = v;
    }
}

// x[n] += sum of 4 taps. idx, tap: [4][N]. Grid N; 128 threads.
__global__ void __launch_bounds__(128) k_vis_embed(float * x, const float * table, const int * idx, const float * tap, int N, int E) {
    const int n = (int) blockIdx.x;
    for (int i = (int) threadIdx.x; i < E; i += 128) {
        float v = x[(size_t) n * E + i];
#pragma unroll
        for (int k = 0; k < 4; ++k) v += table[(size_t) idx[(size_t) k * N + n] * E + i] * tap[(size_t) k * N + n];
        x[(size_t) n * E + i] = v;
    }
}

// TLM_VIS_SHARED: AMD's way through the attention below. (-DTLM_VIS_SHARED, -DTLM_VIS_NO_TILES: tries AMD's ways on an NVIDIA card.)
#if defined(TLM_HIP) && !defined(TLM_VIS_SHARED)
#define TLM_VIS_SHARED 1
#endif
// Attention's sizes: NW warps of 16 query rows a block, KT patches a tile of keys and values. (A block's shared memory has to stay under 64 KB: RTX 20, AMD.)
#if defined(TLM_VIS_SHARED)
constexpr int kVisNW = 4, kVisKT = 32;
#else
constexpr int kVisNW = 8, kVisKT = 64;
#endif
template <int HDP> struct __align__(16) VisSmem {
    uint16_t q[16 * kVisNW][HDP + 4];
    uint16_t k[2][kVisKT * HDP];                    // [patch][d]
    uint16_t v[2][HDP][kVisKT + 8];                 // [d][patch]
#if defined(TLM_VIS_SHARED)
    uint16_t p[kVisNW][16 * (kVisKT + 8)];          // each warp's probabilities [row][patch]
    float s[kVisNW][16][kVisKT + 1];
    float mrun[kVisNW][16], lrun[kVisNW][16], alph[kVisNW][16];
#endif
};
// Keys and values laid out for it: [H][tile] of KT x HDP keys (a patch together), then HDP x KT values (a number of all patches together). What a tile
// or a head doesn't fill is zero (cleared by the caller, never written).
static inline size_t vis_kv_halves(int N, int H, int hdp) { return (size_t) H * ((N + kVisKT - 1) / kVisKT) * 2 * kVisKT * hdp; }

// qkv [N][3][H][hd], f16; grid (N, 3: q, k, v); 128 threads. q is turned in place, k turned and v copied into kv. Pair j of a head: numbers j and j + hd / 2;
// its angle: (row, or past hd / 4 the column) x base^(-(j % (hd / 4)) / (hd / 4)). cols null (a text): row x base^(-j / (hd / 2)); rows null: not turned.
__global__ void __launch_bounds__(128) k_vis_rope(uint16_t * qkv, uint16_t * kv, const int * rows, const int * cols, int H, int hd, int hdp, float base) {
    const int n = (int) blockIdx.x, what = (int) blockIdx.y, half = hd / 2, quarter = hd / 4;
    uint16_t * r = qkv + ((size_t) n * 3 + what) * H * hd;
    const size_t tile = (size_t) 2 * kVisKT * hdp;
    const int nt = (int) gridDim.x, tiles = (nt + kVisKT - 1) / kVisKT, m = n % kVisKT;
    for (int i = (int) threadIdx.x; i < H * half; i += 128) {
        const int j = i % half, h = i / half;
        uint16_t * a = r + h * hd + j, * b = a + half;
        uint16_t * t = kv + ((size_t) h * tiles + n / kVisKT) * tile;
        if (what == 2) { t += kVisKT * hdp + m; t[(size_t) j * kVisKT] = *a; t[(size_t) (j + half) * kVisKT] = *b; continue; }
        const float th = !rows ? 0.0f : !cols ? (float) rows[n] * powf(base, -(float) j / (float) half)
                                              : (float) (j < quarter ? rows[n] : cols[n]) * powf(base, -(float) (j % quarter) / (float) quarter);
        const float c = cosf(th), s = sinf(th), u = h2f_d(*a), v = h2f_d(*b);
        if (what == 1) { a = t + m * hdp + j; b = a + half; }
        *a = f2h_bits(u * c - v * s);
        *b = f2h_bits(u * s + v * c);
    }
}

// qkv, kv as above, o [N][H][hd] f16. HDP: hd rounded up to 16. Grid (ceil(N / (16 NW)), H); 32 NW threads; dynamic shared memory sizeof(VisSmem<HDP>). The next tile is
// copied in while this one is worked on.
// NVIDIA: a lane's 8 sums of Q K^T (rows g and g + 8, columns 2t, 2t + 1, 8 + 2t, 9 + 2t) are the very places the P V product wants its 8 numbers of P from it, and
// the output's sums have the same rows: scores, softmax and P stay in registers. AMD's layouts differ: there they go through shared memory.
template <int HDP>
#if defined(TLM_VIS_SHARED)
__global__ void __launch_bounds__(32 * kVisNW)
#else
__global__ void __launch_bounds__(32 * kVisNW, 2)
#endif
k_vis_attn(const uint16_t * qkv, const uint16_t * kv, uint16_t * o, int N, int H, int hd, float scale) {
#if defined(TLM_DEVICE_PASS)
    constexpr int KT = kVisKT, TP = KT + 8, QP = HDP + 4, NT = 32 * kVisNW, NP = KT * HDP / 8;
    TLM_DYN_SMEM(VisSmem<HDP>, sm);
    const int tid = (int) threadIdx.x, lane = tlm_lane(), w = tid / TLM_WS, h = (int) blockIdx.y, r0 = 16 * kVisNW * (int) blockIdx.x;
    const int tiles = (N + KT - 1) / KT;
    kv += (size_t) h * tiles * 2 * KT * HDP;
    auto fetch = [&](int buf, int t) {
        const uint16_t * k = kv + (size_t) t * 2 * KT * HDP, * v = k + KT * HDP;
        for (int i = tid; i < NP; i += NT) {        // 16-byte pieces
            tlm_cp_async16(sm->k[buf] + 8 * i, k + 8 * i);
            tlm_cp_async16(&sm->v[buf][i / (KT / 8)][8 * (i % (KT / 8))], v + 8 * i);
        }
        tlm_cp_async_commit();
    };
    fetch(0, 0);
    for (int i = tid; i < 16 * kVisNW * QP; i += NT) {
        const int r = i / QP, d = i % QP;
        sm->q[r][d] = d < hd && r0 + r < N ? qkv[(size_t) (r0 + r) * 3 * H * hd + (size_t) h * hd + d] : (uint16_t) 0;
    }
#if defined(TLM_VIS_SHARED)
    if (lane < 16) { sm->mrun[w][lane] = -INFINITY; sm->lrun[w][lane] = 0.0f; }
#else
    float mrun[2] = {-INFINITY, -INFINITY}, lrun[2] = {0.0f, 0.0f};         // rows g, g + 8
#endif
    VtC acc[HDP / 16];
#pragma unroll
    for (int j = 0; j < HDP / 16; ++j) vt_zero(acc[j]);
    for (int t = 0; t < tiles; ++t) {
        const int buf = t & 1, nt = N - t * KT;     // (patches from here on: past them, no weight)
        tlm_cp_async_wait<0>();
        __syncthreads();
        if (t + 1 < tiles) fetch(buf ^ 1, t + 1);
        const uint16_t * ks = sm->k[buf], * vs = &sm->v[buf][0][0];
        VtA qa[HDP / 16];
#pragma unroll
        for (int d = 0; d < HDP / 16; ++d) vt_a(qa[d], &sm->q[16 * w][16 * d], QP);
#if !defined(TLM_VIS_SHARED)
        VtC s[KT / 16];
        float mx[2] = {mrun[0], mrun[1]};
#pragma unroll
        for (int q = 0; q < KT / 16; ++q) {
            vt_zero(s[q]);
#pragma unroll
            for (int d = 0; d < HDP / 16; ++d) { VtB b; vt_b(b, ks + 16 * q * HDP + 16 * d, HDP); vt_mul(s[q], qa[d], b); }
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int k = 16 * q + 8 * (i >> 2) + 2 * (lane & 3) + (i & 1), rr = (i >> 1) & 1;
                s[q].r[i] = k < nt ? s[q].r[i] * scale : -INFINITY;
                mx[rr] = k_fmax(mx[rr], s[q].r[i]);
            }
        }
        float al[2], sum[2] = {0.0f, 0.0f};
#pragma unroll
        for (int rr = 0; rr < 2; ++rr) {
            mx[rr] = k_fmax(mx[rr], tlm_shfl_xor(mx[rr], 1));
            mx[rr] = k_fmax(mx[rr], tlm_shfl_xor(mx[rr], 2));
            al[rr] = k_exp(mrun[rr] - mx[rr]);
            mrun[rr] = mx[rr];
        }
        VtA pa[KT / 16];
#pragma unroll
        for (int q = 0; q < KT / 16; ++q)
#pragma unroll
            for (int j = 0; j < 4; ++j) {           // (row g, row g + 8, then their columns 8 on)
                const int rr = j & 1;
                const uint16_t lo = f2h_bits(k_exp(s[q].r[2 * j] - mx[rr])), hi = f2h_bits(k_exp(s[q].r[2 * j + 1] - mx[rr]));
                sum[rr] += h2f_d(lo) + h2f_d(hi);
                pa[q].r[j] = (uint32_t) lo | (uint32_t) hi << 16;
            }
#pragma unroll
        for (int rr = 0; rr < 2; ++rr) {
            sum[rr] += tlm_shfl_xor(sum[rr], 1);
            sum[rr] += tlm_shfl_xor(sum[rr], 2);
            lrun[rr] = lrun[rr] * al[rr] + sum[rr];
        }
#pragma unroll
        for (int j = 0; j < HDP / 16; ++j) {
#pragma unroll
            for (int i = 0; i < 8; ++i) acc[j].r[i] *= al[(i >> 1) & 1];
#pragma unroll
            for (int q = 0; q < KT / 16; ++q) { VtB vb; vt_b(vb, vs + 16 * j * TP + 16 * q, TP); vt_mul(acc[j], pa[q], vb); }
        }
#else
#pragma unroll
        for (int kt = 0; kt < KT; kt += 16) {
            VtC s;
            vt_zero(s);
#pragma unroll
            for (int d = 0; d < HDP / 16; ++d) { VtB b; vt_b(b, ks + kt * HDP + 16 * d, HDP); vt_mul(s, qa[d], b); }
#pragma unroll
            for (int i = 0; i < kVtN; ++i) { int r, c; vt_at(i, r, c); sm->s[w][r][kt + c] = vt_get(s, i); }
        }
        tlm_warp_barrier();
        {                                           // 2 lanes a row
            const int r = lane >> 1, hf = lane & 1;
            float x[KT / 2], mx = -INFINITY;
#pragma unroll
            for (int j = 0; j < KT / 2; ++j) {
                const int k = KT / 2 * hf + j;
                x[j] = k < nt ? sm->s[w][r][k] * scale : -INFINITY;
                mx = k_fmax(mx, x[j]);
            }
            mx = k_fmax(mx, tlm_shfl_xor(mx, 1));
            const float mo = sm->mrun[w][r], mn = k_fmax(mo, mx);
            float sum = 0.0f;
#pragma unroll
            for (int j = 0; j < KT / 2; ++j) {
                const uint16_t e = f2h_bits(k_exp(x[j] - mn));
                sm->p[w][r * TP + KT / 2 * hf + j] = e;
                sum += h2f_d(e);
            }
            sum += tlm_shfl_xor(sum, 1);
            tlm_warp_barrier();
            if (hf == 0) { const float a = k_exp(mo - mn); sm->alph[w][r] = a; sm->mrun[w][r] = mn; sm->lrun[w][r] = sm->lrun[w][r] * a + sum; }
        }
        tlm_warp_barrier();
        VtA pa[KT / 16];
#pragma unroll
        for (int kt = 0; kt < KT / 16; ++kt) vt_a(pa[kt], &sm->p[w][16 * kt], TP);
#pragma unroll
        for (int j = 0; j < HDP / 16; ++j) {
#pragma unroll
            for (int i = 0; i < kVtN; ++i) { int r, c; vt_at(i, r, c); vt_set(acc[j], i, vt_get(acc[j], i) * sm->alph[w][r]); }
#pragma unroll
            for (int kt = 0; kt < KT / 16; ++kt) { VtB vb; vt_b(vb, vs + 16 * j * TP + 16 * kt, TP); vt_mul(acc[j], pa[kt], vb); }
        }
#endif
        __syncthreads();
    }
#pragma unroll
    for (int j = 0; j < HDP / 16; ++j)
#pragma unroll
        for (int i = 0; i < kVtN; ++i) {
            int r, c;
            vt_at(i, r, c);
#if defined(TLM_VIS_SHARED)
            const float l = sm->lrun[w][r];
#else
            const float l = lrun[(i >> 1) & 1];
#endif
            const int n = r0 + 16 * w + r, d = 16 * j + c;
            if (n < N && d < hd) o[((size_t) n * H + h) * hd + d] = f2h_bits(vt_get(acc[j], i) / l);
        }
#endif
}

} // namespace tlm
