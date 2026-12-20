// qwen4exp family: the decode step's kernels (compartment 4, N1), ported from the ggml fork's token engine
// (src/ggml-cuda/tlm-engine.cu at 16cc67d8) onto the engine's own primitives: engine/gpu.h (CUDA/HIP), engine/wdot.cuh
// (every GGUF block format as 16 int8 codes + scales, 8-bit activation blocks A8g) and engine/quant.h. No ggml.
//
// Every kernel takes a window of n token columns (1..16), n read from device memory (Step), so one recorded graph per
// width serves every step. Column c's arithmetic is the same whatever n is (fixed summation orders everywhere), so a
// token gets the same numbers in a plain step and inside a check.
//
// Conversation state (DeltaNet memories and convolution inputs, the n-gram convolution's inputs) is written only when
// the window is not undoable (Step::undo == 0). An undoable window (a check) leaves it as it was and keeps what it
// needs per token (the "journal": post-convolution q/k/v, beta/alpha, raw convolution inputs, n-gram inputs); the
// commit kernels then advance the state by the n_keep tokens kept. KV rows and indexer keys are written at their
// positions either way (rows past the kept ones are simply not used again).
//
// Kept from the token engine because they were measured faster (rebuild/kernels/WHY_IT_CIRCLED.md): the one-pass mixer
// read (hcmix2), the 32-rows-a-block expert gate/up, split-K mixer products summed in order by the reader, the
// convolution in the in-products' epilogue, the gated norm by each head's last block, PLE state in registers, PDL.
// Not repeated: router picks inside wide kernels, L2 prefetch of other layers, atomic split-K sums, norms fused into
// many-block consumers.
#pragma once
#include "../../gpu.h"
#if defined(TLM_HOST_EMU)
#include "tests/simt_emu.h"
#endif
#include "../../wdot.cuh"

#if defined(TLM_HOST_EMU)
#undef __shared__
#define __shared__ static
#define __launch_bounds__(n)
#define Q4_DYN(T, name) T * name = (T *) TLM_EMU_DYN_SMEM()
#else
#define Q4_DYN(T, name) extern __shared__ __align__(16) char q4_dyn_smem[]; T * name = (T *) q4_dyn_smem
#endif

namespace tlm {
namespace q4x {

constexpr int WS = TLM_WS;
constexpr int WMAX = 16;                                   // widest window (columns)
constexpr int DN_KC_MAX = 8;                               // DeltaNet convolution taps
constexpr int PLE_SL_MAX = 32;                             // n-gram convolution history rows
constexpr int ATT_SPLIT = 32;
constexpr int ATT_GMAX = 16;
constexpr int GU_RB = 32;

// The step's numbers in device memory (written before each replay)
struct Step {
    int n;          // tokens in the window (1..16)
    int pos0;       // position of the first
    int undo;       // 1: an undoable check: leave the conversation state alone, keep the journal
    int n_keep;     // commit: tokens kept (written before the commit kernels run)
    int pad[4];
};

#if defined(TLM_HOST_EMU)
static inline uint16_t q4_f2h(float f) {                    // round to nearest even, as the card's __float2half
    uint32_t x; std::memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000u;
    const uint32_t ax = x & 0x7fffffffu;
    if (ax >= 0x7f800000u) return (uint16_t) (sign | 0x7c00u | (ax > 0x7f800000u ? 0x200u : 0u));
    if (ax >= 0x477ff000u) return (uint16_t) (sign | 0x7c00u);            // rounds past 65504
    if (ax < 0x38800000u) {                                                 // subnormal half (or zero)
        if (ax < 0x33000000u) return (uint16_t) sign;
        const int e = (int) (ax >> 23);
        const uint32_t m = (ax & 0x7fffffu) | 0x800000u;
        const int shift = 126 - e + 1 + 13;                                 // to a half subnormal (units of 2^-24)
        uint32_t r = m >> shift;
        const uint32_t rem = m & ((1u << shift) - 1), half = 1u << (shift - 1);
        if (rem > half || (rem == half && (r & 1))) ++r;
        return (uint16_t) (sign | r);
    }
    uint32_t r = ((ax - 0x38000000u) >> 13);
    const uint32_t rem = ax & 0x1fffu;
    if (rem > 0x1000u || (rem == 0x1000u && (r & 1))) ++r;
    return (uint16_t) (sign | r);
}
static inline float q4_h2f(uint16_t h) { return h2f(h); }
#else
static __device__ __forceinline__ uint16_t q4_f2h(float f) { const __half h = __float2half(f); uint16_t u; memcpy(&u, &h, 2); return u; }
static __device__ __forceinline__ float q4_h2f(uint16_t u) { __half h; memcpy(&h, &u, 2); return __half2float(h); }
#endif

static __device__ __forceinline__ float silu_f(float x) { return x / (1.0f + expf(-x)); }
static __device__ __forceinline__ float sigm_f(float x) { return 1.0f / (1.0f + expf(-x)); }
static __device__ __forceinline__ float softplus_f(float x) { return x > 20.0f ? x : log1pf(expf(x)); }
static __device__ __forceinline__ int step_n(const Step * s) { const int n = s->n; return n < 1 ? 1 : n > WMAX ? WMAX : n; }

#if defined(TLM_HOST_EMU)
// (wdot.cuh leaves the GPU's quantizer out in host mode; the same code, on the emulator's lanes)
static inline void a8_store(A8g * dst, float v) {
    const int lane = tlm_lane() & 31;
    const float amax = tlm_warp_max<32>(fabsf(v));
    const float d = amax / 127.0f;
    const int q = amax == 0.0f ? 0 : (int) roundf(v / d);
    dst->q[lane] = (int8_t) q;
    const int s = tlm_warp_sum<16>(q);
    if (lane == 0) { dst->d = d; dst->s0 = d * (float) s; dst->pad = 0.0f; }
    if (lane == 16) dst->s1 = d * (float) s;
}
#endif

// Sum / max over a block of up to 1024 threads (scratch: 32 floats of shared memory). Every thread gets the result.
static __device__ __forceinline__ float bsum(float v, float * scratch) {
    const int lane = threadIdx.x % WS, w = threadIdx.x / WS, nw = (blockDim.x + WS - 1) / WS;
    v = tlm_warp_sum(v);
    __syncthreads();
    if (lane == 0) scratch[w] = v;
    __syncthreads();
    const float t = lane < nw ? scratch[lane] : 0.0f;
    return tlm_warp_sum(t);
}

// Weights of this block's row hinted into L2 before the dependency wait (sm_90+ with PDL; the row is read right after)
static __device__ __forceinline__ void l2_hint(const void * base, int64_t bytes) {
#if defined(TLM_HAS_PDL)
    for (int64_t o = (int64_t) threadIdx.x * 128; o < bytes; o += (int64_t) blockDim.x * 128)
        asm volatile("prefetch.global.L2 [%0];" :: "l"((const char *) base + o));
#else
    (void) base; (void) bytes;
#endif
}

// ---- products: a few matrices reading the same input, n columns, with what follows each row done in place ----
enum Epi : int {
    EPI_STORE = 0,      // out[c ostride + r] = v * scale
    EPI_PART,           // out[c ostride + part rows + r] = v * scale: split-K parts, summed in order by the reader
    EPI_INJECT,         // X[c][k E + r] += v * scale * inj[c HC + k], every copy k
    EPI_DNCONV,         // r < cd: DeltaNet's causal convolution of channel r over the window, silu, to cout; else STORE
};

struct Seg {
    const uint8_t * w;          // first row
    int64_t rowb;               // bytes a row
    int rows;
    int epi;
    float * out;
    int ostride;                // floats a column
    float scale;
};

struct Segs {
    Seg s[4];
    int n;
    int start[5];               // first CUDA block of each segment
    const A8g * y;              // input blocks, column c at y + c ystride ...
    int ystride;
    const float * yf;           // ... or floats (made 8-bit in each block; inputs of up to 4,096 numbers)
    const float * yg;           // with yf: the input is silu(yf) * yg (the shared expert's gate and up)
    int yfstride;
    int k;                      // the input's length
    int ks;                     // parts a row (split-K, EPI_PART segments), each a block
    // EPI_DNCONV
    const float * cw;           // [cd][kc]
    float * cst;                // [cd][kc - 1], oldest first
    float * cout;               // [c][cstride]
    float * xin;                // journal: raw inputs [c][cstride]
    int cd, kc, cstride;
    // EPI_INJECT
    float * X;
    const float * inj;
    int E, HC;
    const Step * st;
};

static __device__ __forceinline__ void epi_col(const Segs & p, const Seg & s, int r, int c, float v, int part) {
    switch (s.epi) {
        case EPI_PART: s.out[(int64_t) c * s.ostride + (int64_t) part * s.rows + r] = v * s.scale; break;
        case EPI_INJECT: {
            const float t = v * s.scale;
            float * x = p.X + (int64_t) c * p.HC * p.E + r;
            for (int k = 0; k < p.HC; ++k) x[(int64_t) k * p.E] += t * p.inj[c * p.HC + k];
        } break;
        default: s.out[(int64_t) c * s.ostride + r] = v * s.scale; break;
    }
}

// The convolution of channel r over the window: history = its kc - 1 kept inputs (oldest first), then the window's
static __device__ __forceinline__ void dnconv_row(const Segs & p, const Seg & s, int r, const float * v, int n, const float * pre) {
    float win[DN_KC_MAX - 1 + WMAX];
    const int kh = p.kc - 1;
    for (int k = 0; k < kh; ++k) win[k] = pre[DN_KC_MAX + k];
    for (int c = 0; c < n; ++c) {
        const float x = v[c] * s.scale;
        win[kh + c] = x;
        float o = x * pre[kh];
        for (int k = 0; k < kh; ++k) o += win[c + k] * pre[k];
        p.cout[(int64_t) c * p.cstride + r] = silu_f(o);
        p.xin[(int64_t) c * p.cstride + r] = x;
    }
    if (!p.st->undo) {
        float * st = p.cst + (int64_t) r * kh;
        for (int k = 0; k < kh; ++k) st[k] = win[n + k];
    }
}

static __device__ __forceinline__ int seg_of(const Segs & p) {
    int si = 0;
    while (si + 1 < p.n && (int) blockIdx.x >= p.start[si + 1]) ++si;
    return si;
}

// Block types: a block a row (or a part of a row); thread i takes half units i, i + 32 NW, ... (16 numbers each),
// decoded once and used for every column. Sums: each lane in order, the warp's butterfly, then the warps in order.
template <int T, int NW>
__global__ void __launch_bounds__(NW * 32) k_wprod(const Segs p) {
    __shared__ float sm[NW][WMAX];
    const int si = seg_of(p);
    const Seg & s = p.s[si];
    const int ks = p.ks > 1 ? p.ks : 1;
    const int row = (blockIdx.x - p.start[si]) / ks, part = (blockIdx.x - p.start[si]) % ks;
    if (row < s.rows) l2_hint(s.w + (int64_t) row * s.rowb + part * (s.rowb / ks), s.rowb / ks);
    tlm_pdl_wait();
    tlm_pdl_trigger();
    if (row >= s.rows) return;
    const int n = step_n(p.st);
    const int lane = threadIdx.x % WS, wid = threadIdx.x / WS;
    const A8g * y = p.y;
    int ystride = p.ystride;
    if (p.yf) {                                             // the input made 8-bit here (small vectors)
        Q4_DYN(A8g, yq);
        const int nb = p.k / 32;
        for (int i = wid; i < n * nb; i += NW) {
            const int c = i / nb, b = i % nb;
            const int64_t at = (int64_t) c * p.yfstride + b * 32 + lane;
            const float v = p.yg ? silu_f(p.yf[at]) * p.yg[at] : p.yf[at];
            a8_store(yq + c * nb + b, v);
        }
        __syncthreads();
        y = yq;
        ystride = nb;
    }
    const bool dnc = s.epi == EPI_DNCONV && row < p.cd;
    float pre[2 * DN_KC_MAX];
    if (dnc && threadIdx.x == 0) {                          // the convolution's numbers, read while the row's dot runs
        for (int k = 0; k < DN_KC_MAX; ++k) {
            pre[k] = k < p.kc ? p.cw[(int64_t) row * p.kc + k] : 0.0f;
            pre[DN_KC_MAX + k] = k < p.kc - 1 ? p.cst[(int64_t) row * (p.kc - 1) + k] : 0.0f;
        }
    }
    const int hus = p.k / 16 / ks, hu0 = part * hus;
    const uint8_t * r = s.w + (int64_t) row * s.rowb;
    const Tabs tb{nullptr};
    float acc[WMAX];
#pragma unroll
    for (int c = 0; c < WMAX; ++c) acc[c] = 0.0f;
    for (int hu = hu0 + (int) threadIdx.x; hu < hu0 + hus; hu += NW * WS) {
        const int u = hu >> 1, h = hu & 1;
        const Dq w = W<T>::dq(r + (size_t) (u / W<T>::UPB) * W<T>::BYTES, u % W<T>::UPB, h, tb);
#pragma unroll
        for (int c = 0; c < WMAX; ++c)
            if (c < n) acc[c] = dq_dot<W<T>::OFF>(w, y[(int64_t) c * ystride + u], h, acc[c]);
    }
#pragma unroll
    for (int c = 0; c < WMAX; ++c) {
        if (c < n) {
            const float v = tlm_warp_sum(acc[c]);
            if (lane == 0) sm[wid][c] = v;
        }
    }
    __syncthreads();
    if (dnc) {
        if (threadIdx.x == 0) {
            float v[WMAX];
            for (int c = 0; c < n; ++c) { float t = 0.0f; for (int w = 0; w < NW; ++w) t += sm[w][c]; v[c] = t; }
            dnconv_row(p, s, row, v, n, pre);
        }
    } else if ((int) threadIdx.x < n) {
        const int c = threadIdx.x;
        float t = 0.0f;
        for (int w = 0; w < NW; ++w) t += sm[w][c];
        epi_col(p, s, row, c, t, part);
    }
}

// Float weights (F32, F16, BF16) times float inputs: a block of 4 warps a row; the same epilogues (no split-K).
template <int T>
static __device__ __forceinline__ float fw(const uint8_t * row, int64_t i) {
    if (T == T_F32) return *(const float *) (row + 4 * i);
    if (T == T_F16) return h2f_d(ld16(row + 2 * i));
    return bf2f(ld16(row + 2 * i));
}
constexpr int FG_NW = 4;
template <int T>
__global__ void __launch_bounds__(FG_NW * 32) k_fprod(const Segs p) {
    __shared__ float sm[FG_NW][WMAX];
    const int si = seg_of(p);
    const Seg & s = p.s[si];
    const int row = blockIdx.x - p.start[si];
    const uint8_t * r = s.w + (int64_t) row * s.rowb;
    l2_hint(r, s.rowb);
    tlm_pdl_wait();
    tlm_pdl_trigger();
    const int n = step_n(p.st);
    const int lane = threadIdx.x % WS, wid = threadIdx.x / WS;
    const bool dnc = s.epi == EPI_DNCONV && row < p.cd;
    float pre[2 * DN_KC_MAX];
    if (dnc && threadIdx.x == 0) {
        for (int k = 0; k < DN_KC_MAX; ++k) {
            pre[k] = k < p.kc ? p.cw[(int64_t) row * p.kc + k] : 0.0f;
            pre[DN_KC_MAX + k] = k < p.kc - 1 ? p.cst[(int64_t) row * (p.kc - 1) + k] : 0.0f;
        }
    }
    float acc[WMAX];
#pragma unroll
    for (int c = 0; c < WMAX; ++c) acc[c] = 0.0f;
    for (int i = threadIdx.x; i < p.k; i += FG_NW * WS) {
        const float wv = fw<T>(r, i);
#pragma unroll
        for (int c = 0; c < WMAX; ++c) if (c < n) acc[c] += wv * p.yf[(int64_t) c * p.yfstride + i];
    }
#pragma unroll
    for (int c = 0; c < WMAX; ++c) {
        if (c < n) {
            const float v = tlm_warp_sum(acc[c]);
            if (lane == 0) sm[wid][c] = v;
        }
    }
    __syncthreads();
    if (dnc) {
        if (threadIdx.x == 0) {
            float v[WMAX];
            for (int c = 0; c < n; ++c) { float t = 0.0f; for (int w = 0; w < FG_NW; ++w) t += sm[w][c]; v[c] = t; }
            dnconv_row(p, s, row, v, n, pre);
        }
    } else if ((int) threadIdx.x < n) {
        const int c = threadIdx.x;
        float t = 0.0f;
        for (int w = 0; w < FG_NW; ++w) t += sm[w][c];
        epi_col(p, s, row, c, t, 0);
    }
}

// n columns of k floats into 8-bit blocks (column c at x + c xs; out + c os). One warp a block of 32; grid-stride.
__global__ void __launch_bounds__(128) k_quant(const float * x, int xs, int k, A8g * out, int os, const Step * st) {
    tlm_pdl_wait();
    tlm_pdl_trigger();
    const int n = step_n(st), per = k / 32;
    const int lane = threadIdx.x % WS, warp = (blockIdx.x * blockDim.x + threadIdx.x) / WS, warps = gridDim.x * blockDim.x / WS;
    for (int i = warp; i < n * per; i += warps) {
        const int c = i / per, b = i % per;
        a8_store(out + (int64_t) c * os + b, x[(int64_t) c * xs + 32 * b + lane]);
    }
}

// Family mode: the core's StepArgs (and the accept step's KeepReport) into the kernels' Step (one thread)
__global__ void k_args(Step * st, const int32_t * n_tok, const int64_t * pos0, const int32_t * undo, const int32_t * n_keep, const int32_t * unused) {
    (void) unused;
    tlm_pdl_wait();
    tlm_pdl_trigger();
    st->n = *n_tok;
    st->pos0 = (int) *pos0;
    st->undo = undo ? *undo : 0;
    st->n_keep = n_keep ? *n_keep : *n_tok;
}

// ---- the residual stream's copies X [c][HC E]: start as HC copies of the token's embedding row ----
struct EmbedP {
    float * X;
    const float * rows;         // [c][E] floats (made on the host) ...
    const int32_t * tok;        // ... or token ids, the row read from the embedding tensor here
    const uint8_t * table; int type; int64_t row_bytes; int blk, bbytes;
    float scale;
    int E, HC;
    const Step * st;
};
__global__ void __launch_bounds__(256) k_embed(const EmbedP p) {
    tlm_pdl_wait();
    tlm_pdl_trigger();
    const int c = blockIdx.y;
    if (c >= step_n(p.st)) return;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= p.E) return;
    float v;
    if (p.rows) v = p.rows[(int64_t) c * p.E + i];
    else {
        const uint8_t * row = p.table + (int64_t) p.tok[c] * p.row_bytes;
        v = deq(p.type, row + (int64_t) (i / p.blk) * p.bbytes, i % p.blk) * p.scale;
    }
    float * x = p.X + (int64_t) c * p.HC * p.E + i;
    for (int k = 0; k < p.HC; ++k) x[(int64_t) k * p.E] = v;
}

// ---- a stream mixer's norm: each copy RMS-normed on its own, times w [HC E]; floats and 8-bit ----
// A block per copy and 256 of its numbers (each block sums its copy's squares itself), grid y: the column.
__global__ void __launch_bounds__(256) k_hcnorm(const float * X, const float * w, float * xn, A8g * xq, int E, int HC, float eps, const Step * st) {
    tlm_pdl_wait();
    tlm_pdl_trigger();
    __shared__ float scratch[32];
    const int c = blockIdx.y;
    if (c >= step_n(st)) return;
    const int chunks = E / 256;
    const int k = blockIdx.x / chunks, ch = blockIdx.x % chunks;
    const int64_t col = (int64_t) c * HC * E;
    const float * x = X + col + (int64_t) k * E;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < E; i += 256) ss += x[i] * x[i];
    ss = bsum(ss, scratch);
    const float r = rsqrtf(ss / E + eps);
    const int i = ch * 256 + threadIdx.x;
    const float v = x[i] * r * w[(int64_t) k * E + i];
    xn[col + (int64_t) k * E + i] = v;
    a8_store(xq + (col + (int64_t) k * E + i) / 32, v);
}

// ---- a stream mixer's read: h[e] = s sum_k sigmoid(up[k E + e] . silu(sd)) xn[k E + e] ----
// A block per 32 e and column, a warp an e with its HC rows together: h and its 8-bit block made in the block.
// sd and the inject come as split-K parts (summed here in order). Also each copy's share 2 sigmoid(inject).
struct MixP {
    const uint8_t * up; int64_t rowb;
    const float * sd; int rank, parts;
    const float * xn;
    float * h; A8g * hq;
    int E, HC; float scale;
    const float * injr; float * injf;
    const Step * st;
};
template <int T>
__global__ void __launch_bounds__(1024) k_hcmix(const MixP p) {
    const int c = blockIdx.y;
    for (int k = 0; k < p.HC; ++k) l2_hint(p.up + ((int64_t) k * p.E + blockIdx.x * 32) * p.rowb, 32 * p.rowb);
    tlm_pdl_wait();
    tlm_pdl_trigger();
    if (c >= step_n(p.st)) return;
    if (p.injf && blockIdx.x == 0 && (int) threadIdx.x < p.HC) {
        float z = 0.0f;
        for (int q = 0; q < p.parts; ++q) z += p.injr[(int64_t) c * p.parts * p.HC + q * p.HC + threadIdx.x];
        p.injf[c * p.HC + threadIdx.x] = 2.0f * sigm_f(z);
    }
    Q4_DYN(A8g, yq);                                        // rank / 32 blocks
    __shared__ float hs[32];
    const int lane = threadIdx.x % WS, wid = threadIdx.x / WS;
    const int e = blockIdx.x * 32 + wid;
    const int64_t col = (int64_t) c * p.HC * p.E;
    float xv[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) xv[k] = k < p.HC && lane == 0 ? p.xn[col + (int64_t) k * p.E + e] : 0.0f;
    for (int b = wid; b < p.rank / 32; b += 32) {
        float z = 0.0f;
        for (int q = 0; q < p.parts; ++q) z += p.sd[(int64_t) c * p.parts * p.rank + q * p.rank + b * 32 + lane];
        a8_store(yq + b, silu_f(z));
    }
    __syncthreads();
    const Tabs tb{nullptr};
    float acc[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) acc[k] = 0.0f;
    for (int hu = lane; hu < p.rank / 16; hu += WS) {
        const int u = hu >> 1, h = hu & 1;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            if (k < p.HC) {
                const uint8_t * r = p.up + ((int64_t) k * p.E + e) * p.rowb;
                const Dq w = W<T>::dq(r + (size_t) (u / W<T>::UPB) * W<T>::BYTES, u % W<T>::UPB, h, tb);
                acc[k] = dq_dot<W<T>::OFF>(w, yq[u], h, acc[k]);
            }
        }
    }
    float hv = 0.0f;
#pragma unroll
    for (int k = 0; k < 8; ++k) if (k < p.HC) { const float v = tlm_warp_sum(acc[k]); hv += sigm_f(v) * xv[k]; }
    if (lane == 0) hs[wid] = hv * p.scale;
    __syncthreads();
    if (wid == 0) {
        const float v = hs[lane];
        p.h[(int64_t) c * p.E + blockIdx.x * 32 + lane] = v;
        a8_store(p.hq + (int64_t) c * (p.E / 32) + blockIdx.x, v);
    }
}

// ---- PLE: the n-gram rows' value, gated per copy by key . query, normed, through the dilated causal convolution ----
// One block a copy k, the window's tokens in order: first each token's gate and norm (block sums), then each channel
// with its history in registers: taps DIL apart over [kept inputs (SL rows) | the window's inputs].
struct PleP {
    float * X;
    const float * key;          // [c][HC E]
    const float * val;          // [c][E]
    const float * nk, * nq, * nc, * conv;
    float * state;              // [SL][C], oldest first
    float * g;                  // journal: the window's normed inputs [c][C]
    int E, HC, K, DIL;
    float eps;
    const Step * st;
};
__global__ void __launch_bounds__(1024) k_ple(const PleP p) {
    tlm_pdl_wait();
    tlm_pdl_trigger();
    __shared__ float scratch[32];
    __shared__ float gts[WMAX], rgs[WMAX];
    const int k = blockIdx.x, n = step_n(p.st);
    const int64_t C = (int64_t) p.HC * p.E, off = (int64_t) k * p.E;
    const int SL = (p.K - 1) * p.DIL;
    for (int c = 0; c < n; ++c) {
        const float * key = p.key + c * C, * x = p.X + c * C;
        float sk = 0.0f, sq = 0.0f;
        for (int e = threadIdx.x; e < p.E; e += blockDim.x) { const float a = key[off + e], b = x[off + e]; sk += a * a; sq += b * b; }
        sk = bsum(sk, scratch);
        sq = bsum(sq, scratch);
        const float rk = rsqrtf(sk / p.E + p.eps), rq = rsqrtf(sq / p.E + p.eps);
        float dot = 0.0f;
        for (int e = threadIdx.x; e < p.E; e += blockDim.x) dot += key[off + e] * rk * p.nk[off + e] * x[off + e] * rq * p.nq[off + e];
        dot = bsum(dot, scratch) / sqrtf((float) p.E);
        const float gt = sigm_f(copysignf(sqrtf(fmaxf(fabsf(dot), 1e-6f)), dot));
        float sg = 0.0f;
        for (int e = threadIdx.x; e < p.E; e += blockDim.x) { const float gv = p.val[(int64_t) c * p.E + e] * gt; sg += gv * gv; }
        sg = bsum(sg, scratch);
        if (threadIdx.x == 0) { gts[c] = gt; rgs[c] = rsqrtf(sg / p.E + p.eps); }
    }
    __syncthreads();
    for (int e = threadIdx.x; e < p.E; e += blockDim.x) {
        const int64_t ch = off + e;
        float seq[PLE_SL_MAX + WMAX];
        for (int r = 0; r < SL; ++r) seq[r] = p.state[(int64_t) r * C + ch];
        for (int c = 0; c < n; ++c) {
            const float gv = p.val[(int64_t) c * p.E + e] * gts[c];
            const float gvn = gv * rgs[c] * p.nc[ch];
            seq[SL + c] = gvn;
            p.g[c * C + ch] = gvn;
            float acc = 0.0f;
            for (int t = 0; t < p.K; ++t) acc += seq[c + t * p.DIL] * p.conv[ch * p.K + t];
            p.X[c * C + ch] += gv + silu_f(acc);
        }
        if (!p.st->undo) for (int r = 0; r < SL; ++r) p.state[(int64_t) r * C + ch] = seq[n + r];
    }
}

// ---- Gated DeltaNet ----
// The memory's step for one value head over the window's tokens in order (state S x S kept transposed:
// M[j S + i] = S[i][j], as tierlm keeps it):
//   M *= exp(g);  delta[j] = (v[j] - M[j] . k) beta;  M[j] += delta[j] k;  o[j] = M[j] . q / sqrt(S)
// q and k normed to length 1 here, beta = sigmoid(b), g = softplus(a + dt) A. A block a head and a quarter of its rows
// (4 warps, 8 rows each); S = 128. The last of a head's 4 blocks makes the gated norm rms(o) w gate(z) as 8-bit.
struct DnP {
    float * state;
    const float * cv; int cvs;          // the convolution's output [c][cvs]: q heads, k heads, v heads
    const float * ba; int bas;          // [c][bas]: beta (Hv), then alpha (Hv)
    const float * dt, * A;
    float * o; int os;                  // [c][os]
    const float * z; int zs;            // gates [c][zs]
    const float * norm_w;
    A8g * oq; int oqs;                  // [c][oqs] blocks
    int * cnt;
    int sig_gate, Hk, Hv;
    float eps;
    const Step * st;
};
template <bool OUT>
static __device__ __forceinline__ void dn_tokens(const DnP & p, int n, float4 * m, int iv, int j0) {
    constexpr int S = 128, RW = 8;
    const int lane = threadIdx.x % WS, kh = iv % p.Hk;
    const float qs = rsqrtf((float) S);
    for (int c = 0; c < n; ++c) {
        const float * cv = p.cv + (int64_t) c * p.cvs;
        float4 q4 = ((const float4 *) (cv + kh * S))[lane];
        float4 k4 = ((const float4 *) (cv + (p.Hk + kh) * S))[lane];
        const float rq = rsqrtf(tlm_warp_sum(q4.x * q4.x + q4.y * q4.y + q4.z * q4.z + q4.w * q4.w) + p.eps);
        const float rk = rsqrtf(tlm_warp_sum(k4.x * k4.x + k4.y * k4.y + k4.z * k4.z + k4.w * k4.w) + p.eps);
        q4.x *= rq; q4.y *= rq; q4.z *= rq; q4.w *= rq;
        k4.x *= rk; k4.y *= rk; k4.z *= rk; k4.w *= rk;
        const float * ba = p.ba + (int64_t) c * p.bas;
        const float bt = sigm_f(ba[iv]);
        const float eg = expf(softplus_f(ba[p.Hv + iv] + p.dt[iv]) * p.A[iv]);
        const float * dv = cv + 2 * p.Hk * S;
#pragma unroll
        for (int r = 0; r < RW; ++r) {
            float4 & x = m[r];
            x.x *= eg; x.y *= eg; x.z *= eg; x.w *= eg;
            const float sk = tlm_warp_sum(x.x * k4.x + x.y * k4.y + x.z * k4.z + x.w * k4.w);
            const float d = (dv[iv * S + j0 + r] - sk) * bt;
            x.x += d * k4.x; x.y += d * k4.y; x.z += d * k4.z; x.w += d * k4.w;
            if (OUT) {
                const float sq = tlm_warp_sum(x.x * q4.x + x.y * q4.y + x.z * q4.z + x.w * q4.w);
                if (lane == 0) p.o[(int64_t) c * p.os + iv * S + j0 + r] = sq * qs;
            }
        }
    }
}
__global__ void __launch_bounds__(128) k_dnrec(const DnP p) {
    constexpr int S = 128, RW = 8;
    const int iv = blockIdx.x;
    const int lane = threadIdx.x % WS, wk = threadIdx.x / WS;
    float * M = p.state + (int64_t) iv * S * S;            // (its own state, from the last step: read before the wait)
    const int j0 = blockIdx.y * 32 + wk * RW;
    float4 m[RW];
#pragma unroll
    for (int r = 0; r < RW; ++r) m[r] = ((float4 *) (M + (int64_t) (j0 + r) * S))[lane];
    tlm_pdl_wait();
    tlm_pdl_trigger();
    const int n = step_n(p.st);
    dn_tokens<true>(p, n, m, iv, j0);
    if (!p.st->undo) {
#pragma unroll
        for (int r = 0; r < RW; ++r) ((float4 *) (M + (int64_t) (j0 + r) * S))[lane] = m[r];
    }
    __shared__ int last;
    __shared__ float scratch[32];
    __threadfence();                                       // (each lane 0's outputs seen by the head's last block)
    __syncthreads();
    if (threadIdx.x == 0) last = atomicAdd(p.cnt + iv, 1) == (int) gridDim.y - 1;
    __syncthreads();
    if (!last) return;
    __threadfence();
    const int j = threadIdx.x;
    for (int c = 0; c < n; ++c) {
        const float v = ((const volatile float *) p.o)[(int64_t) c * p.os + iv * S + j];
        const float ss = bsum(v * v, scratch);
        const float zz = p.z[(int64_t) c * p.zs + iv * S + j];
        const float val = v * rsqrtf(ss / S + p.eps) * p.norm_w[j] * (p.sig_gate ? sigm_f(zz) : silu_f(zz));
        a8_store(p.oq + (int64_t) c * p.oqs + (iv * S + j) / 32, val);
    }
    if (j == 0) p.cnt[iv] = 0;
}

// ---- the commit after an undoable window: the state advanced by the n_keep tokens kept ----
struct DnLayer {
    float * state; float * conv_state;
    const float * cv; const float * ba; const float * xin;
    const float * dt; const float * A;
};
struct CommitP {
    const DnLayer * L;          // device array, one a DeltaNet layer (grid z)
    int cvs, bas, Hk, Hv, cd, kc;
    float eps;
    float * ple_state; const float * ple_g; int ple_C, ple_SL;
    const Step * st;
};
__global__ void __launch_bounds__(128) k_dncommit(const CommitP c) {
    constexpr int S = 128, RW = 8;
    tlm_pdl_wait();
    tlm_pdl_trigger();
    const int nk = c.st->n_keep;
    if (nk <= 0) return;
    const DnLayer & L = c.L[blockIdx.z];
    DnP p{};
    p.cv = L.cv; p.cvs = c.cvs; p.ba = L.ba; p.bas = c.bas; p.dt = L.dt; p.A = L.A; p.Hk = c.Hk; p.Hv = c.Hv; p.eps = c.eps;
    const int iv = blockIdx.x, lane = threadIdx.x % WS, wk = threadIdx.x / WS;
    float * M = L.state + (int64_t) iv * S * S;
    const int j0 = blockIdx.y * 32 + wk * RW;
    float4 m[RW];
#pragma unroll
    for (int r = 0; r < RW; ++r) m[r] = ((float4 *) (M + (int64_t) (j0 + r) * S))[lane];
    dn_tokens<false>(p, nk < WMAX ? nk : WMAX, m, iv, j0);
#pragma unroll
    for (int r = 0; r < RW; ++r) ((float4 *) (M + (int64_t) (j0 + r) * S))[lane] = m[r];
}
// Convolution inputs (grid: channels / 256, then one row a DeltaNet layer, then one for the n-gram convolution if any)
__global__ void __launch_bounds__(256) k_convcommit(const CommitP c) {
    tlm_pdl_wait();
    tlm_pdl_trigger();
    const int nk = c.st->n_keep;
    if (nk <= 0) return;
    const int r = blockIdx.x * 256 + threadIdx.x;
    const bool ple_row = c.ple_state && (int) blockIdx.y == (int) gridDim.y - 1;
    if (!ple_row) {
        if (r >= c.cd) return;
        const DnLayer & L = c.L[blockIdx.y];
        const int kh = c.kc - 1;
        float seq[DN_KC_MAX - 1 + WMAX];
        float * st = L.conv_state + (int64_t) r * kh;
        for (int k = 0; k < kh; ++k) seq[k] = st[k];
        for (int t = 0; t < nk; ++t) seq[kh + t] = L.xin[(int64_t) t * c.cvs + r];
        for (int k = 0; k < kh; ++k) st[k] = seq[nk + k];
        return;
    }
    if (r >= c.ple_C) return;
    float seq[PLE_SL_MAX + WMAX];
    for (int k = 0; k < c.ple_SL; ++k) seq[k] = c.ple_state[(int64_t) k * c.ple_C + r];
    for (int t = 0; t < nk; ++t) seq[c.ple_SL + t] = c.ple_g[(int64_t) t * c.ple_C + r];
    for (int k = 0; k < c.ple_SL; ++k) c.ple_state[(int64_t) k * c.ple_C + r] = seq[nk + k];
}

// ---- attention ----
// NeoX rotation of the first n_rot numbers of a head held one a thread (t < hd) in sh[]: pairs (i, i + n_rot/2).
static __device__ __forceinline__ float rope_neox(const float * sh, int t, int n_rot, float pos, float base, float fscale, float mscale) {
    if (t >= n_rot) return sh[t];
    const int half = n_rot / 2, i = t % half;
    const float theta = fscale * pos * powf(base, -2.0f * i / n_rot);
    const float cs = cosf(theta) * mscale, sn = sinf(theta) * mscale;
    return t < half ? sh[t] * cs - sh[t + half] * sn : sh[t - half] * sn + sh[t] * cs;
}

struct AttnP {
    const float * qg; int qgs;          // [c][qgs]: per head query then gate
    const float * kk; int kks;          // [c][kks]
    const float * vv; int vvs;
    const float * q_norm, * k_norm;
    uint16_t * k_cache, * v_cache;      // f16
    int64_t k_row, v_row;               // in halves
    float * qbuf;                       // [c][n_head hd], normed and rotated
    int n_head, n_head_kv, hd, n_rot;
    float base, fscale, mscale, eps;
    // QSA's indexer
    const float * iq; int iqs;          // [c][iqs] raw
    const float * ik; int iks;          // [c][iks] raw
    const float * iq_norm, * ik_norm;
    uint16_t * kc;                      // [ctx][qsa_dim]
    float * iqbuf;                      // [c][heads D], normed and rotated
    float * ik_out; int ik_outs;        // the raw keys, for the host [c][ik_outs]
    int qsa_heads, qsa_dim, ratio;
    const Step * st;
};
// Blocks x: n_head (queries), n_head_kv (keys and values into the cache), and one for the indexer (when there is one,
// which takes the window's tokens in order at grid y 0). Grid y: the column. hd threads.
__global__ void __launch_bounds__(256) k_attprep(const AttnP p) {
    tlm_pdl_wait();
    tlm_pdl_trigger();
    __shared__ float sh[512];
    __shared__ float scratch[32];
    const int b = blockIdx.x, t = threadIdx.x, hd = p.hd, n = step_n(p.st);
    const int c = blockIdx.y;
    if (b < p.n_head + p.n_head_kv) {
        if (c >= n) return;
        const int pos = p.st->pos0 + c;
        if (b < p.n_head) {
            const float x = p.qg[(int64_t) c * p.qgs + (int64_t) b * 2 * hd + t];
            const float ss = bsum(x * x, scratch);
            sh[t] = x * rsqrtf(ss / hd + p.eps) * p.q_norm[t];
            __syncthreads();
            p.qbuf[(int64_t) c * p.n_head * hd + b * hd + t] = rope_neox(sh, t, p.n_rot, (float) pos, p.base, p.fscale, p.mscale);
            return;
        }
        const int g = b - p.n_head;
        const float x = p.kk[(int64_t) c * p.kks + g * hd + t];
        const float ss = bsum(x * x, scratch);
        sh[t] = x * rsqrtf(ss / hd + p.eps) * p.k_norm[t];
        __syncthreads();
        const float kr = rope_neox(sh, t, p.n_rot, (float) pos, p.base, p.fscale, p.mscale);
        p.k_cache[(int64_t) pos * p.k_row + g * hd + t] = q4_f2h(kr);
        p.v_cache[(int64_t) pos * p.v_row + g * hd + t] = q4_f2h(p.vv[(int64_t) c * p.vvs + g * hd + t]);
        return;
    }
    if (c != 0) return;
    // the indexer: each token's raw key into its cache (and out), its queries normed and rotated, and a block's key when
    // the token finishes one: the mean of its R raw keys (as kept: f16), normed, rotated to the block's first position,
    // kept where its last token's raw key was
    const int D = p.qsa_dim, R = p.ratio;
    for (int cc = 0; cc < n; ++cc) {
        const int pos = p.st->pos0 + cc;
        if (t < D) {
            const float raw = p.ik[(int64_t) cc * p.iks + t];
            p.kc[(int64_t) pos * D + t] = q4_f2h(raw);
            p.ik_out[(int64_t) cc * p.ik_outs + t] = raw;
        }
        for (int h = 0; h < p.qsa_heads; ++h) {
            const float x = t < D ? p.iq[(int64_t) cc * p.iqs + h * D + t] : 0.0f;
            const float ss = bsum(x * x, scratch);
            if (t < D) sh[t] = x * rsqrtf(ss / D + p.eps) * p.iq_norm[t];
            __syncthreads();
            if (t < D) p.iqbuf[(int64_t) cc * p.qsa_heads * D + h * D + t] = rope_neox(sh, t, p.n_rot, (float) pos, p.base, 1.0f, 1.0f);
            __syncthreads();
        }
        if ((pos + 1) % R == 0) {
            float m = 0.0f;
            if (t < D) {
                for (int j = 0; j < R; ++j) m += q4_h2f(p.kc[(int64_t) (pos - R + 1 + j) * D + t]);
                m /= R;
            }
            const float ss = bsum(t < D ? m * m : 0.0f, scratch);
            if (t < D) sh[t] = m * rsqrtf(ss / D + p.eps) * p.ik_norm[t];
            __syncthreads();
            if (t < D) p.kc[(int64_t) pos * D + t] = q4_f2h(rope_neox(sh, t, p.n_rot, (float) (pos - R + 1), p.base, 1.0f, 1.0f));
            __syncthreads();
        }
    }
}

// QSA: past the budget a query attends to the budget / R blocks its indexer scores highest among the whole blocks it
// can see, and to its own unfinished block. Scores: sum over the indexer's heads of relu(q_h . block key) / sqrt(D).
struct QsaP {
    const uint16_t * kc;
    const float * iq;           // normed, rotated [c][heads D]
    float * score; int ss;      // [c][ss]
    int * sel;                  // [c][top]: the blocks kept
    int * info;                 // [c][2]: sparse (1) or not; the span's length L
    int heads, D, R, top;
    const Step * st;
};
__global__ void __launch_bounds__(256) k_qsa_score(const QsaP p) {
    tlm_pdl_wait();
    tlm_pdl_trigger();
    Q4_DYN(float, qs);                                      // heads x D
    const int c = blockIdx.y;
    if (c >= step_n(p.st)) return;
    const int pos = p.st->pos0 + c, nb = (pos + 1) / p.R;
    if (nb <= p.top) return;
    for (int i = threadIdx.x; i < p.heads * p.D; i += blockDim.x) qs[i] = p.iq[(int64_t) c * p.heads * p.D + i];
    __syncthreads();
    const int lane = threadIdx.x % WS;
    const int nper = p.D / WS;                             // numbers a lane (D = 128: 4)
    const int warps = gridDim.x * (blockDim.x / WS);
    const float inv = rsqrtf((float) p.D);
    for (int b = blockIdx.x * (blockDim.x / WS) + threadIdx.x / WS; b < nb; b += warps) {
        const uint16_t * k = p.kc + (int64_t) (b * p.R + p.R - 1) * p.D;
        float kv[8];
        for (int j = 0; j < nper; ++j) kv[j] = q4_h2f(k[lane * nper + j]);
        float s = 0.0f;
        for (int h = 0; h < p.heads; ++h) {
            float d = 0.0f;
            for (int j = 0; j < nper; ++j) d += kv[j] * qs[h * p.D + lane * nper + j];
            d = tlm_warp_sum(d);
            s += fmaxf(d, 0.0f);
        }
        if (lane == 0) p.score[(int64_t) c * p.ss + b] = s * inv;
    }
}
// The top `top` blocks of the scores (exactly that many; among equal scores the lower block numbers, so the choice is
// the same run to run), by a radix select on the scores' bits, 8 at a time. One block of 1024 threads a column.
// Exclusive prefix sum of v over the block (every thread gets its own and the total). ws: 33 ints of shared memory.
static __device__ __forceinline__ int block_excl_scan(int v, int * ws, int & total) {
    const int lane = threadIdx.x % WS, w = threadIdx.x / WS, nw = (blockDim.x + WS - 1) / WS;
    int x = v;
    for (int o = 1; o < WS; o <<= 1) { const int y = tlm_shfl(x, lane >= o ? lane - o : lane); if (lane >= o) x += y; }
    __syncthreads();
    if (lane == WS - 1) ws[w] = x;
    __syncthreads();
    if (w == 0) {
        int t = lane < nw ? ws[lane] : 0;
        for (int o = 1; o < WS; o <<= 1) { const int y = tlm_shfl(t, lane >= o ? lane - o : lane); if (lane >= o) t += y; }
        if (lane < nw) ws[lane] = t;
    }
    __syncthreads();
    const int before = w > 0 ? ws[w - 1] : 0;
    total = ws[nw - 1];
    return before + x - v;
}
static __device__ __forceinline__ uint32_t f2key(float f) {
    const uint32_t u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}
__global__ void __launch_bounds__(1024) k_qsa_select(const QsaP p) {
    tlm_pdl_wait();
    tlm_pdl_trigger();
    __shared__ uint32_t hist[256];
    __shared__ uint32_t prefix, mask_hi, want;
    __shared__ int ties[33];
    const int c = blockIdx.x;
    if (c >= step_n(p.st)) return;
    const int pos = p.st->pos0 + c, nb = (pos + 1) / p.R;
    int * info = p.info + 2 * c, * sel = p.sel + (int64_t) c * p.top;
    const float * score = p.score + (int64_t) c * p.ss;
    if (nb <= p.top) {
        if (threadIdx.x == 0) { info[0] = 0; info[1] = pos + 1; }
        return;
    }
    if (threadIdx.x == 0) { prefix = 0; mask_hi = 0; want = p.top; }
    __syncthreads();
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (int i = threadIdx.x; i < 256; i += blockDim.x) hist[i] = 0;
        __syncthreads();
        for (int b = threadIdx.x; b < nb; b += blockDim.x) {
            const uint32_t k = f2key(score[b]);
            if ((k & mask_hi) == prefix) atomicAdd(&hist[(k >> shift) & 0xff], 1u);
        }
        __syncthreads();
        if (threadIdx.x == 0) {                            // the digit where the top `want` end
            uint32_t acc = 0;
            int d = 255;
            for (; d > 0; --d) { if (acc + hist[d] >= want) break; acc += hist[d]; }
            want -= acc;
            prefix |= (uint32_t) d << shift;
            mask_hi |= 0xffu << shift;
        }
        __syncthreads();
    }
    // prefix is the top-th largest key: everything above it is kept, and the `want` lowest-numbered blocks equal to it.
    // Kept blocks are listed in block order (block-wide prefix counts), so the list is the same run to run.
    const uint32_t thr = prefix;
    const int need = (int) want, n_hi = p.top - need;
    int base_hi = 0, base_eq = 0;
    for (int b0 = 0; b0 < nb; b0 += blockDim.x) {
        const int b = b0 + threadIdx.x;
        const uint32_t k = b < nb ? f2key(score[b]) : 0u;
        const int hi = b < nb && k > thr, eq = b < nb && k == thr;
        int t_hi, t_eq;
        const int x_hi = block_excl_scan(hi, ties, t_hi);
        const int x_eq = block_excl_scan(eq, ties, t_eq);
        if (hi) sel[base_hi + x_hi] = b;
        if (eq && base_eq + x_eq < need) sel[n_hi + base_eq + x_eq] = b;
        base_hi += t_hi; base_eq += t_eq;
    }
    if (threadIdx.x == 0) { info[0] = 1; info[1] = p.top * p.R + (pos - nb * p.R + 1); }
}

// Attention for one token over its span, in ATT_SPLIT parts (each writes its own partial result, then k_attcomb):
// a block a key/value head, part and column, its G = n_head / n_head_kv query heads together.
struct AttP {
    const float * q;            // [c][n_head hd]
    const uint16_t * k_cache, * v_cache;
    int64_t k_row, v_row;
    float * part_o;             // [c][n_head][SPLIT][hd]
    float * part_m, * part_l;   // [c][n_head][SPLIT]
    int n_head, n_head_kv, hd;
    float scale;
    const int * sel; int top;   // QSA blocks (sparse) [c][top]
    const int * info;           // [c][2]; null: plain span 0..pos
    int R;
    const Step * st;
};
template <int HD>
__global__ void __launch_bounds__(256) k_attn(const AttP p) {
    tlm_pdl_wait();
    tlm_pdl_trigger();
    constexpr int NW = 8, TILE = 32, PER = HD / WS;
    const int g = blockIdx.x, split = blockIdx.y, c = blockIdx.z;
    if (c >= step_n(p.st)) return;
    const int G = p.n_head / p.n_head_kv;
    __shared__ float qs[ATT_GMAX * HD];
    __shared__ float sc[TILE][ATT_GMAX];
    __shared__ float mrun[ATT_GMAX], lrun[ATT_GMAX], alpha[ATT_GMAX];
    __shared__ int pidx[TILE];
    const int pos = p.st->pos0 + c;
    const int * info = p.info ? p.info + 2 * c : nullptr;
    const int * sel = p.sel ? p.sel + (int64_t) c * p.top : nullptr;
    const bool sparse = info && info[0];
    const int L = info ? info[1] : pos + 1;
    const int chunk = (L + ATT_SPLIT - 1) / ATT_SPLIT;
    const int c0 = split * chunk, c1 = min(L, c0 + chunk);
    for (int i = threadIdx.x; i < G * HD; i += blockDim.x) qs[i] = p.q[(int64_t) c * p.n_head * HD + (int64_t) (g * G) * HD + i];
    if (threadIdx.x < ATT_GMAX) { mrun[threadIdx.x] = -INFINITY; lrun[threadIdx.x] = 0.0f; }
    float acc[ATT_GMAX];
    for (int h = 0; h < ATT_GMAX; ++h) acc[h] = 0.0f;
    __syncthreads();
    const int lane = threadIdx.x % WS, wk = threadIdx.x / WS;
    const int nb = (pos + 1) / p.R, top_span = sparse ? L - (pos - nb * p.R + 1) : 0;
    for (int t0 = c0; t0 < c1; t0 += TILE) {
        const int nt = min(TILE, c1 - t0);
        if ((int) threadIdx.x < nt) {
            const int i = t0 + threadIdx.x;
            pidx[threadIdx.x] = !sparse ? i : i < top_span ? sel[i / p.R] * p.R + i % p.R : nb * p.R + (i - top_span);
        }
        __syncthreads();
        for (int tt = wk; tt < nt; tt += NW) {
            const uint16_t * kr = p.k_cache + (int64_t) pidx[tt] * p.k_row + g * HD;
            float kv[PER];
#pragma unroll
            for (int j = 0; j < PER; ++j) kv[j] = q4_h2f(kr[lane * PER + j]);
            for (int h = 0; h < G; ++h) {
                float d = 0.0f;
#pragma unroll
                for (int j = 0; j < PER; ++j) d += kv[j] * qs[h * HD + lane * PER + j];
                d = tlm_warp_sum(d);
                if (lane == 0) sc[tt][h] = d * p.scale;
            }
        }
        __syncthreads();
        if ((int) threadIdx.x < G) {                       // the running max and sum, and each score's weight
            const int h = threadIdx.x;
            float mx = mrun[h];
            for (int tt = 0; tt < nt; ++tt) mx = fmaxf(mx, sc[tt][h]);
            const float a = expf(mrun[h] - mx);
            float l = lrun[h] * a;
            for (int tt = 0; tt < nt; ++tt) { const float e = expf(sc[tt][h] - mx); sc[tt][h] = e; l += e; }
            mrun[h] = mx; lrun[h] = l; alpha[h] = a;
        }
        __syncthreads();
        for (int d = threadIdx.x; d < HD; d += blockDim.x) {
            for (int h = 0; h < G; ++h) acc[h] *= alpha[h];
            for (int tt = 0; tt < nt; ++tt) {
                const float v = q4_h2f(p.v_cache[(int64_t) pidx[tt] * p.v_row + g * HD + d]);
                for (int h = 0; h < G; ++h) acc[h] += sc[tt][h] * v;
            }
        }
        __syncthreads();
    }
    const int64_t cb = (int64_t) c * p.n_head * ATT_SPLIT;
    for (int d = threadIdx.x; d < HD; d += blockDim.x)
        for (int h = 0; h < G; ++h) p.part_o[((cb + (int64_t) (g * G + h) * ATT_SPLIT) + split) * HD + d] = acc[h];
    if ((int) threadIdx.x < G) {
        p.part_m[cb + (g * G + threadIdx.x) * ATT_SPLIT + split] = mrun[threadIdx.x];
        p.part_l[cb + (g * G + threadIdx.x) * ATT_SPLIT + split] = lrun[threadIdx.x];
    }
}
// The parts combined, times the head's output gate sigmoid(gate), as 8-bit (hd threads, a block a head and column)
struct CombP {
    const float * part_o, * part_m, * part_l;
    const float * qg; int qgs;
    A8g * oq; int oqs;
    float * o_out;              // (trace) [c][n_head hd] or null
    int hd, n_head;
    const Step * st;
};
__global__ void __launch_bounds__(256) k_attcomb(const CombP p) {
    tlm_pdl_wait();
    tlm_pdl_trigger();
    const int h = blockIdx.x, d = threadIdx.x, c = blockIdx.y;
    if (c >= step_n(p.st)) return;
    const int64_t hb = (int64_t) c * p.n_head * ATT_SPLIT + (int64_t) h * ATT_SPLIT;
    float M = -INFINITY;
    for (int s = 0; s < ATT_SPLIT; ++s) M = fmaxf(M, p.part_m[hb + s]);
    float num = 0.0f, den = 0.0f;
    for (int s = 0; s < ATT_SPLIT; ++s) {
        const float m = p.part_m[hb + s];
        if (m == -INFINITY) continue;
        const float w = expf(m - M);
        num += w * p.part_o[(hb + s) * p.hd + d];
        den += w * p.part_l[hb + s];
    }
    const float o = (den > 0.0f ? num / den : 0.0f) * sigm_f(p.qg[(int64_t) c * p.qgs + (int64_t) h * 2 * p.hd + p.hd + d]);
    if (p.o_out) p.o_out[(int64_t) c * p.n_head * p.hd + h * p.hd + d] = o;
    a8_store(p.oq + (int64_t) c * p.oqs + (h * p.hd + d) / 32, o);
}

// ---- the router: softmax over the experts, the top n_used, their weights (renormed, scaled). A warp a column. ----
struct TopkP {
    const float * logits; int ls;
    int ne, nu, renorm; float wscale;
    int * sel; float * wsel;    // [c][nu]
    const Step * st;
};
template <int PER>
__global__ void __launch_bounds__(32) k_topk(const TopkP t) {
    tlm_pdl_wait();
    tlm_pdl_trigger();
    const int c = blockIdx.x;
    if (c >= step_n(t.st)) return;
    const int lane = threadIdx.x % WS;
    const int ne = t.ne, nu = t.nu;
    const float * lg = t.logits + (int64_t) c * t.ls;
    float v[PER];
    float mx = -INFINITY;
#pragma unroll
    for (int i = 0; i < PER; ++i) { const int e = i * WS + lane; v[i] = e < ne ? lg[e] : -INFINITY; mx = fmaxf(mx, v[i]); }
    mx = tlm_warp_max(mx);
    float s = 0.0f;
#pragma unroll
    for (int i = 0; i < PER; ++i) { const int e = i * WS + lane; v[i] = e < ne ? expf(v[i] - mx) : -1.0f; s += e < ne ? v[i] : 0.0f; }
    s = tlm_warp_sum(s);
    const float inv = 1.0f / s;
#pragma unroll
    for (int i = 0; i < PER; ++i) if (v[i] >= 0.0f) v[i] *= inv;
    float wv[16];
    int at[16];
    for (int j = 0; j < nu; ++j) {
        float best = -1.0f; int bi = 0x7fffffff;
#pragma unroll
        for (int i = 0; i < PER; ++i) if (v[i] > best) { best = v[i]; bi = i * WS + lane; }
        for (int o = WS / 2; o > 0; o >>= 1) {
            const float ob = tlm_shfl_xor(best, o);
            const int oi = tlm_shfl_xor(bi, o);
            if (ob > best || (ob == best && oi < bi)) { best = ob; bi = oi; }
        }
        wv[j] = best; at[j] = bi;
        if (bi % WS == lane) {
#pragma unroll
            for (int i = 0; i < PER; ++i) if (i == bi / WS) v[i] = -2.0f;
        }
    }
    if (lane == 0) {
        float sum = 0.0f;
        for (int j = 0; j < nu; ++j) sum += wv[j];
        const float div = t.renorm ? fmaxf(sum, 6.103515625e-5f) : 1.0f;
        for (int j = 0; j < nu; ++j) { t.sel[c * nu + j] = at[j]; t.wsel[c * nu + j] = wv[j] / div * t.wscale; }
    }
}

// ---- the chosen experts' gate and up, silu(gate) x up, as 8-bit ----
// Grid: (F / 32 rows, pick, column); 32 warps a block, a warp a row (gate and up), so the block makes one 8-bit block.
// (Measured in the token engine: smaller blocks, or 4 warps a row, were slower.) Each expert's scale (NVFP4 files).
struct ExpP {
    const uint8_t * gu; size_t gu_nb1, gu_nb2;       // gate rows then up rows, or ...
    const uint8_t * g; size_t g_nb1, g_nb2;
    const uint8_t * u; size_t u_nb1, u_nb2;
    const float * sc_gu, * sc_g, * sc_u;
    const A8g * hq;                                   // [c][K / 32]
    const int * sel;                                  // [c][nu]
    A8g * actq;                                       // [c][nu][F / 32]
    int F, K, nu;
    const Step * st;
};
template <int T>
static __device__ __forceinline__ float warp_row(const uint8_t * r, int K, const A8g * y, int lane) {
    const Tabs tb{nullptr};
    float acc = 0.0f;
    for (int hu = lane; hu < K / 16; hu += WS) {
        const int u = hu >> 1, h = hu & 1;
        acc = dq_dot<W<T>::OFF>(W<T>::dq(r + (size_t) (u / W<T>::UPB) * W<T>::BYTES, u % W<T>::UPB, h, tb), y[u], h, acc);
    }
    return acc;
}
template <int T>
__global__ void __launch_bounds__(1024) k_expgu(const ExpP p) {
    tlm_pdl_wait();
    tlm_pdl_trigger();
    __shared__ float a[32];
    const int j = blockIdx.y, f0 = blockIdx.x * 32, c = blockIdx.z;
    if (c >= step_n(p.st)) return;
    const int e = p.sel[c * p.nu + j];
    const int lane = threadIdx.x % WS, wk = threadIdx.x / WS;
    const int f = f0 + wk;
    const A8g * y = p.hq + (int64_t) c * (p.K / 32);
    float gv, uv;
    if (p.gu) {
        const uint8_t * base = p.gu + (size_t) e * p.gu_nb2;
        gv = tlm_warp_sum(warp_row<T>(base + (size_t) f * p.gu_nb1, p.K, y, lane));
        uv = tlm_warp_sum(warp_row<T>(base + (size_t) (p.F + f) * p.gu_nb1, p.K, y, lane));
        if (p.sc_gu) { gv *= p.sc_gu[e]; uv *= p.sc_gu[e]; }
    } else {
        gv = tlm_warp_sum(warp_row<T>(p.g + (size_t) e * p.g_nb2 + (size_t) f * p.g_nb1, p.K, y, lane));
        uv = tlm_warp_sum(warp_row<T>(p.u + (size_t) e * p.u_nb2 + (size_t) f * p.u_nb1, p.K, y, lane));
        if (p.sc_g) gv *= p.sc_g[e];
        if (p.sc_u) uv *= p.sc_u[e];
    }
    if (lane == 0) a[wk] = silu_f(gv) * uv;
    __syncthreads();
    if (wk == 0) a8_store(p.actq + ((int64_t) c * p.nu + j) * (p.F / 32) + f0 / 32, a[lane]);
}

// ---- the chosen experts' down products, weighted and summed in pick order, plus the shared expert x its gate, into
// every copy k with its share inj[k]. 4 rows a block, a warp a pick (nu <= 16 warps); grid y: the column. ----
struct DownP {
    const uint8_t * d; size_t nb1, nb2;
    const int * sel; const float * wsel;
    const float * sc_down;
    const A8g * actq;
    float * y;                  // (trace) [c][E]: the block's output (experts + shared expert) or null
    float * X; const float * inj;
    const float * ysh; const float * sg;   // [c][E] shared expert's down product, [c] its gate (sigmoid; or none)
    int F, nu, E, HC;
    const Step * st;
};
template <int T>
__global__ void __launch_bounds__(512) k_expdown(const DownP p) {
    tlm_pdl_wait();
    tlm_pdl_trigger();
    constexpr int RB = 4;
    __shared__ float part[16][RB];
    const int c = blockIdx.y;
    if (c >= step_n(p.st)) return;
    const int lane = threadIdx.x % WS, j = threadIdx.x / WS;
    const int r0 = blockIdx.x * RB;
    const int64_t xc = (int64_t) c * p.HC * p.E;
    float px[8], pysh = 0.0f, psg = 0.0f;                  // the epilogue's numbers, read while the dots run
    if ((int) threadIdx.x < RB) {
        const int r = r0 + threadIdx.x;
#pragma unroll
        for (int k = 0; k < 8; ++k) px[k] = k < p.HC ? p.X[xc + (int64_t) k * p.E + r] : 0.0f;
        if (p.ysh) { pysh = p.ysh[(int64_t) c * p.E + r]; psg = p.sg ? p.sg[c] : 0.0f; }
    }
    const int e = p.sel[c * p.nu + j];
    const uint8_t * base = p.d + (size_t) e * p.nb2;
    const A8g * a = p.actq + ((int64_t) c * p.nu + j) * (p.F / 32);
    const Tabs tb{nullptr};
    float acc[RB] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int hu = lane; hu < p.F / 16; hu += WS) {          // the rows' loads together
        const int u = hu >> 1, h = hu & 1;
#pragma unroll
        for (int i = 0; i < RB; ++i) {
            const uint8_t * r = base + (size_t) (r0 + i) * p.nb1;
            acc[i] = dq_dot<W<T>::OFF>(W<T>::dq(r + (size_t) (u / W<T>::UPB) * W<T>::BYTES, u % W<T>::UPB, h, tb), a[u], h, acc[i]);
        }
    }
    const float wj = p.wsel[c * p.nu + j] * (p.sc_down ? p.sc_down[e] : 1.0f);
#pragma unroll
    for (int i = 0; i < RB; ++i) {
        const float v = tlm_warp_sum(acc[i]);
        if (lane == 0) part[j][i] = v * wj;
    }
    __syncthreads();
    if ((int) threadIdx.x < RB) {
        const int r = r0 + threadIdx.x;
        float s = 0.0f;
        for (int jj = 0; jj < p.nu; ++jj) s += part[jj][threadIdx.x];
        if (p.ysh) s += (p.sg ? sigm_f(psg) : 1.0f) * pysh;
        if (p.y) p.y[(int64_t) c * p.E + r] = s;
#pragma unroll
        for (int k = 0; k < 8; ++k) if (k < p.HC) p.X[xc + (int64_t) k * p.E + r] = px[k] + s * p.inj[c * p.HC + k];
    }
}

// n-gram convolution taps kept in 16 bits: F32 copies at bind time
template <int T>
__global__ void k_to_f32(const uint8_t * src, float * dst, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = fw<T>(src, i);
}

} // namespace q4x
} // namespace tlm
