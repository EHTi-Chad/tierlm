// tierlm engine, kernel library: what the window kernels share (wave 3, line m).
//
//   - TLM_SHARED / TLM_DYN_SMEM: shared memory spelled for CUDA, HIP and host emulation (kemu.h)
//   - small maths (silu, sigmoid, softplus) spelled once, so every kernel rounds alike
//   - block sums, the 8-bit activation store (a8_put, equal to wdot.cuh's a8_store), f16 / q8_0 stores
//   - wlane<T, W>: the per-lane body of a window product, for a group of W lanes (W = 32: a warp a row; W = 8 / 16:
//     4 / 2 rows a warp, for short rows such as the mixers' 256 and the experts' 512), over a range of units (split-K),
//     with each token column's activation at its own offset (the grouped experts' token lists)
//
// The window: n token columns (1..kWinMax), read from device memory, never a launch argument, so one captured graph
// serves every step. Every result of token c is computed by the same sequence of operations whatever n is and whichever
// other tokens share the launch: outputs are bit-identical across window widths (tests/kernels_emu.cpp checks it).
#pragma once
#include "wgemv.cuh"
#include "kemu.h"

namespace tlm {

#if defined(TLM_HOST_EMU)
#define TLM_SHARED static TLM_EMU_TLS
#define TLM_DYN_SMEM(T, name) T * name = (T *) ::tlm_emu::dyn_smem()
static inline float k_exp(float x) { return std::exp(x); }
static inline float k_log1p(float x) { return std::log1p(x); }
static inline float k_log(float x) { return std::log(x); }
static inline float k_tanh(float x) { return std::tanh(x); }
static inline float k_sqrt(float x) { return std::sqrt(x); }
static inline float k_cos(float x) { return std::cos(x); }
static inline float k_sin(float x) { return std::sin(x); }
static inline float k_pow(float a, float b) { return std::pow(a, b); }
static inline float k_fmax(float a, float b) { return std::fmax(a, b); }
#else
#define TLM_SHARED __shared__
#define TLM_DYN_SMEM(T, name) extern __shared__ int4 tlm_dsm[]; T * name = (T *) tlm_dsm
static __device__ __forceinline__ float k_exp(float x) { return expf(x); }
static __device__ __forceinline__ float k_log1p(float x) { return log1pf(x); }
static __device__ __forceinline__ float k_log(float x) { return logf(x); }
static __device__ __forceinline__ float k_tanh(float x) { return tanhf(x); }
static __device__ __forceinline__ float k_sqrt(float x) { return sqrtf(x); }
static __device__ __forceinline__ float k_cos(float x) { return cosf(x); }
static __device__ __forceinline__ float k_sin(float x) { return sinf(x); }
static __device__ __forceinline__ float k_pow(float a, float b) { return powf(a, b); }
static __device__ __forceinline__ float k_fmax(float a, float b) { return fmaxf(a, b); }
#endif
// __launch_bounds__(n) with a minimum of one block an SM on CUDA. Measured (wave 7, ptxas 12.8, sm_120): k_ffn_gate_up<Q8_0>
// went from 80 registers + 32 B spills to 106 registers and none. HIP and the host emulator: the plain bound.
#if defined(TLM_HIP) || defined(TLM_HOST_EMU)
#define TLM_LB1(n) __launch_bounds__(n)
#else
#define TLM_LB1(n) __launch_bounds__(n, 1)
#endif
static __device__ __forceinline__ float k_rsqrt(float x) { return 1.0f / k_sqrt(x); }    // (same on every side)
static __device__ __forceinline__ float k_sigm(float x) { return 1.0f / (1.0f + k_exp(-x)); }
static __device__ __forceinline__ float k_silu(float x) { return x / (1.0f + k_exp(-x)); }
// SwiGLU; c > 0 (DeepSeek V4): its two inputs held to a limit first
static __device__ __forceinline__ float k_swiglu(float g, float u, float c) {
    if (c > 0.0f) { g = g < c ? g : c; u = u < -c ? -c : u > c ? c : u; }
    return k_silu(g) * u;
}
// Inkling 2's: both inputs held softly to a limit, the sigmoid of the gate as it was
static __device__ __forceinline__ float k_swiglu_soft(float g, float u, float a, float b) { return a * k_tanh(g / a) * k_sigm(g) * b * k_tanh(u / b); }
static __device__ __forceinline__ float k_softplus(float x) { return x > 20.0f ? x : k_log1p(k_exp(x)); }

// the window width from device memory, clamped to 1..kWinMax
static __device__ __forceinline__ int win_n(const int * n_dev) {
    const int n = *n_dev;
    return n < 1 ? 1 : n > kWinMax ? kWinMax : n;
}

// Sum over the whole block (blockDim.x a multiple of 32, at most 1024); scratch: 32 floats of shared memory. Every thread
// gets the sum. Fixed order: each warp's butterfly, then a butterfly over the warps' sums (missing warps as 0).
static __device__ __forceinline__ float block_sum(float v, float * scratch) {
    const int lane = tlm_lane(), w = (int) threadIdx.x / TLM_WS, nw = (int) blockDim.x / TLM_WS;
    v = tlm_warp_sum(v);
    __syncthreads();
    if (lane == 0) scratch[w] = v;
    __syncthreads();
    return tlm_warp_sum(lane < nw ? scratch[lane] : 0.0f);
}

// 32 lanes (one value each, lanes 0..31 of a warp) write one 8-bit activation block: wdot.cuh's a8_store, bit for bit
// (and also built for host emulation)
static __device__ __forceinline__ void a8_put(A8g * dst, float v) {
    const int lane = tlm_lane() & 31;
    const float amax = tlm_warp_max<32>(fabsf(v));
    const float d = amax / 127.0f;
    const int q = amax == 0.0f ? 0 : (int) roundf(v / d);
    dst->q[lane] = (int8_t) q;
    const int s = tlm_warp_sum<16>(q);
    if (lane == 0) { dst->d = d; dst->s0 = d * (float) s; dst->pad = 0.0f; }
    if (lane == 16) dst->s1 = d * (float) s;
}

// float -> IEEE half bits, round to nearest even (the same integer code on every side; NaN kept as NaN)
static __device__ __host__ __forceinline__ uint16_t f2h_bits(float f) {
    uint32_t x;
    memcpy(&x, &f, 4);
    const uint32_t s = (x >> 16) & 0x8000u;
    const uint32_t a = x & 0x7fffffffu;
    if (a >= 0x7f800000u) return (uint16_t) (s | 0x7c00u | (a > 0x7f800000u ? 0x200u : 0u));
    if (a >= 0x477ff000u) return (uint16_t) (s | 0x7c00u);                   // rounds to >= 65520: infinity
    if (a < 0x38800000u) {                                                    // below 2^-14: subnormal or zero
        if (a < 0x33000000u) return (uint16_t) s;                             // below half the smallest subnormal
        const uint32_t m = (a & 0x7fffffu) | 0x800000u;
        const int sh = 126 - (int) (a >> 23);                                 // 14..24: m >> (sh) is the half mantissa
        const uint32_t q = m >> sh, rem = m & ((1u << sh) - 1), half = 1u << (sh - 1);
        return (uint16_t) (s | (q + (rem > half || (rem == half && (q & 1)))));
    }
    const uint32_t q = ((a >> 13) - (112u << 10)), rem = a & 0x1fffu;
    return (uint16_t) (s | (q + (rem > 0x1000u || (rem == 0x1000u && (q & 1)))));
}

// Context memory: a row of `hd` numbers as f16, f32, or blocks of 32 in the usual layouts: q8_0 (34 bytes: f16 d, 32 int8),
// q5_0 (22: f16 d, the 32 fifth bits, 16 bytes of two 4-bit codes) and q4_0 (18: f16 d, 16 bytes of two codes)
enum CtxType : int { KV_F16 = 0, KV_Q8_0 = 1, KV_F32 = 2, KV_Q5_0 = 3, KV_Q4_0 = 4 };   // context memory (not gguf.h's KvType: metadata)
static __device__ __host__ __forceinline__ int64_t kv_row_bytes(int kv, int hd) {
    return kv == KV_F16 ? (int64_t) hd * 2 : kv == KV_F32 ? (int64_t) hd * 4 : (int64_t) hd / 32 * (kv == KV_Q8_0 ? 34 : kv == KV_Q5_0 ? 22 : 18);
}
static __device__ __forceinline__ float kv_get(int kv, const uint8_t * row, int i) {
    if (kv == KV_F16) return h2f_d(ld16(row + 2 * i));
    if (kv == KV_F32) return *(const float *) (row + 4 * (size_t) i);
    const int l = i % 32;
    if (kv == KV_Q8_0) {
        const uint8_t * b = row + (i / 32) * 34;
        return h2f_d(ld16(b)) * (float) (int8_t) b[2 + l];
    }
    if (kv == KV_Q5_0) {
        const uint8_t * b = row + (i / 32) * 22;
        const int c = ((b[6 + l % 16] >> (l < 16 ? 0 : 4)) & 15) | (((b[2 + l / 8] >> (l % 8)) & 1) << 4);
        return h2f_d(ld16(b)) * (float) (c - 16);
    }
    const uint8_t * b = row + (i / 32) * 18;
    return h2f_d(ld16(b)) * (float) (((b[2 + l % 16] >> (l < 16 ? 0 : 4)) & 15) - 8);
}
// One warp stores 32 consecutive numbers (lane l: number i0 + l, i0 a multiple of 32) of a row, rounded to nearest (and
// engine/cpu's kv_store). q8_0: d = max|x| / 127 kept as f16, codes round(x / d) with the unrounded d. q5_0 / q4_0: d = the
// number of largest magnitude, with its sign (the first of equals), / -16 or / -8; codes from 0 up, the middle is 0.
static __device__ __forceinline__ void kv_put32(int kv, uint8_t * row, int i0, float v) {
    const int lane = tlm_lane() & 31;
    if (kv == KV_F16) {
        *(uint16_t *) (row + 2 * (i0 + lane)) = f2h_bits(v);             // (rows are 2-byte aligned)
        return;
    }
    if (kv == KV_F32) { *(float *) (row + 4 * (size_t) (i0 + lane)) = v; return; }
    const float amax = tlm_warp_max<32>(fabsf(v));
    if (kv == KV_Q8_0) {
        uint8_t * b = row + (i0 / 32) * 34;
        const float d = amax / 127.0f, id = d != 0.0f ? 1.0f / d : 0.0f;
        b[2 + lane] = (uint8_t) (int8_t) (int) roundf(v * id);
        if (lane == 0) *(uint16_t *) b = f2h_bits(d);
        return;
    }
    const int first = 32 - (int) tlm_warp_max<32>(fabsf(v) == amax ? (float) (32 - lane) : 0.0f);
    const float mx = tlm_shfl(v, first < 32 ? first : 0);
    const bool q5 = kv == KV_Q5_0;
    const int top = q5 ? 31 : 15;
    const float d = mx / (q5 ? -16.0f : -8.0f), id = d != 0.0f ? 1.0f / d : 0.0f;
    int q = (int) (v * id + (q5 ? 16.5f : 8.5f));
    if (q > top) q = top;
    const int hi = tlm_shfl(q, lane < 16 ? lane + 16 : lane);
    uint8_t * b = row + (i0 / 32) * (q5 ? 22 : 18);
    if (lane < 16) b[(q5 ? 6 : 2) + lane] = (uint8_t) ((q & 15) | ((hi & 15) << 4));
    if (q5) {                                                            // the fifth bits: lane 8 j's sum over its 8 lanes is byte j
        const int bits = tlm_warp_sum<8>(((q >> 4) & 1) << (lane % 8));
        if (lane % 8 == 0) b[2 + lane / 8] = (uint8_t) bits;
    }
    if (lane == 0) *(uint16_t *) b = f2h_bits(d);
}

// ---- the per-lane body of a window product ----
// acc[c] += lane `sub`'s share (of W lanes) of row . x_c over units [u0, u1) (a unit: 32 numbers), for c < n.
// x_c = x + coff[c] (A8g blocks; unit u of the row meets block u of x_c). Weights decoded once per half unit (wdot.cuh's
// Dq) and used for all n columns.
//
// The columns run in fixed groups, [0] [1] [2, 3] [4..7] [8..11] [12..15], each group without branches inside: its
// activation loads are issued together and its products follow, and a group runs only if its first column is < n (a
// branch the whole warp takes alike). A column >= n inside a running group reads column 0's block and its sum is left
// unspecified (callers use acc[c] for c < n only). Column c < n gets exactly the operations it got one column at a time,
// so results are bit-identical to before and across widths; what changes is that a window of n columns waits for about
// 1 + log2(n) rounds of activation loads a unit, not n (a column-by-column `if (c < n)` kept every load behind a branch).
// Each group is a call with constant column bounds (plain unrolled loops, so acc / coff stay in registers).
static_assert(kWinMax == 16, "the column groups assume 16 columns");
#define TLM_WGROUPS(n, F, ...)                                                                                           \
    do {                                                                                                                 \
        F(0, 1, __VA_ARGS__);                                                                                            \
        if ((n) > 1) F(1, 2, __VA_ARGS__);                                                                               \
        if ((n) > 2) F(2, 4, __VA_ARGS__);                                                                               \
        if ((n) > 4) F(4, 8, __VA_ARGS__);                                                                               \
        if ((n) > 8) F(8, 12, __VA_ARGS__);                                                                              \
        if ((n) > 12) F(12, 16, __VA_ARGS__);                                                                            \
    } while (0)
// formats whose half units carry a min term (the K-quants' and Q4_1 / Q5_1's m, 11 registers a column): groups of at
// most 2 columns past the first two, which keeps them out of local memory on sm_120 (ptxas holds a 128- / 256-thread
// block at 128 registers)
#define TLM_WGROUPS2(n, F, ...)                                                                                          \
    do {                                                                                                                 \
        F(0, 1, __VA_ARGS__);                                                                                            \
        if ((n) > 1) F(1, 2, __VA_ARGS__);                                                                               \
        if ((n) > 2) F(2, 4, __VA_ARGS__);                                                                               \
        if ((n) > 4) F(4, 6, __VA_ARGS__);                                                                               \
        if ((n) > 6) F(6, 8, __VA_ARGS__);                                                                               \
        if ((n) > 8) F(8, 10, __VA_ARGS__);                                                                              \
        if ((n) > 10) F(10, 12, __VA_ARGS__);                                                                            \
        if ((n) > 12) F(12, 14, __VA_ARGS__);                                                                            \
        if ((n) > 14) F(14, 16, __VA_ARGS__);                                                                            \
    } while (0)

// block formats with a min term (float formats: none)
template <int T, bool F = IsFloat<T>::v> struct HasMin { static constexpr bool v = W<T>::OFF; };
template <int T> struct HasMin<T, true> { static constexpr bool v = false; };

// column c's offset, or column 0's for c >= n: as integer arithmetic (a select between coff[c] and coff[0] would become a
// select of addresses, a dynamic index, and put coff in local memory)
static __device__ __forceinline__ int wl_off(const int * coff, int c, int n) {
    return coff[0] + ((coff[c] - coff[0]) & -(int) (c < n));
}
template <int T, int C0, int C1>
static __device__ __forceinline__ void wl_cols(const Dq & w0, const Dq & w1, const A8g * x, const int * coff, int u, int n, float * acc) {
#pragma unroll
    for (int c = C0; c < C1; ++c) {
        const A8g & a = x[wl_off(coff, c, n) + u];
        acc[c] = dq_dot<W<T>::OFF>(w0, a, 0, acc[c]);
        acc[c] = dq_dot<W<T>::OFF>(w1, a, 1, acc[c]);
    }
}
template <int C0, int C1>
static __device__ __forceinline__ void wl_cols_f(const float * w, const A8g * x, const int * coff, int u, int n, float * acc) {
#pragma unroll
    for (int c = C0; c < C1; ++c) {
        const A8g & a = x[wl_off(coff, c, n) + u];
        float s = 0.0f;
#pragma unroll
        for (int i = 0; i < 32; ++i) s = tlm_fma(w[i], (float) a.q[i], s);
        acc[c] = tlm_fma(s, a.d, acc[c]);
    }
}
template <int GW, int C0, int C1>
static __device__ __forceinline__ void wred_cols(float * acc) {
#pragma unroll
    for (int c = C0; c < C1; ++c) acc[c] = tlm_warp_sum<GW>(acc[c]);
}
#define TLM_WL_COLS(c0, c1, T) wl_cols<T, c0, c1>(w0, w1, x, coff, u, n, acc)
#define TLM_WL_COLS_F(c0, c1, _) wl_cols_f<c0, c1>(w, x, coff, u, n, acc)
#define TLM_WRED_COLS(c0, c1, GW) wred_cols<GW, c0, c1>(acc)

template <int T, int GW, bool FLOAT = IsFloat<T>::v> struct WLane;
template <int T, int GW> struct WLane<T, GW, false> {
    static __device__ __forceinline__ void run(const uint8_t * row, int u0, int u1, int sub, int n, const A8g * x, const int * coff,
                                               const Tabs & t, float * acc) {
        for (int u = u0 + sub; u < u1; u += GW) {
            const uint8_t * blk = row + (size_t) (u / W<T>::UPB) * W<T>::BYTES;
            const Dq w0 = W<T>::dq(blk, u % W<T>::UPB, 0, t);
            const Dq w1 = W<T>::dq(blk, u % W<T>::UPB, 1, t);
            if constexpr (W<T>::OFF) TLM_WGROUPS2(n, TLM_WL_COLS, T);
            else TLM_WGROUPS(n, TLM_WL_COLS, T);
        }
    }
};
template <int T, int GW> struct WLane<T, GW, true> {
    static __device__ __forceinline__ void run(const uint8_t * row, int u0, int u1, int sub, int n, const A8g * x, const int * coff,
                                               const Tabs &, float * acc) {
        for (int u = u0 + sub; u < u1; u += GW) {
            float w[32];
#pragma unroll
            for (int i = 0; i < 32; ++i) w[i] = wf<T>(row, 32 * u + i);
            TLM_WGROUPS(n, TLM_WL_COLS_F, 0);
        }
    }
};
// the n sums over each group of GW lanes (every lane of the group gets them; columns >= n in a running group: unspecified)
template <int GW>
static __device__ __forceinline__ void wreduce(float * acc, int n) {
    TLM_WGROUPS(n, TLM_WRED_COLS, GW);
}

// ---- two rows at once (wave 8): the same per-lane body for rows a and b, which share every activation load ----
// Row a's sums are exactly WLane's for row a, row b's exactly WLane's for row b (the same lane, unit and column order);
// a lane only reads each activation block once for both, and has both rows' weight loads in flight. Block formats only
// share loads; float formats run the two rows one after the other.
template <int T, int C0, int C1>
static __device__ __forceinline__ void wl_cols2(const Dq & a0, const Dq & a1, const Dq & b0, const Dq & b1, const A8g * x, const int * coff,
                                                int u, int n, float * acc_a, float * acc_b) {
#pragma unroll
    for (int c = C0; c < C1; ++c) {
        const A8g & a = x[wl_off(coff, c, n) + u];
        acc_a[c] = dq_dot<W<T>::OFF>(a0, a, 0, acc_a[c]);
        acc_a[c] = dq_dot<W<T>::OFF>(a1, a, 1, acc_a[c]);
        acc_b[c] = dq_dot<W<T>::OFF>(b0, a, 0, acc_b[c]);
        acc_b[c] = dq_dot<W<T>::OFF>(b1, a, 1, acc_b[c]);
    }
}
template <int GW, int C0, int C1>
static __device__ __forceinline__ void wred_cols2(float * acc_a, float * acc_b) {
#pragma unroll
    for (int c = C0; c < C1; ++c) { acc_a[c] = tlm_warp_sum<GW>(acc_a[c]); acc_b[c] = tlm_warp_sum<GW>(acc_b[c]); }
}
#define TLM_WL_COLS2(c0, c1, T) wl_cols2<T, c0, c1>(a0, a1, b0, b1, x, coff, u, n, acc_a, acc_b)
#define TLM_WRED_COLS2(c0, c1, GW) wred_cols2<GW, c0, c1>(acc_a, acc_b)

template <int T, int GW, bool FLOAT = IsFloat<T>::v> struct WLane2;
template <int T, int GW> struct WLane2<T, GW, false> {
    static __device__ __forceinline__ void run(const uint8_t * ra, const uint8_t * rb, int u0, int u1, int sub, int n, const A8g * x,
                                               const int * coff, const Tabs & t, float * acc_a, float * acc_b) {
        for (int u = u0 + sub; u < u1; u += GW) {
            const size_t bo = (size_t) (u / W<T>::UPB) * W<T>::BYTES;
            const Dq a0 = W<T>::dq(ra + bo, u % W<T>::UPB, 0, t);
            const Dq a1 = W<T>::dq(ra + bo, u % W<T>::UPB, 1, t);
            const Dq b0 = W<T>::dq(rb + bo, u % W<T>::UPB, 0, t);
            const Dq b1 = W<T>::dq(rb + bo, u % W<T>::UPB, 1, t);
            if constexpr (W<T>::OFF) TLM_WGROUPS2(n, TLM_WL_COLS2, T);
            else TLM_WGROUPS(n, TLM_WL_COLS2, T);
        }
    }
};
template <int T, int GW> struct WLane2<T, GW, true> {
    static __device__ __forceinline__ void run(const uint8_t * ra, const uint8_t * rb, int u0, int u1, int sub, int n, const A8g * x,
                                               const int * coff, const Tabs & t, float * acc_a, float * acc_b) {
        WLane<T, GW>::run(ra, u0, u1, sub, n, x, coff, t, acc_a);
        WLane<T, GW>::run(rb, u0, u1, sub, n, x, coff, t, acc_b);
    }
};
template <int GW>
static __device__ __forceinline__ void wreduce2(float * acc_a, float * acc_b, int n) {
    TLM_WGROUPS(n, TLM_WRED_COLS2, GW);
}
// Lane-parallel epilogues: token column `sub`'s sum (acc[sub]; 0 for sub >= kWinMax), read with constant indices only so
// acc stays in registers (a loop over the runtime width would move it to local memory)
static __device__ __forceinline__ float lane_pick(const float * acc, int sub) {
    float v = 0.0f;
#pragma unroll
    for (int c = 0; c < kWinMax; ++c)
        if (c == sub) v = acc[c];
    return v;
}
// code books into shared memory for the formats that have one (call from every thread, then __syncthreads)
template <int T>
static __device__ __forceinline__ Tabs tabs_setup(uint32_t * smem) {
    Tabs t{nullptr};
    if (GridOf<T>::v >= 0) {
        tabs_fill(GridOf<T>::v, smem, (int) threadIdx.x, (int) blockDim.x);
        t.g = smem;
    }
    return t;
}

// A window that holds several conversations' tokens (Engine::set_shared): what each column needs to know. A conversation's columns lie
// together, in order. Null everywhere else: one conversation, whose window starts at column 0 and whose memories come first.
struct ShCols {
    int seq[kWinMax];           // its conversation: its running memories lie seq x stride after the first one's
    int start[kWinMax];         // its conversation's first column, and one past its last
    int end[kWinMax];
    int base[kWinMax];          // its conversation's first row in the context memory (cell = base + position)
};

// DeltaNet's convolution state: row r of the convolution state advanced by a (1..kWinMax) accepted tokens
static __device__ __forceinline__ void gdn_conv_commit_row(float * conv_state, const float * raw, int raw_stride, int kc, int a, int r) {
    // new state[j] = [state, raw 0..a-1][a + j]; in place, ascending j (a source is never left of its target)
    float * st = conv_state + (size_t) r * (kc - 1);
    for (int j = 0; j < kc - 1; ++j) {
        const int src = a + j;
        st[j] = src < kc - 1 ? st[src] : raw[(size_t) (src - (kc - 1)) * raw_stride + r];
    }
}

} // namespace tlm
