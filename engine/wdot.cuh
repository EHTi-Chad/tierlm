// tierlm engine: dot products of weights in each GGUF format with 8-bit activations, on the GPU (our own code).
//
// A thread takes half a unit: 16 numbers of a weight row against the same 16 of the activation (every format's
// smallest scale group is 16 or 32 numbers, so a half unit never straddles two scales). The activation is A8 with a
// sum per half (s0, s1) for the formats with an offset (Q4_1, Q4_K ...). Each format: W<T>::UPB units a block,
// W<T>::BYTES bytes a block, and W<T>::half(block, unit in block, half, activation block) -> float.
#pragma once
#include "gpu.h"
#include "quant.h"

namespace tlm {

// The activation block on the GPU: 32 signed bytes (16-byte aligned for two 16-byte loads), scale, the halves' sums.
struct __align__(16) A8g {
    int8_t q[32];
    float d;
    float s0, s1;               // d * sum of q[0..15], d * sum of q[16..31]
    float pad;
};
static_assert(sizeof(A8g) == 48, "A8g is 48 bytes");

#if defined(TLM_HOST_EMU)
static inline float h2f_d(uint16_t h) { return h2f(h); }
#else
static __device__ __forceinline__ float h2f_d(uint16_t h) { return __half2float(*(const __half *) &h); }
#endif
static __device__ __forceinline__ uint16_t ld16(const uint8_t * p) { return *(const uint16_t *) p; }   // 2-byte aligned
static __device__ __forceinline__ uint32_t ld32a2(const uint8_t * p) {                                // 2-byte aligned
    return (uint32_t) ld16(p) | ((uint32_t) ld16(p + 2) << 16);
}
static __device__ __forceinline__ uint32_t ld32b(const uint8_t * p) {                                 // any alignment
    return (uint32_t) p[0] | ((uint32_t) p[1] << 8) | ((uint32_t) p[2] << 16) | ((uint32_t) p[3] << 24);
}
// the activation's 16 bytes of half h as 4 ints
static __device__ __forceinline__ int4 a_q(const A8g & a, int h) { return *(const int4 *) (a.q + 16 * h); }
static __device__ __forceinline__ float a_s(const A8g & a, int h) { return h ? a.s1 : a.s0; }
static __device__ __forceinline__ int a_i(const int4 & v, int k) { return k == 0 ? v.x : k == 1 ? v.y : k == 2 ? v.z : v.w; }

// 4 nibbles (low or high) of 4 bytes, as 4 bytes 0..15
static __device__ __forceinline__ int nib(uint32_t x, int hi) { return (int) ((hi ? x >> 4 : x) & 0x0f0f0f0fu); }
// 4 bytes 0..15 through a 16-entry signed table
static __device__ __forceinline__ int tab4(int x, const int8_t * t) {
    const uint8_t * b = (const uint8_t *) &x;
    return (int) ((uint32_t) (uint8_t) t[b[0]] | ((uint32_t) (uint8_t) t[b[1]] << 8) | ((uint32_t) (uint8_t) t[b[2]] << 16) |
                  ((uint32_t) (uint8_t) t[b[3]] << 24));
}

template <int T> struct W;

template <> struct W<T_Q8_0> {
    static constexpr int UPB = 1, BYTES = 34;
    static __device__ __forceinline__ float half(const uint8_t * b, int, int h, const A8g & a) {
        const uint8_t * q = b + 2 + 16 * h;
        const int4 av = a_q(a, h);
        int s = 0;
        s = tlm_dp4a((int) ld32a2(q + 0), av.x, s);
        s = tlm_dp4a((int) ld32a2(q + 4), av.y, s);
        s = tlm_dp4a((int) ld32a2(q + 8), av.z, s);
        s = tlm_dp4a((int) ld32a2(q + 12), av.w, s);
        return h2f_d(ld16(b)) * a.d * (float) s;
    }
};
template <> struct W<T_Q4_0> {
    static constexpr int UPB = 1, BYTES = 18;
    static __device__ __forceinline__ float half(const uint8_t * b, int, int h, const A8g & a) {
        const int4 av = a_q(a, h);
        int s = 0;
#pragma unroll
        for (int k = 0; k < 4; ++k) s = tlm_dp4a(nib(ld32a2(b + 2 + 4 * k), h), a_i(av, k), s);
        return h2f_d(ld16(b)) * (a.d * (float) s - 8.0f * a_s(a, h));
    }
};
template <> struct W<T_Q4_1> {
    static constexpr int UPB = 1, BYTES = 20;
    static __device__ __forceinline__ float half(const uint8_t * b, int, int h, const A8g & a) {
        const int4 av = a_q(a, h);
        int s = 0;
#pragma unroll
        for (int k = 0; k < 4; ++k) s = tlm_dp4a(nib(*(const uint32_t *) (b + 4 + 4 * k), h), a_i(av, k), s);
        return h2f_d(ld16(b)) * a.d * (float) s + h2f_d(ld16(b + 2)) * a_s(a, h);
    }
};
// 5-bit: the 16 high bits of half h, spread to bit 4 of 4 bytes at a time
static __device__ __forceinline__ int hi5(uint32_t qh, int j) {   // bits j..j+3 of qh -> bit 4 of bytes 0..3
    return (int) ((((qh >> j) & 1) << 4) | (((qh >> (j + 1)) & 1) << 12) | (((qh >> (j + 2)) & 1) << 20) | (((qh >> (j + 3)) & 1) << 28));
}
template <> struct W<T_Q5_0> {
    static constexpr int UPB = 1, BYTES = 22;
    static __device__ __forceinline__ float half(const uint8_t * b, int, int h, const A8g & a) {
        const uint32_t qh = ld32a2(b + 2);
        const int4 av = a_q(a, h);
        int s = 0;
#pragma unroll
        for (int k = 0; k < 4; ++k) s = tlm_dp4a(nib(ld32a2(b + 6 + 4 * k), h) | hi5(qh, 16 * h + 4 * k), a_i(av, k), s);
        return h2f_d(ld16(b)) * (a.d * (float) s - 16.0f * a_s(a, h));
    }
};
template <> struct W<T_Q5_1> {
    static constexpr int UPB = 1, BYTES = 24;
    static __device__ __forceinline__ float half(const uint8_t * b, int, int h, const A8g & a) {
        const uint32_t qh = *(const uint32_t *) (b + 4);
        const int4 av = a_q(a, h);
        int s = 0;
#pragma unroll
        for (int k = 0; k < 4; ++k) s = tlm_dp4a(nib(*(const uint32_t *) (b + 8 + 4 * k), h) | hi5(qh, 16 * h + 4 * k), a_i(av, k), s);
        return h2f_d(ld16(b)) * a.d * (float) s + h2f_d(ld16(b + 2)) * a_s(a, h);
    }
};
template <> struct W<T_IQ4_NL> {
    static constexpr int UPB = 1, BYTES = 18;
    static __device__ __forceinline__ float half(const uint8_t * b, int, int h, const A8g & a) {
        const int4 av = a_q(a, h);
        int s = 0;
#pragma unroll
        for (int k = 0; k < 4; ++k) s = tlm_dp4a(tab4(nib(ld32a2(b + 2 + 4 * k), h), k_iq4nl_d), a_i(av, k), s);
        return h2f_d(ld16(b)) * a.d * (float) s;
    }
};
template <> struct W<T_MXFP4> {
    static constexpr int UPB = 1, BYTES = 17;
    static __device__ __forceinline__ float half(const uint8_t * b, int, int h, const A8g & a) {
        const int4 av = a_q(a, h);
        int s = 0;
#pragma unroll
        for (int k = 0; k < 4; ++k) s = tlm_dp4a(tab4(nib(ld32b(b + 1 + 4 * k), h), k_fp4_d), a_i(av, k), s);
        return e8m0_half(b[0]) * a.d * (float) s;
    }
};
template <> struct W<T_NVFP4> {          // 64 numbers: 4 groups of 16 with their own scale; unit u = groups 2u, 2u + 1
    static constexpr int UPB = 2, BYTES = 36;
    static __device__ __forceinline__ float half(const uint8_t * b, int u, int h, const A8g & a) {
        const int g = 2 * u + h;
        const uint32_t x0 = *(const uint32_t *) (b + 4 + 8 * g), x1 = *(const uint32_t *) (b + 8 + 8 * g);
        const int4 av = a_q(a, h);                     // numbers 0..7 of the group: low nibbles; 8..15: high nibbles
        int s = tlm_dp4a(tab4(nib(x0, 0), k_fp4_d), av.x, 0);
        s = tlm_dp4a(tab4(nib(x1, 0), k_fp4_d), av.y, s);
        s = tlm_dp4a(tab4(nib(x0, 1), k_fp4_d), av.z, s);
        s = tlm_dp4a(tab4(nib(x1, 1), k_fp4_d), av.w, s);
        return ue4m3_half(b[g]) * a.d * (float) s;
    }
};
template <> struct W<T_Q4_K> {
    static constexpr int UPB = 8, BYTES = 144;
    static __device__ __forceinline__ float half(const uint8_t * b, int u, int h, const A8g & a) {
        int sc, mn;
        k4_scale_min(u, b + 4, sc, mn);
        const uint8_t * q = b + 16 + 32 * (u / 2) + 16 * h;
        const int4 av = a_q(a, h);
        int s = 0;
#pragma unroll
        for (int k = 0; k < 4; ++k) s = tlm_dp4a(nib(*(const uint32_t *) (q + 4 * k), u & 1), a_i(av, k), s);
        return h2f_d(ld16(b)) * (float) sc * a.d * (float) s - h2f_d(ld16(b + 2)) * (float) mn * a_s(a, h);
    }
};
template <> struct W<T_Q5_K> {
    static constexpr int UPB = 8, BYTES = 176;
    static __device__ __forceinline__ float half(const uint8_t * b, int u, int h, const A8g & a) {
        int sc, mn;
        k4_scale_min(u, b + 4, sc, mn);
        const uint8_t * q = b + 48 + 32 * (u / 2) + 16 * h;
        const uint8_t * qh = b + 16 + 16 * h;
        const int4 av = a_q(a, h);
        int s = 0;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint32_t hb = (*(const uint32_t *) (qh + 4 * k) >> u) & 0x01010101u;
            s = tlm_dp4a(nib(*(const uint32_t *) (q + 4 * k), u & 1) | (int) (hb << 4), a_i(av, k), s);
        }
        return h2f_d(ld16(b)) * (float) sc * a.d * (float) s - h2f_d(ld16(b + 2)) * (float) mn * a_s(a, h);
    }
};
template <> struct W<T_Q6_K> {
    static constexpr int UPB = 8, BYTES = 210;
    static __device__ __forceinline__ float half(const uint8_t * b, int u, int h, const A8g & a) {
        const int n = u / 4, k = u % 4;
        const uint8_t * ql = b + 64 * n + (k & 1) * 32 + 16 * h;
        const uint8_t * qh = b + 128 + 32 * n + 16 * h;
        const int sh = 2 * k, hi = k >> 1;
        const int sc = ((const int8_t *) (b + 192 + 8 * n))[2 * k + h];
        const int4 av = a_q(a, h);
        int s = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t lo = (uint32_t) nib(ld32a2(ql + 4 * j), hi);
            const uint32_t hb = ((ld32a2(qh + 4 * j) >> sh) & 0x03030303u) << 4;
            const int v = (int) ((lo | hb) + 0x60606060u) ^ (int) 0x80808080u;   // (q - 32) as a signed byte, 4 at once
            s = tlm_dp4a(v, a_i(av, j), s);
        }
        return h2f_d(ld16(b + 208)) * (float) sc * a.d * (float) s;
    }
};
template <> struct W<T_IQ4_XS> {
    static constexpr int UPB = 8, BYTES = 136;
    static __device__ __forceinline__ float half(const uint8_t * b, int u, int h, const A8g & a) {
        const int ls = ((b[4 + u / 2] >> (4 * (u % 2))) & 0xf) | (((ld16(b + 2) >> (2 * u)) & 3) << 4);
        const uint8_t * q = b + 8 + 16 * u;
        const int4 av = a_q(a, h);
        int s = 0;
#pragma unroll
        for (int k = 0; k < 4; ++k) s = tlm_dp4a(tab4(nib(*(const uint32_t *) (q + 4 * k), h), k_iq4nl_d), a_i(av, k), s);
        return h2f_d(ld16(b)) * (float) (ls - 32) * a.d * (float) s;
    }
};
template <> struct W<T_Q2_K> {          // scales[16], qs[64], d, dmin
    static constexpr int UPB = 8, BYTES = 84;
    static __device__ __forceinline__ float half(const uint8_t * b, int u, int h, const A8g & a) {
        const int n = u / 4, sh = 2 * (u % 4);
        const uint8_t scb = b[n * 8 + (u % 4) * 2 + h];
        const uint8_t * q = b + 16 + 32 * n + 16 * h;
        const int4 av = a_q(a, h);
        int s = 0;
#pragma unroll
        for (int k = 0; k < 4; ++k) s = tlm_dp4a((int) ((*(const uint32_t *) (q + 4 * k) >> sh) & 0x03030303u), a_i(av, k), s);
        return h2f_d(ld16(b + 80)) * (float) (scb & 0xf) * a.d * (float) s - h2f_d(ld16(b + 82)) * (float) (scb >> 4) * a_s(a, h);
    }
};
template <> struct W<T_Q3_K> {          // hmask[32], qs[64], scales[12], d
    static constexpr int UPB = 8, BYTES = 110;
    static __device__ __forceinline__ float half(const uint8_t * b, int u, int h, const A8g & a) {
        const int n = u / 4, sh = u % 4, is = n * 8 + sh * 2 + h;
        // the 6-bit scale is: low 4 bits from scales[is % 8] (nibble is / 8), high 2 bits from scales[8 + is % 4]
        const uint8_t * sb = b + 96;
        const int lo4 = (sb[is % 8] >> (4 * (is / 8))) & 0xf;
        const int hi2 = (sb[8 + is % 4] >> (2 * (is / 4))) & 3;
        const int sc = (lo4 | (hi2 << 4)) - 32;
        const uint8_t * q = b + 32 + 32 * n + 16 * h;
        const uint8_t * hm = b + 16 * h;
        const int bit = n * 4 + sh;
        const int4 av = a_q(a, h);
        int s = 0;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint32_t lo = (ld32a2(q + 4 * k) >> (2 * sh)) & 0x03030303u;
            const uint32_t m = (ld32a2(hm + 4 * k) >> bit) & 0x01010101u;       // 1: no subtraction, 0: minus 4
            const uint32_t sub = (m ^ 0x01010101u) * 4;
            s = tlm_dp4a((int) lo, a_i(av, k), s);
            s -= tlm_dp4a((int) sub, a_i(av, k), 0);
        }
        return h2f_d(ld16(b + 108)) * (float) sc * a.d * (float) s;
    }
};

// Every block format the engine reads, for switch-dispatch: X(T) for each
#define TLM_BLOCK_TYPES(X) X(T_Q8_0) X(T_Q4_0) X(T_Q4_1) X(T_Q5_0) X(T_Q5_1) X(T_IQ4_NL) X(T_MXFP4) X(T_NVFP4) \
                           X(T_Q4_K) X(T_Q5_K) X(T_Q6_K) X(T_IQ4_XS) X(T_Q2_K) X(T_Q3_K)

// The dot of half-unit hu of a row (row: its first block) with activation block a (the activation's block hu / 2)
template <int T>
static __device__ __forceinline__ float row_half(const uint8_t * row, int hu, const A8g & a) {
    const int u = hu >> 1;
    return W<T>::half(row + (size_t) (u / W<T>::UPB) * W<T>::BYTES, u % W<T>::UPB, hu & 1, a);
}

#if !defined(TLM_HOST_EMU)
// 32 floats (one a lane) into an activation block, with the halves' sums
static __device__ __forceinline__ void a8_store(A8g * dst, float v) {
    const int lane = threadIdx.x % TLM_WS;
    float amax = fabsf(v);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, o, 32));
    const float d = amax / 127.0f;
    const int q = amax == 0.0f ? 0 : (int) roundf(v / d);
    dst->q[lane] = (int8_t) q;
    int s = q;
#pragma unroll
    for (int o = 8; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffff, s, o, 32);   // sums within each half (lanes 0-15, 16-31)
    if (lane == 0) { dst->d = d; dst->s0 = d * (float) s; dst->pad = 0.0f; }
    if (lane == 16) dst->s1 = d * (float) s;
}

#endif

} // namespace tlm
