// tierlm engine: dot products of weights in each GGUF format with 8-bit activations, on the GPU (our own code).
//
// The unit of work is half a unit: 16 numbers of a weight row against the same 16 of the activation (every format's
// smallest scale group is 8, 16 or 32 numbers, so a half unit never straddles two scales). Each format says how to
// turn a half unit into one shared form, Dq:
//
//     16 signed 8-bit codes (4 words) + d + m:   weight_i = d * code_i + m
//
// so its dot with an 8-bit activation half (codes a_i, scale a.d, a.s = a.d * sum a_i) is
//
//     d * a.d * idot(code, a) + m * a.s          (m is zero for the formats without an offset: W<T>::OFF = false)
//
// The integer dot is exact (dp4a / v_dot4 here, int8 tensor-core tiles in tier T), and the scales are applied after it,
// so tiers P and T share one definition of every format, and a window kernel decodes a weight once for all its columns.
// Formats whose numbers are offset from small integers (Q4_0's q - 8, Q3_K's q - 4, IQ1's grid +- 1/8 ...) are folded
// into signed codes where they fit, so most formats need no m term.
//
// Tables: the 16-entry 4-bit tables (IQ4_NL / IQ4_XS, E2M1 of MXFP4 / NVFP4) are looked up in registers (byte
// selects, gpu.h tlm_lut16): no memory access, so lanes with different indices never serialise. The IQ code books are
// read from shared memory that the kernel fills once (Tabs; tabs_fill); without one (Tabs{nullptr}) they are read
// from the global packed tables, which is the slow path kept for one-off decodes.
//
// W<T>: UPB units a block, BYTES a block, OFF (has an m term), GRID (code book, or -1),
//       dq(block, unit in block, half, tabs) -> Dq,  half(block, unit, half, activation[, tabs]) -> float.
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

// One half unit of weights in the shared form (see the top of the file)
struct Dq {
    int q[4];                   // 16 signed bytes: numbers 0-3, 4-7, 8-11, 12-15 of the half
    float d, m;
};

// An IQ code book in shared memory, expanded to bytes: 2 words a row for the 8-wide books, 1 for the 4-wide ones
struct Tabs { const uint32_t * g; };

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
static __device__ __forceinline__ int4 a_q(const A8g & a, int h) { return *(const int4 *) (a.q + 16 * h); }
static __device__ __forceinline__ float a_s(const A8g & a, int h) { return h ? a.s1 : a.s0; }
static __device__ __forceinline__ int a_i(const int4 & v, int k) { return k == 0 ? v.x : k == 1 ? v.y : k == 2 ? v.z : v.w; }

// ---- byte tricks (4 numbers a word; no carries between bytes in any of them, by the stated ranges) ----
// 4 nibbles (low or high) of 4 bytes, as 4 bytes 0..15
static __device__ __forceinline__ uint32_t nib(uint32_t x, int hi) { return (hi ? x >> 4 : x) & 0x0f0f0f0fu; }
// bytes 0..255-k as signed bytes minus k, for 0 < k <= 128 and every byte + 128 - k <= 255: (x + (128 - k)) ^ 0x80
static __device__ __forceinline__ int sub_bias(uint32_t x, uint32_t k4) { return (int) ((x + (0x80808080u - k4)) ^ 0x80808080u); }
#define TLM_K4(k) (0x01010101u * (uint32_t) (k))
// the 4 two-bit fields of a byte's worth of bits (bits 0-7 of v) into bytes 0..3
static __device__ __forceinline__ uint32_t spread2(uint32_t v) { v &= 0xff; return (v | (v << 6) | (v << 12) | (v << 18)) & 0x03030303u; }
// 4 bits (bits 0-3 of v) into bytes 0..3 as 0 or 1
static __device__ __forceinline__ uint32_t spread1(uint32_t v) { return ((v & 0xf) * 0x00204081u) & 0x01010101u; }
// negate the bytes whose sign bit (bits 0-3 of s) is set; every byte 1..128
static __device__ __forceinline__ int signs4(uint32_t v, uint32_t s) { const uint32_t m = spread1(s); return (int) ((v ^ (m * 0xffu)) + m); }

// ---- 16-entry tables in registers (the format's 16 values as signed bytes, 4 to a word) ----
#define TLM_W4(a, b, c, d) ((uint32_t) (uint8_t) (int8_t) (a) | ((uint32_t) (uint8_t) (int8_t) (b) << 8) | \
                            ((uint32_t) (uint8_t) (int8_t) (c) << 16) | ((uint32_t) (uint8_t) (int8_t) (d) << 24))
static __device__ __forceinline__ int lut_iq4nl(uint32_t idx) {
    return tlm_lut16(idx, TLM_W4(-127, -104, -83, -65), TLM_W4(-49, -35, -22, -10), TLM_W4(1, 13, 25, 38), TLM_W4(53, 69, 89, 113));
}
static __device__ __forceinline__ int lut_fp4(uint32_t idx) {
    return tlm_lut16(idx, TLM_W4(0, 1, 2, 3), TLM_W4(4, 6, 8, 12), TLM_W4(0, -1, -2, -3), TLM_W4(-4, -6, -8, -12));
}

// ---- IQ code books: one packed row (quant.h) expanded to bytes ----
//   IQ2 books: values 8, 25, 43.  IQ1 book: 8 * level + 16 for -1, 0, +1 (biased so +-1 can be added per byte).
//   IQ3_XXS: 4, 12, ..., 52, 62.  IQ3_S: 1, 3, ..., 15.
static __device__ __forceinline__ uint32_t grid_word(int g, uint32_t p) {     // p: 8 bits (2-bit) or 12 bits (3-bit)
    if (grid_wide(g)) {
        const uint32_t x = spread2(p);
        return g == G_IQ1S ? x * 8u + 0x08080808u : x * 17u + 0x08080808u + ((x >> 1) & 0x01010101u);
    }
    const uint32_t x = (p & 7) | (((p >> 3) & 7) << 8) | (((p >> 6) & 7) << 16) | (((p >> 9) & 7) << 24);
    return g == G_IQ3S ? 2u * x + 0x01010101u : 8u * x + 0x04040404u + 2u * ((x >> 2) & (x >> 1) & x & 0x01010101u);
}
static __device__ __forceinline__ uint2 grid8(const Tabs & t, int g, int row) {      // 8-wide books: values 0-3, 4-7
    if (t.g) return ((const uint2 *) t.g)[row];
    const uint32_t p = grid_row(g, row);
    uint2 r;
    r.x = grid_word(g, p);
    r.y = grid_word(g, p >> 8);
    return r;
}
static __device__ __forceinline__ uint32_t grid4(const Tabs & t, int g, int row) {   // 4-wide books
    return t.g ? t.g[row] : grid_word(g, grid_row(g, row));
}
// 32-bit words a code book takes in shared memory (0: none)
static __device__ __host__ __forceinline__ int tabs_words(int g) { return g < 0 ? 0 : grid_rows(g) * (grid_wide(g) ? 2 : 1); }
// Fill shared memory with code book g; thread tid of nthreads. The caller synchronises the block afterwards.
static __device__ __forceinline__ void tabs_fill(int g, uint32_t * smem, int tid, int nthreads) {
    const int rows = grid_rows(g);
    for (int r = tid; r < rows; r += nthreads) {
        const uint32_t p = grid_row(g, r);
        if (grid_wide(g)) { smem[2 * r] = grid_word(g, p); smem[2 * r + 1] = grid_word(g, p >> 8); }
        else smem[r] = grid_word(g, p);
    }
}

template <int T> struct W;

template <> struct W<T_Q8_0> {
    static constexpr int UPB = 1, BYTES = 34, GRID = -1; static constexpr bool OFF = false;
    static __device__ __forceinline__ Dq dq(const uint8_t * b, int, int h, const Tabs &) {
        const uint8_t * q = b + 2 + 16 * h;
        return {{(int) ld32a2(q), (int) ld32a2(q + 4), (int) ld32a2(q + 8), (int) ld32a2(q + 12)}, h2f_d(ld16(b)), 0.0f};
    }
};
template <> struct W<T_Q4_0> {          // q - 8
    static constexpr int UPB = 1, BYTES = 18, GRID = -1; static constexpr bool OFF = false;
    static __device__ __forceinline__ Dq dq(const uint8_t * b, int, int h, const Tabs &) {
        Dq r;
#pragma unroll
        for (int k = 0; k < 4; ++k) r.q[k] = sub_bias(nib(ld32a2(b + 2 + 4 * k), h), TLM_K4(8));
        r.d = h2f_d(ld16(b)); r.m = 0.0f;
        return r;
    }
};
template <> struct W<T_Q4_1> {          // d * q + m
    static constexpr int UPB = 1, BYTES = 20, GRID = -1; static constexpr bool OFF = true;
    static __device__ __forceinline__ Dq dq(const uint8_t * b, int, int h, const Tabs &) {
        Dq r;
#pragma unroll
        for (int k = 0; k < 4; ++k) r.q[k] = (int) nib(*(const uint32_t *) (b + 4 + 4 * k), h);
        r.d = h2f_d(ld16(b)); r.m = h2f_d(ld16(b + 2));
        return r;
    }
};
// 5-bit: bits j..j+3 of qh to bit 4 of bytes 0..3
static __device__ __forceinline__ uint32_t hi5(uint32_t qh, int j) { return spread1(qh >> j) << 4; }
template <> struct W<T_Q5_0> {          // q - 16
    static constexpr int UPB = 1, BYTES = 22, GRID = -1; static constexpr bool OFF = false;
    static __device__ __forceinline__ Dq dq(const uint8_t * b, int, int h, const Tabs &) {
        const uint32_t qh = ld32a2(b + 2);
        Dq r;
#pragma unroll
        for (int k = 0; k < 4; ++k) r.q[k] = sub_bias(nib(ld32a2(b + 6 + 4 * k), h) | hi5(qh, 16 * h + 4 * k), TLM_K4(16));
        r.d = h2f_d(ld16(b)); r.m = 0.0f;
        return r;
    }
};
template <> struct W<T_Q5_1> {
    static constexpr int UPB = 1, BYTES = 24, GRID = -1; static constexpr bool OFF = true;
    static __device__ __forceinline__ Dq dq(const uint8_t * b, int, int h, const Tabs &) {
        const uint32_t qh = *(const uint32_t *) (b + 4);
        Dq r;
#pragma unroll
        for (int k = 0; k < 4; ++k) r.q[k] = (int) (nib(*(const uint32_t *) (b + 8 + 4 * k), h) | hi5(qh, 16 * h + 4 * k));
        r.d = h2f_d(ld16(b)); r.m = h2f_d(ld16(b + 2));
        return r;
    }
};
template <> struct W<T_IQ4_NL> {
    static constexpr int UPB = 1, BYTES = 18, GRID = -1; static constexpr bool OFF = false;
    static __device__ __forceinline__ Dq dq(const uint8_t * b, int, int h, const Tabs &) {
        Dq r;
#pragma unroll
        for (int k = 0; k < 4; ++k) r.q[k] = lut_iq4nl(nib(ld32a2(b + 2 + 4 * k), h));
        r.d = h2f_d(ld16(b)); r.m = 0.0f;
        return r;
    }
};
template <> struct W<T_MXFP4> {
    static constexpr int UPB = 1, BYTES = 17, GRID = -1; static constexpr bool OFF = false;
    static __device__ __forceinline__ Dq dq(const uint8_t * b, int, int h, const Tabs &) {
        Dq r;
#pragma unroll
        for (int k = 0; k < 4; ++k) r.q[k] = lut_fp4(nib(ld32b(b + 1 + 4 * k), h));
        r.d = e8m0_half(b[0]); r.m = 0.0f;
        return r;
    }
};
template <> struct W<T_NVFP4> {         // 64 numbers: 4 groups of 16 with their own scale; unit u = groups 2u, 2u + 1
    static constexpr int UPB = 2, BYTES = 36, GRID = -1; static constexpr bool OFF = false;
    static __device__ __forceinline__ Dq dq(const uint8_t * b, int u, int h, const Tabs &) {
        const int g = 2 * u + h;
        const uint32_t x0 = *(const uint32_t *) (b + 4 + 8 * g), x1 = *(const uint32_t *) (b + 8 + 8 * g);
        // numbers 0..7 of the group: low nibbles; 8..15: high nibbles
        return {{lut_fp4(nib(x0, 0)), lut_fp4(nib(x1, 0)), lut_fp4(nib(x0, 1)), lut_fp4(nib(x1, 1))}, ue4m3_half(b[g]), 0.0f};
    }
};
template <> struct W<T_Q4_K> {
    static constexpr int UPB = 8, BYTES = 144, GRID = -1; static constexpr bool OFF = true;
    static __device__ __forceinline__ Dq dq(const uint8_t * b, int u, int h, const Tabs &) {
        int sc, mn;
        k4_scale_min(u, b + 4, sc, mn);
        const uint8_t * q = b + 16 + 32 * (u / 2) + 16 * h;
        Dq r;
#pragma unroll
        for (int k = 0; k < 4; ++k) r.q[k] = (int) nib(*(const uint32_t *) (q + 4 * k), u & 1);
        r.d = h2f_d(ld16(b)) * (float) sc; r.m = -h2f_d(ld16(b + 2)) * (float) mn;
        return r;
    }
};
template <> struct W<T_Q5_K> {
    static constexpr int UPB = 8, BYTES = 176, GRID = -1; static constexpr bool OFF = true;
    static __device__ __forceinline__ Dq dq(const uint8_t * b, int u, int h, const Tabs &) {
        int sc, mn;
        k4_scale_min(u, b + 4, sc, mn);
        const uint8_t * q = b + 48 + 32 * (u / 2) + 16 * h;
        const uint8_t * qh = b + 16 + 16 * h;
        Dq r;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint32_t hb = (*(const uint32_t *) (qh + 4 * k) >> u) & 0x01010101u;
            r.q[k] = (int) (nib(*(const uint32_t *) (q + 4 * k), u & 1) | (hb << 4));
        }
        r.d = h2f_d(ld16(b)) * (float) sc; r.m = -h2f_d(ld16(b + 2)) * (float) mn;
        return r;
    }
};
template <> struct W<T_Q6_K> {          // q - 32
    static constexpr int UPB = 8, BYTES = 210, GRID = -1; static constexpr bool OFF = false;
    static __device__ __forceinline__ Dq dq(const uint8_t * b, int u, int h, const Tabs &) {
        const int n = u / 4, k = u % 4;
        const uint8_t * ql = b + 64 * n + (k & 1) * 32 + 16 * h;
        const uint8_t * qh = b + 128 + 32 * n + 16 * h;
        const int sh = 2 * k, hi = k >> 1;
        Dq r;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t lo = nib(ld32a2(ql + 4 * j), hi);
            const uint32_t hb = ((ld32a2(qh + 4 * j) >> sh) & 0x03030303u) << 4;
            r.q[j] = sub_bias(lo | hb, TLM_K4(32));
        }
        r.d = h2f_d(ld16(b + 208)) * (float) ((const int8_t *) (b + 192 + 8 * n))[2 * k + h]; r.m = 0.0f;
        return r;
    }
};
template <> struct W<T_IQ4_XS> {
    static constexpr int UPB = 8, BYTES = 136, GRID = -1; static constexpr bool OFF = false;
    static __device__ __forceinline__ Dq dq(const uint8_t * b, int u, int h, const Tabs &) {
        const int ls = ((b[4 + u / 2] >> (4 * (u % 2))) & 0xf) | (((ld16(b + 2) >> (2 * u)) & 3) << 4);
        const uint8_t * q = b + 8 + 16 * u;
        Dq r;
#pragma unroll
        for (int k = 0; k < 4; ++k) r.q[k] = lut_iq4nl(nib(*(const uint32_t *) (q + 4 * k), h));
        r.d = h2f_d(ld16(b)) * (float) (ls - 32); r.m = 0.0f;
        return r;
    }
};
template <> struct W<T_Q2_K> {          // scales[16], qs[64], d, dmin
    static constexpr int UPB = 8, BYTES = 84, GRID = -1; static constexpr bool OFF = true;
    static __device__ __forceinline__ Dq dq(const uint8_t * b, int u, int h, const Tabs &) {
        const int n = u / 4, sh = 2 * (u % 4);
        const uint8_t scb = b[n * 8 + (u % 4) * 2 + h];
        const uint8_t * q = b + 16 + 32 * n + 16 * h;
        Dq r;
#pragma unroll
        for (int k = 0; k < 4; ++k) r.q[k] = (int) ((*(const uint32_t *) (q + 4 * k) >> sh) & 0x03030303u);
        r.d = h2f_d(ld16(b + 80)) * (float) (scb & 0xf); r.m = -h2f_d(ld16(b + 82)) * (float) (scb >> 4);
        return r;
    }
};
template <> struct W<T_Q3_K> {          // hmask[32], qs[64], scales[12], d: code = lo - 4 when the hmask bit is clear
    static constexpr int UPB = 8, BYTES = 110, GRID = -1; static constexpr bool OFF = false;
    static __device__ __forceinline__ Dq dq(const uint8_t * b, int u, int h, const Tabs &) {
        const int n = u / 4, sh = u % 4, is = n * 8 + sh * 2 + h;
        // the 6-bit scale: low 4 bits from scales[is % 8] (nibble is / 8), high 2 bits from scales[8 + is % 4]
        const uint8_t * sb = b + 96;
        const int lo4 = (sb[is % 8] >> (4 * (is / 8))) & 0xf;
        const int hi2 = (sb[8 + is % 4] >> (2 * (is / 4))) & 3;
        const uint8_t * q = b + 32 + 32 * n + 16 * h;
        const uint8_t * hm = b + 16 * h;
        const int bit = n * 4 + sh;
        Dq r;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint32_t lo = (ld32a2(q + 4 * k) >> (2 * sh)) & 0x03030303u;
            const uint32_t m = (ld32a2(hm + 4 * k) >> bit) & 0x01010101u;
            r.q[k] = sub_bias(lo | (m << 2), TLM_K4(4));                   // one dp4a a word
        }
        r.d = h2f_d(ld16(b + 108)) * (float) ((lo4 | (hi2 << 4)) - 32); r.m = 0.0f;
        return r;
    }
};

// ---- i-quants (256 numbers a block); half unit hu = 2u + h covers groups of 8: 2hu, 2hu + 1 ----
template <> struct W<T_IQ2_XXS> {       // d; per 32: 4 row bytes, u32 (4 x 7 sign bits, scale in the top 4)
    static constexpr int UPB = 8, BYTES = 66, GRID = G_IQ2XXS; static constexpr bool OFF = false;
    static __device__ __forceinline__ Dq dq(const uint8_t * b, int u, int h, const Tabs & t) {
        const uint8_t * q = b + 2 + 8 * u;
        const uint32_t a1 = ld32a2(q + 4);
        Dq r;
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int g = 2 * h + j;
            const uint2 w = grid8(t, GRID, q[g]);
            const uint32_t s = (uint32_t) sign7((a1 >> (7 * g)) & 127);
            r.q[2 * j] = signs4(w.x, s); r.q[2 * j + 1] = signs4(w.y, s >> 4);
        }
        r.d = h2f_d(ld16(b)) * (float) (2 * (a1 >> 28) + 1) * 0.125f; r.m = 0.0f;
        return r;
    }
};
template <> struct W<T_IQ2_XS> {        // d; uint16 per 8 (9-bit row, 7 sign bits); 4-bit scales per 16
    static constexpr int UPB = 8, BYTES = 74, GRID = G_IQ2XS; static constexpr bool OFF = false;
    static __device__ __forceinline__ Dq dq(const uint8_t * b, int u, int h, const Tabs & t) {
        const int hu = 2 * u + h;
        Dq r;
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const uint32_t q = ld16(b + 2 + 2 * (2 * hu + j));
            const uint2 w = grid8(t, GRID, q & 511);
            const uint32_t s = (uint32_t) sign7(q >> 9);
            r.q[2 * j] = signs4(w.x, s); r.q[2 * j + 1] = signs4(w.y, s >> 4);
        }
        r.d = h2f_d(ld16(b)) * (float) (2 * ((b[66 + u] >> (4 * h)) & 15) + 1) * 0.125f; r.m = 0.0f;
        return r;
    }
};
template <> struct W<T_IQ2_S> {         // d; row low bytes[32]; sign bytes[32]; row high 2 bits [8]; scales per 16
    static constexpr int UPB = 8, BYTES = 82, GRID = G_IQ2S; static constexpr bool OFF = false;
    static __device__ __forceinline__ Dq dq(const uint8_t * b, int u, int h, const Tabs & t) {
        const int hu = 2 * u + h;
        Dq r;
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int g = 2 * hu + j;
            const uint2 w = grid8(t, GRID, b[2 + g] | (((b[66 + g / 4] >> (2 * (g % 4))) & 3) << 8));
            const uint32_t s = b[34 + g];
            r.q[2 * j] = signs4(w.x, s); r.q[2 * j + 1] = signs4(w.y, s >> 4);
        }
        r.d = h2f_d(ld16(b)) * (float) (2 * ((b[74 + u] >> (4 * h)) & 15) + 1) * 0.125f; r.m = 0.0f;
        return r;
    }
};
template <> struct W<T_IQ3_XXS> {       // d; row bytes[64] (one per 4); per 32: u32 (4 x 7 sign bits, scale on top)
    static constexpr int UPB = 8, BYTES = 98, GRID = G_IQ3XXS; static constexpr bool OFF = false;
    static __device__ __forceinline__ Dq dq(const uint8_t * b, int u, int h, const Tabs & t) {
        const int hu = 2 * u + h;
        const uint32_t a1 = ld32a2(b + 66 + 4 * u);
        Dq r;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint32_t s = (uint32_t) sign7((a1 >> (7 * (2 * h + k / 2))) & 127) >> (4 * (k & 1));
            r.q[k] = signs4(grid4(t, GRID, b[2 + 4 * hu + k]), s);
        }
        r.d = h2f_d(ld16(b)) * (float) (2 * (a1 >> 28) + 1) * 0.25f; r.m = 0.0f;
        return r;
    }
};
template <> struct W<T_IQ3_S> {         // d; row low bytes[64]; row high bits[8]; sign bits[32]; scales per 32
    static constexpr int UPB = 8, BYTES = 110, GRID = G_IQ3S; static constexpr bool OFF = false;
    static __device__ __forceinline__ Dq dq(const uint8_t * b, int u, int h, const Tabs & t) {
        const int hu = 2 * u + h;
        Dq r;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int g4 = 4 * hu + k;
            const int row = b[2 + g4] | (((b[66 + g4 / 8] >> (g4 % 8)) & 1) << 8);
            r.q[k] = signs4(grid4(t, GRID, row), (uint32_t) b[74 + 2 * hu + k / 2] >> (4 * (k & 1)));
        }
        r.d = h2f_d(ld16(b)) * (float) (1 + 2 * ((b[106 + u / 2] >> (4 * (u & 1))) & 15)); r.m = 0.0f;
        return r;
    }
};
// IQ1: value = dl * (level + delta), delta = +-1/8: codes 8 * level +- 1 (all within -9..9), scale dl / 8
template <> struct W<T_IQ1_S> {         // d; row low bytes[32]; per 32: uint16 (4 x 3 row high bits, scale, delta sign)
    static constexpr int UPB = 8, BYTES = 50, GRID = G_IQ1S; static constexpr bool OFF = false;
    static __device__ __forceinline__ Dq dq(const uint8_t * b, int u, int h, const Tabs & t) {
        const uint32_t qh = ld16(b + 34 + 2 * u);
        const uint32_t k4 = qh & 0x8000 ? TLM_K4(17) : TLM_K4(15);       // the book is biased by 16: -16 +- 1
        Dq r;
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int g = 4 * u + 2 * h + j;
            const uint2 w = grid8(t, GRID, b[2 + g] | (((qh >> (3 * (g % 4))) & 7) << 8));
            r.q[2 * j] = sub_bias(w.x, k4); r.q[2 * j + 1] = sub_bias(w.y, k4);
        }
        r.d = h2f_d(ld16(b)) * (float) (2 * ((qh >> 12) & 7) + 1) * 0.125f; r.m = 0.0f;
        return r;
    }
};
template <> struct W<T_IQ1_M> {         // row low bytes[32]; per 8: nibble (3 row high bits, delta sign); scales per 16
    static constexpr int UPB = 8, BYTES = 56, GRID = G_IQ1S; static constexpr bool OFF = false;
    static __device__ __forceinline__ Dq dq(const uint8_t * b, int u, int h, const Tabs & t) {
        const int hu = 2 * u + h;
        const uint32_t qh = b[32 + hu];                                   // low nibble: group 2hu, high: 2hu + 1
        Dq r;
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const uint32_t nb = (qh >> (4 * j)) & 15;
            const uint2 w = grid8(t, GRID, b[2 * hu + j] | ((nb & 7) << 8));
            const uint32_t k4 = nb & 8 ? TLM_K4(17) : TLM_K4(15);
            r.q[2 * j] = sub_bias(w.x, k4); r.q[2 * j + 1] = sub_bias(w.y, k4);
        }
        const uint32_t s0 = ld16(b + 48), s1 = ld16(b + 50), s2 = ld16(b + 52), s3 = ld16(b + 54);
        const uint16_t dh = (uint16_t) ((s0 >> 12) | ((s1 >> 12) << 4) | ((s2 >> 12) << 8) | ((s3 >> 12) << 12));
        const int sc = (ld16(b + 48 + 2 * (hu / 4)) >> (3 * (hu % 4))) & 7;
        r.d = h2f_d(dh) * (float) (2 * sc + 1) * 0.125f; r.m = 0.0f;
        return r;
    }
};

// ---- ternary and 1-/2-bit formats, one scale a block ----
// TQ1_0 trits: byte x holds trits as x * 3^n mod 256 -> (* 3) >> 8. Four bytes with one multiplier at a time
// (16-bit lanes: byte * 81 * 3 < 65536, so even and odd bytes multiply without crossing)
static __device__ __forceinline__ int trits4(uint32_t w, uint32_t p) {
    const uint32_t e = (((w & 0x00ff00ffu) * p & 0x00ff00ffu) * 3u >> 8) & 0x00ff00ffu;
    const uint32_t o = ((((w >> 8) & 0x00ff00ffu) * p & 0x00ff00ffu) * 3u >> 8) & 0x00ff00ffu;
    return sub_bias(e | (o << 8), TLM_K4(1));
}
template <> struct W<T_TQ1_0> {         // qs[48] (5 trits a byte), qh[4] (4 trits a byte), d
    static constexpr int UPB = 8, BYTES = 54, GRID = -1; static constexpr bool OFF = false;
    static __device__ __forceinline__ Dq dq(const uint8_t * b, int u, int h, const Tabs &) {
        const int hu = 2 * u + h;                       // numbers 0-159: 32 bytes x 5; 160-239: 16 x 5; 240-255: 4 x 4
        Dq r;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int n = hu < 10 ? hu >> 1 : hu < 15 ? hu - 10 : k;
            const int off = hu < 10 ? 16 * (hu & 1) + 4 * k : hu < 15 ? 32 + 4 * k : 48;
            r.q[k] = trits4(ld32a2(b + off), n == 0 ? 1u : n == 1 ? 3u : n == 2 ? 9u : n == 3 ? 27u : 81u);
        }
        r.d = h2f_d(ld16(b + 52)); r.m = 0.0f;
        return r;
    }
};
template <> struct W<T_TQ2_0> {         // qs[64] (2 bits a number, 0..2 for -1..1), d
    static constexpr int UPB = 8, BYTES = 66, GRID = -1; static constexpr bool OFF = false;
    static __device__ __forceinline__ Dq dq(const uint8_t * b, int u, int h, const Tabs &) {
        const int hu = 2 * u + h, c = hu >> 3, sh = 2 * ((hu & 7) >> 1);
        const uint8_t * q = b + 32 * c + 16 * (hu & 1);
        Dq r;
#pragma unroll
        for (int k = 0; k < 4; ++k) r.q[k] = sub_bias((ld32a2(q + 4 * k) >> sh) & 0x03030303u, TLM_K4(1));
        r.d = h2f_d(ld16(b + 64)); r.m = 0.0f;
        return r;
    }
};
template <> struct W<T_Q1_0> {          // d, 128 sign bits: +-1
    static constexpr int UPB = 4, BYTES = 18, GRID = -1; static constexpr bool OFF = false;
    static __device__ __forceinline__ Dq dq(const uint8_t * b, int u, int h, const Tabs &) {
        const uint32_t bits = ld16(b + 2 + 2 * (2 * u + h));
        Dq r;
#pragma unroll
        for (int k = 0; k < 4; ++k) r.q[k] = sub_bias(2u * spread1(bits >> (4 * k)), TLM_K4(1));
        r.d = h2f_d(ld16(b)); r.m = 0.0f;
        return r;
    }
};
template <> struct W<T_Q2_0> {          // d, 64 x 2 bits: q - 1 (-1..2)
    static constexpr int UPB = 2, BYTES = 18, GRID = -1; static constexpr bool OFF = false;
    static __device__ __forceinline__ Dq dq(const uint8_t * b, int u, int h, const Tabs &) {
        const uint8_t * q = b + 2 + 4 * (2 * u + h);
        Dq r;
#pragma unroll
        for (int k = 0; k < 4; ++k) r.q[k] = sub_bias(spread2(q[k]), TLM_K4(1));
        r.d = h2f_d(ld16(b)); r.m = 0.0f;
        return r;
    }
};

// Every block format the engine reads, for switch-dispatch: X(T) for each
#define TLM_BLOCK_TYPES(X) X(T_Q8_0) X(T_Q4_0) X(T_Q4_1) X(T_Q5_0) X(T_Q5_1) X(T_IQ4_NL) X(T_MXFP4) X(T_NVFP4) \
                           X(T_Q4_K) X(T_Q5_K) X(T_Q6_K) X(T_IQ4_XS) X(T_Q2_K) X(T_Q3_K) \
                           X(T_IQ2_XXS) X(T_IQ2_XS) X(T_IQ2_S) X(T_IQ3_XXS) X(T_IQ3_S) X(T_IQ1_S) X(T_IQ1_M) \
                           X(T_TQ1_0) X(T_TQ2_0) X(T_Q1_0) X(T_Q2_0)

// The dot of a decoded half unit with the activation's half h, scales after the integer dot, added to acc
template <bool OFF>
static __device__ __forceinline__ float dq_dot(const Dq & w, const A8g & a, int h, float acc) {
    const int4 av = a_q(a, h);
    int s = tlm_dp4a(w.q[0], av.x, 0);
    s = tlm_dp4a(w.q[1], av.y, s);
    s = tlm_dp4a(w.q[2], av.z, s);
    s = tlm_dp4a(w.q[3], av.w, s);
    acc = tlm_fma(w.d * a.d, (float) s, acc);
    if (OFF) acc = tlm_fma(w.m, a_s(a, h), acc);
    return acc;
}

// One half unit against one activation block: with shared-memory code books (t), or the global ones (slow path)
template <int T>
static __device__ __forceinline__ float half_dot(const uint8_t * b, int u, int h, const A8g & a, const Tabs & t) {
    return dq_dot<W<T>::OFF>(W<T>::dq(b, u, h, t), a, h, 0.0f);
}
// The dot of half-unit hu of a row (row: its first block) with activation block a (the activation's block hu / 2)
template <int T>
static __device__ __forceinline__ float row_half(const uint8_t * row, int hu, const A8g & a, const Tabs & t) {
    const int u = hu >> 1;
    return half_dot<T>(row + (size_t) (u / W<T>::UPB) * W<T>::BYTES, u % W<T>::UPB, hu & 1, a, t);
}
template <int T>
static __device__ __forceinline__ float row_half(const uint8_t * row, int hu, const A8g & a) {
    return row_half<T>(row, hu, a, Tabs{nullptr});
}

// 32 floats into an activation block, with the halves' sums: the definition (host, tests) ...
static __device__ __host__ __forceinline__ void a8_quant(const float * x, A8g * dst) {
    float amax = 0.0f;
    for (int i = 0; i < 32; ++i) amax = fmaxf(amax, fabsf(x[i]));
    const float d = amax / 127.0f;
    int s0 = 0, s1 = 0;
    for (int i = 0; i < 32; ++i) {
        const int q = amax == 0.0f ? 0 : (int) roundf(x[i] / d);
        dst->q[i] = (int8_t) q;
        (i < 16 ? s0 : s1) += q;
    }
    dst->d = d; dst->s0 = d * (float) s0; dst->s1 = d * (float) s1; dst->pad = 0.0f;
}
#if !defined(TLM_HOST_EMU)
// ... and the GPU's: 32 lanes (one float each) write one block; equal to a8_quant bit for bit
static __device__ __forceinline__ void a8_store(A8g * dst, float v) {
    const int lane = tlm_lane() & 31;
    const float amax = tlm_warp_max<32>(fabsf(v));
    const float d = amax / 127.0f;
    const int q = amax == 0.0f ? 0 : (int) roundf(v / d);
    dst->q[lane] = (int8_t) q;
    const int s = tlm_warp_sum<16>(q);                    // sums within each half (lanes 0-15, 16-31)
    if (lane == 0) { dst->d = d; dst->s0 = d * (float) s; dst->pad = 0.0f; }
    if (lane == 16) dst->s1 = d * (float) s;
}
#endif

} // namespace tlm
