// Number formats by our own code: 16-bit floats (half: F16, and BF16) to and from 32-bit, and BF16 to Q8_0.
// A BF16 matrix's rows as Q8_0 blocks (32 numbers: their scale as a half float, then 32 bytes), as the loader reads them: the same bytes as ggml's
// ggml_quantize_chunk, four numbers at a time on any x86-64. TIERLM_OWN_Q8=0: ggml's; =2: ours, every matrix compared with ggml's (says how many differ).
#pragma once
#include <cmath>
#include <cstdint>
#include <cstring>
#if defined(__x86_64__) || defined(_M_X64)
#include <emmintrin.h>
#define TIERLM_Q8_SSE2 1
#endif

namespace tierlm {

inline uint16_t half_of(float f) {                                       // to nearest, ties to even
    uint32_t b;
    std::memcpy(&b, &f, 4);
    const uint32_t sign = (b >> 16) & 0x8000, x = b & 0x7fffffff;
    if (x > 0x7f800000) return (uint16_t)(sign | 0x7e00);
    if (x >= 0x47800000) return (uint16_t)(sign | 0x7c00);
    if (x < 0x38800000) return (uint16_t)(sign | (uint32_t)std::lrintf(std::fabs(f) * 16777216.0f));   // (too small for a whole exponent: steps of 2^-24)
    const uint32_t r = x - 0x38000000, rest = r & 0x1fff;
    uint32_t h = r >> 13;
    if (rest > 0x1000 || (rest == 0x1000 && (h & 1))) ++h;
    return (uint16_t)(sign | h);
}

inline void halves_of(const float* x, uint16_t* o, int64_t n) { for (int64_t i = 0; i < n; ++i) o[i] = half_of(x[i]); }
inline float float_of_half(uint16_t h) {
    const uint32_t sign = (uint32_t)(h & 0x8000) << 16, e = (h >> 10) & 31, m = h & 0x3ff;
    if (e == 0) return (sign ? -1.0f : 1.0f) * (float)m * (1.0f / 16777216.0f);          // (steps of 2^-24)
    const uint32_t b = sign | (e == 31 ? 0x7f800000 | (m ? 0x400000 : 0) : (e + 112) << 23) | m << 13;
    float f;
    std::memcpy(&f, &b, 4);
    return f;
}
inline float float_of_bf16(uint16_t h) { const uint32_t b = (uint32_t)h << 16; float f; std::memcpy(&f, &b, 4); return f; }

inline void bf16_rows_to_q8(const uint16_t* src, int64_t n, uint8_t* dst) {   // n: a multiple of 32
    for (int64_t i = 0; i < n; i += 32, src += 32, dst += 34) {
#if defined(TIERLM_Q8_SSE2)
        const __m128i z = _mm_setzero_si128();
        const __m128 no_sign = _mm_castsi128_ps(_mm_set1_epi32(0x7fffffff));
        __m128 v[8], top = _mm_setzero_ps();
        for (int k = 0; k < 4; ++k) {
            const __m128i a = _mm_loadu_si128((const __m128i*)(src + 8 * k));
            v[2 * k] = _mm_castsi128_ps(_mm_unpacklo_epi16(z, a));
            v[2 * k + 1] = _mm_castsi128_ps(_mm_unpackhi_epi16(z, a));
            top = _mm_max_ps(top, _mm_max_ps(_mm_and_ps(v[2 * k], no_sign), _mm_and_ps(v[2 * k + 1], no_sign)));
        }
        top = _mm_max_ps(top, _mm_movehl_ps(top, top));
        const float big = _mm_cvtss_f32(_mm_max_ss(top, _mm_shuffle_ps(top, top, 1)));
#else
        float v[32], big = 0;
        for (int k = 0; k < 32; ++k) { const uint32_t b = (uint32_t)src[k] << 16; std::memcpy(&v[k], &b, 4); big = std::fabs(v[k]) > big ? std::fabs(v[k]) : big; }
#endif
        const float d = big / 127.0f, inv = d != 0 ? 1.0f / d : 0.0f;
        const uint16_t h = half_of(d);
        std::memcpy(dst, &h, 2);
#if defined(TIERLM_Q8_SSE2)
        // (halves away from zero, as roundf: the largest number under a half added, then cut off)
        const __m128 m = _mm_set1_ps(inv), half = _mm_set1_ps(0.49999997f), sgn = _mm_castsi128_ps(_mm_set1_epi32((int)0x80000000));
        __m128i q[8];
        for (int k = 0; k < 8; ++k) { const __m128 x = _mm_mul_ps(v[k], m); q[k] = _mm_cvttps_epi32(_mm_add_ps(x, _mm_or_ps(half, _mm_and_ps(x, sgn)))); }
        for (int k = 0; k < 2; ++k)
            _mm_storeu_si128((__m128i*)(dst + 2 + 16 * k), _mm_packs_epi16(_mm_packs_epi32(q[4 * k], q[4 * k + 1]), _mm_packs_epi32(q[4 * k + 2], q[4 * k + 3])));
#else
        for (int k = 0; k < 32; ++k) dst[2 + k] = (uint8_t)(int8_t)std::roundf(v[k] * inv);
#endif
    }
}

} // namespace tierlm
