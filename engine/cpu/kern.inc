// tierlm engine, CPU kernels: compiled once per level. Included by kern_<level>.cpp, which defines TLM_KNS (the
// namespace) and one of TLM_K_SCALAR, TLM_K_AVX2, TLM_K_AVX2VNNI, TLM_K_AVX512, TLM_K_AVX512VNNI, and is built with
// that level's compiler flags. Nothing here runs unless kernels() picked this level.
//
// Row product of a block type: every 32 numbers of a weight block ("unit") become 32 small integer codes (signed,
// or unsigned for the formats with a minimum), a float scale for each half (16 numbers) and a minimum for each half.
// Then for each token: integer products of the codes with the token's 8-bit input (exact), times the half scales and
// the input's block scale, summed in float; the minimums times the input's 16-number sums are taken off at the end.
//
// Linkage: this file is compiled with wider instructions than the rest of the program. Everything in it, including
// engine/quant.h's inline functions, has internal linkage (an unnamed namespace), and it uses no std:: templates
// with code of their own, so the linker can never hand an AVX-512 copy of a shared inline function to scalar code.
#include "cpu.h"
#include <cstdint>
#include <cstring>
#include <cmath>
#if !defined(TLM_K_SCALAR)
#include <immintrin.h>
#endif
namespace TLM_KQ { namespace {
#include "../quant.h"
} }
#if defined(TLM_K_AVX512) || defined(TLM_K_AVX512VNNI)
#define TLM_K_512 1
#endif
#if defined(TLM_K_AVX2VNNI) || defined(TLM_K_AVX512VNNI)
#define TLM_K_VNNI 1
#endif

namespace tlm {
namespace cpu {
namespace TLM_KNS {
namespace {
using namespace TLM_KQ::tlm;
template <class X> static inline X mx(X a, X b) { return a > b ? a : b; }
template <class X> static inline X mnn(X a, X b) { return a < b ? a : b; }

struct Tabs {
    float ue4m3h[256], e8m0h[256], e4m3[256];
    Tabs() {
        for (int i = 0; i < 256; ++i) { ue4m3h[i] = ue4m3_half((uint8_t) i); e8m0h[i] = e8m0_half((uint8_t) i); e4m3[i] = f8e4m3((uint8_t) i); }
    }
};
static const Tabs& tabs() { static const Tabs t; return t; }

#if defined(TLM_K_SCALAR)
static inline float hf(uint16_t h) { return h2f(h); }
#else
static inline float hf(uint16_t h) { return _cvtsh_ss(h); }
#endif

static inline void q3k_scales(const uint8_t* sb, int8_t out[16]) {   // Q3_K's 16 six-bit scales, minus 32
    uint32_t aux[4];
    const uint32_t k1 = 0x03030303, k2 = 0x0f0f0f0f;
    memcpy(aux, sb, 12);
    const uint32_t tmp = aux[2];
    aux[2] = ((aux[0] >> 4) & k2) | (((tmp >> 4) & k1) << 4);
    aux[3] = ((aux[1] >> 4) & k2) | (((tmp >> 6) & k1) << 4);
    aux[0] = (aux[0] & k2) | (((tmp >> 0) & k1) << 4);
    aux[1] = (aux[1] & k2) | (((tmp >> 2) & k1) << 4);
    for (int i = 0; i < 16; ++i) out[i] = (int8_t) (((const int8_t*) aux)[i] - 32);
}

// ==================================================================================================================
// cores: hold the per-token sums; unit<SG, MIN>(codes, scale lo, scale hi, min lo, min hi, unit index)
#if defined(TLM_K_SCALAR)
using Codes = const int8_t*;
template <int T> struct Core {
    float acc[T], mn[T];
    const int8_t* q[T]; const float* d[T]; const int16_t* s16[T];
    explicit Core(const ActRow* a) { for (int t = 0; t < T; ++t) { acc[t] = mn[t] = 0; q[t] = a[t].q; d[t] = a[t].d; s16[t] = a[t].s16; } }
    template <bool SG, bool MIN> inline void unit(Codes c, float sl, float sh, float ml, float mh, int u) {
        for (int t = 0; t < T; ++t) {
            const int8_t* x = q[t] + 32 * u;
            int s0 = 0, s1 = 0;
            for (int i = 0; i < 16; ++i) s0 += c[i] * x[i];
            for (int i = 16; i < 32; ++i) s1 += c[i] * x[i];
            acc[t] += (sl * (float) s0 + sh * (float) s1) * d[t][u];
            if (MIN) mn[t] += d[t][u] * (ml * s16[t][2 * u] + mh * s16[t][2 * u + 1]);
        }
    }
    inline void finish(float* const* out, int r) { for (int t = 0; t < T; ++t) out[t][r] = acc[t] - mn[t]; }
};
#else
using Codes = __m256i;
static inline __m256i dot_u8s8_256(__m256i u, __m256i s) {   // 8 lanes: each the sum of 4 products
#if defined(TLM_K_AVX512VNNI)
    return _mm256_dpbusd_epi32(_mm256_setzero_si256(), u, s);
#elif defined(TLM_K_AVX2VNNI)
    return _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), u, s);
#else
    return _mm256_madd_epi16(_mm256_maddubs_epi16(u, s), _mm256_set1_epi16(1));
#endif
}
static inline float hsum256(__m256 v) {
    __m128 a = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    a = _mm_add_ps(a, _mm_movehl_ps(a, a));
    a = _mm_add_ss(a, _mm_movehdup_ps(a));
    return _mm_cvtss_f32(a);
}
#if !defined(TLM_K_512)
template <int T> struct Core {
    __m256 acc[T]; float mn[T];
    const int8_t* q[T]; const float* d[T]; const int16_t* s16[T];
    explicit Core(const ActRow* a) { for (int t = 0; t < T; ++t) { acc[t] = _mm256_setzero_ps(); mn[t] = 0; q[t] = a[t].q; d[t] = a[t].d; s16[t] = a[t].s16; } }
    template <bool SG, bool MIN> inline void unit(__m256i c, float sl, float sh, float ml, float mh, int u) {
        const __m256 ws = _mm256_set_m128(_mm_set1_ps(sh), _mm_set1_ps(sl));
        const __m256i cu = SG ? _mm256_abs_epi8(c) : c;
        for (int t = 0; t < T; ++t) {
            __m256i av = _mm256_loadu_si256((const __m256i*) (q[t] + 32 * u));
            if (SG) av = _mm256_sign_epi8(av, c);
            const __m256i id = dot_u8s8_256(cu, av);
            acc[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(id), _mm256_mul_ps(ws, _mm256_set1_ps(d[t][u])), acc[t]);
            if (MIN) mn[t] += d[t][u] * (ml * s16[t][2 * u] + mh * s16[t][2 * u + 1]);
        }
    }
    inline void finish(float* const* out, int r) { for (int t = 0; t < T; ++t) out[t][r] = hsum256(acc[t]) - mn[t]; }
};
#else
static inline __m512i dot_u8s8_512(__m512i u, __m512i s) {
#if defined(TLM_K_VNNI)
    return _mm512_dpbusd_epi32(_mm512_setzero_si512(), u, s);
#else
    return _mm512_madd_epi16(_mm512_maddubs_epi16(u, s), _mm512_set1_epi16(1));
#endif
}
// Two consecutive units a step in 512 bits: the first is held until its neighbour comes (decoders give units in order).
template <int T> struct Core {
    __m512 acc[T]; float mn[T];
    const int8_t* q[T]; const float* d[T]; const int16_t* s16[T];
    __m256i pc; float psl = 0, psh = 0; int pu = -1; bool psg = false;
    explicit Core(const ActRow* a) { for (int t = 0; t < T; ++t) { acc[t] = _mm512_setzero_ps(); mn[t] = 0; q[t] = a[t].q; d[t] = a[t].d; s16[t] = a[t].s16; } pc = _mm256_setzero_si256(); }
    template <bool SG> inline void pair(__m512i c, __m512 ws, int u0, bool two) {
        const __m512i cu = SG ? _mm512_abs_epi8(c) : c;
        const __mmask64 neg = SG ? _mm512_movepi8_mask(c) : 0;
        for (int t = 0; t < T; ++t) {
            __m512i av = two ? _mm512_loadu_si512((const void*) (q[t] + 32 * u0))
                             : _mm512_zextsi256_si512(_mm256_loadu_si256((const __m256i*) (q[t] + 32 * u0)));
            if (SG) av = _mm512_mask_sub_epi8(av, neg, _mm512_setzero_si512(), av);
            const __m512i id = dot_u8s8_512(cu, av);
            const __m512 da = _mm512_insertf32x8(_mm512_castps256_ps512(_mm256_set1_ps(d[t][u0])), _mm256_set1_ps(two ? d[t][u0 + 1] : 0.0f), 1);
            acc[t] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(id), _mm512_mul_ps(ws, da), acc[t]);
        }
    }
    template <bool SG, bool MIN> inline void unit(__m256i c, float sl, float sh, float ml, float mh, int u) {
        if (MIN) for (int t = 0; t < T; ++t) mn[t] += d[t][u] * (ml * s16[t][2 * u] + mh * s16[t][2 * u + 1]);
        if (pu < 0) { pc = c; psl = sl; psh = sh; pu = u; psg = SG; return; }
        const __m512i c2 = _mm512_inserti64x4(_mm512_castsi256_si512(pc), c, 1);
        const __m512 ws = _mm512_insertf32x8(_mm512_castps256_ps512(_mm256_set_m128(_mm_set1_ps(psh), _mm_set1_ps(psl))),
                                             _mm256_set_m128(_mm_set1_ps(sh), _mm_set1_ps(sl)), 1);
        pair<SG>(c2, ws, pu, true);
        pu = -1;
    }
    inline void finish(float* const* out, int r) {
        if (pu >= 0) {
            const __m512 ws = _mm512_castps256_ps512(_mm256_set_m128(_mm_set1_ps(psh), _mm_set1_ps(psl)));
            const __m512i c1 = _mm512_zextsi256_si512(pc);
            if (psg) pair<true>(c1, _mm512_insertf32x8(ws, _mm256_setzero_ps(), 1), pu, false);
            else pair<false>(c1, _mm512_insertf32x8(ws, _mm256_setzero_ps(), 1), pu, false);
            pu = -1;
        }
        for (int t = 0; t < T; ++t) out[t][r] = _mm512_reduce_add_ps(acc[t]) - mn[t];
    }
};
#endif
#endif

// ==================================================================================================================
// decoders: one weight block -> units, in order. b: the block, u0: index of its first unit in the row.
#if defined(TLM_K_SCALAR)
#define DEC_BEGIN int8_t c[32];
#define UNIT(SG, MIN, sl, sh, ml, mh, u) core.template unit<SG, MIN>(c, sl, sh, ml, mh, u)

static inline void nib16(const uint8_t* p, int8_t* c, int off) { for (int i = 0; i < 16; ++i) { c[i] = (int8_t) ((p[i] & 15) - off); c[i + 16] = (int8_t) ((p[i] >> 4) - off); } }
static inline void nib16_tab(const uint8_t* p, int8_t* c, const int8_t* tab) { for (int i = 0; i < 16; ++i) { c[i] = tab[p[i] & 15]; c[i + 16] = tab[p[i] >> 4]; } }

template <class C> static inline void blk_q4_0(const uint8_t* b, C& core, int u0) { DEC_BEGIN nib16(b + 2, c, 8); const float d = hf(rd16(b)); UNIT(true, false, d, d, 0, 0, u0); }
template <class C> static inline void blk_q4_1(const uint8_t* b, C& core, int u0) { DEC_BEGIN nib16(b + 4, c, 0); const float d = hf(rd16(b)), m = -hf(rd16(b + 2)); UNIT(false, true, d, d, m, m, u0); }
static inline void q5_codes(const uint8_t* b, const uint8_t* qs, int8_t* c, int off) {
    uint32_t qh; memcpy(&qh, b, 4);
    for (int i = 0; i < 16; ++i) { c[i] = (int8_t) (((qs[i] & 15) | ((qh >> i & 1) << 4)) - off); c[i + 16] = (int8_t) (((qs[i] >> 4) | ((qh >> (i + 16) & 1) << 4)) - off); }
}
template <class C> static inline void blk_q5_0(const uint8_t* b, C& core, int u0) { DEC_BEGIN q5_codes(b + 2, b + 6, c, 16); const float d = hf(rd16(b)); UNIT(true, false, d, d, 0, 0, u0); }
template <class C> static inline void blk_q5_1(const uint8_t* b, C& core, int u0) { DEC_BEGIN q5_codes(b + 4, b + 8, c, 0); const float d = hf(rd16(b)), m = -hf(rd16(b + 2)); UNIT(false, true, d, d, m, m, u0); }
template <class C> static inline void blk_q8_0(const uint8_t* b, C& core, int u0) { DEC_BEGIN memcpy(c, b + 2, 32); const float d = hf(rd16(b)); UNIT(true, false, d, d, 0, 0, u0); }
template <class C> static inline void blk_iq4_nl(const uint8_t* b, C& core, int u0) { DEC_BEGIN nib16_tab(b + 2, c, k_iq4nl_h); const float d = hf(rd16(b)); UNIT(true, false, d, d, 0, 0, u0); }
template <class C> static inline void blk_mxfp4(const uint8_t* b, C& core, int u0) { DEC_BEGIN nib16_tab(b + 1, c, k_fp4_h); const float d = tabs().e8m0h[b[0]]; UNIT(true, false, d, d, 0, 0, u0); }
template <class C> static inline void blk_nvfp4(const uint8_t* b, C& core, int u0) {
    DEC_BEGIN
    for (int u = 0; u < 2; ++u) {
        for (int e = 0; e < 32; ++e) { const int sub = 2 * u + e / 16, j = e % 16; const uint8_t x = b[4 + sub * 8 + j % 8]; c[e] = k_fp4_h[j < 8 ? x & 15 : x >> 4]; }
        UNIT(true, false, tabs().ue4m3h[b[2 * u]], tabs().ue4m3h[b[2 * u + 1]], 0, 0, u0 + u);
    }
}
template <class C> static inline void blk_q4_k(const uint8_t* b, C& core, int u0) {
    DEC_BEGIN
    const float d = hf(rd16(b)), dm = hf(rd16(b + 2));
    for (int u = 0; u < 8; ++u) {
        int sc, mn; k4_scale_min(u, b + 4, sc, mn);
        const uint8_t* x = b + 16 + 32 * (u / 2);
        for (int l = 0; l < 32; ++l) c[l] = (int8_t) ((u & 1) ? x[l] >> 4 : x[l] & 15);
        UNIT(false, true, d * sc, d * sc, dm * mn, dm * mn, u0 + u);
    }
}
template <class C> static inline void blk_q5_k(const uint8_t* b, C& core, int u0) {
    DEC_BEGIN
    const float d = hf(rd16(b)), dm = hf(rd16(b + 2));
    for (int u = 0; u < 8; ++u) {
        int sc, mn; k4_scale_min(u, b + 4, sc, mn);
        const uint8_t* x = b + 48 + 32 * (u / 2);
        for (int l = 0; l < 32; ++l) c[l] = (int8_t) (((u & 1) ? x[l] >> 4 : x[l] & 15) | (((b[16 + l] >> u) & 1) << 4));
        UNIT(false, true, d * sc, d * sc, dm * mn, dm * mn, u0 + u);
    }
}
template <class C> static inline void blk_q6_k(const uint8_t* b, C& core, int u0) {
    DEC_BEGIN
    const float d = hf(rd16(b + 208));
    const int8_t* sc = (const int8_t*) (b + 192);
    for (int n = 0; n < 2; ++n) {
        const uint8_t* ql = b + 64 * n, * qh = b + 128 + 32 * n;
        for (int k = 0; k < 4; ++k) {
            for (int l = 0; l < 32; ++l) {
                const int lo = k & 1 ? ql[l + 32] : ql[l];
                const int q = (k < 2 ? lo & 15 : lo >> 4) | (((qh[l] >> (2 * k)) & 3) << 4);
                c[l] = (int8_t) (q - 32);
            }
            UNIT(true, false, d * sc[8 * n + 2 * k], d * sc[8 * n + 2 * k + 1], 0, 0, u0 + 4 * n + k);
        }
    }
}
template <class C> static inline void blk_q2_k(const uint8_t* b, C& core, int u0) {
    DEC_BEGIN
    const float d = hf(rd16(b + 80)), dm = hf(rd16(b + 82));
    for (int n = 0; n < 2; ++n)
        for (int s = 0; s < 4; ++s) {
            const uint8_t* x = b + 16 + 32 * n;
            for (int l = 0; l < 32; ++l) c[l] = (int8_t) ((x[l] >> (2 * s)) & 3);
            const int is = 8 * n + 2 * s;
            UNIT(false, true, d * (b[is] & 15), d * (b[is + 1] & 15), dm * (b[is] >> 4), dm * (b[is + 1] >> 4), u0 + 4 * n + s);
        }
}
template <class C> static inline void blk_q3_k(const uint8_t* b, C& core, int u0) {
    DEC_BEGIN
    const float d = hf(rd16(b + 108));
    int8_t sc[16]; q3k_scales(b + 96, sc);
    for (int n = 0; n < 2; ++n)
        for (int s = 0; s < 4; ++s) {
            const uint8_t* x = b + 32 + 32 * n;
            for (int l = 0; l < 32; ++l) c[l] = (int8_t) (((x[l] >> (2 * s)) & 3) - (((b[l] >> (4 * n + s)) & 1) ? 0 : 4));
            const int is = 8 * n + 2 * s;
            UNIT(true, false, d * sc[is], d * sc[is + 1], 0, 0, u0 + 4 * n + s);
        }
}
template <class C> static inline void blk_iq4_xs(const uint8_t* b, C& core, int u0) {
    DEC_BEGIN
    const float d = hf(rd16(b));
    const uint16_t sh = rd16(b + 2);
    for (int ib = 0; ib < 8; ++ib) {
        const int ls = ((b[4 + ib / 2] >> (4 * (ib % 2))) & 15) | (((sh >> (2 * ib)) & 3) << 4);
        nib16_tab(b + 8 + 16 * ib, c, k_iq4nl_h);
        const float s = d * (float) (ls - 32);
        UNIT(true, false, s, s, 0, 0, u0 + ib);
    }
}
#else   // ---- SIMD decoders (256-bit codes per unit) ----
#define UNIT(SG, MIN, sl, sh, ml, mh, u) core.template unit<SG, MIN>(cv, sl, sh, ml, mh, u)
static inline __m256i m4() { return _mm256_set1_epi8(15); }
static inline __m256i nib16v(const uint8_t* p) {   // 16 bytes: low nibbles -> codes 0..15, high nibbles -> 16..31
    const __m128i x = _mm_loadu_si128((const __m128i*) p);
    const __m128i m = _mm_set1_epi8(15);
    return _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(x, 4), m), _mm_and_si128(x, m));
}
static inline __m256i tab256(const int8_t* t) { const __m128i v = _mm_loadu_si128((const __m128i*) t); return _mm256_set_m128i(v, v); }
static inline __m256i bits32(uint32_t qh) {        // byte i = 0x10 if bit i of qh is set
    const __m256i v = _mm256_set1_epi32((int) qh);
    const __m256i sh = _mm256_setr_epi8(0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3);
    const __m256i bm = _mm256_set1_epi64x((long long) 0x8040201008040201ULL);
    const __m256i x = _mm256_and_si256(_mm256_shuffle_epi8(v, sh), bm);
    return _mm256_and_si256(_mm256_cmpeq_epi8(x, bm), _mm256_set1_epi8(0x10));
}
template <class C> static inline void blk_q4_0(const uint8_t* b, C& core, int u0) { const __m256i cv = _mm256_sub_epi8(nib16v(b + 2), _mm256_set1_epi8(8)); const float d = hf(rd16(b)); UNIT(true, false, d, d, 0, 0, u0); }
template <class C> static inline void blk_q4_1(const uint8_t* b, C& core, int u0) { const __m256i cv = nib16v(b + 4); const float d = hf(rd16(b)), m = -hf(rd16(b + 2)); UNIT(false, true, d, d, m, m, u0); }
template <class C> static inline void blk_q5_0(const uint8_t* b, C& core, int u0) {
    uint32_t qh; memcpy(&qh, b + 2, 4);
    const __m256i cv = _mm256_sub_epi8(_mm256_or_si256(nib16v(b + 6), bits32(qh)), _mm256_set1_epi8(16));
    const float d = hf(rd16(b)); UNIT(true, false, d, d, 0, 0, u0);
}
template <class C> static inline void blk_q5_1(const uint8_t* b, C& core, int u0) {
    uint32_t qh; memcpy(&qh, b + 4, 4);
    const __m256i cv = _mm256_or_si256(nib16v(b + 8), bits32(qh));
    const float d = hf(rd16(b)), m = -hf(rd16(b + 2)); UNIT(false, true, d, d, m, m, u0);
}
template <class C> static inline void blk_q8_0(const uint8_t* b, C& core, int u0) { const __m256i cv = _mm256_loadu_si256((const __m256i*) (b + 2)); const float d = hf(rd16(b)); UNIT(true, false, d, d, 0, 0, u0); }
template <class C> static inline void blk_iq4_nl(const uint8_t* b, C& core, int u0) { const __m256i cv = _mm256_shuffle_epi8(tab256(k_iq4nl_h), nib16v(b + 2)); const float d = hf(rd16(b)); UNIT(true, false, d, d, 0, 0, u0); }
template <class C> static inline void blk_mxfp4(const uint8_t* b, C& core, int u0) { const __m256i cv = _mm256_shuffle_epi8(tab256(k_fp4_h), nib16v(b + 1)); const float d = tabs().e8m0h[b[0]]; UNIT(true, false, d, d, 0, 0, u0); }
template <class C> static inline void blk_nvfp4(const uint8_t* b, C& core, int u0) {
    const __m256i tab = tab256(k_fp4_h);
    const __m128i m = _mm_set1_epi8(15);
    const float* t = tabs().ue4m3h;
    for (int u = 0; u < 2; ++u) {
        const __m128i x = _mm_loadu_si128((const __m128i*) (b + 4 + 16 * u));
        const __m128i lo = _mm_and_si128(x, m), hi = _mm_and_si128(_mm_srli_epi16(x, 4), m);
        const __m256i cv = _mm256_shuffle_epi8(tab, _mm256_set_m128i(_mm_unpackhi_epi64(lo, hi), _mm_unpacklo_epi64(lo, hi)));
        UNIT(true, false, t[b[2 * u]], t[b[2 * u + 1]], 0, 0, u0 + u);
    }
}
template <class C> static inline void blk_q4_k(const uint8_t* b, C& core, int u0) {
    const float d = hf(rd16(b)), dm = hf(rd16(b + 2));
    for (int j = 0; j < 4; ++j) {
        const __m256i x = _mm256_loadu_si256((const __m256i*) (b + 16 + 32 * j));
        int sc, mn;
        k4_scale_min(2 * j, b + 4, sc, mn);
        { const __m256i cv = _mm256_and_si256(x, m4()); UNIT(false, true, d * sc, d * sc, dm * mn, dm * mn, u0 + 2 * j); }
        k4_scale_min(2 * j + 1, b + 4, sc, mn);
        { const __m256i cv = _mm256_and_si256(_mm256_srli_epi16(x, 4), m4()); UNIT(false, true, d * sc, d * sc, dm * mn, dm * mn, u0 + 2 * j + 1); }
    }
}
template <class C> static inline void blk_q5_k(const uint8_t* b, C& core, int u0) {
    const float d = hf(rd16(b)), dm = hf(rd16(b + 2));
    const __m256i qh = _mm256_loadu_si256((const __m256i*) (b + 16));
    const __m256i one = _mm256_set1_epi8(1);
    for (int j = 0; j < 4; ++j) {
        const __m256i x = _mm256_loadu_si256((const __m256i*) (b + 48 + 32 * j));
        int sc, mn;
        const int u = 2 * j;
        k4_scale_min(u, b + 4, sc, mn);
        {
            const __m256i hb = _mm256_slli_epi16(_mm256_and_si256(_mm256_srl_epi16(qh, _mm_cvtsi32_si128(u)), one), 4);
            const __m256i cv = _mm256_or_si256(_mm256_and_si256(x, m4()), hb);
            UNIT(false, true, d * sc, d * sc, dm * mn, dm * mn, u0 + u);
        }
        k4_scale_min(u + 1, b + 4, sc, mn);
        {
            const __m256i hb = _mm256_slli_epi16(_mm256_and_si256(_mm256_srl_epi16(qh, _mm_cvtsi32_si128(u + 1)), one), 4);
            const __m256i cv = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(x, 4), m4()), hb);
            UNIT(false, true, d * sc, d * sc, dm * mn, dm * mn, u0 + u + 1);
        }
    }
}
template <class C> static inline void blk_q6_k(const uint8_t* b, C& core, int u0) {
    const float d = hf(rd16(b + 208));
    const int8_t* sc = (const int8_t*) (b + 192);
    const __m256i m30 = _mm256_set1_epi8(0x30), k32 = _mm256_set1_epi8(32);
    for (int n = 0; n < 2; ++n) {
        const __m256i l0 = _mm256_loadu_si256((const __m256i*) (b + 64 * n));
        const __m256i l1 = _mm256_loadu_si256((const __m256i*) (b + 64 * n + 32));
        const __m256i qh = _mm256_loadu_si256((const __m256i*) (b + 128 + 32 * n));
        const int8_t* s = sc + 8 * n;
        { const __m256i cv = _mm256_sub_epi8(_mm256_or_si256(_mm256_and_si256(l0, m4()), _mm256_and_si256(_mm256_slli_epi16(qh, 4), m30)), k32); UNIT(true, false, d * s[0], d * s[1], 0, 0, u0 + 4 * n); }
        { const __m256i cv = _mm256_sub_epi8(_mm256_or_si256(_mm256_and_si256(l1, m4()), _mm256_and_si256(_mm256_slli_epi16(qh, 2), m30)), k32); UNIT(true, false, d * s[2], d * s[3], 0, 0, u0 + 4 * n + 1); }
        { const __m256i cv = _mm256_sub_epi8(_mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(l0, 4), m4()), _mm256_and_si256(qh, m30)), k32); UNIT(true, false, d * s[4], d * s[5], 0, 0, u0 + 4 * n + 2); }
        { const __m256i cv = _mm256_sub_epi8(_mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(l1, 4), m4()), _mm256_and_si256(_mm256_srli_epi16(qh, 2), m30)), k32); UNIT(true, false, d * s[6], d * s[7], 0, 0, u0 + 4 * n + 3); }
    }
}
template <class C> static inline void blk_q2_k(const uint8_t* b, C& core, int u0) {
    const float d = hf(rd16(b + 80)), dm = hf(rd16(b + 82));
    const __m256i m3 = _mm256_set1_epi8(3);
    for (int n = 0; n < 2; ++n) {
        const __m256i x = _mm256_loadu_si256((const __m256i*) (b + 16 + 32 * n));
        for (int s = 0; s < 4; ++s) {
            const __m256i cv = _mm256_and_si256(_mm256_srl_epi16(x, _mm_cvtsi32_si128(2 * s)), m3);
            const int is = 8 * n + 2 * s;
            UNIT(false, true, d * (b[is] & 15), d * (b[is + 1] & 15), dm * (b[is] >> 4), dm * (b[is + 1] >> 4), u0 + 4 * n + s);
        }
    }
}
template <class C> static inline void blk_q3_k(const uint8_t* b, C& core, int u0) {
    const float d = hf(rd16(b + 108));
    int8_t sc[16]; q3k_scales(b + 96, sc);
    const __m256i m3 = _mm256_set1_epi8(3), one = _mm256_set1_epi8(1), k4 = _mm256_set1_epi8(4);
    const __m256i hm = _mm256_loadu_si256((const __m256i*) b);
    for (int n = 0; n < 2; ++n) {
        const __m256i x = _mm256_loadu_si256((const __m256i*) (b + 32 + 32 * n));
        for (int s = 0; s < 4; ++s) {
            const __m256i lo = _mm256_and_si256(_mm256_srl_epi16(x, _mm_cvtsi32_si128(2 * s)), m3);
            const __m256i hb = _mm256_slli_epi16(_mm256_and_si256(_mm256_srl_epi16(hm, _mm_cvtsi32_si128(4 * n + s)), one), 2);
            const __m256i cv = _mm256_sub_epi8(_mm256_or_si256(lo, hb), k4);
            const int is = 8 * n + 2 * s;
            UNIT(true, false, d * sc[is], d * sc[is + 1], 0, 0, u0 + 4 * n + s);
        }
    }
}
template <class C> static inline void blk_iq4_xs(const uint8_t* b, C& core, int u0) {
    const float d = hf(rd16(b));
    const uint16_t sh = rd16(b + 2);
    const __m256i tab = tab256(k_iq4nl_h);
    for (int ib = 0; ib < 8; ++ib) {
        const int ls = ((b[4 + ib / 2] >> (4 * (ib % 2))) & 15) | (((sh >> (2 * ib)) & 3) << 4);
        const __m256i cv = _mm256_shuffle_epi8(tab, nib16v(b + 8 + 16 * ib));
        const float s = d * (float) (ls - 32);
        UNIT(true, false, s, s, 0, 0, u0 + ib);
    }
}
#endif

// ==================================================================================================================
// rows
template <int T, void (*BLK)(const uint8_t*, Core<T>&, int)>
static void rows_blk_t(int blk, int bytes, const uint8_t* w, size_t rs, int nrows, int n, const ActRow* a, float* const* out) {
    const int nb = n / blk, upb = blk / 32;
    for (int r = 0; r < nrows; ++r) {
        const uint8_t* row = w + (size_t) r * rs;
#if !defined(TLM_K_SCALAR)
        if (r + 1 < nrows) for (int o = 0; o < 4; ++o) _mm_prefetch((const char*) (row + rs) + 64 * o, _MM_HINT_T0);
#endif
        Core<T> core(a);
        for (int i = 0; i < nb; ++i) BLK(row + (size_t) i * bytes, core, i * upb);
        core.finish(out, r);
    }
}

// float weights: F32, F16, BF16, F8_E4M3 times the float input
template <int T>
static void rows_float_t(int type, const uint8_t* w, size_t rs, int nrows, int n, const ActRow* a, float* const* out) {
    for (int r = 0; r < nrows; ++r) {
        const uint8_t* row = w + (size_t) r * rs;
        float acc[T];
        for (int t = 0; t < T; ++t) acc[t] = 0;
        int i = 0;
#if defined(TLM_K_512)
        __m512 v[T];
        for (int t = 0; t < T; ++t) v[t] = _mm512_setzero_ps();
        for (; i + 16 <= n && type != T_F8_E4M3; i += 16) {
            __m512 wf;
            if (type == T_F32) wf = _mm512_loadu_ps((const float*) row + i);
            else if (type == T_F16) wf = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*) (row + 2 * i)));
            else wf = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*) (row + 2 * i))), 16));
            for (int t = 0; t < T; ++t) v[t] = _mm512_fmadd_ps(wf, _mm512_loadu_ps(a[t].x + i), v[t]);
        }
        for (int t = 0; t < T; ++t) acc[t] = _mm512_reduce_add_ps(v[t]);
#elif !defined(TLM_K_SCALAR)
        __m256 v[T];
        for (int t = 0; t < T; ++t) v[t] = _mm256_setzero_ps();
        for (; i + 8 <= n && type != T_F8_E4M3; i += 8) {
            __m256 wf;
            if (type == T_F32) wf = _mm256_loadu_ps((const float*) row + i);
            else if (type == T_F16) wf = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (row + 2 * i)));
            else wf = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i*) (row + 2 * i))), 16));
            for (int t = 0; t < T; ++t) v[t] = _mm256_fmadd_ps(wf, _mm256_loadu_ps(a[t].x + i), v[t]);
        }
        for (int t = 0; t < T; ++t) acc[t] = hsum256(v[t]);
#endif
        const float* e4 = tabs().e4m3;
        for (; i < n; ++i) {
            float wf;
            switch (type) {
                case T_F32: memcpy(&wf, row + 4 * i, 4); break;
                case T_F16: wf = hf(rd16(row + 2 * i)); break;
                case T_BF16: wf = bf2f(rd16(row + 2 * i)); break;
                default: wf = e4[row[i]]; break;
            }
            for (int t = 0; t < T; ++t) acc[t] += wf * a[t].x[i];
        }
        for (int t = 0; t < T; ++t) out[t][r] = acc[t];
    }
}

template <int T>
static void rows_t(int type, const uint8_t* w, size_t rs, int nrows, int n, const ActRow* a, float* const* out) {
    switch (type) {
#define B(TY, F) case TY: rows_blk_t<T, F<Core<T>>>(type_info(TY).blk, type_info(TY).bytes, w, rs, nrows, n, a, out); return;
        B(T_Q4_0, blk_q4_0) B(T_Q4_1, blk_q4_1) B(T_Q5_0, blk_q5_0) B(T_Q5_1, blk_q5_1) B(T_Q8_0, blk_q8_0)
        B(T_Q2_K, blk_q2_k) B(T_Q3_K, blk_q3_k) B(T_Q4_K, blk_q4_k) B(T_Q5_K, blk_q5_k) B(T_Q6_K, blk_q6_k)
        B(T_IQ4_NL, blk_iq4_nl) B(T_IQ4_XS, blk_iq4_xs) B(T_MXFP4, blk_mxfp4) B(T_NVFP4, blk_nvfp4)
#undef B
        case T_F32: case T_F16: case T_BF16: case T_F8_E4M3: rows_float_t<T>(type, w, rs, nrows, n, a, out); return;
        default: return;
    }
}

static bool k_type_ok(int type) {
    switch (type) {
        case T_Q4_0: case T_Q4_1: case T_Q5_0: case T_Q5_1: case T_Q8_0: case T_Q2_K: case T_Q3_K: case T_Q4_K:
        case T_Q5_K: case T_Q6_K: case T_IQ4_NL: case T_IQ4_XS: case T_MXFP4: case T_NVFP4:
        case T_F32: case T_F16: case T_BF16: case T_F8_E4M3: return true;
        default: return false;
    }
}

static void k_rows(int type, const uint8_t* w, size_t rs, int nrows, int n, const ActRow* a, int ntok, float* const* out) {
    switch (ntok) {
        case 1: rows_t<1>(type, w, rs, nrows, n, a, out); break;
        case 2: rows_t<2>(type, w, rs, nrows, n, a, out); break;
        case 3: rows_t<3>(type, w, rs, nrows, n, a, out); break;
        default: rows_t<4>(type, w, rs, nrows, n, a, out); break;
    }
}

// ==================================================================================================================
// attention tile
static inline float vdot(const float* a, const float* b, int n) {
    int i = 0;
    float s = 0;
#if defined(TLM_K_512)
    __m512 v = _mm512_setzero_ps();
    for (; i + 16 <= n; i += 16) v = _mm512_fmadd_ps(_mm512_loadu_ps(a + i), _mm512_loadu_ps(b + i), v);
    s = _mm512_reduce_add_ps(v);
#elif !defined(TLM_K_SCALAR)
    __m256 v = _mm256_setzero_ps();
    for (; i + 8 <= n; i += 8) v = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), v);
    s = hsum256(v);
#endif
    for (; i < n; ++i) s += a[i] * b[i];
    return s;
}
static inline void vaxpy(float* y, float a, const float* x, int n) {   // y += a x
    int i = 0;
#if defined(TLM_K_512)
    const __m512 av = _mm512_set1_ps(a);
    for (; i + 16 <= n; i += 16) _mm512_storeu_ps(y + i, _mm512_fmadd_ps(av, _mm512_loadu_ps(x + i), _mm512_loadu_ps(y + i)));
#elif !defined(TLM_K_SCALAR)
    const __m256 av = _mm256_set1_ps(a);
    for (; i + 8 <= n; i += 8) _mm256_storeu_ps(y + i, _mm256_fmadd_ps(av, _mm256_loadu_ps(x + i), _mm256_loadu_ps(y + i)));
#endif
    for (; i < n; ++i) y[i] += a * x[i];
}
static inline void vscale(float* y, float a, int n) { for (int i = 0; i < n; ++i) y[i] *= a; }
// one cache row (hd numbers) as floats; F32 rows are used in place
static inline const float* kv_row(int type, const uint8_t* p, int hd, float* buf) {
    if (type == T_F32) return (const float*) p;
    int i = 0;
    if (type == T_F16) {
#if defined(TLM_K_512)
        for (; i + 16 <= hd; i += 16) _mm512_storeu_ps(buf + i, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*) (p + 2 * i))));
#elif !defined(TLM_K_SCALAR)
        for (; i + 8 <= hd; i += 8) _mm256_storeu_ps(buf + i, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (p + 2 * i))));
#endif
        for (; i < hd; ++i) buf[i] = hf(rd16(p + 2 * i));
        return buf;
    }
    // Q8_0: blocks of 32 (34 bytes)
    for (int b = 0; b < hd / 32; ++b) {
        const uint8_t* blk = p + 34 * b;
        const float d = hf(rd16(blk));
#if defined(TLM_K_512)
        const __m512 dv = _mm512_set1_ps(d);
        for (int j = 0; j < 32; j += 16)
            _mm512_storeu_ps(buf + 32 * b + j, _mm512_mul_ps(dv, _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i*) (blk + 2 + j))))));
#elif !defined(TLM_K_SCALAR)
        const __m256 dv = _mm256_set1_ps(d);
        for (int j = 0; j < 32; j += 8)
            _mm256_storeu_ps(buf + 32 * b + j, _mm256_mul_ps(dv, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i*) (blk + 2 + j))))));
#else
        for (int j = 0; j < 32; ++j) buf[32 * b + j] = d * (float) (int8_t) blk[2 + j];
#endif
    }
    return buf;
}

static void k_attn_tile(const AttnTile& tl) {
    const AttnParams& p = *tl.p;
    const KvCache& kv = *tl.kv;
    const int nq = tl.nq, hk = p.hd_k, hv = p.hd_v;
    constexpr int TB = kAttnStep;                           // positions a step
    float* sc = tl.scratch;                                 // [nq][TB], then a key row and a value row
    float* kbuf = sc + (size_t) nq * TB;
    float* vbuf = kbuf + hk + 16;
    for (int i = 0; i < nq; ++i) { tl.m[i] = -INFINITY; tl.l[i] = 0; }
    for (size_t i = 0; i < (size_t) nq * hv; ++i) tl.acc[i] = 0.0f;
    const float cap = p.softcap;
    for (int s0 = tl.s0; s0 < tl.s1; s0 += TB) {
        const int nb = mnn(TB, tl.s1 - s0), pos0 = tl.pos0 + (s0 - tl.s0);
        bool any = false;
        for (int j = 0; j < nb; ++j) {
            const int pos = pos0 + j;
            bool need = false;
            for (int i = 0; i < nq; ++i) need |= pos >= tl.lo[i] && pos <= tl.hi[i];
            if (!need) { for (int i = 0; i < nq; ++i) sc[i * TB + j] = -INFINITY; continue; }
            any = true;
            const float* kr = kv_row(kv.type, kv.k + (size_t) (s0 + j) * kv.k_row + (size_t) tl.kvh * kv.k_head, hk, kbuf);
            for (int i = 0; i < nq; ++i) {
                if (pos < tl.lo[i] || pos > tl.hi[i]) { sc[i * TB + j] = -INFINITY; continue; }
                float s = vdot(tl.q[i], kr, hk);
                if (cap > 0) s = cap * tanhf(s / cap);
                sc[i * TB + j] = s;
            }
        }
        if (!any) continue;
        for (int i = 0; i < nq; ++i) {
            float* si = sc + i * TB;
            float bm = -INFINITY;
            for (int j = 0; j < nb; ++j) bm = mx(bm, si[j]);
            if (bm == -INFINITY) continue;
            const float nm = mx(tl.m[i], bm);
            if (tl.m[i] != -INFINITY && nm != tl.m[i]) {
                const float f = expf(tl.m[i] - nm);
                tl.l[i] *= f;
                vscale(tl.acc + (size_t) i * hv, f, hv);
            }
            tl.m[i] = nm;
            float sum = 0;
            for (int j = 0; j < nb; ++j) { const float e = si[j] == -INFINITY ? 0.0f : expf(si[j] - nm); si[j] = e; sum += e; }
            tl.l[i] += sum;
        }
        for (int j = 0; j < nb; ++j) {
            bool need = false;
            for (int i = 0; i < nq; ++i) need |= sc[i * TB + j] > 0 && tl.m[i] != -INFINITY;
            if (!need) continue;
            const float* vr = kv_row(kv.type, kv.v + (size_t) (s0 + j) * kv.v_row + (size_t) tl.kvh * kv.v_head, hv, vbuf);
            for (int i = 0; i < nq; ++i) {
                const float e = sc[i * TB + j];
                if (e > 0 && tl.m[i] != -INFINITY) vaxpy(tl.acc + (size_t) i * hv, e, vr, hv);
            }
        }
    }
}

} // namespace

const Kernels& table() {
    static const Kernels k = {k_rows, k_type_ok, k_attn_tile};
    return k;
}

} // namespace TLM_KNS
} // namespace cpu
} // namespace tlm
