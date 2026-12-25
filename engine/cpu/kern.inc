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
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <cmath>
#if !defined(TLM_K_SCALAR) || defined(__SSE2__) || defined(_M_X64)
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
#if defined(__x86_64__) || defined(_M_X64)
// (quant.h's put a number together a byte at a time, and MSVC leaves it so: one load here)
static inline uint16_t rd16(const uint8_t* p) { uint16_t v; memcpy(&v, p, 2); return v; }
static inline uint32_t rd32(const uint8_t* p) { uint32_t v; memcpy(&v, p, 4); return v; }
#endif
template <class X> static inline X mx(X a, X b) { return a > b ? a : b; }
template <class X> static inline X mnn(X a, X b) { return a < b ? a : b; }

struct Tabs {
    float ue4m3h[256], e8m0h[256], e4m3[256];
    uint16_t iq4p[256], fp4p[256];                      // a byte -> its two 4-bit codes looked up (low code in the low byte)
    Tabs() {
        for (int i = 0; i < 256; ++i) { ue4m3h[i] = ue4m3_half((uint8_t) i); e8m0h[i] = e8m0_half((uint8_t) i); e4m3[i] = f8e4m3((uint8_t) i); }
        for (int i = 0; i < 256; ++i) {
            iq4p[i] = (uint16_t) ((uint8_t) k_iq4nl_h[i & 15] | (uint8_t) k_iq4nl_h[i >> 4] << 8);
            fp4p[i] = (uint16_t) ((uint8_t) k_fp4_h[i & 15] | (uint8_t) k_fp4_h[i >> 4] << 8);
        }
    }
};
static const Tabs g_tabs;                               // (built at load time; no guard check per call)
static inline const Tabs& tabs() { return g_tabs; }

#if defined(TLM_K_SCALAR)
static inline float hf(uint16_t h) { return h2f(h); }
#else
static inline float hf(uint16_t h) { return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(h))); }   // (F16C; MSVC has no _cvtsh_ss)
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
// cores: hold the per-token sums.
//   unit<SG, MIN>(codes, scale lo, scale hi, min lo, min hi, u): one unit; MIN: a minimum per unit (Q4_1, Q5_1)
//   min8(m, u0): minimums of 8 units (one per unit; Q4_K, Q5_K); min16(m, u0): one per 16 numbers (Q2_K)
// The input-side numbers each needs are precomputed per input (ActRow::d8, ds, ds16), so a token costs a load, the
// integer product, a conversion, a multiply and an add per unit.
#if defined(TLM_K_SCALAR)
using Codes = const int8_t*;
template <int T> struct Core {
    float acc[T], mn[T];
    const ActRow* a;
    explicit Core(const ActRow* a_) : a(a_) { for (int t = 0; t < T; ++t) acc[t] = mn[t] = 0; }
    template <bool SG, bool MIN> inline void unit(Codes c, float sl, float sh, float ml, float mh, int u) {
        for (int t = 0; t < T; ++t) {
            const int8_t* x = a[t].q + 32 * u;
            int s0 = 0, s1 = 0;
            for (int i = 0; i < 16; ++i) s0 += c[i] * x[i];
            for (int i = 16; i < 32; ++i) s1 += c[i] * x[i];
            acc[t] += (sl * (float) s0 + sh * (float) s1) * a[t].d[u];
            if (MIN) mn[t] += ml * a[t].ds16[2 * u] + mh * a[t].ds16[2 * u + 1];
        }
    }
    inline void min8(const float* m, int u0) { for (int t = 0; t < T; ++t) for (int i = 0; i < 8; ++i) mn[t] += m[i] * a[t].ds[u0 + i]; }
    inline void min16(const float* m, int u0) { for (int t = 0; t < T; ++t) for (int i = 0; i < 16; ++i) mn[t] += m[i] * a[t].ds16[2 * u0 + i]; }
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
    __m128 x = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    x = _mm_add_ps(x, _mm_movehl_ps(x, x));
    x = _mm_add_ss(x, _mm_movehdup_ps(x));
    return _mm_cvtss_f32(x);
}
static inline __m256 scales2(float sl, float sh) {   // 4 lanes sl (numbers 0-15), 4 lanes sh (16-31)
    return _mm256_set_m128(_mm_set1_ps(sh), _mm_set1_ps(sl));
}
template <int T> struct MinAcc {                      // shared by the 256 and 512 cores
    __m256 mv[T];
    const ActRow* a;
    void init(const ActRow* a_) { a = a_; for (int t = 0; t < T; ++t) mv[t] = _mm256_setzero_ps(); }
    inline void min8(const float* m, int u0) {
        const __m256 w = _mm256_loadu_ps(m);
        for (int t = 0; t < T; ++t) mv[t] = _mm256_fmadd_ps(w, _mm256_loadu_ps(a[t].ds + u0), mv[t]);
    }
    inline void min16(const float* m, int u0) {
        const __m256 w0 = _mm256_loadu_ps(m), w1 = _mm256_loadu_ps(m + 8);
        for (int t = 0; t < T; ++t)
            mv[t] = _mm256_fmadd_ps(w1, _mm256_loadu_ps(a[t].ds16 + 2 * u0 + 8), _mm256_fmadd_ps(w0, _mm256_loadu_ps(a[t].ds16 + 2 * u0), mv[t]));
    }
};
template <int T> struct Core256 : MinAcc<T> {
    __m256 acc[T]; float mn[T];
    explicit Core256(const ActRow* a_) { this->init(a_); for (int t = 0; t < T; ++t) { acc[t] = _mm256_setzero_ps(); mn[t] = 0; } }
    template <bool SG, bool MIN> inline void unit(__m256i c, float sl, float sh, float ml, float mh, int u) {
        const __m256 ws = scales2(sl, sh);
        const __m256i cu = SG ? _mm256_abs_epi8(c) : c;
        for (int t = 0; t < T; ++t) {
            __m256i av = _mm256_loadu_si256((const __m256i*) (this->a[t].q + 32 * u));
            if (SG) av = _mm256_sign_epi8(av, c);
            const __m256i id = dot_u8s8_256(cu, av);
            acc[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(id), _mm256_mul_ps(ws, _mm256_loadu_ps(this->a[t].d8 + 8 * u)), acc[t]);
            if (MIN) mn[t] += ml * this->a[t].ds16[2 * u] + mh * this->a[t].ds16[2 * u + 1];
        }
    }
    inline void finish(float* const* out, int r) {
        for (int t = 0; t < T; ++t) out[t][r] = hsum256(_mm256_sub_ps(acc[t], this->mv[t])) - mn[t];
    }
};
#if !defined(TLM_K_512)
template <int T> using Core = Core256<T>;
#else
static inline __m512i dot_u8s8_512(__m512i u, __m512i s) {
#if defined(TLM_K_VNNI)
    return _mm512_dpbusd_epi32(_mm512_setzero_si512(), u, s);
#else
    return _mm512_madd_epi16(_mm512_maddubs_epi16(u, s), _mm512_set1_epi16(1));
#endif
}
// Two consecutive units a step in 512 bits: the first is held until its neighbour comes (decoders give units in order).
// Pays off from 2 tokens on; one token runs the 256-bit core (measured: its decode is the cost, not the products).
template <int T> struct Core512 : MinAcc<T> {
    __m512 acc[T]; float mn[T];
    __m256i pc; __m256 pws; int pu = -1; bool psg = false;
    explicit Core512(const ActRow* a_) { this->init(a_); for (int t = 0; t < T; ++t) { acc[t] = _mm512_setzero_ps(); mn[t] = 0; } pc = _mm256_setzero_si256(); pws = _mm256_setzero_ps(); }
    template <bool SG> inline void pair(__m512i c, __m512 ws, int u0, bool two) {
        const __m512i cu = SG ? _mm512_abs_epi8(c) : c;
        const __mmask64 neg = SG ? _mm512_movepi8_mask(c) : 0;
        for (int t = 0; t < T; ++t) {
            const ActRow& a = this->a[t];
            __m512i av = two ? _mm512_loadu_si512((const void*) (a.q + 32 * u0))
                             : _mm512_zextsi256_si512(_mm256_loadu_si256((const __m256i*) (a.q + 32 * u0)));
            if (SG) av = _mm512_mask_sub_epi8(av, neg, _mm512_setzero_si512(), av);
            const __m512i id = dot_u8s8_512(cu, av);
            acc[t] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(id), _mm512_mul_ps(ws, _mm512_loadu_ps(a.d8 + 8 * u0)), acc[t]);
        }
    }
    template <bool SG, bool MIN> inline void unit(__m256i c, float sl, float sh, float ml, float mh, int u) {
        if (MIN) for (int t = 0; t < T; ++t) mn[t] += ml * this->a[t].ds16[2 * u] + mh * this->a[t].ds16[2 * u + 1];
        const __m256 ws = scales2(sl, sh);
        if (pu < 0) { pc = c; pws = ws; pu = u; psg = SG; return; }
        pair<SG>(_mm512_inserti64x4(_mm512_castsi256_si512(pc), c, 1), _mm512_insertf32x8(_mm512_castps256_ps512(pws), ws, 1), pu, true);
        pu = -1;
    }
    inline void finish(float* const* out, int r) {
        if (pu >= 0) {   // an odd unit left (rows of an odd number of units): upper half zero
            const __m512 ws = _mm512_insertf32x8(_mm512_castps256_ps512(pws), _mm256_setzero_ps(), 1);
            if (psg) pair<true>(_mm512_zextsi256_si512(pc), ws, pu, false);
            else pair<false>(_mm512_zextsi256_si512(pc), ws, pu, false);
            pu = -1;
        }
        for (int t = 0; t < T; ++t) out[t][r] = _mm512_reduce_add_ps(acc[t]) - hsum256(this->mv[t]) - mn[t];
    }
};
template <int T> struct CorePick { using type = Core512<T>; };
template <> struct CorePick<1> { using type = Core256<1>; };
template <int T> using Core = typename CorePick<T>::type;
#endif
#endif
// The core whose per-token sums don't depend on how many tokens share the pass (expert_picks: a token's numbers are the
// same in a plain step and inside a check window). On the AVX-512 levels that is the 256-bit core for every T.
#if defined(TLM_K_512)
template <int T> using CoreSame = Core256<T>;
#else
template <int T> using CoreSame = Core<T>;
#endif

static inline void k4_unpack(const uint8_t* q, float d, float dm, float* sc, float* mn) {   // Q4_K / Q5_K
    for (int u = 0; u < 8; ++u) { int a, m; k4_scale_min(u, q, a, m); sc[u] = d * a; mn[u] = dm * m; }
}

// ==================================================================================================================
// decoders: one weight block -> units, in order. b: the block, u0: index of its first unit in the row.
#if defined(TLM_K_SCALAR)
#define DEC_BEGIN int8_t c[32];
#define UNIT(SG, MIN, sl, sh, ml, mh, u) core.template unit<SG, MIN>(c, sl, sh, ml, mh, u)

static inline void nib16(const uint8_t* p, int8_t* c, int off) { for (int i = 0; i < 16; ++i) { c[i] = (int8_t) ((p[i] & 15) - off); c[i + 16] = (int8_t) ((p[i] >> 4) - off); } }
static inline void nib16_tab(const uint8_t* p, int8_t* c, const uint16_t* pair) {   // one lookup a byte
    for (int i = 0; i < 16; ++i) { const uint16_t v = pair[p[i]]; c[i] = (int8_t) (v & 255); c[i + 16] = (int8_t) (v >> 8); }
}

template <class C> static inline void blk_q4_0(const uint8_t* b, C& core, int u0) { DEC_BEGIN nib16(b + 2, c, 8); const float d = hf(rd16(b)); UNIT(true, false, d, d, 0, 0, u0); }
template <class C> static inline void blk_q4_1(const uint8_t* b, C& core, int u0) { DEC_BEGIN nib16(b + 4, c, 0); const float d = hf(rd16(b)), m = -hf(rd16(b + 2)); UNIT(false, true, d, d, m, m, u0); }
static inline void q5_codes(const uint8_t* b, const uint8_t* qs, int8_t* c, int off) {
    uint32_t qh; memcpy(&qh, b, 4);
    for (int i = 0; i < 16; ++i) { c[i] = (int8_t) (((qs[i] & 15) | ((qh >> i & 1) << 4)) - off); c[i + 16] = (int8_t) (((qs[i] >> 4) | ((qh >> (i + 16) & 1) << 4)) - off); }
}
template <class C> static inline void blk_q5_0(const uint8_t* b, C& core, int u0) { DEC_BEGIN q5_codes(b + 2, b + 6, c, 16); const float d = hf(rd16(b)); UNIT(true, false, d, d, 0, 0, u0); }
template <class C> static inline void blk_q5_1(const uint8_t* b, C& core, int u0) { DEC_BEGIN q5_codes(b + 4, b + 8, c, 0); const float d = hf(rd16(b)), m = -hf(rd16(b + 2)); UNIT(false, true, d, d, m, m, u0); }
template <class C> static inline void blk_q8_0(const uint8_t* b, C& core, int u0) { DEC_BEGIN memcpy(c, b + 2, 32); const float d = hf(rd16(b)); UNIT(true, false, d, d, 0, 0, u0); }
template <class C> static inline void blk_iq4_nl(const uint8_t* b, C& core, int u0) { DEC_BEGIN nib16_tab(b + 2, c, tabs().iq4p); const float d = hf(rd16(b)); UNIT(true, false, d, d, 0, 0, u0); }
template <class C> static inline void blk_mxfp4(const uint8_t* b, C& core, int u0) { DEC_BEGIN nib16_tab(b + 1, c, tabs().fp4p); const float d = tabs().e8m0h[b[0]]; UNIT(true, false, d, d, 0, 0, u0); }
template <class C> static inline void blk_nvfp4(const uint8_t* b, C& core, int u0) {
    DEC_BEGIN
    for (int u = 0; u < 2; ++u) {                       // 16 numbers a scale: 8 bytes, low nibbles then high
        for (int h = 0; h < 2; ++h) {
            const uint8_t* p = b + 4 + 16 * u + 8 * h;
            for (int j = 0; j < 8; ++j) { const uint16_t v = tabs().fp4p[p[j]]; c[16 * h + j] = (int8_t) (v & 255); c[16 * h + 8 + j] = (int8_t) (v >> 8); }
        }
        UNIT(true, false, tabs().ue4m3h[b[2 * u]], tabs().ue4m3h[b[2 * u + 1]], 0, 0, u0 + u);
    }
}
template <class C> static inline void blk_q4_k(const uint8_t* b, C& core, int u0) {
    DEC_BEGIN
    float sc[8], mn[8];
    k4_unpack(b + 4, hf(rd16(b)), hf(rd16(b + 2)), sc, mn);
    core.min8(mn, u0);
    for (int u = 0; u < 8; ++u) {
        const uint8_t* x = b + 16 + 32 * (u / 2);
        for (int l = 0; l < 32; ++l) c[l] = (int8_t) ((u & 1) ? x[l] >> 4 : x[l] & 15);
        UNIT(false, false, sc[u], sc[u], 0, 0, u0 + u);
    }
}
template <class C> static inline void blk_q5_k(const uint8_t* b, C& core, int u0) {
    DEC_BEGIN
    float sc[8], mn[8];
    k4_unpack(b + 4, hf(rd16(b)), hf(rd16(b + 2)), sc, mn);
    core.min8(mn, u0);
    for (int u = 0; u < 8; ++u) {
        const uint8_t* x = b + 48 + 32 * (u / 2);
        for (int l = 0; l < 32; ++l) c[l] = (int8_t) (((u & 1) ? x[l] >> 4 : x[l] & 15) | (((b[16 + l] >> u) & 1) << 4));
        UNIT(false, false, sc[u], sc[u], 0, 0, u0 + u);
    }
}
template <class C> static inline void blk_q6_k(const uint8_t* b, C& core, int u0) {
    DEC_BEGIN
    const float d = hf(rd16(b + 208));
    const int8_t* sc = (const int8_t*) (b + 192);
    for (int n = 0; n < 2; ++n) {
        const uint8_t* ql = b + 64 * n, * qh = b + 128 + 32 * n;
        const int8_t* s = sc + 8 * n;
        // the four units of a half, each with its own fixed nibble and high-bit pair (no per-number choice)
        for (int l = 0; l < 32; ++l) c[l] = (int8_t) (((ql[l] & 15) | ((qh[l] & 3) << 4)) - 32);
        UNIT(true, false, d * s[0], d * s[1], 0, 0, u0 + 4 * n);
        for (int l = 0; l < 32; ++l) c[l] = (int8_t) (((ql[l + 32] & 15) | ((qh[l] & 12) << 2)) - 32);
        UNIT(true, false, d * s[2], d * s[3], 0, 0, u0 + 4 * n + 1);
        for (int l = 0; l < 32; ++l) c[l] = (int8_t) (((ql[l] >> 4) | (qh[l] & 48)) - 32);
        UNIT(true, false, d * s[4], d * s[5], 0, 0, u0 + 4 * n + 2);
        for (int l = 0; l < 32; ++l) c[l] = (int8_t) (((ql[l + 32] >> 4) | ((qh[l] & 192) >> 2)) - 32);
        UNIT(true, false, d * s[6], d * s[7], 0, 0, u0 + 4 * n + 3);
    }
}
template <class C> static inline void blk_q2_k(const uint8_t* b, C& core, int u0) {
    DEC_BEGIN
    const float d = hf(rd16(b + 80)), dm = hf(rd16(b + 82));
    float mn[16];
    for (int i = 0; i < 16; ++i) mn[i] = dm * (b[i] >> 4);
    core.min16(mn, u0);
    for (int n = 0; n < 2; ++n)
        for (int s = 0; s < 4; ++s) {
            const uint8_t* x = b + 16 + 32 * n;
            for (int l = 0; l < 32; ++l) c[l] = (int8_t) ((x[l] >> (2 * s)) & 3);
            const int is = 8 * n + 2 * s;
            UNIT(false, false, d * (b[is] & 15), d * (b[is + 1] & 15), 0, 0, u0 + 4 * n + s);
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
        nib16_tab(b + 8 + 16 * ib, c, tabs().iq4p);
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
    float sc[8], mn[8];
    k4_unpack(b + 4, hf(rd16(b)), hf(rd16(b + 2)), sc, mn);
    core.min8(mn, u0);
    for (int j = 0; j < 4; ++j) {
        const __m256i x = _mm256_loadu_si256((const __m256i*) (b + 16 + 32 * j));
        { const __m256i cv = _mm256_and_si256(x, m4()); UNIT(false, false, sc[2 * j], sc[2 * j], 0, 0, u0 + 2 * j); }
        { const __m256i cv = _mm256_and_si256(_mm256_srli_epi16(x, 4), m4()); UNIT(false, false, sc[2 * j + 1], sc[2 * j + 1], 0, 0, u0 + 2 * j + 1); }
    }
}
template <class C> static inline void blk_q5_k(const uint8_t* b, C& core, int u0) {
    float sc[8], mn[8];
    k4_unpack(b + 4, hf(rd16(b)), hf(rd16(b + 2)), sc, mn);
    core.min8(mn, u0);
    __m256i qh = _mm256_loadu_si256((const __m256i*) (b + 16));
    const __m256i one = _mm256_set1_epi8(1);
    for (int j = 0; j < 4; ++j) {
        const __m256i x = _mm256_loadu_si256((const __m256i*) (b + 48 + 32 * j));
        {   // bit 2j of each qh byte -> 0x10
            const __m256i cv = _mm256_or_si256(_mm256_and_si256(x, m4()), _mm256_slli_epi16(_mm256_and_si256(qh, one), 4));
            UNIT(false, false, sc[2 * j], sc[2 * j], 0, 0, u0 + 2 * j);
        }
        {
            const __m256i cv = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(x, 4), m4()), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh, 1), one), 4));
            UNIT(false, false, sc[2 * j + 1], sc[2 * j + 1], 0, 0, u0 + 2 * j + 1);
        }
        qh = _mm256_srli_epi16(qh, 2);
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
    float mn[16];
    for (int i = 0; i < 16; ++i) mn[i] = dm * (b[i] >> 4);
    core.min16(mn, u0);
    const __m256i m3 = _mm256_set1_epi8(3);
    for (int n = 0; n < 2; ++n) {
        __m256i x = _mm256_loadu_si256((const __m256i*) (b + 16 + 32 * n));
        for (int s = 0; s < 4; ++s) {
            const __m256i cv = _mm256_and_si256(x, m3);
            const int is = 8 * n + 2 * s;
            UNIT(false, false, d * (b[is] & 15), d * (b[is + 1] & 15), 0, 0, u0 + 4 * n + s);
            x = _mm256_srli_epi16(x, 2);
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
// the formats read through code tables (CodeTabs, cpu.cpp): every unit is 4 groups of 8 codes, each a uint64 (byte i =
// code i), signed, then one product per unit as above. UNITC hands the 4 groups to the core.
#if defined(TLM_K_SCALAR)
#define UNITC(c0, c1, c2, c3, sl, sh, u) do { const uint64_t cc_[4] = {c0, c1, c2, c3}; int8_t c_[32]; memcpy(c_, cc_, 32); \
    core.template unit<true, false>(c_, sl, sh, 0, 0, u); } while (0)
#else
#define UNITC(c0, c1, c2, c3, sl, sh, u) do { \
    const __m256i cv_ = _mm256_set_epi64x((long long) (c3), (long long) (c2), (long long) (c1), (long long) (c0)); \
    core.template unit<true, false>(cv_, sl, sh, 0, 0, u); } while (0)
#endif
static const CodeTabs& g_ct = code_tabs();          // (built on first use: a function-local static in cpu.cpp)
// negate the bytes of g where m is 0xff (g's bytes are never 0 there: the IQ2/IQ3 levels are all >= 1)
static inline uint64_t neg8(uint64_t g, uint64_t m) { return (g ^ m) + (m & 0x0101010101010101ULL); }
// add +1 (pos) or -1 to every byte of g, which holds -8, 0 or 8 (no byte crosses into its neighbour)
static inline uint64_t delta8(uint64_t g, bool neg) {
    // (no branch: the delta's sign is random per group, a branch on it mispredicts half the time)
    const uint64_t h = 0x8080808080808080ULL, d = 0x0101010101010101ULL | (((uint64_t) 0 - (uint64_t) neg) & 0xfefefefefefefefeULL);
    return ((g & ~h) + (d & ~h)) ^ ((g ^ d) & h);
}

template <class C> static inline void blk_iq2_xxs(const uint8_t* b, C& core, int u0) {
    const float d = hf(rd16(b)) * 0.25f;
    for (int ib = 0; ib < 8; ++ib) {
        const uint8_t* q = b + 2 + 8 * ib;
        const uint32_t a1 = rd32(q + 4);
        const float db = d * (0.5f + (float) (a1 >> 28));
        UNITC(neg8(g_ct.g2xxs[q[0]], g_ct.sign7[a1 & 127]), neg8(g_ct.g2xxs[q[1]], g_ct.sign7[(a1 >> 7) & 127]),
              neg8(g_ct.g2xxs[q[2]], g_ct.sign7[(a1 >> 14) & 127]), neg8(g_ct.g2xxs[q[3]], g_ct.sign7[(a1 >> 21) & 127]), db, db, u0 + ib);
    }
}
template <class C> static inline void blk_iq2_xs(const uint8_t* b, C& core, int u0) {
    const float d = hf(rd16(b)) * 0.25f;
    for (int u = 0; u < 8; ++u) {
        // (each group a separate expression, not an array: the four go to the core in registers, never through memory)
        auto grp = [&](int k) { const uint16_t q = rd16(b + 2 + 8 * u + 2 * k); return neg8(g_ct.g2xs[q & 511], g_ct.sign7[q >> 9]); };
        const int s = b[66 + u];
        UNITC(grp(0), grp(1), grp(2), grp(3), d * (0.5f + (float) (s & 15)), d * (0.5f + (float) (s >> 4)), u0 + u);
    }
}
template <class C> static inline void blk_iq2_s(const uint8_t* b, C& core, int u0) {
    const float d = hf(rd16(b)) * 0.25f;
    for (int u = 0; u < 8; ++u) {
        const int qh = b[66 + u];
        auto grp = [&](int k) { const int g = 4 * u + k; return neg8(g_ct.g2s[b[2 + g] | (((qh >> (2 * k)) & 3) << 8)], g_ct.sign8[b[34 + g]]); };
        const int s = b[74 + u];
        UNITC(grp(0), grp(1), grp(2), grp(3), d * (0.5f + (float) (s & 15)), d * (0.5f + (float) (s >> 4)), u0 + u);
    }
}
template <class C> static inline void blk_iq3_xxs(const uint8_t* b, C& core, int u0) {
    const float d = hf(rd16(b)) * 0.5f;
    for (int ib = 0; ib < 8; ++ib) {
        const uint32_t a1 = rd32(b + 66 + 4 * ib);
        const uint8_t* q = b + 2 + 8 * ib;
        auto grp = [&](int k) {
            return neg8((uint64_t) g_ct.g3xxs[q[2 * k]] | (uint64_t) g_ct.g3xxs[q[2 * k + 1]] << 32, g_ct.sign7[(a1 >> (7 * k)) & 127]);
        };
        const float db = d * (0.5f + (float) (a1 >> 28));
        UNITC(grp(0), grp(1), grp(2), grp(3), db, db, u0 + ib);
    }
}
template <class C> static inline void blk_iq3_s(const uint8_t* b, C& core, int u0) {
    const float d = hf(rd16(b));
    for (int u = 0; u < 8; ++u) {
        const int qh = b[66 + u];
        auto grp = [&](int k) {
            const int g = 4 * u + k;
            const int r0 = b[2 + 2 * g] | (((qh >> (2 * k)) & 1) << 8), r1 = b[3 + 2 * g] | (((qh >> (2 * k + 1)) & 1) << 8);
            return neg8((uint64_t) g_ct.g3s[r0] | (uint64_t) g_ct.g3s[r1] << 32, g_ct.sign8[b[74 + g]]);
        };
        const float db = d * (float) (1 + 2 * ((b[106 + u / 2] >> (4 * (u & 1))) & 15));
        UNITC(grp(0), grp(1), grp(2), grp(3), db, db, u0 + u);
    }
}
// IQ1: value = dl * (level + delta), delta = +-1/8 per 32 (IQ1_S) or per 8 (IQ1_M): codes 8 level +- 1, scale dl / 8
template <class C> static inline void blk_iq1_s(const uint8_t* b, C& core, int u0) {
    const float d = hf(rd16(b)) * 0.125f;
    for (int ib = 0; ib < 8; ++ib) {
        const uint16_t qh = rd16(b + 34 + 2 * ib);
        const bool neg = qh & 0x8000;
        auto grp = [&](int k) { return delta8(g_ct.g1s8[b[2 + 4 * ib + k] | (((qh >> (3 * k)) & 7) << 8)], neg); };
        const float dl = d * (float) (2 * ((qh >> 12) & 7) + 1);
        UNITC(grp(0), grp(1), grp(2), grp(3), dl, dl, u0 + ib);
    }
}
template <class C> static inline void blk_iq1_m(const uint8_t* b, C& core, int u0) {
    const uint16_t s0 = rd16(b + 48), s1 = rd16(b + 50), s2 = rd16(b + 52), s3 = rd16(b + 54);
    const float d = hf((uint16_t) ((s0 >> 12) | ((s1 >> 12) << 4) | ((s2 >> 12) << 8) | ((s3 >> 12) << 12))) * 0.125f;
    for (int u = 0; u < 8; ++u) {
        const int h0 = b[32 + 2 * u], h1 = b[33 + 2 * u];     // the 4 groups' nibbles: 3 row bits, delta sign
        auto grp = [&](int k) {
            const int qh = ((k < 2 ? h0 : h1) >> (4 * (k & 1))) & 15;
            return delta8(g_ct.g1s8[b[4 * u + k] | ((qh & 7) << 8)], qh & 8);
        };
        const uint16_t sw = rd16(b + 48 + 2 * (u / 2));
        const int k0 = 2 * (u & 1);                           // (16-number scale 2u and 2u+1, 4 to a word)
        const float sl = d * (float) (2 * ((sw >> (3 * k0)) & 7) + 1), sh = d * (float) (2 * ((sw >> (3 * (k0 + 1))) & 7) + 1);
        UNITC(grp(0), grp(1), grp(2), grp(3), sl, sh, u0 + u);
    }
}
// ternary and 1-/2-bit formats: one scale a block. TQ1_0: 5 trits a byte (units 0-4: bytes 0-31; 5-6: bytes 32-47,
// two trits each; 7: trit 4 of bytes 32-47, then bytes 48-51's 4 trits); trit n of x = ((x 3^n) mod 256) 3 / 256 - 1.
template <class C> static inline void blk_tq1_0(const uint8_t* b, C& core, int u0) {
    const float d = hf(rd16(b + 52));
#if defined(TLM_K_SCALAR)
    for (int u = 0; u < 8; ++u) {
        int8_t c[32];
        if (u < 5) for (int j = 0; j < 32; ++j) c[j] = g_ct.tq1[u][b[j]];
        else if (u < 7) for (int j = 0; j < 32; ++j) c[j] = g_ct.tq1[2 * (u - 5) + j / 16][b[32 + j % 16]];
        else {
            for (int j = 0; j < 16; ++j) c[j] = g_ct.tq1[4][b[32 + j]];
            for (int j = 16; j < 32; ++j) c[j] = g_ct.tq1[(j - 16) / 4][b[48 + (j - 16) % 4]];
        }
        UNIT(true, false, d, d, 0, 0, u0 + u);
    }
#else
    const __m256i z = _mm256_setzero_si256(), lo8 = _mm256_set1_epi16(0xff), three = _mm256_set1_epi16(3), one = _mm256_set1_epi8(1);
    auto trits = [&](__m256i x, __m256i p) {             // x: source bytes, p: 3^n per byte
        const __m256i yl = _mm256_srli_epi16(_mm256_mullo_epi16(_mm256_and_si256(_mm256_mullo_epi16(_mm256_unpacklo_epi8(x, z), _mm256_unpacklo_epi8(p, z)), lo8), three), 8);
        const __m256i yh = _mm256_srli_epi16(_mm256_mullo_epi16(_mm256_and_si256(_mm256_mullo_epi16(_mm256_unpackhi_epi8(x, z), _mm256_unpackhi_epi8(p, z)), lo8), three), 8);
        return _mm256_sub_epi8(_mm256_packus_epi16(yl, yh), one);
    };
    const __m256i x0 = _mm256_loadu_si256((const __m256i*) b);
    static const uint8_t pw[5] = {1, 3, 9, 27, 81};
    for (int u = 0; u < 5; ++u) { const __m256i cv = trits(x0, _mm256_set1_epi8((char) pw[u])); UNIT(true, false, d, d, 0, 0, u0 + u); }
    const __m128i x16 = _mm_loadu_si128((const __m128i*) (b + 32));
    const __m256i x1 = _mm256_set_m128i(x16, x16);
    { const __m256i cv = trits(x1, _mm256_set_m128i(_mm_set1_epi8(3), _mm_set1_epi8(1))); UNIT(true, false, d, d, 0, 0, u0 + 5); }
    { const __m256i cv = trits(x1, _mm256_set_m128i(_mm_set1_epi8(27), _mm_set1_epi8(9))); UNIT(true, false, d, d, 0, 0, u0 + 6); }
    {
        const __m128i t4 = _mm_shuffle_epi8(_mm_cvtsi32_si128((int) rd32(b + 48)), _mm_setr_epi8(0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3));
        const __m256i cv = trits(_mm256_set_m128i(t4, x16),
                                 _mm256_set_m128i(_mm_setr_epi8(1, 1, 1, 1, 3, 3, 3, 3, 9, 9, 9, 9, 27, 27, 27, 27), _mm_set1_epi8(81)));
        UNIT(true, false, d, d, 0, 0, u0 + 7);
    }
#endif
}
template <class C> static inline void blk_tq2_0(const uint8_t* b, C& core, int u0) {
    const float d = hf(rd16(b + 64));
#if defined(TLM_K_SCALAR)
    for (int u = 0; u < 8; ++u) {
        const uint8_t* x = b + 32 * (u / 4);
        int8_t c[32];
        for (int j = 0; j < 32; ++j) c[j] = (int8_t) (((x[j] >> (2 * (u % 4))) & 3) - 1);
        UNIT(true, false, d, d, 0, 0, u0 + u);
    }
#else
    const __m256i m3 = _mm256_set1_epi8(3), one = _mm256_set1_epi8(1);
    for (int h = 0; h < 2; ++h) {
        __m256i x = _mm256_loadu_si256((const __m256i*) (b + 32 * h));
        for (int s = 0; s < 4; ++s) {
            const __m256i cv = _mm256_sub_epi8(_mm256_and_si256(x, m3), one);
            UNIT(true, false, d, d, 0, 0, u0 + 4 * h + s);
            x = _mm256_srli_epi16(x, 2);
        }
    }
#endif
}
template <class C> static inline void blk_q1_0(const uint8_t* b, C& core, int u0) {
    const float d = hf(rd16(b));
    for (int u = 0; u < 4; ++u) {
        const uint8_t* q = b + 2 + 4 * u;
        UNITC(g_ct.q1[q[0]], g_ct.q1[q[1]], g_ct.q1[q[2]], g_ct.q1[q[3]], d, d, u0 + u);
    }
}
template <class C> static inline void blk_q2_0(const uint8_t* b, C& core, int u0) {
    const float d = hf(rd16(b));
    for (int u = 0; u < 2; ++u) {
        const uint8_t* q = b + 2 + 8 * u;
        auto p = [&](int k) { return (uint64_t) g_ct.q2[q[2 * k]] | (uint64_t) g_ct.q2[q[2 * k + 1]] << 32; };
        UNITC(p(0), p(1), p(2), p(3), d, d, u0 + u);
    }
}

// ==================================================================================================================
// rows
template <class C, void (*BLK)(const uint8_t*, C&, int)>
static void rows_blk_t(int blk, int bytes, const uint8_t* w, size_t rs, int nrows, int n, const ActRow* a, float* const* out) {
    const int nb = n / blk, upb = blk / 32;
    for (int r = 0; r < nrows; ++r) {
        const uint8_t* row = w + (size_t) r * rs;
#if !defined(TLM_K_SCALAR)
        if (r + 1 < nrows) for (int o = 0; o < 4; ++o) _mm_prefetch((const char*) (row + rs) + 64 * o, _MM_HINT_T0);
#endif
        C core(a);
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

template <int T, template <int> class CC = Core>
static void rows_t(int type, const uint8_t* w, size_t rs, int nrows, int n, const ActRow* a, float* const* out) {
    switch (type) {
#define B(TY, F) case TY: rows_blk_t<CC<T>, F<CC<T>>>(qtype_info(TY).blk, qtype_info(TY).bytes, w, rs, nrows, n, a, out); return;
        B(T_Q4_0, blk_q4_0) B(T_Q4_1, blk_q4_1) B(T_Q5_0, blk_q5_0) B(T_Q5_1, blk_q5_1) B(T_Q8_0, blk_q8_0)
        B(T_Q2_K, blk_q2_k) B(T_Q3_K, blk_q3_k) B(T_Q4_K, blk_q4_k) B(T_Q5_K, blk_q5_k) B(T_Q6_K, blk_q6_k)
        B(T_IQ4_NL, blk_iq4_nl) B(T_IQ4_XS, blk_iq4_xs) B(T_MXFP4, blk_mxfp4) B(T_NVFP4, blk_nvfp4)
        B(T_IQ2_XXS, blk_iq2_xxs) B(T_IQ2_XS, blk_iq2_xs) B(T_IQ2_S, blk_iq2_s) B(T_IQ3_XXS, blk_iq3_xxs)
        B(T_IQ3_S, blk_iq3_s) B(T_IQ1_S, blk_iq1_s) B(T_IQ1_M, blk_iq1_m) B(T_TQ1_0, blk_tq1_0) B(T_TQ2_0, blk_tq2_0)
        B(T_Q1_0, blk_q1_0) B(T_Q2_0, blk_q2_0)
#undef B
        case T_F32: case T_F16: case T_BF16: case T_F8_E4M3: rows_float_t<T>(type, w, rs, nrows, n, a, out); return;
        default: return;
    }
}

static bool k_type_ok(int type) {
    switch (type) {
        case T_Q4_0: case T_Q4_1: case T_Q5_0: case T_Q5_1: case T_Q8_0: case T_Q2_K: case T_Q3_K: case T_Q4_K:
        case T_Q5_K: case T_Q6_K: case T_IQ4_NL: case T_IQ4_XS: case T_MXFP4: case T_NVFP4:
        case T_IQ2_XXS: case T_IQ2_XS: case T_IQ2_S: case T_IQ3_XXS: case T_IQ3_S: case T_IQ1_S: case T_IQ1_M:
        case T_TQ1_0: case T_TQ2_0: case T_Q1_0: case T_Q2_0:
        case T_F32: case T_F16: case T_BF16: case T_F8_E4M3: return true;
        default: return false;
    }
}

#include "skern.inc"
static void k_rows(int type, const uint8_t* w, size_t rs, int nrows, int n, const ActRow* a, int ntok, float* const* out) {
    if (sup_any(type, w, rs, nrows, n, a, ntok, out)) return;
    switch (ntok) {
        case 1: rows_t<1>(type, w, rs, nrows, n, a, out); break;
        case 2: rows_t<2>(type, w, rs, nrows, n, a, out); break;
        case 3: rows_t<3>(type, w, rs, nrows, n, a, out); break;
        default: rows_t<4>(type, w, rs, nrows, n, a, out); break;
    }
}

static void k_rows_same(int type, const uint8_t* w, size_t rs, int nrows, int n, const ActRow* a, int ntok, float* const* out) {
    if (sup_any(type, w, rs, nrows, n, a, ntok, out)) return;
    switch (ntok) {
        case 1: rows_t<1, CoreSame>(type, w, rs, nrows, n, a, out); break;
        case 2: rows_t<2, CoreSame>(type, w, rs, nrows, n, a, out); break;
        case 3: rows_t<3, CoreSame>(type, w, rs, nrows, n, a, out); break;
        default: rows_t<4, CoreSame>(type, w, rs, nrows, n, a, out); break;
    }
}

// ==================================================================================================================
// attention tile: kAttnStep positions at a time. Keys and values of the step are turned into floats once (rows of
// the tile, zero padded to 8), then for each query of the group: scores 8 positions at a time (8 sums over the head,
// reduced together), the online softmax step with a vector exp, and the value sums with the output kept in registers
// across the step's positions.
static inline const float* kv_row(int type, const uint8_t* p, int hd, float* buf) {
    if (type == T_F32) { memcpy(buf, p, sizeof(float) * hd); return buf; }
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
    // block types, 32 numbers a block: Q8_0 (34 bytes), Q4_0 (18), Q5_0 (22). Codes, then d * code.
    const int bb = type == T_Q4_0 ? 18 : type == T_Q5_0 ? 22 : 34;
    for (int b = 0; b < hd / 32; ++b) {
        const uint8_t* blk = p + (size_t) bb * b;
        const float d = hf(rd16(blk));
        alignas(32) int8_t c4[32];
        const int8_t* c = (const int8_t*) (blk + 2);
        if (type != T_Q8_0) {
#if defined(TLM_K_SCALAR)
            if (type == T_Q4_0) for (int i = 0; i < 16; ++i) { c4[i] = (int8_t) ((blk[2 + i] & 15) - 8); c4[i + 16] = (int8_t) ((blk[2 + i] >> 4) - 8); }
            else {
                const uint32_t qh = rd32(blk + 2);
                for (int i = 0; i < 16; ++i) {
                    c4[i] = (int8_t) (((blk[6 + i] & 15) | ((qh >> i & 1) << 4)) - 16);
                    c4[i + 16] = (int8_t) (((blk[6 + i] >> 4) | ((qh >> (i + 16) & 1) << 4)) - 16);
                }
            }
#else
            __m256i cv;
            if (type == T_Q4_0) cv = _mm256_sub_epi8(nib16v(blk + 2), _mm256_set1_epi8(8));
            else cv = _mm256_sub_epi8(_mm256_or_si256(nib16v(blk + 6), bits32(rd32(blk + 2))), _mm256_set1_epi8(16));
            _mm256_store_si256((__m256i*) c4, cv);
#endif
            c = c4;
        }
#if defined(TLM_K_512)
        const __m512 dv = _mm512_set1_ps(d);
        for (int j = 0; j < 32; j += 16)
            _mm512_storeu_ps(buf + 32 * b + j, _mm512_mul_ps(dv, _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i*) (c + j))))));
#elif !defined(TLM_K_SCALAR)
        const __m256 dv = _mm256_set1_ps(d);
        for (int j = 0; j < 32; j += 8)
            _mm256_storeu_ps(buf + 32 * b + j, _mm256_mul_ps(dv, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i*) (c + j))))));
#else
        for (int j = 0; j < 32; ++j) buf[32 * b + j] = d * (float) c[j];
#endif
    }
    return buf;
}

#if !defined(TLM_K_SCALAR)
// exp of 8 floats (Cephes-style: x = n ln2 + r, polynomial for e^r; about 1 ulp); -inf gives exactly 0
static inline __m256 exp8(__m256 x) {
    const __m256 ninf = _mm256_cmp_ps(x, _mm256_set1_ps(-INFINITY), _CMP_EQ_OQ);
    x = _mm256_min_ps(_mm256_max_ps(x, _mm256_set1_ps(-87.3f)), _mm256_set1_ps(88.3f));
    const __m256 fx = _mm256_round_ps(_mm256_mul_ps(x, _mm256_set1_ps(1.44269504088896341f)), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256 r = _mm256_fnmadd_ps(fx, _mm256_set1_ps(0.693359375f), x);
    r = _mm256_fnmadd_ps(fx, _mm256_set1_ps(-2.12194440e-4f), r);
    __m256 y = _mm256_set1_ps(1.9875691500e-4f);
    y = _mm256_fmadd_ps(y, r, _mm256_set1_ps(1.3981999507e-3f));
    y = _mm256_fmadd_ps(y, r, _mm256_set1_ps(8.3334519073e-3f));
    y = _mm256_fmadd_ps(y, r, _mm256_set1_ps(4.1665795894e-2f));
    y = _mm256_fmadd_ps(y, r, _mm256_set1_ps(1.6666665459e-1f));
    y = _mm256_fmadd_ps(y, r, _mm256_set1_ps(5.0000001201e-1f));
    y = _mm256_fmadd_ps(y, _mm256_mul_ps(r, r), _mm256_add_ps(r, _mm256_set1_ps(1.0f)));
    const __m256i e = _mm256_slli_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(fx), _mm256_set1_epi32(127)), 23);
    return _mm256_andnot_ps(ninf, _mm256_mul_ps(y, _mm256_castsi256_ps(e)));
}
// 8 dot products of q with 8 rows (k, k + hd, ...): one vector of the 8 sums
static inline __m256 dot8(const float* q, const float* k, int hd) {
    __m256 a0 = _mm256_setzero_ps(), a1 = a0, a2 = a0, a3 = a0, a4 = a0, a5 = a0, a6 = a0, a7 = a0;
    for (int d = 0; d < hd; d += 8) {
        const __m256 qv = _mm256_loadu_ps(q + d);
        a0 = _mm256_fmadd_ps(qv, _mm256_loadu_ps(k + d), a0);
        a1 = _mm256_fmadd_ps(qv, _mm256_loadu_ps(k + hd + d), a1);
        a2 = _mm256_fmadd_ps(qv, _mm256_loadu_ps(k + 2 * hd + d), a2);
        a3 = _mm256_fmadd_ps(qv, _mm256_loadu_ps(k + 3 * hd + d), a3);
        a4 = _mm256_fmadd_ps(qv, _mm256_loadu_ps(k + 4 * hd + d), a4);
        a5 = _mm256_fmadd_ps(qv, _mm256_loadu_ps(k + 5 * hd + d), a5);
        a6 = _mm256_fmadd_ps(qv, _mm256_loadu_ps(k + 6 * hd + d), a6);
        a7 = _mm256_fmadd_ps(qv, _mm256_loadu_ps(k + 7 * hd + d), a7);
    }
    const __m256 t0 = _mm256_hadd_ps(a0, a1), t1 = _mm256_hadd_ps(a2, a3), t2 = _mm256_hadd_ps(a4, a5), t3 = _mm256_hadd_ps(a6, a7);
    const __m256 u0 = _mm256_hadd_ps(t0, t1), u1 = _mm256_hadd_ps(t2, t3);
    return _mm256_add_ps(_mm256_permute2f128_ps(u0, u1, 0x20), _mm256_permute2f128_ps(u0, u1, 0x31));
}
#endif

static void k_attn_tile(const AttnTile& tl) {
    const AttnParams& p = *tl.p;
    const KvCache& kv = *tl.kv;
    const int nq = tl.nq, hk = p.hd_k, hv = p.hd_v;
    constexpr int TB = kAttnStep;
    // scratch: scores [nq][TB], key tile [TB][hk], value tile [TB][hv] (hk, hv padded to 16)
    const int hkp = (hk + 15) / 16 * 16, hvp = (hv + 15) / 16 * 16;
    float* sc = tl.scratch;
    float* kt = sc + (size_t) nq * TB;
    float* vt = kt + (size_t) TB * hkp;
    for (int i = 0; i < nq; ++i) { tl.m[i] = -INFINITY; tl.l[i] = 0; }
    for (size_t i = 0; i < (size_t) nq * hv; ++i) tl.acc[i] = 0.0f;
    const float cap = p.softcap;
    // padded parts stay zero
    for (size_t i = 0; i < (size_t) TB * hkp; ++i) kt[i] = 0;
    for (size_t i = 0; i < (size_t) TB * hvp; ++i) vt[i] = 0;
    for (int s0 = tl.s0; s0 < tl.s1; s0 += TB) {
        const int nb = mnn(TB, tl.s1 - s0), pos0 = tl.pos0 + (s0 - tl.s0), pos1 = pos0 + nb - 1;
        bool any = false, all = true;
        for (int i = 0; i < nq; ++i) { any |= tl.lo[i] <= pos1 && tl.hi[i] >= pos0; all &= tl.lo[i] <= pos0 && tl.hi[i] >= pos1; }
        if (!any) continue;
        const int nb8 = (nb + 7) / 8 * 8;
        for (int j = 0; j < nb; ++j) kv_row(kv.type, kv.k + (size_t) (s0 + j) * kv.k_row + (size_t) tl.kvh * kv.k_head, hk, kt + (size_t) j * hkp);
        for (int j = nb; j < nb8; ++j) for (int d = 0; d < hk; ++d) kt[(size_t) j * hkp + d] = 0;
        // scores
        for (int i = 0; i < nq; ++i) {
            float* si = sc + (size_t) i * TB;
            if (tl.lo[i] > pos1 || tl.hi[i] < pos0) { for (int j = 0; j < nb8; ++j) si[j] = -INFINITY; continue; }
#if defined(TLM_K_SCALAR)
            for (int j = 0; j < nb; ++j) { float s = 0; for (int d = 0; d < hk; ++d) s += tl.q[i][d] * kt[(size_t) j * hkp + d]; si[j] = s; }
#else
            if (hk % 8 == 0 && hkp == hk) for (int j = 0; j < nb8; j += 8) _mm256_storeu_ps(si + j, dot8(tl.q[i], kt + (size_t) j * hkp, hk));
            else for (int j = 0; j < nb; ++j) { float s = 0; for (int d = 0; d < hk; ++d) s += tl.q[i][d] * kt[(size_t) j * hkp + d]; si[j] = s; }
#endif
            if (cap > 0) for (int j = 0; j < nb; ++j) si[j] = cap * tanhf(si[j] / cap);
            for (int j = nb; j < nb8; ++j) si[j] = -INFINITY;
            if (!all) for (int j = 0; j < nb; ++j) { const int pos = pos0 + j; if (pos < tl.lo[i] || pos > tl.hi[i]) si[j] = -INFINITY; }
            // online softmax step
            float bm = -INFINITY;
            for (int j = 0; j < nb; ++j) bm = mx(bm, si[j]);
            if (bm == -INFINITY) continue;
            const float nm = mx(tl.m[i], bm);
            if (tl.m[i] != -INFINITY && nm != tl.m[i]) {
                const float f = expf(tl.m[i] - nm);
                tl.l[i] *= f;
                float* a = tl.acc + (size_t) i * hv;
                for (int d = 0; d < hv; ++d) a[d] *= f;
            }
            tl.m[i] = nm;
            float sum = 0;
#if defined(TLM_K_SCALAR)
            for (int j = 0; j < nb8; ++j) { const float e = si[j] == -INFINITY ? 0.0f : expf(si[j] - nm); si[j] = e; sum += e; }
#else
            __m256 sv = _mm256_setzero_ps();
            const __m256 nmv = _mm256_set1_ps(nm);
            for (int j = 0; j < nb8; j += 8) {
                const __m256 e = exp8(_mm256_sub_ps(_mm256_loadu_ps(si + j), nmv));
                _mm256_storeu_ps(si + j, e);
                sv = _mm256_add_ps(sv, e);
            }
            sum = hsum256(sv);
#endif
            tl.l[i] += sum;
        }
        // values
        for (int j = 0; j < nb; ++j) kv_row(kv.type, kv.v + (size_t) (s0 + j) * kv.v_row + (size_t) tl.kvh * kv.v_head, hv, vt + (size_t) j * hvp);
        for (int i = 0; i < nq; ++i) {
            if (tl.m[i] == -INFINITY || tl.lo[i] > pos1 || tl.hi[i] < pos0) continue;
            const float* pi = sc + (size_t) i * TB;
            float* a = tl.acc + (size_t) i * hv;
            int d = 0;
#if defined(TLM_K_512)
            for (; d + 32 <= hv; d += 32) {
                __m512 r0 = _mm512_loadu_ps(a + d), r1 = _mm512_loadu_ps(a + d + 16);
                for (int j = 0; j < nb; ++j) {
                    const __m512 pj = _mm512_set1_ps(pi[j]);
                    r0 = _mm512_fmadd_ps(pj, _mm512_loadu_ps(vt + (size_t) j * hvp + d), r0);
                    r1 = _mm512_fmadd_ps(pj, _mm512_loadu_ps(vt + (size_t) j * hvp + d + 16), r1);
                }
                _mm512_storeu_ps(a + d, r0); _mm512_storeu_ps(a + d + 16, r1);
            }
#endif
#if !defined(TLM_K_SCALAR)
            for (; d + 16 <= hv; d += 16) {
                __m256 r0 = _mm256_loadu_ps(a + d), r1 = _mm256_loadu_ps(a + d + 8);
                for (int j = 0; j < nb; ++j) {
                    const __m256 pj = _mm256_broadcast_ss(pi + j);
                    r0 = _mm256_fmadd_ps(pj, _mm256_loadu_ps(vt + (size_t) j * hvp + d), r0);
                    r1 = _mm256_fmadd_ps(pj, _mm256_loadu_ps(vt + (size_t) j * hvp + d + 8), r1);
                }
                _mm256_storeu_ps(a + d, r0); _mm256_storeu_ps(a + d + 8, r1);
            }
#endif
            for (; d < hv; ++d) {
                float r = a[d];
                for (int j = 0; j < nb; ++j) r += pi[j] * vt[(size_t) j * hvp + d];
                a[d] = r;
            }
        }
    }
}

#include "fkern.inc"

} // namespace

const Kernels& table() {
    static const Kernels k = {k_rows, k_type_ok, k_attn_tile, k_rows_same, &g_fk};
    return k;
}

} // namespace TLM_KNS
} // namespace cpu
} // namespace tlm
