// Row products for one to four inputs, a block of 256 numbers at a time (AVX2 and up; included by kern.inc).
//
// The old way turns every 32 numbers' sums into floats and scales them. Here a block's 16 groups of 16 numbers are first
// added up as whole numbers, folded into one vector (two on AVX2) of 16 group sums, and scaled in one step. The codes are
// kept unsigned (each format's own offset added), and what the offset adds is taken off again with the inputs' ready-made
// group sums. An input keeps its own scale for every 32 numbers. The result for an input doesn't depend on how many
// others are worked out beside it.
#if !defined(TLM_K_SCALAR)
#if defined(TLM_K_512)
constexpr int kSV = 1;                                  // vectors of group sums a block
using SV = __m512;
using SI = __m512i;
constexpr int kSC = 4;                                  // vectors of codes a block
#else
constexpr int kSV = 2;
using SV = __m256;
using SI = __m256i;
constexpr int kSC = 8;
#endif
#if defined(TLM_K_512)
static inline SV szero() { return _mm512_setzero_ps(); }
#else
static inline SV szero() { return _mm256_setzero_ps(); }
#endif
#if defined(TLM_K_VNNI)
constexpr bool kSgn = false;                            // large levels: + 128
constexpr int kOff = 128;                               // the code tables' levels: + 128
#else
constexpr bool kSgn = true;                             // large levels stay signed: |level| times the input with its sign
constexpr int kOff = 64;                                // (levels to 62, and 126 * 127 * 2 still fits 16 bits)
#endif
struct Sup {                                            // one unpacked block
    SI c[kSC];                                          // codes >= 0, 256 in order
    SV s[kSV];                                          // the groups' scales, in the order the folded sums come out
    __m256 m[2];                                        // what each group's (or unit's) input sum is multiplied by
};
#if defined(TLM_K_512)
// folded sums: place 4 L + j holds group 4 j + L
// Plain numbers, loaded where they are used. As __m512i constants Visual C++ filled them in with AVX-512 while the program was still loading, before
// anything looks at the processor: preview 8 stopped at once, without a word, on every PC without AVX-512 (Dec 26). rebuild/referee/cpu_start_check.py looks for it.
alignas(64) static const int32_t kOrd16[16] = {0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15};
alignas(64) static const int32_t kOrd8[16] = {0, 2, 4, 6, 0, 2, 4, 6, 1, 3, 5, 7, 1, 3, 5, 7};
static inline __m512i g_ord16() { return _mm512_load_si512(kOrd16); }
static inline __m512i g_ord8() { return _mm512_load_si512(kOrd8); }
static inline SI sdot(SI u, SI s) {
#if defined(TLM_K_AVX512VNNI)
    return _mm512_dpbusd_epi32(_mm512_setzero_si512(), u, s);
#else
    return _mm512_madd_epi16(_mm512_maddubs_epi16(u, s), _mm512_set1_epi16(1));
#endif
}
static inline void sup8(Sup& b, __m256 s) { b.s[0] = _mm512_permutexvar_ps(g_ord8(), _mm512_castps256_ps512(s)); }
static inline void sup16(Sup& b, __m256 lo, __m256 hi) { b.s[0] = _mm512_permutexvar_ps(g_ord16(), _mm512_insertf32x8(_mm512_castps256_ps512(lo), hi, 1)); }
static inline SI two(__m256i a, __m256i b) { return _mm512_inserti64x4(_mm512_castsi256_si512(a), b, 1); }
#else
// folded sums, vector v: place 4 L + j holds group 8 v + 2 j + L
static inline SI sdot(SI u, SI s) {
#if defined(TLM_K_AVX2VNNI)
    return _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), u, s);
#else
    return _mm256_madd_epi16(_mm256_maddubs_epi16(u, s), _mm256_set1_epi16(1));
#endif
}
static inline void sup8(Sup& b, __m256 s) { b.s[0] = _mm256_permute2f128_ps(s, s, 0x00); b.s[1] = _mm256_permute2f128_ps(s, s, 0x11); }
static inline void sup16(Sup& b, __m256 lo, __m256 hi) {
    const __m256i o = _mm256_setr_epi32(0, 2, 4, 6, 1, 3, 5, 7);
    b.s[0] = _mm256_permutevar8x32_ps(lo, o); b.s[1] = _mm256_permutevar8x32_ps(hi, o);
}
#endif
static inline __m256 u8f(__m128i v) { return _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(v)); }
static inline __m256 i8f(__m128i v) { return _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(v)); }
static inline SI sdot_s(SI c, SI q) {                   // signed codes
#if defined(TLM_K_512)
    return sdot(_mm512_abs_epi8(c), _mm512_mask_sub_epi8(q, _mm512_movepi8_mask(c), _mm512_setzero_si512(), q));
#else
    return sdot(_mm256_abs_epi8(c), _mm256_sign_epi8(q, c));
#endif
}
template <bool S> static inline SI sdotx(SI c, SI q) { if constexpr (S) return sdot_s(c, q); else return sdot(c, q); }
static inline void codes2(Sup& b, int j, __m256i lo, __m256i hi) {   // units 2 j and 2 j + 1
#if defined(TLM_K_512)
    b.c[j] = two(lo, hi);
#else
    b.c[2 * j] = lo; b.c[2 * j + 1] = hi;
#endif
}
static inline __m256i ld32(const uint8_t* p) { return _mm256_loadu_si256((const __m256i*) p); }

// Each reader: MM = 0 no offset, 8 one for each 32 numbers, 16 one for each 16. BY: bytes in 256 numbers.
static inline void k45_scales(const uint8_t* b, Sup& o) {   // Q4_K, Q5_K: 8 scales and 8 minimums of 6 bits
    uint32_t x, y, z;
    memcpy(&x, b + 4, 4); memcpy(&y, b + 8, 4); memcpy(&z, b + 12, 4);
    const uint64_t s = (x & 0x3f3f3f3fu) | (uint64_t) ((z & 0x0f0f0f0fu) | (x >> 2 & 0x30303030u)) << 32;
    const uint64_t m = (y & 0x3f3f3f3fu) | (uint64_t) ((z >> 4 & 0x0f0f0f0fu) | (y >> 2 & 0x30303030u)) << 32;
    sup8(o, _mm256_mul_ps(u8f(_mm_cvtsi64_si128((long long) s)), _mm256_set1_ps(hf(rd16(b)))));
    o.m[0] = _mm256_mul_ps(u8f(_mm_cvtsi64_si128((long long) m)), _mm256_set1_ps(-hf(rd16(b + 2))));
}
struct SQ4K { static constexpr bool SG = false; static constexpr int MM = 8, BY = 144; static inline void get(const uint8_t* b, Sup& o) {
    k45_scales(b, o);
    for (int j = 0; j < 4; ++j) { const __m256i x = ld32(b + 16 + 32 * j); codes2(o, j, _mm256_and_si256(x, m4()), _mm256_and_si256(_mm256_srli_epi16(x, 4), m4())); }
} };
struct SQ5K { static constexpr bool SG = false; static constexpr int MM = 8, BY = 176; static inline void get(const uint8_t* b, Sup& o) {
    k45_scales(b, o);
    const __m256i qh = ld32(b + 16), k16 = _mm256_set1_epi8(16);
    for (int j = 0; j < 4; ++j) {
        const __m256i x = ld32(b + 48 + 32 * j);
        const __m128i up = _mm_cvtsi32_si128(4 - 2 * j < 0 ? 0 : 4 - 2 * j), dn = _mm_cvtsi32_si128(2 * j - 4 < 0 ? 0 : 2 * j - 4);
        const __m128i up1 = _mm_cvtsi32_si128(3 - 2 * j < 0 ? 0 : 3 - 2 * j), dn1 = _mm_cvtsi32_si128(2 * j - 3 < 0 ? 0 : 2 * j - 3);
        const __m256i h0 = _mm256_and_si256(_mm256_srl_epi16(_mm256_sll_epi16(qh, up), dn), k16), h1 = _mm256_and_si256(_mm256_srl_epi16(_mm256_sll_epi16(qh, up1), dn1), k16);
        codes2(o, j, _mm256_or_si256(_mm256_and_si256(x, m4()), h0), _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(x, 4), m4()), h1));
    }
} };
static inline void off16(Sup& o, __m256 lo, __m256 hi, float k) { const __m256 f = _mm256_set1_ps(-k); o.m[0] = _mm256_mul_ps(lo, f); o.m[1] = _mm256_mul_ps(hi, f); }
struct SQ6K { static constexpr bool SG = false; static constexpr int MM = 16, BY = 210; static inline void get(const uint8_t* b, Sup& o) {
    const __m256 d = _mm256_set1_ps(hf(rd16(b + 208)));
    const __m128i s = _mm_loadu_si128((const __m128i*) (b + 192));
    const __m256 lo = _mm256_mul_ps(i8f(s), d), hi = _mm256_mul_ps(i8f(_mm_unpackhi_epi64(s, s)), d);
    sup16(o, lo, hi); off16(o, lo, hi, 32);
    const __m256i m30 = _mm256_set1_epi8(0x30);
    for (int n = 0; n < 2; ++n) {
        const __m256i a = ld32(b + 64 * n), c = ld32(b + 64 * n + 32), q = ld32(b + 128 + 32 * n);
        codes2(o, 2 * n, _mm256_or_si256(_mm256_and_si256(a, m4()), _mm256_and_si256(_mm256_slli_epi16(q, 4), m30)), _mm256_or_si256(_mm256_and_si256(c, m4()), _mm256_and_si256(_mm256_slli_epi16(q, 2), m30)));
        codes2(o, 2 * n + 1, _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(a, 4), m4()), _mm256_and_si256(q, m30)), _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(c, 4), m4()), _mm256_and_si256(_mm256_srli_epi16(q, 2), m30)));
    }
} };
struct SQ2K { static constexpr bool SG = false; static constexpr int MM = 16, BY = 84; static inline void get(const uint8_t* b, Sup& o) {
    const __m128i s = _mm_loadu_si128((const __m128i*) b), f = _mm_set1_epi8(15), a = _mm_and_si128(s, f), z = _mm_and_si128(_mm_srli_epi16(s, 4), f);
    const __m256 d = _mm256_set1_ps(hf(rd16(b + 80))), m = _mm256_set1_ps(-hf(rd16(b + 82)));
    sup16(o, _mm256_mul_ps(u8f(a), d), _mm256_mul_ps(u8f(_mm_unpackhi_epi64(a, a)), d));
    o.m[0] = _mm256_mul_ps(u8f(z), m); o.m[1] = _mm256_mul_ps(u8f(_mm_unpackhi_epi64(z, z)), m);
    const __m256i m3 = _mm256_set1_epi8(3);
    for (int n = 0; n < 2; ++n) {
        const __m256i x = ld32(b + 16 + 32 * n);
        codes2(o, 2 * n, _mm256_and_si256(x, m3), _mm256_and_si256(_mm256_srli_epi16(x, 2), m3));
        codes2(o, 2 * n + 1, _mm256_and_si256(_mm256_srli_epi16(x, 4), m3), _mm256_and_si256(_mm256_srli_epi16(x, 6), m3));
    }
} };
struct SQ3K { static constexpr bool SG = false; static constexpr int MM = 16, BY = 110; static inline void get(const uint8_t* b, Sup& o) {
    const uint64_t x8 = (uint64_t) rd32(b + 96) | (uint64_t) rd32(b + 100) << 32, t2 = rd32(b + 104), k15 = 0x0f0f0f0f0f0f0f0fULL;
    const uint64_t up0 = (t2 & 0x03030303u) << 4 | (uint64_t) ((t2 >> 2 & 0x03030303u) << 4) << 32, up1 = (t2 >> 4 & 0x03030303u) << 4 | (uint64_t) ((t2 >> 6 & 0x03030303u) << 4) << 32;
    const __m128i sc = _mm_sub_epi8(_mm_set_epi64x((long long) ((x8 >> 4 & k15) | up1), (long long) ((x8 & k15) | up0)), _mm_set1_epi8(32));
    const __m256 d = _mm256_set1_ps(hf(rd16(b + 108)));
    const __m256 lo = _mm256_mul_ps(i8f(sc), d), hi = _mm256_mul_ps(i8f(_mm_unpackhi_epi64(sc, sc)), d);
    sup16(o, lo, hi); off16(o, lo, hi, 4);
    const __m256i m3 = _mm256_set1_epi8(3), k4 = _mm256_set1_epi8(4), h = ld32(b);
    for (int n = 0; n < 2; ++n) {
        const __m256i x = ld32(b + 32 + 32 * n);
        const __m256i h0 = n ? _mm256_srli_epi16(h, 2) : _mm256_slli_epi16(h, 2), h1 = n ? _mm256_srli_epi16(h, 3) : _mm256_slli_epi16(h, 1);
        const __m256i h2 = n ? _mm256_srli_epi16(h, 4) : h, h3 = n ? _mm256_srli_epi16(h, 5) : _mm256_srli_epi16(h, 1);
        codes2(o, 2 * n, _mm256_or_si256(_mm256_and_si256(x, m3), _mm256_and_si256(h0, k4)), _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(x, 2), m3), _mm256_and_si256(h1, k4)));
        codes2(o, 2 * n + 1, _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(x, 4), m3), _mm256_and_si256(h2, k4)), _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(x, 6), m3), _mm256_and_si256(h3, k4)));
    }
} };
// two units of 4-bit codes from two blocks of 2 P bytes, their codes O bytes in; bits: a fifth bit for each
template <int P, int O> static inline void nib2(Sup& o, int j, const uint8_t* b) {
#if defined(TLM_K_512)
    alignas(64) static const uint16_t ix[32] = {
#define I8(k) (k), (k) + 1, (k) + 2, (k) + 3, (k) + 4, (k) + 5, (k) + 6, (k) + 7
        I8(O / 2), I8(O / 2), I8(P + O / 2), I8(P + O / 2) };
#undef I8
    const __m512i x = _mm512_permutexvar_epi16(_mm512_load_si512(ix), _mm512_maskz_loadu_epi16((__mmask32) ((1ull << 2 * P) - 1), b));
    const __m512i sh = _mm512_set_epi64(0x0004000400040004, 0x0004000400040004, 0, 0, 0x0004000400040004, 0x0004000400040004, 0, 0);
    o.c[j] = _mm512_and_si512(_mm512_srlv_epi16(x, sh), _mm512_set1_epi8(15));
#else
    codes2(o, j, nib16v(b + O), nib16v(b + 2 * P + O));
#endif
}
static inline void fifth(Sup& o, int j, uint32_t lo, uint32_t hi) {
#if defined(TLM_K_512)
    o.c[j] = _mm512_mask_add_epi8(o.c[j], (__mmask64) (lo | (uint64_t) hi << 32), o.c[j], _mm512_set1_epi8(16));
#else
    o.c[2 * j] = _mm256_or_si256(o.c[2 * j], bits32(lo)); o.c[2 * j + 1] = _mm256_or_si256(o.c[2 * j + 1], bits32(hi));
#endif
}
static inline void look(Sup& o, int j, __m256i t) {     // codes to levels
#if defined(TLM_K_512)
    o.c[j] = _mm512_shuffle_epi8(_mm512_broadcast_i64x4(t), o.c[j]);
#else
    o.c[2 * j] = _mm256_shuffle_epi8(t, o.c[2 * j]); o.c[2 * j + 1] = _mm256_shuffle_epi8(t, o.c[2 * j + 1]);
#endif
}
// eight blocks of 32 numbers, SZ bytes each, their scale (a half float) first
template <int SZ> static inline __m256 half8(const uint8_t* b) {
    return _mm256_cvtph_ps(_mm_setr_epi16((short) rd16(b), (short) rd16(b + SZ), (short) rd16(b + 2 * SZ), (short) rd16(b + 3 * SZ),
                                          (short) rd16(b + 4 * SZ), (short) rd16(b + 5 * SZ), (short) rd16(b + 6 * SZ), (short) rd16(b + 7 * SZ)));
}
// a scale and a minimum (two half floats) first
template <int SZ> static inline void pair8(const uint8_t* b, Sup& o) {
    const __m256i x = _mm256_setr_epi32((int) rd32(b), (int) rd32(b + SZ), (int) rd32(b + 2 * SZ), (int) rd32(b + 3 * SZ), (int) rd32(b + 4 * SZ), (int) rd32(b + 5 * SZ), (int) rd32(b + 6 * SZ), (int) rd32(b + 7 * SZ));
    const __m256i p = _mm256_permute4x64_epi64(_mm256_packus_epi32(_mm256_and_si256(x, _mm256_set1_epi32(0xffff)), _mm256_srli_epi32(x, 16)), 0xd8);
    sup8(o, _mm256_cvtph_ps(_mm256_castsi256_si128(p)));
    o.m[0] = _mm256_cvtph_ps(_mm256_extracti128_si256(p, 1));
}
static inline void off8(Sup& o, __m256 s, float k) { sup8(o, s); o.m[0] = _mm256_mul_ps(s, _mm256_set1_ps(-k)); }
struct SQ40 { static constexpr bool SG = false; static constexpr int MM = 8, BY = 144; static inline void get(const uint8_t* b, Sup& o) {
    off8(o, half8<18>(b), 8);
    for (int j = 0; j < 4; ++j) nib2<9, 2>(o, j, b + 36 * j);
} };
struct SQ41 { static constexpr bool SG = false; static constexpr int MM = 8, BY = 160; static inline void get(const uint8_t* b, Sup& o) {
    pair8<20>(b, o);
    for (int j = 0; j < 4; ++j) nib2<10, 4>(o, j, b + 40 * j);
} };
struct SQ50 { static constexpr bool SG = false; static constexpr int MM = 8, BY = 176; static inline void get(const uint8_t* b, Sup& o) {
    off8(o, half8<22>(b), 16);
    for (int j = 0; j < 4; ++j) { const uint8_t* p = b + 44 * j; nib2<11, 6>(o, j, p); fifth(o, j, rd32(p + 2), rd32(p + 24)); }
} };
struct SQ51 { static constexpr bool SG = false; static constexpr int MM = 8, BY = 192; static inline void get(const uint8_t* b, Sup& o) {
    pair8<24>(b, o);
    for (int j = 0; j < 4; ++j) { const uint8_t* p = b + 48 * j; nib2<12, 8>(o, j, p); fifth(o, j, rd32(p + 4), rd32(p + 28)); }
} };
// TQ1_0: five digits of base 3 in a byte. Digit n of x is how many thirds of 256 (x 3^n mod 256) reaches, and times 3 in
// bytes is two additions. Units 0 to 4: bytes 0-31; 5 and 6: bytes 32-47, two digits each; 7: their last, then bytes 48-51's.
static inline __m256i thirds(__m256i y) {
    const __m256i one = _mm256_set1_epi8(1);
    return _mm256_add_epi8(_mm256_and_si256(_mm256_cmpeq_epi8(_mm256_max_epu8(y, _mm256_set1_epi8(86)), y), one), _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_max_epu8(y, _mm256_set1_epi8((char) 171)), y), one));
}
static inline __m256i x3(__m256i y) { return _mm256_add_epi8(_mm256_add_epi8(y, y), y); }
struct STQ1 { static constexpr bool SG = false; static constexpr int MM = 8, BY = 54; static inline void get(const uint8_t* b, Sup& o) {
    off8(o, _mm256_set1_ps(hf(rd16(b + 52))), 1);
    const __m256i a0 = ld32(b), a1 = x3(a0), a2 = x3(a1), a3 = x3(a2), a4 = x3(a3);
    const __m128i c0 = _mm_loadu_si128((const __m128i*) (b + 32)), t0 = _mm_set1_epi32((int) rd32(b + 48));
    const __m256i c = _mm256_set_m128i(c0, c0), c3 = x3(c), c9 = x3(c3), c27 = x3(c9), c81 = x3(c27);
    const __m256i t = _mm256_set_m128i(t0, t0), t3 = x3(t), t9 = x3(t3), t27 = x3(t9);
    const __m256i last = _mm256_blend_epi32(_mm256_blend_epi32(c81, t, 0x10), _mm256_blend_epi32(_mm256_blend_epi32(t3, t9, 0x40), t27, 0x80), 0xe0);
    codes2(o, 0, thirds(a0), thirds(a1)); codes2(o, 1, thirds(a2), thirds(a3));
    codes2(o, 2, thirds(a4), thirds(_mm256_blend_epi32(c, c3, 0xf0))); codes2(o, 3, thirds(_mm256_blend_epi32(c9, c27, 0xf0)), thirds(last));
} };
struct SQ1 { static constexpr bool SG = false; static constexpr int MM = 8, BY = 36; static inline void get(const uint8_t* b, Sup& o) {   // a bit: d or -d
    const __m256 d = _mm256_set_m128(_mm_set1_ps(hf(rd16(b + 18))), _mm_set1_ps(hf(rd16(b))));
    sup8(o, _mm256_add_ps(d, d)); o.m[0] = _mm256_sub_ps(_mm256_setzero_ps(), d);
    for (int j = 0; j < 4; ++j) {
        const uint8_t* p = b + 2 + 8 * j + 2 * (j / 2);
#if defined(TLM_K_512)
        o.c[j] = _mm512_maskz_set1_epi8((__mmask64) (rd32(p) | (uint64_t) rd32(p + 4) << 32), 1);
#else
        const __m256i l = bits32(rd32(p)), h = bits32(rd32(p + 4));    // (16 or 0)
        codes2(o, j, _mm256_srli_epi16(l, 4), _mm256_srli_epi16(h, 4));
#endif
    }
} };
struct SQ2 { static constexpr bool SG = false; static constexpr int MM = 8, BY = 72; static inline void get(const uint8_t* b, Sup& o) {
    const __m128 d = _mm_cvtph_ps(_mm_setr_epi16((short) rd16(b), (short) rd16(b + 18), (short) rd16(b + 36), (short) rd16(b + 54), 0, 0, 0, 0));
    off8(o, _mm256_permutevar8x32_ps(_mm256_castps128_ps256(d), _mm256_setr_epi32(0, 0, 1, 1, 2, 2, 3, 3)), 1);
    for (int j = 0; j < 4; ++j) {                       // a byte's four codes, each moved to a byte of its own
        const __m128i p = _mm_loadu_si128((const __m128i*) (b + 18 * j + 2));
        auto open = [](__m256i x) { x = _mm256_or_si256(x, _mm256_slli_epi32(x, 12)); return _mm256_and_si256(_mm256_or_si256(x, _mm256_slli_epi32(x, 6)), _mm256_set1_epi8(3)); };
        codes2(o, j, open(_mm256_cvtepu8_epi32(p)), open(_mm256_cvtepu8_epi32(_mm_unpackhi_epi64(p, p))));
    }
} };
struct STQ2 { static constexpr bool SG = false; static constexpr int MM = 8, BY = 66; static inline void get(const uint8_t* b, Sup& o) {
    off8(o, _mm256_set1_ps(hf(rd16(b + 64))), 1);
    const __m256i m3 = _mm256_set1_epi8(3);
    for (int h = 0; h < 2; ++h) {
        const __m256i x = ld32(b + 32 * h);
        codes2(o, 2 * h, _mm256_and_si256(x, m3), _mm256_and_si256(_mm256_srli_epi16(x, 2), m3));
        codes2(o, 2 * h + 1, _mm256_and_si256(_mm256_srli_epi16(x, 4), m3), _mm256_and_si256(_mm256_srli_epi16(x, 6), m3));
    }
} };
static inline uint64_t nibs(uint32_t v) {               // 8 nibbles to 8 bytes
    uint64_t x = v;
    x = (x | x << 16) & 0x0000ffff0000ffffULL; x = (x | x << 8) & 0x00ff00ff00ff00ffULL;
    return (x | x << 4) & 0x0f0f0f0f0f0f0f0fULL;
}
static inline uint64_t pairs(uint32_t v) {              // 8 pairs of bits to 8 bytes
    uint64_t x = v;
    x = (x | x << 24) & 0x000000ff000000ffULL; x = (x | x << 12) & 0x000f000f000f000fULL;
    return (x | x << 6) & 0x0303030303030303ULL;
}
static inline __m256i up128(__m256i c) { return kSgn ? c : _mm256_xor_si256(c, _mm256_set1_epi8((char) 0x80)); }
constexpr int kBig8 = kSgn ? 0 : 8, kBig16 = kSgn ? 0 : 16;
struct SQ80 { static constexpr bool SG = kSgn; static constexpr int MM = kBig8, BY = 272; static inline void get(const uint8_t* b, Sup& o) {
    off8(o, half8<34>(b), 128);
    for (int j = 0; j < 4; ++j) codes2(o, j, up128(ld32(b + 68 * j + 2)), up128(ld32(b + 68 * j + 36)));
} };
struct SIQ4NL { static constexpr bool SG = kSgn; static constexpr int MM = kBig8, BY = 144; static inline void get(const uint8_t* b, Sup& o) {
    off8(o, half8<18>(b), 128);
    const __m256i t = up128(tab256(k_iq4nl_h));
    for (int j = 0; j < 4; ++j) { nib2<9, 2>(o, j, b + 36 * j); look(o, j, t); }
} };
struct SIQ4XS { static constexpr bool SG = kSgn; static constexpr int MM = kBig8, BY = 136; static inline void get(const uint8_t* b, Sup& o) {
    const uint32_t lo = rd32(b + 4), sh = rd16(b + 2);
    const uint64_t s = nibs(lo) | pairs(sh) << 4;
    off8(o, _mm256_mul_ps(_mm256_sub_ps(u8f(_mm_cvtsi64_si128((long long) s)), _mm256_set1_ps(32.0f)), _mm256_set1_ps(hf(rd16(b)))), 128);
    const __m256i t = up128(tab256(k_iq4nl_h));
    for (int j = 0; j < 4; ++j) { nib2<8, 0>(o, j, b + 8 + 32 * j); look(o, j, t); }
} };
struct SMXFP4 { static constexpr bool SG = kSgn; static constexpr int MM = kBig8, BY = 136; static inline void get(const uint8_t* b, Sup& o) {
    const float* e = tabs().e8m0h;
    off8(o, _mm256_setr_ps(e[b[0]], e[b[17]], e[b[34]], e[b[51]], e[b[68]], e[b[85]], e[b[102]], e[b[119]]), 128);
    const __m256i t = up128(tab256(k_fp4_h));
    for (int j = 0; j < 4; ++j) codes2(o, j, _mm256_shuffle_epi8(t, nib16v(b + 34 * j + 1)), _mm256_shuffle_epi8(t, nib16v(b + 34 * j + 18)));
} };
struct SNVFP4 { static constexpr bool SG = kSgn; static constexpr int MM = kBig16, BY = 144; static inline void get(const uint8_t* b, Sup& o) {
    // (a scale's 7 bits put in a float's places are the scale over 2^120)
    const __m128i s = _mm_setr_epi32((int) rd32(b), (int) rd32(b + 36), (int) rd32(b + 72), (int) rd32(b + 108));
    const __m256 k = _mm256_set1_ps(0.5f * 1.329227995784916e36f);
    const __m256 lo = _mm256_mul_ps(_mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu8_epi32(s), 20)), k);
    const __m256 hi = _mm256_mul_ps(_mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu8_epi32(_mm_unpackhi_epi64(s, s)), 20)), k);
    sup16(o, lo, hi); off16(o, lo, hi, 128);
    const __m256i t = up128(tab256(k_fp4_h));
    for (int j = 0; j < 4; ++j) {                       // a byte's two codes sit 8 numbers apart
        const __m256i x = ld32(b + 36 * j + 4), l = _mm256_and_si256(x, m4()), h = _mm256_and_si256(_mm256_srli_epi16(x, 4), m4());
        const __m256i a = _mm256_unpacklo_epi64(l, h), c = _mm256_unpackhi_epi64(l, h);   // [0 | 2], [1 | 3]
        codes2(o, j, _mm256_shuffle_epi8(t, _mm256_permute2x128_si256(a, c, 0x20)), _mm256_shuffle_epi8(t, _mm256_permute2x128_si256(a, c, 0x31)));
    }
} };
// the formats read through code tables: 64 levels (>= 0), and a bit for each that is negative
#if defined(TLM_K_512)
static inline void signed1(Sup& o, int j, __m512i g, uint64_t neg) {
    const __m512i k = _mm512_set1_epi8((char) kOff);
    o.c[j] = _mm512_mask_sub_epi8(_mm512_add_epi8(k, g), (__mmask64) neg, k, g);
}
static inline __m512i idx16(const uint8_t* p) { return _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i*) p)); }
#endif
static inline void signed2(Sup& o, int j, __m256i a, __m256i c, uint64_t neg) {
#if defined(TLM_K_512)
    const __m512i g = two(a, c), k = _mm512_set1_epi8((char) kOff);
    o.c[j] = _mm512_mask_sub_epi8(_mm512_add_epi8(k, g), (__mmask64) neg, k, g);
#else
    const __m256i sh = _mm256_setr_epi64x(0, 0x0101010101010101, 0x0202020202020202, 0x0303030303030303), bit = _mm256_set1_epi64x((long long) 0x8040201008040201ULL), k = _mm256_set1_epi8((char) kOff);
    const __m256i m0 = _mm256_cmpeq_epi8(_mm256_and_si256(_mm256_shuffle_epi8(_mm256_set1_epi32((int) (uint32_t) neg), sh), bit), bit);
    const __m256i m1 = _mm256_cmpeq_epi8(_mm256_and_si256(_mm256_shuffle_epi8(_mm256_set1_epi32((int) (uint32_t) (neg >> 32)), sh), bit), bit);
    o.c[2 * j] = _mm256_add_epi8(k, _mm256_sub_epi8(_mm256_xor_si256(a, m0), m0));
    o.c[2 * j + 1] = _mm256_add_epi8(k, _mm256_sub_epi8(_mm256_xor_si256(c, m1), m1));
#endif
}
// 7 signs in each byte, the eighth so that their count is even
static inline uint64_t signs7(uint64_t x) {
    uint64_t p = x ^ (x >> 4 & 0x0f0f0f0f0f0f0f0fULL);
    p ^= p >> 2 & 0x3f3f3f3f3f3f3f3fULL;
    p ^= p >> 1;
    return x | (p & 0x0101010101010101ULL) << 7;
}
// the low 28 bits of a word (two words): 7 to a byte. (By shifts: pdep is very slow on the first two Ryzen generations.)
static inline uint64_t sevens(uint64_t x) {
#if defined(TLM_K_VNNI) || defined(TLM_K_512)
    return _pdep_u64(_pext_u64(x, 0x0fffffff0fffffffULL), 0x7f7f7f7f7f7f7f7fULL);
#endif
    x = (x & 0x00003fff00003fffULL) | (x & 0x0fffc0000fffc000ULL) << 2;
    return (x & 0x007f007f007f007fULL) | (x & 0x3f803f803f803f80ULL) << 1;
}
static inline __m256i q4(uint64_t a, uint64_t b, uint64_t c, uint64_t d) { return _mm256_set_epi64x((long long) d, (long long) c, (long long) b, (long long) a); }
static inline uint64_t rd64(const uint8_t* p) { uint64_t v; memcpy(&v, p, 8); return v; }
static inline __m256 half_up(__m256 v, float d) { return _mm256_mul_ps(_mm256_add_ps(v, _mm256_set1_ps(0.5f)), _mm256_set1_ps(d)); }   // d (v + 1/2)
static inline void nib_scales(Sup& o, const uint8_t* p, float d) {   // 16 scales of 4 bits: d (s + 1/2)
    const __m128i x = _mm_loadl_epi64((const __m128i*) p), f = _mm_set1_epi8(15), s = _mm_unpacklo_epi8(_mm_and_si128(x, f), _mm_and_si128(_mm_srli_epi16(x, 4), f));
    const __m256 lo = half_up(u8f(s), d), hi = half_up(u8f(_mm_unpackhi_epi64(s, s)), d);
    sup16(o, lo, hi); off16(o, lo, hi, kOff);
}
struct SIQ2XXS { static constexpr bool SG = false; static constexpr int MM = 8, BY = 66; static inline void get(const uint8_t* b, Sup& o) {
    const uint64_t* T2 = g_ct.g2xxs;
    const __m256i w0 = ld32(b + 2), w1 = ld32(b + 34);
    const __m256i hi = _mm256_permute4x64_epi64(_mm256_castps_si256(_mm256_shuffle_ps(_mm256_castsi256_ps(w0), _mm256_castsi256_ps(w1), 0xdd)), 0xd8);   // each unit's second word
    off8(o, half_up(_mm256_cvtepi32_ps(_mm256_srli_epi32(hi, 28)), hf(rd16(b)) * 0.25f), kOff);
    for (int j = 0; j < 4; ++j) {
        const uint8_t* q = b + 2 + 16 * j;
        const uint64_t x = rd64(q), y = rd64(q + 8);
        signed2(o, j, q4(T2[x & 255], T2[x >> 8 & 255], T2[x >> 16 & 255], T2[x >> 24 & 255]), q4(T2[y & 255], T2[y >> 8 & 255], T2[y >> 16 & 255], T2[y >> 24 & 255]),
                signs7(sevens((x >> 32 & 0xfffffff) | (y >> 32 & 0xfffffff) << 32)));
    }
} };
struct SIQ2XS { static constexpr bool SG = false; static constexpr int MM = 16, BY = 74; static inline void get(const uint8_t* b, Sup& o) {
    const uint64_t* T2 = g_ct.g2xs;
    nib_scales(o, b + 66, hf(rd16(b)) * 0.25f);
    for (int j = 0; j < 4; ++j) {
        const uint64_t x = rd64(b + 2 + 16 * j), y = rd64(b + 10 + 16 * j);
        auto top = [](uint64_t v) { v = v >> 9 & 0x007f007f007f007fULL; v = (v | v >> 8) & 0x0000ffff0000ffffULL; return (v | v >> 16) & 0xffffffffULL; };
        signed2(o, j, q4(T2[x & 511], T2[x >> 16 & 511], T2[x >> 32 & 511], T2[x >> 48 & 511]), q4(T2[y & 511], T2[y >> 16 & 511], T2[y >> 32 & 511], T2[y >> 48 & 511]),
                signs7(top(x) | top(y) << 32));
    }
} };
struct SIQ2S { static constexpr bool SG = false; static constexpr int MM = 16, BY = 82; static inline void get(const uint8_t* b, Sup& o) {
    const uint64_t* T2 = g_ct.g2s;
    nib_scales(o, b + 74, hf(rd16(b)) * 0.25f);
    for (int j = 0; j < 4; ++j) {
        const uint64_t q = rd64(b + 2 + 8 * j), h = (uint64_t) rd16(b + 66 + 2 * j) << 8;   // (two more bits for each)
        signed2(o, j, q4(T2[(q & 255) | (h & 768)], T2[(q >> 8 & 255) | (h >> 2 & 768)], T2[(q >> 16 & 255) | (h >> 4 & 768)], T2[(q >> 24 & 255) | (h >> 6 & 768)]),
                q4(T2[(q >> 32 & 255) | (h >> 8 & 768)], T2[(q >> 40 & 255) | (h >> 10 & 768)], T2[(q >> 48 & 255) | (h >> 12 & 768)], T2[(q >> 56) | (h >> 14 & 768)]), rd64(b + 34 + 8 * j));
    }
} };
static inline __m256i d8(const uint32_t* t, uint64_t q, uint64_t h) {   // 8 rows of 4 levels; h: a ninth index bit for each, from bit 8 on
    return _mm256_setr_epi32((int) t[(q & 255) | (h & 256)], (int) t[(q >> 8 & 255) | (h >> 1 & 256)], (int) t[(q >> 16 & 255) | (h >> 2 & 256)], (int) t[(q >> 24 & 255) | (h >> 3 & 256)],
                             (int) t[(q >> 32 & 255) | (h >> 4 & 256)], (int) t[(q >> 40 & 255) | (h >> 5 & 256)], (int) t[(q >> 48 & 255) | (h >> 6 & 256)], (int) t[(q >> 56) | (h >> 7 & 256)]);
}
struct SIQ3XXS { static constexpr bool SG = false; static constexpr int MM = 8, BY = 98; static inline void get(const uint8_t* b, Sup& o) {
    off8(o, half_up(_mm256_cvtepi32_ps(_mm256_srli_epi32(ld32(b + 66), 28)), hf(rd16(b)) * 0.5f), kOff);
    for (int j = 0; j < 4; ++j) {
        const uint64_t s = rd64(b + 66 + 8 * j);
#if defined(TLM_K_512)
        signed1(o, j, _mm512_i32gather_epi32(idx16(b + 2 + 16 * j), g_ct.g3xxs, 4), signs7(sevens(s & 0x0fffffff0fffffffULL)));
        continue;
#endif
        signed2(o, j, d8(g_ct.g3xxs, rd64(b + 2 + 16 * j), 0), d8(g_ct.g3xxs, rd64(b + 10 + 16 * j), 0), signs7(sevens(s & 0x0fffffff0fffffffULL)));
    }
} };
struct SIQ3S { static constexpr bool SG = false; static constexpr int MM = 8, BY = 110; static inline void get(const uint8_t* b, Sup& o) {
    const uint64_t s = nibs(rd32(b + 106)) << 1 | 0x0101010101010101ULL;   // 2 s + 1
    off8(o, _mm256_mul_ps(u8f(_mm_cvtsi64_si128((long long) s)), _mm256_set1_ps(hf(rd16(b)))), kOff);
#if defined(TLM_K_512)
    for (int j = 0; j < 4; ++j) {
        const __m512i i = idx16(b + 2 + 16 * j);
        signed1(o, j, _mm512_i32gather_epi32(_mm512_mask_add_epi32(i, (__mmask16) rd16(b + 66 + 2 * j), i, _mm512_set1_epi32(256)), g_ct.g3s, 4), rd64(b + 74 + 8 * j));
    }
    return;
#endif
    for (int j = 0; j < 4; ++j)
        signed2(o, j, d8(g_ct.g3s, rd64(b + 2 + 16 * j), (uint64_t) b[66 + 2 * j] << 8), d8(g_ct.g3s, rd64(b + 10 + 16 * j), (uint64_t) b[67 + 2 * j] << 8), rd64(b + 74 + 8 * j));
} };
// IQ1: levels -8, 0, 8, then one more or (where the bit is set) one less
static inline void nudge2(Sup& o, int j, __m256i a, __m256i c, uint64_t less) {
#if defined(TLM_K_512)
    const __m512i g = _mm512_add_epi8(two(a, c), _mm512_set1_epi8((char) (kOff + 1)));
    o.c[j] = _mm512_mask_sub_epi8(g, (__mmask64) less, g, _mm512_set1_epi8(2));
#else
    Sup t;
    signed2(t, 0, _mm256_set1_epi8(1), _mm256_set1_epi8(1), less);
    o.c[2 * j] = _mm256_add_epi8(a, t.c[0]); o.c[2 * j + 1] = _mm256_add_epi8(c, t.c[1]);
#endif
}
struct SIQ1S { static constexpr bool SG = false; static constexpr int MM = 8, BY = 50; static inline void get(const uint8_t* b, Sup& o) {
    const uint64_t* T1 = g_ct.g1s8;
    const __m128i h = _mm_loadu_si128((const __m128i*) (b + 34));
    const __m128i s = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(h, 11), _mm_set1_epi16(14)), _mm_set1_epi16(1));   // 2 s + 1
    off8(o, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepu16_epi32(s)), _mm256_set1_ps(hf(rd16(b)) * 0.125f)), kOff);
    for (int j = 0; j < 4; ++j) {
        const uint64_t q = rd64(b + 2 + 8 * j), h0 = (uint64_t) rd16(b + 34 + 4 * j) << 8, h1 = (uint64_t) rd16(b + 36 + 4 * j) << 8;
        nudge2(o, j, q4(T1[(q & 255) | (h0 & 1792)], T1[(q >> 8 & 255) | (h0 >> 3 & 1792)], T1[(q >> 16 & 255) | (h0 >> 6 & 1792)], T1[(q >> 24 & 255) | (h0 >> 9 & 1792)]),
               q4(T1[(q >> 32 & 255) | (h1 & 1792)], T1[(q >> 40 & 255) | (h1 >> 3 & 1792)], T1[(q >> 48 & 255) | (h1 >> 6 & 1792)], T1[(q >> 56) | (h1 >> 9 & 1792)]),
               ((uint64_t) 0 - (h0 >> 23)) >> 32 | ((uint64_t) 0 - (h1 >> 23)) << 32);
    }
} };
#if defined(TLM_K_VNNI) || defined(TLM_K_512)
struct SIQ1M { static constexpr bool SG = false; static constexpr int MM = 16, BY = 56; static inline void get(const uint8_t* b, Sup& o) {
    const uint64_t* T1 = g_ct.g1s8;
    const uint64_t w = rd64(b + 48);
    const float d = hf((uint16_t) _pext_u64(w, 0xf000f000f000f000ULL)) * 0.125f;
    const uint64_t f = _pext_u64(w, 0x0fff0fff0fff0fffULL), k = 0x0e0e0e0e0e0e0e0eULL, one = 0x0101010101010101ULL;
    const __m128i s = _mm_set_epi64x((long long) (_pdep_u64(f >> 24, k) | one), (long long) (_pdep_u64(f, k) | one));
    const __m256 dv = _mm256_set1_ps(d), lo = _mm256_mul_ps(u8f(s), dv), hi = _mm256_mul_ps(u8f(_mm_unpackhi_epi64(s, s)), dv);
    sup16(o, lo, hi); off16(o, lo, hi, kOff);
    for (int j = 0; j < 4; ++j) {
        const uint64_t q = rd64(b + 8 * j), h = (uint64_t) rd32(b + 32 + 4 * j) << 8;       // 4 bits a group: 3 of its row, 1 for less
        nudge2(o, j, q4(T1[(q & 255) | (h & 1792)], T1[(q >> 8 & 255) | (h >> 4 & 1792)], T1[(q >> 16 & 255) | (h >> 8 & 1792)], T1[(q >> 24 & 255) | (h >> 12 & 1792)]),
               q4(T1[(q >> 32 & 255) | (h >> 16 & 1792)], T1[(q >> 40 & 255) | (h >> 20 & 1792)], T1[(q >> 48 & 255) | (h >> 24 & 1792)], T1[(q >> 56) | (h >> 28 & 1792)]),
               _pdep_u64(_pext_u64(h >> 8, 0x88888888u), one) * 255);
    }
} };
#endif

// one input's part of one block. f0, f1: its running sums; g: its offsets'
#if defined(TLM_K_512)
template <int MM, bool SG> static inline void sup_one(const Sup& s, const ActRow& a, size_t i, SV& f0, SV&, __m256& g) {
    const int8_t* q = a.q + i * 256;
    const SI d0 = sdotx<SG>(s.c[0], _mm512_loadu_si512(q)), d1 = sdotx<SG>(s.c[1], _mm512_loadu_si512(q + 64));
    const SI d2 = sdotx<SG>(s.c[2], _mm512_loadu_si512(q + 128)), d3 = sdotx<SG>(s.c[3], _mm512_loadu_si512(q + 192));
    const SI e = _mm512_add_epi32(_mm512_unpacklo_epi32(d0, d1), _mm512_unpackhi_epi32(d0, d1)), h = _mm512_add_epi32(_mm512_unpacklo_epi32(d2, d3), _mm512_unpackhi_epi32(d2, d3));
    const SI k = _mm512_add_epi32(_mm512_unpacklo_epi64(e, h), _mm512_unpackhi_epi64(e, h));
    const SV in = _mm512_permutexvar_ps(g_ord8(), _mm512_castps256_ps512(_mm256_loadu_ps(a.d + i * 8)));
    f0 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(k), _mm512_mul_ps(s.s[0], in), f0);
#else
template <int V2, bool SG> static inline void sup_half(const Sup& s, const int8_t* p, __m256 dd, SV& f) {
    const SI d0 = sdotx<SG>(s.c[4 * V2], ld32((const uint8_t*) p)), d1 = sdotx<SG>(s.c[4 * V2 + 1], ld32((const uint8_t*) p + 32)), d2 = sdotx<SG>(s.c[4 * V2 + 2], ld32((const uint8_t*) p + 64)), d3 = sdotx<SG>(s.c[4 * V2 + 3], ld32((const uint8_t*) p + 96));
    const SI e = _mm256_add_epi32(_mm256_unpacklo_epi32(d0, d1), _mm256_unpackhi_epi32(d0, d1)), h = _mm256_add_epi32(_mm256_unpacklo_epi32(d2, d3), _mm256_unpackhi_epi32(d2, d3));
    const SI k = _mm256_add_epi32(_mm256_unpacklo_epi64(e, h), _mm256_unpackhi_epi64(e, h));
    f = _mm256_fmadd_ps(_mm256_cvtepi32_ps(k), _mm256_mul_ps(s.s[V2], _mm256_permute2f128_ps(dd, dd, V2 ? 0x11 : 0x00)), f);
}
template <int MM, bool SG> static inline void sup_one(const Sup& s, const ActRow& a, size_t i, SV& f0, SV& f1, __m256& g) {
    const __m256 dd = _mm256_loadu_ps(a.d + i * 8);
    sup_half<0, SG>(s, a.q + i * 256, dd, f0);
    sup_half<1, SG>(s, a.q + i * 256 + 128, dd, f1);
#endif
    if constexpr (MM == 8) g = _mm256_fmadd_ps(s.m[0], _mm256_loadu_ps(a.ds + i * 8), g);
    else if constexpr (MM == 16) g = _mm256_fmadd_ps(s.m[1], _mm256_loadu_ps(a.ds16 + i * 16 + 8), _mm256_fmadd_ps(s.m[0], _mm256_loadu_ps(a.ds16 + i * 16), g));
}
static inline float sup_sum(SV f0, SV f1, __m256 g) {
#if defined(TLM_K_512)
    (void) f1;
    return hsum256(_mm256_add_ps(_mm256_add_ps(_mm512_castps512_ps256(f0), _mm512_extractf32x8_ps(f0, 1)), g));
#else
    return hsum256(_mm256_add_ps(_mm256_add_ps(f0, f1), g));
#endif
}
template <class F, int T> static void sup_rows(const uint8_t* w, size_t rs, int nrows, int n, const ActRow* a, float* const* out) {
    const size_t nb = (size_t) n / 256;
    for (int r = 0; r < nrows; ++r) {
        const uint8_t* b = w + (size_t) r * rs;
        SV p0 = szero(), p1 = p0, q0 = p0, q1 = p0, r0 = p0, r1 = p0, s0 = p0, s1 = p0;
        __m256 g0 = _mm256_setzero_ps(), g1 = g0, g2 = g0, g3 = g0;
        for (size_t i = 0; i < nb; ++i, b += F::BY) {
            for (int o = 0; o < F::BY; o += 64) _mm_prefetch((const char*) b + 1024 + o, _MM_HINT_T0);
            Sup s;
            F::get(b, s);
            sup_one<F::MM, F::SG>(s, a[0], i, p0, p1, g0);
            if constexpr (T > 1) sup_one<F::MM, F::SG>(s, a[1], i, q0, q1, g1);
            if constexpr (T > 2) sup_one<F::MM, F::SG>(s, a[2], i, r0, r1, g2);
            if constexpr (T > 3) sup_one<F::MM, F::SG>(s, a[3], i, s0, s1, g3);
        }
        out[0][r] = sup_sum(p0, p1, g0);
        if constexpr (T > 1) out[1][r] = sup_sum(q0, q1, g1);
        if constexpr (T > 2) out[2][r] = sup_sum(r0, r1, g2);
        if constexpr (T > 3) out[3][r] = sup_sum(s0, s1, g3);
    }
}
// false: this format or row length goes the other way
template <int T> static bool sup_t(int type, const uint8_t* w, size_t rs, int nrows, int n, const ActRow* a, float* const* out) {
    switch (type) {
#define S(TY, ...) case TY: sup_rows<__VA_ARGS__, T>(w, rs, nrows, n, a, out); return true;
        S(T_Q4_K, SQ4K) S(T_Q5_K, SQ5K) S(T_Q6_K, SQ6K) S(T_Q2_K, SQ2K) S(T_Q3_K, SQ3K)
        S(T_TQ1_0, STQ1) S(T_Q1_0, SQ1) S(T_Q2_0, SQ2) S(T_TQ2_0, STQ2) S(T_Q4_0, SQ40) S(T_Q4_1, SQ41) S(T_Q5_0, SQ50) S(T_Q5_1, SQ51)
        S(T_Q8_0, SQ80) S(T_IQ4_NL, SIQ4NL) S(T_IQ4_XS, SIQ4XS) S(T_MXFP4, SMXFP4) S(T_NVFP4, SNVFP4)
        S(T_IQ2_XXS, SIQ2XXS) S(T_IQ2_XS, SIQ2XS) S(T_IQ2_S, SIQ2S) S(T_IQ3_XXS, SIQ3XXS) S(T_IQ3_S, SIQ3S) S(T_IQ1_S, SIQ1S)
#if defined(TLM_K_VNNI) || defined(TLM_K_512)
        S(T_IQ1_M, SIQ1M)
#endif
#undef S
        default: return false;
    }
}
static bool sup_any(int type, const uint8_t* w, size_t rs, int nrows, int n, const ActRow* a, int ntok, float* const* out) {
    if (n % 256 != 0) return false;
    switch (ntok) {
        case 1: return sup_t<1>(type, w, rs, nrows, n, a, out);
        case 2: return sup_t<2>(type, w, rs, nrows, n, a, out);
        case 3: return sup_t<3>(type, w, rs, nrows, n, a, out);
        default: return sup_t<4>(type, w, rs, nrows, n, a, out);
    }
}
#else
static bool sup_any(int, const uint8_t*, size_t, int, int, const ActRow*, int, float* const*) { return false; }
#endif
