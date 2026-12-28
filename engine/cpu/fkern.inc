// tierlm engine, CPU kernels on floats, and the panel product: compiled once per level, included by kern.inc inside the
// level's unnamed namespace (the same linkage rules: nothing here may be shared with code built for another level).
//
// V: the level's widest float vector (16, 8 or 4 numbers; 1 where the processor isn't x86). Loops run on whole vectors;
// the last few numbers go through a small buffer, so a number's result never depends on where it sits in its row.

#if defined(TLM_K_512)
using V = __m512;
constexpr int W = 16;
static inline V vld(const float* p) { return _mm512_loadu_ps(p); }
static inline void vst(float* p, V a) { _mm512_storeu_ps(p, a); }
static inline V vs1(float a) { return _mm512_set1_ps(a); }
static inline V vadd(V a, V b) { return _mm512_add_ps(a, b); }
static inline V vsub(V a, V b) { return _mm512_sub_ps(a, b); }
static inline V vmul(V a, V b) { return _mm512_mul_ps(a, b); }
static inline V vdiv(V a, V b) { return _mm512_div_ps(a, b); }
static inline V vmx(V a, V b) { return _mm512_max_ps(a, b); }
static inline V vmn(V a, V b) { return _mm512_min_ps(a, b); }
static inline V vsqrt(V a) { return _mm512_sqrt_ps(a); }
static inline V vfma(V a, V b, V c) { return _mm512_fmadd_ps(a, b, c); }       // a b + c
static inline V vlt(V x, V c, V a, V b) { return _mm512_mask_blend_ps(_mm512_cmp_ps_mask(x, c, _CMP_LT_OQ), b, a); }   // x < c ? a : b
static inline V vabs(V a) { return _mm512_abs_ps(a); }
static inline V vround(V a) { return _mm512_roundscale_ps(a, 8); }
static inline V vpow2(V n) { return _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_add_epi32(_mm512_cvtps_epi32(n), _mm512_set1_epi32(127)), 23)); }
static inline float vsum(V a) { return _mm512_reduce_add_ps(a); }
#elif !defined(TLM_K_SCALAR)
using V = __m256;
constexpr int W = 8;
static inline V vld(const float* p) { return _mm256_loadu_ps(p); }
static inline void vst(float* p, V a) { _mm256_storeu_ps(p, a); }
static inline V vs1(float a) { return _mm256_set1_ps(a); }
static inline V vadd(V a, V b) { return _mm256_add_ps(a, b); }
static inline V vsub(V a, V b) { return _mm256_sub_ps(a, b); }
static inline V vmul(V a, V b) { return _mm256_mul_ps(a, b); }
static inline V vdiv(V a, V b) { return _mm256_div_ps(a, b); }
static inline V vmx(V a, V b) { return _mm256_max_ps(a, b); }
static inline V vmn(V a, V b) { return _mm256_min_ps(a, b); }
static inline V vsqrt(V a) { return _mm256_sqrt_ps(a); }
static inline V vfma(V a, V b, V c) { return _mm256_fmadd_ps(a, b, c); }
static inline V vlt(V x, V c, V a, V b) { return _mm256_blendv_ps(b, a, _mm256_cmp_ps(x, c, _CMP_LT_OQ)); }
static inline V vabs(V a) { return _mm256_andnot_ps(_mm256_set1_ps(-0.0f), a); }
static inline V vround(V a) { return _mm256_round_ps(a, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC); }
static inline V vpow2(V n) { return _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(n), _mm256_set1_epi32(127)), 23)); }
static inline float vsum(V a) { return hsum256(a); }
#elif defined(__SSE2__) || defined(_M_X64)
#define TLM_K_SSE 1
using V = __m128;
constexpr int W = 4;
static inline V vld(const float* p) { return _mm_loadu_ps(p); }
static inline void vst(float* p, V a) { _mm_storeu_ps(p, a); }
static inline V vs1(float a) { return _mm_set1_ps(a); }
static inline V vadd(V a, V b) { return _mm_add_ps(a, b); }
static inline V vsub(V a, V b) { return _mm_sub_ps(a, b); }
static inline V vmul(V a, V b) { return _mm_mul_ps(a, b); }
static inline V vdiv(V a, V b) { return _mm_div_ps(a, b); }
static inline V vmx(V a, V b) { return _mm_max_ps(a, b); }
static inline V vmn(V a, V b) { return _mm_min_ps(a, b); }
static inline V vsqrt(V a) { return _mm_sqrt_ps(a); }
static inline V vfma(V a, V b, V c) { return _mm_add_ps(_mm_mul_ps(a, b), c); }
static inline V vlt(V x, V c, V a, V b) { const V m = _mm_cmplt_ps(x, c); return _mm_or_ps(_mm_and_ps(m, a), _mm_andnot_ps(m, b)); }
static inline V vabs(V a) { return _mm_andnot_ps(_mm_set1_ps(-0.0f), a); }
static inline V vround(V a) { return _mm_cvtepi32_ps(_mm_cvtps_epi32(a)); }      // (only used on small numbers)
static inline V vpow2(V n) { return _mm_castsi128_ps(_mm_slli_epi32(_mm_add_epi32(_mm_cvtps_epi32(n), _mm_set1_epi32(127)), 23)); }
static inline float vsum(V a) { V s = _mm_add_ps(a, _mm_movehl_ps(a, a)); s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1)); return _mm_cvtss_f32(s); }
#else
using V = float;
constexpr int W = 1;
static inline V vld(const float* p) { return *p; }
static inline void vst(float* p, V a) { *p = a; }
static inline V vs1(float a) { return a; }
static inline V vadd(V a, V b) { return a + b; }
static inline V vsub(V a, V b) { return a - b; }
static inline V vmul(V a, V b) { return a * b; }
static inline V vdiv(V a, V b) { return a / b; }
static inline V vmx(V a, V b) { return a > b ? a : b; }
static inline V vmn(V a, V b) { return a < b ? a : b; }
static inline V vsqrt(V a) { return sqrtf(a); }
static inline V vfma(V a, V b, V c) { return a * b + c; }
static inline V vlt(V x, V c, V a, V b) { return x < c ? a : b; }
static inline V vabs(V a) { return fabsf(a); }
static inline V vround(V a) { return nearbyintf(a); }
static inline V vpow2(V n) { return ldexpf(1.0f, (int) n); }
static inline float vsum(V a) { return a; }
#endif
static inline V vz() { return vs1(0.0f); }

// ---- functions of a vector ----
static inline V vexp(V x0) {                            // e^x: x = n ln2 + r; below -87.3 (and -inf) exactly 0
#if defined(TLM_K_512)
    // (scalef puts the power of two on, and goes to 0 or infinity by itself)
    const V xx = _mm512_max_ps(x0, vs1(-110.0f)), k = _mm512_roundscale_ps(vmul(xx, vs1(1.44269504088896341f)), 8);
    const V q = vfma(k, vs1(2.12194440e-4f), vfma(k, vs1(-0.693359375f), xx)), q2 = vmul(q, q);
    const V lo = vfma(q, vs1(1.6666665459e-1f), vs1(5.0000001201e-1f)), hi = vfma(q, vs1(8.3634406e-3f), vs1(4.1665795894e-2f));
    const V p = vfma(vfma(vs1(1.3981999507e-3f), q2, hi), q2, lo);
    return _mm512_scalef_ps(vfma(p, q2, vadd(q, vs1(1.0f))), k);
#else
    const V x = vmn(vmx(x0, vs1(-87.3f)), vs1(88.3f));
    const V n = vround(vmul(x, vs1(1.44269504088896341f)));
    V r = vfma(n, vs1(-0.693359375f), x);
    r = vfma(n, vs1(2.12194440e-4f), r);
    V y = vs1(1.9875691500e-4f);
    y = vfma(y, r, vs1(1.3981999507e-3f));
    y = vfma(y, r, vs1(8.3334519073e-3f));
    y = vfma(y, r, vs1(4.1665795894e-2f));
    y = vfma(y, r, vs1(1.6666665459e-1f));
    y = vfma(y, r, vs1(5.0000001201e-1f));
    y = vfma(y, vmul(r, r), vadd(r, vs1(1.0f)));
    return vlt(x0, vs1(-87.3f), vz(), vmul(y, vpow2(n)));
#endif
}
static inline V vsigm(V x) { return vdiv(vs1(1.0f), vadd(vs1(1.0f), vexp(vsub(vz(), x)))); }
static inline V vtanh(V x) {
    const V a = vabs(x), z = vmul(x, x);
    V p = vs1(-5.70498872745e-3f);
    p = vfma(p, z, vs1(2.06390887954e-2f));
    p = vfma(p, z, vs1(-5.37397155531e-2f));
    p = vfma(p, z, vs1(1.33314422036e-1f));
    p = vfma(p, z, vs1(-3.33332819422e-1f));
    p = vfma(vmul(p, z), x, x);
    const V big = vsub(vs1(1.0f), vdiv(vs1(2.0f), vadd(vexp(vadd(a, a)), vs1(1.0f))));
    return vlt(a, vs1(0.625f), p, vlt(x, vz(), vsub(vz(), big), big));
}
// GELU's tanh form: 0.5 x (1 + tanh(y)) = x / (1 + e^(-2y))
static inline V vgelu(V x) {
    const V y2 = vmul(vmul(vs1(-2.0f * 0.79788456080286535588f), x), vfma(vmul(x, x), vs1(0.044715f), vs1(1.0f)));
    return vdiv(x, vadd(vs1(1.0f), vexp(y2)));
}
static inline V verfc_abs(V a) {                        // erfc(a), a >= 0: Chebyshev fit, relative error below 1.2e-7
    const V t = vdiv(vs1(1.0f), vfma(a, vs1(0.5f), vs1(1.0f)));
    V p = vs1(0.17087277f);
    p = vfma(p, t, vs1(-0.82215223f)); p = vfma(p, t, vs1(1.48851587f)); p = vfma(p, t, vs1(-1.13520398f));
    p = vfma(p, t, vs1(0.27886807f)); p = vfma(p, t, vs1(-0.18628806f)); p = vfma(p, t, vs1(0.09678418f));
    p = vfma(p, t, vs1(0.37409196f)); p = vfma(p, t, vs1(1.00002368f)); p = vfma(p, t, vs1(-1.26551223f));
    return vmul(t, vexp(vsub(p, vmul(a, a))));
}
static inline V vgelu_erf(V x) {                        // 0.5 x (1 + erf(x / sqrt 2))
    const V c = verfc_abs(vmul(vabs(x), vs1(0.70710678118654752f)));
    return vmul(vmul(vs1(0.5f), x), vlt(x, vz(), c, vsub(vs1(2.0f), c)));
}

template <class F> static inline void map1(int n, float* o, const float* x, F f) {
    int i = 0;
    for (; i + W <= n; i += W) vst(o + i, f(vld(x + i)));
    if (i < n) {
        float t[W > 1 ? W : 1] = {0};
        for (int k = i; k < n; ++k) t[k - i] = x[k];
        vst(t, f(vld(t)));
        for (int k = i; k < n; ++k) o[k] = t[k - i];
    }
}
template <class F> static inline void map2(int n, float* o, const float* x, const float* y, F f) {
    int i = 0;
    for (; i + W <= n; i += W) vst(o + i, f(vld(x + i), vld(y + i)));
    if (i < n) {
        float t[W > 1 ? W : 1] = {0}, u[W > 1 ? W : 1] = {0};
        for (int k = i; k < n; ++k) { t[k - i] = x[k]; u[k - i] = y[k]; }
        vst(t, f(vld(t), vld(u)));
        for (int k = i; k < n; ++k) o[k] = t[k - i];
    }
}

static void f_bin(int op, int n, float* o, const float* a, const float* b, bool one) {
    if (one) {
        const V s = vs1(*b);
        switch (op) {
            case B_ADD: map1(n, o, a, [=](V x) { return vadd(x, s); }); break;
            case B_SUB: map1(n, o, a, [=](V x) { return vsub(x, s); }); break;
            case B_MUL: map1(n, o, a, [=](V x) { return vmul(x, s); }); break;
            default:    map1(n, o, a, [=](V x) { return vdiv(x, s); }); break;
        }
        return;
    }
    switch (op) {
        case B_ADD: map2(n, o, a, b, [](V x, V y) { return vadd(x, y); }); break;
        case B_SUB: map2(n, o, a, b, [](V x, V y) { return vsub(x, y); }); break;
        case B_MUL: map2(n, o, a, b, [](V x, V y) { return vmul(x, y); }); break;
        default:    map2(n, o, a, b, [](V x, V y) { return vdiv(x, y); }); break;
    }
}
static void f_affine(int n, float* o, const float* x, float s, float b) { const V vs = vs1(s), vb = vs1(b); map1(n, o, x, [=](V a) { return vfma(a, vs, vb); }); }
static void f_mad(int n, float* y, const float* x, float s) { const V vs = vs1(s); map2(n, y, x, y, [=](V a, V b) { return vfma(a, vs, b); }); }
static float f_dot(int n, const float* a, const float* b) {
    V s0 = vz(), s1 = vz(), s2 = vz(), s3 = vz();
    int i = 0;
    for (; i + 4 * W <= n; i += 4 * W) {
        s0 = vfma(vld(a + i), vld(b + i), s0); s1 = vfma(vld(a + i + W), vld(b + i + W), s1);
        s2 = vfma(vld(a + i + 2 * W), vld(b + i + 2 * W), s2); s3 = vfma(vld(a + i + 3 * W), vld(b + i + 3 * W), s3);
    }
    for (; i + W <= n; i += W) s0 = vfma(vld(a + i), vld(b + i), s0);
    float s = vsum(vadd(vadd(s0, s1), vadd(s2, s3)));
    for (; i < n; ++i) s += a[i] * b[i];
    return s;
}
static double f_sum(int n, const float* x) {
    double s = 0;                                       // (in pieces: a long row's float sum would lose digits)
    int i = 0;
    while (i + W <= n) {
        V v = vz();
        for (int k = 0; k < 64 && i + W <= n; ++k, i += W) v = vadd(v, vld(x + i));
        s += vsum(v);
    }
    for (; i < n; ++i) s += x[i];
    return s;
}
static double sum_sq(int n, const float* x, float mean) {
    double s = 0;
    const V m = vs1(mean);
    int i = 0;
    while (i + W <= n) {
        V v = vz();
        for (int k = 0; k < 64 && i + W <= n; ++k, i += W) { const V a = vsub(vld(x + i), m); v = vfma(a, a, v); }
        s += vsum(v);
    }
    for (; i < n; ++i) { const float a = x[i] - mean; s += a * a; }
    return s;
}
static void f_norm(int kind, int n, float* o, const float* x, float eps) {
    if (kind == N_LAYER) {
        const float mean = (float) (f_sum(n, x) / n);
        const float s = 1.0f / sqrtf((float) (sum_sq(n, x, mean) / n) + eps);
        const V vm = vs1(mean), vs = vs1(s);
        map1(n, o, x, [=](V a) { return vmul(vsub(a, vm), vs); });
        return;
    }
    const double q = sum_sq(n, x, 0.0f);
    const float s = kind == N_RMS ? 1.0f / sqrtf((float) (q / n) + eps) : 1.0f / mx(sqrtf((float) q), eps);
    const V vs = vs1(s);
    map1(n, o, x, [=](V a) { return vmul(a, vs); });
}
static float f_max(int n, const float* x) {
    float m = -INFINITY;
    int i = 0;
    if (n >= W) {
        V v = vs1(-INFINITY);
        for (; i + W <= n; i += W) v = vmx(v, vld(x + i));
        float t[W > 1 ? W : 1];
        vst(t, v);
        for (int k = 0; k < W; ++k) m = mx(m, t[k]);
    }
    for (; i < n; ++i) m = mx(m, x[i]);
    return m;
}
static void f_softmax(int n, float* o, const float* x, float extra) {   // extra: one more logit in the sum (-inf: none)
    const float m = mx(f_max(n, x), extra);
    const V vm = vs1(m);
    map1(n, o, x, [=](V a) { return vexp(vsub(a, vm)); });
    double s = f_sum(n, o);
    if (extra != -INFINITY) s += expf(extra - m);
    f_affine(n, o, o, (float) (1.0 / s), 0.0f);
}
static void f_unary(int op, int n, float* o, const float* x, float p0, float p1) {
    const V one = vs1(1.0f), z = vz();
    switch (op) {
        case U_ABS: map1(n, o, x, [=](V a) { return vabs(a); }); break;
        case U_SGN: map1(n, o, x, [=](V a) { return vlt(z, a, one, vlt(a, z, vsub(z, one), z)); }); break;
        case U_NEG: map1(n, o, x, [=](V a) { return vsub(z, a); }); break;
        case U_STEP: map1(n, o, x, [=](V a) { return vlt(z, a, one, z); }); break;
        case U_TANH: map1(n, o, x, [=](V a) { return vtanh(a); }); break;
        case U_RELU: map1(n, o, x, [=](V a) { return vmx(a, z); }); break;
        case U_SIGMOID: map1(n, o, x, [=](V a) { return vsigm(a); }); break;
        case U_GELU: map1(n, o, x, [=](V a) { return vgelu(a); }); break;
        case U_GELU_ERF: map1(n, o, x, [=](V a) { return vgelu_erf(a); }); break;
        case U_GELU_QUICK: map1(n, o, x, [=](V a) { return vmul(a, vsigm(vmul(a, vs1(1.702f)))); }); break;
        case U_SILU: map1(n, o, x, [=](V a) { return vmul(a, vsigm(a)); }); break;
        case U_EXP: map1(n, o, x, [=](V a) { return vexp(a); }); break;
        case U_SQR: map1(n, o, x, [=](V a) { return vmul(a, a); }); break;
        case U_SQRT: map1(n, o, x, [=](V a) { return vsqrt(a); }); break;
        case U_CLAMP: { const V lo = vs1(p0), hi = vs1(p1); map1(n, o, x, [=](V a) { return vmn(vmx(a, lo), hi); }); break; }
        case U_LOG: for (int i = 0; i < n; ++i) o[i] = logf(x[i]); break;
        case U_SOFTPLUS: for (int i = 0; i < n; ++i) o[i] = x[i] > 20.0f ? x[i] : log1pf(expf(x[i])); break;
        default: break;
    }
}
static void f_glu(int op, int n, float* o, const float* g, const float* u, float alpha, float limit) {
    switch (op) {
        case G_REGLU: map2(n, o, g, u, [](V a, V b) { return vmul(vmx(a, vz()), b); }); break;
        case G_GEGLU: map2(n, o, g, u, [](V a, V b) { return vmul(vgelu(a), b); }); break;
        case G_GEGLU_ERF: map2(n, o, g, u, [](V a, V b) { return vmul(vgelu_erf(a), b); }); break;
        case G_GEGLU_QUICK: map2(n, o, g, u, [](V a, V b) { return vmul(vmul(a, vsigm(vmul(a, vs1(1.702f)))), b); }); break;
        case G_SWIGLU: map2(n, o, g, u, [](V a, V b) { return vmul(vmul(a, vsigm(a)), b); }); break;
        case G_SWIGLU_OAI: {
            const V al = vs1(alpha), hi = vs1(limit), lo = vs1(-limit), one = vs1(1.0f);
            map2(n, o, g, u, [=](V a, V b) { const V x = vmn(a, hi), y = vmn(vmx(b, lo), hi); return vmul(vmul(x, vsigm(vmul(al, x))), vadd(y, one)); });
            break;
        }
        default: break;
    }
}

// ---- conversions ----
static bool f_to_f32(int type, const uint8_t* p, int n, float* o) {   // false: a type this doesn't read
    switch (type) {
        case T_F32: memcpy(o, p, sizeof(float) * (size_t) n); return true;
        case T_F16: kv_row(T_F16, p, n, o); return true;
        case T_BF16: {
            int i = 0;
#if defined(TLM_K_512)
            for (; i + 16 <= n; i += 16) _mm512_storeu_ps(o + i, _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*) (p + 2 * i))), 16)));
#elif !defined(TLM_K_SCALAR)
            for (; i + 8 <= n; i += 8) _mm256_storeu_ps(o + i, _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i*) (p + 2 * i))), 16)));
#endif
            for (; i < n; ++i) o[i] = bf2f(rd16(p + 2 * i));
            return true;
        }
        case T_Q8_0: case T_Q4_0: case T_Q5_0: kv_row(type, p, n, o); return true;
        case T_F8_E4M3: {                               // the bits moved into a float's places, times 2^120
            int i = 0;
#if defined(TLM_K_512)
            for (; i + 16 <= n; i += 16) {
                const __m512i x = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i*) (p + i))), m = _mm512_and_si512(x, _mm512_set1_epi32(0x7f));
                const __m512 v = _mm512_maskz_mul_ps(_mm512_cmpneq_epi32_mask(m, _mm512_set1_epi32(0x7f)), _mm512_castsi512_ps(_mm512_slli_epi32(m, 20)), _mm512_set1_ps(1.329227995784916e36f));
                _mm512_storeu_ps(o + i, _mm512_castsi512_ps(_mm512_or_si512(_mm512_castps_si512(v), _mm512_slli_epi32(_mm512_srli_epi32(x, 7), 31))));
            }
#endif
            for (; i < n; ++i) o[i] = tabs().e4m3[p[i]];
            return true;
        }
        default: return false;
    }
}
static void f_to_f16(int n, const float* x, uint16_t* o) {
    int i = 0;
#if defined(TLM_K_512)
    for (; i + 16 <= n; i += 16) _mm256_storeu_si256((__m256i*) (o + i), _mm512_cvtps_ph(_mm512_loadu_ps(x + i), _MM_FROUND_TO_NEAREST_INT));
#elif !defined(TLM_K_SCALAR)
    for (; i + 8 <= n; i += 8) _mm_storeu_si128((__m128i*) (o + i), _mm256_cvtps_ph(_mm256_loadu_ps(x + i), _MM_FROUND_TO_NEAREST_INT));
#endif
    for (; i < n; ++i) o[i] = f32_to_f16(x[i]);
}
// quantize_act's numbers exactly, many at a time; qu: the codes + 128 (may be null)
static void f_quant_act(const float* x, int n, int8_t* q, uint8_t* qu, float* d, float* ds, int16_t* s16) {
    for (int b = 0; b < n / 32; ++b) {
        const float* xb = x + 32 * b;
#if defined(TLM_K_SCALAR)
        float am = 0;
        for (int i = 0; i < 32; ++i) am = mx(am, fabsf(xb[i]));
        const float id = am > 0 ? 127.0f / am : 0.0f;
        int s0 = 0, s1 = 0;
        for (int i = 0; i < 32; ++i) {
            const int v = (int) nearbyintf(xb[i] * id);
            q[32 * b + i] = (int8_t) v;
            (i < 16 ? s0 : s1) += v;
        }
#else
        float am = 0;
        __m256i c;
#if defined(TLM_K_512)
        const __m512 x0 = _mm512_loadu_ps(xb), x1 = _mm512_loadu_ps(xb + 16);
        am = _mm512_reduce_max_ps(_mm512_max_ps(_mm512_abs_ps(x0), _mm512_abs_ps(x1)));
        const float id = am > 0 ? 127.0f / am : 0.0f;
        const __m512 vi = _mm512_set1_ps(id);
        c = _mm256_set_m128i(_mm512_cvtsepi32_epi8(_mm512_cvtps_epi32(_mm512_mul_ps(x1, vi))), _mm512_cvtsepi32_epi8(_mm512_cvtps_epi32(_mm512_mul_ps(x0, vi))));
#else
        const __m256 a0 = _mm256_loadu_ps(xb), a1 = _mm256_loadu_ps(xb + 8), a2 = _mm256_loadu_ps(xb + 16), a3 = _mm256_loadu_ps(xb + 24);
        const __m256 m = _mm256_max_ps(_mm256_max_ps(vabs(a0), vabs(a1)), _mm256_max_ps(vabs(a2), vabs(a3)));
        const __m128 m4x = _mm_max_ps(_mm256_castps256_ps128(m), _mm256_extractf128_ps(m, 1));
        const __m128 m2x = _mm_max_ps(m4x, _mm_movehl_ps(m4x, m4x));
        am = _mm_cvtss_f32(_mm_max_ss(m2x, _mm_shuffle_ps(m2x, m2x, 1)));
        const float id = am > 0 ? 127.0f / am : 0.0f;
        const __m256 vi = _mm256_set1_ps(id);
        const __m256i p0 = _mm256_packs_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(a0, vi)), _mm256_cvtps_epi32(_mm256_mul_ps(a1, vi)));
        const __m256i p1 = _mm256_packs_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(a2, vi)), _mm256_cvtps_epi32(_mm256_mul_ps(a3, vi)));
        c = _mm256_permutevar8x32_epi32(_mm256_packs_epi16(p0, p1), _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7));
#endif
        _mm256_storeu_si256((__m256i*) (q + 32 * b), c);
        const __m256i cu = _mm256_xor_si256(c, _mm256_set1_epi8((char) 0x80));
        if (qu) _mm256_storeu_si256((__m256i*) (qu + 32 * b), cu);
        const __m256i sd = _mm256_sad_epu8(cu, _mm256_setzero_si256());
        const __m128i lo = _mm256_castsi256_si128(sd), hi = _mm256_extracti128_si256(sd, 1);
        const int s0 = _mm_cvtsi128_si32(lo) + _mm_extract_epi16(lo, 4) - 2048, s1 = _mm_cvtsi128_si32(hi) + _mm_extract_epi16(hi, 4) - 2048;
#endif
#if defined(TLM_K_SCALAR)
        if (qu) for (int i = 0; i < 32; ++i) qu[32 * b + i] = (uint8_t) (q[32 * b + i] + 128);
#endif
        const float db = am / 127.0f;
        d[b] = db;
        ds[b] = db * (float) (s0 + s1);
        s16[2 * b] = (int16_t) s0;
        s16[2 * b + 1] = (int16_t) s1;
    }
}

// ---- attention's inner loops: rows padded with zeros to a multiple of 16 numbers ----
// o[j] = q . row j, j < nb
static void f_dots(const float* q, const float* k, size_t stride, int nb, int n16, float* o) {
    int j = 0;
    for (; j + 4 <= nb; j += 4) {
        const float* k0 = k + (size_t) j * stride, * k1 = k0 + stride, * k2 = k1 + stride, * k3 = k2 + stride;
        V a0 = vz(), a1 = vz(), a2 = vz(), a3 = vz(), b0 = vz(), b1 = vz(), b2 = vz(), b3 = vz();
        int d = 0;
        for (; d + 2 * W <= n16; d += 2 * W) {
            const V q0 = vld(q + d), q1 = vld(q + d + W);
            a0 = vfma(q0, vld(k0 + d), a0); a1 = vfma(q0, vld(k1 + d), a1); a2 = vfma(q0, vld(k2 + d), a2); a3 = vfma(q0, vld(k3 + d), a3);
            b0 = vfma(q1, vld(k0 + d + W), b0); b1 = vfma(q1, vld(k1 + d + W), b1); b2 = vfma(q1, vld(k2 + d + W), b2); b3 = vfma(q1, vld(k3 + d + W), b3);
        }
        for (; d < n16; d += W) {
            const V q0 = vld(q + d);
            a0 = vfma(q0, vld(k0 + d), a0); a1 = vfma(q0, vld(k1 + d), a1); a2 = vfma(q0, vld(k2 + d), a2); a3 = vfma(q0, vld(k3 + d), a3);
        }
        o[j] = vsum(vadd(a0, b0)); o[j + 1] = vsum(vadd(a1, b1)); o[j + 2] = vsum(vadd(a2, b2)); o[j + 3] = vsum(vadd(a3, b3));
    }
    for (; j < nb; ++j) o[j] = f_dot(n16, q, k + (size_t) j * stride);
}
// acc += sum over j of w[j] * row j
static void f_accum(float* acc, const float* w, const float* v, size_t stride, int nb, int n16) {
    int d = 0;
    for (; d + 8 * W <= n16; d += 8 * W) {              // (8 sums side by side: one alone would wait for each addition)
        V a0 = vld(acc + d), a1 = vld(acc + d + W), a2 = vld(acc + d + 2 * W), a3 = vld(acc + d + 3 * W);
        V a4 = vld(acc + d + 4 * W), a5 = vld(acc + d + 5 * W), a6 = vld(acc + d + 6 * W), a7 = vld(acc + d + 7 * W);
        const float* p = v + d;
        for (int j = 0; j < nb; ++j, p += stride) {
            const V s = vs1(w[j]);
            a0 = vfma(s, vld(p), a0); a1 = vfma(s, vld(p + W), a1); a2 = vfma(s, vld(p + 2 * W), a2); a3 = vfma(s, vld(p + 3 * W), a3);
            a4 = vfma(s, vld(p + 4 * W), a4); a5 = vfma(s, vld(p + 5 * W), a5); a6 = vfma(s, vld(p + 6 * W), a6); a7 = vfma(s, vld(p + 7 * W), a7);
        }
        vst(acc + d, a0); vst(acc + d + W, a1); vst(acc + d + 2 * W, a2); vst(acc + d + 3 * W, a3);
        vst(acc + d + 4 * W, a4); vst(acc + d + 5 * W, a5); vst(acc + d + 6 * W, a6); vst(acc + d + 7 * W, a7);
    }
    for (; d + 4 * W <= n16; d += 4 * W) {              // (4 numbers' worth, the positions in two halves)
        V a0 = vld(acc + d), a1 = vld(acc + d + W), a2 = vld(acc + d + 2 * W), a3 = vld(acc + d + 3 * W), b0 = vz(), b1 = vz(), b2 = vz(), b3 = vz();
        const float* p = v + d;
        int j = 0;
        for (; j + 2 <= nb; j += 2, p += 2 * stride) {
            const V s = vs1(w[j]), t = vs1(w[j + 1]);
            const float* r = p + stride;
            a0 = vfma(s, vld(p), a0); a1 = vfma(s, vld(p + W), a1); a2 = vfma(s, vld(p + 2 * W), a2); a3 = vfma(s, vld(p + 3 * W), a3);
            b0 = vfma(t, vld(r), b0); b1 = vfma(t, vld(r + W), b1); b2 = vfma(t, vld(r + 2 * W), b2); b3 = vfma(t, vld(r + 3 * W), b3);
        }
        if (j < nb) { const V s = vs1(w[j]); a0 = vfma(s, vld(p), a0); a1 = vfma(s, vld(p + W), a1); a2 = vfma(s, vld(p + 2 * W), a2); a3 = vfma(s, vld(p + 3 * W), a3); }
        vst(acc + d, vadd(a0, b0)); vst(acc + d + W, vadd(a1, b1)); vst(acc + d + 2 * W, vadd(a2, b2)); vst(acc + d + 3 * W, vadd(a3, b3));
    }
    for (; d + 2 * W <= n16; d += 2 * W) {
        V a = vld(acc + d), b = vld(acc + d + W);
        const float* p = v + d;
        for (int j = 0; j < nb; ++j, p += stride) { const V s = vs1(w[j]); a = vfma(s, vld(p), a); b = vfma(s, vld(p + W), b); }
        vst(acc + d, a); vst(acc + d + W, b);
    }
    for (; d < n16; d += W) {
        V a = vld(acc + d);
        const float* p = v + d;
        for (int j = 0; j < nb; ++j, p += stride) a = vfma(vs1(w[j]), vld(p), a);
        vst(acc + d, a);
    }
}
// w[j] = e^(w[j] - m), the sum returned
static float f_expsum(int n, float* w, float m) {
    const V vm = vs1(m);
    map1(n, w, w, [=](V a) { return vexp(vsub(a, vm)); });
    return (float) f_sum(n, w);
}

// ---- float products: 4 rows against 4 (3 on 16 registers) inputs at a time ----
template <int C> static inline void fm_tile(const float* const* a, const float* const* b, int n, float* const* o, int r) {
    V s00 = vz(), s01 = vz(), s02 = vz(), s03 = vz(), s10 = vz(), s11 = vz(), s12 = vz(), s13 = vz();
    V s20 = vz(), s21 = vz(), s22 = vz(), s23 = vz(), s30 = vz(), s31 = vz(), s32 = vz(), s33 = vz();
    const float* a0 = a[0], * a1 = a[1], * a2 = a[2], * a3 = a[3];
    const float* b0 = b[0], * b1 = C > 1 ? b[1] : b[0], * b2 = C > 2 ? b[2] : b[0], * b3 = C > 3 ? b[3] : b[0];
    int i = 0;
    for (; i + W <= n; i += W) {
        { const V x = vld(b0 + i); s00 = vfma(x, vld(a0 + i), s00); s10 = vfma(x, vld(a1 + i), s10); s20 = vfma(x, vld(a2 + i), s20); s30 = vfma(x, vld(a3 + i), s30); }
        if constexpr (C > 1) { const V x = vld(b1 + i); s01 = vfma(x, vld(a0 + i), s01); s11 = vfma(x, vld(a1 + i), s11); s21 = vfma(x, vld(a2 + i), s21); s31 = vfma(x, vld(a3 + i), s31); }
        if constexpr (C > 2) { const V x = vld(b2 + i); s02 = vfma(x, vld(a0 + i), s02); s12 = vfma(x, vld(a1 + i), s12); s22 = vfma(x, vld(a2 + i), s22); s32 = vfma(x, vld(a3 + i), s32); }
        if constexpr (C > 3) { const V x = vld(b3 + i); s03 = vfma(x, vld(a0 + i), s03); s13 = vfma(x, vld(a1 + i), s13); s23 = vfma(x, vld(a2 + i), s23); s33 = vfma(x, vld(a3 + i), s33); }
    }
    float t[4][4] = {{vsum(s00), vsum(s10), vsum(s20), vsum(s30)}, {vsum(s01), vsum(s11), vsum(s21), vsum(s31)},
                     {vsum(s02), vsum(s12), vsum(s22), vsum(s32)}, {vsum(s03), vsum(s13), vsum(s23), vsum(s33)}};
    for (int c = 0; c < C; ++c) {
        for (int k = i; k < n; ++k) for (int q = 0; q < 4; ++q) t[c][q] += a[q][k] * b[c][k];
        for (int q = 0; q < 4; ++q) o[c][r + q] = t[c][q];
    }
}
// o[t][r] = row r of a (floats, `as` numbers apart) . b[t]
static void f_fmat(const float* a, size_t as, int nrows, int n, const float* const* b, int nt, float* const* o) {
#if defined(TLM_K_512)
    constexpr int C = 4;
#else
    constexpr int C = 3;
#endif
    int r = 0;
    for (; r + 4 <= nrows; r += 4) {
        const float* ar[4] = {a + (size_t) r * as, a + (size_t) (r + 1) * as, a + (size_t) (r + 2) * as, a + (size_t) (r + 3) * as};
        int t = 0;
        for (; t + C <= nt; t += C) fm_tile<C>(ar, b + t, n, o + t, r);
        if (nt - t == 3) fm_tile<3>(ar, b + t, n, o + t, r);
        else if (nt - t == 2) fm_tile<2>(ar, b + t, n, o + t, r);
        else if (nt - t == 1) fm_tile<1>(ar, b + t, n, o + t, r);
    }
    for (; r < nrows; ++r) for (int t = 0; t < nt; ++t) o[t][r] = f_dot(n, a + (size_t) r * as, b[t]);
}

// ==================================================================================================================
// The panel product, for many inputs at once. W rows of any block format are unpacked into 8-bit codes, laid side by
// side (4 numbers of row 0, 4 of row 1, ...), in the thread's own cache; then every input runs over them. One integer
// product then serves W rows, the unpacking is paid once for all inputs, and a unit's float work is once per W rows.
// Every number: the exact integer sums of the row products (rows()), times the same scales; only the order in which the
// units' floats are added differs.
#if !defined(TLM_K_SCALAR)
constexpr int kPanel = W;
struct PanelBuf {                                       // for rows of nu units
    int8_t* c;                                          // [nu][8][W * 4] codes, side by side
    int32_t* k;                                         // [nu][2][W]: -128 * the half's code sums (VNNI: inputs + 128)
    float* s;                                           // [nu][2][W] half scales
    float* m;                                           // [nu][2][W] minimums
    int8_t* t;                                          // [W][32 nu] codes, a row after the other
};
static size_t p_bytes(int n) { const size_t nu = n / 32; return nu * (32 * W * 2 + 3 * 2 * W * 4) + 256; }
static PanelBuf p_split(uint8_t* b, int nu) {
    b = (uint8_t*) (((uintptr_t) b + 63) & ~(uintptr_t) 63);
    PanelBuf p;
    p.c = (int8_t*) b; b += (size_t) nu * 32 * W;
    p.k = (int32_t*) b; b += (size_t) nu * 2 * W * 4;
    p.s = (float*) b; b += (size_t) nu * 2 * W * 4;
    p.m = (float*) b; b += (size_t) nu * 2 * W * 4;
    p.t = (int8_t*) b;
    return p;
}
struct PanelCore {                                      // what the decoders write to: row r of a panel
    PanelBuf p; int r, nu;
    template <bool SG, bool MIN> inline void unit(__m256i c, float sl, float sh, float ml, float mh, int u) {
        _mm256_storeu_si256((__m256i*) (p.t + (size_t) r * 32 * nu + 32 * (size_t) u), c);
        p.s[(size_t) u * 2 * W + r] = sl; p.s[(size_t) u * 2 * W + W + r] = sh;
        if (MIN) { p.m[(size_t) u * 2 * W + r] = ml; p.m[(size_t) u * 2 * W + W + r] = mh; }
    }
    inline void min8(const float* m, int u0) { for (int i = 0; i < 8; ++i) p.m[(size_t) (u0 + i) * 2 * W + r] = m[i]; }
    inline void min16(const float* m, int u0) { for (int i = 0; i < 16; ++i) p.m[(size_t) u0 * 2 * W + (size_t) i * W + r] = m[i]; }
};
template <void (*BLK)(const uint8_t*, PanelCore&, int)>
static void p_decode(int blk, int bytes, const uint8_t* w, size_t rs, int n, PanelCore& c) {
    const int nb = n / blk, upb = blk / 32;
    for (int r = 0; r < W; ++r) {
        c.r = r;
        const uint8_t* row = w + (size_t) r * rs;
        for (int i = 0; i < nb; ++i) {
            _mm_prefetch((const char*) (row + (size_t) i * bytes + 512), _MM_HINT_T0);
            BLK(row + (size_t) i * bytes, c, i * upb);
        }
    }
}
static inline void tr8x8(const __m256i* a, __m256i* o) {   // 8 rows of 8 four-byte groups, turned
    const __m256i t0 = _mm256_unpacklo_epi32(a[0], a[1]), t1 = _mm256_unpackhi_epi32(a[0], a[1]), t2 = _mm256_unpacklo_epi32(a[2], a[3]), t3 = _mm256_unpackhi_epi32(a[2], a[3]);
    const __m256i t4 = _mm256_unpacklo_epi32(a[4], a[5]), t5 = _mm256_unpackhi_epi32(a[4], a[5]), t6 = _mm256_unpacklo_epi32(a[6], a[7]), t7 = _mm256_unpackhi_epi32(a[6], a[7]);
    const __m256i u0 = _mm256_unpacklo_epi64(t0, t2), u1 = _mm256_unpackhi_epi64(t0, t2), u2 = _mm256_unpacklo_epi64(t1, t3), u3 = _mm256_unpackhi_epi64(t1, t3);
    const __m256i u4 = _mm256_unpacklo_epi64(t4, t6), u5 = _mm256_unpackhi_epi64(t4, t6), u6 = _mm256_unpacklo_epi64(t5, t7), u7 = _mm256_unpackhi_epi64(t5, t7);
    o[0] = _mm256_permute2x128_si256(u0, u4, 0x20); o[1] = _mm256_permute2x128_si256(u1, u5, 0x20); o[2] = _mm256_permute2x128_si256(u2, u6, 0x20); o[3] = _mm256_permute2x128_si256(u3, u7, 0x20);
    o[4] = _mm256_permute2x128_si256(u0, u4, 0x31); o[5] = _mm256_permute2x128_si256(u1, u5, 0x31); o[6] = _mm256_permute2x128_si256(u2, u6, 0x31); o[7] = _mm256_permute2x128_si256(u3, u7, 0x31);
}
#if defined(TLM_K_512)
using VI = __m512i;
static inline VI ild(const void* p) { return _mm512_loadu_si512(p); }
static inline VI i4(const uint8_t* p) { return _mm512_castps_si512(_mm512_broadcastss_ps(_mm_load_ss((const float*) p))); }
static inline V icvt(VI a) { return _mm512_cvtepi32_ps(a); }
#else
using VI = __m256i;
static inline VI ild(const void* p) { return _mm256_loadu_si256((const __m256i*) p); }
static inline VI i4(const uint8_t* p) { return _mm256_castps_si256(_mm256_broadcast_ss((const float*) p)); }
static inline V icvt(VI a) { return _mm256_cvtepi32_ps(a); }
#endif
// acc + the products of 4 input numbers with W groups of 4 codes. VNNI: x is the input + 128 (the sums' correction is
// where acc starts); without it, |x| times the codes with x's signs (never past 16 bits: 127 * 128 * 2).
static inline VI idot(VI acc, VI x, VI c) {
#if defined(TLM_K_AVX512VNNI)
    return _mm512_dpbusd_epi32(acc, x, c);
#elif defined(TLM_K_AVX2VNNI)
    return _mm256_dpbusd_avx_epi32(acc, x, c);
#elif defined(TLM_K_512)
    const VI ax = _mm512_abs_epi8(x), cs = _mm512_mask_sub_epi8(c, _mm512_movepi8_mask(x), _mm512_setzero_si512(), c);
    return _mm512_add_epi32(acc, _mm512_madd_epi16(_mm512_maddubs_epi16(ax, cs), _mm512_set1_epi16(1)));
#else
    return _mm256_add_epi32(acc, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_abs_epi8(x), _mm256_sign_epi8(c, x)), _mm256_set1_epi16(1)));
#endif
}
static void p_turn(const PanelBuf& p, int nu) {
    for (int u = 0; u < nu; ++u) {
        __m256i a[W], o[W];
        for (int r = 0; r < W; ++r) a[r] = _mm256_loadu_si256((const __m256i*) (p.t + (size_t) r * 32 * nu + 32 * (size_t) u));
        int8_t* c = p.c + (size_t) u * 32 * W;
        tr8x8(a, o);
#if defined(TLM_K_512)
        tr8x8(a + 8, o + 8);
        for (int g = 0; g < 8; ++g) _mm512_storeu_si512((void*) (c + 64 * g), _mm512_inserti64x4(_mm512_castsi256_si512(o[g]), o[8 + g], 1));
#else
        for (int g = 0; g < 8; ++g) _mm256_storeu_si256((__m256i*) (c + 32 * g), o[g]);
#endif
#if defined(TLM_K_VNNI)
        for (int h = 0; h < 2; ++h) {                   // -128 * sum: the codes times 128 (unsigned), taken off
#if defined(TLM_K_512)
            VI s = _mm512_setzero_si512();
            for (int g = 0; g < 4; ++g) s = idot(s, _mm512_set1_epi8((char) 128), ild(c + 256 * h + 64 * g));
            _mm512_storeu_si512((void*) (p.k + (size_t) u * 2 * W + (size_t) h * W), _mm512_sub_epi32(_mm512_setzero_si512(), s));
#else
            VI s = _mm256_setzero_si256();
            for (int g = 0; g < 4; ++g) s = idot(s, _mm256_set1_epi8((char) 128), ild(c + 128 * h + 32 * g));
            _mm256_storeu_si256((__m256i*) (p.k + (size_t) u * 2 * W + (size_t) h * W), _mm256_sub_epi32(_mm256_setzero_si256(), s));
#endif
        }
#endif
    }
}
// T inputs over a panel. HALF: the two halves of a unit have their own scales. MK: minimums: 0 none, 1 a unit, 2 a half.
template <int T, bool HALF, int MK>
static void p_run(const PanelBuf& p, int nu, const ActRow* a, float* const* o, int r0) {
    V f0 = vz(), f1 = vz(), f2 = vz(), f3 = vz(), f4 = vz(), f5 = vz(), f6 = vz(), f7 = vz();
#if defined(TLM_K_VNNI)
#define PX(t) a[t].qu
#define PK(h) ild(p.k + (size_t) u * 2 * W + (h) * W)
#else
#define PX(t) ((const uint8_t*) a[t].q)
#define PK(h) ild(zero)
    alignas(64) static const int32_t zero[16] = {0};
#endif
#define EACH(X) X(0) if constexpr (T > 1) { X(1) } if constexpr (T > 2) { X(2) } if constexpr (T > 3) { X(3) } if constexpr (T > 4) { X(4) } if constexpr (T > 5) { X(5) } if constexpr (T > 6) { X(6) } if constexpr (T > 7) { X(7) }
    for (int u = 0; u < nu; ++u) {
        const int8_t* c = p.c + (size_t) u * 32 * W;
        const float* s = p.s + (size_t) u * 2 * W, * m = p.m + (size_t) u * 2 * W;
        for (int h = 0; h < (HALF ? 2 : 1); ++h) {
            VI i0 = PK(h), i1 = i0, i2 = i0, i3 = i0, i4_ = i0, i5 = i0, i6 = i0, i7 = i0;
#if defined(TLM_K_VNNI)
            if (!HALF) {
#if defined(TLM_K_512)
                i0 = _mm512_add_epi32(i0, PK(1));
#else
                i0 = _mm256_add_epi32(i0, PK(1));
#endif
                i1 = i2 = i3 = i4_ = i5 = i6 = i7 = i0;
            }
#endif
            for (int g = 4 * h; g < (HALF ? 4 * h + 4 : 8); ++g) {
                const VI cv = ild(c + (size_t) g * 4 * W);
                const size_t at = 32 * (size_t) u + 4 * (size_t) g;
                i0 = idot(i0, i4(PX(0) + at), cv);
                if constexpr (T > 1) i1 = idot(i1, i4(PX(1) + at), cv);
                if constexpr (T > 2) i2 = idot(i2, i4(PX(2) + at), cv);
                if constexpr (T > 3) i3 = idot(i3, i4(PX(3) + at), cv);
                if constexpr (T > 4) i4_ = idot(i4_, i4(PX(4) + at), cv);
                if constexpr (T > 5) i5 = idot(i5, i4(PX(5) + at), cv);
                if constexpr (T > 6) i6 = idot(i6, i4(PX(6) + at), cv);
                if constexpr (T > 7) i7 = idot(i7, i4(PX(7) + at), cv);
            }
            const V sv = vld(s + h * W);
            f0 = vfma(icvt(i0), vmul(sv, vs1(a[0].d[u])), f0);
            if constexpr (T > 1) f1 = vfma(icvt(i1), vmul(sv, vs1(a[1].d[u])), f1);
            if constexpr (T > 2) f2 = vfma(icvt(i2), vmul(sv, vs1(a[2].d[u])), f2);
            if constexpr (T > 3) f3 = vfma(icvt(i3), vmul(sv, vs1(a[3].d[u])), f3);
            if constexpr (T > 4) f4 = vfma(icvt(i4_), vmul(sv, vs1(a[4].d[u])), f4);
            if constexpr (T > 5) f5 = vfma(icvt(i5), vmul(sv, vs1(a[5].d[u])), f5);
            if constexpr (T > 6) f6 = vfma(icvt(i6), vmul(sv, vs1(a[6].d[u])), f6);
            if constexpr (T > 7) f7 = vfma(icvt(i7), vmul(sv, vs1(a[7].d[u])), f7);
        }
        if constexpr (MK > 0) {
            for (int h = 0; h < MK; ++h) {
                const V mv = vsub(vz(), vld(m + h * W));
#define X(t) f##t = vfma(mv, vs1(MK == 1 ? a[t].ds[u] : a[t].ds16[2 * u + h]), f##t);
                EACH(X)
#undef X
            }
        }
    }
#define X(t) vst(o[t] + r0, f##t);
    EACH(X)
#undef X
#undef EACH
#undef PX
#undef PK
}
template <bool HALF, int MK> static void p_all(const PanelBuf& p, int nu, const ActRow* a, int nt, float* const* o, int r0) {
#if defined(TLM_K_512)
    constexpr int T = 8;
#else
    constexpr int T = 4;
#endif
    int t = 0;
    for (; t + T <= nt; t += T) p_run<T, HALF, MK>(p, nu, a + t, o + t, r0);
    switch (nt - t) {
        case 7: if constexpr (T > 7) p_run<7, HALF, MK>(p, nu, a + t, o + t, r0); break;
        case 6: if constexpr (T > 6) p_run<6, HALF, MK>(p, nu, a + t, o + t, r0); break;
        case 5: if constexpr (T > 5) p_run<5, HALF, MK>(p, nu, a + t, o + t, r0); break;
        case 4: if constexpr (T > 4) p_run<4, HALF, MK>(p, nu, a + t, o + t, r0); break;
        case 3: p_run<3, HALF, MK>(p, nu, a + t, o + t, r0); break;
        case 2: p_run<2, HALF, MK>(p, nu, a + t, o + t, r0); break;
        case 1: p_run<1, HALF, MK>(p, nu, a + t, o + t, r0); break;
        default: break;
    }
}
// o[t][r] for r < nrows (a multiple of kPanel) and any number of inputs. buf: p_bytes(n) bytes of the thread's own.
static void p_rows(int type, const uint8_t* w, size_t rs, int nrows, int n, const ActRow* a, int nt, float* const* o, uint8_t* buf) {
    const int nu = n / 32;
    PanelCore c;
    c.p = p_split(buf, nu); c.nu = nu;
    for (int r0 = 0; r0 < nrows; r0 += W) {
        const uint8_t* b = w + (size_t) r0 * rs;
        switch (type) {
#define B(TY, F, H, M) case TY: p_decode<F<PanelCore>>(qtype_info(TY).blk, qtype_info(TY).bytes, b, rs, n, c); p_turn(c.p, nu); p_all<H, M>(c.p, nu, a, nt, o, r0); break;
            B(T_Q4_0, blk_q4_0, false, 0) B(T_Q4_1, blk_q4_1, false, 2) B(T_Q5_0, blk_q5_0, false, 0) B(T_Q5_1, blk_q5_1, false, 2) B(T_Q8_0, blk_q8_0, false, 0)
            B(T_Q2_K, blk_q2_k, true, 2) B(T_Q3_K, blk_q3_k, true, 0) B(T_Q4_K, blk_q4_k, false, 1) B(T_Q5_K, blk_q5_k, false, 1) B(T_Q6_K, blk_q6_k, true, 0)
            B(T_IQ4_NL, blk_iq4_nl, false, 0) B(T_IQ4_XS, blk_iq4_xs, false, 0) B(T_MXFP4, blk_mxfp4, false, 0) B(T_NVFP4, blk_nvfp4, true, 0)
            B(T_IQ2_XXS, blk_iq2_xxs, false, 0) B(T_IQ2_XS, blk_iq2_xs, true, 0) B(T_IQ2_S, blk_iq2_s, true, 0) B(T_IQ3_XXS, blk_iq3_xxs, false, 0)
            B(T_IQ3_S, blk_iq3_s, false, 0) B(T_IQ1_S, blk_iq1_s, false, 0) B(T_IQ1_M, blk_iq1_m, true, 0) B(T_TQ1_0, blk_tq1_0, false, 0) B(T_TQ2_0, blk_tq2_0, false, 0)
            B(T_Q1_0, blk_q1_0, false, 0) B(T_Q2_0, blk_q2_0, false, 0)
#undef B
            default: return;
        }
    }
}
#else
constexpr int kPanel = 0;                               // (this level has none: rows() for everything)
static size_t p_bytes(int) { return 0; }
static void p_rows(int, const uint8_t*, size_t, int, int, const ActRow*, int, float* const*, uint8_t*) {}
#endif

static void f_rot(int n, float* u, float* v, const float* c, const float* s) {
    int i = 0;
    for (; i + W <= n; i += W) {
        const V a = vld(u + i), b = vld(v + i), cv = vld(c + i), sv = vld(s + i);
        vst(u + i, vsub(vmul(a, cv), vmul(b, sv)));
        vst(v + i, vfma(a, sv, vmul(b, cv)));
    }
    for (; i < n; ++i) { const float a = u[i], b = v[i]; u[i] = a * c[i] - b * s[i]; v[i] = a * s[i] + b * c[i]; }
}
static float f_delta(int n, float* m, const float* gv, float g, const float* k, const float* q, float v, float beta) {
    V a = vz(), b = vz();
    const V gg = vs1(g);
    int i = 0;
    float r = 0;
    for (; i + 2 * W <= n; i += 2 * W) {
        const V x = vmul(vld(m + i), gv ? vld(gv + i) : gg), y = vmul(vld(m + i + W), gv ? vld(gv + i + W) : gg);
        vst(m + i, x); vst(m + i + W, y);
        a = vfma(x, vld(k + i), a); b = vfma(y, vld(k + i + W), b);
    }
    for (int j = i; j < n; ++j) { m[j] *= gv ? gv[j] : g; r += m[j] * k[j]; }
    const float d = (v - (r + vsum(vadd(a, b)))) * beta;
    const V dv = vs1(d);
    a = vz(); b = vz(); r = 0;
    for (int j = 0; j < i; j += 2 * W) {
        const V x = vfma(dv, vld(k + j), vld(m + j)), y = vfma(dv, vld(k + j + W), vld(m + j + W));
        vst(m + j, x); vst(m + j + W, y);
        a = vfma(x, vld(q + j), a); b = vfma(y, vld(q + j + W), b);
    }
    for (int j = i; j < n; ++j) { m[j] += d * k[j]; r += m[j] * q[j]; }
    return r + vsum(vadd(a, b));
}
static float f_ssm(int n, float* o, const float* s, const float* b, const float* c, const float* dv, float a, float x) {
    const V a1 = vs1(a), xv = vs1(x);
    V u = vz(), w = vz();
    int i = 0;
    for (; i + 2 * W <= n; i += 2 * W) {
        const V p = vfma(vld(s + i), dv ? vld(dv + i) : a1, vmul(vld(b + i), xv)), q = vfma(vld(s + i + W), dv ? vld(dv + i + W) : a1, vmul(vld(b + i + W), xv));
        vst(o + i, p); vst(o + i + W, q);
        u = vfma(p, vld(c + i), u); w = vfma(q, vld(c + i + W), w);
    }
    float r = vsum(vadd(u, w));
    for (; i < n; ++i) { const float v = s[i] * (dv ? dv[i] : a) + b[i] * x; o[i] = v; r += v * c[i]; }
    return r;
}

// one row of weights as V, from number i on
template <int TY> static inline V wld(const uint8_t* w, int i) {
    if constexpr (TY == T_F32) return vld((const float*) w + i);
#if defined(TLM_K_512)
    else if constexpr (TY == T_F16) return _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*) (w + 2 * i)));
    else return _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*) (w + 2 * i))), 16));
#elif !defined(TLM_K_SCALAR)
    else if constexpr (TY == T_F16) return _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (w + 2 * i)));
    else return _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i*) (w + 2 * i))), 16));
#else
    else {
        float t[W];
        for (int k = 0; k < W; ++k) t[k] = TY == T_F16 ? h2f(rd16(w + 2 * (i + k))) : bf2f(rd16(w + 2 * (i + k)));
        return vld(t);
    }
#endif
}
// one row . T inputs, read once. (Every sum has a name: MSVC keeps an array of vectors in memory, at half the speed.)
template <int TY, int T> static void row_dots_t(const uint8_t* w, int n, const float* const* x, float* o) {
    constexpr int A = T <= 2 ? 4 : 2, SZ = TY == T_F32 ? 4 : 2;
    const float* x0 = x[0], * x1 = T > 1 ? x[1] : x0, * x2 = T > 2 ? x[2] : x0, * x3 = T > 3 ? x[3] : x0;
    V a0 = vz(), a1 = a0, a2 = a0, a3 = a0, b0 = a0, b1 = a0, b2 = a0, b3 = a0;
    int i = 0;
    for (; i + A * W <= n; i += A * W) {
#if !defined(TLM_K_SCALAR)
        _mm_prefetch((const char*) w + (size_t) i * SZ + 1024, _MM_HINT_T0);
        if (A * W * SZ > 64) _mm_prefetch((const char*) w + (size_t) i * SZ + 1088, _MM_HINT_T0);
        if (A * W * SZ > 128) { _mm_prefetch((const char*) w + (size_t) i * SZ + 1152, _MM_HINT_T0); _mm_prefetch((const char*) w + (size_t) i * SZ + 1216, _MM_HINT_T0); }
#endif
        const V v0 = wld<TY>(w, i), v1 = wld<TY>(w, i + W);
        if constexpr (T <= 2) {
            const V v2 = wld<TY>(w, i + 2 * W), v3 = wld<TY>(w, i + 3 * W);
            a0 = vfma(v0, vld(x0 + i), a0); a1 = vfma(v1, vld(x0 + i + W), a1); a2 = vfma(v2, vld(x0 + i + 2 * W), a2); a3 = vfma(v3, vld(x0 + i + 3 * W), a3);
            if constexpr (T == 2) { b0 = vfma(v0, vld(x1 + i), b0); b1 = vfma(v1, vld(x1 + i + W), b1); b2 = vfma(v2, vld(x1 + i + 2 * W), b2); b3 = vfma(v3, vld(x1 + i + 3 * W), b3); }
        } else {
            a0 = vfma(v0, vld(x0 + i), a0); a1 = vfma(v1, vld(x0 + i + W), a1); a2 = vfma(v0, vld(x1 + i), a2); a3 = vfma(v1, vld(x1 + i + W), a3);
            b0 = vfma(v0, vld(x2 + i), b0); b1 = vfma(v1, vld(x2 + i + W), b1);
            if constexpr (T == 4) { b2 = vfma(v0, vld(x3 + i), b2); b3 = vfma(v1, vld(x3 + i + W), b3); }
        }
    }
    if constexpr (T <= 2) { o[0] = vsum(vadd(vadd(a0, a1), vadd(a2, a3))); if (T == 2) o[1] = vsum(vadd(vadd(b0, b1), vadd(b2, b3))); }
    else { o[0] = vsum(vadd(a0, a1)); o[1] = vsum(vadd(a2, a3)); o[2] = vsum(vadd(b0, b1)); if (T == 4) o[3] = vsum(vadd(b2, b3)); }
    for (; i < n; ++i) {
        float v;
        if (TY == T_F32) memcpy(&v, w + 4 * i, 4); else v = TY == T_F16 ? hf(rd16(w + 2 * i)) : bf2f(rd16(w + 2 * i));
        for (int t = 0; t < T; ++t) o[t] += v * x[t][i];
    }
}
template <int TY> static void row_dots_n(const uint8_t* w, int n, const float* const* x, int nt, float* o) {
    switch (nt) {
        case 1: row_dots_t<TY, 1>(w, n, x, o); break;
        case 2: row_dots_t<TY, 2>(w, n, x, o); break;
        case 3: row_dots_t<TY, 3>(w, n, x, o); break;
        default: row_dots_t<TY, 4>(w, n, x, o); break;
    }
}
static void f_row_dots(int type, const uint8_t* w, int n, const float* const* x, int nt, float* o) {
    if (type == T_F32) row_dots_n<T_F32>(w, n, x, nt, o); else if (type == T_F16) row_dots_n<T_F16>(w, n, x, nt, o); else row_dots_n<T_BF16>(w, n, x, nt, o);
}
static void f_turn32(const float* k, size_t stride, int nb, int hk, float* o) {
    for (int j0 = 0; j0 < nb; j0 += 8) {                // 8 rows by 8 numbers at a time
        int d = 0;
#if !defined(TLM_K_SCALAR)
        if (j0 + 8 <= nb) for (; d + 8 <= hk; d += 8) {
            __m256i a[8], b[8];
            for (int r = 0; r < 8; ++r) a[r] = _mm256_loadu_si256((const __m256i*) (k + (size_t) (j0 + r) * stride + d));
            tr8x8(a, b);
            for (int r = 0; r < 8; ++r) _mm256_storeu_si256((__m256i*) (o + (size_t) (d + r) * 32 + j0), b[r]);
        }
#endif
        for (; d < hk; ++d) for (int j = j0; j < j0 + 8; ++j) o[(size_t) d * 32 + j] = j < nb ? k[(size_t) j * stride + d] : 0.0f;
    }
    for (int j = (nb + 7) / 8 * 8; j < 32; ++j) for (int d = 0; d < hk; ++d) o[(size_t) d * 32 + j] = 0.0f;
}
template <int Q, int L> static inline void sc_tile(const float* q, size_t qs, const float* t, int hk, float* o) {
    V a0 = vz(), a1 = a0, b0 = a0, b1 = a0, c0 = a0, c1 = a0, d0 = a0, d1 = a0;
    const float* q1 = q + (Q > 1 ? qs : 0), * q2 = q + (Q > 2 ? 2 * qs : 0), * q3 = q + (Q > 3 ? 3 * qs : 0);
    for (int d = 0; d < hk; ++d, t += 32) {
        const V t0 = vld(t), t1 = L > 1 ? vld(t + W) : t0;
        { const V x = vs1(q[d]); a0 = vfma(x, t0, a0); if constexpr (L > 1) a1 = vfma(x, t1, a1); }
        if constexpr (Q > 1) { const V x = vs1(q1[d]); b0 = vfma(x, t0, b0); if constexpr (L > 1) b1 = vfma(x, t1, b1); }
        if constexpr (Q > 2) { const V x = vs1(q2[d]); c0 = vfma(x, t0, c0); if constexpr (L > 1) c1 = vfma(x, t1, c1); }
        if constexpr (Q > 3) { const V x = vs1(q3[d]); d0 = vfma(x, t0, d0); if constexpr (L > 1) d1 = vfma(x, t1, d1); }
    }
    vst(o, a0); if constexpr (L > 1) vst(o + W, a1);
    if constexpr (Q > 1) { vst(o + 32, b0); if constexpr (L > 1) vst(o + 32 + W, b1); }
    if constexpr (Q > 2) { vst(o + 64, c0); if constexpr (L > 1) vst(o + 64 + W, c1); }
    if constexpr (Q > 3) { vst(o + 96, d0); if constexpr (L > 1) vst(o + 96 + W, d1); }
}
static void f_scores32(const float* q, size_t qs, int nq, const float* t, int hk, float* o) {
    constexpr int L = W >= 4 ? 2 : 1;
    int i = 0;
    for (; i < nq; i += 4) for (int c = 0; c < 32; c += L * W) {
        const float* qi = q + (size_t) i * qs;
        float* oi = o + (size_t) i * 32 + c;
        switch (nq - i) {
            case 1: sc_tile<1, L>(qi, qs, t + c, hk, oi); break;
            case 2: sc_tile<2, L>(qi, qs, t + c, hk, oi); break;
            case 3: sc_tile<3, L>(qi, qs, t + c, hk, oi); break;
            default: sc_tile<4, L>(qi, qs, t + c, hk, oi); break;
        }
    }
}
static void f_to_q8(int n, const float* x, uint8_t* o) {
    for (int b = 0; b < n / 32; ++b, x += 32, o += 34) {
        int8_t q[32]; float d, ds; int16_t s[2];
        f_quant_act(x, 32, q, nullptr, &d, &ds, s);
        const uint16_t h = f32_to_f16(d);
        memcpy(o, &h, 2); memcpy(o + 2, q, 32);
    }
}

static const FloatKernels g_fk = {
    f_bin, f_affine, f_mad, f_dot, f_sum, f_norm, f_softmax, f_unary, f_glu, f_to_f32, f_to_f16, f_quant_act,
    f_max, f_dots, f_accum, f_expsum, f_fmat, f_rot, f_delta, f_ssm, f_row_dots, f_turn32, f_scores32, f_to_q8, kPanel, p_bytes, p_rows,
};
