// tierlm engine: the GGUF weight formats, read by our own code (no ggml).
//
// Each format is a run of blocks; a block holds 32, 64 or 256 numbers. The GPU kernels take a block a piece at a time:
// a "unit" is 32 numbers of a block, and every format here has a dot product of one unit with 32 numbers of the
// activation, quantized to 8 bits (A8: 32 signed bytes, a scale d and s = d * their sum). The host side can turn any
// number of a block back into a float (deq), for the embedding rows and for tests.
//
// The byte layouts are the GGUF file formats (the same files every GGUF reader takes).
#pragma once
#include <cstdint>
#include <cstring>
#include <cmath>

#if defined(TLM_HOST_EMU)
#define TLM_HD inline
#define TLM_DEV inline
#define TLM_GPU 1
#elif defined(__CUDACC__) || defined(__HIPCC__) || defined(__HIP__)
#define TLM_HD __host__ __device__ __forceinline__
#define TLM_DEV __device__ __forceinline__
#define TLM_GPU 1
#else
#define TLM_HD inline
#define TLM_DEV inline
#endif

namespace tlm {

// GGUF tensor type numbers (the file format's)
enum Type : int {
    T_F32 = 0, T_F16 = 1, T_Q4_0 = 2, T_Q4_1 = 3, T_Q5_0 = 6, T_Q5_1 = 7, T_Q8_0 = 8,
    T_Q2_K = 10, T_Q3_K = 11, T_Q4_K = 12, T_Q5_K = 13, T_Q6_K = 14,
    T_IQ4_NL = 20, T_IQ4_XS = 23, T_BF16 = 30, T_MXFP4 = 39, T_NVFP4 = 40, T_F8_E4M3 = 43,
};

struct TypeInfo { const char * name; int blk; int bytes; bool supported; };
inline TypeInfo type_info(int t) {
    switch (t) {
        case T_F32:    return {"F32", 1, 4, true};
        case T_F16:    return {"F16", 1, 2, true};
        case T_BF16:   return {"BF16", 1, 2, true};
        case T_Q4_0:   return {"Q4_0", 32, 18, true};
        case T_Q4_1:   return {"Q4_1", 32, 20, true};
        case T_Q5_0:   return {"Q5_0", 32, 22, true};
        case T_Q5_1:   return {"Q5_1", 32, 24, true};
        case T_Q8_0:   return {"Q8_0", 32, 34, true};
        case T_Q2_K:   return {"Q2_K", 256, 84, true};
        case T_Q3_K:   return {"Q3_K", 256, 110, true};
        case T_Q4_K:   return {"Q4_K", 256, 144, true};
        case T_Q5_K:   return {"Q5_K", 256, 176, true};
        case T_Q6_K:   return {"Q6_K", 256, 210, true};
        case T_IQ4_NL: return {"IQ4_NL", 32, 18, true};
        case T_IQ4_XS: return {"IQ4_XS", 256, 136, true};
        case T_MXFP4:  return {"MXFP4", 32, 17, true};
        case T_NVFP4:  return {"NVFP4", 64, 36, true};
        case T_F8_E4M3:return {"F8_E4M3", 1, 1, true};
        default:       return {"?", 0, 0, false};
    }
}
inline bool is_float_type(int t) { return t == T_F32 || t == T_F16 || t == T_BF16; }
inline bool is_block_type(int t) { return type_info(t).supported && type_info(t).blk >= 32; }
inline int64_t row_bytes(int t, int64_t n) { const TypeInfo i = type_info(t); return i.blk ? n / i.blk * i.bytes : 0; }

// ---- small number formats ----
TLM_HD float h2f(uint16_t h) {                          // IEEE half
    const uint32_t s = (uint32_t) (h & 0x8000) << 16;
    uint32_t e = (h >> 10) & 0x1f, m = h & 0x3ff, bits;
    if (e == 0) {
        if (m == 0) bits = s;
        else {                                          // subnormal: normalise
            e = 1;
            while (!(m & 0x400)) { m <<= 1; --e; }
            m &= 0x3ff;
            bits = s | ((e + 112) << 23) | (m << 13);
        }
    } else if (e == 31) bits = s | 0x7f800000u | (m << 13);
    else bits = s | ((e + 112) << 23) | (m << 13);
    float f;
    memcpy(&f, &bits, 4);
    return f;
}
TLM_HD float bf2f(uint16_t b) { const uint32_t bits = (uint32_t) b << 16; float f; memcpy(&f, &bits, 4); return f; }
TLM_HD float e8m0_half(uint8_t x) {                     // MXFP4's block scale (times 1/2: its values are stored doubled)
    uint32_t bits = x < 2 ? 0x00200000u << x : (uint32_t) (x - 1) << 23;
    float f;
    memcpy(&f, &bits, 4);
    return f;
}
TLM_HD float ue4m3_half(uint8_t x) {                    // NVFP4's 16-number scale (unsigned E4M3), times 1/2 (as above)
    if (x == 0 || x == 0x7f) return 0.0f;
    const int e = (x >> 3) & 0xf, m = x & 7;
    const float raw = e == 0 ? ldexpf((float) m, -9) : ldexpf(1.0f + m / 8.0f, e - 7);
    return raw * 0.5f;
}
TLM_HD float f8e4m3(uint8_t x) {                        // signed E4M3 (bias 7; S.1111.111 is NaN, read as 0)
    const int e = (x >> 3) & 0xf, m = x & 7;
    if (e == 15 && m == 7) return 0.0f;
    const float v = e == 0 ? ldexpf((float) m, -9) : ldexpf(1.0f + m / 8.0f, e - 7);
    return x & 0x80 ? -v : v;
}

// 4-bit code tables (as signed bytes): IQ4_NL / IQ4_XS's non-linear grid, and E2M1 doubled (MXFP4, NVFP4)
#if defined(TLM_GPU)
static __device__ __constant__ const int8_t k_iq4nl_d[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
static __device__ __constant__ const int8_t k_fp4_d[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};
#endif
static const int8_t k_iq4nl_h[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
static const int8_t k_fp4_h[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};
TLM_HD int8_t iq4nl(int n) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    return k_iq4nl_d[n];
#else
    return k_iq4nl_h[n];
#endif
}
TLM_HD int8_t fp4(int n) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    return k_fp4_d[n];
#else
    return k_fp4_h[n];
#endif
}

TLM_HD uint16_t rd16(const uint8_t * p) { return (uint16_t) (p[0] | (p[1] << 8)); }
TLM_HD void k4_scale_min(int j, const uint8_t * q, int & d, int & m) {   // Q4_K / Q5_K 6-bit scales and mins
    if (j < 4) { d = q[j] & 63; m = q[j + 4] & 63; }
    else { d = (q[j + 4] & 0xf) | ((q[j - 4] >> 6) << 4); m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4); }
}

// ---- one number of a block, as a float (host: embedding rows, tests; device: slow paths) ----
TLM_HD float deq(int t, const uint8_t * b, int i) {
    switch (t) {
        case T_F32: { float f; memcpy(&f, b + 4 * i, 4); return f; }
        case T_F16: return h2f(rd16(b + 2 * i));
        case T_BF16: return bf2f(rd16(b + 2 * i));
        case T_F8_E4M3: return f8e4m3(b[i]);
        case T_Q8_0: return h2f(rd16(b)) * (float) (int8_t) b[2 + i];
        case T_Q4_0: { const int q = i < 16 ? b[2 + i] & 0xf : b[2 + i - 16] >> 4; return h2f(rd16(b)) * (float) (q - 8); }
        case T_Q4_1: { const int q = i < 16 ? b[4 + i] & 0xf : b[4 + i - 16] >> 4; return h2f(rd16(b)) * (float) q + h2f(rd16(b + 2)); }
        case T_Q5_0: {
            const uint32_t qh = (uint32_t) b[2] | ((uint32_t) b[3] << 8) | ((uint32_t) b[4] << 16) | ((uint32_t) b[5] << 24);
            const int q = (i < 16 ? b[6 + i] & 0xf : b[6 + i - 16] >> 4) | (((qh >> i) & 1) << 4);
            return h2f(rd16(b)) * (float) (q - 16);
        }
        case T_Q5_1: {
            const uint32_t qh = (uint32_t) b[4] | ((uint32_t) b[5] << 8) | ((uint32_t) b[6] << 16) | ((uint32_t) b[7] << 24);
            const int q = (i < 16 ? b[8 + i] & 0xf : b[8 + i - 16] >> 4) | (((qh >> i) & 1) << 4);
            return h2f(rd16(b)) * (float) q + h2f(rd16(b + 2));
        }
        case T_IQ4_NL: { const int q = i < 16 ? b[2 + i] & 0xf : b[2 + i - 16] >> 4; return h2f(rd16(b)) * (float) iq4nl(q); }
        case T_MXFP4: { const int q = i < 16 ? b[1 + i] & 0xf : b[1 + i - 16] >> 4; return e8m0_half(b[0]) * (float) fp4(q); }
        case T_NVFP4: {
            const int s = i / 16, j = i % 16;
            const int q = j < 8 ? b[4 + s * 8 + j] & 0xf : b[4 + s * 8 + j - 8] >> 4;
            return ue4m3_half(b[s]) * (float) fp4(q);
        }
        case T_Q4_K: {
            const int u = i / 32, l = i % 32, j = u / 2;
            int sc, mn;
            k4_scale_min(u, b + 4, sc, mn);
            const uint8_t x = b[16 + 32 * j + l];
            const int q = (u & 1) ? x >> 4 : x & 0xf;
            return h2f(rd16(b)) * sc * q - h2f(rd16(b + 2)) * mn;
        }
        case T_Q5_K: {
            const int u = i / 32, l = i % 32, j = u / 2;
            int sc, mn;
            k4_scale_min(u, b + 4, sc, mn);
            const uint8_t x = b[48 + 32 * j + l];
            const int q = ((u & 1) ? x >> 4 : x & 0xf) | (((b[16 + l] >> u) & 1) << 4);
            return h2f(rd16(b)) * sc * q - h2f(rd16(b + 2)) * mn;
        }
        case T_Q6_K: {
            const int n = i / 128, r = i % 128, k = r / 32, l = r % 32;
            const uint8_t * ql = b + 64 * n, * qh = b + 128 + 32 * n;
            const int8_t * sc = (const int8_t *) (b + 192 + 8 * n);
            int q;
            switch (k) {
                case 0:  q = (ql[l] & 0xf) | (((qh[l] >> 0) & 3) << 4); break;
                case 1:  q = (ql[l + 32] & 0xf) | (((qh[l] >> 2) & 3) << 4); break;
                case 2:  q = (ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4); break;
                default: q = (ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4); break;
            }
            return h2f(rd16(b + 208)) * sc[2 * k + l / 16] * (float) (q - 32);
        }
        case T_IQ4_XS: {
            const int ib = i / 32, l = i % 32;
            const int ls = ((b[4 + ib / 2] >> (4 * (ib % 2))) & 0xf) | (((rd16(b + 2) >> (2 * ib)) & 3) << 4);
            const uint8_t x = b[8 + 16 * ib + (l % 16)];
            return h2f(rd16(b)) * (float) (ls - 32) * (float) iq4nl(l < 16 ? x & 0xf : x >> 4);
        }
        case T_Q2_K: {   // scales[16] (4-bit scale | 4-bit min), qs[64], d, dmin: 16 numbers a scale, 2 bits each
            const int n = i / 128, r = i % 128, sh = r / 32, l = r % 32;
            const int is = n * 8 + sh * 2 + l / 16;
            const uint8_t x = b[16 + 32 * n + l];
            const int q = (x >> (2 * sh)) & 3;
            return h2f(rd16(b + 80)) * (b[is] & 0xf) * q - h2f(rd16(b + 82)) * (b[is] >> 4);
        }
        case T_Q3_K: {   // hmask[32], qs[64], scales[12] (6-bit, packed), d
            const int n = i / 128, r = i % 128, sh = r / 32, l = r % 32;
            const int is = n * 8 + sh * 2 + l / 16;
            const uint8_t * sb = b + 96;
            uint32_t aux[4];
            const uint32_t k1 = 0x03030303, k2 = 0x0f0f0f0f;
            memcpy(aux, sb, 12);
            const uint32_t tmp = aux[2];
            aux[2] = ((aux[0] >> 4) & k2) | (((tmp >> 4) & k1) << 4);
            aux[3] = ((aux[1] >> 4) & k2) | (((tmp >> 6) & k1) << 4);
            aux[0] = (aux[0] & k2) | (((tmp >> 0) & k1) << 4);
            aux[1] = (aux[1] & k2) | (((tmp >> 2) & k1) << 4);
            const int8_t sc = ((const int8_t *) aux)[is] - 32;
            const uint8_t x = b[32 + 32 * n + l];
            const int lo = (x >> (2 * sh)) & 3;
            const int hm = (b[l] >> (n * 4 + sh)) & 1;
            return h2f(rd16(b + 108)) * sc * (float) (lo - (hm ? 0 : 4));
        }
        default: return 0.0f;
    }
}

// ---- 8-bit activations, 32 a block ----
struct A8 {
    int8_t q[32];
    float d;                    // scale
    float s;                    // d * sum(q)
};

} // namespace tlm
