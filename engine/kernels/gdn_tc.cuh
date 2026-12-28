// tierlm engine, kernel library: DeltaNet's chunks of a prompt (prefill_gdn.cuh) with every matrix product on the f16 tensor cores (NVIDIA sm_80+).
//
//   k_pf_gdn_scan_tc<FULL>   k_pf_gdn_scan's job, inputs and outputs, from the same prep: M0 k, M0 q, R, U = T R, the outputs, the next M
//
// A warp owns 8 of a value head's rows for the whole prompt. Its memory M (128 keys x 8 values) stays in registers in f32, laid out as the tensor
// cores' accumulators are, so the update adds to it in place. M as an operand is that, scaled by a power of two, packed to f16 and turned over
// (movmatrix): key and value change places, nothing passes through shared memory. R and U go the same way.
//
// What is rounded: the tensor cores take f16, 11 bits. An operand is given as two f16 numbers, its f16 and what that left out (attn_u.cuh's
// k_pf_qsa_score), and a product is hi hi + lo hi + hi lo: what is dropped is about 2^-22 of a term, as f32 sums lose. All sums are f32.
//   the small solve and q.k's table   always in two parts: a token's U goes into every later token of its chunk
//   M, k, q and the update            FULL: in two parts. Not FULL: f16 alone, a third of the products, each term to 2^-12
// The scales: M's, R's and U's largest number of the warp's 8 rows is brought to 2^14..2^15. q and k have length 1, T, q.k and the decays are <= 1.
//
// Shared memory: the next chunk as it lies on the card (async copies, made while this chunk is worked on), and this chunk's tables in f16.
// q and k must be normed already (k_pf_gdn_unit).
#pragma once
#include "attn_r.cuh"
#include "prefill_gdn.cuh"

namespace tlm {

#if defined(TLM_HAS_ATTN_R)
#define TLM_HAS_GDN_TC 1
constexpr int kGtRowsMax = 64;                                  // value rows a block, at most (8 a warp)
constexpr int kGtQkP = 2 * kGdnS + 16, kGtTbP = 2 * kPfGdnC + 16;   // a row's bytes in the f16 tables: 8 rows of 16 bytes in different banks
constexpr int kGtRawQk = 2 * kPfGdnC * kGdnS * 4, kGtRawCtl = kPfGdnCtl * 4;
static inline size_t gdn_tc_smem(int rows) { return (size_t) kGtRawQk + kGtRawCtl + kPfGdnC * rows * 4 + (size_t) 2 * 2 * kPfGdnC * (kGtQkP + kGtTbP); }
// value rows a block: 32, or 64 on a card with fewer SMs than 32-row blocks (a block has an SM to itself)
static inline int gdn_tc_rows(int Hv, int sms) { return Hv * (kGdnS / 32) <= sms ? 32 : kGtRowsMax; }
// the copies are 16 bytes each, so everything must lie on 16
static inline bool gdn_tc_ok(const PfGdnArgs & p) {
    return p.unit && p.N > 0 && p.cv_stride % 4 == 0 && (uintptr_t) p.cv % 16 == 0 && (uintptr_t) p.ctl % 16 == 0;
}

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
// four 8 x 8 tiles of f16 as they lie; and turned over (rows and columns change places). Lane i: the address of row i % 8 of tile i / 8
static __device__ __forceinline__ void gt_ldm4(uint32_t (&r)[4], const uint8_t * p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
        : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"((unsigned) __cvta_generic_to_shared(p)) : "memory");
}
static __device__ __forceinline__ void gt_ldm4t(uint32_t (&r)[4], const uint8_t * p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
        : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"((unsigned) __cvta_generic_to_shared(p)) : "memory");
}
// an 8 x 8 tile in the warp's registers turned over: lane 4 g + c gives row g's numbers 2c, 2c + 1 and gets column g's
static __device__ __forceinline__ uint32_t gt_turn(uint32_t a) {
    uint32_t d;
    asm volatile("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;" : "=r"(d) : "r"(a));
    return d;
}
// the power of two that brings the warp's largest number to 2^14..2^15, and its inverse
static __device__ __forceinline__ float gt_scale(float amax, float & inv) {
    int e = (int) (__float_as_uint(tlm_warp_max(amax)) >> 23);
    e = e < 40 ? 40 : e > 254 ? 254 : e;                        // (all but zero: 2^101 and no more)
    inv = __uint_as_float((uint32_t) (e - 14) << 23);
    return __uint_as_float((uint32_t) (268 - e) << 23);
}
// accumulator tiles (rows g and g + 8, columns 2c and 2c + 1) x s as a product's second operand: [the f16 part, the rest][upper, lower 8 rows]
static __device__ __forceinline__ void gt_pack(const float (&x)[4], float s, uint32_t (&hi)[2], uint32_t (&lo)[2], bool rest) {
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        const float a = x[2 * h] * s, b = x[2 * h + 1] * s;
        const uint32_t w = ar_pack(a, b);
        hi[h] = gt_turn(w);
        lo[h] = rest ? gt_turn(ar_pack(a - ar_lo(w), b - ar_hi(w))) : 0u;
    }
}
#endif

// Grid (Hv, 128 / RB), RB = 32 or 64 value rows a block; 4 RB threads; dynamic shared memory gdn_tc_smem(RB).
template <bool FULL>
__global__ void TLM_LB1(4 * kGtRowsMax) k_pf_gdn_scan_tc(const PfGdnArgs p) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    constexpr int S = kGdnS, C = kPfGdnC, NK = S / 16, NT = C / 16;
    static_assert(S == 128 && C == 32, "8 tiles of keys, 2 of tokens");
    TLM_DYN_SMEM(uint8_t, sm);
    const int BT = (int) blockDim.x, RB = BT / 4;
    uint8_t * const rq = sm, * const rc = rq + kGtRawQk, * const rv = rc + kGtRawCtl;    // the next chunk: q then k [32][128], ctl, v [32][RB], all f32
    uint8_t * const qk = rv + C * RB * 4, * const tb = qk + 2 * 2 * C * kGtQkP;          // this one, f16: [f16 part, rest][q, k][32], [..][T, q.k][32]
    const int iv = (int) blockIdx.x, tid = (int) threadIdx.x, lane = tlm_lane(), g = lane >> 2, c = lane & 3, r8 = lane & 7, tl = lane >> 3;
    const int jb = (int) blockIdx.y * RB, jw = tid / 32 * 8, kh = pf_gdn_kh(p, iv), nch = (p.N + C - 1) / C;
    auto issue = [&](int ch) {
        const int c0 = ch * C, nv = p.N - c0 < C ? p.N - c0 : C;
        for (int i = tid; i < kGtRawQk / 16; i += BT) {         // (rows past the last token: its own again)
            const int w = i / (C * S / 4), t = i / (S / 4) % C, pc = i % (S / 4);
            tlm_cp_async16(rq + 16 * i, p.cv + (size_t) (c0 + (t < nv ? t : nv - 1)) * p.cv_stride + (size_t) (w * p.Hk + kh) * S + 4 * pc);
        }
        for (int i = tid; i < C * RB / 4; i += BT) {
            const int t = i / (RB / 4), pc = i % (RB / 4);
            tlm_cp_async16(rv + 16 * i, p.cv + (size_t) (c0 + (t < nv ? t : nv - 1)) * p.cv_stride + (size_t) 2 * p.Hk * S + (size_t) iv * S + jb + 4 * pc);
        }
        const float * ctl = p.ctl + ((size_t) iv * nch + ch) * kPfGdnCtl;
        for (int i = tid; i < kGtRawCtl / 16; i += BT) tlm_cp_async16(rc + 16 * i, ctl + 4 * i);
    };
    tlm_pdl_wait();
    issue(0);
    tlm_cp_async_commit();
    // the lane's part of M: tile n's keys 16 n + g and + 8, values 2c and 2c + 1 of the warp's 8
    float * const M = p.state + (size_t) iv * S * S + (size_t) (jb + jw + 2 * c) * S + g;
    float m[NK][4];
#pragma unroll
    for (int n = 0; n < NK; ++n)
#pragma unroll
        for (int e = 0; e < 4; ++e) m[n][e] = M[(e & 1) * S + 16 * n + 8 * (e >> 1)];
    const float qs = k_rsqrt((float) S);
    for (int ch = 0; ch < nch; ++ch) {
        const int c0 = ch * C, nv = p.N - c0 < C ? p.N - c0 : C;
        tlm_cp_async_wait<0>();
        __syncthreads();                                        // (the chunk is here, and nobody reads the one before any more)
        for (int i = tid; i < kGtRawQk / 16; i += BT) {
            const float4 x = *(const float4 *) (rq + 16 * i);
            const int at = i / (S / 4) * kGtQkP + i % (S / 4) * 8;
            const uint32_t a = ar_pack(x.x, x.y), b = ar_pack(x.z, x.w);
            *(uint2 *) (qk + at) = make_uint2(a, b);
            if (FULL) *(uint2 *) (qk + 2 * C * kGtQkP + at) = make_uint2(ar_pack(x.x - ar_lo(a), x.y - ar_hi(a)), ar_pack(x.z - ar_lo(b), x.w - ar_hi(b)));
        }
        for (int i = tid; i < 2 * C * C / 4; i += BT) {
            const float4 x = *(const float4 *) (rc + 16 * i);
            const int at = i / (C / 4) * kGtTbP + i % (C / 4) * 8;
            const uint32_t a = ar_pack(x.x, x.y), b = ar_pack(x.z, x.w);
            *(uint2 *) (tb + at) = make_uint2(a, b);
            *(uint2 *) (tb + 2 * C * kGtTbP + at) = make_uint2(ar_pack(x.x - ar_lo(a), x.y - ar_hi(a)), ar_pack(x.z - ar_lo(b), x.w - ar_hi(b)));
        }
        // the lane's tokens g, g + 8 (tile 0), g + 16, g + 24 (tile 1): v, the decays
        float v[NT][4], gam[NT][2], gend[NT][2];
        const float * const dec = (const float *) rc + 2 * C * C;
#pragma unroll
        for (int t = 0; t < NT; ++t)
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int tk = 16 * t + 8 * h + g;
                const float * vr = (const float *) rv + tk * RB + jw + 2 * c;
                v[t][2 * h] = vr[0]; v[t][2 * h + 1] = vr[1];
                gam[t][h] = dec[tk]; gend[t][h] = dec[C + tk];  // (0 past the last token)
            }
        const float gC = dec[nv - 1];
        __syncthreads();                                        // (all copied out: the next chunk may land)
        if (ch + 1 < nch) issue(ch + 1);
        tlm_cp_async_commit();

        // M0 k and M0 q: tokens x values
        float amax = 0.0f, im, ir, iu;
#pragma unroll
        for (int n = 0; n < NK; ++n)
#pragma unroll
            for (int e = 0; e < 4; ++e) amax = k_fmax(amax, fabsf(m[n][e]));
        const float sm_ = gt_scale(amax, im);
        float a[2][NT][4];                                      // [q, k]
#pragma unroll
        for (int t = 0; t < NT; ++t)
#pragma unroll
            for (int e = 0; e < 4; ++e) a[0][t][e] = a[1][t][e] = 0.0f;
#pragma unroll
        for (int n = 0; n < NK; ++n) {
            uint32_t hi[2], lo[2];
            gt_pack(m[n], sm_, hi, lo, FULL);
#pragma unroll
            for (int t = 0; t < NT; ++t)
#pragma unroll
                for (int w = 0; w < 2; ++w) {                   // tiles: tokens 0-7 and 8-15 of keys 16 n.., then of 16 n + 8..
                    const uint8_t * at = qk + (w * C + 16 * t + 8 * (tl & 1) + r8) * kGtQkP + 32 * n + 16 * (tl >> 1);
                    uint32_t x[4];
                    if (FULL) {
                        gt_ldm4(x, at + 2 * C * kGtQkP);
                        ar_mma(a[w][t], x, hi[0], hi[1]);
                    }
                    gt_ldm4(x, at);
                    if (FULL) ar_mma(a[w][t], x, lo[0], lo[1]);
                    ar_mma(a[w][t], x, hi[0], hi[1]);
                }
        }
        // R = v - gam M0 k, then U = T R (T is lower triangular: a tile of tokens needs itself and those before)
        float r[NT][4], u[NT][4], o[NT][4];
        uint32_t bh[NT][2], bl[NT][2];
        amax = 0.0f;
#pragma unroll
        for (int t = 0; t < NT; ++t)
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                r[t][e] = 16 * t + 8 * (e >> 1) + g < nv ? v[t][e] - gam[t][e >> 1] * (a[1][t][e] * im) : 0.0f;
                amax = k_fmax(amax, fabsf(r[t][e]));
                u[t][e] = o[t][e] = 0.0f;
            }
        const float sr = gt_scale(amax, ir);
#pragma unroll
        for (int t = 0; t < NT; ++t) gt_pack(r[t], sr, bh[t], bl[t], true);
        auto tri = [&](float (&y)[NT][4], int w) {              // y += table w (T, q.k) x the operand in bh, bl
#pragma unroll
            for (int t = 0; t < NT; ++t)
#pragma unroll
                for (int s = 0; s <= t; ++s) {
                    const uint8_t * at = tb + (w * C + 16 * t + 8 * (tl & 1) + r8) * kGtTbP + 32 * s + 16 * (tl >> 1);
                    uint32_t x[4];
                    gt_ldm4(x, at + 2 * C * kGtTbP);
                    ar_mma(y[t], x, bh[s][0], bh[s][1]);
                    gt_ldm4(x, at);
                    ar_mma(y[t], x, bl[s][0], bl[s][1]);
                    ar_mma(y[t], x, bh[s][0], bh[s][1]);
                }
        };
        tri(u, 0);
        amax = 0.0f;
#pragma unroll
        for (int t = 0; t < NT; ++t)
#pragma unroll
            for (int e = 0; e < 4; ++e) { u[t][e] *= ir; amax = k_fmax(amax, fabsf(u[t][e])); }
        const float su = gt_scale(amax, iu);
#pragma unroll
        for (int t = 0; t < NT; ++t) gt_pack(u[t], su, bh[t], bl[t], true);
        tri(o, 1);
        // the next M = gC M + sum over tokens of k (gend u)
#pragma unroll
        for (int t = 0; t < NT; ++t) {
#pragma unroll
            for (int e = 0; e < 4; ++e) u[t][e] *= gend[t][e >> 1];
            gt_pack(u[t], su, bh[t], bl[t], FULL);
        }
#pragma unroll
        for (int n = 0; n < NK; ++n) {
            float z[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
            for (int t = 0; t < NT; ++t) {                      // turned over: keys 0-7 and 8-15 of tokens 16 t.., then of 16 t + 8..
                const uint8_t * at = qk + (C + 16 * t + 8 * (tl >> 1) + r8) * kGtQkP + 32 * n + 16 * (tl & 1);
                uint32_t x[4];
                if (FULL) {
                    gt_ldm4t(x, at + 2 * C * kGtQkP);
                    ar_mma(z, x, bh[t][0], bh[t][1]);
                }
                gt_ldm4t(x, at);
                if (FULL) ar_mma(z, x, bl[t][0], bl[t][1]);
                ar_mma(z, x, bh[t][0], bh[t][1]);
            }
#pragma unroll
            for (int e = 0; e < 4; ++e) m[n][e] = tlm_fma(z[e], iu, gC * m[n][e]);
        }
#pragma unroll
        for (int t = 0; t < NT; ++t)
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int tk = 16 * t + 8 * h + g;
                if (tk >= nv) continue;
                float * y = p.o + (size_t) (c0 + tk) * p.o_stride + (size_t) iv * S + jb + jw + 2 * c;
#pragma unroll
                for (int e = 0; e < 2; ++e) y[e] = tlm_fma(o[t][2 * h + e], iu, gam[t][h] * (a[0][t][2 * h + e] * im)) * qs;
            }
    }
    if (p.write_state)
#pragma unroll
        for (int n = 0; n < NK; ++n)
#pragma unroll
            for (int e = 0; e < 4; ++e) M[(e & 1) * S + 16 * n + 8 * (e >> 1)] = m[n][e];
    tlm_pdl_trigger();
#endif
}
#endif // NVIDIA

} // namespace tlm
