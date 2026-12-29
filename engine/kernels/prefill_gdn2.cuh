// tierlm engine, kernel library: DeltaNet for a prompt, second version (TIERLM_Q4X_PREFILL_GDN2). The same maths as prefill_gdn.cuh
// (its header has the recurrence), from the same inputs to the same outputs, in three kernels where there were six:
//
//   k_pf_gdn2_prep    per (key head, 16 tokens): the convolution + silu of q and k straight from the product's rows, their norm to
//                     length 1, both as f16 packets for the scan; k.k and q.k once per KEY head on the tensor cores (they don't
//                     depend on the value head); then per value head the decays, the small solve and the tables, ready as the
//                     scan's operands. Replaces k_pf_gdn_conv (q and k), k_pf_gdn_unit and k_pf_gdn_prep.
//   k_pf_gdn2_scan    per (value head, RB value rows): gdn_tc.cuh's scan (M in registers, laid out as the tensor cores' accumulators),
//                     in chunks of 16, the packets copied ahead through a ring of stages (one copy a packet on sm_90+), v's convolution
//                     + silu made in registers from the product's rows, the f16 scales from bounds instead of the numbers' maximum. Replaces k_pf_gdn_conv (v) and k_pf_gdn_scan_tc.
//   k_pf_gdn2_norm    the gated norm -> 8-bit blocks, a warp a (token, value head), no shared memory: bit for bit k_pf_gdn_norm's.
//
// What is in memory between them: per (key head, chunk) 8,192 bytes (q, k in f16), per (value head, chunk) 2,192 (two tables in two
// f16 parts, the decays, three bounds): 6 KB a token for Qwen4-35B, where the first version moved 32 KB of convolution output, 4 KB of tables and
// read q and k once per value head. The engine may hand a prompt over in slices so these, and o, stay in the card's L2 cache.
//
// What is rounded (gdn_tc.cuh's scheme): q and k, of length 1, to f16; M, R and U scaled by a power of two per warp and chunk (from a bound on their size: see the scan), then
// f16. M k, M q and the update take one f16 product a term (each to 2^-12 of the term; gdn_tc's <false>). The solve and q.k's table, whose
// result goes into every later token of the chunk, and k.k, q.k themselves: two f16 parts (2^-22). All sums are f32, M stays f32.
//
// The convolution's state is NOT advanced here: k_pf_gdn_conv_state (prefill_gdn.cuh) does that, after the last slice.
// NVIDIA sm_80+ (f16 tensor cores, ldmatrix, cp.async), 4 convolution taps, S = 128, Hv / Hk <= 4.
#pragma once
#include "gdn_tc.cuh"

namespace tlm {

#if defined(TLM_HAS_GDN_TC)
#define TLM_HAS_GDN2 1
constexpr int kG2C = 16;                                        // tokens a chunk
constexpr int kG2Qk = 2 * kG2C * kGdnS * 2;                     // a (key head, chunk) packet: q [16][128] then k [16][128], f16
constexpr int kG2Tb = 4 * kG2C * kG2C * 2;                      // a (value head, chunk) record: T beta, q.k (f16 parts), their rests,
constexpr int kG2Ctl = kG2Tb + 2 * kG2C * 4 + 16;               //   then e^L [16], the decays to the chunk's end [16]; the largest row sum of |T beta|, e^L and decay (f32; 4 bytes free)
constexpr int kG2Stage = kG2Qk + kG2Ctl;                        // a chunk in the scan's shared memory: the packet and the record as they lie on the card
#if !defined(TLM_G2_FRESH)
#define TLM_G2_FRESH 2
#endif
constexpr int kG2Fresh = TLM_G2_FRESH;                           // the scan takes the memory's largest number exactly every so many chunks (between: a bound)
constexpr int kG2GMax = 4;                                      // value heads a key head, at most
constexpr int kG2QkP = 2 * kGdnS + 16;                          // a row's bytes in prep's shared memory: 8 rows of 16 bytes in different banks
constexpr int kG2RowsMax = 64;                                  // value rows a scan block, at most (8 a warp)

struct PfGdn2Args {
    float * state;                                  // [Hv][S][S], transposed (prefill_gdn.cuh); read, and written when write_state
    const float * raw; int64_t raw_stride;          // the segment's tokens: [q Hk*S | k Hk*S | v Hv*S] BEFORE the convolution
    const float * conv_w, * conv_state;             // [CD][4]; [CD][3]: the inputs before the segment's token 0
    const float * ba; int64_t ba_stride;            // per token: [beta_raw | alpha_raw] (gdn.cuh's gdn_beta_at)
    const float * dt, * A;                          // [Hv]
    uint8_t * qk;                                   // scratch [Hk][chunks][kG2Qk]
    uint8_t * ctl;                                  // scratch [Hv][chunks][kG2Ctl]
    float * o; int64_t o_stride;                    // [Hv * S] per token of the segment
    int Hk, Hv, grouped, ba_khead, write_state;
    int t0, n;                                      // the slice: tokens [t0, t0 + n) of the segment; t0 a multiple of 16
    float eps;
};
static __device__ __host__ __forceinline__ int gdn2_chunks(int n) { return (n + kG2C - 1) / kG2C; }
static inline size_t gdn2_qk_bytes(int Hk, int n) { return (size_t) Hk * gdn2_chunks(n) * kG2Qk; }
static inline size_t gdn2_ctl_bytes(int Hv, int n) { return (size_t) Hv * gdn2_chunks(n) * kG2Ctl; }
constexpr int kG2VRows = kG2C + 3;                              // v's rows a chunk's convolution reads
static __device__ __host__ __forceinline__ size_t gdn2_vpitch(int rows) { return (size_t) rows * 4 + 32; }         // (a row's bytes: 8 token rows in different banks)
static __device__ __host__ __forceinline__ size_t gdn2_stage(int rows) { return kG2Stage + kG2VRows * gdn2_vpitch(rows); }
static inline size_t gdn2_smem(int rows, int stages) { return (size_t) stages * gdn2_stage(rows) + 4 * sizeof(uint64_t); }     // (+ the stages' barriers)
// value rows a block: as gdn_tc.cuh's (32, or 64 on a card with fewer SMs than 32-row blocks)
static inline int gdn2_rows(int Hv, int sms) { return gdn_tc_rows(Hv, sms); }
static inline bool gdn2_ok(const PfGdn2Args & p, int S, int kc) {
    return S == kGdnS && kc == 4 && p.n > 0 && p.t0 >= 0 && p.t0 % kG2C == 0 && p.Hk > 0 && p.Hv % p.Hk == 0 && p.Hv / p.Hk <= kG2GMax && p.raw_stride % 4 == 0 &&
           (uintptr_t) p.raw % 16 == 0 && (uintptr_t) p.conv_w % 16 == 0 && (uintptr_t) p.qk % 16 == 0 && (uintptr_t) p.ctl % 16 == 0 && (uintptr_t) p.o % 8 == 0 && p.o_stride % 2 == 0;
}
// tokens a slice, so that a slice's packets, tables and o (what prep writes and scan and norm read back) stay in `share` of the L2 cache:
// a multiple of 16, at least 128; 0 = the whole segment at once (cache unknown)
static inline int gdn2_slice(int l2_bytes, int Hk, int Hv, double share = 0.5) {
    if (l2_bytes <= 0) return 0;
    const double per_tok = (double) Hk * kG2Qk / kG2C + (double) Hv * kG2Ctl / kG2C + (double) Hv * kGdnS * 4;
    const int t = (int) (share * l2_bytes / per_tok) / kG2C * kG2C;
    return t < 128 ? 128 : t;
}

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
// two 8 x 8 tiles of f16 as they lie: lane i (< 16) gives the address of row i % 8 of tile i / 8
static __device__ __forceinline__ void g2_ldm2(uint32_t (&r)[2], const uint8_t * p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];" : "=r"(r[0]), "=r"(r[1]) : "r"((unsigned) __cvta_generic_to_shared(p)) : "memory");
}
static __device__ __forceinline__ uint16_t g2_h(float x) { return __half_as_ushort(__float2half_rn(x)); }
static __device__ __forceinline__ float g2_f(uint16_t h) { return __half2float(__ushort_as_half(h)); }
// x / (1 + e^-x) and 1 / (1 + e^-x) with the card's own 2^x and 1/x (each within 2 units in the last place: about 5e-7 of the result, where
// k_silu's expf and division cost about as much as all the rest of a chunk). TLM_G2_EXACT: k_silu and k_sigm themselves, to compare.
static __device__ __forceinline__ float g2_sigm(float x) {
#if defined(TLM_G2_EXACT)
    return k_sigm(x);
#else
    float e, r;
    asm("ex2.approx.f32 %0, %1;" : "=f"(e) : "f"(x * -1.4426950408889634f));
    asm("rcp.approx.f32 %0, %1;" : "=f"(r) : "f"(1.0f + e));
    return r;
#endif
}
static __device__ __forceinline__ float g2_silu(float x) {
#if defined(TLM_G2_EXACT)
    return k_silu(x);
#else
    return x * g2_sigm(x);
#endif
}
// the 4-tap causal convolution + silu, k_pf_gdn_conv's operations in its order
static __device__ __forceinline__ float g2_conv(float x0, float x1, float x2, float x3, const float (&w)[4]) {
    return g2_silu(tlm_fma(x3, w[3], tlm_fma(x2, w[2], tlm_fma(x1, w[1], tlm_fma(x0, w[0], 0.0f)))));
}
#endif

// Grid (Hk, chunks of the slice); 256 threads. Thread = (q or k, 16 of the head's 128 numbers, one of the chunk's 16 tokens).
__global__ void __launch_bounds__(256) k_pf_gdn2_prep(const PfGdn2Args p) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    constexpr int S = kGdnS, C = kG2C, P = kG2QkP, GM = kG2GMax;
    static_assert(S == 128 && C == 16, "a warp's 16 x 16 tiles");
    TLM_SHARED __align__(16) uint8_t qk[2][2][C * P];           // [the f16 part, the rest][q, k][token]
    TLM_SHARED __align__(16) uint8_t rec[GM][kG2Ctl];           // the value heads' records as they go out
    TLM_SHARED float ss[8][C], gram[2][C][C + 1], lam[GM][C], beta[GM][C], A[GM][C][C + 1], rs[GM][C];
    tlm_pdl_wait();
    const int kh = (int) blockIdx.x, ch = (int) blockIdx.y, tid = (int) threadIdx.x, lane = tlm_lane(), warp = tid >> 5;
    const int G = p.Hv / p.Hk, nch = gdn2_chunks(p.n), c0 = ch * C, nv = p.n - c0 < C ? p.n - c0 : C, a0 = p.t0 + c0;
    const int half = tid >> 7, r = tid & (C - 1), cg = (tid >> 4) & 7, cn = (half * p.Hk + kh) * S + cg * 16;
    // the convolution of the thread's token from its 4 rows (16 numbers each), then its part of the token's sum of squares
    float v[16];
    {
        float x[4][16];
        const int at = a0 + (r < nv ? r : nv - 1);              // (a token past the end: the last one's rows, its result unused)
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int a = at - 3 + j;
            if (a >= 0) {
                const float4 * row = (const float4 *) (p.raw + (size_t) a * p.raw_stride + cn);
#pragma unroll
                for (int i = 0; i < 4; ++i) { const float4 y = row[i]; x[j][4 * i] = y.x; x[j][4 * i + 1] = y.y; x[j][4 * i + 2] = y.z; x[j][4 * i + 3] = y.w; }
            } else {
#pragma unroll
                for (int i = 0; i < 16; ++i) x[j][i] = p.conv_state[(size_t) (cn + i) * 3 + 3 + a];
            }
        }
        float sq = 0.0f;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            const float4 w4 = *(const float4 *) (p.conv_w + (size_t) (cn + i) * 4);
            const float w[4] = {w4.x, w4.y, w4.z, w4.w};
            v[i] = r < nv ? g2_conv(x[0][i], x[1][i], x[2][i], x[3][i], w) : 0.0f;
            sq = tlm_fma(v[i], v[i], sq);
        }
        sq += tlm_shfl_xor(sq, 16);                             // (lanes l and l ^ 16: the same token)
        if (lane < C) ss[warp][r] = sq;
    }
    __syncthreads();
    {
        const int w0 = half * 4;
        const float rn = k_rsqrt(ss[w0][r] + ss[w0 + 1][r] + ss[w0 + 2][r] + ss[w0 + 3][r] + p.eps);
        uint32_t hi[8], lo[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float x0 = v[2 * i] * rn, x1 = v[2 * i + 1] * rn;
            const uint16_t h0 = g2_h(x0), h1 = g2_h(x1);
            hi[i] = (uint32_t) h0 | (uint32_t) h1 << 16;
            lo[i] = (uint32_t) g2_h(x0 - g2_f(h0)) | (uint32_t) g2_h(x1 - g2_f(h1)) << 16;
        }
        uint4 * dh = (uint4 *) (qk[0][half] + r * P + cg * 32), * dl = (uint4 *) (qk[1][half] + r * P + cg * 32);
        dh[0] = make_uint4(hi[0], hi[1], hi[2], hi[3]); dh[1] = make_uint4(hi[4], hi[5], hi[6], hi[7]);
        dl[0] = make_uint4(lo[0], lo[1], lo[2], lo[3]); dl[1] = make_uint4(lo[4], lo[5], lo[6], lo[7]);
    }
    __syncthreads();
    // side by side: warps 0, 1: k.k and q.k; threads 64..: the value heads' decays and beta; warps 4..7: the packet out
    if (tid < 64) {
        const int g = lane >> 2, c = lane & 3, r8 = lane & 7, tl = lane >> 3;
        float acc[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
#pragma unroll
        for (int n = 0; n < S / 16; ++n) {
            const int ao = (8 * (tl & 1) + r8) * P + 32 * n + 16 * (tl >> 1);
            uint32_t ah[4], al[4];
            gt_ldm4(ah, qk[0][1 - warp] + ao);                  // (warp 0: k, warp 1: q)
            gt_ldm4(al, qk[1][1 - warp] + ao);
#pragma unroll
            for (int nn = 0; nn < 2; ++nn) {                    // B: k's tokens 8 nn + (0..7), keys 16 n + (0..15)
                const int bo = (8 * nn + r8) * P + 32 * n + 16 * (tl & 1);
                uint32_t bh[2], bl[2];
                g2_ldm2(bh, qk[0][1] + bo);
                g2_ldm2(bl, qk[1][1] + bo);
                ar_mma(acc[nn], al, bh[0], bh[1]);
                ar_mma(acc[nn], ah, bl[0], bl[1]);
                ar_mma(acc[nn], ah, bh[0], bh[1]);
            }
        }
#pragma unroll
        for (int nn = 0; nn < 2; ++nn)
#pragma unroll
            for (int e = 0; e < 4; ++e) gram[warp][g + 8 * (e >> 1)][8 * nn + 2 * c + (e & 1)] = acc[nn][e];
    } else if (tid < 64 + GM) {
        const int j = tid - 64;
        if (j < G) {
            const int iv = p.grouped ? kh * G + j : kh + j * p.Hk;
            float l = 0.0f;
            for (int t = 0; t < C; ++t) {                       // cumulative, in token order
                if (t < nv) l += k_softplus(p.ba[(size_t) (a0 + t) * p.ba_stride + gdn_alpha_at(p, iv)] + p.dt[iv]) * p.A[iv];
                lam[j][t] = l;
            }
        }
    } else if (tid >= 96 && tid < 96 + C * GM / 2) {            // (2 tokens a thread: 32 threads for 4 heads)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int e = (tid - 96) * 2 + h, j = e / C, t = e % C;
            if (j < G) {
                const int iv = p.grouped ? kh * G + j : kh + j * p.Hk;
                beta[j][t] = t < nv ? k_sigm(p.ba[(size_t) (a0 + t) * p.ba_stride + gdn_beta_at(p, iv)]) : 0.0f;
            }
        }
    } else if (tid >= 128) {                                    // the packet: row R's 16-byte piece c at place c ^ (R & 7) (the scan's banks)
        int4 * out = (int4 *) (p.qk + ((size_t) kh * nch + ch) * kG2Qk);
        for (int i = tid - 128; i < kG2Qk / 16; i += 128) {
            const int R = i / (S / 8), pc = (i % (S / 8)) ^ (R & 7);
            out[i] = *(const int4 *) (qk[0][R / C] + R % C * P + pc * 16);
        }
    }
    __syncthreads();
    // the decayed tables: A_ts = beta_t G_ts k_t.k_s (s < t) for the solve; q.k's goes out as it is, in two f16 parts
    for (int e = tid; e < G * C * C; e += 256) {
        const int j = e / (C * C), t = e / C % C, s = e % C;
        float kk = 0.0f, qd = 0.0f;
        if (s <= t && t < nv) {
            const float gm = k_exp(lam[j][t] - lam[j][s]);
            kk = gram[0][t][s] * (gm * beta[j][t]);
            qd = gram[1][t][s] * gm;
        }
        A[j][t][s] = s < t ? kk : 0.0f;
        const uint16_t h = g2_h(qd);
        *(uint16_t *) (rec[j] + (C + t) * 2 * C + 2 * s) = h;
        *(uint16_t *) (rec[j] + (3 * C + t) * 2 * C + 2 * s) = g2_h(qd - g2_f(h));
    }
    if (tid >= 128 && tid < 128 + C * GM) {
        const int j = (tid - 128) / C, t = (tid - 128) % C;
        if (j < G) {
            float * dec = (float *) (rec[j] + kG2Tb);
            dec[t] = t < nv ? k_exp(lam[j][t]) : 0.0f;
            dec[C + t] = t < nv ? k_exp(lam[j][nv - 1] - lam[j][t]) : 0.0f;
        }
    }
    __syncthreads();
    // T = (I + A)^-1, a thread a (value head, column): a column needs only itself. Out as T diag(beta) in two f16 parts
    {
        const bool sv = tid < C * GM && tid / C < G;
        const int j = tid / C, s = tid % C;
        float cl[C], ab[C];
        if (sv) {
            const float bs = beta[j][s];
#pragma unroll
            for (int t = 0; t < C; ++t) {
                float x = s == t ? 1.0f : 0.0f;
#pragma unroll
                for (int q = 0; q < t; ++q) x = tlm_fma(-A[j][t][q], cl[q], x);     // (cl[q] is 0 above the diagonal)
                cl[t] = t < s ? 0.0f : x;
                const float y = cl[t] * bs;
                const uint16_t h = g2_h(y);
                *(uint16_t *) (rec[j] + t * 2 * C + 2 * s) = h;
                *(uint16_t *) (rec[j] + (2 * C + t) * 2 * C + 2 * s) = g2_h(y - g2_f(h));
                ab[t] = fabsf(y);
            }
        } else {
#pragma unroll
            for (int t = 0; t < C; ++t) ab[t] = 0.0f;
        }
        if (tid < C * GM) {                                     // the rows' sums of |T beta|, for the scan's bound on U: a head's 16 lanes each hold a column
#pragma unroll
            for (int t = 0; t < C; ++t) { const float x = tlm_warp_sum<C>(ab[t]); if (sv && s == 0) rs[j][t] = x; }
        }
    }
    __syncthreads();
    if (tid < G) {                                              // the record's last 16 bytes: the largest row sum, the largest e^L, the largest decay to the end
        const float * dec = (const float *) (rec[tid] + kG2Tb);
        float mx = 0.0f, gx = 0.0f, ex = 0.0f;
#pragma unroll
        for (int t = 0; t < C; ++t) { mx = k_fmax(mx, rs[tid][t]); gx = k_fmax(gx, dec[t]); ex = k_fmax(ex, dec[C + t]); }
        float * tn = (float *) (rec[tid] + kG2Tb + 2 * C * 4);
        tn[0] = mx; tn[1] = gx; tn[2] = ex; tn[3] = 0.0f;
    }
    __syncthreads();
    for (int e = tid; e < G * (kG2Ctl / 16); e += 256) {
        const int j = e / (kG2Ctl / 16), i = e % (kG2Ctl / 16), iv = p.grouped ? kh * G + j : kh + j * p.Hk;
        ((int4 *) (p.ctl + ((size_t) iv * nch + ch) * kG2Ctl))[i] = *(const int4 *) (rec[j] + 16 * i);
    }
    tlm_pdl_trigger();
#endif
}

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
// the power of two that brings a number no larger than `bound` under 2^15, and its inverse (gt_scale without the warp's maximum)
static __device__ __forceinline__ float g2_scale(float bound, float & inv) {
    int e = (int) (__float_as_uint(bound) >> 23) & 255;
    e = e < 40 ? 40 : e > 254 ? 254 : e;
    inv = __uint_as_float((uint32_t) (e - 14) << 23);
    return __uint_as_float((uint32_t) (268 - e) << 23);
}
#if defined(TLM_HAS_BULK)
static __device__ __forceinline__ void g2_bulk(void * d, const void * s, unsigned bytes, uint64_t * bar) {
    const unsigned b = (unsigned) __cvta_generic_to_shared(bar);
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(b), "r"(bytes) : "memory");
    asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" :: "r"((unsigned) __cvta_generic_to_shared(d)), "l"(s), "r"(bytes), "r"(b) : "memory");
}
static __device__ __forceinline__ void g2_wait(uint64_t * bar, unsigned phase) {
    asm volatile("{\n.reg .pred d;\nw_%=:\nmbarrier.try_wait.parity.shared::cta.b64 d, [%0], %1;\n@d bra e_%=;\nbra w_%=;\ne_%=:\n}\n" :: "r"((unsigned) __cvta_generic_to_shared(bar)), "r"(phase) : "memory");
}
#endif
#endif

// Grid (Hv, 128 / RB), RB = 32 or 64 value rows a block (gdn2_rows); 4 RB threads; dynamic shared memory gdn2_smem(RB, ST). ST: stages of the ring (2..4):
// a chunk's packet and record are asked for ST - 1 chunks before they are used. BULK (sm_90+): one thread asks, with two copies; else every thread, 16 bytes at a time.
//
// A warp owns 8 value rows; M (128 keys x 8 values) stays in its registers as the tensor cores' accumulators. Where gdn_tc.cuh took each scale from the warp's
// largest number (5 shuffles between a product and the next, three times a chunk: a quarter of a chunk's time), the scales here come from BOUNDS, known before
// the numbers are: f16 keeps 11 bits whatever the size, so a scale has only to keep the largest number under 2^15, and a bound 2^8 too large costs nothing.
//   |M k| <= sqrt(128) max|M|             (k has length 1)       so  |R| <= max|v| + 11.5 max(e^L) max|M|
//   |U| <= (largest row sum of |T beta|) max|R|                  (the row sums and the largest decays come with the record, from prep)
//   max|M'| <= gC max|M| + 16 max(decay to the end) max|U|       (|k_i| <= 1, 16 tokens); every 2nd chunk (kG2Fresh) max|M| is taken exactly again.
// Measured (made-up numbers, 4,096 tokens): every chunk or every 2nd: o 1.55e-4 from exact, as with the warp's maximum everywhere; every 4th: 2.56e-4;
// every 8th: WRONG (the bound grows about a thousandfold a chunk and runs away), so not more than 2
// v's 19 rows come through the ring too, 16 bytes a thread (read straight from the card's memory they held every warp up: 0.39 ms a layer against 0.25 without).
template <int ST, int RB, bool BULK>
__global__ void TLM_LB1(4 * RB) k_pf_gdn2_scan(const PfGdn2Args p) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    constexpr int S = kGdnS, C = kG2C, NK = S / 16, BT = 4 * RB, VP = RB * 4 + 32, SG = kG2Stage + kG2VRows * VP;
    static_assert(S == 128 && C == 16 && ST >= 2 && ST <= 4 && (RB == 32 || RB == 64), "8 tiles of keys, 1 of tokens; 4 or 8 warps of 8 value rows");
    TLM_DYN_SMEM(uint8_t, sm);
    const int iv = (int) blockIdx.x, tid = (int) threadIdx.x, lane = tlm_lane(), g = lane >> 2, c = lane & 3, r8 = lane & 7, tl = lane >> 3;
    const int jb = (int) blockIdx.y * RB, jw = tid / 32 * 8, G = p.Hv / p.Hk, kh = p.grouped ? iv / G : iv % p.Hk, nch = gdn2_chunks(p.n);
    const uint8_t * const qsrc = p.qk + (size_t) kh * nch * kG2Qk, * const csrc = p.ctl + (size_t) iv * nch * kG2Ctl;
#if defined(TLM_HAS_BULK)
    uint64_t * const bar = (uint64_t *) (sm + (size_t) ST * SG);
    if (BULK) {
        if (tid < ST) asm volatile("mbarrier.init.shared::cta.b64 [%0], 2;" :: "r"((unsigned) __cvta_generic_to_shared(bar + tid)) : "memory");
        __syncthreads();
    }
#endif
    const size_t cb = (size_t) 2 * p.Hk * S + (size_t) iv * S + jb;        // the block's first v channel
    const int tlast = p.t0 + p.n - 1;
    auto issue = [&](int ch) {
        uint8_t * const sg = sm + (size_t) (ch % ST) * SG;
        for (int i = tid; i < kG2VRows * (RB / 4); i += BT) {    // v: rows of tokens t0 + 16 ch - 3 .. + 15
            const int row = i / (RB / 4), pc = i % (RB / 4), a = p.t0 + ch * C - 3 + row;
            uint8_t * const d = sg + kG2Stage + (size_t) row * VP + 16 * pc;
            if (a >= 0) tlm_cp_async16(d, p.raw + (size_t) (a < tlast ? a : tlast) * p.raw_stride + cb + 4 * pc);
            else {
#pragma unroll
                for (int q = 0; q < 4; ++q) ((float *) d)[q] = p.conv_state[(cb + 4 * pc + q) * 3 + 3 + a];
            }
        }
#if defined(TLM_HAS_BULK)
        if (BULK) {
            if (tid == 0) { g2_bulk(sg, qsrc + (size_t) ch * kG2Qk, kG2Qk, bar + ch % ST); g2_bulk(sg + kG2Qk, csrc + (size_t) ch * kG2Ctl, kG2Ctl, bar + ch % ST); }
        } else
#endif
        for (int i = tid; i < kG2Stage / 16; i += BT) tlm_cp_async16(sg + 16 * i, i < kG2Qk / 16 ? qsrc + (size_t) ch * kG2Qk + 16 * i : csrc + (size_t) ch * kG2Ctl + 16 * (i - kG2Qk / 16));
    };
    tlm_pdl_wait();
#pragma unroll
    for (int s = 0; s < ST - 1; ++s) {
        if (s < nch) issue(s);
        tlm_cp_async_commit();
    }
    // the lane's part of M: tile n's keys 16 n + g and + 8, values 2c and 2c + 1 of the warp's 8
    float * const M = p.state + (size_t) iv * S * S + (size_t) (jb + jw + 2 * c) * S + g;
    float m[NK][4];
#pragma unroll
    for (int n = 0; n < NK; ++n)
#pragma unroll
        for (int e = 0; e < 4; ++e) m[n][e] = M[(e & 1) * S + 16 * n + 8 * (e >> 1)];
    const size_t cn = cb + jw + 2 * c;                          // the lane's two v channels
    float cw[2][4];
#pragma unroll
    for (int e = 0; e < 2; ++e)
#pragma unroll
        for (int j = 0; j < 4; ++j) cw[e][j] = p.conv_w[(cn + e) * 4 + j];
    const float qs = k_rsqrt((float) S);
    float bM = 0.0f;
    for (int ch = 0; ch < nch; ++ch) {
        const int c0 = ch * C, nv = p.n - c0 < C ? p.n - c0 : C;
        const uint8_t * const qk = sm + (size_t) (ch % ST) * SG, * const tb = qk + kG2Qk, * const vs = qk + kG2Stage + (jw + 2 * c) * 4;
        const float * const dec = (const float *) (tb + kG2Tb);
        tlm_cp_async_wait<ST - 2>();
        __syncthreads();                                        // (the chunk's 16-byte copies are here, and nobody reads the chunk before any more: its stage is free)
        if (ch + ST - 1 < nch) issue(ch + ST - 1);
        tlm_cp_async_commit();
#if defined(TLM_HAS_BULK)
        if (BULK) g2_wait(bar + ch % ST, (unsigned) (ch / ST) & 1);
#endif
        // v through the convolution
        float v[4], vmax = 0.0f;
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const bool live = 8 * h + g < nv;
            float2 x[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) x[i] = *(const float2 *) (vs + (size_t) (8 * h + g + i) * VP);
            v[2 * h] = live ? g2_conv(x[0].x, x[1].x, x[2].x, x[3].x, cw[0]) : 0.0f;
            v[2 * h + 1] = live ? g2_conv(x[0].y, x[1].y, x[2].y, x[3].y, cw[1]) : 0.0f;
            vmax = k_fmax(vmax, k_fmax(fabsf(v[2 * h]), fabsf(v[2 * h + 1])));
        }
        vmax = tlm_warp_max(vmax);
        const float gam[2] = {dec[g], dec[8 + g]}, gend[2] = {dec[C + g], dec[C + 8 + g]}, gC = dec[nv - 1];       // (0 past the last token)
        const float tn = dec[2 * C], gmx = dec[2 * C + 1], gex = dec[2 * C + 2];
        // M0 k and M0 q: tokens x values
        float im, ir, iu;
        if (ch % kG2Fresh == 0) {                               // max|M| exactly
            float t[4];
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                t[e] = 0.0f;
#pragma unroll
                for (int n = 0; n < NK; ++n) t[e] = k_fmax(t[e], fabsf(m[n][e]));
            }
            bM = tlm_warp_max(k_fmax(k_fmax(t[0], t[1]), k_fmax(t[2], t[3])));
        }
        const float sm_ = g2_scale(bM, im);
        float a[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};      // [q, k]
#pragma unroll
        for (int n = 0; n < NK; ++n) {
            uint32_t hi[2], lo[2];
            gt_pack(m[n], sm_, hi, lo, false);
#pragma unroll
            for (int w = 0; w < 2; ++w) {
                uint32_t x[4];
                gt_ldm4(x, qk + (w * C + 8 * (tl & 1) + r8) * (2 * S) + ((2 * n + (tl >> 1)) ^ r8) * 16);
                ar_mma(a[w], x, hi[0], hi[1]);
            }
        }
        // R = v - gam M0 k, then U = T R, in two parts
        const float bR = vmax + 11.5f * gmx * bM, bU = 1.01f * tn * bR;
        const float sr = g2_scale(bR, ir), su = g2_scale(bU, iu);
        float r[4], u[4] = {0.0f, 0.0f, 0.0f, 0.0f}, o[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        uint32_t bh[2], bl[2];
#pragma unroll
        for (int e = 0; e < 4; ++e) r[e] = 8 * (e >> 1) + g < nv ? v[e] - gam[e >> 1] * (a[1][e] * im) : 0.0f;
        gt_pack(r, sr, bh, bl, true);
        auto tri = [&](float (&y)[4], int w) {                  // y += table w (T, q.k) x the operand in bh, bl
            const uint8_t * at = tb + (w * C + 8 * (tl & 1) + r8) * (2 * C) + 16 * (tl >> 1);
            uint32_t x[4];
            gt_ldm4(x, at + 2 * C * 2 * C);
            ar_mma(y, x, bh[0], bh[1]);
            gt_ldm4(x, at);
            ar_mma(y, x, bl[0], bl[1]);
            ar_mma(y, x, bh[0], bh[1]);
        };
        tri(u, 0);
#pragma unroll
        for (int e = 0; e < 4; ++e) u[e] *= ir;
        gt_pack(u, su, bh, bl, true);
        tri(o, 1);
        // the next M = gC M + sum over tokens of k (gend u)
#pragma unroll
        for (int e = 0; e < 4; ++e) u[e] *= gend[e >> 1];
        gt_pack(u, su, bh, bl, false);
#pragma unroll
        for (int n = 0; n < NK; ++n) {
            float z[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            uint32_t x[4];                                      // turned over: keys 0-7 and 8-15 of tokens 0.., then of 8..
            gt_ldm4t(x, qk + (C + 8 * (tl >> 1) + r8) * (2 * S) + ((2 * n + (tl & 1)) ^ r8) * 16);
            ar_mma(z, x, bh[0], bh[1]);
#pragma unroll
            for (int e = 0; e < 4; ++e) m[n][e] = tlm_fma(z[e], iu, gC * m[n][e]);
        }
        bM = gC * bM + 16.1f * gex * bU;
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int tk = 8 * h + g;
            if (tk >= nv) continue;
            float * y = p.o + (size_t) (p.t0 + c0 + tk) * p.o_stride + (size_t) iv * S + jb + jw + 2 * c;
            *(float2 *) y = make_float2(tlm_fma(o[2 * h], iu, gam[h] * (a[0][2 * h] * im)) * qs, tlm_fma(o[2 * h + 1], iu, gam[h] * (a[0][2 * h + 1] * im)) * qs);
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

// The gated norm: oq = 8-bit rms_norm(o) * w * sigmoid(z) (or silu(z)) per (token, value head): k_pf_gdn_norm's numbers, bit for bit (its
// sum of squares is the four warps' butterflies, then (s0 + s2) + (s1 + s3)). A warp a (token, head), a lane 4 of its 128 numbers (jn = 32 w + lane),
// no shared memory. Grid ceil(N Hv / 8); 256 threads. Any card with 32-lane warps.
__global__ void __launch_bounds__(256) k_pf_gdn2_norm(const float * o, int64_t o_stride, const float * z, int64_t z_stride, const float * norm_w,
                                                      A8g * oq, int64_t oq_stride, int sig_gate, float eps, int Hv, int N) {
    constexpr int S = kGdnS;
    tlm_pdl_wait();
    const int64_t i = (int64_t) blockIdx.x * 8 + (int) threadIdx.x / TLM_WS;
    const int lane = tlm_lane();
    if (i < (int64_t) N * Hv) {
        const int c = (int) (i / Hv), iv = (int) (i % Hv);
        const float * const yr = o + (size_t) c * o_stride + (size_t) iv * S + lane, * const zr = z + (size_t) c * z_stride + (size_t) iv * S + lane;
        float y[4], s[4];
#pragma unroll
        for (int w = 0; w < 4; ++w) { y[w] = yr[32 * w]; s[w] = tlm_warp_sum(y[w] * y[w]); }
        const float ss = (s[0] + s[2]) + (s[1] + s[3]);
        const float rs = k_rsqrt(ss / (float) S + eps);
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            const float zz = zr[32 * w];
            const float val = y[w] * rs * norm_w[32 * w + lane] * (sig_gate ? k_sigm(zz) : k_silu(zz));
            a8_put(oq + (size_t) c * oq_stride + (size_t) iv * (S / 32) + w, val);
        }
    }
    tlm_pdl_trigger();
}

} // namespace tlm
