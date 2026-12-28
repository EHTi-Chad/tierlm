// qwen4exp family: the stream mixer (hyper-connections read) as ONE launch, the second try (TIERLM_Q4X_HC_READ=1).
//
//     r[k]  = 1 / sqrt(mean(X[k]^2) + eps)                          every copy k < HC of a token
//     z     = silu(s * down . (X w r)),  inj[k] = 2 sigmoid(s * inject[k] . (X w r))
//     h[e]  = s * sum_k sigmoid(up[k E + e] . z) * (X w r)[k E + e]   and h's 8-bit blocks
//
// Built after how Basalt's fused read is organised (rebuild/plan/BASALT_METHODS.md 1a); ours is written for the GGUF's
// Q8_0 rows (32 int8 codes and an f16 scale, 34 bytes) and for the engine's buffers. What it does that the first fused
// mixer (k_hc_fused, slower than three launches on the 5090) does not:
//   - One hand-over, not two. A down item takes 32 rows of the down matrix over HALF a copy and forms that half copy's
//     input itself, so it waits for nothing. The norm isn't needed for that: the dots are taken of X w, each copy's r
//     (it needs both halves' sums of squares) is multiplied in when the up items add the dots.
//   - Weights before the wait. A block claims its first item and starts copying that item's weights into shared memory
//     before the dependent-launch wait, up items too (weights are constant): they land while the kernel before ends.
//   - The products run on the int8 tensor cores for all columns at once (m16n8k32: 16 rows x 8 tokens x one block), out
//     of shared memory; nothing reads a 34-byte block from global memory with 2-byte loads.
//   - Counters 256 bytes apart, so blocks polling one don't queue behind the atomics on another; the block count is the
//     item count (at most one an SM); an up item leaves without another claim once everything is claimed.
//
// Items, claimed in this order: R / 32 x 2 HC down items, 2 HC inject items (if the mixer injects), E / 32 up items
// (32 positions, every copy). A block waits only for items claimed before the one it holds, so the read ends however
// few of its blocks are resident; every wait is bounded anyway: past the bound it sets *gave_up (host memory the engine
// checks after its sync: the step then fails with a message) and goes on.
//
// A token's numbers don't depend on the window: each (row, column) sum's operations are fixed by the row alone, and the
// three builds (NC = 1, 8, 16 columns) run the same operations a column. They are not the three launches' bits (the
// 8-bit rounding is of X w, not of X w r; another summation order): checked against a double reference (hcread_emu.cpp).
#pragma once
#include "../../kernels/wtc.cuh"
#include "../../kernels/hc.cuh"

namespace tlm {
namespace q4x {

struct HcReadArgs {
    const float * X; int64_t X_stride;          // [HC][E] a token
    const float * w;                            // [HC * E] the norm's gain
    const uint8_t * down;                       // Q8_0 [R rows][HC * E]
    const uint8_t * inject;                     // Q8_0 [HC rows][HC * E], or null
    const uint8_t * up;                         // Q8_0 [HC * E rows][R], rows back to back
    float * part;                               // scratch [NC][2 HC][R + 8]: the down (and, from R on, inject) dots
    float * ssq;                                // scratch [NC][2 HC]: the half copies' sums of squares
    float * h; int64_t h_stride;                // [E] a token
    A8g * hq; int64_t hq_stride;                // [E / 32] a token
    float * injf; int injf_stride;              // [HC] a token (when inject)
    float s, up_scale, eps;
    const int * n_dev;
    unsigned * ctr;                             // [3 x kHcrApart]: claimed, down items done, blocks out (0 before and after)
    int * gave_up;                              // set to 1 by a wait past its bound
};
constexpr int kHcrApart = 64;                   // counters this many words apart (256 bytes)
#if !defined(TLM_HIP)                           // (NVIDIA's tile product and memory-order instructions)
#if defined(TLM_EMU_MT)
constexpr long long kHcrSpins = 1LL << 28;      // (the emulator's blocks share a few cores: a poll gives its core away)
#else
constexpr long long kHcrSpins = 1LL << 20;      // polls before a wait gives up: under a second (Windows resets a card stuck for 2)
#endif

constexpr int hcr_odd16(int b) { return ((b / 16) & 1) ? b : b + 16; }     // an odd number of 16-byte units: rows on different banks
constexpr int hcr_up16(int b) { return (b + 15) & ~15; }

template <int E, int R, int NC>
struct Hcr {
    static constexpr int HC = 4, HS = 2 * HC, W = E, R4 = R / 4;            // (R4: z's rows, four a thread)
    static constexpr int CW = E / 2, CB = CW / 32;                          // values, blocks of half a copy
    static constexpr int DR = 32, DG = R / DR;                              // rows a down item, row groups
    static constexpr int64_t DROW = (int64_t) HC * E / 32 * 34;             // a down row in the file
    static constexpr int DB = CB * 34, DST = hcr_odd16(DB);                 // half a copy's bytes of a row; its stride staged
    static constexpr int UB = R / 32, UROW = UB * 34, UC = 32 * UROW;       // an up row; 32 of them (one copy's of an up item)
    static constexpr int PS = R + 8;                                        // a half copy's dots
    static constexpr int NU = E / 32;                                       // up items
    static constexpr int B0 = 128;                                          // staged weights (after the barrier and flags)
    // a down item's shared memory: the rows, the columns' 8-bit halves (codes, scales), the warps' sums, sums of squares
    static constexpr int XS = CW + 16, DSS = CB + 1;
    static constexpr int XQ = B0 + DR * DST, XD = XQ + NC * XS, RD = XD + hcr_up16(NC * DSS * 4), SW = RD + 4 * DR * NC * 4, DEND = SW + NC * 8 * 4;
    // an up item's: the rows, X w of its positions, z (codes, scales), r, the gated values
    static constexpr int ZS = R + 16, ZSS = UB + 1;
    static constexpr int XP = B0 + HC * UC, ZQ = XP + NC * HC * 32 * 4, ZD = ZQ + NC * ZS, RC = ZD + hcr_up16(NC * ZSS * 4), GV = RC + NC * HC * 4,
                         UEND = GV + NC * HC * 32 * 4;
    static constexpr int SMEM = DEND > UEND ? DEND : UEND;
    static_assert(E % 1024 == 0 && R % 32 == 0 && DB % 16 == 0 && UC % 16 == 0 && R + HC <= PS && PS % 4 == 0, "the mixer read's shape");
    static_assert(SMEM <= 96 * 1024, "one block's shared memory on an RTX 50 card");
    static int items(bool inject) { return DG * HS + (inject ? HS : 0) + NU; }
};

#if defined(TLM_HOST_EMU)
struct hcr_f4 { float x, y, z, w; };
static inline hcr_f4 hcr_ldcg4(const float * p) { return *(const hcr_f4 *) p; }
static inline float hcr_ldcg(const float * p) { return *p; }
static inline unsigned hcr_acq(const unsigned * p) {
#if defined(TLM_EMU_MT)
    std::this_thread::yield();
    return __atomic_load_n(p, __ATOMIC_ACQUIRE);
#else
    return *(const volatile unsigned *) p;
#endif
}
static inline void hcr_add_rel(unsigned * p) { atomicAdd(p, 1u); }
#else
typedef float4 hcr_f4;
// loads past L1: written by other blocks of this launch. "volatile" and "memory": without them the compiler takes the result to depend on the
// address alone and may move the load up past the wait for those blocks (it did in the RTX 30 build: nonsense text on Chad's 3070, Dec 24)
static __device__ __forceinline__ hcr_f4 hcr_ldcg4(const float * p) {
    hcr_f4 v;
    asm volatile("ld.global.cg.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(p) : "memory");
    return v;
}
static __device__ __forceinline__ float hcr_ldcg(const float * p) {
    float v;
    asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(v) : "l"(p) : "memory");
    return v;
}
static __device__ __forceinline__ unsigned hcr_acq(const unsigned * p) {
    unsigned v;
    asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}
static __device__ __forceinline__ void hcr_add_rel(unsigned * p) {
    asm volatile("red.release.gpu.global.add.u32 [%0], 1;" :: "l"(p) : "memory");
}
#endif

// thread 0 of the block waits until *c reaches target
static __device__ __forceinline__ void hcr_wait(const unsigned * c, unsigned target, int * gave_up) {
    long long spins = 0;
    while (hcr_acq(c) < target)
        if (++spins > kHcrSpins) { *(volatile int *) gave_up = 1; break; }
}

// 8 lanes hold 32 numbers, 4 each: the block's scale and this lane's four codes (nearest, ties to even)
static __device__ __forceinline__ uint32_t hcr_q8(const float (&v)[4], float & d) {
    float a = k_fmax(k_fmax(fabsf(v[0]), fabsf(v[1])), k_fmax(fabsf(v[2]), fabsf(v[3])));
    a = k_fmax(a, tlm_shfl_xor(a, 1));
    a = k_fmax(a, tlm_shfl_xor(a, 2));
    a = k_fmax(a, tlm_shfl_xor(a, 4));
    d = a * (1.0f / 127.0f);
    const float inv = a > 1e-30f ? 127.0f * (1.0f / a) : 0.0f;            // (one reciprocal a block, no division)
    uint32_t q = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) q |= ((uint32_t) (int) rintf(v[i] * inv) & 0xffu) << (8 * i);
    return q;
}
// 4 bytes of a staged Q8_0 block: aligned to 4 in the odd blocks of rows on 4-byte boundaries, else to 2
template <bool A4>
static __device__ __forceinline__ uint32_t hcr_ld(const uint8_t * p) {
    if constexpr (A4) return *(const uint32_t *) p;
    else return ld32a2(p);
}

// The staged copies: 16 bytes a thread (cp.async). The copy engine's one-thread bulk copy (sm_90+) is a call into the
// driver's code, and a graph holding such a kernel made the driver set aside 3,086 MB on an RTX 5090 (Dec 22) as call
// stack for every thread the card can hold. -DTLM_HCR_BULK_COPY builds it again, to time.
#if defined(TLM_HAS_BULK) && defined(TLM_HCR_BULK_COPY)
#define TLM_HCR_BULK 1
#endif

// `bytes` from global src to staged dst, on the item's barrier (TLM_HCR_BULK: thread 0, the copy engine; else 16 bytes a thread)
static __device__ __forceinline__ void hcr_copy(uint8_t * dst, const uint8_t * src, int bytes, uint64_t * bar) {
#if defined(TLM_HCR_BULK)
    if (threadIdx.x == 0) tlm_bulk_g2s(dst, src, (unsigned) bytes, bar);
#else
    (void) bar;
    for (int i = (int) threadIdx.x; i < bytes / 16; i += (int) blockDim.x) tlm_cp_async16(dst + 16 * i, src + 16 * i);
#endif
}
static __device__ __forceinline__ void hcr_landed(uint64_t * bar, unsigned phase, int * gave_up) {
#if defined(TLM_HCR_BULK)
    for (long long spins = 0; !tlm_mbar_try_wait(bar, phase);)
        if (++spins > kHcrSpins) { *(volatile int *) gave_up = 1; break; }
#else
    (void) bar; (void) phase; (void) gave_up;
    tlm_cp_async_wait<0>();
    __syncthreads();
#endif
}
template <class G>
static __device__ __forceinline__ void hcr_issue(const HcReadArgs & p, int item, int nd, uint8_t * sm, bool first) {
    uint64_t * bar = (uint64_t *) sm;
    const int rows = item < G::DG * G::HS ? G::DR : G::HC;
#if defined(TLM_HCR_BULK)
    if (threadIdx.x == 0) {
        if (!first) asm volatile("fence.proxy.async;" ::: "memory");    // (the stage's last readers before the engine writes it)
        tlm_mbar_expect_tx(bar, item < nd ? (unsigned) (rows * G::DB) : (unsigned) (G::HC * G::UC));
    }
#else
    (void) first;
#endif
    if (item < nd) {
        const int hs = item % G::HS;
        const uint8_t * src = (item < G::DG * G::HS ? p.down + (int64_t) (item / G::HS) * G::DR * G::DROW : p.inject) + hs * G::DB;
        for (int r = 0; r < rows; ++r) hcr_copy(sm + G::B0 + r * G::DST, src + r * G::DROW, G::DB, bar);
    } else {
        const int u = item - nd;
#pragma unroll
        for (int k = 0; k < G::HC; ++k) hcr_copy(sm + G::B0 + k * G::UC, p.up + ((int64_t) k * G::NU + u) * G::UC, G::UC, bar);
    }
    tlm_cp_async_commit();
}

// ---- a down (or inject) item: `rows` rows over half copy hs ----
template <class G, int NC>
static __device__ __forceinline__ void hcr_down(const HcReadArgs & p, int item, int n, uint8_t * sm, unsigned phase, const hcr_f4 (&gain)[(G::CW / 4 + 255) / 256]) {
    constexpr int NV = (G::CW / 4 + 255) / 256, NT = NC > 8 ? 2 : 1;
    const int tid = (int) threadIdx.x, lane = tlm_lane(), wid = tid / TLM_WS;
    const int hs = item % G::HS, row0 = item / G::HS * G::DR, rows = item < G::DG * G::HS ? G::DR : G::HC;
    const bool ss = item < G::HS;
    uint32_t * xq = (uint32_t *) (sm + G::XQ);
    float * xd = (float *) (sm + G::XD), * red = (float *) (sm + G::RD), * sw = (float *) (sm + G::SW);
    // the half copy of every token, four numbers a thread: all loads out before any is used
    hcr_f4 v[NC][NV];
#pragma unroll
    for (int c = 0; c < NC; ++c)
#pragma unroll
        for (int j = 0; j < NV; ++j) {
            const int i = tid + 256 * j;
            v[c][j].x = v[c][j].y = v[c][j].z = v[c][j].w = 0.0f;
            if (c < n && i < G::CW / 4) v[c][j] = *(const hcr_f4 *) (p.X + (size_t) c * p.X_stride + (size_t) hs * G::CW + 4 * i);
        }
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        if (c >= n) continue;
        float sq = 0.0f;
#pragma unroll
        for (int j = 0; j < NV; ++j) {
            const int i = tid + 256 * j;
            if (i >= G::CW / 4) continue;                               // (whole warps: CW / 4 is a multiple of 32)
            const hcr_f4 a = v[c][j], g = gain[j];
            sq = tlm_fma(a.x, a.x, sq); sq = tlm_fma(a.y, a.y, sq); sq = tlm_fma(a.z, a.z, sq); sq = tlm_fma(a.w, a.w, sq);
            const float x[4] = {a.x * g.x, a.y * g.y, a.z * g.z, a.w * g.w};
            float d;
            xq[(c * G::XS) / 4 + i] = hcr_q8(x, d);
            if ((lane & 7) == 0) xd[c * G::DSS + i / 8] = d;
        }
        if (ss) {
            sq = tlm_warp_sum(sq);
            if (lane == 0) sw[c * 8 + wid] = sq;
        }
    }
    __syncthreads();
    if (ss && tid < n) {
        float t = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) t += sw[tid * 8 + w];
        p.ssq[tid * G::HS + hs] = t;
    }
    hcr_landed((uint64_t *) sm, phase, p.gave_up);
    // warp: rows 16 mt .., a quarter of the half copy's blocks in order
    const int mt = wid >> 2, qt = wid & 3, g = lane >> 2, c4 = lane & 3;
    if (16 * mt < rows) {
        const uint8_t * w0 = sm + G::B0 + (16 * mt + g) * G::DST;
        float acc[NT][4];
#pragma unroll
        for (int t = 0; t < NT; ++t) acc[t][0] = acc[t][1] = acc[t][2] = acc[t][3] = 0.0f;
#pragma unroll
        for (int i = 0; i < G::CB / 4; ++i) {
            const int b = qt * (G::CB / 4) + i;
            const uint8_t * r0 = w0 + 34 * b, * r1 = r0 + 8 * G::DST;
            uint32_t a[4];
            if ((G::CB / 4) % 2 == 0 && (i & 1)) {
                a[0] = hcr_ld<true>(r0 + 2 + 4 * c4); a[1] = hcr_ld<true>(r1 + 2 + 4 * c4); a[2] = hcr_ld<true>(r0 + 18 + 4 * c4); a[3] = hcr_ld<true>(r1 + 18 + 4 * c4);
            } else {
                a[0] = hcr_ld<false>(r0 + 2 + 4 * c4); a[1] = hcr_ld<false>(r1 + 2 + 4 * c4); a[2] = hcr_ld<false>(r0 + 18 + 4 * c4); a[3] = hcr_ld<false>(r1 + 18 + 4 * c4);
            }
            const float dw0 = h2f_d(ld16(r0)), dw1 = h2f_d(ld16(r1));
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                const int col = NC == 1 ? 0 : 8 * t + g, c0 = NC == 1 ? 0 : 8 * t + 2 * c4, c1 = NC == 1 ? 0 : c0 + 1;
                const uint32_t bb[2] = {xq[(col * G::XS) / 4 + 8 * b + c4], xq[(col * G::XS) / 4 + 8 * b + 4 + c4]};
                const float d0 = xd[c0 * G::DSS + b], d1 = xd[c1 * G::DSS + b];
                int d[4];
                tc2_mma0(d, a, bb);
                acc[t][0] = tlm_fma(dw0 * d0, (float) d[0], acc[t][0]);
                acc[t][1] = tlm_fma(dw0 * d1, (float) d[1], acc[t][1]);
                acc[t][2] = tlm_fma(dw1 * d0, (float) d[2], acc[t][2]);
                acc[t][3] = tlm_fma(dw1 * d1, (float) d[3], acc[t][3]);
            }
        }
        float * rw = red + qt * G::DR * NC;
#pragma unroll
        for (int t = 0; t < NT; ++t)
#pragma unroll
            for (int o = 0; o < 4; ++o) {
                const int col = 8 * t + 2 * c4 + (o & 1), row = 16 * mt + g + 8 * (o >> 1);
                if (col < NC) rw[row * NC + col] = acc[t][o];
            }
    }
    __syncthreads();
    for (int i = tid; i < rows * NC; i += 256) {                        // the quarters in order
        const int row = i / NC, col = i % NC;
        if (col < n)
            p.part[((size_t) col * G::HS + hs) * G::PS + row0 + row] =
                ((red[i] + red[G::DR * NC + i]) + red[2 * G::DR * NC + i]) + red[3 * G::DR * NC + i];
    }
}

// ---- an up item: positions [32 u, 32 u + 32) of h. Returns (thread 0) whether everything was already claimed ----
template <class G, int NC>
static __device__ __forceinline__ void hcr_up(const HcReadArgs & p, int u, int n, int nd, int total, uint8_t * sm, unsigned phase, float gain, int * fin, unsigned & out) {
    constexpr int HC = G::HC, NT = NC > 8 ? 2 : 1, ZQT = G::ZS / 4, NZ = (NC * G::R4 + 255) / 256;
    const int tid = (int) threadIdx.x, lane = tlm_lane(), wid = tid / TLM_WS;
    float * xp = (float *) (sm + G::XP), * zd = (float *) (sm + G::ZD), * rc = (float *) (sm + G::RC), * gv = (float *) (sm + G::GV);
    uint32_t * zq = (uint32_t *) (sm + G::ZQ);
    for (int i = tid; i < n * HC * 32; i += 256) {                      // X w of these positions (a thread keeps its (copy, position))
        const int c = i / (HC * 32), k = i / 32 % HC;
        xp[i] = p.X[(size_t) c * p.X_stride + (size_t) k * G::W + 32 * u + lane] * gain;
    }
    if (tid == 0) {
        hcr_wait(p.ctr + kHcrApart, (unsigned) nd, p.gave_up);
        // everything claimed: this block needs no further claim, and says so now, beside the work below
        *fin = hcr_acq(p.ctr) >= (unsigned) total;
        if (*fin) out = atomicAdd(p.ctr + 2 * kHcrApart, 1u);
    }
    __syncthreads();
    // the dots of z's rows, four a thread, over every half copy
    hcr_f4 q[NZ][G::HS];
#pragma unroll
    for (int j = 0; j < NZ; ++j) {
        const int i = tid + 256 * j;
#pragma unroll
        for (int hs = 0; hs < G::HS; ++hs) q[j][hs].x = q[j][hs].y = q[j][hs].z = q[j][hs].w = 0.0f;
        if (i < n * G::R4) {
#pragma unroll
            for (int hs = 0; hs < G::HS; ++hs) q[j][hs] = hcr_ldcg4(p.part + ((size_t) (i / G::R4) * G::HS + hs) * G::PS + 4 * (i % G::R4));
        }
    }
    if (tid < n * HC) {
        const float * s2 = p.ssq + (size_t) (tid / HC) * G::HS + 2 * (tid % HC);
        rc[tid] = k_rsqrt((hcr_ldcg(s2) + hcr_ldcg(s2 + 1)) / (float) G::W + p.eps);
    }
    __syncthreads();
#pragma unroll
    for (int j = 0; j < NZ; ++j) {
        if (256 * j >= n * G::R4) break;
        const int i = tid + 256 * j;
        const bool on = i < n * G::R4;                                  // (the same for the 8 lanes of a block)
        const int c = on ? i / G::R4 : 0;
        float z[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int k = 0; k < HC; ++k) {
            const float r = rc[c * HC + k];
            const hcr_f4 a = q[j][2 * k], b = q[j][2 * k + 1];
            if (on) {
                z[0] = tlm_fma(a.x + b.x, r, z[0]); z[1] = tlm_fma(a.y + b.y, r, z[1]);
                z[2] = tlm_fma(a.z + b.z, r, z[2]); z[3] = tlm_fma(a.w + b.w, r, z[3]);
            }
        }
#pragma unroll
        for (int l = 0; l < 4; ++l) { const float y = z[l] * p.s; z[l] = y * k_sigm(y); }
        float d;
        const uint32_t code = hcr_q8(z, d);
        if (on) {
            zq[c * ZQT + i % G::R4] = code;
            if ((lane & 7) == 0) zd[c * G::ZSS + i % G::R4 / 8] = d;
        }
    }
    if (u == 0 && p.inject && tid < n * HC) {
        const int c = tid / HC, k2 = tid % HC;
        float z = 0.0f;
#pragma unroll
        for (int k = 0; k < HC; ++k) {
            const float * a = p.part + ((size_t) c * G::HS + 2 * k) * G::PS + (G::PS - 8) + k2;
            z = tlm_fma(hcr_ldcg(a) + hcr_ldcg(a + G::PS), rc[c * HC + k], z);
        }
        p.injf[(size_t) c * p.injf_stride + k2] = 2.0f * k_sigm(z * p.s);
    }
    hcr_landed((uint64_t *) sm, phase, p.gave_up);
    __syncthreads();                                                    // (z)
    // warp: 16 rows of one copy, the whole K, blocks in order
    const int g = lane >> 2, c4 = lane & 3, k = wid >> 1, e16 = 16 * (wid & 1);
    if (k < HC) {
        const uint8_t * w0 = sm + G::B0 + k * G::UC + (e16 + g) * G::UROW;
        float acc[NT][4];
#pragma unroll
        for (int t = 0; t < NT; ++t) acc[t][0] = acc[t][1] = acc[t][2] = acc[t][3] = 0.0f;
#pragma unroll
        for (int b = 0; b < G::UB; ++b) {
            const uint8_t * r0 = w0 + 34 * b, * r1 = r0 + 8 * G::UROW;
            uint32_t a[4];
            if (G::UROW % 4 == 0 && (b & 1)) {
                a[0] = hcr_ld<true>(r0 + 2 + 4 * c4); a[1] = hcr_ld<true>(r1 + 2 + 4 * c4); a[2] = hcr_ld<true>(r0 + 18 + 4 * c4); a[3] = hcr_ld<true>(r1 + 18 + 4 * c4);
            } else {
                a[0] = hcr_ld<false>(r0 + 2 + 4 * c4); a[1] = hcr_ld<false>(r1 + 2 + 4 * c4); a[2] = hcr_ld<false>(r0 + 18 + 4 * c4); a[3] = hcr_ld<false>(r1 + 18 + 4 * c4);
            }
            const float dw0 = h2f_d(ld16(r0)), dw1 = h2f_d(ld16(r1));
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                const int col = NC == 1 ? 0 : 8 * t + g, c0 = NC == 1 ? 0 : 8 * t + 2 * c4, c1 = NC == 1 ? 0 : c0 + 1;
                const uint32_t bb[2] = {zq[col * ZQT + 8 * b + c4], zq[col * ZQT + 8 * b + 4 + c4]};
                const float d0 = zd[c0 * G::ZSS + b], d1 = zd[c1 * G::ZSS + b];
                int d[4];
                tc2_mma0(d, a, bb);
                acc[t][0] = tlm_fma(dw0 * d0, (float) d[0], acc[t][0]);
                acc[t][1] = tlm_fma(dw0 * d1, (float) d[1], acc[t][1]);
                acc[t][2] = tlm_fma(dw1 * d0, (float) d[2], acc[t][2]);
                acc[t][3] = tlm_fma(dw1 * d1, (float) d[3], acc[t][3]);
            }
        }
#pragma unroll
        for (int t = 0; t < NT; ++t)
#pragma unroll
            for (int o = 0; o < 4; ++o) {
                const int col = 8 * t + 2 * c4 + (o & 1), el = e16 + g + 8 * (o >> 1);
                if (col < n) {
                    const int at = (col * HC + k) * 32 + el;
                    gv[at] = k_sigm(acc[t][o] * p.up_scale) * (xp[at] * rc[col * HC + k]);
                }
            }
    }
    __syncthreads();
    for (int c = wid; c < n; c += 8) {                                  // a warp a token: its 32 positions, one 8-bit block
        const float * a = gv + c * HC * 32 + lane;
        const float v = ((a[0] + a[32]) + (a[64] + a[96])) * p.s;
        p.h[(size_t) c * p.h_stride + 32 * u + lane] = v;
        a8_put(p.hq + (size_t) c * p.hq_stride + u, v);
    }
}

// 256 threads; grid hcr_blocks; dynamic shared memory hcr_smem (past 48 KB: the launch opts in). NC: the columns the build
// takes (1, 8 or 16; the window's n <= NC).
template <int E, int R, int NC>
__global__ void TLM_LB1(256) k_hc_read(const HcReadArgs p) {
#if defined(TLM_HOST_EMU) || (defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800)
    using G = Hcr<E, R, NC>;
    constexpr int NV = (G::CW / 4 + 255) / 256;
    TLM_DYN_SMEM(uint8_t, sm);
    int * s_item = (int *) (sm + 16), * s_fin = (int *) (sm + 20);
    const int tid = (int) threadIdx.x;
    const int nd = G::DG * G::HS + (p.inject ? G::HS : 0), total = nd + G::NU;
    unsigned out = 0;                                                   // (thread 0) the blocks out before this one
    if (tid == 0) {
#if defined(TLM_HCR_BULK)
        tlm_mbar_init((uint64_t *) sm, 1);
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
#endif
        *s_item = (int) atomicAdd(p.ctr, 1u);
        *s_fin = 0;
    }
    __syncthreads();
    int item = *s_item;
    hcr_f4 gain[NV];
#pragma unroll
    for (int j = 0; j < NV; ++j) gain[j].x = gain[j].y = gain[j].z = gain[j].w = 0.0f;
    float gain_u = 0.0f;
    unsigned phase = 0;
    bool first = true;
    int n = 0;
    for (;;) {
        if (item < total) {                                             // the item's weights and gains (constant)
            hcr_issue<G>(p, item, nd, sm, first);
            if (item < nd) {
#pragma unroll
                for (int j = 0; j < NV; ++j)
                    if (tid + 256 * j < G::CW / 4) gain[j] = *(const hcr_f4 *) (p.w + (size_t) (item % G::HS) * G::CW + 4 * (tid + 256 * j));
            } else
                gain_u = p.w[(size_t) (tid / 32 % G::HC) * E + 32 * (item - nd) + tid % 32];
        }
        if (first) {
            tlm_pdl_wait();
            tlm_pdl_trigger();                                          // (after the wait: whoever follows starts once the kernel before is done)
            n = win_n(p.n_dev);
            if (n > NC) n = NC;
            first = false;
        }
        if (item >= total) {
            if (tid == 0) out = atomicAdd(p.ctr + 2 * kHcrApart, 1u);
            break;
        }
        if (item < nd) {
            hcr_down<G, NC>(p, item, n, sm, phase, gain);
            __syncthreads();
            if (tid == 0) hcr_add_rel(p.ctr + kHcrApart);
        } else {
            hcr_up<G, NC>(p, item - nd, n, nd, total, sm, phase, gain_u, s_fin, out);
            if (*s_fin) break;
        }
        phase ^= 1u;
        __syncthreads();
        if (tid == 0) *s_item = (int) atomicAdd(p.ctr, 1u);
        __syncthreads();
        item = *s_item;
    }
    if (tid == 0 && out == gridDim.x - 1) {                             // the last block out: the counters back to 0
        volatile unsigned * c = p.ctr;
        c[0] = 0u; c[kHcrApart] = 0u; c[2 * kHcrApart] = 0u;
        __threadfence();
    }
#endif
}

static inline int hcr_nc(int W) { return W <= 1 ? 1 : W <= 8 ? 8 : 16; }
template <int E, int R> static inline size_t hcr_smem(int nc) { return nc == 1 ? Hcr<E, R, 1>::SMEM : nc == 8 ? Hcr<E, R, 8>::SMEM : Hcr<E, R, 16>::SMEM; }
static inline int hcr_blocks(int items, int sms) { return items < sms ? items : sms > 0 ? sms : 1; }
#endif // !TLM_HIP

} // namespace q4x
} // namespace tlm
