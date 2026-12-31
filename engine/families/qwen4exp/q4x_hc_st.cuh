// qwen4exp family: the stream mixer in TWO launches on int8 tiles, for every card that has them: AMD's RX 7000 and 9000 first of all (TIERLM_Q4X_HC_ST=1).
//
// q4x_hcread.cuh does it in one launch, whose later blocks wait for its earlier ones. That rests on NVIDIA's memory-order instructions, and no AMD card has been seen
// to run such a wait inside a launch. Here nothing waits for another block: the down half is a launch, the up half the next one.
//
//   k_hc_dn_st   a block takes 32 rows of the down matrix (or the inject rows) over half a copy, for every token of the window. It forms X w itself, in 8 bits, so the
//                norm needs no launch of its own; the half copies' sums of squares go out beside the dots.
//   k_hc_up_st   a block takes 32 positions of h, every copy, every token: z from the dots, the up product, the gate, h and its 8-bit blocks.
//
// The operations and their order are k_hc_read's, so the numbers are too, to the bit. The weights are asked for before the wait for the launch in front, and stay in
// registers until this launch's own inputs are there. 58 KB of shared memory at most (AMD: 64).
#pragma once
#include "q4x_hcread.cuh"
#include "../../kernels/gemm_st.cuh"

namespace tlm {
namespace q4x {

constexpr int kHstE = 2048, kHstHC = 4, kHstHS = 8, kHstCW = 1024, kHstU = 32, kHstRMax = 256, kHstNC = 16;    // width, copies, half copies, numbers and units of a half; most rank, tokens
constexpr int kHstWP = kHstCW + 16, kHstZP = kHstRMax + 16;                                                    // rows on different banks
struct __align__(16) HstDown {
    int8_t w[32 * kHstWP], x[kHstNC * kHstWP];              // codes: [row][half copy], [token][half copy]. w holds the quarters' sums after the products
    float wd[32 * kHstU], xd[kHstNC * kHstU], sw[kHstNC * 8];
};
struct __align__(16) HstUp {
    int8_t w[kHstHC * 32 * kHstZP], z[kHstNC * kHstZP];     // [copy][position][rank], [token][rank]
    float wd[kHstHC * 32 * 8], zd[kHstNC * 8], xg[kHstNC * kHstHC * 32], rc[kHstNC * kHstHC];     // (xg: X w, then gated)
};
static_assert(sizeof(HstDown) < 64 * 1024 && sizeof(HstUp) < 64 * 1024, "AMD: 64 KB of shared memory a kernel");
static_assert(4 * 32 * kHstNC * 4 <= 32 * kHstWP, "the sums fit where the codes were");
static constexpr size_t hc_dn_st_smem() { return sizeof(HstDown); }
static constexpr size_t hc_up_st_smem() { return sizeof(HstUp); }
static inline bool hc_st_shape(int E, int HC, int rank) { return E == kHstE && HC == kHstHC && rank > 0 && rank % 32 == 0 && rank <= kHstRMax; }

#if defined(TLM_HAS_MMA_I8) && !defined(TLM_HOST_EMU)
// 8 lanes hold 32 numbers, 4 each: the block's scale and this lane's four codes (nearest, ties to even)
static __device__ __forceinline__ uint32_t hst_q8(const float (&v)[4], float & d) {
    float a = k_fmax(k_fmax(fabsf(v[0]), fabsf(v[1])), k_fmax(fabsf(v[2]), fabsf(v[3])));
    a = k_fmax(a, tlm_shfl_xor(a, 1));
    a = k_fmax(a, tlm_shfl_xor(a, 2));
    a = k_fmax(a, tlm_shfl_xor(a, 4));
    d = a * (1.0f / 127.0f);
    const float inv = a > 1e-30f ? 127.0f * (1.0f / a) : 0.0f;
    uint32_t q = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) q |= ((uint32_t) (int) rintf(v[i] * inv) & 0xffu) << (8 * i);
    return q;
}
static __device__ __forceinline__ void hst_put(int8_t * codes, float * d, const GstW & w) { *(int4 *) codes = w.q0; *(int4 *) (codes + 16) = w.q1; *d = h2f_d(w.h); }
// one unit of 32 along K: 16 rows by 16 columns, scaled and added to a lane's sums
static __device__ __forceinline__ void hst_unit(float (&acc)[TLM_MMA_C_N], const int8_t * w, int wp, const float * wd, int wds, const int8_t * x, int xp, const float * xd, int xds) {
    tlm_mma_a fa; tlm_mma_b fb; tlm_mma_c t;
    tlm_mma_load_a(fa, w, wp); tlm_mma_load_b(fb, x, xp);
    tlm_mma_zero(t);
    tlm_mma(t, fa, fb);
#pragma unroll
    for (int f = 0; f < TLM_MMA_C_N; ++f) {
        int r, c;
        tlm_mma_c_at(f, r, c);
        acc[f] = tlm_fma(wd[r * wds] * xd[c * xds], (float) tlm_mma_c_get(t, f), acc[f]);
    }
}
#endif

// Grid (8 half copies, R / 32 row groups and one more when the mixer injects); 256 threads; hc_dn_st_smem()
__global__ void TLM_LB1(256) k_hc_dn_st(const HcReadArgs p, int R) {
#if defined(TLM_HAS_MMA_I8) && !defined(TLM_HOST_EMU)
    TLM_DYN_SMEM(uint8_t, raw);
    HstDown & sm = *(HstDown *) raw;
    constexpr int64_t DROW = (int64_t) kHstHC * kHstE / 32 * 34;
    const int tid = (int) threadIdx.x, lane = tlm_lane(), wid = tid / TLM_WS, hs = (int) blockIdx.x, grp = (int) blockIdx.y;
    const bool inj = grp * 32 >= R;
    const int rows = inj ? kHstHC : 32, PS = R + 8;
    const uint8_t * src = (inj ? p.inject : p.down + (int64_t) grp * 32 * DROW) + hs * kHstU * 34;
    GstW w[4];                                              // (before the wait: weights don't change)
#pragma unroll
    for (int j = 0; j < 4; ++j) { const int i = tid + 256 * j, r = i / kHstU; w[j] = gst_get_w<true>(src + (r < rows ? r : rows - 1) * DROW + i % kHstU * 34); }
    const float4 g = *(const float4 *) (p.w + (size_t) hs * kHstCW + 4 * tid);
    tlm_pdl_wait();
    int n = win_n(p.n_dev);
    if (n > kHstNC) n = kHstNC;
    float4 v[kHstNC];
#pragma unroll
    for (int c = 0; c < kHstNC; ++c) if (c < n) v[c] = *(const float4 *) (p.X + (size_t) c * p.X_stride + (size_t) hs * kHstCW + 4 * tid);
#pragma unroll
    for (int j = 0; j < 4; ++j) { const int i = tid + 256 * j, r = i / kHstU, u = i % kHstU; hst_put(sm.w + r * kHstWP + 32 * u, sm.wd + r * kHstU + u, w[j]); }
#pragma unroll
    for (int c = 0; c < kHstNC; ++c) {
        if (c >= n) continue;
        const float4 a = v[c];
        const float x[4] = {a.x * g.x, a.y * g.y, a.z * g.z, a.w * g.w};
        float d;
        *(uint32_t *) (sm.x + c * kHstWP + 4 * tid) = hst_q8(x, d);
        if ((lane & 7) == 0) sm.xd[c * kHstU + tid / 8] = d;
        if (grp == 0) {
            float sq = tlm_fma(a.x, a.x, 0.0f); sq = tlm_fma(a.y, a.y, sq); sq = tlm_fma(a.z, a.z, sq); sq = tlm_fma(a.w, a.w, sq);
            sq = tlm_warp_sum(sq);
            if (lane == 0) sm.sw[c * 8 + wid] = sq;
        }
    }
    __syncthreads();
    if (grp == 0 && tid < n) {
        float t = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) t += sm.sw[tid * 8 + i];
        p.ssq[tid * kHstHS + hs] = t;
    }
    // a warp: 16 rows, a quarter of the half copy's units in order
    const int mt = 16 * (wid >> 2), qt = wid & 3;
    float acc[TLM_MMA_C_N];
#pragma unroll
    for (int f = 0; f < TLM_MMA_C_N; ++f) acc[f] = 0.0f;
    if (mt < rows)
#pragma unroll
        for (int i = 0; i < kHstU / 4; ++i) {
            const int b = qt * (kHstU / 4) + i;
            hst_unit(acc, sm.w + mt * kHstWP + 32 * b, kHstWP, sm.wd + mt * kHstU + b, kHstU, sm.x + 32 * b, kHstWP, sm.xd + b, kHstU);
        }
    __syncthreads();
    float * red = (float *) sm.w;
    if (mt < rows)
#pragma unroll
        for (int f = 0; f < TLM_MMA_C_N; ++f) { int r, c; tlm_mma_c_at(f, r, c); red[(qt * 32 + mt + r) * kHstNC + c] = acc[f]; }
    __syncthreads();
    for (int i = tid; i < rows * kHstNC; i += 256) {        // the quarters in order
        const int r = i / kHstNC, c = i % kHstNC;
        if (c < n) p.part[((size_t) c * kHstHS + hs) * PS + grp * 32 + r] = ((red[i] + red[32 * kHstNC + i]) + red[64 * kHstNC + i]) + red[96 * kHstNC + i];
    }
    tlm_pdl_trigger();
#endif
}

// Grid E / 32; 256 threads; hc_up_st_smem()
__global__ void TLM_LB1(256) k_hc_up_st(const HcReadArgs p, int R) {
#if defined(TLM_HAS_MMA_I8) && !defined(TLM_HOST_EMU)
    TLM_DYN_SMEM(uint8_t, raw);
    HstUp & sm = *(HstUp *) raw;
    constexpr int HC = kHstHC, HS = kHstHS, NU = kHstE / 32, NZ = kHstNC * kHstRMax / 4 / 256;
    const int tid = (int) threadIdx.x, lane = tlm_lane(), wid = tid / TLM_WS, u = (int) blockIdx.x;
    const int UB = R / 32, UROW = UB * 34, PS = R + 8, R4 = R / 4;
    GstW w[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int i = tid + 256 * j, r = i / 8, b = i % 8 < UB ? i % 8 : 0;
        w[j] = gst_get_w<true>(p.up + ((int64_t) (r / 32 * NU + u) * 32 + r % 32) * UROW + b * 34);
    }
    const float gain = p.w[(size_t) (tid / 32 % HC) * kHstE + 32 * u + lane];
    tlm_pdl_wait();
    int n = win_n(p.n_dev);
    if (n > kHstNC) n = kHstNC;
    // the dots of z's rows, four a thread, over every half copy; the sums of squares; X at these positions
    float4 q[NZ][HS];
#pragma unroll
    for (int j = 0; j < NZ; ++j) {
        const int i = tid + 256 * j;
        if (i < n * R4)
#pragma unroll
            for (int h = 0; h < HS; ++h) q[j][h] = *(const float4 *) (p.part + ((size_t) (i / R4) * HS + h) * PS + 4 * (i % R4));
    }
    float2 s2 = float2{0.0f, 0.0f};
    if (tid < n * HC) { const float * a = p.ssq + (size_t) (tid / HC) * HS + 2 * (tid % HC); s2.x = a[0]; s2.y = a[1]; }
    for (int i = tid; i < n * HC * 32; i += 256)
        sm.xg[i] = p.X[(size_t) (i / (HC * 32)) * p.X_stride + (size_t) (i / 32 % HC) * kHstE + 32 * u + lane] * gain;
    if (tid < n * HC) sm.rc[tid] = k_rsqrt((s2.x + s2.y) / (float) kHstE + p.eps);
#pragma unroll
    for (int j = 0; j < 4; ++j) { const int i = tid + 256 * j, r = i / 8, b = i % 8; if (b < UB) hst_put(sm.w + r * kHstZP + 32 * b, sm.wd + r * 8 + b, w[j]); }
    __syncthreads();
#pragma unroll
    for (int j = 0; j < NZ; ++j) {
        const int i = tid + 256 * j;
        const bool on = i < n * R4;                         // (the same for the 8 lanes of a unit)
        const int c = on ? i / R4 : 0, at = i % R4;
        float z[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (on)
#pragma unroll
            for (int k = 0; k < HC; ++k) {
                const float r = sm.rc[c * HC + k];
                const float4 a = q[j][2 * k], b = q[j][2 * k + 1];
                z[0] = tlm_fma(a.x + b.x, r, z[0]); z[1] = tlm_fma(a.y + b.y, r, z[1]);
                z[2] = tlm_fma(a.z + b.z, r, z[2]); z[3] = tlm_fma(a.w + b.w, r, z[3]);
            }
#pragma unroll
        for (int l = 0; l < 4; ++l) { const float y = z[l] * p.s; z[l] = y * k_sigm(y); }
        float d;
        const uint32_t code = hst_q8(z, d);
        if (on) {
            *(uint32_t *) (sm.z + c * kHstZP + 4 * at) = code;
            if ((lane & 7) == 0) sm.zd[c * 8 + at / 8] = d;
        }
    }
    if (u == 0 && p.inject && tid < n * HC) {
        const int c = tid / HC, k2 = tid % HC;
        float z = 0.0f;
#pragma unroll
        for (int k = 0; k < HC; ++k) { const float * a = p.part + ((size_t) c * HS + 2 * k) * PS + R + k2; z = tlm_fma(a[0] + a[PS], sm.rc[c * HC + k], z); }
        p.injf[(size_t) c * p.injf_stride + k2] = 2.0f * k_sigm(z * p.s);
    }
    __syncthreads();
    // a warp: 16 positions of one copy, the whole rank, units in order
    const int k = wid >> 1, e16 = 16 * (wid & 1), r0 = k * 32 + e16;
    float acc[TLM_MMA_C_N];
#pragma unroll
    for (int f = 0; f < TLM_MMA_C_N; ++f) acc[f] = 0.0f;
    for (int b = 0; b < UB; ++b) hst_unit(acc, sm.w + r0 * kHstZP + 32 * b, kHstZP, sm.wd + r0 * 8 + b, 8, sm.z + 32 * b, kHstZP, sm.zd + b, 8);
#pragma unroll
    for (int f = 0; f < TLM_MMA_C_N; ++f) {
        int r, c;
        tlm_mma_c_at(f, r, c);
        if (c < n) { float & x = sm.xg[(c * HC + k) * 32 + e16 + r]; x = k_sigm(acc[f] * p.up_scale) * (x * sm.rc[c * HC + k]); }
    }
    __syncthreads();
    for (int c = wid; c < n; c += 8) {                      // a warp a token: its 32 positions, one 8-bit block
        const float * a = sm.xg + c * HC * 32 + lane;
        const float v = ((a[0] + a[32]) + (a[64] + a[96])) * p.s;
        p.h[(size_t) c * p.h_stride + 32 * u + lane] = v;
        a8_put(p.hq + (size_t) c * p.hq_stride + u, v);
    }
    tlm_pdl_trigger();
#endif
}

} // namespace q4x
} // namespace tlm
