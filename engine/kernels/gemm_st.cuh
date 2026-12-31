// tierlm engine, kernel library: the prompt's dense products on int8 tiles, streamed, for every card that has the tiles: AMD's RX 7000 and 9000 first of all.
//
// NVIDIA's streamed kernels (gemm_q8.cuh, gemm_u8.cuh) keep two stages in up to 88 KB of shared memory and fill the next one with cp.async. AMD has neither: 64 KB a
// kernel, and no copy that goes to shared memory by itself. But there an ordinary load runs in the background until its register is read. So:
//
//   - A block owns 128 weight rows x 128 prompt columns: 16 warps of 32 rows x 32 columns. K runs in stages of 128 numbers.
//   - A thread carries one unit of 32 weights (its codes and scales) and one of 32 inputs. The next stage's are asked for before a stage is multiplied and wait in
//     registers; when everyone is done with the stage in shared memory (52 KB), they are put in its place.
//   - gemm.cuh's kernel reads the weights again for every 64 columns, and waits every 32 numbers.
//   - The same bits as k_gemm: the same tile sums, scaled by gemm_epi, the units in K order.
//   - A product with few rows leaves most of the card idle: its K can be cut in pieces, a layer of blocks each, whose outputs are added up after.
//
// RAW: Q8_0 rows as the file has them (34 bytes a unit). Else the rows k_gu8_unpack made (gemm_u8.cuh, 40 bytes a unit), for the formats gu8_type names.
#pragma once
#include "gemm_u8.cuh"

namespace tlm {

constexpr int kGstB = 128, kGstUnits = 4, kGstThreads = 512, kGstUnit = 48, kGstPitch = kGstUnits * kGstUnit + 16;
struct __align__(16) GstStage {
    uint8_t w[kGstB * kGstPitch];                   // [row][unit]: 32 codes, two floats (gemm_u8.cuh's), 8 spare; a row's last 16 bytes spare: 8 rows' loads touch 32 banks
    uint8_t x[kGstB * kGstPitch];                   // [column][unit]: an A8g
};
static constexpr size_t gemm_st_smem() { return sizeof(GstStage); }
static_assert(sizeof(GstStage) < 64 * 1024, "AMD: 64 KB of shared memory a kernel");
static inline bool gemm_st_ok(const GemmArgs & p, int parts = 1) { return !p.t_exp && !p.in_idx && !p.exp_scale && p.K % (32 * kGstUnits * parts) == 0; }

// AMD: two blocks share a pair of compute units when each lane keeps to 192 registers, one when it takes more; unit by unit, the products need fewer
#if defined(TLM_HIP)
#define TLM_GST_REGS __attribute__((amdgpu_num_vgpr(192)))
#define TLM_GST_UNITS _Pragma("nounroll")
#else
#define TLM_GST_REGS
#define TLM_GST_UNITS _Pragma("unroll")
#endif

#if defined(TLM_HAS_MMA_I8) && !defined(TLM_HOST_EMU)
// a unit of weights in registers. RAW: d is the scale's 16 bits as loaded: made a float when it is put down, since a load's value touched early is a load waited for
struct GstW { int4 q0, q1; float d, e; uint32_t h; };
struct GstX { int4 q0, q1, s; };                    // a unit of inputs: s holds the A8g's scale and sums, as they are

template <bool RAW>
static __device__ __forceinline__ GstW gst_get_w(const uint8_t * u) {
    GstW r;
    if constexpr (RAW) {
        const Tabs tb{};
        const Dq a = W<T_Q8_0>::dq(u, 0, 0, tb), b = W<T_Q8_0>::dq(u, 0, 1, tb);
        r.q0 = int4{a.q[0], a.q[1], a.q[2], a.q[3]}; r.q1 = int4{b.q[0], b.q[1], b.q[2], b.q[3]};
        r.d = r.e = 0.0f; r.h = ld16(u);
    } else {                                        // (40 bytes a unit: on 8, not on 16)
        const int2 * v = (const int2 *) u;
        const int2 a = v[0], b = v[1], c = v[2], d = v[3];
        const float2 s = *(const float2 *) (v + 4);
        r.q0 = int4{a.x, a.y, b.x, b.y}; r.q1 = int4{c.x, c.y, d.x, d.y};
        r.d = s.x; r.e = s.y; r.h = 0;
    }
    return r;
}
#endif

// Grid (ceil(N / 128), ceil(M / 128), pieces of K); 512 threads; gemm_st_smem() of dynamic shared memory. Piece z's output at y + z * part_stride
template <bool RAW, bool SPLIT, bool OFF>
__global__ void TLM_LB1(512) TLM_GST_REGS k_gemm_st(const GemmArgs p, int64_t part_stride) {
#if defined(TLM_HAS_MMA_I8) && !defined(TLM_HOST_EMU)
    TLM_DYN_SMEM(uint8_t, raw);
    GstStage & sm = *(GstStage *) raw;
    constexpr int UB = RAW ? 34 : kGu8Unit;
    const int tid = (int) threadIdx.x, warp = tid / TLM_WS, wr = warp / 4 * 32, wc = warp % 4 * 32;
    const int r0 = (int) blockIdx.y * kGstB, c0 = (int) blockIdx.x * kGstB, nst = p.K / (32 * kGstUnits) / (int) gridDim.z, k0 = (int) blockIdx.z * nst * kGstUnits;
    // this thread's row, column and unit
    const int own = tid / kGstUnits, un = tid % kGstUnits;
    const uint8_t * wp = p.w + (int64_t) (r0 + own < p.M ? r0 + own : p.M - 1) * p.row_bytes + (int64_t) (k0 + un) * UB;
    const A8g * xp = p.x + (size_t) (c0 + own < p.N ? c0 + own : p.N - 1) * p.x_stride + k0 + un;
    uint8_t * const wd = sm.w + own * kGstPitch + un * kGstUnit, * const xd = sm.x + own * kGstPitch + un * kGstUnit;
    const bool busy = r0 + wr < p.M && c0 + wc < p.N;     // (a warp past the matrix's end only carries)
    auto get_x = [&](int s) { const int4 * q = (const int4 *) (xp + (size_t) s * kGstUnits); return GstX{q[0], q[1], q[2]}; };
    auto put = [&](const GstW & w, const GstX & x) {
        *(int4 *) wd = w.q0; *(int4 *) (wd + 16) = w.q1; *(float2 *) (wd + 32) = RAW ? float2{h2f_d(w.h), 0.0f} : float2{w.d, w.e};
        *(int4 *) xd = x.q0; *(int4 *) (xd + 16) = x.q1; *(int4 *) (xd + 32) = x.s;
    };
    if (!RAW) tlm_pdl_wait();                       // (rows the kernel in front unpacks; a file's own don't change)
    GstW w = gst_get_w<RAW>(wp);
    if (RAW) tlm_pdl_wait();
    GstX x = get_x(0);
    float acc[2][2][TLM_MMA_C_N];                   // [16-row tile][16-column tile][a lane's part of it]
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 2; ++j)
#pragma unroll
            for (int f = 0; f < TLM_MMA_C_N; ++f) acc[i][j][f] = 0.0f;
    for (int s = 0; s < nst; ++s) {
        put(w, x);
        __syncthreads();
        if (s + 1 < nst) { w = gst_get_w<RAW>(wp + (int64_t) (s + 1) * kGstUnits * UB); x = get_x(s + 1); }     // on their way while this stage is multiplied
        if (busy) {
TLM_GST_UNITS
            for (int u = 0; u < kGstUnits; ++u) {
                const uint8_t * wu = sm.w + wr * kGstPitch + u * kGstUnit, * xu = sm.x + wc * kGstPitch + u * kGstUnit;
                tlm_mma_a fa[2];
                tlm_mma_b fb[2];
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    tlm_mma_load_a(fa[i], (const int8_t *) wu + 16 * i * kGstPitch, kGstPitch);
                    tlm_mma_load_b(fb[i], (const int8_t *) xu + 16 * i * kGstPitch, kGstPitch);
                }
#pragma unroll
                for (int i = 0; i < 2; ++i)
#pragma unroll
                    for (int j = 0; j < 2; ++j) {
                        tlm_mma_c t0, t1;
                        tlm_mma_zero(t0);
                        if (SPLIT) { tlm_mma_zero(t1); tlm_mma_half<0>(t0, fa[i], fb[j]); tlm_mma_half<1>(t1, fa[i], fb[j]); }
                        else tlm_mma(t0, fa[i], fb[j]);
#pragma unroll
                        for (int f = 0; f < TLM_MMA_C_N; ++f) {
                            int r, c;
                            tlm_mma_c_at(f, r, c);
                            const float2 dw = *(const float2 *) (wu + (16 * i + r) * kGstPitch + 32);
                            const A8g & a = *(const A8g *) (xu + (16 * j + c) * kGstPitch);
                            acc[i][j][f] = gemm_epi<SPLIT, OFF>(acc[i][j][f], tlm_mma_c_get(t0, f), SPLIT ? tlm_mma_c_get(t1, f) : 0, dw.x, dw.y, dw.y, 0.0f, a.d,
                                                                OFF ? a.s0 : 0.0f, OFF ? a.s1 : 0.0f);
                        }
                    }
            }
        }
        __syncthreads();                            // (everyone is done with this stage)
    }
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 2; ++j)
#pragma unroll
            for (int f = 0; f < TLM_MMA_C_N; ++f) {
                int r, c;
                tlm_mma_c_at(f, r, c);
                const int row = r0 + wr + 16 * i + r, col = c0 + wc + 16 * j + c;
                if (row < p.M && col < p.N) p.y[(int64_t) blockIdx.z * part_stride + (int64_t) col * p.y_stride + row] = acc[i][j][f] * p.scale;
            }
    tlm_pdl_trigger();
#endif
}

} // namespace tlm
