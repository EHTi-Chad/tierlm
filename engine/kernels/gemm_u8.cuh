// tierlm engine, kernel library: the prompt's dense products for block weights that aren't Q8_0, unpacked once a piece (NVIDIA sm_80+).
//
// gemm.cuh's kernel unpacks the rows again for every 64 prompt tokens (32 times a piece of 2,048): Q6_K and Q3_K files read prompts at a quarter of a Q8_0
// file's speed. Here k_gu8_unpack turns a slice of the matrix into int8 codes and float scales once, and k_gemm_u8 streams that through gemm_q8.cuh's
// kernel shape (128 rows x 128 columns a block, stages of 128 numbers of K, the next one on its way while one is multiplied).
//
//   unpacked unit    32 numbers in 40 bytes: 32 int8 codes, then two floats: the scales of the two halves (formats with one every 16 numbers, Split16),
//                    or the unit's scale and its offset (0 for the formats without one)
//   the same bits    the codes, scales and offsets are W<T>::dq's, each unit's sum is gemm_epi's and the units come in K order: as k_gemm's, to the last bit
// Not for Q2_K (two scales and two offsets a unit) nor the code book formats.
#pragma once
#include "gemm_q8.cuh"

namespace tlm {

constexpr int kGu8Unit = 40, kGu8Units = 4, kGu8Row = kGu8Units * kGu8Unit, kGu8Pitch = kGu8Row + 16;
struct __align__(16) Gu8Stage {
    uint8_t w[kGq8B * kGu8Pitch];                   // [row][4 units, 16 spare bytes: eight rows' loads touch 32 different banks]
    uint8_t x[kGq8B * kGq8XPitch];                  // (as Gq8Stage<true>)
};
static constexpr size_t gemm_u8_smem() { return 2 * sizeof(Gu8Stage); }
static_assert(2 * sizeof(Gu8Stage) <= 99 * 1024, "a kernel can have 99 KB");
static constexpr int64_t gu8_row_bytes(int K) { return (int64_t) K / 32 * kGu8Unit; }
template <int T> constexpr bool gu8_type() { return T != T_Q8_0 && T != T_Q2_K && !IsFloat<T>::v && W<T>::GRID < 0; }
static inline bool gemm_u8_ok(const GemmArgs & p) { return !p.t_exp && !p.in_idx && !p.exp_scale && p.K % (32 * kGu8Units) == 0; }

// Grid (ceil(K / 16 / 256), M); 256 threads, a thread one half unit
template <int T>
__global__ void __launch_bounds__(256) k_gu8_unpack(const uint8_t * w, int64_t row_bytes, int K, uint8_t * out) {
    if constexpr (gu8_type<T>()) {
        const int i = (int) (blockIdx.x * 256 + threadIdx.x), u = i / 2, h = i & 1;
        Dq d{};
        const bool on = i < K / 16;
        const Tabs tb{};
        if (on) d = W<T>::dq(w + (int64_t) blockIdx.y * row_bytes + (size_t) (u / W<T>::UPB) * W<T>::BYTES, u % W<T>::UPB, h, tb);     // (weights don't change: before the wait)
        tlm_pdl_wait();                             // (the slice before this one is still being read)
        if (on) {
            int * o = (int *) (out + (int64_t) blockIdx.y * gu8_row_bytes(K) + (int64_t) u * kGu8Unit);
            o[4 * h] = d.q[0]; o[4 * h + 1] = d.q[1]; o[4 * h + 2] = d.q[2]; o[4 * h + 3] = d.q[3];
            float * s = (float *) (o + 8);
            if (Split16<T>::v) s[h] = d.d;
            else if (h == 0) { s[0] = d.d; s[1] = W<T>::OFF ? d.m : 0.0f; }
        }
        tlm_pdl_trigger();
    }
}

// Grid (ceil(N / 128), ceil(M / 128)); 512 threads. p.w: the unpacked rows, p.row_bytes gu8_row_bytes(K)
template <bool SPLIT, bool OFF>
__global__ void TLM_LB1(512) k_gemm_u8(const GemmArgs p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    TLM_DYN_SMEM(uint8_t, raw);
    Gu8Stage * sm = (Gu8Stage *) raw;
    const int tid = (int) threadIdx.x, lane = tlm_lane(), warp = tid / 32, wr = warp / 4, wc = warp % 4, g = lane >> 2, t = lane & 3;
    const int r0 = (int) blockIdx.y * kGq8B, c0 = (int) blockIdx.x * kGq8B, nst = p.K / (32 * kGu8Units);
    auto issue = [&](int buf, int s) {
        Gu8Stage & b = sm[buf];
        for (int i = tid; i < kGq8B * (kGu8Row / 16); i += kGq8Threads) {
            const int r = i / (kGu8Row / 16), pc = i % (kGu8Row / 16), row = r0 + r < p.M ? r0 + r : p.M - 1;
            tlm_cp_async16(b.w + r * kGu8Pitch + 16 * pc, p.w + (int64_t) row * p.row_bytes + (int64_t) s * kGu8Row + 16 * pc);
        }
        for (int i = tid; i < kGq8B * kGq8XRun; i += kGq8Threads) {
            const int c = i / kGq8XRun, pc = i % kGq8XRun, col = c0 + c < p.N ? c0 + c : p.N - 1;
            tlm_cp_async16(b.x + c * kGq8XPitch + 16 * pc, (const uint8_t *) (p.x + (size_t) col * p.x_stride + (size_t) s * kGq8Units) + 16 * pc);
        }
    };
    tlm_pdl_wait();                                 // (the rows were unpacked by the launch before)
    issue(0, 0);
    tlm_cp_async_commit();
    if (nst > 1) issue(1, 1);
    tlm_cp_async_commit();
    float acc[2][4][4];                             // [16-row half][8-column tile][fragment], as gq8_mul's
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0.0f;
    for (int s = 0; s < nst; ++s) {
        tlm_cp_async_wait<1>();
        __syncthreads();
        const Gu8Stage & b = sm[s & 1];
#pragma unroll
        for (int u = 0; u < kGu8Units; ++u) {
            uint32_t a[2][4], bx[4][2];
            float dw[2][2], ew[2][2], dx[4][2], s0[4][2], s1[4][2];     // ew: the second half's scale, or the offset
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const uint8_t * q0 = b.w + (32 * wr + 16 * i + g) * kGu8Pitch + kGu8Unit * u, * q1 = q0 + 8 * kGu8Pitch;
                a[i][0] = *(const uint32_t *) (q0 + 4 * t); a[i][1] = *(const uint32_t *) (q1 + 4 * t);
                a[i][2] = *(const uint32_t *) (q0 + 16 + 4 * t); a[i][3] = *(const uint32_t *) (q1 + 16 + 4 * t);
                dw[i][0] = *(const float *) (q0 + 32); dw[i][1] = *(const float *) (q1 + 32);
                ew[i][0] = *(const float *) (q0 + 36); ew[i][1] = *(const float *) (q1 + 36);
            }
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int c = 32 * wc + 8 * j;
                const uint8_t * q = b.x + (c + g) * kGq8XPitch + 48 * u + 4 * t;
                bx[j][0] = *(const uint32_t *) q; bx[j][1] = *(const uint32_t *) (q + 16);
#pragma unroll
                for (int k = 0; k < 2; ++k) {
                    const A8g & x = *(const A8g *) (b.x + (c + 2 * t + k) * kGq8XPitch + 48 * u);
                    dx[j][k] = x.d;
                    s0[j][k] = OFF ? x.s0 : 0.0f; s1[j][k] = OFF ? x.s1 : 0.0f;
                }
            }
#pragma unroll
            for (int i = 0; i < 2; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    int d0[4], d1[4] = {0, 0, 0, 0};
                    if (SPLIT) {
                        const uint32_t lo[4] = {a[i][0], a[i][1], 0u, 0u}, hi[4] = {0u, 0u, a[i][2], a[i][3]};
                        tc2_mma0(d0, lo, bx[j]);
                        tc2_mma0(d1, hi, bx[j]);
                    } else tc2_mma0(d0, a[i], bx[j]);
#pragma unroll
                    for (int f = 0; f < 4; ++f)
                        acc[i][j][f] = gemm_epi<SPLIT, OFF>(acc[i][j][f], d0[f], d1[f], dw[i][f >> 1], ew[i][f >> 1], ew[i][f >> 1], 0.0f, dx[j][f & 1], s0[j][f & 1], s1[j][f & 1]);
                }
        }
        __syncthreads();
        if (s + 2 < nst) issue(s & 1, s + 2);
        tlm_cp_async_commit();
    }
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int f = 0; f < 4; ++f) {
                const int row = r0 + 32 * wr + 16 * i + g + 8 * (f >> 1), col = c0 + 32 * wc + 8 * j + 2 * t + (f & 1);
                if (row < p.M && col < p.N) p.y[(size_t) col * p.y_stride + row] = acc[i][j][f] * p.scale;
            }
    tlm_cp_async_wait<0>();
    tlm_pdl_trigger();
#endif
}

} // namespace tlm
