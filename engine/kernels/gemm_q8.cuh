// tierlm engine, kernel library: the prompt's matrix product for Q8_0 weights on the int8 tensor cores, streamed (NVIDIA sm_80+).
//
//     y[z][j][row] = sum over K slice z of W[row][k] x[j][k]        (z: split-K slices, 1 for most; the reader adds them)
//
//   - A block owns 128 weight rows x 128 prompt columns and is alone on its SM: 16 warps, 32 rows x 32 columns each.
//   - K runs in stages of 128 numbers (4 Q8_0 blocks, 136 bytes a row). Two stages of shared memory (72 KB; a kernel can have 99): while one is multiplied the next one
//     loads by async copies, so a warp waits only when memory is slower than the products. gemm.cuh's kernel decodes and waits every 32.
//   - Per 32 numbers: exact int8 tile products, scaled after the dot (d_w d_x idot), as in gemm.cuh: the same terms, summed in K order.
//   - Column tiles run fastest over the grid: blocks running together read the same weights from the L2.
// Large tiles with the next stage already on its way: learned from Basalt's prompt products (MIT, src/prefill/q8_gemm.cu); written for GGUF's
// own Q8_0 blocks (34 bytes, scale and codes together), which need no second copy of the weights on the card.
#pragma once
#include "gemm.cuh"
#include "wtc.cuh"

namespace tlm {

constexpr int kGq8B = 128, kGq8Units = 4, kGq8Row = kGq8Units * 34, kGq8Pitch = kGq8Row + 8, kGq8Threads = 512;
struct __align__(16) Gq8Stage {
    uint8_t w[kGq8B * kGq8Pitch];                   // [row][4 blocks of 34 bytes, 8 spare: eight rows' loads touch 32 different banks]
    uint8_t x[kGq8Units][2][kGq8B * 16];            // [unit][half][column][16 codes]: a fragment load touches 32 different banks
    float d[kGq8Units][kGq8B];
};
static inline size_t gemm_q8_smem() { return 2 * sizeof(Gq8Stage); }
static inline bool gemm_q8_ok(const GemmArgs & p, int parts) {
    return !p.t_exp && !p.in_idx && p.K % (128 * parts) == 0 && p.row_bytes % 16 == 0 && (uintptr_t) p.w % 16 == 0 && !p.exp_scale;
}
// Grid (ceil(N / 128), ceil(M / 128), parts); slice z's output at y + z * part_stride
__global__ void TLM_LB1(512) k_gemm_q8(const GemmArgs p, int64_t part_stride) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    TLM_DYN_SMEM(uint8_t, raw);
    Gq8Stage * sm = (Gq8Stage *) raw;
    const int tid = (int) threadIdx.x, lane = tlm_lane(), warp = tid / 32, wr = warp / 4, wc = warp % 4, g = lane >> 2, t = lane & 3;
    const int r0 = (int) blockIdx.y * kGq8B, c0 = (int) blockIdx.x * kGq8B;
    const int nst = p.K / (32 * kGq8Units) / (int) gridDim.z, k0 = (int) blockIdx.z * nst;
    auto issue_w = [&](int buf, int s) {
        for (int i = tid; i < kGq8B * 17; i += kGq8Threads) {
            const int r = i / 17, pc = i % 17, row = r0 + r < p.M ? r0 + r : p.M - 1;
            const uint8_t * src = p.w + (int64_t) row * p.row_bytes + (int64_t) (k0 + s) * kGq8Row + 8 * pc;      // (a stage starts on 8 bytes, not 16)
            asm volatile("cp.async.ca.shared.global [%0], [%1], 8;" :: "r"((unsigned) __cvta_generic_to_shared(sm[buf].w + r * kGq8Pitch + 8 * pc)), "l"(src) : "memory");
        }
    };
    auto issue_x = [&](int buf, int s) {
        for (int i = tid; i < kGq8B * kGq8Units * 2; i += kGq8Threads) {
            const int c = i % kGq8B, h = i / kGq8B % 2, u = i / (2 * kGq8B), col = c0 + c < p.N ? c0 + c : p.N - 1;
            const A8g * a = p.x + (size_t) col * p.x_stride + (size_t) (k0 + s) * kGq8Units + u;
            tlm_cp_async16(&sm[buf].x[u][h][c * 16], (const uint8_t *) a->q + 16 * h);
        }
        for (int i = tid; i < kGq8B * kGq8Units; i += kGq8Threads) {
            const int c = i % kGq8B, u = i / kGq8B, col = c0 + c < p.N ? c0 + c : p.N - 1;
            const A8g * a = p.x + (size_t) col * p.x_stride + (size_t) (k0 + s) * kGq8Units + u;
            asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" :: "r"((unsigned) __cvta_generic_to_shared(&sm[buf].d[u][c])), "l"(&a->d) : "memory");
        }
    };
    issue_w(0, 0);                                  // (weights don't change: before the kernel in front has ended)
    tlm_pdl_wait();
    issue_x(0, 0);
    tlm_cp_async_commit();
    if (nst > 1) { issue_w(1, 1); issue_x(1, 1); }
    tlm_cp_async_commit();
    float acc[2][4][4];                             // [16-row half][8-column tile][fragment]
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0.0f;
    for (int s = 0; s < nst; ++s) {
        const Gq8Stage & b = sm[s & 1];
        tlm_cp_async_wait<1>();
        __syncthreads();
#pragma unroll
        for (int u = 0; u < kGq8Units; ++u) {
            uint32_t a[2][4], bx[4][2];
            float dw[2][2], dx[4][2];
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const uint8_t * q0 = b.w + (32 * wr + 16 * i + g) * kGq8Pitch + 34 * u, * q1 = q0 + 8 * kGq8Pitch;
                if (u & 1) {                        // (an odd block's codes start on a 4-byte boundary)
                    a[i][0] = *(const uint32_t *) (q0 + 2 + 4 * t); a[i][1] = *(const uint32_t *) (q1 + 2 + 4 * t);
                    a[i][2] = *(const uint32_t *) (q0 + 18 + 4 * t); a[i][3] = *(const uint32_t *) (q1 + 18 + 4 * t);
                } else {
                    a[i][0] = ld32a2(q0 + 2 + 4 * t); a[i][1] = ld32a2(q1 + 2 + 4 * t); a[i][2] = ld32a2(q0 + 18 + 4 * t); a[i][3] = ld32a2(q1 + 18 + 4 * t);
                }
                dw[i][0] = h2f_d(ld16(q0)); dw[i][1] = h2f_d(ld16(q1));
            }
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int c = 32 * wc + 8 * j;
                bx[j][0] = *(const uint32_t *) &b.x[u][0][(c + g) * 16 + 4 * t]; bx[j][1] = *(const uint32_t *) &b.x[u][1][(c + g) * 16 + 4 * t];
                dx[j][0] = b.d[u][c + 2 * t]; dx[j][1] = b.d[u][c + 2 * t + 1];
            }
#pragma unroll
            for (int i = 0; i < 2; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    int d[4];
                    tc2_mma0(d, a[i], bx[j]);
                    acc[i][j][0] = tlm_fma(dw[i][0] * dx[j][0], i2f_exact(d[0]), acc[i][j][0]);
                    acc[i][j][1] = tlm_fma(dw[i][0] * dx[j][1], i2f_exact(d[1]), acc[i][j][1]);
                    acc[i][j][2] = tlm_fma(dw[i][1] * dx[j][0], i2f_exact(d[2]), acc[i][j][2]);
                    acc[i][j][3] = tlm_fma(dw[i][1] * dx[j][1], i2f_exact(d[3]), acc[i][j][3]);
                }
        }
        __syncthreads();                            // (everyone is done with this stage: the one after next goes into it)
        if (s + 2 < nst) { issue_w(s & 1, s + 2); issue_x(s & 1, s + 2); }
        tlm_cp_async_commit();
    }
    float * y = p.y + (int64_t) blockIdx.z * part_stride;
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int f = 0; f < 4; ++f) {
                const int row = r0 + 32 * wr + 16 * i + g + 8 * (f >> 1), col = c0 + 32 * wc + 8 * j + 2 * t + (f & 1);
                if (row < p.M && col < p.N) y[(size_t) col * p.y_stride + row] = acc[i][j][f] * p.scale;
            }
    tlm_cp_async_wait<0>();
    tlm_pdl_trigger();
#endif
}

} // namespace tlm
