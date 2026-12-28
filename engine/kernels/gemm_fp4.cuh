// tierlm engine, kernel library: the prompt's experts for NVFP4 weights on the f16 tensor cores, streamed (NVIDIA sm_90+).
//
//     y[j][row] = scale_e sum_k W_e[row][k] x[j][k]      over the tiles of prefill_moe.cuh's plan (up to 64 packed columns of one expert)
//
// A weight is E2M1 x its UE4M3 scale as f16, exact, made in registers (wexp_pipe.cuh's decode); activations are f16 in the same pairing
// (xp_pos), so the scales are inside the products: one product chain an output, no work after each dot. gemm.cuh's kernel makes two half-empty
// int8 products a 32 numbers and scales each. A block: 128 rows x BN columns (64, 32 or 16), a warp 32 x 16, NS stages of 128
// numbers of K, all but one of them loading while one is multiplied. Narrow blocks for short prompts: an expert then has about 16 tokens, and a
// 64-wide block would be mostly empty. A warp whose columns are all empty only keeps step.
#pragma once
#include "gemm.cuh"
#include "wexp_pipe.cuh"

namespace tlm {

constexpr int kGf4M = 128, kGf4K = 128, kGf4WP = 80, kGf4XP = 2 * kGf4K + 16;
template <int BN> struct __align__(16) Gf4Stage { uint8_t w[kGf4M * kGf4WP]; uint8_t x[BN * kGf4XP]; };
template <int BN> constexpr int gf4_ns() { return BN == 64 ? 3 : 2; }
template <int BN> static inline size_t gemm_fp4_smem() { return gf4_ns<BN>() * sizeof(Gf4Stage<BN>); }
static inline bool gemm_fp4_ok(const GemmArgs & p) { return p.K % kGf4K == 0 && p.row_bytes == p.K / 64 * 36 && (uintptr_t) p.w % 8 == 0 && p.exp_bytes % 8 == 0 && p.t_exp; }

// p.x is not read: xh [input column][K] f16 at xp_pos, xh_stride numbers apart. Grid (tiles, ceil(M / 128), 1, or 2: a second matrix of the same shape
// beside the first, w2 with its scales sc2, out to y2: gate and up in one launch)
// WAY. GF4_PLAIN: as first written. GF4_SKIP: a warp whose second 8 columns are empty doesn't multiply them. GF4_GLU: that, and gate (p.w), up (w2, sc2)
// and silu(gate) x up in one block, so gate and up never go to memory: 64 rows of gate and the same 64 of up, M = F, grid (tiles, ceil(F / 64)), p.y is
// really the f16 rows [packed column][F] at xp_pos (p.y_stride and y2 not read). The same operations in the same order: the same bits as k_gemm_fp4, then
// k_pf_swiglu_f16
enum { GF4_PLAIN, GF4_SKIP, GF4_GLU };
// blocks an SM must have room for: without it the new ways take more registers, and an SM holds 2 blocks of 32 columns, not 3
template <int BN, int WAY> constexpr int gf4_min() { return WAY == GF4_PLAIN || BN == 64 ? 1 : BN == 32 ? 3 : 6; }
#if defined(TLM_HIP) || defined(TLM_HOST_EMU)
#define TLM_GF4_LB(BN, WAY) __launch_bounds__(BN * 8)
#else
#define TLM_GF4_LB(BN, WAY) __launch_bounds__(BN * 8, (gf4_min<BN, WAY>()))
#endif
template <int BN, int WAY = GF4_PLAIN>
__global__ void TLM_GF4_LB(BN, WAY) k_gemm_fp4(const GemmArgs p, const uint16_t * xh, int xh_stride, const uint8_t * w2, const float * sc2, float * y2) {
#if defined(TLM_HAS_XP) && !defined(TLM_HOST_EMU)
    TLM_DYN_SMEM(uint8_t, raw);
    constexpr int NS = gf4_ns<BN>(), NT = BN * 8;
    typedef Gf4Stage<BN> Stage;
    Stage * sm = (Stage *) raw;
    int e, p0, nt;
    gemm_tile(p, BN, e, p0, nt);
    if (nt <= 0) return;
    const int tid = (int) threadIdx.x, lane = tlm_lane(), warp = tid / 32, wr = warp / (BN / 16), wc = warp % (BN / 16), g = lane >> 2, c = lane & 3;
    constexpr bool GLU = WAY == GF4_GLU;
    constexpr int BR = GLU ? kGf4M / 2 : kGf4M;         // rows of one matrix a block; GLU: the stage's rows 64 to 127 are up's
    const int r0 = (int) blockIdx.y * BR, nst = p.K / kGf4K;
    const bool two = blockIdx.z == 1, work = 16 * wc < nt, half = WAY != GF4_PLAIN && 16 * wc + 8 >= nt;    // half: columns 8 to 15 of the warp are empty
    const uint8_t * wm = (two ? w2 : p.w) + (int64_t) e * p.exp_bytes;
    auto issue = [&](int s) {
        Stage & b = sm[s % NS];
        for (int i = tid; i < kGf4M * 9; i += NT) {
            const int r = i / 9, pc = i % 9, rm = r0 + r % BR, row = rm < p.M ? rm : p.M - 1;
            const uint8_t * src = (GLU && r >= BR ? w2 + (int64_t) e * p.exp_bytes : wm) + (int64_t) row * p.row_bytes + (int64_t) s * 72 + 8 * pc;
            asm volatile("cp.async.ca.shared.global [%0], [%1], 8;" :: "r"((unsigned) __cvta_generic_to_shared(b.w + r * kGf4WP + 8 * pc)), "l"(src) : "memory");
        }
        for (int i = tid; i < BN * 16; i += NT) {
            const int t = i / 16, pc = i % 16, j = p0 + t;
            if (t >= nt) break;                         // (empty columns: never written out)
            tlm_cp_async16(b.x + t * kGf4XP + 16 * pc, xh + (size_t) (p.in_idx ? p.in_idx[j] : j) * xh_stride + (size_t) s * kGf4K + 8 * pc);
        }
    };
    tlm_pdl_wait();
#pragma unroll
    for (int s = 0; s < NS; ++s) { if (s < nst) issue(s); tlm_cp_async_commit(); }
    float acc[2][2][4];
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 2; ++j) acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0.0f;
    for (int s = 0; s < nst; ++s) {
        const Stage & b = sm[s % NS];
        tlm_cp_async_wait<NS - 1>();
        __syncthreads();
#pragma unroll
        for (int u = 0; u < kGf4K / 64; ++u) {
            if (!work) continue;
            uint32_t x[2][8];
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                if (j == 1 && half) break;
                const uint8_t * xr = b.x + (16 * wc + 8 * j + g) * kGf4XP;
                xp_act_words<false>(xr, 4 * u + c, 0, x[j]);
                xp_act_words<false>(xr, 4 * u + c, 4, x[j] + 4);
            }
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                uint32_t wa[8], wb[8];
                const int ra = (GLU ? 16 * wr + BR * i : 32 * wr + 16 * i) + g;     // (GLU: i = 0 gate, i = 1 up, of the same outputs)
                xp_fp4_words(b.w + ra * kGf4WP + 36 * u, c, wa);
                xp_fp4_words(b.w + (ra + 8) * kGf4WP + 36 * u, c, wb);
                if (half) {
#pragma unroll
                    for (int m = 0; m < 4; ++m) xp_mma(acc[i][0], wa[2 * m], wb[2 * m], wa[2 * m + 1], wb[2 * m + 1], x[0][2 * m], x[0][2 * m + 1]);
                    continue;
                }
#pragma unroll
                for (int m = 0; m < 4; ++m)
#pragma unroll
                    for (int j = 0; j < 2; ++j) xp_mma(acc[i][j], wa[2 * m], wb[2 * m], wa[2 * m + 1], wb[2 * m + 1], x[j][2 * m], x[j][2 * m + 1]);
            }
        }
        __syncthreads();
        if (s + NS < nst) issue(s + NS);
        tlm_cp_async_commit();
    }
    const float * sc = two ? sc2 : p.exp_scale;
    const float scale = sc ? p.scale * sc[e] : p.scale;
    if constexpr (GLU) {
        // a lane has gate and up of outputs f and f + 8 for two columns, and those two outputs share a 32-bit word of the row (xp_pos). Each sum is
        // scaled and rounded by itself first, as the floats in memory were
        const float su = sc2 ? p.scale * sc2[e] : p.scale;
        uint16_t * act = (uint16_t *) p.y;
        const int f = r0 + 16 * wr + g;                 // (g < 8: f + 8 is in the same 16; F is a multiple of 128)
#pragma unroll
        for (int j = 0; j < 2; ++j)
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int t = 16 * wc + 8 * j + 2 * c + h;
                if (t >= nt) continue;
                const uint32_t lo = f2h_bits(k_silu(__fmul_rn(acc[0][j][h], scale)) * __fmul_rn(acc[1][j][h], su));
                const uint32_t hi = f2h_bits(k_silu(__fmul_rn(acc[0][j][2 + h], scale)) * __fmul_rn(acc[1][j][2 + h], su));
                *(uint32_t *) (act + (size_t) (p0 + t) * p.M + xp_pos(f)) = lo | hi << 16;
            }
        tlm_cp_async_wait<0>();
        tlm_pdl_trigger();
        return;
    }
    float * y = two ? y2 : p.y;
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 2; ++j)
#pragma unroll
            for (int f = 0; f < 4; ++f) {
                const int row = r0 + 32 * wr + 16 * i + g + 8 * (f >> 1), t = 16 * wc + 8 * j + 2 * c + (f & 1);
                if (row < p.M && t < nt) y[(size_t) (p0 + t) * p.y_stride + row] = acc[i][j][f] * scale;
            }
    tlm_cp_async_wait<0>();
    tlm_pdl_trigger();
#endif
}
// The same product for a small float matrix, both sides f16 at xp_pos (the router): 64 rows x 64 columns a block, K in gridDim.z pieces, the pieces' sums
// at out [piece][c][ne]. Grid (ceil(N / 64), ceil(ne / 64), pieces); 256 threads: 8 warps of 32 rows x 16 columns
__global__ void TLM_LB1(256) k_gemm_h16(const uint16_t * w, const uint16_t * x, int K, int ne, int N, float * out) {
#if defined(TLM_HAS_XP) && !defined(TLM_HOST_EMU)
    __align__(16) TLM_SHARED uint8_t ws[2][64 * kGf4XP / 2 + 64 * 8], xs[2][64 * kGf4XP / 2 + 64 * 8];
    constexpr int KS = 64, PITCH = 2 * KS + 16;                     // 64 numbers a stage, two stages
    const int tid = (int) threadIdx.x, lane = tlm_lane(), warp = tid / 32, wr = warp / 4, wc = warp % 4, g = lane >> 2, c = lane & 3;
    const int c0 = (int) blockIdx.x * 64, r0 = (int) blockIdx.y * 64, nst = K / KS / (int) gridDim.z, k0 = (int) blockIdx.z * nst * KS;
    auto issue = [&](int s) {
        for (int i = tid; i < 64 * 8; i += 256) {
            const int r = i / 8, pc = i % 8, row = r0 + r < ne ? r0 + r : ne - 1, col = c0 + r < N ? c0 + r : N - 1;
            tlm_cp_async16(ws[s & 1] + r * PITCH + 16 * pc, w + (size_t) row * K + k0 + s * KS + 8 * pc);
            tlm_cp_async16(xs[s & 1] + r * PITCH + 16 * pc, x + (size_t) col * K + k0 + s * KS + 8 * pc);
        }
    };
    tlm_pdl_wait();
    issue(0);
    tlm_cp_async_commit();
    if (nst > 1) issue(1);
    tlm_cp_async_commit();
    float acc[2][2][4];
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 2; ++j) acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0.0f;
    for (int s = 0; s < nst; ++s) {
        tlm_cp_async_wait<1>();
        __syncthreads();
        uint32_t b[2][8];
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const uint8_t * xr = xs[s & 1] + (16 * wc + 8 * j + g) * PITCH;
            xp_act_words<false>(xr, c, 0, b[j]);
            xp_act_words<false>(xr, c, 4, b[j] + 4);
        }
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            uint32_t wa[8], wb[8];
            const uint8_t * a = ws[s & 1] + (32 * wr + 16 * i + g) * PITCH;
            xp_act_words<false>(a, c, 0, wa); xp_act_words<false>(a, c, 4, wa + 4);
            xp_act_words<false>(a + 8 * PITCH, c, 0, wb); xp_act_words<false>(a + 8 * PITCH, c, 4, wb + 4);
#pragma unroll
            for (int m = 0; m < 4; ++m)
#pragma unroll
                for (int j = 0; j < 2; ++j) xp_mma(acc[i][j], wa[2 * m], wb[2 * m], wa[2 * m + 1], wb[2 * m + 1], b[j][2 * m], b[j][2 * m + 1]);
        }
        __syncthreads();
        if (s + 2 < nst) issue(s + 2);
        tlm_cp_async_commit();
    }
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 2; ++j)
#pragma unroll
            for (int f = 0; f < 4; ++f) {
                const int row = r0 + 32 * wr + 16 * i + g + 8 * (f >> 1), col = c0 + 16 * wc + 8 * j + 2 * c + (f & 1);
                if (row < ne && col < N) out[((size_t) blockIdx.z * N + col) * ne + row] = acc[i][j][f];
            }
    tlm_cp_async_wait<0>();
    tlm_pdl_trigger();
#endif
}
// h [c][E] as f16 at xp_pos. Grid (ceil(E / 256), N); 256 threads
__global__ void __launch_bounds__(256) k_pf_f16(const float * h, int E, uint16_t * out) {
    tlm_pdl_wait();
    const int i = (int) (blockIdx.x * 256 + threadIdx.x);
    if (i < E) out[(size_t) blockIdx.y * E + xp_pos(i)] = (uint16_t) f2h_bits(h[(size_t) blockIdx.y * E + i]);
    tlm_pdl_trigger();
}
// silu(gate) x up as f16 at xp_pos: k_moe_swiglu for k_gemm_fp4. Grid (ceil(F / 256), rows); 256 threads
__global__ void __launch_bounds__(256) k_pf_swiglu_f16(const float * gu, int64_t gu_stride, int F, uint16_t * out) {
    tlm_pdl_wait();
    const int f = (int) (blockIdx.x * 256 + threadIdx.x);
    const float * r = gu + (size_t) blockIdx.y * gu_stride;
    if (f < F) out[(size_t) blockIdx.y * F + xp_pos(f)] = (uint16_t) f2h_bits(k_silu(r[f]) * r[F + f]);
    tlm_pdl_trigger();
}

} // namespace tlm
