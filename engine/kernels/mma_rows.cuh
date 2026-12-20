// tierlm engine, kernel library tier T: 16 weight rows x up to 16 token columns on the int8 tensor cores (gpu.h's tile
// product: mma.sync on sm_75 / sm_80+, WMMA on gfx11 / gfx12; host emulation runs the reference tile).
//
// One warp, unit (32 numbers of K) by unit:
//   - lane l decodes row l % 16, half l / 16 of the unit into wdot.cuh's shared form (16 int8 codes, d, m) and writes the
//     codes into tile A_h (16 rows x 32 K) at K 16h..16h+15; the other half of each tile stays 0, so tile A_h's integer
//     dot with the whole activation unit is exactly half h's dot
//   - the tokens' 8-bit units (32 codes each) form tile B (token c = row c; tokens >= m are zero)
//   - two tile products give the integer dots of both halves for all 16 x 16 (row, token) pairs; each is scaled after
//     the dot as the P tier does it (d_w d_a idot + m_w s_a, half 0 then half 1), into float sums per pair
// so every weight format the P tier reads works here unchanged, with its per-16 scales. Half of each product is zeros:
// the decode, not the tensor cores, is the limit at these sizes.
//
// A pair's sum depends only on its row and its token, in a fixed order: results are identical whatever m is and
// whichever tokens share the tile.
#pragma once
#include "kcommon.cuh"

namespace tlm {

static __device__ __forceinline__ void tlm_warp_barrier() {
#if defined(TLM_HOST_EMU)
    ::tlm_emu::warp_sync();
#elif defined(TLM_HIP)
    __builtin_amdgcn_fence(__ATOMIC_SEQ_CST, "wavefront");
    __builtin_amdgcn_wave_barrier();
#else
    __syncwarp();
#endif
}

constexpr int kMmaLd = 32;                          // bytes a tile row in shared memory

// A warp's shared memory: two A tiles, one B tile, the unit's scales
struct __align__(16) MmaWarpSmem {
    int8_t a[2][16 * kMmaLd];
    int8_t b[16 * kMmaLd];
    float dw[2][16], mw[2][16];                     // per half, per row
    float da[16], s0[16], s1[16];                   // per token
};

// Kernels built on this keep their bodies under #if defined(TLM_HAS_MMA_I8): empty on targets without int8 tiles (and in
// nvcc's host pass); the host picks tier T only where the card has them.
#if defined(TLM_HAS_MMA_I8)
// out[c * ostride + r] (c < m, r < 16) = row r . token c over units [u0, u1) of rows w0 + r * rb. Rows >= nrows read row
// nrows - 1 again (a matrix's last, short tile never reads past its end; those results are the caller's to drop).
// x + coff[c]: token c's 8-bit blocks (block u meets unit u). Every lane of the warp calls it.
template <int T>
static __device__ __forceinline__ void mma_rows16(const uint8_t * w0, int64_t rb, int nrows, int u0, int u1, const A8g * x, const int * coff, int m,
                                                  const Tabs & t, MmaWarpSmem & sm, float * out, int ostride) {
    const int lane = tlm_lane();
    float acc[TLM_MMA_C_N];
#pragma unroll
    for (int i = 0; i < TLM_MMA_C_N; ++i) acc[i] = 0.0f;
    {                                               // the tiles' zero halves (never written again)
        int * a = (int *) &sm.a[0][0];
        for (int i = lane; i < 2 * 16 * kMmaLd / 4; i += TLM_WS) a[i] = 0;
    }
    const int row = lane & 15, h = lane >> 4;
    const uint8_t * wr = w0 + (int64_t) (row < nrows ? row : nrows - 1) * rb;
    const int c = lane >> 1, piece = lane & 1;
    int xo = 0;
#pragma unroll
    for (int cc = 0; cc < kWinMax; ++cc) if (cc == c) xo = coff[cc];
    tlm_warp_barrier();
    for (int u = u0; u < u1; ++u) {
        {
            const Dq w = W<T>::dq(wr + (size_t) (u / W<T>::UPB) * W<T>::BYTES, u % W<T>::UPB, h, t);
            int * dst = (int *) &sm.a[h][row * kMmaLd + 16 * h];
            dst[0] = w.q[0]; dst[1] = w.q[1]; dst[2] = w.q[2]; dst[3] = w.q[3];
            sm.dw[h][row] = w.d; sm.mw[h][row] = w.m;
        }
        {
            int4 v{0, 0, 0, 0};
            float d = 0.0f, s0 = 0.0f, s1 = 0.0f;
            if (c < m) {
                const A8g & a = x[xo + u];
                v = a_q(a, piece);
                d = a.d; s0 = a.s0; s1 = a.s1;
            }
            *(int4 *) &sm.b[c * kMmaLd + 16 * piece] = v;
            if (piece == 0) { sm.da[c] = d; sm.s0[c] = s0; sm.s1[c] = s1; }
        }
        tlm_warp_barrier();
#if defined(TLM_HOST_EMU)
        if (lane == 0) {                            // (the emulated tile is whole in every lane: one lane computes it)
#else
        {
#endif
        tlm_mma_a fa0, fa1;
        tlm_mma_b fb;
        tlm_mma_c c0, c1;
        tlm_mma_zero(c0);
        tlm_mma_zero(c1);
        tlm_mma_load_a(fa0, sm.a[0], kMmaLd);
        tlm_mma_load_a(fa1, sm.a[1], kMmaLd);
        tlm_mma_load_b(fb, sm.b, kMmaLd);
        tlm_mma(c0, fa0, fb);
        tlm_mma(c1, fa1, fb);
#pragma unroll
        for (int i = 0; i < TLM_MMA_C_N; ++i) {
            int r, col;
            tlm_mma_c_at(i, r, col);
            const float da = sm.da[col];
            acc[i] = tlm_fma(sm.dw[0][r] * da, (float) tlm_mma_c_get(c0, i), acc[i]);
            if (W<T>::OFF) acc[i] = tlm_fma(sm.mw[0][r], sm.s0[col], acc[i]);
            acc[i] = tlm_fma(sm.dw[1][r] * da, (float) tlm_mma_c_get(c1, i), acc[i]);
            if (W<T>::OFF) acc[i] = tlm_fma(sm.mw[1][r], sm.s1[col], acc[i]);
        }
        }
        tlm_warp_barrier();                         // (before the next unit overwrites the tiles)
    }
#if defined(TLM_HOST_EMU)
    if (lane == 0)
#endif
#pragma unroll
    for (int i = 0; i < TLM_MMA_C_N; ++i) {
        int r, col;
        tlm_mma_c_at(i, r, col);
        if (col < m) out[col * ostride + r] = acc[i];
    }
    tlm_warp_barrier();
}
#endif // TLM_HAS_MMA_I8

} // namespace tlm
