// tierlm engine, kernel library tier T: the dense window product on the int8 tensor cores, streaming Q8_0 weights through
// a shared-memory ring (wave 8; the default for Q8_0 products on cards with int8 tiles).
//
//     y[c][row] = epilogue(scale * sum_k W[row][k] x[c][k])     c < n (1..16), W in Q8_0 as the file / bf16_q8 has it
//
// How:
//   - A work item is a 16-row tile of one of up to 4 matrices (one launch, wgemv_epi.cuh's segments and epilogues), over
//     one split-K part. The grid is persistent: block b takes items b, b + G, ...
//   - Each item's K runs in chunks of 256 values (8 Q8_0 blocks = 272 bytes a row). The block streams its items' chunks
//     as one sequence through kTcStages stages of shared memory with 16-byte async copies (cp.async on sm_80+), issued
//     kTcStages - 1 chunks ahead across item boundaries; the first ones before the dependent-launch wait (weights are
//     constant, so they load while the kernel before still runs).
//   - In a chunk, warp w takes blocks 2w, 2w + 1. Per block: the 16 rows' 32 codes and the n columns' 32 activation
//     codes go to the warp's tiles, one 16 x 16 x 32 int8 tile product gives every (row, column) integer dot exactly,
//     and each is scaled after the dot (d_w d_a idot) into float sums, block after block.
//   - The four warps' sums of an item are added in warp order, then wgemv_epi's epilogue runs (lane c: column c).
//
// A (row, column) sum's operations depend only on its row, its column's data and the matrix shape, never on n or on the
// other columns: a token's outputs are bit-identical at every window width (tests/wtc_emu.cpp). They are not tier P's
// bits (another summation order; same accuracy class: exact integer dots, f32 scaling) and are checked against a double
// reference instead.
//
// Takes a launch only if every segment is Q8_0 with rows on 16-byte boundaries (row bytes a multiple of 16) and each part
// spans whole 256-value chunks: wtc_ok(). Other shapes / formats: tier P.
#pragma once
#include "wgemv_epi.cuh"

namespace tlm {

constexpr int kTcCh = 256;                          // values a chunk
constexpr int kTcBlocks = kTcCh / 32;               // Q8_0 blocks a chunk
constexpr int kTcRowBytes = kTcBlocks * 34;         // 272 bytes a row a chunk
constexpr int kTcPitch = kTcRowBytes;               // a row's bytes in a stage
constexpr int kTcStages = 8;
constexpr int kTcStageBytes = 16 * kTcPitch;
static inline size_t wtc_smem() { return (size_t) kTcStages * kTcStageBytes; }

static inline bool wtc_ok(int t, const WgemvEpiArgs & p) {
    if (t != T_Q8_0 || p.nseg < 1 || p.parts < 1 || p.k % p.parts != 0 || (p.k / p.parts) % kTcCh != 0) return false;
    for (int i = 0; i < p.nseg; ++i)
        if (p.s[i].row_bytes % 16 != 0 || ((uintptr_t) p.s[i].w) % 16 != 0) return false;
    return true;
}
// blocks for a launch: one wave at most (sms: the card's SMs / CUs)
static inline int wtc_blocks(const WgemvEpiArgs & p, int sms) {
    const int items = wepi_tiles(p);
    const int cap = 2 * (sms > 0 ? sms : 1);
    return items < 1 ? 1 : items < cap ? items : cap;
}

struct __align__(16) TcWarp {
    int8_t a[16 * 32];                              // 16 rows x 32 codes
    int8_t b[16 * 32];                              // 16 columns x 32 codes (columns >= n: 0)
    float dw[16], da[16];
};

// the segment, tile and part of item `it`
static __device__ __forceinline__ void wtc_item(const WgemvEpiArgs & p, int it, int & si, int & tile, int & part) {
    part = it % p.parts;
    tile = it / p.parts;
    si = 0;
    while (si + 1 < p.nseg && tile >= (p.s[si].rows + 15) / 16) { tile -= (p.s[si].rows + 15) / 16; ++si; }
}
// chunk j of item `it` into stage buffer st (every thread of the block takes part; rows past a matrix's end read its last)
static __device__ __forceinline__ void wtc_issue(const WgemvEpiArgs & p, uint8_t * st, int it, int j, int nch) {
    int si, tile, part;
    wtc_item(p, it, si, tile, part);
    const WSeg & s = p.s[si];
    const int64_t off = ((int64_t) part * nch + j) * kTcRowBytes;
    for (int i = (int) threadIdx.x; i < 16 * (kTcRowBytes / 16); i += (int) blockDim.x) {
        const int r = i / (kTcRowBytes / 16), piece = i % (kTcRowBytes / 16);
        const int row = 16 * tile + r < s.rows ? 16 * tile + r : s.rows - 1;
        tlm_cp_async16(st + r * kTcPitch + 16 * piece, s.w + (int64_t) row * s.row_bytes + off + 16 * piece);
    }
}

// Block: 4 warps (128 threads); grid: wtc_blocks; dynamic shared memory wtc_smem().
template <int T>
__global__ void TLM_LB1(128) k_wq8_tc(const WgemvEpiArgs p) {
#if defined(TLM_HAS_MMA_I8)
    static_assert(T == T_Q8_0, "k_wq8_tc reads Q8_0");
    TLM_DYN_SMEM(uint8_t, ring);
    TLM_SHARED TcWarp ws[4];
    TLM_SHARED float red[4][16][kWinMax];
    const int lane = tlm_lane(), wid = (int) threadIdx.x / TLM_WS;
    const int items = wepi_tiles(p), G = (int) gridDim.x;
    const int nch = p.k / p.parts / kTcCh;
    const int mine = (int) blockIdx.x < items ? (items - 1 - (int) blockIdx.x) / G + 1 : 0;
    const int Q = mine * nch;
    for (int q = 0; q < kTcStages - 1; ++q) {       // the first chunks: before the wait (weights only)
        if (q < Q) wtc_issue(p, ring + (q % kTcStages) * kTcStageBytes, (int) blockIdx.x + (q / nch) * G, q % nch, nch);
        tlm_cp_async_commit();
    }
    tlm_pdl_wait();
    const int n = win_n(p.n_dev);
    const int arow = lane & 15, ahalf = lane >> 4;  // A staging: row, 16-code half
    const int bcol = lane >> 1, bpiece = lane & 1;  // B staging: column, 16-code half
    const int xo = bcol * p.x_stride;
    TcWarp & w = ws[wid];
    float acc[TLM_MMA_C_N];
#pragma unroll
    for (int i = 0; i < TLM_MMA_C_N; ++i) acc[i] = 0.0f;
    for (int q = 0; q < Q; ++q) {
        tlm_cp_async_wait<kTcStages - 2>();
        __syncthreads();                            // chunk q landed for everyone; chunk q - 1's stage is free
        {
            const int qn = q + kTcStages - 1;
            if (qn < Q) wtc_issue(p, ring + (qn % kTcStages) * kTcStageBytes, (int) blockIdx.x + (qn / nch) * G, qn % nch, nch);
            tlm_cp_async_commit();
        }
        const int it = (int) blockIdx.x + (q / nch) * G, j = q % nch;
        const int part = it % p.parts;
        const uint8_t * st = ring + (q % kTcStages) * kTcStageBytes;
        for (int bb = 2 * wid; bb < 2 * wid + 2; ++bb) {
            const int u = (part * nch + j) * kTcBlocks + bb;            // the block's index along the row (= activation block)
            {
                const uint8_t * src = st + arow * kTcPitch + 34 * bb;
                int4 v;
                v.x = (int) ld32a2(src + 2 + 16 * ahalf); v.y = (int) ld32a2(src + 6 + 16 * ahalf);
                v.z = (int) ld32a2(src + 10 + 16 * ahalf); v.w = (int) ld32a2(src + 14 + 16 * ahalf);
                *(int4 *) &w.a[arow * 32 + 16 * ahalf] = v;
                if (ahalf == 0) w.dw[arow] = h2f_d(ld16(src));
            }
            {
                int4 v{0, 0, 0, 0};
                float d = 0.0f;
                if (bcol < n) {
                    const A8g & a = p.x[xo + u];
                    v = a_q(a, bpiece);
                    d = a.d;
                }
                *(int4 *) &w.b[bcol * 32 + 16 * bpiece] = v;
                if (bpiece == 0) w.da[bcol] = d;
            }
            tlm_warp_barrier();
#if defined(TLM_HOST_EMU)
            if (lane == 0)                          // (the emulated tile is whole in every lane: one lane computes it)
#endif
            {
                tlm_mma_a fa;
                tlm_mma_b fb;
                tlm_mma_c c;
                tlm_mma_zero(c);
                tlm_mma_load_a(fa, w.a, 32);
                tlm_mma_load_b(fb, w.b, 32);
                tlm_mma(c, fa, fb);
#pragma unroll
                for (int i = 0; i < TLM_MMA_C_N; ++i) {
                    int r, col;
                    tlm_mma_c_at(i, r, col);
                    acc[i] = tlm_fma(w.dw[r] * w.da[col], (float) tlm_mma_c_get(c, i), acc[i]);
                }
            }
            tlm_warp_barrier();                     // (before the next block overwrites the tiles)
        }
        if (j == nch - 1) {                         // the item's last chunk: the warps' sums in order, the epilogue
#if defined(TLM_HOST_EMU)
            if (lane == 0)
#endif
#pragma unroll
            for (int i = 0; i < TLM_MMA_C_N; ++i) {
                int r, col;
                tlm_mma_c_at(i, r, col);
                red[wid][r][col] = acc[i];
                acc[i] = 0.0f;
            }
            __syncthreads();
            int si, tile, pt;
            wtc_item(p, it, si, tile, pt);
            const WSeg & s = p.s[si];
            for (int r = 4 * wid; r < 4 * wid + 4; ++r) {
                const float v = lane < kWinMax ? ((red[0][r][lane] + red[1][r][lane]) + red[2][r][lane]) + red[3][r][lane] : 0.0f;
                if (16 * tile + r < s.rows) we_store(p, s, 16 * tile + r, part, v, n);
            }
        }
    }
    tlm_cp_async_wait<0>();
    tlm_pdl_trigger();
#endif
}

#if defined(TLM_HOST_EMU)
static inline bool wtc_emu(const WgemvEpiArgs & p, int blocks) {
    if (!wtc_ok(T_Q8_0, p)) return false;
    ::tlm_emu::launch(::tlm_emu::dim(blocks), ::tlm_emu::dim(128), wtc_smem(), [&] { k_wq8_tc<T_Q8_0>(p); });
    return true;
}
#endif

} // namespace tlm
