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


// ---- v2 (wave 8, after the first 5090 runs): fragments straight from the ring, 8 warps, n-tiles of 8 by width ----
// Same items, epilogues and per-(row, column) independence as k_wq8_tc; what changes is the consumer:
//   - 256 threads (8 warps); a 512-value chunk (16 Q8_0 blocks, 544 bytes a row) per stage, 4 stages; warp w takes
//     blocks 2w, 2w + 1 of each chunk;
//   - each block's 16 rows x 32 codes go from the ring straight into the m16n8k32 A fragment (2-byte loads: Q8_0 blocks
//     are 34 bytes), the tokens' codes straight from the activations into B: no staging copy, no warp barrier;
//   - one mma per 8 token columns that the window has (ceil(n / 8) of 2);
//   - the 8 warps' sums added in warp order. NVIDIA sm_80+ (raw mma.sync) and host emulation only.
constexpr int kTc2Ch = 512, kTc2Blocks = kTc2Ch / 32, kTc2RowBytes = kTc2Blocks * 34, kTc2Stages = 4;
constexpr int kTc2StageBytes = 16 * kTc2RowBytes;
static inline size_t wtc2_smem() { return (size_t) kTc2Stages * kTc2StageBytes; }
// The D2 build (TIERLM_Q4X_DENSE2=1): the same sums in the same order, bit for bit; what changes is when things load, after
// Basalt's dense kernel (rebuild/plan/BASALT_METHODS.md 2a):
//   - 8 stages, one block an SM: 7 chunks (61 KB) requested before the dependent-launch wait, a whole tile of 3,584 numbers
//     (two tiles of 2,048), where 4 stages held 26 KB: a matrix with fewer tiles than SMs (DeltaNet out: 128) used to
//     stream its last 5 of 8 chunks one round trip at a time;
//   - the next kernel is let in once the block has requested its last chunk, not when the grid has ended;
//   - the activations of a chunk are read before the wait for its weights;
//   - a staged row takes 560 bytes, not 544 (an odd number of 16-byte units), so the eight rows a tile load touches lie on
//     different shared-memory banks; odd blocks (4-byte aligned) load in whole words.
template <bool D2> struct Tc2G {
    static constexpr int ST = D2 ? 8 : kTc2Stages, RP = D2 ? kTc2RowBytes + 16 : kTc2RowBytes, SB = 16 * RP;
};
static inline size_t wtc2_d2_smem() { return (size_t) Tc2G<true>::ST * Tc2G<true>::SB; }    // (71,680 bytes: the launch opts in)
static inline bool wtc2_ok(int t, const WgemvEpiArgs & p) {
    if (t != T_Q8_0 || p.nseg < 1 || p.parts < 1 || p.k % p.parts != 0 || (p.k / p.parts) % kTc2Ch != 0) return false;
    for (int i = 0; i < p.nseg; ++i)
        if (p.s[i].row_bytes % 16 != 0 || ((uintptr_t) p.s[i].w) % 16 != 0) return false;
    return true;
}
// split-K slices for a launch, from its shape and the card only (never the window width, so a token's bits don't depend
// on it): the fewest dividing the part's chunks that give at least 4 items an SM, within the workspace (ws_floats)
// (5090, Dec 21: splitting every launch to 4 items an SM made both W = 1 and W = 8 slower, 6.53 vs 5.43 ms plain: items of
// one chunk spent more on the slice round trip than they saved. Now only launches with fewer tiles than SMs split, and
// only while each slice keeps at least 4 chunks.)
static inline int wtc2_split(const WgemvEpiArgs & p, int sms, size_t ws_floats, int tk_max) {
    const int tiles = wepi_tiles(p), nch = p.k / p.parts / kTc2Ch, want = sms > 0 ? sms : 1;
    int ks = 1;
    while (tiles * ks < want && nch % (2 * ks) == 0 && nch / (2 * ks) >= 4 && (size_t) tiles * 2 * ks * 256 <= ws_floats && tiles <= tk_max)
        ks *= 2;
    return ks;
}
static inline int wtc2_blocks(const WgemvEpiArgs & p, int sms) {
    const int ks = p.tc_ks > 1 ? p.tc_ks : 1;
    const int items = wepi_tiles(p) * ks, cap = 2 * (sms > 0 ? sms : 1);
    return items < 1 ? 1 : items < cap ? items : cap;
}
static inline int wtc2_d2_blocks(const WgemvEpiArgs & p, int sms) {
    const int items = wepi_tiles(p), cap = sms > 0 ? sms : 1;
    return items < 1 ? 1 : items < cap ? items : cap;
}

// d += A (16 x 32 int8, rows g / g + 8, k 4c.. and 16 + 4c..) x B (32 x 8, column g): mma.sync m16n8k32 s8
static __device__ __forceinline__ void tc2_mma(int (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2]) {
#if defined(TLM_HOST_EMU)
    static TLM_EMU_TLS uint32_t sa[32][32][4], sb[32][32][2];   // [warp][lane]
    const int lane = tlm_lane(), w = (int) threadIdx.x / 32;
    for (int i = 0; i < 4; ++i) sa[w][lane][i] = a[i];
    sb[w][lane][0] = b[0]; sb[w][lane][1] = b[1];
    ::tlm_emu::warp_sync();
    const int g = lane >> 2, c = lane & 3;
    for (int o = 0; o < 4; ++o) {
        const int row = g + 8 * (o >> 1), col = 2 * c + (o & 1);
        int sum = 0;
        for (int k = 0; k < 32; ++k) {
            const int al = (row & 7) * 4 + (k & 15) / 4, ar = (row >> 3) + 2 * (k >> 4);
            const int bl = col * 4 + (k & 15) / 4, br = k >> 4;
            const int8_t av = (int8_t) (sa[w][al][ar] >> (8 * (k & 3))), bv = (int8_t) (sb[w][bl][br] >> (8 * (k & 3)));
            sum += (int) av * (int) bv;
        }
        d[o] += sum;
    }
    ::tlm_emu::warp_sync();
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
#else
    (void) d; (void) a; (void) b;
#endif
}
// d = A x B: the same tile product from a zero accumulator (the hardware's zero register, no moves in the loop)
static __device__ __forceinline__ void tc2_mma0(int (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2]) {
#if !defined(TLM_HOST_EMU) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "r"(0));
#else
    d[0] = d[1] = d[2] = d[3] = 0;
    tc2_mma(d, a, b);
#endif
}
// item `it` of a launch with ks slices: tile item it / ks, slice it % ks (chunks [slice cpi, (slice + 1) cpi) of its part)
static __device__ __forceinline__ void wtc2_issue(const WgemvEpiArgs & p, uint8_t * st, int it, int jj, int nch, int ks, int rp = kTc2RowBytes) {
    int si, tile, part;
    wtc_item(p, it / ks, si, tile, part);
    const int j = (it % ks) * (nch / ks) + jj;
    const WSeg & s = p.s[si];
    const int64_t off = ((int64_t) part * nch + j) * kTc2RowBytes;
    for (int i = (int) threadIdx.x; i < 16 * (kTc2RowBytes / 16); i += (int) blockDim.x) {
        const int r = i / (kTc2RowBytes / 16), piece = i % (kTc2RowBytes / 16);
        const int row = 16 * tile + r < s.rows ? 16 * tile + r : s.rows - 1;
        tlm_cp_async16(st + r * rp + 16 * piece, s.w + (int64_t) row * s.row_bytes + off + 16 * piece);
    }
}

#if defined(TLM_HOST_EMU) || (defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800)
template <int T, bool D2>
static __device__ __forceinline__ void wtc2_run(const WgemvEpiArgs & p) {        // (k_wq8_tc2's block; attn_in.cuh's too)
    static_assert(T == T_Q8_0, "k_wq8_tc2 reads Q8_0");
    constexpr int ST = Tc2G<D2>::ST, RP = Tc2G<D2>::RP, SB = Tc2G<D2>::SB;
    TLM_DYN_SMEM(uint8_t, ring);
    TLM_SHARED float red[8][16][kWinMax];
    const int lane = tlm_lane(), wid = (int) threadIdx.x / TLM_WS, g = lane >> 2, c = lane & 3;
    TLM_SHARED int last;
    const int ks = !D2 && p.tc_ks > 1 && p.tc_ws ? p.tc_ks : 1;
    const int items = wepi_tiles(p) * ks, G = (int) gridDim.x;
    const int nch = p.k / p.parts / kTc2Ch, cpi = nch / ks;          // chunks a part, chunks an item
    const int mine = (int) blockIdx.x < items ? (items - 1 - (int) blockIdx.x) / G + 1 : 0;
    const int Q = mine * cpi;
    for (int q = 0; q < ST - 1; ++q) {
        if (q < Q) wtc2_issue(p, ring + (q % ST) * SB, (int) blockIdx.x + (q / cpi) * G, q % cpi, nch, ks, RP);
        tlm_cp_async_commit();
    }
    tlm_pdl_wait();
    if (D2 && Q < ST) tlm_pdl_trigger();            // (everything this block reads is on its way)
    const int n = win_n(p.n_dev), nt = (n + 7) / 8;
    // the token columns this thread feeds into B (column g of n-tile t) and reads in C (columns 2c, 2c + 1 of tile t)
    const A8g * xb0 = p.x + (size_t) (g < n ? g : 0) * p.x_stride;
    const A8g * xb1 = p.x + (size_t) (g + 8 < n ? g + 8 : 0) * p.x_stride;
    float acc[2][4];
#pragma unroll
    for (int t = 0; t < 2; ++t) acc[t][0] = acc[t][1] = acc[t][2] = acc[t][3] = 0.0f;
    for (int q = 0; q < Q; ++q) {
        const int it = (int) blockIdx.x + (q / cpi) * G, ti = it / ks, sl = it % ks, jj = q % cpi;
        const int j = sl * cpi + jj;                                    // the chunk within the part
        const int part = ti % p.parts;
        uint32_t xw[2][2][2];                       // (D2) the chunk's activations, read while its weights land: [block][n-tile]
        float xd[2][2][2];
        if constexpr (D2) {
#pragma unroll
            for (int bi = 0; bi < 2; ++bi) {
                const int u = (part * nch + j) * kTc2Blocks + 2 * wid + bi;
#pragma unroll
                for (int t = 0; t < 2; ++t) {
                    xw[bi][t][0] = xw[bi][t][1] = 0u;
                    xd[bi][t][0] = xd[bi][t][1] = 0.0f;
                    if (t < nt) {
                        const A8g & xa = (t == 0 ? xb0 : xb1)[u];
                        const int c0 = 8 * t + 2 * c;
                        xw[bi][t][0] = *(const uint32_t *) (xa.q + 4 * c); xw[bi][t][1] = *(const uint32_t *) (xa.q + 16 + 4 * c);
                        if (c0 < n) xd[bi][t][0] = p.x[(size_t) c0 * p.x_stride + u].d;
                        if (c0 + 1 < n) xd[bi][t][1] = p.x[(size_t) (c0 + 1) * p.x_stride + u].d;
                    }
                }
            }
        }
        tlm_cp_async_wait<ST - 2>();
        __syncthreads();
        {
            const int qn = q + ST - 1;
            if (qn < Q) wtc2_issue(p, ring + (qn % ST) * SB, (int) blockIdx.x + (qn / cpi) * G, qn % cpi, nch, ks, RP);
            tlm_cp_async_commit();
            if (D2 && qn == Q - 1) tlm_pdl_trigger();
        }
        const uint8_t * st = ring + (q % ST) * SB;
#pragma unroll
        for (int bi = 0; bi < 2; ++bi) {
            const int bb = 2 * wid + bi;
            const int u = (part * nch + j) * kTc2Blocks + bb;
            const uint8_t * r0 = st + g * RP + 34 * bb, * r1 = r0 + 8 * RP;
            uint32_t a[4];
            if (D2 && bi == 1) {                    // (an odd block's codes start on a 4-byte boundary)
                a[0] = *(const uint32_t *) (r0 + 2 + 4 * c); a[1] = *(const uint32_t *) (r1 + 2 + 4 * c);
                a[2] = *(const uint32_t *) (r0 + 18 + 4 * c); a[3] = *(const uint32_t *) (r1 + 18 + 4 * c);
            } else {
                a[0] = ld32a2(r0 + 2 + 4 * c); a[1] = ld32a2(r1 + 2 + 4 * c); a[2] = ld32a2(r0 + 18 + 4 * c); a[3] = ld32a2(r1 + 18 + 4 * c);
            }
            const float dw0 = h2f_d(ld16(r0)), dw1 = h2f_d(ld16(r1));
#pragma unroll
            for (int t = 0; t < 2; ++t) {
                if constexpr (D2) {
                    if (t < nt) {
                        int d[4];
                        tc2_mma0(d, a, xw[bi][t]);
                        acc[t][0] = tlm_fma(dw0 * xd[bi][t][0], (float) d[0], acc[t][0]);
                        acc[t][1] = tlm_fma(dw0 * xd[bi][t][1], (float) d[1], acc[t][1]);
                        acc[t][2] = tlm_fma(dw1 * xd[bi][t][0], (float) d[2], acc[t][2]);
                        acc[t][3] = tlm_fma(dw1 * xd[bi][t][1], (float) d[3], acc[t][3]);
                    }
                } else if (t < nt) {
                    const A8g & xa = (t == 0 ? xb0 : xb1)[u];
                    const uint32_t b[2] = {*(const uint32_t *) (xa.q + 4 * c), *(const uint32_t *) (xa.q + 16 + 4 * c)};
                    int d[4] = {0, 0, 0, 0};
                    tc2_mma(d, a, b);
                    const int c0 = 8 * t + 2 * c, c1 = c0 + 1;
                    const float da0 = c0 < n ? p.x[(size_t) c0 * p.x_stride + u].d : 0.0f;
                    const float da1 = c1 < n ? p.x[(size_t) c1 * p.x_stride + u].d : 0.0f;
                    acc[t][0] = tlm_fma(dw0 * da0, (float) d[0], acc[t][0]);
                    acc[t][1] = tlm_fma(dw0 * da1, (float) d[1], acc[t][1]);
                    acc[t][2] = tlm_fma(dw1 * da0, (float) d[2], acc[t][2]);
                    acc[t][3] = tlm_fma(dw1 * da1, (float) d[3], acc[t][3]);
                }
            }
        }
        if (jj == cpi - 1) {                        // the item's last chunk: the warps' sums in order, then the slices'
#pragma unroll
            for (int t = 0; t < 2; ++t) {
                red[wid][g][8 * t + 2 * c] = acc[t][0]; red[wid][g][8 * t + 2 * c + 1] = acc[t][1];
                red[wid][g + 8][8 * t + 2 * c] = acc[t][2]; red[wid][g + 8][8 * t + 2 * c + 1] = acc[t][3];
                acc[t][0] = acc[t][1] = acc[t][2] = acc[t][3] = 0.0f;
            }
            __syncthreads();
            int si, tile, pt;
            wtc_item(p, ti, si, tile, pt);
            const WSeg & s = p.s[si];
            if (ks == 1) {
                for (int r = 2 * wid; r < 2 * wid + 2; ++r) {
                    float v = 0.0f;
                    if (lane < kWinMax)
                        for (int w = 0; w < 8; ++w) v += red[w][r][lane];
                    if (16 * tile + r < s.rows) we_store(p, s, 16 * tile + r, part, v, n);
                }
            } else {
                // this slice's sums to the workspace; the tile's last slice to finish adds them in slice order
                float * wsl = p.tc_ws + ((size_t) ti * ks + sl) * 256;
                for (int i = (int) threadIdx.x; i < 256; i += (int) blockDim.x) {
                    float v = 0.0f;
                    for (int w = 0; w < 8; ++w) v += red[w][i / 16][i % 16];
                    wsl[i] = v;
                }
                __threadfence();
                __syncthreads();
                if (threadIdx.x == 0) {
                    last = atomicAdd(p.tc_tk + ti, 1) == ks - 1;
                    if (last) p.tc_tk[ti] = 0;
                }
                __syncthreads();
                if (last) {
                    __threadfence();
                    const volatile float * wt = p.tc_ws + (size_t) ti * ks * 256;
                    for (int r = 2 * wid; r < 2 * wid + 2; ++r) {
                        float v = 0.0f;
                        if (lane < kWinMax)
                            for (int q2 = 0; q2 < ks; ++q2) v += wt[q2 * 256 + r * 16 + lane];
                        if (16 * tile + r < s.rows) we_store(p, s, 16 * tile + r, part, v, n);
                    }
                }
            }
        }
    }
    tlm_cp_async_wait<0>();
    if (!D2) tlm_pdl_trigger();
}
#endif
template <int T, bool D2 = false>
__global__ void TLM_LB1(256) k_wq8_tc2(const WgemvEpiArgs p) {
#if defined(TLM_HOST_EMU) || (defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800)
    wtc2_run<T, D2>(p);
#endif
}

#if defined(TLM_HOST_EMU)
static inline bool wtc_emu(const WgemvEpiArgs & p, int blocks) {
    if (!wtc_ok(T_Q8_0, p)) return false;
    ::tlm_emu::launch(::tlm_emu::dim(blocks), ::tlm_emu::dim(128), wtc_smem(), [&] { k_wq8_tc<T_Q8_0>(p); });
    return true;
}
static inline bool wtc2_d2_emu(const WgemvEpiArgs & p, int blocks) {
    if (!wtc2_ok(T_Q8_0, p)) return false;
    ::tlm_emu::launch(::tlm_emu::dim(blocks), ::tlm_emu::dim(256), wtc2_d2_smem(), [&] { k_wq8_tc2<T_Q8_0, true>(p); });
    return true;
}
static inline bool wtc2_emu(const WgemvEpiArgs & p, int blocks) {
    if (!wtc2_ok(T_Q8_0, p)) return false;
    ::tlm_emu::launch(::tlm_emu::dim(blocks), ::tlm_emu::dim(256), wtc2_smem(), [&] { k_wq8_tc2<T_Q8_0>(p); });
    return true;
}
#endif

} // namespace tlm
