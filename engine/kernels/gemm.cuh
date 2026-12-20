// tierlm engine, kernel library: the prompt-reading (prefill) matrix product, tiers P / T / B (compartment 5).
//
//     y[j][row] = scale_e * sum_k W_e[row][k] * x[j][k]       for prompt columns j (64 to 4,096 tokens), every row
//
// W: one GGUF weight matrix in any format engine/quant.h reads (block formats through wdot.cuh's shared form Dq; F32 /
// F16 / BF16 / F8_E4M3 as floats). x: 8-bit activation blocks (A8g, one scale per 32 numbers), the same rounding the
// decode kernels use, so a prompt read here and the same tokens read by the window kernels differ only in summation
// order (see "Precision" below).
//
// Tiles. A block owns 64 weight rows x BN token columns (BN = 32, 64 or 128) and walks K one unit (32 numbers) at a time:
//   - every thread decodes one half unit (row tid % 64, half tid / 64) into 16 int8 codes + d + m (wdot.cuh's Dq) and
//     writes the codes to the shared A tile; the BN tokens' 8-bit blocks (48 bytes each: codes, d, half sums) are copied
//     whole to the shared B tile with 16-byte async copies (cp.async on sm_80+, plain copies elsewhere)
//   - double-buffered: the next unit's weight loads and activation copies are issued before the current unit's products,
//     one barrier a unit
//   - tier T: warp w multiplies rows 16w..16w+15 by every 16-token tile on the int8 tensor cores (gpu.h tlm_mma:
//     mma.sync on sm_75 / sm_80+, WMMA on gfx11 / gfx12); tier P: the same tiles with dp4a, 4 rows x BN/8 tokens a thread
//   - the integer dots are scaled after the dot, as the decode tier does: acc += d_a (d_w i) (+ m_w s_a). Formats whose
//     scale changes every 16 numbers (NVFP4, Q6_K, Q2_K, Q3_K, IQ2_XS, IQ2_S, IQ1_M: Split16) keep the two halves in two
//     A tiles whose other half is zero, so each half's integer dot gets its own scale; the rest take one 32-wide product.
//     Integers become floats by the exponent trick (exact below 2^22; a unit's dot is below 32 * 127 * 127), so the
//     epilogue avoids the quarter-rate int-to-float convert.
// P and T compute the same integers and apply the same epilogue in the same order: their outputs are bit-identical
// (tests/gemm_emu.cpp checks it), which keeps P the parity baseline.
//
// Tier B (sm_120): the same kernel with BN = 128 (more reuse of each decoded weight), and PDL (gpu.h): the first unit's
// weights are decoded before the dependency wait, since weights never change. No FP8 / FP4 tensor-core path: with 8-bit
// activations the int8 tiles are exact and run at the FP8 rate on sm_120; FP8 activations would lose 4 bits for nothing,
// and NVFP4's block-scaled FP4 MMA needs FP4 activations (W4A4), which Basalt measured at KLD 0.0611 against 0.0537 on long
// prompt reads (R: basalt docs/precision/qwen4-35b-a3b.md "Activations"). W4A4 stays out until tierlm measures it
// itself (tests/gemm_perf_model.md, "Tier B").
//
// Grouped use (prefill_moe.cuh): a tile list (expert, first packed column, columns) replaces the dense column tiling, the
// expert picks the weight matrix and its scale, and an index list gathers the input columns (token ids). Output columns
// are packed positions. Tiles never share an output column, and each output is one fixed sequence of operations.
//
// Precision: per output, one float sum over units in K order of exact integer dots times scales. The decode window
// product sums the same terms lane-strided and then reduces across the warp, so the two agree to float rounding of the
// sum (about 1e-6 of the sum of |terms|), not bit for bit.
#pragma once
#include "mma_rows.cuh"

namespace tlm {

constexpr int kGemmBM = 64;                         // weight rows a block
constexpr int kGemmThreads = 128;                   // 4 warps (BN 32 / 64); BN 128: 8 warps (two column halves)
static constexpr int gemm_threads(int bn) { return bn == 128 ? 256 : 128; }
template <int T> struct Split16 {
    static constexpr bool v = T == T_NVFP4 || T == T_Q6_K || T == T_Q2_K || T == T_Q3_K || T == T_IQ2_XS || T == T_IQ2_S || T == T_IQ1_M;
};

// Tier T's resident blocks an SM the register allocation is held to (BN 32 / 64, 128 threads): 4 (128 registers a
// thread, 16 warps) for formats with one scale a unit, 3 (168) for those with two or an offset, 2 for Q2_K (both); BN 128
// (256 threads) half of that, at least 1. Without the bound the compiler spends registers preloading every tile's scales
// and halves the warps that hide the decode's loads. Tier P: no bound.
template <int T> struct GemmOcc {
    static constexpr int v = T == T_Q2_K ? 2 : (Split16<T>::v || W<T>::OFF) ? 3 : 4;
};
#if defined(TLM_HIP) || defined(TLM_HOST_EMU)
#define TLM_GEMM_BOUNDS(T, BN, MMA) __launch_bounds__(gemm_threads(BN))
#else
#define TLM_GEMM_BOUNDS(T, BN, MMA) __launch_bounds__(gemm_threads(BN), !(MMA) ? 1 : BN == 128 ? (GemmOcc<T>::v == 4 ? 2 : 1) : GemmOcc<T>::v)
#endif
#if defined(TLM_MMA_C_N)
constexpr int kGemmCN = TLM_MMA_C_N;                // accumulators a lane holds per 16 x 16 tile
#else
constexpr int kGemmCN = 8;                          // (host pass of a CUDA / HIP build: the tile code is left out)
#endif
constexpr int kGemmLd = 48;                         // bytes a shared tile row: 16-byte aligned, conflict-free fragment loads


struct GemmArgs {
    const uint8_t * w; int64_t row_bytes, exp_bytes;    // weights; expert e's matrix at w + e * exp_bytes
    int M, K;                                           // rows; numbers a row (a multiple of 32 and of the block)
    const A8g * x; int x_stride;                        // input column i's blocks at x + i * x_stride
    const int * in_idx;                                 // packed column -> input column (null: the same)
    float * y; int64_t y_stride;                        // packed column j's output at y + j * y_stride + row
    float scale; const float * exp_scale;               // tensor scale; times exp_scale[e] when given
    int N;                                              // dense: columns (tile t = columns t*BN..)
    const int * t_exp, * t_p0, * t_n, * ntiles;         // grouped: per tile expert, first packed column, columns; count
};

// exact int -> float for |i| < 2^22: plant i in a float's mantissa and subtract the bias (full-rate integer add and float
// subtract, not the convert unit)
static __device__ __forceinline__ float i2f_exact(int i) {
    const int b = i + 0x4B400000;
    float f;
    memcpy(&f, &b, 4);                              // (a register move on the GPU)
    return f - 12582912.0f;
}

// The epilogue of one (row, column) pair for one unit; SPLIT: two half dots (i0, i1) with their own scales
template <bool SPLIT, bool OFF>
static __device__ __forceinline__ float gemm_epi(float acc, int i0, int i1, float dw0, float dw1, float mw0, float mw1, float da, float s0, float s1) {
    if (SPLIT) {
        acc = tlm_fma(da, tlm_fma(dw1, i2f_exact(i1), dw0 * i2f_exact(i0)), acc);
        if (OFF) { acc = tlm_fma(mw0, s0, acc); acc = tlm_fma(mw1, s1, acc); }
    } else {
        acc = tlm_fma(da, dw0 * i2f_exact(i0), acc);
        if (OFF) acc = tlm_fma(mw0, s0 + s1, acc);
    }
    return acc;
}

template <int BN>
struct __align__(16) GemmSmem {
    int8_t a[2][2][kGemmBM * kGemmLd];              // [buffer][half tile][row]: codes in bytes 16h..16h+15 (split) or 0..31
    int8_t b[2][BN * kGemmLd];                      // [buffer][token]: the token's A8g (48 bytes)
    float dw[2][2][kGemmBM], mw[2][2][kGemmBM];     // [buffer][half][row]
};

// the block's tile: expert, first packed column, columns (0: nothing to do)
static __device__ __forceinline__ void gemm_tile(const GemmArgs & p, int bn, int & e, int & p0, int & nt) {
    const int t = (int) blockIdx.x;
    if (!p.t_exp) { e = 0; p0 = t * bn; nt = p.N - p0 < bn ? p.N - p0 : bn; return; }
    if (t >= *p.ntiles) { e = 0; p0 = 0; nt = 0; return; }
    e = p.t_exp[t]; p0 = p.t_p0[t]; nt = p.t_n[t];
}

// Grid (column tiles: ceil(N / BN) dense, or the grouped bound; ceil(M / 64)); gemm_threads(BN) threads; dynamic shared memory
// gemm_smem(T) (the code book of an IQ format, else 0).
template <int T, int BN, bool MMA>
__global__ void TLM_GEMM_BOUNDS(T, BN, MMA) k_gemm(const GemmArgs p) {
    static_assert(!IsFloat<T>::v, "float weights: k_gemm_f");
    static_assert(BN == 32 || BN == 64 || BN == 128, "BN");
    constexpr bool SPLIT = Split16<T>::v, OFF = W<T>::OFF;
    constexpr int NT = gemm_threads(BN);
    constexpr int NJ = BN / 16 < 4 ? BN / 16 : 4;   // 16-token tiles a warp
    TLM_SHARED GemmSmem<BN> sm;
    TLM_DYN_SMEM(uint32_t, dsm);
    int e, p0, nt;
    gemm_tile(p, BN, e, p0, nt);
    if (nt <= 0) return;                            // (the whole block)
    const Tabs tb = tabs_setup<T>(dsm);
    const int tid = (int) threadIdx.x, lane = tlm_lane(), wid = tid / TLM_WS % 4, jh = NT == 128 ? 0 : tid / TLM_WS / 4;   // row group, column half
    const int r0 = (int) blockIdx.y * kGemmBM;
    const uint8_t * wm = p.w + (int64_t) e * p.exp_bytes;
    const float scale = p.exp_scale ? p.scale * p.exp_scale[e] : p.scale;
    const int nu = p.K / 32;
    // decode duty: row dr, half dh
    const int dr = tid % kGemmBM, dh = tid / kGemmBM;
    const uint8_t * wrow = wm + (int64_t) (r0 + dr < p.M ? r0 + dr : p.M - 1) * p.row_bytes;
    if (SPLIT)                                      // the half tiles' zero halves, never written again
        for (int i = tid; i < 2 * 2 * kGemmBM; i += NT) {
            const int buf = i / (2 * kGemmBM), h = i / kGemmBM % 2, row = i % kGemmBM;
            *(int4 *) &sm.a[buf][h][row * kGemmLd + 16 * (1 - h)] = int4{0, 0, 0, 0};
        }
    // activation duty: 16-byte pieces (token, piece 0..2) tid, tid + NT, ...
    constexpr int NX = (3 * BN + NT - 1) / NT;
    const A8g * xcol[NX];
#pragma unroll
    for (int k = 0; k < NX; ++k) {
        const int ch = tid + k * NT, c = ch / 3;
        xcol[k] = nullptr;
        if (ch < 3 * BN && c < nt) {
            const int j = p0 + c;
            xcol[k] = p.x + (size_t) (p.in_idx ? p.in_idx[j] : j) * p.x_stride;
        }
    }
    auto put_w = [&](int buf, const Dq & d) {             // (threads 0..127 decode: one half unit each)
        if (NT > 2 * kGemmBM && tid >= 2 * kGemmBM) return;
        int * dst = (int *) &sm.a[buf][SPLIT ? dh : 0][dr * kGemmLd + 16 * dh];
        dst[0] = d.q[0]; dst[1] = d.q[1]; dst[2] = d.q[2]; dst[3] = d.q[3];
        sm.dw[buf][dh][dr] = d.d; sm.mw[buf][dh][dr] = d.m;
    };
    auto get_w = [&](int u) { return W<T>::dq(wrow + (size_t) (u / W<T>::UPB) * W<T>::BYTES, u % W<T>::UPB, dh, tb); };
    auto get_x = [&](int buf, int u) {
#pragma unroll
        for (int k = 0; k < NX; ++k) {
            const int ch = tid + k * NT;
            if (xcol[k]) tlm_cp_async16(&sm.b[buf][(ch / 3) * kGemmLd + 16 * (ch % 3)], (const uint8_t *) (xcol[k] + u) + 16 * (ch % 3));
        }
        tlm_cp_async_commit();
    };
    __syncthreads();                                // (code books)
    if (NT == 2 * kGemmBM || tid < 2 * kGemmBM) put_w(0, get_w(0));      // weights: before the dependency wait
    tlm_pdl_wait();
    get_x(0, 0);

    constexpr int TC = BN * 16 / NT;                // tier P: tokens a thread (x 4 rows)
    float acc[MMA ? NJ * kGemmCN : 4 * TC];
#pragma unroll
    for (int i = 0; i < (int) (sizeof acc / sizeof acc[0]); ++i) acc[i] = 0.0f;

    for (int u = 0; u < nu; ++u) {
        const int buf = u & 1;
        tlm_cp_async_wait<0>();
        __syncthreads();
        const bool more = u + 1 < nu;
        Dq nx{};
        if (more) { if (NT == 2 * kGemmBM || tid < 2 * kGemmBM) nx = get_w(u + 1); get_x(buf ^ 1, u + 1); }
        const A8g * bx = (const A8g *) sm.b[buf];
        if (MMA) {
#if defined(TLM_HAS_MMA_I8)
#if defined(TLM_HOST_EMU)
            if (lane == 0) {                        // (the emulated tile is whole: one lane computes the warp's work)
#else
            {
#endif
                tlm_mma_a fa0, fa1;
                tlm_mma_load_a(fa0, &sm.a[buf][0][16 * wid * kGemmLd], kGemmLd);
                if (SPLIT) tlm_mma_load_a(fa1, &sm.a[buf][1][16 * wid * kGemmLd], kGemmLd);
#pragma unroll
                for (int jt = 0; jt < NJ; ++jt) {
                    tlm_mma_b fb;
                    tlm_mma_load_b(fb, &sm.b[buf][16 * (NJ * jh + jt) * kGemmLd], kGemmLd);
                    tlm_mma_c c0, c1;
                    tlm_mma_zero(c0);
                    tlm_mma(c0, fa0, fb);
                    if (SPLIT) { tlm_mma_zero(c1); tlm_mma(c1, fa1, fb); }
#pragma unroll
                    for (int i = 0; i < TLM_MMA_C_N; ++i) {
                        int r, col;
                        tlm_mma_c_at(i, r, col);
                        const int row = 16 * wid + r, cc = 16 * (NJ * jh + jt) + col;
                        const A8g & a = bx[cc];
                        float & o = acc[jt * TLM_MMA_C_N + i];
                        o = gemm_epi<SPLIT, OFF>(o, tlm_mma_c_get(c0, i), SPLIT ? tlm_mma_c_get(c1, i) : 0,
                                                 sm.dw[buf][0][row], sm.dw[buf][1][row], sm.mw[buf][0][row], sm.mw[buf][1][row], a.d, a.s0, a.s1);
                    }
                }
            }
#endif
        } else {
            const int rb = 4 * (tid % 16), cb = TC * (tid / 16);
#pragma unroll
            for (int ri = 0; ri < 4; ++ri) {
                const int row = rb + ri;
                const int4 w0 = *(const int4 *) &sm.a[buf][0][row * kGemmLd + 0];
                const int4 w1 = *(const int4 *) &sm.a[buf][SPLIT ? 1 : 0][row * kGemmLd + 16];
#pragma unroll
                for (int ci = 0; ci < TC; ++ci) {
                    const A8g & a = bx[cb + ci];
                    const int4 x0 = a_q(a, 0), x1 = a_q(a, 1);
                    int i0 = tlm_dp4a(w0.x, x0.x, 0); i0 = tlm_dp4a(w0.y, x0.y, i0); i0 = tlm_dp4a(w0.z, x0.z, i0); i0 = tlm_dp4a(w0.w, x0.w, i0);
                    int i1 = tlm_dp4a(w1.x, x1.x, 0); i1 = tlm_dp4a(w1.y, x1.y, i1); i1 = tlm_dp4a(w1.z, x1.z, i1); i1 = tlm_dp4a(w1.w, x1.w, i1);
                    if (!SPLIT) { i0 += i1; i1 = 0; }
                    float & o = acc[ri * TC + ci];
                    o = gemm_epi<SPLIT, OFF>(o, i0, i1, sm.dw[buf][0][row], sm.dw[buf][1][row], sm.mw[buf][0][row], sm.mw[buf][1][row], a.d, a.s0, a.s1);
                }
            }
        }
        if (more) put_w(buf ^ 1, nx);
    }
    // store
    if (MMA) {
#if defined(TLM_HAS_MMA_I8)
#if defined(TLM_HOST_EMU)
        if (lane == 0)
#endif
#pragma unroll
        for (int jt = 0; jt < NJ; ++jt)
#pragma unroll
            for (int i = 0; i < TLM_MMA_C_N; ++i) {
                int r, col;
                tlm_mma_c_at(i, r, col);
                const int row = r0 + 16 * wid + r, cc = 16 * (NJ * jh + jt) + col;
                if (row < p.M && cc < nt) p.y[(size_t) (p0 + cc) * p.y_stride + row] = acc[jt * TLM_MMA_C_N + i] * scale;
            }
#endif
    } else {
        const int rb = 4 * (tid % 16), cb = TC * (tid / 16);
#pragma unroll
        for (int ri = 0; ri < 4; ++ri)
#pragma unroll
            for (int ci = 0; ci < TC; ++ci) {
                const int row = r0 + rb + ri, cc = cb + ci;
                if (row < p.M && cc < nt) p.y[(size_t) (p0 + cc) * p.y_stride + row] = acc[ri * TC + ci] * scale;
            }
    }
    (void) lane;
    tlm_pdl_trigger();
}

// Float weights (F32, F16, BF16, F8_E4M3), tier P: the unit's 64 rows x 32 numbers as floats in shared memory; per
// (row, column) and unit s = sum_i w_i q_i in i order, acc += s d_a (the decode tier's float path, per unit).
template <int T, int BN>
__global__ void __launch_bounds__(kGemmThreads) k_gemm_f(const GemmArgs p) {
    static_assert(IsFloat<T>::v, "block formats: k_gemm");
    constexpr int TC = BN / 8;
    TLM_SHARED float ws[kGemmBM][33];
    TLM_SHARED A8g xs[BN];
    int e, p0, nt;
    gemm_tile(p, BN, e, p0, nt);
    if (nt <= 0) return;
    const int tid = (int) threadIdx.x;
    const int r0 = (int) blockIdx.y * kGemmBM;
    const uint8_t * wm = p.w + (int64_t) e * p.exp_bytes;
    const float scale = p.exp_scale ? p.scale * p.exp_scale[e] : p.scale;
    const int rb = 4 * (tid % 16), cb = TC * (tid / 16);
    float acc[4 * TC];
#pragma unroll
    for (int i = 0; i < 4 * TC; ++i) acc[i] = 0.0f;
    tlm_pdl_wait();
    for (int u = 0; u < p.K / 32; ++u) {
        __syncthreads();
        for (int i = tid; i < kGemmBM * 32; i += kGemmThreads) {
            const int row = i / 32, k = i % 32, rr = r0 + row < p.M ? r0 + row : p.M - 1;
            ws[row][k] = wf<T>(wm + (int64_t) rr * p.row_bytes, 32 * u + k);
        }
        for (int c = tid; c < BN; c += kGemmThreads)
            if (c < nt) { const int j = p0 + c; xs[c] = p.x[(size_t) (p.in_idx ? p.in_idx[j] : j) * p.x_stride + u]; }
        __syncthreads();
        float s[4 * TC];
#pragma unroll
        for (int i = 0; i < 4 * TC; ++i) s[i] = 0.0f;
#pragma unroll 2
        for (int k = 0; k < 32; ++k) {
            float wv[4];
#pragma unroll
            for (int ri = 0; ri < 4; ++ri) wv[ri] = ws[rb + ri][k];
#pragma unroll
            for (int ci = 0; ci < TC; ++ci) {
                const float xv = (float) xs[cb + ci].q[k];
#pragma unroll
                for (int ri = 0; ri < 4; ++ri) s[ri * TC + ci] = tlm_fma(wv[ri], xv, s[ri * TC + ci]);
            }
        }
#pragma unroll
        for (int ri = 0; ri < 4; ++ri)
#pragma unroll
            for (int ci = 0; ci < TC; ++ci) acc[ri * TC + ci] = tlm_fma(s[ri * TC + ci], xs[cb + ci].d, acc[ri * TC + ci]);
    }
#pragma unroll
    for (int ri = 0; ri < 4; ++ri)
#pragma unroll
        for (int ci = 0; ci < TC; ++ci) {
            const int row = r0 + rb + ri, cc = cb + ci;
            if (row < p.M && cc < nt) p.y[(size_t) (p0 + cc) * p.y_stride + row] = acc[ri * TC + ci] * scale;
        }
    tlm_pdl_trigger();
}

// Floats -> 8-bit activation blocks for the next product: row c (N rows of K floats, stride xs) -> out + c * os.
// Grid (ceil(K / 32 / 8), N); 256 threads, a warp a block (a8_put: the decode tier's rounding, bit for bit).
__global__ void __launch_bounds__(256) k_a8_rows(const float * x, int64_t xs, int K, A8g * out, int64_t os) {
    tlm_pdl_wait();
    const int c = (int) blockIdx.y, b = (int) blockIdx.x * 8 + (int) threadIdx.x / TLM_WS;
    if (b < K / 32) a8_put(out + (size_t) c * os + b, x[(size_t) c * xs + 32 * b + tlm_lane()]);
    tlm_pdl_trigger();
}

static inline size_t gemm_smem_bytes(int type) {
    switch (type) {
#define X(TT) case TT: return (size_t) tabs_words(GridOf<TT>::v) * 4;
        TLM_BLOCK_TYPES(X)
#undef X
        default: return 0;
    }
}

// Which tile shape a card takes (host): tier B (sm_120) and the big AMD cards BN = 128 when there are columns enough;
// T elsewhere 64; small expert groups 32 or 64 (the grouped caller picks from its average group size).
static inline int gemm_pick_bn(int n_cols, bool wide_card) {
    if (n_cols <= 32) return 32;
    if (wide_card && n_cols >= 512) return 128;
    return 64;
}

#if !defined(TLM_HOST_EMU) && !defined(TLM_NO_LAUNCH) && !defined(TLM_HIP_SHIM)
// Host launch: any type, tier T (mma) or P, BN 32 / 64 / 128. Dense: p.N columns; grouped: max_tiles column tiles (the
// plan's bound), p.ntiles read on the device.
static inline cudaError_t gemm_launch(int type, const GemmArgs & p, int bn, bool mma, int max_tiles, cudaStream_t st, bool pdl, int cc_major) {
    const int nct = p.t_exp ? max_tiles : (p.N + bn - 1) / bn;
    const dim3 grid((unsigned) nct, (unsigned) ((p.M + kGemmBM - 1) / kGemmBM));
    const size_t sm = gemm_smem_bytes(type);
#define TLM_GL(TT, B) \
    return mma ? tlm_launch(k_gemm<TT, B, true>, grid, dim3(gemm_threads(B)), sm, st, pdl, cc_major, p) \
               : tlm_launch(k_gemm<TT, B, false>, grid, dim3(gemm_threads(B)), sm, st, pdl, cc_major, p);
#define X(TT) case TT: if (bn == 32) { TLM_GL(TT, 32) } else if (bn == 128) { TLM_GL(TT, 128) } else { TLM_GL(TT, 64) }
    switch (type) {
        TLM_BLOCK_TYPES(X)
        case T_F32:  return bn == 32 ? tlm_launch(k_gemm_f<T_F32, 32>, grid, dim3(kGemmThreads), 0, st, pdl, cc_major, p) : tlm_launch(k_gemm_f<T_F32, 64>, grid, dim3(kGemmThreads), 0, st, pdl, cc_major, p);
        case T_F16:  return bn == 32 ? tlm_launch(k_gemm_f<T_F16, 32>, grid, dim3(kGemmThreads), 0, st, pdl, cc_major, p) : tlm_launch(k_gemm_f<T_F16, 64>, grid, dim3(kGemmThreads), 0, st, pdl, cc_major, p);
        case T_BF16: return bn == 32 ? tlm_launch(k_gemm_f<T_BF16, 32>, grid, dim3(kGemmThreads), 0, st, pdl, cc_major, p) : tlm_launch(k_gemm_f<T_BF16, 64>, grid, dim3(kGemmThreads), 0, st, pdl, cc_major, p);
        case T_F8_E4M3: return bn == 32 ? tlm_launch(k_gemm_f<T_F8_E4M3, 32>, grid, dim3(kGemmThreads), 0, st, pdl, cc_major, p) : tlm_launch(k_gemm_f<T_F8_E4M3, 64>, grid, dim3(kGemmThreads), 0, st, pdl, cc_major, p);
        default: return cudaErrorInvalidValue;
    }
#undef X
#undef TLM_GL
}
#endif

} // namespace tlm
