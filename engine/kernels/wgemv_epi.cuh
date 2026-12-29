// tierlm engine, kernel library tier P: the window product with what follows each row done in place (KERNEL_LIST K4).
//
// Up to 4 matrices of one format reading the same window input (n token columns of 8-bit activations), each with its
// own epilogue:
//
//   WE_STORE    out[c * os + r] = v * scale
//   WE_SILU     out[c * os + r] = silu(v * scale)
//   WE_SIG2     out[c * os + r] = 2 sigmoid(v * scale)
//   WE_PART     out[(c * parts + part) * os + r] = v * scale: a row's split-K parts (`parts` blocks of the row, so a
//               matrix of few long rows, the mixers' 260 x 8,192, fills the card); the reader sums the parts in order
//   WE_INJECT   X[c * xs + k * E + r] += v * scale * inj[c * is + k], every copy k < HC: a block's output added back to
//               the hyper-connection copies (the previous block's output folded in, no separate add)
//   WE_CONV     DeltaNet's input: out[c * os + r] = v * scale (the raw input, kept for the commit), and for rows r < cd
//               the causal convolution over the window's tokens in order (taps: the kc - 1 inputs before the window from
//               conv_state [cd][kc - 1], then the window's own), silu, to cout[c * cs + r]. The state is only read:
//               k_gdn_conv_commit advances it once the accepted count is known.
//   WE_ADD      X[c * xs + r] += v * scale (* sigmoid(add_mul[c]) or * add_mul[c] when add_mul is set): a block's output
//               added to a plain stream (one copy; no multiplier vector to load)
//
// v = the row's dot with token column c. A warp takes a (row, part); lanes take units (32 numbers) as wgemv.cuh does;
// each weight is decoded once for all n columns. Results do not depend on n (see kcommon.cuh).
#pragma once
#include "mma_rows.cuh"

namespace tlm {

enum WEpi : int { WE_STORE = 0, WE_SILU, WE_SIG2, WE_PART, WE_INJECT, WE_CONV, WE_ADD };

struct WSeg {
    const uint8_t * w;          // first row
    int64_t row_bytes;          // row to row
    int rows;
    int epi;
    float * out;
    int out_stride;             // floats from one token column to the next (WE_PART: from one part to the next)
    float scale;
    int conv0;                  // WE_CONV: this segment's first row among the convolution's cd channels (q, k, v in matrices of their own)
};


struct WgemvEpiArgs {
    WSeg s[4];
    int nseg;
    int k;                      // numbers a row (a multiple of 32 * parts)
    int parts;                  // split-K parts a row (1: whole rows)
    const A8g * x;              // token column c's blocks at x + c * x_stride
    int x_stride;
    const int * n_dev;
    // WE_INJECT
    float * X; int64_t X_stride; int E, HC;
    const float * inj; int inj_stride;
    // WE_CONV
    const float * conv_w;       // [cd][kc]
    const float * conv_state;   // [cd][kc - 1], oldest first
    float * cout; int cout_stride;
    int cd, kc;
    // WE_ADD (uses X, X_stride): an optional per-token multiplier, 1: sigmoid(add_mul[c]), 2: add_mul[c]
    const float * add_mul; int add_mul_mode;
    // (wave 8) wtc.cuh v2's split-K: tc_ks slices of K a tile (1 or 0: none), their sums at tc_ws, tile tickets at
    // tc_tk (zero before and after). Zero (callers that clear the struct): no split.
    float * tc_ws; int * tc_tk; int tc_ks;
    int early;                  // tier P: 1 lets the next kernel in right after this one's own wait (0: when it ends)
    // float weights only: the input before its rounding to 8 bits, token column c at xf + c * xf_stride (null: the 8-bit
    // blocks). Flash-Next's UD-IQ3_XXS keeps DeltaNet's alpha and beta and the mixers' inject weights in F32, and the old engine
    // gives those exact inputs. It did not cure that file's worse stretches (rebuild/results/5090-2026-12-22-flash-next).
    const float * xf; int xf_stride;
    // WE_CONV, several conversations in the window: their columns, and the numbers between their conv_states (null: one conversation)
    const ShCols * sh; int64_t sh_stride;
    int xf_wide;                // (with xf) 1: weights and inputs 16 bytes at a time, the input read once for a row pair: the same sums in the same order
};
// may a launch read that way: 16-bit or 32-bit floats, everything on 16-byte boundaries
static inline bool wepi_wide_ok(int t, const WgemvEpiArgs & p) {
    if ((t != T_F32 && t != T_F16 && t != T_BF16) || !p.xf || ((uintptr_t) p.xf) % 16 != 0 || p.xf_stride % 4 != 0) return false;
    for (int i = 0; i < p.nseg; ++i) if (((uintptr_t) p.s[i].w) % 16 != 0 || p.s[i].row_bytes % 16 != 0) return false;
    return true;
}
#if defined(TLM_HOST_EMU)
struct WepiV16 { uint32_t v[4]; };
static inline WepiV16 wepi_v16(const void * p) { return *(const WepiV16 *) p; }
static inline uint32_t wepi_w(const WepiV16 & a, int i) { return a.v[i]; }
#else
typedef uint4 WepiV16;
static __device__ __forceinline__ WepiV16 wepi_v16(const void * p) { return *(const uint4 *) p; }
static __device__ __forceinline__ uint32_t wepi_w(const WepiV16 & a, int i) { return i == 0 ? a.x : i == 1 ? a.y : i == 2 ? a.z : a.w; }
#endif
static __device__ __forceinline__ float wepi_f(uint32_t b) { float f; memcpy(&f, &b, 4); return f; }
// numbers [32 u, 32 u + 32) of a float row
template <int T>
static __device__ __forceinline__ void wepi_unit(const uint8_t * row, int u, float * w) {
    if constexpr (T == T_F32) {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const WepiV16 v = wepi_v16(row + (size_t) 128 * u + 16 * j);
#pragma unroll
            for (int i = 0; i < 4; ++i) w[4 * j + i] = wepi_f(wepi_w(v, i));
        }
    } else {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const WepiV16 v = wepi_v16(row + (size_t) 64 * u + 16 * j);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const uint16_t h = (uint16_t) (wepi_w(v, i >> 1) >> (16 * (i & 1)));
                w[8 * j + i] = T == T_F16 ? h2f_d(h) : bf2f(h);
            }
        }
    }
}
// wepi_float_row for a row pair (rb == ra: one row, acc_b not used), the operations of each sum as there
template <int T>
static __device__ __forceinline__ void wepi_float_rows2(const WgemvEpiArgs & p, const uint8_t * ra, const uint8_t * rb, int u0, int u1, int lane, int n, float * acc_a, float * acc_b) {
    for (int u = u0 + lane; u < u1; u += TLM_WS) {
        float wa[32], wb[32];
        wepi_unit<T>(ra, u, wa);
        wepi_unit<T>(rb, u, wb);
#pragma unroll
        for (int c = 0; c < kWinMax; ++c) {
            if (c >= n) break;
            const float * xp = p.xf + (size_t) c * p.xf_stride + 32 * u;
            float x[32], a = acc_a[c], b = acc_b[c];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const WepiV16 v = wepi_v16(xp + 4 * j);
#pragma unroll
                for (int i = 0; i < 4; ++i) x[4 * j + i] = wepi_f(wepi_w(v, i));
            }
#pragma unroll
            for (int i = 0; i < 32; ++i) { a = tlm_fma(wa[i], x[i], a); b = tlm_fma(wb[i], x[i], b); }
            acc_a[c] = a; acc_b[c] = b;
        }
    }
}

// Lane `lane`'s sums of a float row for the n columns, float input: units (32 numbers) lane, lane + 32, ... in order
template <int T>
static __device__ __forceinline__ void wepi_float_row(const WgemvEpiArgs & p, const uint8_t * row, int u0, int u1, int lane, int n, float * acc) {
    for (int u = u0 + lane; u < u1; u += TLM_WS) {
        float w[32];
#pragma unroll
        for (int i = 0; i < 32; ++i) w[i] = wf<T>(row, 32 * u + i);
        for (int c = 0; c < n; ++c) {
            const float * x = p.xf + (size_t) c * p.xf_stride + 32 * u;
            float s = acc[c];
#pragma unroll
            for (int i = 0; i < 32; ++i) s = tlm_fma(w[i], x[i], s);
            acc[c] = s;
        }
    }
}

// The epilogue of row r, part `part`, run by every lane of the warp: lane c holds token c's sum v (c < n).
static __device__ __forceinline__ void we_store(const WgemvEpiArgs & p, const WSeg & s, int r, int part, float v, int n) {
    const int c = tlm_lane();
    const float x = v * s.scale;
    float cv = 0.0f;
    const int cr = r + s.conv0;
    if (s.epi == WE_CONV && cr < p.cd) {                // (r is the warp's: every lane takes this branch or none)
        // tap j of token c reads the window's token c - (kc - 1) + j, or before the window the state
        const float * cw = p.conv_w + (size_t) cr * p.kc;
        const float * cs = p.conv_state;
        int lo = 0;                                     // (its conversation's first column)
        if (p.sh && c < n) { lo = p.sh->start[c]; cs += p.sh->seq[c] * p.sh_stride; }
        for (int j = 0; j < p.kc; ++j) {
            const int src = c - (p.kc - 1) + j;
            const float xs = tlm_shfl(x, src < 0 ? 0 : src);
            const float in = src >= lo ? xs : cs[(size_t) cr * (p.kc - 1) + (p.kc - 1 + src - lo)];
            cv = tlm_fma(in, cw[j], cv);
        }
    }
    if (c >= n) return;
    switch (s.epi) {
        case WE_STORE: s.out[(size_t) c * s.out_stride + r] = x; break;
        case WE_SILU:  s.out[(size_t) c * s.out_stride + r] = k_silu(x); break;
        case WE_SIG2:  s.out[(size_t) c * s.out_stride + r] = 2.0f * k_sigm(x); break;
        case WE_PART:  s.out[((size_t) c * p.parts + part) * s.out_stride + r] = x; break;
        case WE_INJECT:
            for (int k = 0; k < p.HC; ++k) p.X[(size_t) c * p.X_stride + (size_t) k * p.E + r] += x * p.inj[(size_t) c * p.inj_stride + k];
            break;
        case WE_CONV:
            s.out[(size_t) c * s.out_stride + r] = x;
            if (cr < p.cd) p.cout[(size_t) c * p.cout_stride + cr] = k_silu(cv);
            break;
        case WE_ADD:
            p.X[(size_t) c * p.X_stride + r] += !p.add_mul ? x : x * (p.add_mul_mode == 1 ? k_sigm(p.add_mul[c]) : p.add_mul[c]);
            break;
    }
}

// One warp's item: rows 2i and 2i + 1 of a segment (the last pair of an odd segment: one row), one part. The dot for
// every column, reduced; lane c runs token c's epilogue for each row. Both rows share the activation loads (WLane2);
// each row's sums are the ones a warp working on that row alone gets.
template <int T>
static __device__ __forceinline__ void wepi_item(const WgemvEpiArgs & p, int item, int n, const Tabs & t) {
    const int part = item % p.parts;
    int pr = item / p.parts, si = 0;
    while (si + 1 < p.nseg && pr >= (p.s[si].rows + 1) / 2) { pr -= (p.s[si].rows + 1) / 2; ++si; }
    const WSeg & s = p.s[si];
    const int r0 = 2 * pr;
    const bool two = r0 + 1 < s.rows;
    const int upp = p.k / 32 / p.parts;
    int coff[kWinMax];
#pragma unroll
    for (int c = 0; c < kWinMax; ++c) coff[c] = c * p.x_stride;
    float acc_a[kWinMax], acc_b[kWinMax];
#pragma unroll
    for (int c = 0; c < kWinMax; ++c) { acc_a[c] = 0.0f; acc_b[c] = 0.0f; }
    const uint8_t * ra = s.w + (int64_t) r0 * s.row_bytes;
    bool exact = false;
    if constexpr (IsFloat<T>::v) if (p.xf) {
        exact = true;
        bool wide = false;
        if constexpr (T != T_F8_E4M3) if (p.xf_wide) { wide = true; wepi_float_rows2<T>(p, ra, two ? ra + s.row_bytes : ra, part * upp, (part + 1) * upp, tlm_lane(), n, acc_a, acc_b); }
        if (!wide) wepi_float_row<T>(p, ra, part * upp, (part + 1) * upp, tlm_lane(), n, acc_a);
        if (!wide && two) wepi_float_row<T>(p, ra + s.row_bytes, part * upp, (part + 1) * upp, tlm_lane(), n, acc_b);
    }
    if (!exact) WLane2<T, TLM_WS>::run(ra, two ? ra + s.row_bytes : ra, part * upp, (part + 1) * upp, tlm_lane(), n, p.x, coff, t, acc_a, acc_b);
    wreduce2<TLM_WS>(acc_a, acc_b, n);
    we_store(p, s, r0, part, lane_pick(acc_a, tlm_lane()), n);
    if (two) we_store(p, s, r0 + 1, part, lane_pick(acc_b, tlm_lane()), n);
}

// items of a launch: row pairs x parts
static __device__ __host__ __forceinline__ int wepi_items(const WgemvEpiArgs & p) {
    int pairs = 0;
    for (int i = 0; i < p.nseg; ++i) pairs += (p.s[i].rows + 1) / 2;
    return pairs * p.parts;
}

// Block: 4 warps, a (row pair, part) a warp at a time; grid: any size (grid-stride).
template <int T>
__global__ void __launch_bounds__(128) k_wgemv_epi(const WgemvEpiArgs p) {
    TLM_DYN_SMEM(uint32_t, smem);
    const Tabs t = tabs_setup<T>(smem);
    if (GridOf<T>::v >= 0) __syncthreads();
    tlm_pdl_wait();
    if (p.early) tlm_pdl_trigger();
    const int n = win_n(p.n_dev);
    const int warps = (int) blockDim.x / TLM_WS, items = wepi_items(p);
    const int step = (int) gridDim.x * warps;
    for (int it = (int) blockIdx.x * warps + (int) threadIdx.x / TLM_WS; it < items; it += step) {
        wepi_item<T>(p, it, n, t);
    }
    tlm_pdl_trigger();
}

// ---- tier T (windows of about 4+ tokens): 16 rows a warp on the int8 tensor cores, the same epilogues ----
static __device__ __host__ __forceinline__ int wepi_tiles(const WgemvEpiArgs & p) {
    int t = 0;
    for (int i = 0; i < p.nseg; ++i) t += (p.s[i].rows + 15) / 16;
    return t * p.parts;
}
template <int T>
__global__ void __launch_bounds__(128) k_wgemv_epi_t(const WgemvEpiArgs p) {
#if defined(TLM_HAS_MMA_I8)
    TLM_DYN_SMEM(uint32_t, smem);
    TLM_SHARED MmaWarpSmem ws[4];
    TLM_SHARED float res[4][kWinMax][16];
    const Tabs t = tabs_setup<T>(smem);
    if (GridOf<T>::v >= 0) __syncthreads();
    tlm_pdl_wait();
    const int n = win_n(p.n_dev);
    const int wid = (int) threadIdx.x / TLM_WS, warps = (int) blockDim.x / TLM_WS, items = wepi_tiles(p);
    int coff[kWinMax];
#pragma unroll
    for (int c = 0; c < kWinMax; ++c) coff[c] = c * p.x_stride;
    const int upp = p.k / 32 / p.parts;
    for (int it = (int) blockIdx.x * warps + wid; it < items; it += (int) gridDim.x * warps) {
        const int part = it % p.parts;
        int tile = it / p.parts, si = 0;
        while (si + 1 < p.nseg && tile >= (p.s[si].rows + 15) / 16) { tile -= (p.s[si].rows + 15) / 16; ++si; }
        const WSeg & s = p.s[si];
        const int r0 = 16 * tile;
        const int nr = s.rows - r0 < 16 ? s.rows - r0 : 16;
        mma_rows16<T>(s.w + (int64_t) r0 * s.row_bytes, s.row_bytes, nr, part * upp, (part + 1) * upp, p.x, coff, n, t, ws[wid], &res[wid][0][0], 16);
        for (int r = 0; r < nr; ++r) {
            const int c = tlm_lane();
            we_store(p, s, r0 + r, part, c < kWinMax ? res[wid][c][r] : 0.0f, n);
        }
        tlm_warp_barrier();
    }
    tlm_pdl_trigger();
#endif
}

#if !defined(TLM_HOST_EMU) && !defined(TLM_HIP_SHIM) && !defined(TLM_NO_LAUNCH)
// tier_t: the tensor-core variant (block formats only; the caller picks it for windows of about 4+ tokens on cards with
// int8 tiles: every NVIDIA target, RDNA3/4)
static inline bool wgemv_epi_launch(int t, const WgemvEpiArgs & p, cudaStream_t st, int cc_major, int sms, bool pdl, bool tier_t = false) {
    const int warps = 4;
    int blocks = ((tier_t ? wepi_tiles(p) : wepi_items(p)) + warps - 1) / warps;
    if (blocks > 4 * sms) blocks = 4 * sms;
    switch (t) {
#define X(TT) case TT: return tlm_launch(k_wgemv_epi<TT>, dim3(blocks), dim3(32 * warps), wgemv_smem(TT), st, pdl, cc_major, p) == cudaSuccess;
        X(T_F32) X(T_F16) X(T_BF16) X(T_F8_E4M3)
#undef X
#define X(TT) case TT: return (tier_t ? tlm_launch(k_wgemv_epi_t<TT>, dim3(blocks), dim3(32 * warps), wgemv_smem(TT), st, pdl, cc_major, p) \
                                      : tlm_launch(k_wgemv_epi<TT>, dim3(blocks), dim3(32 * warps), wgemv_smem(TT), st, pdl, cc_major, p)) == cudaSuccess;
        TLM_BLOCK_TYPES(X)
#undef X
        default: return false;
    }
}
#endif
#if defined(TLM_HOST_EMU)
static inline bool wgemv_epi_emu(int t, const WgemvEpiArgs & p, int blocks = 8, bool tier_t = false) {
    switch (t) {
#define X(TT) case TT: ::tlm_emu::launch(::tlm_emu::dim(blocks), ::tlm_emu::dim(128), wgemv_smem(TT), [&] { k_wgemv_epi<TT>(p); }); return true;
        X(T_F32) X(T_F16) X(T_BF16) X(T_F8_E4M3)
#undef X
#define X(TT) case TT: { if (tier_t) ::tlm_emu::launch(::tlm_emu::dim(blocks), ::tlm_emu::dim(128), wgemv_smem(TT), [&] { k_wgemv_epi_t<TT>(p); }); \
                       else ::tlm_emu::launch(::tlm_emu::dim(blocks), ::tlm_emu::dim(128), wgemv_smem(TT), [&] { k_wgemv_epi<TT>(p); }); } return true;
        TLM_BLOCK_TYPES(X)
#undef X
        default: return false;
    }
}
#endif

// After a check: DeltaNet's convolution state advanced over the first `acc` tokens of the window (acc from device
// memory: the accepted count, 0..n). raw: the window's inputs (WE_CONV's out), column c at raw + c * raw_stride.
__global__ void __launch_bounds__(256) k_gdn_conv_commit(float * conv_state, const float * raw, int raw_stride, int cd, int kc,
                                                         const int * acc_dev) {
    tlm_pdl_wait();
    const int a = *acc_dev < 0 ? 0 : *acc_dev > kWinMax ? kWinMax : *acc_dev;
    const int r = (int) (blockIdx.x * blockDim.x + threadIdx.x);
    if (r < cd && a > 0) gdn_conv_commit_row(conv_state, raw, raw_stride, kc, a, r);
    tlm_pdl_trigger();
}
// the same for a window of several conversations, all of it kept: each one's state over its own columns
static __device__ __forceinline__ void gdn_conv_commit_row_sh(float * conv_state, const ShCols * sh, int64_t stride, const float * raw, int raw_stride, int kc, int n, int r) {
    for (int c = 0; c < n; ) {
        const int e = sh->end[c];
        gdn_conv_commit_row(conv_state + sh->seq[c] * stride, raw + (size_t) c * raw_stride, raw_stride, kc, e - c, r);
        c = e > c ? e : c + 1;
    }
}
__global__ void __launch_bounds__(256) k_gdn_conv_commit_sh(float * conv_state, const ShCols * sh, int64_t stride, const float * raw, int raw_stride, int cd, int kc,
                                                            const int * n_dev) {
    tlm_pdl_wait();
    const int n = win_n(n_dev), r = (int) (blockIdx.x * blockDim.x + threadIdx.x);
    if (r < cd) gdn_conv_commit_row_sh(conv_state, sh, stride, raw, raw_stride, kc, n, r);
    tlm_pdl_trigger();
}

} // namespace tlm
