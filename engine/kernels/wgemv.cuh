// tierlm engine, kernel library tier P: the window product ("window GEMV").
//
//     y[c][row] = scale * sum_k W[row][k] * x[c][k]      for c < n (n = 1..16 token columns), every row
//
// W: one weight matrix in any format engine/quant.h reads (GGUF blocks as in the file; F32 / F16 / BF16 / F8_E4M3 too).
// x: the window's activations as 8-bit blocks (A8g, wdot.cuh; decode keeps 8-bit activations, never FP4).
// n is read from device memory, so one captured graph serves every window width.
//
// How: a warp takes a row; lane l takes units (32 numbers) l, l + 32, ... of it; each weight half unit is decoded
// once (wdot.cuh's Dq: 16 int8 codes and their scales) and used for all n columns (dp4a / v_dot4), so a window costs
// one weight read and one decode, not n. The columns' sums are reduced across the warp in a fixed butterfly order.
//
// Results do not depend on n: column c's sum is the same sequence of operations whatever the window width, so a
// token gets bit-identical outputs in a 1-token step and in a 16-token check (KERNEL_LIST K4's rule).
//
// The per-lane body (wgemv_lane) is plain code shared by three builds: CUDA, HIP, and host emulation
// (TLM_HOST_EMU: wgemv_emu runs it lane by lane and reduces with the same butterfly; parity tests use that here).
//
// Code books (IQ formats) are copied into shared memory once per block; the grid is sized so blocks loop over rows
// (grid-stride), which keeps that copy small next to the weights read.
#pragma once
#include "../wdot.cuh"

namespace tlm {

constexpr int kWinMax = 16;                 // most token columns a window product takes

struct WgemvArgs {
    const uint8_t * w;                      // first row
    int64_t row_bytes;                      // bytes from one row to the next (>= the row's own bytes)
    int rows, k;                            // rows; numbers a row (a multiple of 32, and of the block size)
    const A8g * x;                          // column c's blocks at x + c * x_stride
    int x_stride;
    float * y;                              // y[c * y_stride + row]
    int y_stride;
    const int * n_dev;                      // window width in device memory: 1..kWinMax
    float scale;                            // tensor scale (NVFP4's second scale; 1 otherwise)
};

// float formats: one number of a row as a float
template <int T>
static __device__ __forceinline__ float wf(const uint8_t * row, int i) {
    if (T == T_F32) return *(const float *) (row + 4 * (size_t) i);
    if (T == T_F16) return h2f_d(ld16(row + 2 * (size_t) i));
    if (T == T_BF16) return bf2f(ld16(row + 2 * (size_t) i));
    return f8e4m3(row[i]);
}
template <int T> struct IsFloat { static constexpr bool v = T == T_F32 || T == T_F16 || T == T_BF16 || T == T_F8_E4M3; };
template <int T> struct GridOf { static constexpr int v = W<T>::GRID; };
template <> struct GridOf<T_F32> { static constexpr int v = -1; };
template <> struct GridOf<T_F16> { static constexpr int v = -1; };
template <> struct GridOf<T_BF16> { static constexpr int v = -1; };
template <> struct GridOf<T_F8_E4M3> { static constexpr int v = -1; };

// Lane `lane`'s partial sums of row `row` for the n columns (acc[c], c < n; the rest left 0)
template <int T, bool FLOAT = IsFloat<T>::v> struct WgemvLane;

template <int T> struct WgemvLane<T, false> {
    static __device__ __forceinline__ void run(const WgemvArgs & p, int row, int lane, int n, const Tabs & t, float * acc) {
        const uint8_t * r = p.w + (int64_t) row * p.row_bytes;
        const int units = p.k / 32;
        for (int u = lane; u < units; u += TLM_WS) {
            const uint8_t * blk = r + (size_t) (u / W<T>::UPB) * W<T>::BYTES;
            const Dq w0 = W<T>::dq(blk, u % W<T>::UPB, 0, t);
            const Dq w1 = W<T>::dq(blk, u % W<T>::UPB, 1, t);
#pragma unroll
            for (int c = 0; c < kWinMax; ++c) {
                if (c < n) {
                    const A8g & a = p.x[(size_t) c * p.x_stride + u];
                    acc[c] = dq_dot<W<T>::OFF>(w0, a, 0, acc[c]);
                    acc[c] = dq_dot<W<T>::OFF>(w1, a, 1, acc[c]);
                }
            }
        }
    }
};
template <int T> struct WgemvLane<T, true> {          // float weights: exact products with the 8-bit codes, then the scale
    static __device__ __forceinline__ void run(const WgemvArgs & p, int row, int lane, int n, const Tabs &, float * acc) {
        const uint8_t * r = p.w + (int64_t) row * p.row_bytes;
        const int units = p.k / 32;
        for (int u = lane; u < units; u += TLM_WS) {
            float w[32];
#pragma unroll
            for (int i = 0; i < 32; ++i) w[i] = wf<T>(r, 32 * u + i);
#pragma unroll
            for (int c = 0; c < kWinMax; ++c) {
                if (c < n) {
                    const A8g & a = p.x[(size_t) c * p.x_stride + u];
                    float s = 0.0f;
#pragma unroll
                    for (int i = 0; i < 32; ++i) s = tlm_fma(w[i], (float) a.q[i], s);
                    acc[c] = tlm_fma(s, a.d, acc[c]);
                }
            }
        }
    }
};

template <int T>
static __device__ __forceinline__ void wgemv_lane(const WgemvArgs & p, int row, int lane, int n, const Tabs & t, float * acc) {
#pragma unroll
    for (int c = 0; c < kWinMax; ++c) acc[c] = 0.0f;
    WgemvLane<T>::run(p, row, lane, n, t, acc);
}

static __device__ __host__ __forceinline__ int wgemv_n(const WgemvArgs & p) {
    const int n = *p.n_dev;
    return n < 1 ? 1 : n > kWinMax ? kWinMax : n;
}
// shared memory a block needs (bytes)
static inline size_t wgemv_smem(int t) {
    switch (t) {
#define X(TT) case TT: return (size_t) tabs_words(W<TT>::GRID) * 4;
        TLM_BLOCK_TYPES(X)
#undef X
        default: return 0;
    }
}

#if !defined(TLM_HOST_EMU)
// Block: WARPS warps, one row a warp at a time. Grid: any size (grid-stride over rows); pick about 2-4 blocks an SM.
template <int T>
__global__ void __launch_bounds__(128) k_wgemv(const WgemvArgs p) {
    extern __shared__ uint32_t tlm_smem[];
    Tabs t{nullptr};
    if (GridOf<T>::v >= 0) {                                    // constant per instantiation
        tabs_fill(GridOf<T>::v, tlm_smem, threadIdx.x, blockDim.x);
        __syncthreads();
        t.g = tlm_smem;
    }
    tlm_pdl_wait();                                             // x comes from the kernel before this one
    const int n = wgemv_n(p);
    const int lane = tlm_lane(), warp = threadIdx.x / TLM_WS, warps = blockDim.x / TLM_WS;
    for (int row = blockIdx.x * warps + warp; row < p.rows; row += gridDim.x * warps) {
        float acc[kWinMax];
        wgemv_lane<T>(p, row, lane, n, t, acc);
#pragma unroll
        for (int c = 0; c < kWinMax; ++c) {
            if (c < n) {
                const float v = tlm_warp_sum(acc[c]);
                if (lane == 0) p.y[(size_t) c * p.y_stride + row] = v * p.scale;
            }
        }
    }
    tlm_pdl_trigger();
}

// The window's activations: n columns of k floats (column c at x + c * x_stride_f) into 8-bit blocks.
// One warp a block of 32 numbers; grid-stride.
__global__ void __launch_bounds__(128) k_quant_a8(const float * x, int x_stride_f, int k, const int * n_dev, A8g * out, int out_stride) {
    tlm_pdl_wait();
    const int n = *n_dev < 1 ? 1 : *n_dev > kWinMax ? kWinMax : *n_dev;
    const int lane = tlm_lane() & 31, warp = (blockIdx.x * blockDim.x + threadIdx.x) / 32, warps = gridDim.x * blockDim.x / 32;
    const int per_col = k / 32;
    for (int i = warp; i < n * per_col; i += warps) {
        const int c = i / per_col, b = i % per_col;
        a8_store(out + (size_t) c * out_stride + b, x[(size_t) c * x_stride_f + 32 * b + lane]);
    }
    tlm_pdl_trigger();
}

#if !defined(TLM_HIP_SHIM) && !defined(TLM_NO_LAUNCH)
// Host side: run the window product for type t. sms: the card's SM / CU count. Returns false for a type it doesn't take.
static inline bool wgemv_launch(int t, const WgemvArgs & p, cudaStream_t s, int cc_major, int sms, bool pdl) {
    const int warps = 4;
    int blocks = (p.rows + warps - 1) / warps;
    if (blocks > 4 * sms) blocks = 4 * sms;
    switch (t) {
#define X(TT) case TT: return tlm_launch(k_wgemv<TT>, dim3(blocks), dim3(32 * warps), wgemv_smem(TT), s, pdl, cc_major, p) == cudaSuccess;
        TLM_BLOCK_TYPES(X) X(T_F32) X(T_F16) X(T_BF16) X(T_F8_E4M3)
#undef X
        default: return false;
    }
}
#endif

#else  // TLM_HOST_EMU

// The same kernel body on the CPU: every row, every lane, then the warp's butterfly; lane 0's result is stored.
template <int T>
static inline void wgemv_emu_t(const WgemvArgs & p) {
    static uint32_t smem[2 * 2048];                             // the largest code book (IQ1: 2048 rows x 2 words)
    Tabs t{nullptr};
    if (GridOf<T>::v >= 0) {
        for (int tid = 0; tid < 128; ++tid) tabs_fill(GridOf<T>::v, smem, tid, 128);
        t.g = smem;
    }
    const int n = wgemv_n(p);
    for (int row = 0; row < p.rows; ++row) {
        float acc[TLM_WS][kWinMax];
        for (int lane = 0; lane < TLM_WS; ++lane) wgemv_lane<T>(p, row, lane, n, t, acc[lane]);
        for (int c = 0; c < n; ++c) {
            float v[TLM_WS];
            for (int lane = 0; lane < TLM_WS; ++lane) v[lane] = acc[lane][c];
            tlm_emu_warp_sum(v);
            p.y[(size_t) c * p.y_stride + row] = v[0] * p.scale;
        }
    }
}
static inline bool wgemv_emu(int t, const WgemvArgs & p) {
    switch (t) {
#define X(TT) case TT: wgemv_emu_t<TT>(p); return true;
        TLM_BLOCK_TYPES(X) X(T_F32) X(T_F16) X(T_BF16) X(T_F8_E4M3)
#undef X
        default: return false;
    }
}
#endif

} // namespace tlm
