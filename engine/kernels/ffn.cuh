// tierlm engine, kernel library: a dense gated FFN's first half for a window of tokens (wave 7, kernel gaps 2).
//
//   k_ffn_gate_up<T>    (tier P)  a[c][f] = act(gate_f . x_c * sc_g) * (up_f . x_c * sc_u) * mul_c, as 8-bit blocks
//   k_ffn_gate_up_t<T>  (tier T)  the same on the int8 tiles (mma_rows.cuh)
//
// act: FFN_SWIGLU silu (Qwen, Llama, every plain family), FFN_GEGLU gelu with the tanh form (Gemma). mul_c: 1, or a
// per-token multiplier folded in before the rounding (FFN_MUL_SIG: sigmoid(mul[c]), a gated shared expert run apart;
// FFN_MUL_RAW: mul[c]). An 8-bit block is scale-free, so folding equals scaling the down product's result afterwards.
//
// The down half is the window product with wgemv_epi.cuh's WE_ADD epilogue (X[c][r] += v, one stream copy) or WE_INJECT
// (hyper-connection copies). Together: two launches for a dense FFN, no expert-slot machinery, grid F / 32 (P) wide.
//
// Rows: gate and up may be two tensors or one gate_up tensor (u = g + F rows). F a multiple of 32, K a multiple of 32.
// Results of token c are the same whatever n is (sums in a fixed order; kcommon.cuh).
#pragma once
#include "mma_rows.cuh"

namespace tlm {

enum FfnAct : int { FFN_SWIGLU = 0, FFN_GEGLU = 1 };
enum FfnMul : int { FFN_MUL_NONE = 0, FFN_MUL_SIG = 1, FFN_MUL_RAW = 2 };

// gelu, tanh form: 0.5 x (1 + tanh(sqrt(2/pi) (x + 0.044715 x^3))), tanh(y) = 1 - 2 / (exp(2y) + 1)
static __device__ __forceinline__ float k_gelu_tanh(float x) {
    const float y = 0.7978845608028654f * (x + 0.044715f * x * x * x);
    const float t = 1.0f - 2.0f / (k_exp(2.0f * y) + 1.0f);
    return 0.5f * x * (1.0f + t);
}

struct FfnGuArgs {
    const uint8_t * g; int64_t g_row_bytes;     // gate [F rows][K]
    const uint8_t * u; int64_t u_row_bytes;     // up [F rows][K]
    float sc_g, sc_u;                           // tensor scales (NVFP4), else 1
    int F, K;
    int act;                                    // FfnAct
    int mul_mode; const float * mul;            // FfnMul, mul[c]
    const A8g * x; int x_stride;                // token c at x + c * x_stride
    A8g * act_out; int act_stride;              // token c's F / 32 blocks at act_out + c * act_stride
    const int * n_dev;
};

static __device__ __forceinline__ float ffn_combine(const FfnGuArgs & p, int c, float gv, float uv) {
    const float g = gv * p.sc_g;
    float a = (p.act == FFN_GEGLU ? k_gelu_tanh(g) : k_silu(g)) * (uv * p.sc_u);
    if (p.mul_mode == FFN_MUL_SIG) a *= k_sigm(p.mul[c]);
    else if (p.mul_mode == FFN_MUL_RAW) a *= p.mul[c];
    return a;
}

// Grid F / 32; 256 threads: 8 warps, 4 rows (gate and up) each of the block's 32.
template <int T>
__global__ void __launch_bounds__(256) k_ffn_gate_up(const FfnGuArgs p) {
    TLM_DYN_SMEM(uint32_t, smem);
    TLM_SHARED float as[kWinMax][32];
    const Tabs t = tabs_setup<T>(smem);
    if (GridOf<T>::v >= 0) __syncthreads();
    tlm_pdl_wait();
    const int n = win_n(p.n_dev);
    int coff[kWinMax];
#pragma unroll
    for (int c = 0; c < kWinMax; ++c) coff[c] = c * p.x_stride;
    const int lane = tlm_lane(), wid = (int) threadIdx.x / TLM_WS, nw = (int) blockDim.x / TLM_WS;
    const int f0 = (int) blockIdx.x * 32;
    for (int i = 0; i < 32 / nw; ++i) {
        const int fl = wid * (32 / nw) + i, f = f0 + fl;
        float acc[kWinMax];
#pragma unroll
        for (int c = 0; c < kWinMax; ++c) acc[c] = 0.0f;
        WLane<T, TLM_WS>::run(p.g + (int64_t) f * p.g_row_bytes, 0, p.K / 32, lane, n, p.x, coff, t, acc);
        wreduce<TLM_WS>(acc, n);
        const float gv = lane_pick(acc, lane);
#pragma unroll
        for (int c = 0; c < kWinMax; ++c) acc[c] = 0.0f;
        WLane<T, TLM_WS>::run(p.u + (int64_t) f * p.u_row_bytes, 0, p.K / 32, lane, n, p.x, coff, t, acc);
        wreduce<TLM_WS>(acc, n);
        const float uv = lane_pick(acc, lane);
        if (lane < n) as[lane][fl] = ffn_combine(p, lane, gv, uv);
    }
    __syncthreads();
    for (int c = wid; c < n; c += nw) a8_put(p.act_out + (size_t) c * p.act_stride + blockIdx.x, as[c][lane]);
    tlm_pdl_trigger();
}

// Tier T. Grid F / 32; 128 threads: warp 0 / 1 gate rows 0-15 / 16-31 of the block's 32, warp 2 / 3 the up rows.
template <int T>
__global__ void __launch_bounds__(128) k_ffn_gate_up_t(const FfnGuArgs p) {
#if defined(TLM_HAS_MMA_I8)
    TLM_DYN_SMEM(uint32_t, smem);
    TLM_SHARED MmaWarpSmem ws[4];
    TLM_SHARED float gs[kWinMax][32], us[kWinMax][32];
    const Tabs t = tabs_setup<T>(smem);
    if (GridOf<T>::v >= 0) __syncthreads();
    tlm_pdl_wait();
    const int n = win_n(p.n_dev);
    const int wid = (int) threadIdx.x / TLM_WS, lane = tlm_lane();
    const bool up = wid >= 2;
    const int64_t rb = up ? p.u_row_bytes : p.g_row_bytes;
    const int f0 = (int) blockIdx.x * 32 + 16 * (wid & 1);
    int coff[kWinMax];
#pragma unroll
    for (int c = 0; c < kWinMax; ++c) coff[c] = c * p.x_stride;
    mma_rows16<T>((up ? p.u : p.g) + (int64_t) f0 * rb, rb, 16, 0, p.K / 32, p.x, coff, n, t, ws[wid], (up ? &us[0][0] : &gs[0][0]) + 16 * (wid & 1), 32);
    __syncthreads();
    for (int c = wid; c < n; c += 4) a8_put(p.act_out + (size_t) c * p.act_stride + blockIdx.x, ffn_combine(p, c, gs[c][lane], us[c][lane]));
    tlm_pdl_trigger();
#endif
}

#if !defined(TLM_HOST_EMU) && !defined(TLM_HIP_SHIM) && !defined(TLM_NO_LAUNCH)
static inline bool ffn_gate_up_launch(int t, const FfnGuArgs & p, cudaStream_t st, int cc_major, bool pdl, bool tier_t = false) {
    switch (t) {
#define X(TT) case TT: return tlm_launch(k_ffn_gate_up<TT>, dim3(p.F / 32), dim3(256), wgemv_smem(TT), st, pdl, cc_major, p) == cudaSuccess;
        X(T_F32) X(T_F16) X(T_BF16) X(T_F8_E4M3)
#undef X
#define X(TT) case TT: return (tier_t ? tlm_launch(k_ffn_gate_up_t<TT>, dim3(p.F / 32), dim3(128), wgemv_smem(TT), st, pdl, cc_major, p) \
                                      : tlm_launch(k_ffn_gate_up<TT>, dim3(p.F / 32), dim3(256), wgemv_smem(TT), st, pdl, cc_major, p)) == cudaSuccess;
        TLM_BLOCK_TYPES(X)
#undef X
        default: return false;
    }
}
#endif
#if defined(TLM_HOST_EMU)
static inline bool ffn_gate_up_emu(int t, const FfnGuArgs & p, bool tier_t = false) {
    switch (t) {
#define X(TT) case TT: ::tlm_emu::launch(::tlm_emu::dim(p.F / 32), ::tlm_emu::dim(256), wgemv_smem(TT), [&] { k_ffn_gate_up<TT>(p); }); return true;
        X(T_F32) X(T_F16) X(T_BF16) X(T_F8_E4M3)
#undef X
#define X(TT) case TT: { if (tier_t) ::tlm_emu::launch(::tlm_emu::dim(p.F / 32), ::tlm_emu::dim(128), wgemv_smem(TT), [&] { k_ffn_gate_up_t<TT>(p); }); \
                       else ::tlm_emu::launch(::tlm_emu::dim(p.F / 32), ::tlm_emu::dim(256), wgemv_smem(TT), [&] { k_ffn_gate_up<TT>(p); }); } return true;
        TLM_BLOCK_TYPES(X)
#undef X
        default: return false;
    }
}
#endif

} // namespace tlm
