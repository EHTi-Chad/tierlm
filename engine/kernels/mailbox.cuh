// tierlm engine, kernel library: the card's end of the RAM-expert mailbox (compartment 7; contracts: tlm/mailbox.h,
// worker: engine/cpu/worker.h). One split MoE layer, a window of n tokens (1..16, read from device memory):
//
//   router -> k_mbx_post -> k_exp_gate_up + k_exp_down (experts.cuh, VRAM picks only) -> k_mbx_combine
//                 |                                                                          ^
//                 +--> CPU worker (engine/cpu): the RAM picks, each pick's result alone ------+
//
//   k_mbx_post     reads the router's picks and the layer's slot_of (device, changed only between replies by live
//                  moves), and writes
//                    - sel_v [nmax][topk] for experts.cuh: the VRAM slot of each VRAM pick, -1 for a pick it must not
//                      run (RAM or skipped). experts.cuh treats -1 as "the shared expert", so with a shared expert in
//                      the launch the -1 picks are computed as one extra shared-expert group whose numbers nobody
//                      reads (a sink: one more read of the shared expert's weights, only in windows with RAM picks);
//                      without one they are skipped. A 1-line change in experts.cuh (sel < -1: nothing) would drop
//                      the sink; see MAILBOX_INTEGRATION.md.
//                    - where [nmax][topk]: MBX_VRAM, MBX_RAM or MBX_SKIP (hot-only steps drop RAM picks)
//                    - when some pick is in RAM: the mailbox's arrays in mapped pinned memory (n_tok, ids [n][topk]
//                      = expert id for RAM picks, -1 for the rest; w = the router's weights; x [n][x_dim] floats, the
//                      experts' input before 8-bit rounding), then a system-scope fence, then `posted` + 1. A window
//                      with no RAM pick posts nothing (no round trip).
//                  Every block copies a slice of x; the last block to finish (a counter) bumps `posted`.
//   k_mbx_combine  thread 0 of each block spins on `done` (mapped memory, a short sleep between reads) until it equals
//                  the posted number, the box's `failed` is set (by an earlier wait or by the host: cancellation), or
//                  the timeout passes (it then sets `failed`: the worker's end() and the core report the step as
//                  failed, never wrong numbers in silence; the RAM picks then add nothing). Then the combine.
//
// The combine order (the same arithmetic as experts.cuh's exp_down_finish, which it replaces for split layers):
//     s = 0;  for j = 0 .. topk-1 (pick order, as the router wrote them):  s = fma(w[c][j], y[c][j][r], s)
//             with y[c][j] = experts.cuh's yd for a VRAM pick, the worker's own result for that pick for a RAM pick,
//             and no term for a skipped pick;
//     then the shared expert:  s = fma(g_c, yd[c][topk][r], s),  g_c = sigmoid(sg[c]) (1 without a gate);
//     then  X[c][k][r] += s * inj[c][k]  for every copy k (or y[c][r] = s).
// Each pick enters at its own place with its own weight whichever side computed it, so moving an expert between VRAM
// and RAM changes a sum only by the difference of the two sides' numbers for that pick (8-bit input rounding and dot
// order; zero when they agree: tests/mailbox_emu.cpp's exact model checks it bit for bit), and a token's result never
// depends on the window width or on which other tokens share it. The worker answers each pick unweighted
// (engine/cpu expert_picks: the mailbox's out array is [n][topk][out_dim], sized by mbx_size below).
//
// Overlap: the post goes right after the router; the card then runs every VRAM pick and the shared expert while the CPU
// works, and only the combine waits. (Qwen4's next layer reads this layer's output, so nothing later can run earlier.)
//
// Memory order: the card writes the arrays, __threadfence_system, then `posted`; the worker (acquire) reads them, writes
// out, release fence, `done`. The combine reads `done`, fences, then reads out with volatile loads (mapped memory).
// HIP: the mailbox must be coherent (fine-grained) host memory (hipHostMallocMapped | hipHostMallocCoherent).
#pragma once
#include "kcommon.cuh"
#include "../include/tlm/mailbox.h"

#if defined(TLM_HOST_EMU)
#include <atomic>
#include <chrono>
#include <thread>
#endif

namespace tlm {

enum : int { MBX_VRAM = 0, MBX_RAM = 1, MBX_SKIP = 2 };
enum : int { MBX_ST_CNT = 0, MBX_ST_ACTIVE = 1, MBX_ST_SEQ = 2, MBX_ST_FAILED = 3, MBX_ST_INTS = 4 };

// Bytes of a mailbox whose out array holds each pick's own result ([max_tok][n_used][out_dim] floats).
static inline size_t mbx_size(int n_used, int max_tok, int x_dim, int out_dim) {
    return mb_size(n_used, max_tok, x_dim, n_used * out_dim);
}

// ---- device helpers ---------------------------------------------------------------------------------------------
#if defined(TLM_HOST_EMU)
static inline void mbx_fence_sys() { std::atomic_thread_fence(std::memory_order_seq_cst); }
static inline long long mbx_clock() {
    return (long long) std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
static inline void mbx_pause() { std::this_thread::yield(); }
#elif defined(TLM_HIP)
static __device__ __forceinline__ void mbx_fence_sys() { __builtin_amdgcn_fence(__ATOMIC_SEQ_CST, ""); }
// The real-time counter (100 MHz; the host converts the timeout with hipDeviceAttributeWallClockRate): RDNA3/4 (gfx11,
// gfx12) ask for it with a message, RDNA1/2 (gfx10: RX 5000 and 6000) read it with an instruction gfx11 dropped
static __device__ __forceinline__ long long mbx_clock() {
#if defined(__GFX10__)
    return (long long) __builtin_amdgcn_s_memrealtime();
#else
    return (long long) __builtin_amdgcn_s_sendmsg_rtnl(0x83);
#endif
}
static __device__ __forceinline__ void mbx_pause() { __builtin_amdgcn_s_sleep(2); }
#else
static __device__ __forceinline__ void mbx_fence_sys() { __threadfence_system(); }
static __device__ __forceinline__ long long mbx_clock() {           // nanoseconds (the global timer)
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return (long long) t;
}
static __device__ __forceinline__ void mbx_pause() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    __nanosleep(200);
#endif
}
#endif

static __device__ __forceinline__ uint32_t mbx_ld(const volatile uint32_t * p) {
#if defined(TLM_HOST_EMU)
    return __atomic_load_n((const uint32_t *) p, __ATOMIC_ACQUIRE);
#else
    return *p;
#endif
}
static __device__ __forceinline__ void mbx_st(volatile uint32_t * p, uint32_t v) {
#if defined(TLM_HOST_EMU)
    __atomic_store_n((uint32_t *) p, v, __ATOMIC_RELEASE);
#else
    *p = v;
#endif
}

// ---- k_mbx_post ---------------------------------------------------------------------------------------------------
struct MbxPostArgs {
    const int * sel; const float * wsel;    // the router's picks [n][topk] (expert ids) and weights
    int topk, nmax, n_expert;
    const int32_t * slot_of;                // device [n_expert]: VRAM slot or -1 (ExpertBank::slot_of)
    const int32_t * hot_only;               // device flag or null (StepArgs::hot_only): RAM picks dropped, nothing posted
    const float * x; int64_t x_stride;      // the experts' input floats: token c at x + c * x_stride
    int x_dim;
    int * sel_v;                            // out [nmax][topk] for experts.cuh
    int * where;                            // out [nmax][topk]: MBX_VRAM / MBX_RAM / MBX_SKIP
    Mailbox * mb;                           // device address of the mapped mailbox (ExpertBank::mailbox_dev)
    int32_t * mb_ids; float * mb_w, * mb_x; // device addresses of its arrays (mbx_bind_arrays)
    int * st;                               // device [MBX_ST_INTS], zero at bind; kept per layer
    const int * n_dev;
};

template <int NT = 256>
__global__ void __launch_bounds__(NT) k_mbx_post(const MbxPostArgs p) {
    TLM_SHARED int any_ram, last;
    tlm_pdl_wait();
    const int n = win_n(p.n_dev) < p.nmax ? win_n(p.n_dev) : p.nmax;
    const int np = n * p.topk;
    const bool hot = p.hot_only && *p.hot_only != 0;
    if (threadIdx.x == 0) any_ram = 0;
    __syncthreads();
    for (int i = (int) threadIdx.x; i < np; i += (int) blockDim.x) {
        const int e = p.sel[i];
        if (!hot && e >= 0 && e < p.n_expert && p.slot_of[e] < 0) any_ram = 1;   // (any writer: the same value)
    }
    __syncthreads();
    const bool post = any_ram != 0;
    if (blockIdx.x == 0) {
        for (int i = (int) threadIdx.x; i < np; i += (int) blockDim.x) {
            const int e = p.sel[i];
            const int s = e >= 0 && e < p.n_expert ? p.slot_of[e] : -1;
            const int w = e < 0 || e >= p.n_expert ? MBX_SKIP : s >= 0 ? MBX_VRAM : hot ? MBX_SKIP : MBX_RAM;
            p.sel_v[i] = w == MBX_VRAM ? s : -1;
            p.where[i] = w;
            if (post) { p.mb_ids[i] = w == MBX_RAM ? e : -1; p.mb_w[i] = p.wsel[i]; }
        }
        if (post && threadIdx.x == 0) p.mb->n_tok = n;
    }
    if (post) {
        const int64_t total = (int64_t) n * p.x_dim;
        for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < total; i += (int64_t) gridDim.x * blockDim.x) {
            const int64_t c = i / p.x_dim, k = i % p.x_dim;
            p.mb_x[i] = p.x[c * p.x_stride + k];
        }
    }
    mbx_fence_sys();                                    // this block's writes before the count
    __syncthreads();
    if (threadIdx.x == 0) {
        last = atomicAdd(p.st + MBX_ST_CNT, 1) == (int) gridDim.x - 1;
        if (last) {
            p.st[MBX_ST_CNT] = 0;
            mbx_fence_sys();                            // every block's writes before `posted`
            if (post) {
                const uint32_t seq = mbx_ld(&p.mb->posted) + 1u;
                p.st[MBX_ST_SEQ] = (int) seq;
                p.st[MBX_ST_ACTIVE] = 1;
                mbx_st(&p.mb->posted, seq);
            } else p.st[MBX_ST_ACTIVE] = 0;
        }
    }
    tlm_pdl_trigger();
}

// ---- k_mbx_combine ------------------------------------------------------------------------------------------------
struct MbxCombArgs {
    Mailbox * mb;                           // device address of the mapped mailbox
    const float * mb_out;                   // its out array [nmax][topk][E] (mbx_bind_arrays)
    const int * where; int * st;            // k_mbx_post's outputs (st: same layer)
    long long timeout;                      // clock ticks (CUDA: ns; HIP: real-time counter ticks); host: mbx_ticks
    const float * wsel;                     // the router's weights [n][topk]
    int has_shared; const float * sg;       // the shared expert in yd's slot topk (and its raw gate, or null: weight 1)
    const float * yd;                       // experts.cuh's yd [kWinMax][topk + 1][E]
    int E, topk, nmax;
    float * X; int64_t X_stride; const float * inj; int inj_stride; int HC;   // add into the copies, or
    float * y; int y_stride;                                                  // (X null) store
    const int * n_dev;
};

template <int NT = 128>
__global__ void __launch_bounds__(NT) k_mbx_combine(const MbxCombArgs p) {
    TLM_SHARED int use_cpu;
    tlm_pdl_wait();
    const int n = win_n(p.n_dev) < p.nmax ? win_n(p.n_dev) : p.nmax;
    if (threadIdx.x == 0) {
        int ok = 1;
        if (p.st[MBX_ST_ACTIVE]) {
            const uint32_t seq = (uint32_t) p.st[MBX_ST_SEQ];
            if (mbx_ld(&p.mb->failed)) ok = 0;
            else {
                const long long t0 = mbx_clock();
                while (mbx_ld(&p.mb->done) != seq) {
                    if (mbx_ld(&p.mb->failed) || mbx_clock() - t0 > p.timeout) { ok = 0; break; }
                    mbx_pause();
                }
            }
            if (!ok) { mbx_st(&p.mb->failed, 1u); p.st[MBX_ST_FAILED] = 1; }
            mbx_fence_sys();                            // `done` before the out array
        }
        use_cpu = ok;
    }
    __syncthreads();
    const volatile float * out = p.mb_out;
    const int r0 = (int) blockIdx.x * 32;
    for (int i = (int) threadIdx.x; i < n * 32; i += (int) blockDim.x) {
        const int c = i / 32, r = r0 + i % 32;
        float s = 0.0f;
        for (int j = 0; j < p.topk; ++j) {
            const int k = c * p.topk + j, w = p.where[k];
            if (w == MBX_SKIP || (w == MBX_RAM && !use_cpu)) continue;
            const float v = w == MBX_RAM ? out[(size_t) k * p.E + r] : p.yd[((size_t) c * (p.topk + 1) + j) * p.E + r];
            s = tlm_fma(p.wsel[k], v, s);
        }
        if (p.has_shared) {
            const float g = p.sg ? k_sigm(p.sg[c]) : 1.0f;
            s = tlm_fma(g, p.yd[((size_t) c * (p.topk + 1) + p.topk) * p.E + r], s);
        }
        if (p.X)
            for (int k = 0; k < p.HC; ++k) p.X[(size_t) c * p.X_stride + (size_t) k * p.E + r] += s * p.inj[(size_t) c * p.inj_stride + k];
        else p.y[(size_t) c * p.y_stride + r] = s;
    }
    tlm_pdl_trigger();
}

// ---- host helpers -------------------------------------------------------------------------------------------------
// The device addresses of a mailbox's arrays from its device address (the header's fixed fields must be set).
static inline void mbx_bind_arrays(const Mailbox & host_hdr, Mailbox * dev, MbxPostArgs * post, MbxCombArgs * comb) {
    char * b = (char *) dev;
    const int nu = host_hdr.n_used, mt = host_hdr.max_tok;
    if (post) {
        post->mb = dev;
        post->mb_ids = (int32_t *) (b + mb_ids_off(nu, mt));
        post->mb_w = (float *) (b + mb_w_off(nu, mt));
        post->mb_x = (float *) (b + mb_x_off(nu, mt));
    }
    if (comb) { comb->mb = dev; comb->mb_out = (const float *) (b + mb_out_off(nu, mt, host_hdr.x_dim)); }
}
// Blocks for k_mbx_post: enough to spread the x copy (one block a 2,048 numbers, 1..64).
static inline int mbx_post_blocks(int nmax, int x_dim) {
    const int b = (int) (((int64_t) nmax * x_dim + 2047) / 2048);
    return b < 1 ? 1 : b > 64 ? 64 : b;
}
// Timeout in the device clock's ticks: CUDA's global timer counts ns (clock_khz 0); HIP's real-time counter runs at
// hipDeviceAttributeWallClockRate kHz (100,000 on RDNA3/4).
static inline long long mbx_ticks(double ms, int clock_khz = 0) {
    return clock_khz > 0 ? (long long) (ms * clock_khz) : (long long) (ms * 1e6);
}

#if defined(TLM_HOST_EMU)
static inline void mbx_post_emu(const MbxPostArgs & p, int blocks) {
    ::tlm_emu::launch(::tlm_emu::dim((unsigned) blocks), ::tlm_emu::dim(256), 0, [&] { k_mbx_post<256>(p); });
}
static inline void mbx_combine_emu(const MbxCombArgs & p) {
    ::tlm_emu::launch(::tlm_emu::dim((unsigned) (p.E / 32)), ::tlm_emu::dim(128), 0, [&] { k_mbx_combine<128>(p); });
}
#elif !defined(TLM_HIP_SHIM) && !defined(TLM_NO_LAUNCH)
static inline cudaError_t mbx_post_launch(const MbxPostArgs & p, cudaStream_t s, int cc_major, bool pdl) {
    return tlm_launch(k_mbx_post<256>, dim3(mbx_post_blocks(p.nmax, p.x_dim)), dim3(256), 0, s, pdl, cc_major, p);
}
static inline cudaError_t mbx_combine_launch(const MbxCombArgs & p, cudaStream_t s, int cc_major, bool pdl) {
    return tlm_launch(k_mbx_combine<128>, dim3(p.E / 32), dim3(128), 0, s, pdl, cc_major, p);
}
#endif

} // namespace tlm
