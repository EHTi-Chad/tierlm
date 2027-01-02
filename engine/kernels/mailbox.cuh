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
#include <cstdlib>

#if defined(TLM_HOST_EMU)
#include <atomic>
#include <chrono>
#include <thread>
#endif

namespace tlm {

constexpr int kMbxPicks = 256;              // most picks a window has where the card takes a share (16 tokens, 16 picks)
struct alignas(16) MbxQuad { uint32_t a, b, c, d; };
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
    // The card's share: of a window's R experts in RAM it brings over some itself (k_mbx_fetch) and works them out with the VRAM picks, while the
    // worker does the rest. How many goes by R alone, never by time, so the same picks give the same numbers: R share_a - share_b, share_max at most;
    // the most picked first (an expert costs the worker more with every pick, the card hardly). They run as slots cap2, cap2 + 1, ...
    int share_max, cap2; float share_a, share_b;   // (share_max 0: none)
    int * fetch;                                   // out [1 + share_max]: how many, their expert ids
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
        TLM_SHARED int s_e[kMbxPicks], s_key[kMbxPicks], s_to[kMbxPicks], s_r[2];
        const bool share = p.share_max > 0 && post && np <= kMbxPicks;
        if (p.share_max > 0) {
            if (share) {
                for (int i = (int) threadIdx.x; i < np; i += (int) blockDim.x) {
                    const int e = p.sel[i];
                    s_e[i] = e >= 0 && e < p.n_expert && p.slot_of[e] < 0 ? e : -1;
                }
                __syncthreads();
                for (int i = (int) threadIdx.x; i < np; i += (int) blockDim.x) {       // an expert's first pick stands for it: its key, more picks first, then earlier
                    int cnt = 0, first = i;
                    for (int j = np - 1; j >= 0; --j) if (s_e[j] == s_e[i]) { ++cnt; first = j; }
                    s_key[i] = s_e[i] >= 0 && first == i ? cnt * kMbxPicks + (kMbxPicks - 1 - i) : -1;
                }
                __syncthreads();
                if (threadIdx.x == 0) {
                    int R = 0;
                    for (int i = 0; i < np; ++i) R += s_key[i] >= 0;
                    int c = (int) ((float) R * p.share_a - p.share_b);
                    c = c < 0 ? 0 : c > p.share_max ? p.share_max : c;
                    s_r[0] = c < R ? c : R - 1;                                         // (the worker always has one: it was posted)
                    p.fetch[0] = s_r[0];
                }
                __syncthreads();
                for (int i = (int) threadIdx.x; i < np; i += (int) blockDim.x) {
                    int rank = -1;
                    if (s_key[i] >= 0) { rank = 0; for (int j = 0; j < np; ++j) rank += s_key[j] > s_key[i]; }
                    s_to[i] = rank >= 0 && rank < s_r[0] ? rank : -1;
                    if (s_to[i] >= 0) p.fetch[1 + rank] = s_e[i];
                }
            } else if (threadIdx.x == 0) p.fetch[0] = 0;
            __syncthreads();
        }
        for (int i = (int) threadIdx.x; i < np; i += (int) blockDim.x) {
            const int e = p.sel[i];
            int s = e >= 0 && e < p.n_expert ? p.slot_of[e] : -1;
            if (share && s_e[i] >= 0) for (int j = 0; j < np; ++j) if (s_e[j] == s_e[i] && s_to[j] >= 0) s = p.cap2 + s_to[j];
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

// ---- k_mbx_fetch --------------------------------------------------------------------------------------------------
// Copies the experts k_mbx_post kept for the card from the PC's memory (pinned) into the card's scratch, all parts. Measured on an RTX 5080,
// PCIe 5.0 x16, DDR5-6000: 1.7 MB in 39 us alone (44 GB/s), 58 us with seven threads reading RAM beside it, which hardly slow down.
struct MbxFetchArgs {
    const int * fetch;                      // k_mbx_post's
    const int32_t * ram_of;                 // device [n_expert]: the expert's place in RAM, counted from src
    int parts;                              // 1..4 of: gate_up, gate, up, down
    const uint8_t * src[4]; int64_t bytes[4];   // the place 0 (the card's address of it), bytes an expert (a multiple of 16)
    uint8_t * dst[4];                       // scratch: expert j of the list at dst + j * bytes
    const float * sc_id; float * sc; int n_expert, sc_stride, cap2;   // per-expert scales [4][n_expert] by id -> [4][sc_stride] by slot, or null
};
__global__ void k_mbx_fetch(const MbxFetchArgs p) {
    tlm_pdl_wait();
    const int c = p.fetch[0];
    constexpr int L = 4;                    // reads on their way at once, a thread
    int64_t at[5] = {0, 0, 0, 0, 0};        // where each part starts in an expert, 16-byte pieces
#if !defined(TLM_HOST_EMU)
#pragma unroll
#endif
    for (int q = 0; q < 4; ++q) at[q + 1] = at[q] + (q < p.parts ? p.bytes[q] / 16 : 0);
    // (one numbering over every part of every expert, so all of them are asked for together)
    const int64_t total = at[4] * c;
    for (int64_t u = (int64_t) blockIdx.x * blockDim.x * L + threadIdx.x; u < total; u += (int64_t) gridDim.x * blockDim.x * L) {
        MbxQuad v[L]; MbxQuad * d[L];
#if !defined(TLM_HOST_EMU)
#pragma unroll
#endif
        for (int k = 0; k < L; ++k) {
            const int64_t g = u + k * (int64_t) blockDim.x;
            d[k] = nullptr;
            if (g < total) {
                const int j = (int) (g / at[4]);
                const int64_t r = g - j * at[4];
                const int q = r >= at[3] && p.parts > 3 ? 3 : r >= at[2] && p.parts > 2 ? 2 : r >= at[1] && p.parts > 1 ? 1 : 0;
                const int64_t i = r - at[q];
                v[k] = ((const MbxQuad *) (p.src[q] + (int64_t) p.ram_of[p.fetch[1 + j]] * p.bytes[q]))[i];
                d[k] = (MbxQuad *) (p.dst[q] + (int64_t) j * p.bytes[q]) + i;
            }
        }
#if !defined(TLM_HOST_EMU)
#pragma unroll
#endif
        for (int k = 0; k < L; ++k) if (d[k]) *d[k] = v[k];
    }
    if (p.sc_id && blockIdx.x == 0 && threadIdx.x < 4)
        for (int j = 0; j < c; ++j)
            p.sc[(size_t) threadIdx.x * p.sc_stride + p.cap2 + j] = p.sc_id[(size_t) threadIdx.x * p.n_expert + p.fetch[1 + j]];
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
    int32_t * tm;                           // null, or (developers: TIERLM_Q4X_GAPS=1) where block 0 leaves its ns: waiting for the worker, then reading and adding
    int read_ahead;                         // a token's picks asked for together, not each after the last one's answer (TIERLM_MBX_READ=0: one after the other)
    int clock_every;                        // the wait asks the card's clock and the box's `failed` every so many looks at `done` (TIERLM_MBX_CLOCK=n; 0 or 1: at every look, as before)
};

template <int NT = 128>
__global__ void __launch_bounds__(NT) k_mbx_combine(const MbxCombArgs p) {
    TLM_SHARED int use_cpu;
    tlm_pdl_wait();
    const int n = win_n(p.n_dev) < p.nmax ? win_n(p.n_dev) : p.nmax;
    const bool timed = p.tm && blockIdx.x == 0 && threadIdx.x == 0;
    const long long tm0 = timed ? mbx_clock() : 0;
    if (threadIdx.x == 0) {
        int ok = 1;
        if (p.st[MBX_ST_ACTIVE]) {
            const uint32_t seq = (uint32_t) p.st[MBX_ST_SEQ];
            if (mbx_ld(&p.mb->failed)) ok = 0;
            else {
                const long long t0 = mbx_clock();
                const int every = p.clock_every > 1 ? p.clock_every : 1;
                int looks = 0;
                while (mbx_ld(&p.mb->done) != seq) {
                    if (++looks >= every) {
                        looks = 0;
                        if (mbx_ld(&p.mb->failed) || mbx_clock() - t0 > p.timeout) { ok = 0; break; }
                    }
                    mbx_pause();
                }
            }
            if (!ok) { mbx_st(&p.mb->failed, 1u); p.st[MBX_ST_FAILED] = 1; }
            mbx_fence_sys();                            // `done` before the out array
        }
        use_cpu = ok;
    }
    __syncthreads();
    const long long tm1 = timed ? mbx_clock() : 0;
    const volatile float * out = p.mb_out;
    const int r0 = (int) blockIdx.x * 32;
    for (int i = (int) threadIdx.x; i < n * 32; i += (int) blockDim.x) {
        const int c = i / 32, r = r0 + i % 32;
        float s = 0.0f;
        // (the worker's answers sit in the PC's memory, about a microsecond away: eight reads on their way at once, then the same sum in the same order)
        if (p.read_ahead)
            for (int j0 = 0; j0 < p.topk; j0 += 8) {
                float v[8], w8[8];
                int on[8];
#if !defined(TLM_HOST_EMU)
#pragma unroll
#endif
                for (int q = 0; q < 8; ++q) {
                    const int j = j0 + q, k = c * p.topk + (j < p.topk ? j : j0), w = p.where[k];
                    on[q] = j < p.topk && w != MBX_SKIP && (w != MBX_RAM || use_cpu);
                    w8[q] = p.wsel[k];
                    v[q] = 0.0f;
                    if (on[q]) {
                        const volatile float * at = w == MBX_RAM ? out + (size_t) k * p.E + r : p.yd + ((size_t) c * (p.topk + 1) + j) * p.E + r;
                        v[q] = *at;
                    }
                }
#if !defined(TLM_HOST_EMU)
#pragma unroll
#endif
                for (int q = 0; q < 8; ++q) if (on[q]) s = tlm_fma(w8[q], v[q], s);
            }
        else for (int j = 0; j < p.topk; ++j) {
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
    if (timed) { const long long tm2 = mbx_clock(); p.tm[0] = p.st[MBX_ST_ACTIVE] ? (int) (tm1 - tm0) : 0; p.tm[1] = (int) (tm2 - tm1); }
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
    if (comb) {
        static const bool timed = std::getenv("TIERLM_Q4X_GAPS") && std::getenv("TIERLM_Q4X_GAPS")[0] == '1';
        static const bool ahead = !(std::getenv("TIERLM_MBX_READ") && std::getenv("TIERLM_MBX_READ")[0] == '0');
        comb->mb = dev; comb->mb_out = (const float *) (b + mb_out_off(nu, mt, host_hdr.x_dim));
        comb->tm = timed ? dev->pad2 : nullptr;
        comb->read_ahead = ahead ? 1 : 0;
        static const int every = std::getenv("TIERLM_MBX_CLOCK") ? std::atoi(std::getenv("TIERLM_MBX_CLOCK")) : 0;
        comb->clock_every = every > 1 ? (every > 4096 ? 4096 : every) : 0;
    }
}
// Blocks for k_mbx_post: enough to spread the x copy (one block a 2,048 numbers, 1..64).
static inline int mbx_post_blocks(int nmax, int x_dim) {
    const int b = (int) (((int64_t) nmax * x_dim + 2047) / 2048);
    return b < 1 ? 1 : b > 64 ? 64 : b;
}
// ---- the load's probe (TIERLM_Q4X_PROBE=1): what this card and its driver take for the engine's smallest steps ----
#if !defined(TLM_HOST_EMU)
__global__ void __launch_bounds__(32) k_probe_nop(int * out) { if (threadIdx.x == 0) out[0] = out[0] + 1; }
// box [2] in mapped memory: the card writes seq into box[0] as k_mbx_post does, then waits for the host's answer in box[1] as k_mbx_combine does
__global__ void __launch_bounds__(32) k_probe_wait(volatile uint32_t * box, uint32_t seq, long long timeout, int every) {
    if (threadIdx.x != 0) return;
    mbx_fence_sys();
    mbx_st(&box[0], seq);
    const long long t0 = mbx_clock();
    int looks = 0;
    while (mbx_ld(&box[1]) != seq) {
        if (++looks >= every) { looks = 0; if (mbx_clock() - t0 > timeout) break; }
        mbx_pause();
    }
}
#endif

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
