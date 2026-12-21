// tierlm engine, kernel library: running whole kernels on the CPU (TLM_HOST_EMU), for parity tests on a machine
// without a GPU.
//
// wgemv.cuh emulates its kernel by calling the per-lane body in a loop; that works for kernels without barriers. The
// window kernels here have block barriers, shared memory, atomics and shuffles in the middle of their work, so instead
// every GPU thread of a block runs as a fiber (ucontext) on one OS thread:
//
//   - a warp shuffle stores the lane's value, waits for the warp's 32 fibers, reads the partner's value, waits again;
//     the butterfly reductions therefore add in exactly the order the GPU adds (gpu.h's tlm_warp_sum order)
//   - __syncthreads waits for every fiber of the block
//   - TLM_SHARED variables are function statics: shared by the block's fibers, as on the GPU (one block runs at a time)
//   - atomics are plain read-modify-writes (fibers only switch at barriers, so nothing interleaves)
//
// Blocks of a grid run one after another in x, y, z order; kernels must not depend on block order (none here do: the
// "last block finishes" patterns use counters, and any block may be last).
//
// The same kernel source then builds for CUDA, HIP and this emulator. Only names the kernels use are provided.
#pragma once

#if defined(TLM_HOST_EMU)
#include <ucontext.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <vector>

#if TLM_WS != 32
#error "host emulation runs 32-lane warps"
#endif

// x86-64: a stack switch saving only the callee-saved registers (no signal-mask system call as swapcontext makes),
// some 50 times faster; elsewhere ucontext.
#if defined(__x86_64__) && !defined(TLM_EMU_UCONTEXT)
#define TLM_EMU_FAST 1
extern "C" void tlm_emu_swap(void ** save_sp, void * load_sp);
__asm__(".text\n.weak tlm_emu_swap\n.type tlm_emu_swap,@function\ntlm_emu_swap:\n"
        "pushq %rbp\npushq %rbx\npushq %r12\npushq %r13\npushq %r14\npushq %r15\n"
        "movq %rsp, (%rdi)\nmovq %rsi, %rsp\n"
        "popq %r15\npopq %r14\npopq %r13\npopq %r12\npopq %rbx\npopq %rbp\nret\n");
#endif

// TLM_EMU_MT (tests of kernels whose blocks wait for each other): blocks run on several OS threads at once
// (launch_mt), each with its own block state; the kernels' shared memory is per thread and the atomics are real.
#if defined(TLM_EMU_MT)
#include <atomic>
#include <thread>
#define TLM_EMU_TLS thread_local
#else
#define TLM_EMU_TLS
#endif

namespace tlm_emu {

struct D3 { unsigned x = 1, y = 1, z = 1; };

struct State {
    D3 grid, block, bid;
    int nthreads = 0, cur = 0;
#if defined(TLM_EMU_FAST)
    std::vector<void *> sp;                   // each fiber's saved stack pointer
    void * sched_sp = nullptr;
#else
    std::vector<ucontext_t> ctx;
#endif
    std::vector<std::vector<char>> stacks;
    std::vector<int> st;                      // 0 run, 1 warp wait, 2 block wait, 3 done
    std::vector<unsigned> wait_gen;
    std::vector<int> warr;                    // per warp: arrivals at the current barrier
    std::vector<unsigned> wgen;               // per warp: barrier generation
    int barr = 0;
    unsigned bgen = 0;
    std::vector<uint64_t> slot;               // a lane's value during a shuffle
    std::vector<unsigned char> dsmem;         // dynamic shared memory
#if !defined(TLM_EMU_FAST)
    ucontext_t sched;
#endif
    std::function<void()> body;
};
inline int & poison() { static int b = 0xcd; return b; }          // what a block finds in its dynamic shared memory
inline State & S() { static TLM_EMU_TLS State s; return s; }

constexpr size_t kStack = 128 * 1024;

#if defined(TLM_EMU_FAST)
inline void yield_() { State & s = S(); tlm_emu_swap(&s.sp[(size_t) s.cur], s.sched_sp); }
#else
inline void yield_() { State & s = S(); swapcontext(&s.ctx[(size_t) s.cur], &s.sched); }
#endif

inline void warp_sync() {
    State & s = S();
    const int w = s.cur / 32, in_warp = std::min(32, s.nthreads - 32 * w);
    const unsigned g = s.wgen[(size_t) w];
    if (++s.warr[(size_t) w] == in_warp) { s.warr[(size_t) w] = 0; ++s.wgen[(size_t) w]; return; }
    s.st[(size_t) s.cur] = 1;
    s.wait_gen[(size_t) s.cur] = g;
    while (s.wgen[(size_t) w] == g) yield_();
    s.st[(size_t) s.cur] = 0;
}
inline void block_sync() {
    State & s = S();
    const unsigned g = s.bgen;
    if (++s.barr == s.nthreads) { s.barr = 0; ++s.bgen; return; }
    s.st[(size_t) s.cur] = 2;
    s.wait_gen[(size_t) s.cur] = g;
    while (s.bgen == g) yield_();
    s.st[(size_t) s.cur] = 0;
}

inline void tramp() {
    State & s = S();
    s.body();
    s.st[(size_t) s.cur] = 3;
#if defined(TLM_EMU_FAST)
    tlm_emu_swap(&s.sp[(size_t) s.cur], s.sched_sp);    // never resumed
    __builtin_unreachable();
#endif
}

inline void run_block() {
    State & s = S();
    const int n = s.nthreads;
    if ((int) s.stacks.size() < n) s.stacks.resize((size_t) n);
#if defined(TLM_EMU_FAST)
    s.sp.resize((size_t) n);
#else
    s.ctx.resize((size_t) n);
#endif
    s.st.assign((size_t) n, 0);
    s.wait_gen.assign((size_t) n, 0);
    s.warr.assign((size_t) (n + 31) / 32, 0);
    s.wgen.assign((size_t) (n + 31) / 32, 0);
    s.slot.assign((size_t) n, 0);
    s.barr = 0;
    s.bgen = 0;
    for (int i = 0; i < n; ++i) {
        if (s.stacks[(size_t) i].empty()) s.stacks[(size_t) i].resize(kStack);
#if defined(TLM_EMU_FAST)
        // initial frame: six callee-saved registers (0), then the entry as the return address, 16-byte aligned
        uintptr_t top = ((uintptr_t) s.stacks[(size_t) i].data() + kStack) & ~(uintptr_t) 15;
        void ** f = (void **) (top - 16);
        f[0] = (void *) &tramp;
        for (int r = 1; r <= 6; ++r) f[-r] = nullptr;
        s.sp[(size_t) i] = (void *) (f - 6);
#else
        getcontext(&s.ctx[(size_t) i]);
        s.ctx[(size_t) i].uc_stack.ss_sp = s.stacks[(size_t) i].data();
        s.ctx[(size_t) i].uc_stack.ss_size = kStack;
        s.ctx[(size_t) i].uc_link = &s.sched;
        makecontext(&s.ctx[(size_t) i], (void (*)()) tramp, 0);
#endif
    }
    for (;;) {
        bool any = false, progress = false;
        for (int i = 0; i < n; ++i) {
            const int stt = s.st[(size_t) i];
            if (stt == 3) continue;
            any = true;
            const bool ready = stt == 0 || (stt == 1 && s.wgen[(size_t) (i / 32)] != s.wait_gen[(size_t) i]) ||
                               (stt == 2 && s.bgen != s.wait_gen[(size_t) i]);
            if (!ready) continue;
            progress = true;
            s.cur = i;
#if defined(TLM_EMU_FAST)
            tlm_emu_swap(&s.sched_sp, s.sp[(size_t) i]);
#else
            swapcontext(&s.sched, &s.ctx[(size_t) i]);
#endif
        }
        if (!any) break;
        if (!progress) { std::fprintf(stderr, "tlm_emu: deadlock (threads waiting at different barriers)\n"); std::abort(); }
    }
}

// Run kernel body f (a callable that calls the kernel with its arguments) over a grid of blocks.
template <class F>
inline void launch(D3 grid, D3 block, size_t dyn_smem, F && f) {
    State & s = S();
    s.grid = grid;
    s.block = block;
    s.nthreads = (int) (block.x * block.y * block.z);
    if (s.dsmem.size() < dyn_smem) s.dsmem.resize(dyn_smem);
    s.body = [&] { f(); };
    for (unsigned z = 0; z < grid.z; ++z)
        for (unsigned y = 0; y < grid.y; ++y)
            for (unsigned x = 0; x < grid.x; ++x) {
                s.bid.x = x; s.bid.y = y; s.bid.z = z;
                std::memset(s.dsmem.data(), poison(), s.dsmem.size());    // garbage, as on the GPU
                run_block();
            }
}
#if defined(TLM_EMU_MT)
// The same grid with `resident` blocks running at a time, handed out in order as slots free up (as on a card's SMs).
template <class F>
inline void launch_mt(D3 grid, D3 block, size_t dyn_smem, int resident, F && f) {
    const unsigned nb = grid.x * grid.y * grid.z;
    std::atomic<unsigned> next{0};
    auto work = [&] {
        State & s = S();
        s.grid = grid; s.block = block; s.nthreads = (int) (block.x * block.y * block.z);
        s.dsmem.resize(dyn_smem);
        s.body = [&] { f(); };
        for (unsigned b; (b = next.fetch_add(1)) < nb;) {
            s.bid.x = b % grid.x; s.bid.y = b / grid.x % grid.y; s.bid.z = b / (grid.x * grid.y);
            std::memset(s.dsmem.data(), poison(), s.dsmem.size());
            run_block();
        }
    };
    std::vector<std::thread> t;
    for (int i = 0; i < resident; ++i) t.emplace_back(work);
    for (auto & x : t) x.join();
}
#endif
inline D3 dim(unsigned x, unsigned y = 1, unsigned z = 1) { D3 d; d.x = x; d.y = y; d.z = z; return d; }

inline D3 tidx() { const State & s = S(); D3 d; d.x = (unsigned) s.cur % s.block.x; d.y = (unsigned) s.cur / s.block.x % s.block.y; d.z = (unsigned) s.cur / (s.block.x * s.block.y); return d; }
inline D3 bidx() { return S().bid; }
inline D3 bdim() { return S().block; }
inline D3 gdim() { return S().grid; }
inline void * dyn_smem() { return S().dsmem.data(); }

template <typename T>
inline T shfl_idx(T v, int src) {             // src: absolute lane in the warp
    static_assert(sizeof(T) <= 8, "shuffle of up to 8 bytes");
    State & s = S();
    uint64_t b = 0;
    std::memcpy(&b, &v, sizeof(T));
    s.slot[(size_t) s.cur] = b;
    warp_sync();
    const int w = s.cur / 32;
    T r;
    std::memcpy(&r, &s.slot[(size_t) (32 * w + src)], sizeof(T));
    warp_sync();
    return r;
}

} // namespace tlm_emu

#define threadIdx (::tlm_emu::tidx())
#define blockIdx (::tlm_emu::bidx())
#define blockDim (::tlm_emu::bdim())
#define gridDim (::tlm_emu::gdim())
#ifndef __launch_bounds__
#define __launch_bounds__(...)
#endif
static inline void __syncthreads() { ::tlm_emu::block_sync(); }
#if defined(TLM_EMU_MT)
static inline void __threadfence() { __atomic_thread_fence(__ATOMIC_SEQ_CST); }
static inline int atomicAdd(int * p, int v) { return __atomic_fetch_add(p, v, __ATOMIC_SEQ_CST); }
static inline unsigned atomicAdd(unsigned * p, unsigned v) { return __atomic_fetch_add(p, v, __ATOMIC_SEQ_CST); }
#else
static inline void __threadfence() {}
static inline int atomicAdd(int * p, int v) { const int o = *p; *p = o + v; return o; }
static inline unsigned atomicAdd(unsigned * p, unsigned v) { const unsigned o = *p; *p = o + v; return o; }
#endif
static inline float rsqrtf(float x) { return 1.0f / std::sqrt(x); }

// gpu.h's lane functions, which it leaves out of host builds
static inline int tlm_lane() { return ::tlm_emu::S().cur % 32; }
template <typename T>
static inline T tlm_shfl_xor(T v, int lane_mask, int width = TLM_WS) {
    const int l = tlm_lane();
    return ::tlm_emu::shfl_idx(v, (l & ~(width - 1)) | ((l ^ lane_mask) & (width - 1)));
}
template <typename T>
static inline T tlm_shfl(T v, int src_lane, int width = TLM_WS) {
    const int l = tlm_lane();
    return ::tlm_emu::shfl_idx(v, (l & ~(width - 1)) + src_lane);
}
static inline uint64_t tlm_ballot(bool p) {
    uint64_t r = 0;
    for (int i = 0; i < 32; ++i) r |= (uint64_t) (::tlm_emu::shfl_idx((int) p, i) != 0) << i;
    return r;
}
template <int WIDTH = TLM_WS>
static inline float tlm_warp_sum(float v) {
    for (int o = WIDTH / 2; o > 0; o >>= 1) v += tlm_shfl_xor(v, o, WIDTH);
    return v;
}
template <int WIDTH = TLM_WS>
static inline int tlm_warp_sum(int v) {
    for (int o = WIDTH / 2; o > 0; o >>= 1) v += tlm_shfl_xor(v, o, WIDTH);
    return v;
}
template <int WIDTH = TLM_WS>
static inline float tlm_warp_max(float v) {
    for (int o = WIDTH / 2; o > 0; o >>= 1) v = std::fmax(v, tlm_shfl_xor(v, o, WIDTH));
    return v;
}
#endif // TLM_HOST_EMU
