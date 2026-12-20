// A small SIMT emulator for the parity tests: runs the qwen4exp family's real kernel source on the CPU, one fiber a GPU
// thread, so __syncthreads, warp shuffles and per-block shared memory behave as on the card (blocks run one after
// another). Built with TLM_HOST_EMU (gpu.h's host mode) plus this file; x86-64 Linux only (own 6-register context
// switch, no signal-mask syscalls, so a step of the tiny model takes seconds, not minutes).
//
// What it models: a block's threads, warps of TLM_WS lanes, block barriers, warp-synchronous shuffles (every live lane
// of the warp must reach the same shuffle, as with a full mask on the card), static and dynamic shared memory, atomics
// (trivially: one fiber runs at a time). What it doesn't: memory ordering between blocks (blocks run in order, so a
// kernel that depends on block order would pass here and fail on a card: the kernels don't), timing, PDL.
#pragma once
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <vector>

struct emu_u3 { unsigned x = 0, y = 0, z = 0; };
struct dim3 {
    unsigned x, y, z;
    dim3(unsigned a = 1, unsigned b = 1, unsigned c = 1) : x(a), y(b), z(c) {}
};
inline emu_u3 threadIdx, blockIdx, blockDim, gridDim;

namespace emu {

extern "C" void emu_swap(void ** save_sp, void * new_sp);
asm(R"(
    .text
    .globl emu_swap
    .type emu_swap, @function
emu_swap:
    pushq %rbp
    pushq %rbx
    pushq %r12
    pushq %r13
    pushq %r14
    pushq %r15
    movq %rsp, (%rdi)
    movq %rsi, %rsp
    popq %r15
    popq %r14
    popq %r13
    popq %r12
    popq %rbx
    popq %rbp
    ret
    .size emu_swap, .-emu_swap
)");

enum St : uint8_t { RUN, WAIT_WARP, WAIT_BLOCK, DONE };
struct Fiber {
    void * sp = nullptr;
    St st = RUN;
    unsigned tid = 0;
    unsigned shfl_phase = 0;
};

constexpr size_t kStack = 64 * 1024;
struct Sched {
    std::vector<Fiber> f;
    std::vector<char *> stacks;
    void * sched_sp = nullptr;
    Fiber * cur = nullptr;
    const std::function<void()> * job = nullptr;
    unsigned nthreads = 0, nwarps = 0;
    std::vector<unsigned> warp_live, warp_arrived;
    unsigned block_live = 0, block_arrived = 0;
    std::vector<uint64_t> slots;            // [warp][2][32]: shuffle exchange
    std::vector<uint8_t> dyn;               // dynamic shared memory
};
inline Sched & S() { static Sched s; return s; }

inline unsigned lane_of(unsigned t) { return t % 32; }
inline unsigned warp_of(unsigned t) { return t / 32; }

inline void set_ids(const Fiber & fb) {
    const unsigned bx = blockDim.x, by = blockDim.y;
    threadIdx.x = fb.tid % bx;
    threadIdx.y = (fb.tid / bx) % by;
    threadIdx.z = fb.tid / (bx * by);
}

inline void yield() { emu_swap(&S().cur->sp, S().sched_sp); }

inline void release_warp(unsigned w) {
    Sched & s = S();
    for (unsigned l = 0; l < 32; ++l) {
        const unsigned t = w * 32 + l;
        if (t < s.nthreads && s.f[t].st == WAIT_WARP) s.f[t].st = RUN;
    }
    s.warp_arrived[w] = 0;
}
inline void release_block() {
    Sched & s = S();
    for (auto & fb : s.f) if (fb.st == WAIT_BLOCK) fb.st = RUN;
    s.block_arrived = 0;
}

inline void warp_barrier() {
    Sched & s = S();
    const unsigned w = warp_of(s.cur->tid);
    if (s.warp_arrived[w] + 1 == s.warp_live[w]) { release_warp(w); return; }
    ++s.warp_arrived[w];
    s.cur->st = WAIT_WARP;
    yield();
    set_ids(*s.cur);
}
inline void block_barrier() {
    Sched & s = S();
    if (s.block_arrived + 1 == s.block_live) { release_block(); return; }
    ++s.block_arrived;
    s.cur->st = WAIT_BLOCK;
    yield();
    set_ids(*s.cur);
}

[[noreturn]] inline void trampoline() {
    Sched & s = S();
    (*s.job)();
    Fiber * me = s.cur;
    me->st = DONE;
    const unsigned w = warp_of(me->tid);
    --s.warp_live[w];
    --s.block_live;
    if (s.warp_live[w] && s.warp_arrived[w] == s.warp_live[w]) release_warp(w);
    if (s.block_live && s.block_arrived == s.block_live) release_block();
    emu_swap(&me->sp, s.sched_sp);
    std::abort();
}

inline void run_block(unsigned nthreads, const std::function<void()> & job) {
    Sched & s = S();
    while (s.stacks.size() < nthreads) s.stacks.push_back((char *) std::aligned_alloc(64, kStack));
    s.f.assign(nthreads, Fiber{});
    s.nthreads = nthreads;
    s.nwarps = (nthreads + 31) / 32;
    s.warp_live.assign(s.nwarps, 0);
    s.warp_arrived.assign(s.nwarps, 0);
    s.slots.assign((size_t) s.nwarps * 64, 0);
    for (unsigned t = 0; t < nthreads; ++t) ++s.warp_live[t / 32];
    s.block_live = nthreads;
    s.block_arrived = 0;
    s.job = &job;
    for (unsigned t = 0; t < nthreads; ++t) {
        Fiber & fb = s.f[t];
        fb.tid = t;
        uint64_t * top = (uint64_t *) (s.stacks[t] + kStack);
        *--top = 0;                                         // (fake return address of the trampoline)
        *--top = (uint64_t) (void *) &trampoline;           // ret target
        for (int r = 0; r < 6; ++r) *--top = 0;             // rbp rbx r12..r15
        fb.sp = top;
    }
    for (;;) {
        bool any = false, alive = false;
        for (unsigned t = 0; t < nthreads; ++t) {
            Fiber & fb = s.f[t];
            if (fb.st != DONE) alive = true;
            if (fb.st != RUN) continue;
            any = true;
            s.cur = &fb;
            set_ids(fb);
            emu_swap(&s.sched_sp, fb.sp);
        }
        if (!alive) break;
        if (!any) { std::fprintf(stderr, "emu: deadlock (threads waiting at barriers that can't complete)\n"); std::abort(); }
    }
}

// Runs kernel body `job` over the grid (blocks in x, then y, then z order).
inline void launch(dim3 g, dim3 b, size_t smem, const std::function<void()> & job) {
    Sched & s = S();
    if (s.dyn.size() < smem + 16) s.dyn.resize(smem + 16);
    gridDim.x = g.x; gridDim.y = g.y; gridDim.z = g.z;
    blockDim.x = b.x; blockDim.y = b.y; blockDim.z = b.z;
    const unsigned nt = b.x * b.y * b.z;
    for (unsigned z = 0; z < g.z; ++z)
        for (unsigned y = 0; y < g.y; ++y)
            for (unsigned x = 0; x < g.x; ++x) {
                blockIdx.x = x; blockIdx.y = y; blockIdx.z = z;
                std::memset(s.dyn.data(), 0xff, smem);   // (shared memory starts as garbage: NaN-looking bytes)
                run_block(nt, job);
            }
}

template <typename T> inline T shfl_idx(T v, unsigned src) {
    static_assert(sizeof(T) <= 8, "shuffle of up to 8 bytes");
    Sched & s = S();
    Fiber & me = *s.cur;
    const unsigned w = warp_of(me.tid), lane = lane_of(me.tid), ph = me.shfl_phase & 1;
    uint64_t * buf = s.slots.data() + (size_t) w * 64 + ph * 32;
    uint64_t raw = 0; std::memcpy(&raw, &v, sizeof(T));
    buf[lane] = raw;
    warp_barrier();
    me.shfl_phase++;
    T r; std::memcpy(&r, &buf[src % 32], sizeof(T));
    (void) lane;
    return r;
}

} // namespace emu

// ---- the device names the kernels use ----
inline void __syncthreads() { emu::block_barrier(); }
inline void __threadfence() {}
inline int atomicAdd(int * p, int v) { const int o = *p; *p = o + v; return o; }
inline unsigned atomicAdd(unsigned * p, unsigned v) { const unsigned o = *p; *p = o + v; return o; }
inline float __int_as_float(int v) { float f; std::memcpy(&f, &v, 4); return f; }
inline uint32_t __float_as_uint(float f) { uint32_t v; std::memcpy(&v, &f, 4); return v; }
inline float rsqrtf(float x) { return 1.0f / std::sqrt(x); }
using std::min;
using std::max;
#define TLM_EMU_DYN_SMEM() ((void *) emu::S().dyn.data())

// lanes (gpu.h leaves these out in host mode, where wgemv uses array reductions instead)
static inline int tlm_lane() { return (int) (emu::S().cur->tid % 32); }
template <typename T> static inline T tlm_shfl_xor(T v, int m, int width = 32) {
    const int l = tlm_lane();
    return emu::shfl_idx(v, (unsigned) ((l & ~(width - 1)) | ((l ^ m) & (width - 1))));
}
template <typename T> static inline T tlm_shfl(T v, int src, int width = 32) {
    const int l = tlm_lane();
    return emu::shfl_idx(v, (unsigned) ((l & ~(width - 1)) + src));
}
template <int WIDTH = 32> static inline float tlm_warp_sum(float v) { for (int o = WIDTH / 2; o > 0; o >>= 1) v += tlm_shfl_xor(v, o, WIDTH); return v; }
template <int WIDTH = 32> static inline int tlm_warp_sum(int v) { for (int o = WIDTH / 2; o > 0; o >>= 1) v += tlm_shfl_xor(v, o, WIDTH); return v; }
template <int WIDTH = 32> static inline float tlm_warp_max(float v) { for (int o = WIDTH / 2; o > 0; o >>= 1) v = std::fmax(v, tlm_shfl_xor(v, o, WIDTH)); return v; }
struct float4 { float x, y, z, w; };
