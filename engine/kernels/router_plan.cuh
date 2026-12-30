// tierlm engine, kernel library: the experts' plan for a window, without a walk (router.cuh's router_plan, the same plan int for int).
//
// router_plan lets the thread of a pick walk the picks before it one at a time (is my expert new?), then the heads before it (which group am I?), then the
// picks after it (who else is in my group?): up to 3 x 64 steps in a row at 8 words, each waiting for the one before. Here the thread of a pick compares its
// expert with 32 picks at once into a bit mask. Everything follows from masks: the lowest bit is the group's head, the bits below its own its place in the
// group, the heads' bits below the head the group's number. Every pick writes its own entry.
//
// Used as router_plan is: by a whole block (128 or 256 threads), after a __syncthreads() that follows the picks. sel < -1: no group.
#pragma once
#include "router.cuh"

namespace tlm {

static __device__ __forceinline__ int rp_bits(uint32_t v) {
#if defined(TLM_HOST_EMU) || defined(TLM_HIP)
    return __builtin_popcount(v);
#else
    return __popc(v);
#endif
}
// the bits of word w that stand for slots below `slot`
static __device__ __forceinline__ uint32_t rp_below(int slot, int w) { return slot >= 32 * (w + 1) ? 0xffffffffu : slot <= 32 * w ? 0u : (1u << (slot - 32 * w)) - 1u; }

// slot i's group among nw words of 32 slots: its size, slot i's place in it, its first slot. A word at a time and only counts kept: few registers, since
// this sits in the router, whose blocks have to fit the card side by side.
struct RpAt { int m, at, first; };
static __device__ __forceinline__ RpAt rp_find(const int4 * s, int i, int e, int nw) {
    RpAt r;
    r.m = 0; r.at = 0; r.first = -1;
#pragma unroll 1
    for (int w = 0; w < nw; ++w) {
        uint32_t b = 0;
#pragma unroll
        for (int q = 0; q < 8; ++q) {
            const int4 v = s[8 * w + q];
            b |= ((uint32_t) (v.x == e) | (uint32_t) (v.y == e) << 1 | (uint32_t) (v.z == e) << 2 | (uint32_t) (v.w == e) << 3) << (4 * q);
        }
        r.m += rp_bits(b);
        r.at += rp_bits(b & rp_below(i, w));
        if (b && r.first < 0) r.first = 32 * w + rp_bits((b & (0u - b)) - 1u);
    }
    return r;
}

template <int TK = kTopkMax>
static __device__ __forceinline__ void router_plan_fast(const int * sel, int topk, int n, int * plan) {
    constexpr int WORDS = kWinMax * TK / 32;
    TLM_SHARED int4 s4[8 * WORDS];
    TLM_SHARED uint32_t s_head[WORDS];
    int * s_sel = (int *) s4;
    const int N = n * topk, nw = (N + 31) / 32, bd = (int) blockDim.x, lane = tlm_lane(), tid = (int) threadIdx.x;
    for (int i = tid; i < 32 * nw; i += bd) s_sel[i] = i < N ? ((const volatile int *) sel)[i] : -2;     // (-2: past the end, in no group)
    __syncthreads();
    int e = -2;
    RpAt r;
    r.m = 0; r.at = 0; r.first = 0;
    // first the heads: a bit a pick, a word a warp
#pragma unroll 1
    for (int i = tid; i < 32 * nw; i += bd) {
        e = s_sel[i];
        r = rp_find(s4, i, e, nw);
        const uint32_t h = (uint32_t) tlm_ballot(e >= -1 && r.at == 0);
        if (lane == 0) s_head[i / 32] = h;
    }
    __syncthreads();
#pragma unroll 1
    for (int i = tid; i < N; i += bd) {
        if (32 * nw > bd) { e = s_sel[i]; r = rp_find(s4, i, e, nw); }     // (more picks than threads: this round's again)
        if (e < -1) continue;
        int g = 0;                                                          // the group's number: the heads before its own
#pragma unroll 1
        for (int w = 0; w < nw; ++w) g += rp_bits(s_head[w] & rp_below(r.first, w));
        int * o = plan + 1 + (size_t) g * kPlanInts;
        if (r.at == 0) { o[0] = e; o[1] = r.m < kWinMax ? r.m : kWinMax; }
        if (r.at < kWinMax) { const int c = i / topk; o[2 + r.at] = c; o[2 + kWinMax + r.at] = i - c * topk; }
    }
    if (tid == 0) {
        int ng = 0;
#pragma unroll 1
        for (int w = 0; w < nw; ++w) ng += rp_bits(s_head[w]);
        plan[0] = ng;
    }
}
#define TLM_HAS_PLAN_FAST 1

} // namespace tlm
