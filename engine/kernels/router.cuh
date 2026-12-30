// tierlm engine, kernel library tier P: the experts' router for a window of tokens, product and pick in one launch
// (KERNEL_LIST K10; the token engine's router products + k_topk).
//
//   logits[c][e] = router[e] . h_c          (e < ne; the router read once for all n tokens)
//   sg[c]        = gate_s . h_c             (the shared expert's gate row, if any: raw, sigmoid applied by the reader)
//   then for each token, by the last block to finish (a counter, set back to 0 by that block):
//     RT_SOFTMAX  (qwen): p = softmax(logits); the top k of p; weights p, divided by their sum if renorm (at least
//                 2^-14, as the token engine), times wscale
//     RT_SIGMOID  (deepseek-style): p = sigmoid(logits); picked by p + bias[e]; weights p (renormed / scaled as above)
//     RT_SQRT_SOFTPLUS (DeepSeek V4): p = sqrt(log(1 + e^logit)), else as RT_SIGMOID
//   With a table the experts are the token's own (table[id][j]), in its order, their weights from the logits all the same.
//   Ties go to the lower expert id. sel[c][j], wsel[c][j] for j < k, in pick order (largest first).
//
// Weights: float types (F32 / F16 / BF16, as files keep routers) dotted with the float input h (exact products in a fixed
// order: lane l takes numbers l, l + 32, ...), or block types with the 8-bit input hq (wgemv's lane body).
#pragma once
#include "kcommon.cuh"

namespace tlm {

enum RouterMode : int { RT_SOFTMAX = 0, RT_SIGMOID = 1, RT_SQRT_SOFTPLUS = 2 };
constexpr int kExpertsMax = 512;                // experts a router kernel takes (16 a lane)
constexpr int kTopkMax = 16;
constexpr int kTopkWide = 24;                 // the most of the builds made for more picks a token (TK; Nemotron 3.5 Super: 22)

struct RouterArgs {
    const uint8_t * w; int64_t row_bytes;       // [ne rows][k]
    const uint8_t * wg; int64_t wg_row_bytes;   // shared expert gate: one row of the same type, or null
    const float * h; int h_stride;              // float input (float weights)
    const A8g * hq; int hq_stride;              // 8-bit input (block weights)
    int ne, k, topk;
    int mode, renorm;
    const float * bias;                         // RT_SIGMOID: [ne]
    float wscale;
    float * logits;                             // scratch [kWinMax][ne + 1]
    int * cnt;                                  // one counter, 0 before and after
    int * sel; float * wsel;                    // [kWinMax][topk]
    float * sg;                                 // [kWinMax] or null
    const int * n_dev;
    // (wave 8) or null: the window's expert groups for the experts kernels, made by the last block after the picks
    // (experts.cuh's exp_group order: groups by their first (token, pick) slot, members in slot order), at plan:
    // [0] the group count, then group g at 1 + g * kPlanInts: expert, m, tokens [16], picks [16]
    int * plan;
    const int * table, * tok;                   // or null: each token id's experts [ids][topk], the window's token ids
    const int32_t * slot_of; const int * hot;   // the HOT build: experts with slot_of < 0 (not in VRAM) aren't picked while *hot (a guess by the model itself)
};
constexpr int kPlanInts = 2 + 2 * kWinMax;
static inline size_t router_plan_ints(int topk) { return 1 + (size_t) kWinMax * topk * kPlanInts; }

// one row (warp) for every token: float weights x float input. Lane l takes numbers l, l + 32, ... in order; 32 of them
// a step with their weight loads issued together, and the token columns in branch-free groups (kcommon.cuh's layout):
// column c's sum is the same fma chain as one number at a time, so results are unchanged, but a row no longer waits for
// k / 32 dependent rounds of loads.
constexpr int kRtStep = 32;                         // numbers a lane takes a step (loads issued together)
template <int C0, int C1>
static __device__ __forceinline__ void router_cols_f(const RouterArgs & p, const float * w, int i0, int nv, int n, float * acc) {
#pragma unroll
    for (int c = C0; c < C1; ++c) {
        const float * h = p.h + (size_t) (c < n ? c : 0) * p.h_stride + i0;
#pragma unroll
        for (int t = 0; t < kRtStep; ++t)
            if (t < nv) acc[c] = tlm_fma(w[t], h[32 * t], acc[c]);
    }
}
#define TLM_RT_COLS(c0, c1, _) router_cols_f<c0, c1>(p, w, i0, nv, n, acc)
template <int T>
static __device__ __forceinline__ void router_row_f(const RouterArgs & p, const uint8_t * row, int n, float * acc) {
    const int lane = tlm_lane();
    for (int b = 0; b < p.k; b += kRtStep * TLM_WS) {
        const int i0 = b + lane;
        const int nv = (p.k - b) / TLM_WS < kRtStep ? (p.k - b) / TLM_WS : kRtStep;   // (the same for every lane: k % 32 == 0)
        float w[kRtStep];
#pragma unroll
        for (int t = 0; t < kRtStep; ++t) w[t] = t < nv ? wf<T>(row, i0 + 32 * t) : 0.0f;
        TLM_WGROUPS(n, TLM_RT_COLS, 0);
    }
}

// The picks of one token, by one warp: each lane holds experts lane, lane + 32, ...
// V4: the kernel's own build for DeepSeek V4 (RT_SQRT_SOFTPLUS, the table). In every model's kernel that code cost OLMoE 3 to 4% of its speed (Dec 26)
// HOT: for layers split between VRAM and RAM, a build of its own for the same reason
template <bool V4 = false, int TK = kTopkMax, bool HOT = false>
static __device__ __forceinline__ void router_pick(const RouterArgs & p, int c) {
    const int lane = tlm_lane();
    const volatile float * lg = p.logits + (size_t) c * (p.ne + 1);    // (written by other blocks)
    constexpr int PER = kExpertsMax / 32;
    float v[PER], key[PER];
    if (p.mode == RT_SOFTMAX) {
        float mx = -INFINITY;
#pragma unroll
        for (int i = 0; i < PER; ++i) { const int e = 32 * i + lane; v[i] = e < p.ne ? lg[e] : -INFINITY; mx = k_fmax(mx, v[i]); }
        mx = tlm_warp_max(mx);
        float s = 0.0f;
#pragma unroll
        for (int i = 0; i < PER; ++i) { const int e = 32 * i + lane; v[i] = e < p.ne ? k_exp(v[i] - mx) : 0.0f; s += v[i]; }
        s = tlm_warp_sum(s);
        const float inv = 1.0f / s;
#pragma unroll
        for (int i = 0; i < PER; ++i) { const int e = 32 * i + lane; v[i] *= inv; key[i] = e < p.ne ? v[i] : -INFINITY; }
    } else {
#pragma unroll
        for (int i = 0; i < PER; ++i) {
            const int e = 32 * i + lane;
            if constexpr (V4) v[i] = e < p.ne ? k_sqrt(k_softplus(lg[e])) : 0.0f;
            else v[i] = e < p.ne ? k_sigm(lg[e]) : 0.0f;
            key[i] = e < p.ne ? v[i] + (p.bias ? p.bias[e] : 0.0f) : -INFINITY;
        }
    }
    if constexpr (HOT) {
        if (p.hot && *(const volatile int *) p.hot) {
            float in = 0.0f;
#pragma unroll
            for (int i = 0; i < PER; ++i) { const int e = 32 * i + lane; if (e < p.ne && p.slot_of[e] >= 0) in += 1.0f; }
            if (tlm_warp_sum(in) >= (float) p.topk)                        // (too few in VRAM: all of them, as in a plain step)
#pragma unroll
                for (int i = 0; i < PER; ++i) { const int e = 32 * i + lane; if (e < p.ne && p.slot_of[e] < 0) key[i] = -INFINITY; }
        }
    }
    float wv[TK];
    int at[TK];
#pragma unroll
    for (int j = 0; j < TK; ++j) {
        wv[j] = 0.0f; at[j] = 0;
        if constexpr (V4)
            if (j < p.topk && p.table) {
                const int e = p.table[(size_t) p.tok[c] * p.topk + j];
                float x = 0.0f;
#pragma unroll
                for (int i = 0; i < PER; ++i) if (i == e / 32) x = v[i];
                wv[j] = tlm_shfl(x, e % 32); at[j] = e;
                continue;
            }
        if (j < p.topk) {                                                  // (the same for every lane)
            float best = -INFINITY, bw = 0.0f;
            int bi = 0x7fffffff;
#pragma unroll
            for (int i = 0; i < PER; ++i)
                if (key[i] > best) { best = key[i]; bw = v[i]; bi = 32 * i + lane; }  // (ascending ids: the first wins ties)
            for (int o = TLM_WS / 2; o > 0; o >>= 1) {
                const float ob = tlm_shfl_xor(best, o), ow = tlm_shfl_xor(bw, o);
                const int oi = tlm_shfl_xor(bi, o);
                if (ob > best || (ob == best && oi < bi)) { best = ob; bw = ow; bi = oi; }
            }
            wv[j] = bw; at[j] = bi;
#pragma unroll
            for (int i = 0; i < PER; ++i)
                if (32 * i + lane == bi) key[i] = -INFINITY;
        }
    }
    if (lane == 0) {
        float sum = 0.0f;
#pragma unroll
        for (int j = 0; j < TK; ++j) if (j < p.topk) sum += wv[j];
        const float div = p.renorm ? k_fmax(sum, 6.103515625e-5f) : 1.0f;
#pragma unroll
        for (int j = 0; j < TK; ++j) {
            if (j < p.topk) {
                p.sel[(size_t) c * p.topk + j] = at[j];
                p.wsel[(size_t) c * p.topk + j] = wv[j] / div * p.wscale;
            }
        }
        if (p.sg) p.sg[c] = lg[p.ne];
    }
}


// The expert plan (p.plan), by the whole last block after the picks are written. Slot i = (token i / topk, pick i % topk);
// a slot is its expert's group head if no earlier slot names the same expert (picks < -1: run elsewhere, no group).
template <int TK = kTopkMax>
static __device__ __forceinline__ void router_plan(const int * sel, int topk, int n, int * plan) {
    TLM_SHARED int s_sel[kWinMax * TK], s_head[kWinMax * TK];
    const int N = n * topk;
    for (int i = (int) threadIdx.x; i < N; i += (int) blockDim.x) s_sel[i] = ((const volatile int *) sel)[i];
    __syncthreads();
    for (int i = (int) threadIdx.x; i < N; i += (int) blockDim.x) {
        const int e = s_sel[i];
        bool head = e >= -1;
        for (int j = 0; j < i && head; ++j) head = s_sel[j] != e;
        s_head[i] = head;
    }
    __syncthreads();
    for (int i = (int) threadIdx.x; i < N; i += (int) blockDim.x) {
        if (!s_head[i]) continue;
        int g = 0;
        for (int j = 0; j < i; ++j) g += s_head[j];
        const int e = s_sel[i];
        int * o = plan + 1 + (size_t) g * kPlanInts;
        int m = 0;
        for (int j = i; j < N && m < kWinMax; ++j)
            if (s_sel[j] == e) { o[2 + m] = j / topk; o[2 + kWinMax + m] = j % topk; ++m; }
        o[0] = e; o[1] = m;
    }
    if (threadIdx.x == 0) {
        int ng = 0;
        for (int i = 0; i < N; ++i) ng += s_head[i];
        plan[0] = ng;
    }
}

} // namespace tlm
#include "router_plan.cuh"       // router_plan_fast: the same plan without a walk
namespace tlm {
template <int TK> static __device__ __forceinline__ void router_plan_fast(const int * sel, int topk, int n, int * plan);      // (whichever of the two files was asked for first)

// the plan alone for picks made elsewhere (one block, 128 threads); n from device memory
__global__ void __launch_bounds__(128) k_expert_plan(const int * sel, int topk, const int * n_dev, int * plan) {
    tlm_pdl_wait();
    router_plan(sel, topk, win_n(n_dev), plan);
    tlm_pdl_trigger();
}
#define TLM_HAS_PLAN 1

// Block: 4 warps, a row a warp (grid-stride over ne + 1 rows); any grid size. The last block picks for every token.
template <int T>
__global__ void TLM_LB1(128) k_router(const RouterArgs p) {
    TLM_DYN_SMEM(uint32_t, smem);
    TLM_SHARED int last;
    const Tabs t = tabs_setup<T>(smem);
    if (GridOf<T>::v >= 0) __syncthreads();
    tlm_pdl_wait();
    const int n = win_n(p.n_dev);
    const int warps = (int) blockDim.x / TLM_WS;
    const int rows = p.ne + (p.wg ? 1 : 0);
    for (int r = (int) blockIdx.x * warps + (int) threadIdx.x / TLM_WS; r < rows; r += (int) gridDim.x * warps) {
        const uint8_t * row = r < p.ne ? p.w + (int64_t) r * p.row_bytes : p.wg;
        float acc[kWinMax];
#pragma unroll
        for (int c = 0; c < kWinMax; ++c) acc[c] = 0.0f;
        if (IsFloat<T>::v) router_row_f<T>(p, row, n, acc);
        else {
            int coff[kWinMax];
#pragma unroll
            for (int c = 0; c < kWinMax; ++c) coff[c] = c * p.hq_stride;
            WLane<T, TLM_WS>::run(row, 0, p.k / 32, tlm_lane(), n, p.hq, coff, t, acc);
        }
        wreduce<TLM_WS>(acc, n);
        const float v = lane_pick(acc, tlm_lane());
        if (tlm_lane() < n) p.logits[(size_t) tlm_lane() * (p.ne + 1) + r] = v;
    }
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) {
        last = atomicAdd(p.cnt, 1) == (int) gridDim.x - 1;
        if (last) *p.cnt = 0;
    }
    __syncthreads();
    if (last) {
        __threadfence();
        for (int c = (int) threadIdx.x / TLM_WS; c < n; c += warps) router_pick(p, c);
        if (p.plan) {
            __syncthreads();
            router_plan(p.sel, p.topk, n, p.plan);
        }
    }
    tlm_pdl_trigger();
}

// The router for float weights, a whole block a row (TIERLM_Q4X_ROUTER2). k_router gives a row to one warp, whose lanes
// fetch their numbers in two dependent rounds that start only when the mixer before has finished. Here 256 threads share
// a row, so each holds at most kRxPer of its numbers: one round of loads, issued before the dependency wait (weights are
// constant), so they arrive during the mixer's tail. The block takes kRxRows rows and reads the inputs once for them;
// the last block picks 8 tokens at a time. Same outputs as k_router (logits in another summing order, so not bit for bit
// with it); a token's numbers don't depend on the window's width.
constexpr int kRxThreads = 256, kRxWarps = 8, kRxPer = 8, kRxRows = 2;
template <int PER = kRxPer>
static inline bool router_x_ok(int t, const RouterArgs & p) {
    return (t == T_F32 || t == T_F16 || t == T_BF16) && p.k % kRxThreads == 0 && p.k / kRxThreads <= PER && p.ne <= kExpertsMax;
}
static inline int router_x_blocks(const RouterArgs & p) { return (p.ne + (p.wg ? 1 : 0) + kRxRows - 1) / kRxRows; }

template <int C0, int C1, int PER>
static __device__ __forceinline__ void router_x_cols(const RouterArgs & p, const float (*w)[PER], int per, float (*acc)[kWinMax]) {
#pragma unroll
    for (int c = C0; c < C1; ++c) {
        const float * h = p.h + (size_t) c * p.h_stride + threadIdx.x;
#pragma unroll
        for (int i = 0; i < PER; ++i) {
            if (i >= per) continue;
            const float x = h[(size_t) i * kRxThreads];
#pragma unroll
            for (int r = 0; r < kRxRows; ++r) acc[r][c] = tlm_fma(w[r][i], x, acc[r][c]);
        }
    }
}

template <int T, int PER = kRxPer, bool V4 = false, int TK = kTopkMax, bool HOT = false, bool FAST = false>              // (PER: numbers a thread holds at most, 256 PER a row; FAST: router_plan_fast)
__global__ void TLM_LB1(256) k_router_x(const RouterArgs p) {
    TLM_SHARED float part[kRxRows][32][kRxWarps];
    TLM_SHARED int last;
    const int tid = (int) threadIdx.x, lane = tlm_lane(), warp = tid / TLM_WS;
    const int rows = p.ne + (p.wg ? 1 : 0), r0 = (int) blockIdx.x * kRxRows, per = p.k / kRxThreads;
    float w[kRxRows][PER];
#pragma unroll
    for (int r = 0; r < kRxRows; ++r) {
        const int e = r0 + r;
        const uint8_t * row = e < p.ne ? p.w + (int64_t) e * p.row_bytes : p.wg;
#pragma unroll
        for (int i = 0; i < PER; ++i) w[r][i] = e < rows && i < per ? wf<T>(row, tid + i * kRxThreads) : 0.0f;
    }
    tlm_pdl_wait();
    const int n = win_n(p.n_dev);
    float acc[kRxRows][kWinMax];
#pragma unroll
    for (int r = 0; r < kRxRows; ++r)
#pragma unroll
        for (int c = 0; c < kWinMax; ++c) acc[r][c] = 0.0f;
    router_x_cols<0, 1>(p, w, per, acc);
    if (n > 1) router_x_cols<1, 2>(p, w, per, acc);
    if (n > 2) router_x_cols<2, 4>(p, w, per, acc);
    if (n > 4) router_x_cols<4, 8>(p, w, per, acc);
    if (n > 8) router_x_cols<8, 16>(p, w, per, acc);
#pragma unroll
    for (int r = 0; r < kRxRows; ++r) {
        wreduce<TLM_WS>(acc[r], n);
        const float v = lane_pick(acc[r], lane);
        if (lane < n) part[r][lane][warp] = v;
    }
    __syncthreads();
    if (warp < kRxRows && lane < n && r0 + warp < rows) {
        const float * q = part[warp][lane];
        p.logits[(size_t) lane * (p.ne + 1) + r0 + warp] = ((q[0] + q[4]) + (q[2] + q[6])) + ((q[1] + q[5]) + (q[3] + q[7]));
    }
    __threadfence();
    __syncthreads();
    if (tid == 0) {
        last = atomicAdd(p.cnt, 1) == (int) gridDim.x - 1;
        if (last) *p.cnt = 0;
    }
    __syncthreads();
    tlm_pdl_trigger();                  // (the experts' blocks may take their places now; they wait for this grid's end)
    if (last) {
        __threadfence();
        for (int c = warp; c < n; c += kRxWarps) router_pick<V4, TK, HOT>(p, c);
        if (p.plan) {
            __syncthreads();
            if constexpr (FAST) router_plan_fast<TK>(p.sel, p.topk, n, p.plan);
            else router_plan<TK>(p.sel, p.topk, n, p.plan);
        }
    }
}
#define TLM_HAS_ROUTER_X 1

#if defined(TLM_HOST_EMU)
static inline bool router_x_emu(int t, const RouterArgs & p) {
    if (!router_x_ok(t, p)) return false;
    const auto g = ::tlm_emu::dim(router_x_blocks(p));
    switch (t) {
#define X(TT) case TT: ::tlm_emu::launch(g, ::tlm_emu::dim(kRxThreads), 0, [&] { k_router_x<TT>(p); }); return true;
        X(T_F32) X(T_F16) X(T_BF16)
#undef X
        default: return false;
    }
}
static inline bool router_emu(int t, const RouterArgs & p, int blocks = 4) {
    switch (t) {
#define X(TT) case TT: ::tlm_emu::launch(::tlm_emu::dim(blocks), ::tlm_emu::dim(128), wgemv_smem(TT), [&] { k_router<TT>(p); }); return true;
        TLM_BLOCK_TYPES(X) X(T_F32) X(T_F16) X(T_BF16)
#undef X
        default: return false;
    }
}
#endif

} // namespace tlm
