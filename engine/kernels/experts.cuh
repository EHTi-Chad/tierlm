// tierlm engine, kernel library tier P: the routed experts for a window of tokens, grouped by expert
// (KERNEL_LIST K11 + K12; QWEN4_DECODE_BUDGET section 6, "extra routed experts": the second lever).
//
// Each picked expert's weights are read once for all the window's tokens that picked it. The grouping is made inside
// the kernels from the router's picks, with no plan kernel: a block slot is one (token c, pick j) pair; the slot runs
// only if (c, j) is the first pair, in (token, pick) order, that names its expert; it then gathers every pair of the
// window naming the same expert (a token names an expert at most once, so at most n) and does them together. Later
// pairs of the same expert leave at once. One extra slot is the shared expert, for all n tokens.
//
//   k_exp_gate_up: a = silu(gate . x_c * sg_e) * (up . x_c * su_e) per row of the expert's F, as 8-bit blocks
//                  act[(c * (topk + 1) + j)][F / 32] (j = topk: the shared expert)
//   k_exp_down:    yd[c][j][r] = down_e[r] . act_cj * sd_e; the last block to finish a span of 32 rows sums that span for
//                  every token, in pick order: out = sum_j wsel[c][j] yd[c][j] + g_c yd[c][topk], g_c = sigmoid(sg[c]) (or
//                  1 without a gate), and adds it to every copy k of X with inj[c][k] (hyper-connections) or stores it.
//
// A token's results never depend on which other tokens share its experts or on n: every (token, pick) dot is its own
// sequence of operations, and the combine order is fixed.
//
// Grids: (F / 32, nmax * topk + 1) and (E / 32, nmax * topk + 1), nmax = the widest window the launch serves (the graph's
// width; n <= nmax is read from device memory).
#pragma once
#include "mma_rows.cuh"
#include "router.cuh"

namespace tlm {

struct ExpGuArgs {
    const uint8_t * g; int64_t g_row_bytes, g_exp_bytes;    // gate [experts][F rows][K]
    const uint8_t * u; int64_t u_row_bytes, u_exp_bytes;    // up (a gate_up tensor: u = g + F rows, same expert stride)
    const float * sc_g, * sc_u;                             // each expert's scale (NVFP4 files), or null
    const uint8_t * shg, * shu; int64_t sh_row_bytes;       // the shared expert's gate and up (same type), or null
    float sh_sc_g, sh_sc_u;
    int F, K, topk, nmax;
    const int * sel;                                        // [n][topk]
    const A8g * x; int x_stride;                            // the experts' input: token c at x + c * x_stride
    A8g * act;                                              // [n][topk + 1][F / 32]
    const int * n_dev;
    // (wave 7) the shared expert's own width: Fs rows (0: F), the activation's blocks a pair (0: F / 32; with Fs: at
    // least max(F, Fs) / 32), and grid x = max(F, Fs) / 32. Its own weight type: k_exp_gate_up_mx<T, TS>.
    int Fs, act_stride;
    const int * plan;                                       // (wave 8) router.cuh's expert plan for these picks, or null
    float clamp, clamp_s;                                   // DeepSeek V4: the limit on SwiGLU's inputs (0: none), the shared expert's
    const uint8_t * g2, * u2; int cap2;                     // slots from cap2 on lie at g2, u2 instead (experts brought from RAM, mailbox.cuh); 0: none
};
static __device__ __forceinline__ const uint8_t * exp_at(const uint8_t * w, const uint8_t * w2, int cap2, int e, int64_t bytes) {
    return cap2 && e >= cap2 ? w2 + (int64_t) (e - cap2) * bytes : w + (int64_t) e * bytes;
}

struct ExpDownArgs {
    const uint8_t * d; int64_t row_bytes, exp_bytes;        // down [experts][E rows][F]
    const float * sc;
    const uint8_t * shd; int64_t sh_row_bytes; float sh_sc; // shared expert's down, or null
    int E, F, topk, nmax;
    const int * sel; const float * wsel;                    // [n][topk]
    const float * sg;                                       // [n] the shared expert's raw gate, or null (weight 1)
    const A8g * act;                                        // k_exp_gate_up's output
    float * yd;                                             // scratch [kWinMax][topk + 1][E]
    int * cnt;                                              // [E / 32] counters, 0 before and after
    float * X; int64_t X_stride; const float * inj; int inj_stride; int HC;     // add into the copies, or
    float * y; int y_stride;                                                    // (X null) store
    const int * n_dev;
    // (wave 7) Fs, act_stride: as ExpGuArgs (the shared expert's down has Fs columns). inj null with X set: a plain add
    // into the copies (no multiplier vector). no_combine: skip the counters and the combine (a caller that combines
    // itself, e.g. mailbox.cuh's k_mbx_combine; yd is then the output).
    int Fs, act_stride, no_combine;
    const int * plan;                                       // (wave 8) router.cuh's expert plan for these picks, or null
    const uint8_t * d2; int cap2;                           // as ExpGuArgs
    int group;                                              // 1: xp_combine reads all its numbers together, then sums them in the same order
};
static __device__ __host__ __forceinline__ int exp_act_fb(int F, int act_stride) { return act_stride ? act_stride : F / 32; }

static __device__ __forceinline__ int exp_popc(uint64_t v) {
#if defined(__clang__) || defined(TLM_HOST_EMU)
    return __builtin_popcountll(v);
#else
    return __popcll(v);
#endif
}
// The block's group: warp 0 finds it (32 picks a step, ballots); every thread reads it from shared memory after the
// barrier. Returns the expert (-1: the shared expert) and m pairs (token, pick); m = 0: nothing for this block.
// The same group as a scan in (token, pick) order: the slot's pair is the first naming its expert, then every pair from
// the slot on naming it, in order (at most kWinMax). The warp only spreads the scan over lanes: one coalesced read of the
// picks instead of up to 2 n topk dependent reads by one thread.
// With a plan (router.cuh: the same groups, listed once by the router), block slot g < the group count takes group g and
// the other routed slots have nothing; the shared slot is as without. A group's members are the same either way.
static __device__ __forceinline__ void exp_group(const int * sel, int topk, int nmax, int n, int slot, int & e_out, int & m_out,
                                                 int * tl, int * jl, const int * plan = nullptr) {
    TLM_SHARED int s_e, s_m;
    if (plan && slot != nmax * topk) {
        if ((int) threadIdx.x < TLM_WS) {
            const int lane = (int) threadIdx.x;
            int e = -1, m = 0;
            if (slot < plan[0]) {
                const int * g = plan + 1 + (size_t) slot * kPlanInts;
                e = g[0]; m = g[1];
                if (lane < m) { tl[lane] = g[2 + lane]; jl[lane] = g[2 + kWinMax + lane]; }
            }
            if (lane == 0) { s_e = e; s_m = m; }
        }
        __syncthreads();
        e_out = s_e; m_out = s_m;
        return;
    }
    if ((int) threadIdx.x < TLM_WS) {
        const int lane = (int) threadIdx.x, N = n * topk;
        int m = 0, e = -1;
        if (slot == nmax * topk) {                              // the shared expert: every token
            if (lane < n) { tl[lane] = lane; jl[lane] = topk; }
            if (n > TLM_WS)
                for (int c = lane + TLM_WS; c < n; c += TLM_WS) { tl[c] = c; jl[c] = topk; }
            m = n;
        } else if (slot < N && sel[slot] >= -1) {            // (sel < -1: a pick run elsewhere, nothing here)
            e = sel[slot];
            bool first = true;
            for (int i0 = 0; i0 < slot && first; i0 += TLM_WS) {
                const int i = i0 + lane;
                first = tlm_ballot(i < slot && sel[i] == e) == 0;
            }
            if (first)
                for (int i0 = slot; i0 < N && m < kWinMax; i0 += TLM_WS) {
                    const int i = i0 + lane;
                    const bool hit = i < N && sel[i] == e;
                    const uint64_t b = tlm_ballot(hit);
                    const int at = m + exp_popc(b & ((1ull << lane) - 1ull));
                    if (hit && at < kWinMax) { tl[at] = i / topk; jl[at] = i % topk; }
                    m += exp_popc(b);
                    if (m > kWinMax) m = kWinMax;
                }
        }
        if (lane == 0) { s_e = e; s_m = m; }
    }
    __syncthreads();
    e_out = s_e; m_out = s_m;
}

// The end of every down block: count it (also blocks with nothing to do); the last of a 32-row span's blocks combines
// the span for every token, in pick order, and adds it to the copies (or stores it).
static __device__ __forceinline__ void exp_down_finish(const ExpDownArgs & p, int n, int r0) {
    TLM_SHARED int last;
    if (p.no_combine) return;
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) {
        last = atomicAdd(p.cnt + blockIdx.x, 1) == (int) gridDim.y - 1;
        if (last) p.cnt[blockIdx.x] = 0;
    }
    __syncthreads();
    if (last) {
        __threadfence();
        const volatile float * yd = p.yd;
        for (int i = (int) threadIdx.x; i < n * 32; i += (int) blockDim.x) {
            const int c = i / 32, r = r0 + i % 32;
            float s = 0.0f;
            for (int j = 0; j < p.topk; ++j) s = tlm_fma(p.wsel[(size_t) c * p.topk + j], yd[((size_t) c * (p.topk + 1) + j) * p.E + r], s);
            if (p.shd) {
                const float g = p.sg ? k_sigm(p.sg[c]) : 1.0f;
                s = tlm_fma(g, yd[((size_t) c * (p.topk + 1) + p.topk) * p.E + r], s);
            }
            if (p.X)
                for (int k = 0; k < p.HC; ++k) p.X[(size_t) c * p.X_stride + (size_t) k * p.E + r] += p.inj ? s * p.inj[(size_t) c * p.inj_stride + k] : s;
            else p.y[(size_t) c * p.y_stride + r] = s;
        }
    }
}

// The body of a gate/up block for the group (e, m): its 32 rows' a for every pair into `as`, then 8-bit blocks.
// 256 threads: 8 warps, 4 rows (gate and up) each, of the block's 32. SOFT: Inkling 2's activation, clamp and clamp_s its limits.
template <int T, bool SOFT = false>
static __device__ __forceinline__ void exp_gu_body(const ExpGuArgs & p, int e, int m, const int * tl, const int * jl, const Tabs & t,
                                                   float (*as)[32]) {
    const uint8_t * gw = e < 0 ? p.shg : exp_at(p.g, p.g2, p.cap2, e, p.g_exp_bytes);
    const uint8_t * uw = e < 0 ? p.shu : exp_at(p.u, p.u2, p.cap2, e, p.u_exp_bytes);
    const int64_t grb = e < 0 ? p.sh_row_bytes : p.g_row_bytes, urb = e < 0 ? p.sh_row_bytes : p.u_row_bytes;
    const float sg = e < 0 ? p.sh_sc_g : p.sc_g ? p.sc_g[e] : 1.0f;
    const float su = e < 0 ? p.sh_sc_u : p.sc_u ? p.sc_u[e] : 1.0f;
    int coff[kWinMax];
#pragma unroll
    for (int c = 0; c < kWinMax; ++c) coff[c] = c < m ? tl[c] * p.x_stride : 0;
    const int lane = tlm_lane(), wid = (int) threadIdx.x / TLM_WS, nw = (int) blockDim.x / TLM_WS;
    const int f0 = (int) blockIdx.x * 32;
    for (int i = 0; i < 32 / nw; ++i) {
        const int fl = wid * (32 / nw) + i, f = f0 + fl;
        float gv, uv;
        if constexpr (!HasMin<T>::v) {                          // gate and up of row f in one pass (shared activation loads)
            float ag[kWinMax], au[kWinMax];
#pragma unroll
            for (int c = 0; c < kWinMax; ++c) { ag[c] = 0.0f; au[c] = 0.0f; }
            WLane2<T, TLM_WS>::run(gw + (int64_t) f * grb, uw + (int64_t) f * urb, 0, p.K / 32, lane, m, p.x, coff, t, ag, au);
            wreduce2<TLM_WS>(ag, au, m);
            gv = lane_pick(ag, lane); uv = lane_pick(au, lane);
        } else {                                                // (formats with a min term: one row at a time, fewer registers)
            float acc[kWinMax];
#pragma unroll
            for (int c = 0; c < kWinMax; ++c) acc[c] = 0.0f;
            WLane<T, TLM_WS>::run(gw + (int64_t) f * grb, 0, p.K / 32, lane, m, p.x, coff, t, acc);
            wreduce<TLM_WS>(acc, m);
            gv = lane_pick(acc, lane);
#pragma unroll
            for (int c = 0; c < kWinMax; ++c) acc[c] = 0.0f;
            WLane<T, TLM_WS>::run(uw + (int64_t) f * urb, 0, p.K / 32, lane, m, p.x, coff, t, acc);
            wreduce<TLM_WS>(acc, m);
            uv = lane_pick(acc, lane);
        }
        if (lane < m) as[lane][fl] = SOFT ? k_swiglu_soft(gv * sg, uv * su, p.clamp, p.clamp_s) : k_swiglu(gv * sg, uv * su, e < 0 ? p.clamp_s : p.clamp);
    }
    __syncthreads();
    const int fb = exp_act_fb(p.F, p.act_stride);
    for (int c = wid; c < m; c += nw)
        a8_put(p.act + ((size_t) tl[c] * (p.topk + 1) + jl[c]) * fb + blockIdx.x, as[c][lane]);
}
// the group's width: the shared expert's Fs when set
static __device__ __forceinline__ int exp_width(int e, int F, int Fs) { return e < 0 && Fs ? Fs : F; }

template <int T>
__global__ void __launch_bounds__(256) k_exp_gate_up(const ExpGuArgs p) {
    TLM_DYN_SMEM(uint32_t, smem);
    TLM_SHARED int tl[kWinMax], jl[kWinMax];
    TLM_SHARED float as[kWinMax][32];
    const Tabs t = tabs_setup<T>(smem);
    tlm_pdl_wait();
    const int n = win_n(p.n_dev) < p.nmax ? win_n(p.n_dev) : p.nmax;
    int e, m;
    exp_group(p.sel, p.topk, p.nmax, n, (int) blockIdx.y, e, m, tl, jl, p.plan);       // (its barrier also covers the code books)
    if (m == 0 || (e < 0 && !p.shg) || (int) blockIdx.x * 32 >= exp_width(e, p.F, p.Fs)) return;
    exp_gu_body<T>(p, e, m, tl, jl, t, as);
    tlm_pdl_trigger();
}
// The shared expert in its own weight type TS (a format without code books in shared memory: Q8_0, the K-quants, the
// legacy quants, floats, MXFP4 / NVFP4), the routed experts in T: one launch. Same grid, outputs and arithmetic per slot as
// k_exp_gate_up<T> for the routed slots and k_exp_gate_up<TS> for the shared slot.
template <int T, int TS>
__global__ void TLM_LB1(256) k_exp_gate_up_mx(const ExpGuArgs p) {
    static_assert(GridOf<TS>::v < 0, "the shared expert's type must not need code books in shared memory");
    TLM_DYN_SMEM(uint32_t, smem);
    TLM_SHARED int tl[kWinMax], jl[kWinMax];
    TLM_SHARED float as[kWinMax][32];
    const Tabs t = tabs_setup<T>(smem);
    tlm_pdl_wait();
    const int n = win_n(p.n_dev) < p.nmax ? win_n(p.n_dev) : p.nmax;
    int e, m;
    exp_group(p.sel, p.topk, p.nmax, n, (int) blockIdx.y, e, m, tl, jl, p.plan);
    if (m == 0 || (e < 0 && !p.shg) || (int) blockIdx.x * 32 >= exp_width(e, p.F, p.Fs)) return;
    if (e < 0) exp_gu_body<TS>(p, e, m, tl, jl, Tabs{nullptr}, as);
    else exp_gu_body<T>(p, e, m, tl, jl, t, as);
    tlm_pdl_trigger();
}

// The body of a down block for the group (e, m) (m > 0, weights present). 128 threads: 4 warps, 8 rows each of the
// block's 32, four rows a pass (16 lanes a row, F = 512 is 16 units; each 16 lanes take two rows sharing loads).
template <int T>
static __device__ __forceinline__ void exp_down_body(const ExpDownArgs & p, int e, int m, const int * tl, const int * jl, const Tabs & t, int r0) {
    const int lane = tlm_lane(), wid = (int) threadIdx.x / TLM_WS, nw = (int) blockDim.x / TLM_WS;
    const int fb = exp_act_fb(p.F, p.act_stride);              // the activation's blocks a pair
    const int units = exp_width(e, p.F, p.Fs) / 32;
    const uint8_t * dw = e < 0 ? p.shd : exp_at(p.d, p.d2, p.cap2, e, p.exp_bytes);
    const int64_t rb_ = e < 0 ? p.sh_row_bytes : p.row_bytes;
    const float sc = e < 0 ? p.sh_sc : p.sc ? p.sc[e] : 1.0f;
    int coff[kWinMax];
#pragma unroll
    for (int c = 0; c < kWinMax; ++c) coff[c] = c < m ? (tl[c] * (p.topk + 1) + jl[c]) * fb : 0;
    const int half = lane / 16, sub = lane % 16;
    // rows of warp wid: r0 + 8 wid + 0..7; a pass takes 4 (half h: rows + h and + h + 2), each row's sums as one at a time
    for (int i = 0; i < 32 / nw / 4; ++i) {
        const int ra = r0 + wid * (32 / nw) + 4 * i + half, rb = ra + 2;
        float aa[kWinMax], ab[kWinMax];
#pragma unroll
        for (int c = 0; c < kWinMax; ++c) { aa[c] = 0.0f; ab[c] = 0.0f; }
        WLane2<T, 16>::run(dw + (int64_t) ra * rb_, dw + (int64_t) rb * rb_, 0, units, sub, m, p.act, coff, t, aa, ab);
        wreduce2<16>(aa, ab, m);
        const float va = lane_pick(aa, sub), vb = lane_pick(ab, sub);
        if (sub < m) {
            float * yd = p.yd + ((size_t) tl[sub] * (p.topk + 1) + jl[sub]) * p.E;
            yd[ra] = va * sc;
            yd[rb] = vb * sc;
        }
    }
}

template <int T>
__global__ void __launch_bounds__(128) k_exp_down(const ExpDownArgs p) {
    TLM_DYN_SMEM(uint32_t, smem);
    TLM_SHARED int tl[kWinMax], jl[kWinMax];
    const Tabs t = tabs_setup<T>(smem);
    tlm_pdl_wait();
    const int n = win_n(p.n_dev) < p.nmax ? win_n(p.n_dev) : p.nmax;
    int e, m;
    exp_group(p.sel, p.topk, p.nmax, n, (int) blockIdx.y, e, m, tl, jl, p.plan);
    const int r0 = (int) blockIdx.x * 32;
    if (m > 0 && (e >= 0 || p.shd)) exp_down_body<T>(p, e, m, tl, jl, t, r0);
    exp_down_finish(p, n, r0);
    tlm_pdl_trigger();
}
template <int T, int TS>
__global__ void TLM_LB1(128) k_exp_down_mx(const ExpDownArgs p) {
    static_assert(GridOf<TS>::v < 0, "the shared expert's type must not need code books in shared memory");
    TLM_DYN_SMEM(uint32_t, smem);
    TLM_SHARED int tl[kWinMax], jl[kWinMax];
    const Tabs t = tabs_setup<T>(smem);
    tlm_pdl_wait();
    const int n = win_n(p.n_dev) < p.nmax ? win_n(p.n_dev) : p.nmax;
    int e, m;
    exp_group(p.sel, p.topk, p.nmax, n, (int) blockIdx.y, e, m, tl, jl, p.plan);
    const int r0 = (int) blockIdx.x * 32;
    if (m > 0 && e < 0 && p.shd) exp_down_body<TS>(p, e, m, tl, jl, Tabs{nullptr}, r0);
    else if (m > 0 && e >= 0) exp_down_body<T>(p, e, m, tl, jl, t, r0);
    exp_down_finish(p, n, r0);
    tlm_pdl_trigger();
}

// ---- tier T: the same two kernels on the int8 tensor cores (mma_rows.cuh); same grids, same outputs and counters ----
#if defined(TLM_HAS_MMA_I8)
// gate/up: 128 threads, warp 0 / 1: gate rows 0-15 / 16-31 of the block's 32, warp 2 / 3: up rows.
template <int T>
static __device__ __forceinline__ void exp_gu_body_t(const ExpGuArgs & p, int e, int m, const int * tl, const int * jl, const Tabs & t,
                                                     MmaWarpSmem * ws, float (*gs)[32], float (*us)[32]) {
    const int wid = (int) threadIdx.x / TLM_WS, lane = tlm_lane();
    const bool up = wid >= 2;
    const uint8_t * w = up ? (e < 0 ? p.shu : exp_at(p.u, p.u2, p.cap2, e, p.u_exp_bytes)) : (e < 0 ? p.shg : exp_at(p.g, p.g2, p.cap2, e, p.g_exp_bytes));
    const int64_t rb = e < 0 ? p.sh_row_bytes : up ? p.u_row_bytes : p.g_row_bytes;
    const int f0 = (int) blockIdx.x * 32 + 16 * (wid & 1);
    int coff[kWinMax];
#pragma unroll
    for (int c = 0; c < kWinMax; ++c) coff[c] = c < m ? tl[c] * p.x_stride : 0;
    mma_rows16<T>(w + (int64_t) f0 * rb, rb, 16, 0, p.K / 32, p.x, coff, m, t, ws[wid], (up ? &us[0][0] : &gs[0][0]) + 16 * (wid & 1), 32);
    __syncthreads();
    const float sg = e < 0 ? p.sh_sc_g : p.sc_g ? p.sc_g[e] : 1.0f;
    const float su = e < 0 ? p.sh_sc_u : p.sc_u ? p.sc_u[e] : 1.0f;
    const int fb = exp_act_fb(p.F, p.act_stride);
    for (int c = wid; c < m; c += 4)
        a8_put(p.act + ((size_t) tl[c] * (p.topk + 1) + jl[c]) * fb + blockIdx.x, k_swiglu(gs[c][lane] * sg, us[c][lane] * su, e < 0 ? p.clamp_s : p.clamp));
}
// down: 64 threads, warp 0 / 1: rows 0-15 / 16-31 of the block's 32.
template <int T>
static __device__ __forceinline__ void exp_down_body_t(const ExpDownArgs & p, int e, int m, const int * tl, const int * jl, const Tabs & t,
                                                       MmaWarpSmem * ws, float (*ys)[32], int r0) {
    const int wid = (int) threadIdx.x / TLM_WS;
    const int fb = exp_act_fb(p.F, p.act_stride);
    const int units = exp_width(e, p.F, p.Fs) / 32;
    const uint8_t * dw = e < 0 ? p.shd : exp_at(p.d, p.d2, p.cap2, e, p.exp_bytes);
    const int64_t rb = e < 0 ? p.sh_row_bytes : p.row_bytes;
    const float sc = e < 0 ? p.sh_sc : p.sc ? p.sc[e] : 1.0f;
    int coff[kWinMax];
#pragma unroll
    for (int c = 0; c < kWinMax; ++c) coff[c] = c < m ? (tl[c] * (p.topk + 1) + jl[c]) * fb : 0;
    mma_rows16<T>(dw + (int64_t) (r0 + 16 * wid) * rb, rb, 16, 0, units, p.act, coff, m, t, ws[wid], &ys[0][16 * wid], 32);
    __syncthreads();
    for (int i = (int) threadIdx.x; i < m * 32; i += (int) blockDim.x) {
        const int c = i / 32, r = i % 32;
        p.yd[((size_t) tl[c] * (p.topk + 1) + jl[c]) * p.E + r0 + r] = ys[c][r] * sc;
    }
}
#endif

template <int T>
__global__ void __launch_bounds__(128) k_exp_gate_up_t(const ExpGuArgs p) {
#if defined(TLM_HAS_MMA_I8)
    TLM_DYN_SMEM(uint32_t, smem);
    TLM_SHARED int tl[kWinMax], jl[kWinMax];
    TLM_SHARED MmaWarpSmem ws[4];
    TLM_SHARED float gs[kWinMax][32], us[kWinMax][32];
    const Tabs t = tabs_setup<T>(smem);
    tlm_pdl_wait();
    const int n = win_n(p.n_dev) < p.nmax ? win_n(p.n_dev) : p.nmax;
    int e, m;
    exp_group(p.sel, p.topk, p.nmax, n, (int) blockIdx.y, e, m, tl, jl, p.plan);
    if (m == 0 || (e < 0 && !p.shg) || (int) blockIdx.x * 32 >= exp_width(e, p.F, p.Fs)) return;
    exp_gu_body_t<T>(p, e, m, tl, jl, t, ws, gs, us);
    tlm_pdl_trigger();
#endif
}
template <int T, int TS>
__global__ void __launch_bounds__(128) k_exp_gate_up_t_mx(const ExpGuArgs p) {
#if defined(TLM_HAS_MMA_I8)
    static_assert(GridOf<TS>::v < 0, "the shared expert's type must not need code books in shared memory");
    TLM_DYN_SMEM(uint32_t, smem);
    TLM_SHARED int tl[kWinMax], jl[kWinMax];
    TLM_SHARED MmaWarpSmem ws[4];
    TLM_SHARED float gs[kWinMax][32], us[kWinMax][32];
    const Tabs t = tabs_setup<T>(smem);
    tlm_pdl_wait();
    const int n = win_n(p.n_dev) < p.nmax ? win_n(p.n_dev) : p.nmax;
    int e, m;
    exp_group(p.sel, p.topk, p.nmax, n, (int) blockIdx.y, e, m, tl, jl, p.plan);
    if (m == 0 || (e < 0 && !p.shg) || (int) blockIdx.x * 32 >= exp_width(e, p.F, p.Fs)) return;
    if (e < 0) exp_gu_body_t<TS>(p, e, m, tl, jl, Tabs{nullptr}, ws, gs, us);
    else exp_gu_body_t<T>(p, e, m, tl, jl, t, ws, gs, us);
    tlm_pdl_trigger();
#endif
}

template <int T>
__global__ void __launch_bounds__(64) k_exp_down_t(const ExpDownArgs p) {
#if defined(TLM_HAS_MMA_I8)
    TLM_DYN_SMEM(uint32_t, smem);
    TLM_SHARED int tl[kWinMax], jl[kWinMax];
    TLM_SHARED MmaWarpSmem ws[2];
    TLM_SHARED float ys[kWinMax][32];
    const Tabs t = tabs_setup<T>(smem);
    tlm_pdl_wait();
    const int n = win_n(p.n_dev) < p.nmax ? win_n(p.n_dev) : p.nmax;
    int e, m;
    exp_group(p.sel, p.topk, p.nmax, n, (int) blockIdx.y, e, m, tl, jl, p.plan);
    const int r0 = (int) blockIdx.x * 32;
    if (m > 0 && (e >= 0 || p.shd)) exp_down_body_t<T>(p, e, m, tl, jl, t, ws, ys, r0);
    exp_down_finish(p, n, r0);
    tlm_pdl_trigger();
#endif
}
template <int T, int TS>
__global__ void __launch_bounds__(64) k_exp_down_t_mx(const ExpDownArgs p) {
#if defined(TLM_HAS_MMA_I8)
    static_assert(GridOf<TS>::v < 0, "the shared expert's type must not need code books in shared memory");
    TLM_DYN_SMEM(uint32_t, smem);
    TLM_SHARED int tl[kWinMax], jl[kWinMax];
    TLM_SHARED MmaWarpSmem ws[2];
    TLM_SHARED float ys[kWinMax][32];
    const Tabs t = tabs_setup<T>(smem);
    tlm_pdl_wait();
    const int n = win_n(p.n_dev) < p.nmax ? win_n(p.n_dev) : p.nmax;
    int e, m;
    exp_group(p.sel, p.topk, p.nmax, n, (int) blockIdx.y, e, m, tl, jl, p.plan);
    const int r0 = (int) blockIdx.x * 32;
    if (m > 0 && e < 0 && p.shd) exp_down_body_t<TS>(p, e, m, tl, jl, Tabs{nullptr}, ws, ys, r0);
    else if (m > 0 && e >= 0) exp_down_body_t<T>(p, e, m, tl, jl, t, ws, ys, r0);
    exp_down_finish(p, n, r0);
    tlm_pdl_trigger();
#endif
}

// gate/up grid x: max(F, Fs) / 32
static inline int exp_gu_blocks(const ExpGuArgs & p) { return (p.Fs > p.F ? p.Fs : p.F) / 32; }

#if defined(TLM_HOST_EMU)
// the mixed-type launches (routed T, shared TS), for the types a test names
template <int T, int TS>
static inline void exp_mx_emu(const ExpGuArgs & g, const ExpDownArgs & d, bool tier_t) {
    if constexpr (!IsFloat<T>::v && !IsFloat<TS>::v) {             // (tier T reads block formats)
        if (tier_t) {
            ::tlm_emu::launch(::tlm_emu::dim(exp_gu_blocks(g), g.nmax * g.topk + 1), ::tlm_emu::dim(128), wgemv_smem(T), [&] { k_exp_gate_up_t_mx<T, TS>(g); });
            ::tlm_emu::launch(::tlm_emu::dim(d.E / 32, d.nmax * d.topk + 1), ::tlm_emu::dim(64), wgemv_smem(T), [&] { k_exp_down_t_mx<T, TS>(d); });
            return;
        }
    }
    {
        ::tlm_emu::launch(::tlm_emu::dim(exp_gu_blocks(g), g.nmax * g.topk + 1), ::tlm_emu::dim(256), wgemv_smem(T), [&] { k_exp_gate_up_mx<T, TS>(g); });
        ::tlm_emu::launch(::tlm_emu::dim(d.E / 32, d.nmax * d.topk + 1), ::tlm_emu::dim(128), wgemv_smem(T), [&] { k_exp_down_mx<T, TS>(d); });
    }
}
static inline bool exp_gate_up_emu(int t, const ExpGuArgs & p, bool tier_t = false) {
    switch (t) {
#define X(TT) case TT: { if (tier_t) ::tlm_emu::launch(::tlm_emu::dim(exp_gu_blocks(p), p.nmax * p.topk + 1), ::tlm_emu::dim(128), wgemv_smem(TT), [&] { k_exp_gate_up_t<TT>(p); }); \
                       else ::tlm_emu::launch(::tlm_emu::dim(exp_gu_blocks(p), p.nmax * p.topk + 1), ::tlm_emu::dim(256), wgemv_smem(TT), [&] { k_exp_gate_up<TT>(p); }); } return true;
        TLM_BLOCK_TYPES(X)
#undef X
        default: return false;
    }
}
static inline bool exp_down_emu(int t, const ExpDownArgs & p, bool tier_t = false) {
    switch (t) {
#define X(TT) case TT: { if (tier_t) ::tlm_emu::launch(::tlm_emu::dim(p.E / 32, p.nmax * p.topk + 1), ::tlm_emu::dim(64), wgemv_smem(TT), [&] { k_exp_down_t<TT>(p); }); \
                       else ::tlm_emu::launch(::tlm_emu::dim(p.E / 32, p.nmax * p.topk + 1), ::tlm_emu::dim(128), wgemv_smem(TT), [&] { k_exp_down<TT>(p); }); } return true;
        TLM_BLOCK_TYPES(X)
#undef X
        default: return false;
    }
}
#endif

} // namespace tlm
