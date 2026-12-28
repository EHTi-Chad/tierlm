// tierlm engine, kernel library tier T: the grouped routed experts of a window on the int8 tensor cores, the expert's
// weights streamed through a shared-memory ring (wave 8; the qwen4exp default for NVFP4 experts on cards with int8 tiles).
//
// Same grids, grouping (experts.cuh's exp_group: each picked expert read once for all the window's tokens that picked
// it, the shared expert as one more slot), outputs and counters as k_exp_gate_up / k_exp_down. What differs:
//   - a block streams its rows of the expert in 256-value chunks through kXcStages stages with 16-byte async copies
//     (cp.async on sm_80+): gate/up 64 rows (32 gate + 32 up of the same F rows), down 32 rows;
//   - the window's activations of a chunk (the group's m tokens x 8 units) are staged once for the block;
//   - each warp multiplies a 16-row tile on the int8 tensor cores: per unit, each half's 16 codes against the tokens'
//     codes (tiles with the other half zero, so every format's per-16 scale applies), exact integer dots scaled after
//     the dot as tier P does (d_w d_a idot + m_w s_a, half 0 then half 1).
// A (row, token) pair's operations depend only on its row, its token's data and the shapes: a token's outputs are
// bit-identical at every window width and whichever tokens share its experts (tests/wexp_emu.cpp), and are checked
// against a double reference (they are not tier P's bits).
//
// Takes a launch when the format's 256-value chunk is a whole number of blocks and 16 bytes (and needs no code book in
// shared memory, and its ring fits: NVFP4, Q4_0, Q4_K, IQ4_NL ...: XcOk), rows / experts sit on 16-byte boundaries, and K, F are
// multiples of 256 (wexp_ok). Otherwise experts.cuh's tier P.
#pragma once
#include "experts.cuh"

namespace tlm {

constexpr int kXcCh = 256;                          // values a chunk
constexpr int kXcUnits = kXcCh / 32;
constexpr int kXcStages = 3;
template <int T> struct XcOk {
    static constexpr int vpb = 32 * W<T>::UPB;      // values a block
    // no code books in shared memory; whole 16-byte pieces; the gate/up ring within 32 KB (the kernels then stay under
    // the 48 KB of shared memory a launch gets without an opt-in)
    static constexpr bool v = W<T>::GRID < 0 && kXcCh % vpb == 0 && (kXcCh / vpb) * W<T>::BYTES % 16 == 0 &&
                              kXcStages * 64 * (kXcCh / vpb) * W<T>::BYTES <= 32768;
    static constexpr int rb = (kXcCh / vpb) * W<T>::BYTES;      // a row's bytes a chunk
};
template <int T> static constexpr size_t wexp_gu_smem() { return (size_t) kXcStages * 64 * XcOk<T>::rb; }
template <int T> static constexpr size_t wexp_down_smem() { return (size_t) kXcStages * 32 * XcOk<T>::rb; }

static inline bool wexp_al(const void * p, int64_t a, int64_t b) {
    return ((uintptr_t) p) % 16 == 0 && a % 16 == 0 && b % 16 == 0;
}
// the launches' shapes (the routed and shared experts of one format); t: the format
static inline bool wexp_ok(int t, const ExpGuArgs & g, const ExpDownArgs & d) {
    bool fmt = false;
    switch (t) {
#define X(TT) case TT: fmt = XcOk<TT>::v; break;
        TLM_BLOCK_TYPES(X)
#undef X
        default: return false;
    }
    if (!fmt || g.K % kXcCh != 0 || g.F % kXcCh != 0 || (g.Fs && g.Fs % kXcCh != 0) || d.F != g.F) return false;
    if (!wexp_al(g.g, g.g_row_bytes, g.g_exp_bytes) || !wexp_al(g.u, g.u_row_bytes, g.u_exp_bytes) || !wexp_al(d.d, d.row_bytes, d.exp_bytes))
        return false;
    if (g.shg && (!wexp_al(g.shg, g.sh_row_bytes, 0) || !wexp_al(g.shu, g.sh_row_bytes, 0))) return false;
    if (d.shd && !wexp_al(d.shd, d.sh_row_bytes, 0)) return false;
    return true;
}

// shared staging of one chunk's activations: the group's m tokens x 8 units (tokens >= m: zero)
struct __align__(16) XcAct {
    int8_t q[kXcUnits][16 * 32];
    float d[kXcUnits][16], s0[kXcUnits][16], s1[kXcUnits][16];
};
// a warp's A tiles: half h's codes at K 16h..16h+15 of tile h, the other half zero
struct __align__(16) XcWarp {
    int8_t a[2][16 * 32];
    float dw[2][16], mw[2][16];
};

#if defined(TLM_HAS_MMA_I8)
// rows [r0, r0 + rows) of the ring (rows `nrows` a stage) <- chunk j of each row's weights: row r at base(r) + j * rb
template <int T, typename RowPtr>
static __device__ __forceinline__ void xc_issue(uint8_t * st, int nrows, int j, RowPtr rowp) {
    constexpr int RB = XcOk<T>::rb, P = RB / 16;
    for (int i = (int) threadIdx.x; i < nrows * P; i += (int) blockDim.x) {
        const int r = i / P, piece = i % P;
        tlm_cp_async16(st + r * RB + 16 * piece, rowp(r) + (int64_t) j * RB + 16 * piece);
    }
}
// chunk j's activations for the group: token c's block u at x + coff(c) + u
template <typename Off>
static __device__ __forceinline__ void xc_stage_act(XcAct & xa, const A8g * x, int m, int j, Off off) {
    for (int i = (int) threadIdx.x; i < kXcUnits * 32; i += (int) blockDim.x) {
        const int uu = i / 32, c = (i % 32) / 2, piece = i & 1;
        int4 v{0, 0, 0, 0};
        float d = 0.0f, s0 = 0.0f, s1 = 0.0f;
        if (c < m) {
            const A8g & a = x[off(c) + j * kXcUnits + uu];
            v = a_q(a, piece);
            d = a.d; s0 = a.s0; s1 = a.s1;
        }
        *(int4 *) &xa.q[uu][c * 32 + 16 * piece] = v;
        if (piece == 0) { xa.d[uu][c] = d; xa.s0[uu][c] = s0; xa.s1[uu][c] = s1; }
    }
}
// The tiles' other halves must be zero (a half's 16 codes go to K 16h..16h + 15 of tile h only): shared memory starts
// with whatever the last kernel left (the host emulator's static arrays start at zero, which hid this: on the 5090
// TIERLM_Q4X_TC_EXPERTS=1 accepted 6 guesses in 1993 steps). Each warp clears its own tiles once.
static __device__ __forceinline__ void xc_zero_tiles(XcWarp & w) {
    int * a = (int *) &w.a[0][0];
#if defined(TLM_XC_POISON)                          // (tests: shared memory as a card may leave it, before the clear)
    for (int i = tlm_lane(); i < 2 * 16 * 32 / 4; i += TLM_WS) a[i] = 0x5a3c9617;
    tlm_warp_barrier();
#endif
#if !defined(TLM_XC_SKIP_CLEAR)
    for (int i = tlm_lane(); i < 2 * 16 * 32 / 4; i += TLM_WS) a[i] = 0;
#endif
    tlm_warp_barrier();
}
// one warp: its 16 ring rows (row0 .. row0 + 15 of the stage) x the staged tokens over units [ua, ub) of the chunk
template <int T>
static __device__ __forceinline__ void xc_tile(const uint8_t * st, int row0, const XcAct & xa, int ua, int ub, XcWarp & w, const Tabs & t,
                                               float * acc) {
    constexpr int RB = XcOk<T>::rb;
    const int lane = tlm_lane(), row = lane & 15, h = lane >> 4;
    for (int uu = ua; uu < ub; ++uu) {
        {
            const Dq q = W<T>::dq(st + (row0 + row) * RB + (uu / W<T>::UPB) * W<T>::BYTES, uu % W<T>::UPB, h, t);
            int * dst = (int *) &w.a[h][row * 32 + 16 * h];
            dst[0] = q.q[0]; dst[1] = q.q[1]; dst[2] = q.q[2]; dst[3] = q.q[3];
            w.dw[h][row] = q.d; w.mw[h][row] = q.m;
        }
        tlm_warp_barrier();
#if defined(TLM_HOST_EMU)
        if (lane == 0)
#endif
        {
            tlm_mma_a fa0, fa1;
            tlm_mma_b fb;
            tlm_mma_c c0, c1;
            tlm_mma_zero(c0);
            tlm_mma_zero(c1);
            tlm_mma_load_a(fa0, w.a[0], 32);
            tlm_mma_load_a(fa1, w.a[1], 32);
            tlm_mma_load_b(fb, xa.q[uu], 32);
            tlm_mma(c0, fa0, fb);
            tlm_mma(c1, fa1, fb);
#pragma unroll
            for (int i = 0; i < TLM_MMA_C_N; ++i) {
                int r, col;
                tlm_mma_c_at(i, r, col);
                const float da = xa.d[uu][col];
                acc[i] = tlm_fma(w.dw[0][r] * da, (float) tlm_mma_c_get(c0, i), acc[i]);
                if (W<T>::OFF) acc[i] = tlm_fma(w.mw[0][r], xa.s0[uu][col], acc[i]);
                acc[i] = tlm_fma(w.dw[1][r] * da, (float) tlm_mma_c_get(c1, i), acc[i]);
                if (W<T>::OFF) acc[i] = tlm_fma(w.mw[1][r], xa.s1[uu][col], acc[i]);
            }
        }
        tlm_warp_barrier();
    }
}
#endif

#if defined(TLM_HAS_MMA_I8)
// the gate/up block of a routed group (e, m) or the shared expert in T: 64 ring rows (warps 0, 1: gate rows f0 ..
// f0 + 31; warps 2, 3: the same up rows), then silu(gate) x up as 8-bit blocks
template <int T>
static __device__ __forceinline__ void xc_gu_routed(const ExpGuArgs & p, int e, int m, const int * tl, const int * jl) {
    TLM_DYN_SMEM(uint8_t, ring);
    TLM_SHARED XcWarp ws[4];
    TLM_SHARED XcAct xa;
    TLM_SHARED float gs[kWinMax][32], us[kWinMax][32];
    constexpr int RB = XcOk<T>::rb;
    const uint8_t * gw = e < 0 ? p.shg : exp_at(p.g, p.g2, p.cap2, e, p.g_exp_bytes);
    const uint8_t * uw = e < 0 ? p.shu : exp_at(p.u, p.u2, p.cap2, e, p.u_exp_bytes);
    const int64_t grb = e < 0 ? p.sh_row_bytes : p.g_row_bytes, urb = e < 0 ? p.sh_row_bytes : p.u_row_bytes;
    const int f0 = (int) blockIdx.x * 32;
    auto rowp = [&](int r) { return r < 32 ? gw + (int64_t) (f0 + r) * grb : uw + (int64_t) (f0 + r - 32) * urb; };
    const int nch = p.K / kXcCh;
    for (int j = 0; j < kXcStages - 1; ++j) {
        if (j < nch) xc_issue<T>(ring + j * 64 * RB, 64, j, rowp);
        tlm_cp_async_commit();
    }
    const int wid = (int) threadIdx.x / TLM_WS, lane = tlm_lane();
    xc_zero_tiles(ws[wid]);
    const Tabs tb{nullptr};
    float acc[TLM_MMA_C_N];
#pragma unroll
    for (int i = 0; i < TLM_MMA_C_N; ++i) acc[i] = 0.0f;
    auto off = [&](int c) { return tl[c] * p.x_stride; };
    for (int j = 0; j < nch; ++j) {
        tlm_cp_async_wait<kXcStages - 2>();
        __syncthreads();                            // chunk j landed; chunk j - 1's stage and activations are free
        if (j + kXcStages - 1 < nch) xc_issue<T>(ring + ((j + kXcStages - 1) % kXcStages) * 64 * RB, 64, j + kXcStages - 1, rowp);
        tlm_cp_async_commit();
        xc_stage_act(xa, p.x, m, j, off);
        __syncthreads();
        xc_tile<T>(ring + (j % kXcStages) * 64 * RB, 16 * wid, xa, 0, kXcUnits, ws[wid], tb, acc);
    }
    tlm_cp_async_wait<0>();
    float (*o)[32] = wid < 2 ? gs : us;
#if defined(TLM_HOST_EMU)
    if (lane == 0)
#endif
#pragma unroll
    for (int i = 0; i < TLM_MMA_C_N; ++i) {
        int r, col;
        tlm_mma_c_at(i, r, col);
        if (col < m) o[col][16 * (wid & 1) + r] = acc[i];
    }
    __syncthreads();
    const float sg = e < 0 ? p.sh_sc_g : p.sc_g ? p.sc_g[e] : 1.0f;
    const float su = e < 0 ? p.sh_sc_u : p.sc_u ? p.sc_u[e] : 1.0f;
    const int fb = exp_act_fb(p.F, p.act_stride);
    for (int c = wid; c < m; c += 4)
        a8_put(p.act + ((size_t) tl[c] * (p.topk + 1) + jl[c]) * fb + blockIdx.x, k_swiglu(gs[c][lane] * sg, us[c][lane] * su, e < 0 ? p.clamp_s : p.clamp));
}
// the down block of a group (rows r0 .. r0 + 31); warp w: ring rows 16 (w & 1) .. + 15 over units [4 (w >> 1), + 4) of
// each chunk, the two K halves added in that order
template <int T>
static __device__ __forceinline__ void xc_down_routed(const ExpDownArgs & p, int e, int m, const int * tl, const int * jl, int r0) {
    TLM_DYN_SMEM(uint8_t, ring);
    TLM_SHARED XcWarp ws[4];
    TLM_SHARED XcAct xa;
    TLM_SHARED float red[2][kWinMax][32];
    constexpr int RB = XcOk<T>::rb;
    const int fb = exp_act_fb(p.F, p.act_stride);
    const int nch = exp_width(e, p.F, p.Fs) / kXcCh;
    const uint8_t * dw = e < 0 ? p.shd : exp_at(p.d, p.d2, p.cap2, e, p.exp_bytes);
    const int64_t rb = e < 0 ? p.sh_row_bytes : p.row_bytes;
    const float sc = e < 0 ? p.sh_sc : p.sc ? p.sc[e] : 1.0f;
    auto rowp = [&](int r) { return dw + (int64_t) (r0 + r) * rb; };
    for (int j = 0; j < kXcStages - 1; ++j) {
        if (j < nch) xc_issue<T>(ring + j * 32 * RB, 32, j, rowp);
        tlm_cp_async_commit();
    }
    const int wid = (int) threadIdx.x / TLM_WS, lane = tlm_lane(), kh = wid >> 1;
    xc_zero_tiles(ws[wid]);
    const Tabs tb{nullptr};
    float acc[TLM_MMA_C_N];
#pragma unroll
    for (int i = 0; i < TLM_MMA_C_N; ++i) acc[i] = 0.0f;
    auto off = [&](int c) { return (tl[c] * (p.topk + 1) + jl[c]) * fb; };
    for (int j = 0; j < nch; ++j) {
        tlm_cp_async_wait<kXcStages - 2>();
        __syncthreads();
        if (j + kXcStages - 1 < nch) xc_issue<T>(ring + ((j + kXcStages - 1) % kXcStages) * 32 * RB, 32, j + kXcStages - 1, rowp);
        tlm_cp_async_commit();
        xc_stage_act(xa, p.act, m, j, off);
        __syncthreads();
        xc_tile<T>(ring + (j % kXcStages) * 32 * RB, 16 * (wid & 1), xa, 4 * kh, 4 * kh + 4, ws[wid], tb, acc);
    }
    tlm_cp_async_wait<0>();
#if defined(TLM_HOST_EMU)
    if (lane == 0)
#endif
#pragma unroll
    for (int i = 0; i < TLM_MMA_C_N; ++i) {
        int r, col;
        tlm_mma_c_at(i, r, col);
        if (col < m) red[kh][col][16 * (wid & 1) + r] = acc[i];
    }
    __syncthreads();
    for (int i = (int) threadIdx.x; i < m * 32; i += (int) blockDim.x) {
        const int c = i / 32, r = i % 32;
        p.yd[((size_t) tl[c] * (p.topk + 1) + jl[c]) * p.E + r0 + r] = (red[0][c][r] + red[1][c][r]) * sc;
    }
    (void) lane;
}
#endif

// gate/up: grid (max(F, Fs) / 32, nmax * topk + 1), 128 threads, dynamic shared memory wexp_gu_smem<T>().
template <int T>
__global__ void __launch_bounds__(128) k_exp_gu_tc(const ExpGuArgs p) {
#if defined(TLM_HAS_MMA_I8)
    static_assert(XcOk<T>::v, "k_exp_gu_tc: format");
    TLM_SHARED int tl[kWinMax], jl[kWinMax];
    tlm_pdl_wait();
    const int n = win_n(p.n_dev) < p.nmax ? win_n(p.n_dev) : p.nmax;
    int e, m;
    exp_group(p.sel, p.topk, p.nmax, n, (int) blockIdx.y, e, m, tl, jl, p.plan);
    if (m == 0 || (e < 0 && !p.shg) || (int) blockIdx.x * 32 >= exp_width(e, p.F, p.Fs)) return;
    xc_gu_routed<T>(p, e, m, tl, jl);
    tlm_pdl_trigger();
#endif
}
// down: grid (E / 32, nmax * topk + 1), 128 threads, dynamic shared memory wexp_down_smem<T>().
template <int T>
__global__ void __launch_bounds__(128) k_exp_down_tc(const ExpDownArgs p) {
#if defined(TLM_HAS_MMA_I8)
    static_assert(XcOk<T>::v, "k_exp_down_tc: format");
    TLM_SHARED int tl[kWinMax], jl[kWinMax];
    tlm_pdl_wait();
    const int n = win_n(p.n_dev) < p.nmax ? win_n(p.n_dev) : p.nmax;
    int e, m;
    exp_group(p.sel, p.topk, p.nmax, n, (int) blockIdx.y, e, m, tl, jl, p.plan);
    const int r0 = (int) blockIdx.x * 32;
    if (m > 0 && (e >= 0 || p.shd)) xc_down_routed<T>(p, e, m, tl, jl, r0);
    exp_down_finish(p, n, r0);
    tlm_pdl_trigger();
#endif
}

// ---- the mixed-type shared slot (wave 8): routed experts in T on the tensor cores, the shared expert in TS (Q8_0 in
// NVIDIA's NVFP4 files) as tier P inside the same launch (experts.cuh's bodies, 4 warps): k_exp_*_mx's grids and outputs.
template <int T, int TS>
__global__ void __launch_bounds__(128) k_exp_gu_tc_mx(const ExpGuArgs p) {
#if defined(TLM_HAS_MMA_I8)
    static_assert(GridOf<TS>::v < 0, "the shared expert's type must not need code books in shared memory");
    TLM_SHARED int tl[kWinMax], jl[kWinMax];
    TLM_SHARED float as[kWinMax][32];
    tlm_pdl_wait();
    const int n = win_n(p.n_dev) < p.nmax ? win_n(p.n_dev) : p.nmax;
    int e, m;
    exp_group(p.sel, p.topk, p.nmax, n, (int) blockIdx.y, e, m, tl, jl, p.plan);
    if (m == 0 || (e < 0 && !p.shg) || (int) blockIdx.x * 32 >= exp_width(e, p.F, p.Fs)) return;
    if (e < 0) { exp_gu_body<TS>(p, e, m, tl, jl, Tabs{nullptr}, as); tlm_pdl_trigger(); return; }
    xc_gu_routed<T>(p, e, m, tl, jl);
    tlm_pdl_trigger();
#endif
}
template <int T, int TS>
__global__ void __launch_bounds__(128) k_exp_down_tc_mx(const ExpDownArgs p) {
#if defined(TLM_HAS_MMA_I8)
    static_assert(GridOf<TS>::v < 0, "the shared expert's type must not need code books in shared memory");
    TLM_SHARED int tl[kWinMax], jl[kWinMax];
    tlm_pdl_wait();
    const int n = win_n(p.n_dev) < p.nmax ? win_n(p.n_dev) : p.nmax;
    int e, m;
    exp_group(p.sel, p.topk, p.nmax, n, (int) blockIdx.y, e, m, tl, jl, p.plan);
    const int r0 = (int) blockIdx.x * 32;
    if (m > 0 && e < 0 && p.shd) exp_down_body<TS>(p, e, m, tl, jl, Tabs{nullptr}, r0);
    else if (m > 0 && e >= 0) xc_down_routed<T>(p, e, m, tl, jl, r0);
    exp_down_finish(p, n, r0);
    tlm_pdl_trigger();
#endif
}
// the mixed launches' shape check: the routed experts as wexp_ok, the shared expert read by tier P
static inline bool wexp_ok_mx(int t, const ExpGuArgs & g, const ExpDownArgs & d) {
    ExpGuArgs g2 = g; ExpDownArgs d2 = d;
    g2.shg = g2.shu = nullptr; g2.Fs = 0; d2.shd = nullptr;
    return wexp_ok(t, g2, d2);
}

#if defined(TLM_HOST_EMU)
template <int T>
static inline void wexp_emu_t(const ExpGuArgs & g, const ExpDownArgs & d) {
    ::tlm_emu::launch(::tlm_emu::dim(exp_gu_blocks(g), g.nmax * g.topk + 1), ::tlm_emu::dim(128), wexp_gu_smem<T>(), [&] { k_exp_gu_tc<T>(g); });
    ::tlm_emu::launch(::tlm_emu::dim(d.E / 32, d.nmax * d.topk + 1), ::tlm_emu::dim(128), wexp_down_smem<T>(), [&] { k_exp_down_tc<T>(d); });
}
template <int T, int TS>
static inline bool wexp_mx_emu(const ExpGuArgs & g, const ExpDownArgs & d) {
    if (!wexp_ok_mx(T, g, d)) return false;
    ::tlm_emu::launch(::tlm_emu::dim(exp_gu_blocks(g), g.nmax * g.topk + 1), ::tlm_emu::dim(128), wexp_gu_smem<T>(), [&] { k_exp_gu_tc_mx<T, TS>(g); });
    ::tlm_emu::launch(::tlm_emu::dim(d.E / 32, d.nmax * d.topk + 1), ::tlm_emu::dim(128), wexp_down_smem<T>(), [&] { k_exp_down_tc_mx<T, TS>(d); });
    return true;
}
static inline bool wexp_emu(int t, const ExpGuArgs & g, const ExpDownArgs & d) {
    if (!wexp_ok(t, g, d)) return false;
    switch (t) {
#define X(TT) case TT: if constexpr (XcOk<TT>::v) { wexp_emu_t<TT>(g, d); return true; } return false;
        TLM_BLOCK_TYPES(X)
#undef X
        default: return false;
    }
}
#endif

} // namespace tlm
