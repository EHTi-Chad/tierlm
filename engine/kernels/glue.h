// tierlm engine, kernel library: from the contracts' MatView (engine/include/tlm/tensor.h) to the kernels' arguments
// (REVIEW_WAVE2 X11). Host code; the family's bind() builds these once, the captured graphs reuse them every step.
//
// Kernels take GGUF rows as they sit in memory: Layout::File, or the load-time repacks that keep a row-major layout
// (Q8FromBf16 -> Q8_0 rows, F16FromBf16 -> F16 rows). RowInterleave / Fp4Swizzled / CpuRepack are not row-major:
// mat_ok() says no and the family falls back (tier T / B kernels read those).
//
// Build with -I engine -I engine/include (tlm/tensor.h includes "quant.h").
#pragma once
#include "wgemv_epi.cuh"           // (first: gpu.h before quant.h)
#include "tlm/core.h"
#include "router.cuh"
#include "experts.cuh"
#include "hc.cuh"

namespace tlm {

static_assert(kWinMax == kWidestWindow, "the kernels' widest window must be the core's");

// a weight the P-tier kernels can read: row-major blocks of a supported type, rows a multiple of 32 numbers
inline bool mat_ok(const MatView & w) {
    if (!w.valid()) return false;
    if (w.layout != Layout::File && w.layout != Layout::Q8FromBf16 && w.layout != Layout::F16FromBf16) return false;
    const bool fl = w.type == T_F32 || w.type == T_F16 || w.type == T_BF16 || w.type == T_F8_E4M3;
    if (!fl && !is_block_type(w.type)) return false;
    if (w.ne0 % 32 != 0) return false;
    const int64_t need = fl ? w.ne0 * (w.type == T_F32 ? 4 : w.type == T_F8_E4M3 ? 1 : 2) : row_bytes(w.type, w.ne0);
    return (int64_t) w.nb1 >= need && (w.ne2 == 1 || (int64_t) w.nb2 >= w.ne1 * (int64_t) w.nb1);
}
inline const uint8_t * mat_row(const MatView & w, int64_t row, int expert = 0) {
    return (const uint8_t *) w.data + (size_t) expert * w.nb2 + (size_t) row * w.nb1;
}

// The window product over rows [row0, row0 + rows) of matrix `expert` (rows < 0: to the end).
inline WgemvArgs wgemv_args(const MatView & w, const A8g * x, int x_stride, float * y, int y_stride, const int * n_dev,
                            float scale = 1.0f, int expert = 0, int row0 = 0, int rows = -1) {
    WgemvArgs a{};
    a.w = mat_row(w, row0, expert);
    a.row_bytes = (int64_t) w.nb1;
    a.rows = rows < 0 ? (int) (w.ne1 - row0) : rows;
    a.k = (int) w.ne0;
    a.x = x; a.x_stride = x_stride;
    a.y = y; a.y_stride = y_stride;
    a.n_dev = n_dev;
    a.scale = scale;
    return a;
}
// One segment of a WgemvEpiArgs (the caller sets the shared fields: input, k, parts, inject / conv pointers).
inline WSeg wseg(const MatView & w, int epi, float * out, int out_stride, float scale = 1.0f, int row0 = 0, int rows = -1, int expert = 0) {
    WSeg s{};
    s.w = mat_row(w, row0, expert);
    s.row_bytes = (int64_t) w.nb1;
    s.rows = rows < 0 ? (int) (w.ne1 - row0) : rows;
    s.epi = epi;
    s.out = out; s.out_stride = out_stride;
    s.scale = scale;
    return s;
}
// Segments of one launch must share the type and the input width.
inline bool wsegs_agree(const MatView * const * ws, int n) {
    for (int i = 1; i < n; ++i) if (ws[i]->type != ws[0]->type || ws[i]->ne0 != ws[0]->ne0) return false;
    return true;
}

// Routed experts: gate and up as two tensors, or one gate_up tensor (gate rows then up rows, per expert).
inline void exp_gu_weights(ExpGuArgs & a, const MatView & gate, const MatView & up) {
    a.g = mat_row(gate, 0); a.g_row_bytes = (int64_t) gate.nb1; a.g_exp_bytes = (int64_t) gate.nb2;
    a.u = mat_row(up, 0); a.u_row_bytes = (int64_t) up.nb1; a.u_exp_bytes = (int64_t) up.nb2;
    a.F = (int) gate.ne1; a.K = (int) gate.ne0;
}
inline void exp_gu_fused(ExpGuArgs & a, const MatView & gate_up) {
    a.F = (int) (gate_up.ne1 / 2); a.K = (int) gate_up.ne0;
    a.g = mat_row(gate_up, 0); a.u = mat_row(gate_up, a.F);
    a.g_row_bytes = a.u_row_bytes = (int64_t) gate_up.nb1;
    a.g_exp_bytes = a.u_exp_bytes = (int64_t) gate_up.nb2;
}
inline void exp_gu_shared(ExpGuArgs & a, const MatView & gate, const MatView & up, float sc_g = 1.0f, float sc_u = 1.0f) {
    a.shg = mat_row(gate, 0); a.shu = mat_row(up, 0); a.sh_row_bytes = (int64_t) gate.nb1;
    a.sh_sc_g = sc_g; a.sh_sc_u = sc_u;
}
inline void exp_down_weights(ExpDownArgs & a, const MatView & down) {
    a.d = mat_row(down, 0); a.row_bytes = (int64_t) down.nb1; a.exp_bytes = (int64_t) down.nb2;
    a.E = (int) down.ne1; a.F = (int) down.ne0;
}
inline void exp_down_shared(ExpDownArgs & a, const MatView & down, float sc = 1.0f) {
    a.shd = mat_row(down, 0); a.sh_row_bytes = (int64_t) down.nb1; a.sh_sc = sc;
}
// The experts' kernels need the shared expert in the routed experts' type and width (else run it as products).
inline bool shared_fits(const MatView & routed, const MatView & shared) {
    return shared.type == routed.type && shared.ne0 == routed.ne0 && shared.ne1 == routed.ne1 && shared.nb1 == routed.nb1;
}

inline void router_weights(RouterArgs & a, const MatView & router, const MatView * shared_gate = nullptr) {
    a.w = mat_row(router, 0); a.row_bytes = (int64_t) router.nb1;
    a.ne = (int) router.ne1; a.k = (int) router.ne0;
    a.wg = shared_gate ? mat_row(*shared_gate, 0) : nullptr;
    a.wg_row_bytes = shared_gate ? (int64_t) shared_gate->nb1 : 0;
}
inline void hc_up_weights(HcMixArgs & a, const MatView & up, float scale = 1.0f) {
    a.up = mat_row(up, 0); a.up_row_bytes = (int64_t) up.nb1; a.up_scale = scale; a.rank = (int) up.ne0;
}

} // namespace tlm
