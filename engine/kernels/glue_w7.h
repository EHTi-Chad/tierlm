// tierlm engine, kernel library: MatView -> arguments for the wave 7 kernels (kernel gaps). Host code, as glue.h.
#pragma once
#include "glue.h"
#include "step.cuh"
#include "ffn.cuh"
#include "ple.cuh"
#include "gdn.cuh"

namespace tlm {

// k_embed_rows from the embedding tensor (any type quant.h decodes; rows of ne0 = E numbers)
inline EmbedRowsArgs embed_rows_args(const MatView & table, float * X, int64_t X_stride, int HC, const int32_t * tok, const int * n_dev,
                                     float scale = 1.0f) {
    EmbedRowsArgs a{};
    const bool fl = table.type == T_F32 || table.type == T_F16 || table.type == T_BF16 || table.type == T_F8_E4M3;
    a.X = X; a.X_stride = X_stride; a.HC = HC;
    a.tok = tok; a.table = (const uint8_t *) table.data; a.type = table.type; a.row_bytes = (int64_t) table.nb1;
    a.blk = fl ? 1 : tlm::qtype_info(table.type).blk;
    a.bbytes = fl ? (table.type == T_F32 ? 4 : table.type == T_F8_E4M3 ? 1 : 2) : tlm::qtype_info(table.type).bytes;
    a.vocab = (int) table.ne1; a.scale = scale; a.E = (int) table.ne0; a.n_dev = n_dev;
    return a;
}

// k_ffn_gate_up: gate and up as two tensors, or one gate_up tensor (gate rows then up rows)
inline void ffn_gu_weights(FfnGuArgs & a, const MatView & gate, const MatView & up, float sc_g = 1.0f, float sc_u = 1.0f) {
    a.g = mat_row(gate, 0); a.g_row_bytes = (int64_t) gate.nb1;
    a.u = mat_row(up, 0); a.u_row_bytes = (int64_t) up.nb1;
    a.sc_g = sc_g; a.sc_u = sc_u; a.F = (int) gate.ne1; a.K = (int) gate.ne0;
    a.act_stride = a.F / 32;
}
inline void ffn_gu_fused(FfnGuArgs & a, const MatView & gate_up, float sc_g = 1.0f, float sc_u = 1.0f) {
    a.F = (int) (gate_up.ne1 / 2); a.K = (int) gate_up.ne0;
    a.g = mat_row(gate_up, 0); a.u = mat_row(gate_up, a.F); a.g_row_bytes = a.u_row_bytes = (int64_t) gate_up.nb1;
    a.sc_g = sc_g; a.sc_u = sc_u; a.act_stride = a.F / 32;
}

// The shared expert in its own type / width (k_exp_*_mx<T, TS>, or the plain kernels when only the width differs).
// Sets Fs and act_stride in both argument sets; the activation buffer then needs [n][topk + 1][act_stride] blocks and
// the gate/up grid max(F, Fs) / 32 (exp_gu_blocks).
inline bool shared_fits_mx(const MatView & routed, const MatView & shared) {
    if (shared.ne0 != routed.ne0 || shared.ne1 % 32) return false;
    switch (shared.type) {                                  // no code books in shared memory on the shared side
        case T_IQ1_S: case T_IQ1_M: case T_IQ2_XXS: case T_IQ2_XS: case T_IQ2_S: case T_IQ3_XXS: case T_IQ3_S: return false;
        default: return mat_ok(shared);
    }
}
inline void exp_shared_mx(ExpGuArgs & g, ExpDownArgs & d, const MatView & sg, const MatView & su, const MatView & sd,
                          float sc_g = 1.0f, float sc_u = 1.0f, float sc_d = 1.0f) {
    exp_gu_shared(g, sg, su, sc_g, sc_u);
    exp_down_shared(d, sd, sc_d);
    const int Fs = (int) sg.ne1;
    g.Fs = d.Fs = Fs == g.F ? 0 : Fs;
    g.act_stride = d.act_stride = Fs == g.F ? 0 : (Fs > g.F ? Fs : g.F) / 32;
}

// one row of k_gdn_commit_all's table (written to device memory once at bind)
inline GdnCommitLayer gdn_commit_layer(const GdnArgs & g, float * conv_state, const float * raw, int raw_stride, int cd, int kc, const int * acc_dev) {
    GdnCommitLayer L{};
    L.g = g; L.conv_state = conv_state; L.raw = raw; L.raw_stride = raw_stride; L.cd = cd; L.kc = kc; L.acc_dev = acc_dev;
    return L;
}

} // namespace tlm
