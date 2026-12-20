// src/model/build.cpp: part of tierlm::Model, cut from src/model.cpp (S0, rebuild/contracts/SPLIT_PLAN.md).
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif
#include "model.h"
#include "gguf_split.h"
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "backends.h"
#include "gguf.h"
#include "gguf_read.h"
#include <algorithm>
#include <atomic>
#include <set>
#include <functional>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <iterator>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <mutex>
#include <new>
#include <thread>
#include "model/internal.h"

namespace tierlm {

// Builds the compute graph for n_tok new tokens placed after n_past cached ones.
// Only a description: the scheduler allocates its memory on the right device later.
// ---- Flash-Next's stream mixers (see build) ----
// The residual stream is HC copies of the width. Reading it for a block is the mean over the copies of
// sigmoid(gate) x copy; writing a block's output back is copy + output x that copy's weight. ggml has one op for each
// (written for DeepSeek V4's hyper-connections; the gated reading is Flash-Next's), on the CPU, CUDA and Vulkan: one
// pass over the copies instead of six ops and four (a sigmoid, a product, three sums and a scale; a copy, a repeat, a
// product and a sum), which for a check of a few tokens is 16 fewer GPU kernels a layer and for a prompt batch that
// many fewer passes over HC x the width x the batch. TIERLM_HC_FUSED=0: the plain ops, as before 0.9.4.
static bool hc_fused() {
    static const bool on = !(std::getenv("TIERLM_HC_FUSED") && !std::strcmp(std::getenv("TIERLM_HC_FUSED"), "0"));
    return on;
}
// xn [HC * E, n_tok] (the normed copies), gate the same shape (before its sigmoid) -> [E, n_tok]
// (pre: xn is already divided by HC, see Model::hc_pre_)
static ggml_tensor* hc_mean(ggml_context* c, ggml_tensor* xn, ggml_tensor* gate, int HC, int E, int64_t n_tok, bool pre = false) {
    if (hc_fused())
        return ggml_dsv4_hc_pre_gated(c, ggml_reshape_3d(c, xn, E, HC, n_tok), ggml_reshape_3d(c, gate, E, HC, n_tok), pre ? 1.0f : 1.0f / HC);
    ggml_tensor* p = ggml_mul(c, ggml_sigmoid(c, gate), xn);              // [HC * E, n_tok]
    ggml_tensor* s = nullptr;
    for (int k = 0; k < HC; ++k) {
        ggml_tensor* v = ggml_view_2d(c, p, E, n_tok, p->nb[1], (size_t)k * E * ggml_element_size(p));
        s = s ? ggml_add(c, s, v) : v;
    }
    return pre ? s : ggml_scale(c, s, 1.0f / HC);
}
// X [HC * E, n_tok] + y [E, n_tok] into every copy, times that copy's weight inj [HC, n_tok]
// A stream mixer's down and inject weights kept in one tensor [HC * E, rank + HC] (Qwen4-35B-A3B): its two row ranges
static void hc_parts(ggml_context* c, ggml_tensor* di, int HC, ggml_tensor*& down, ggml_tensor*& inj) {
    const int64_t rank = di->ne[1] - HC;
    down = ggml_view_2d(c, di, di->ne[0], rank, di->nb[1], 0);
    inj  = ggml_view_2d(c, di, di->ne[0], HC, di->nb[1], (size_t)rank * di->nb[1]);
}
ggml_tensor* hc_inject(ggml_context* c, ggml_tensor* X, ggml_tensor* y, ggml_tensor* inj, int HC, int E, int64_t n_tok) {
    if (hc_fused())
        return ggml_reshape_2d(c, ggml_dsv4_hc_post(c, ggml_reshape_2d(c, ggml_is_contiguous(y) ? y : ggml_cont(c, y), E, n_tok),
                                                    ggml_reshape_3d(c, X, E, HC, n_tok), inj, nullptr), (int64_t)E * HC, n_tok);
    ggml_tensor* y3 = ggml_reshape_3d(c, ggml_cont(c, y), E, 1, n_tok);
    ggml_tensor* r = ggml_mul(c, ggml_repeat_4d(c, y3, E, HC, n_tok, 1), ggml_reshape_3d(c, inj, 1, HC, n_tok));
    return ggml_add(c, X, ggml_reshape_2d(c, r, (int64_t)E * HC, n_tok));
}
// (a copy only of what isn't in one piece)
ggml_tensor* whole(ggml_context* c, ggml_tensor* t) { return ggml_is_contiguous(t) ? t : ggml_cont(c, t); }
// A stream mixer's read: s = the gated mean of the normed copies xn, gated by up x silu(down x xn / HC), and each
// copy's share of the block's output inj = 2 sigmoid(inject x xn / HC). When down and inject are one tensor
// (Qwen4-35B-A3B's di), one product and one scale make both (its row ranges are the two), where they were two of
// each: 160 fewer GPU kernels a token for Qwen4's 40 layers. With more than one token (a check of guesses, a prompt)
// the two parts are strided views of the result: on CUDA and the CPU, whose silu and sigmoid take those, as one token
// does everywhere; other engines (Vulkan) get the two products for more than one, until checked there.
// TIERLM_HC_ONE_MM=0: two products, as before 0.9.8.3.
// RMS norm over each of the HC copies in t [HC * E, T], times w [HC * E]. The norm and the product are made one
// after the other in the graph (the weight's reshape put in before them), which is the pattern the CUDA engine runs as
// one kernel: with a reshape between them, as before 0.9.8.3, they were two. TIERLM_NORM_FUSED=0: as before.
ggml_tensor* hc_norm(ggml_context* c, ggml_cgraph* gf, ggml_tensor* t, ggml_tensor* w, int E, int HC, int64_t T, float eps) {
    static const bool fused = !(std::getenv("TIERLM_NORM_FUSED") && !std::strcmp(std::getenv("TIERLM_NORM_FUSED"), "0"));
    if (fused && gf && w->ne[0] == (int64_t)E * HC && ggml_is_contiguous(w)) {
        ggml_tensor* w2 = ggml_reshape_2d(c, w, E, HC);
        ggml_build_forward_expand(gf, w2);
        ggml_tensor* t3 = ggml_reshape_3d(c, t, E, HC, T);
        ggml_build_forward_expand(gf, t3);
        return ggml_reshape_2d(c, ggml_mul(c, ggml_rms_norm(c, t3, eps), w2), (int64_t)E * HC, T);
    }
    ggml_tensor* r = ggml_rms_norm(c, ggml_reshape_3d(c, t, E, HC, T), eps);
    return ggml_mul(c, ggml_reshape_2d(c, r, (int64_t)E * HC, T), w);
}
// Qwen4-35B-A3B's DeltaNet layers keep q, k, v with the gate, and beta with alpha, in one tensor each: for one
// token, one product per tensor and its row ranges, instead of a product per range (60 fewer GPU kernels a token).
// TIERLM_HC_ONE_MM=0 turns this off too.
static bool joined_one_mm() {
    static const bool one = !(std::getenv("TIERLM_HC_ONE_MM") && !std::strcmp(std::getenv("TIERLM_HC_ONE_MM"), "0"));
    return one;
}
bool Model::strided_views_ok() const {
    for (ggml_backend* b : gpus_) if (!cuda_like(ggml_backend_name(b))) return false;
    return true;
}
// The gates' nodes are put in the graph in one run, product, scale, the sigmoid and its scale, then the silu, which
// the CUDA engine runs as one kernel for one token (ggml-cuda.cu, TIERLM_CUDA_MIX_GATES): 3 fewer GPU kernels a
// stream mixer, 243 a token for Qwen4-35B-A3B. TIERLM_HC_MIX_ORDER=0: the order the graph found by itself.
// (pre, 0.9.12: the mixer's norm weights hold the 1/HC already, so xn comes divided by HC and the scales by 1/HC
// after its products are left out: 2 fewer GPU steps a mixer on Vulkan, 162 a token for Qwen4-35B-A3B; see
// Model::hc_pre_. Without the early ordering CUDA's fused kernel wants, the gates' sigmoid and scale sit beside the
// inject that uses them, where Vulkan runs all three as one.)
ggml_tensor* hc_read(ggml_context* c, ggml_tensor* xn, ggml_tensor* down, ggml_tensor* up, ggml_tensor* injw,
                            ggml_tensor** inj, ggml_tensor* di, int HC, int E, int64_t n_tok, bool strided_ok, ggml_cgraph* gf,
                            bool pre) {
    static const bool one = !(std::getenv("TIERLM_HC_ONE_MM") && !std::strcmp(std::getenv("TIERLM_HC_ONE_MM"), "0"));
    static const bool order = !(std::getenv("TIERLM_HC_MIX_ORDER") && !std::strcmp(std::getenv("TIERLM_HC_MIX_ORDER"), "0"));
    if (di && inj && one && (n_tok == 1 || strided_ok)) {
        const int64_t rank = di->ne[1] - HC;
        ggml_tensor* z = pre ? ggml_mul_mat(c, di, xn) : ggml_scale(c, ggml_mul_mat(c, di, xn), 1.0f / HC);   // [rank + HC, n_tok]
        ggml_tensor* d = ggml_view_2d(c, z, rank, n_tok, z->nb[1], 0);
        ggml_tensor* i = ggml_view_2d(c, z, HC, n_tok, z->nb[1], (size_t)rank * ggml_element_size(z));
        *inj = ggml_scale(c, ggml_sigmoid(c, i), 2.0f);                                            // [HC, n_tok]
        ggml_tensor* sd = ggml_silu(c, d);
        if (gf && order && n_tok == 1 && !pre) { ggml_build_forward_expand(gf, *inj); ggml_build_forward_expand(gf, sd); }
        return hc_mean(c, xn, ggml_mul_mat(c, up, sd), HC, E, n_tok, pre);                         // [E, n_tok]
    }
    if (di) hc_parts(c, di, HC, down, injw);                                // (down and inject in one tensor)
    ggml_tensor* dx = ggml_mul_mat(c, down, xn);
    ggml_tensor* s = hc_mean(c, xn, ggml_mul_mat(c, up, ggml_silu(c, pre ? dx : ggml_scale(c, dx, 1.0f / HC))), HC, E, n_tok, pre);
    if (inj) {
        ggml_tensor* ix = ggml_mul_mat(c, injw, xn);
        *inj = ggml_scale(c, ggml_sigmoid(c, pre ? ix : ggml_scale(c, ix, 1.0f / HC)), 2.0f);
    }
    return s;
}

// TIERLM_PROFILE=1: every 64 graphs of up to 8 tokens (replies, not prompts), prints where the time per graph
// went: preparing it, and per device the input copies and the work. Each split is waited for while this is on.
void Model::read_out(const ggml_tensor* t, std::vector<float>& v, size_t n) {
    static const bool pinned = !(std::getenv("TIERLM_PINNED_OUT") && !std::strcmp(std::getenv("TIERLM_PINNED_OUT"), "0"));
    const size_t bytes = n * sizeof(float);
    ggml_backend_buffer_t b = t->buffer ? t->buffer : t->view_src ? t->view_src->buffer : nullptr;
    if (pinned && b && !ggml_backend_buffer_is_host(b) && bytes <= ((size_t)16 << 20)) {   // (replies' steps; not prompt batches)
        ggml_backend_buffer_type_t hb = nullptr;
        if (ggml_backend_dev_t dev = ggml_backend_buft_get_device(ggml_backend_buffer_get_type(b))) hb = ggml_backend_dev_host_buffer_type(dev);
        if (hb && (!out_pin_ || ggml_backend_buffer_get_size(out_pin_) < bytes || ggml_backend_buffer_get_type(out_pin_) != hb)) {
            if (out_pin_) ggml_backend_buffer_free(out_pin_);
            out_pin_ = ggml_backend_buft_alloc_buffer(hb, std::max(bytes, (size_t)hp_.n_vocab * sizeof(float)));
        }
        if (hb && out_pin_) {
            const float* p = (const float*)ggml_backend_buffer_get_base(out_pin_);
            ggml_backend_tensor_get(t, (void*)p, 0, bytes);
            v.assign(p, p + n);
            return;
        }
    }
    v.resize(n);
    ggml_backend_tensor_get(t, v.data(), 0, bytes);
}

void Model::profile_step(int n_tok, double prep_ms, double compute_ms, double out_ms, double build_ms, double alloc_ms) {
    if (n_tok > 8) {                                              // a prompt batch: its split times, one line
        double copy[16] = {}, work[16] = {}; int64_t splits[16] = {}, inputs[16] = {}, graphs = 0;
        ggml_backend_sched_profile(copy, work, splits, inputs, &graphs, true);
        if (n_tok > 64) {
            std::fprintf(stderr, "profile: %d-token batch:", n_tok);
            for (int b = 0; b < ggml_backend_sched_get_n_backends(sched_) && b < 16; ++b)
                if (splits[b]) std::fprintf(stderr, " %s copies %.0f ms, work %.0f ms (%lld splits);", ggml_backend_name(ggml_backend_sched_get_backend(sched_, b)),
                                            copy[b] / 1000, work[b] / 1000, (long long)splits[b]);
            std::fprintf(stderr, "\n");
        }
        prof_ = {};
        return;
    }
    prof_.graphs++; prof_.tokens += n_tok; prof_.prep += prep_ms; prof_.compute += compute_ms; prof_.out += out_ms;
    prof_.build += build_ms; prof_.alloc += alloc_ms;
    if (prof_.graphs < 64) return;
    double copy[16], work[16]; int64_t splits[16], inputs[16], graphs = 0;
    ggml_backend_sched_profile(copy, work, splits, inputs, &graphs, true);
    const double n = (double)prof_.graphs;
    std::fprintf(stderr, "profile: %d graphs, %.1f tokens each: %.2f ms each = prepare %.2f (build %.2f, place %.2f) + compute %.2f + read out %.2f\n",
                 prof_.graphs, prof_.tokens / n, (prof_.prep + prof_.compute + prof_.out) / n, prof_.prep / n, prof_.build / n,
                 prof_.alloc / n, prof_.compute / n, prof_.out / n);
    std::vector<ggml_backend_t> bs(gpus_.begin(), gpus_.end());
    bs.push_back(cpu_);
    double accounted = 0;
    for (size_t i = 0; i < bs.size() && i < 16; ++i)
        if (splits[i]) {
            std::fprintf(stderr, "profile:   %-10s %5.1f splits, %6.1f inputs: copy in %6.2f ms, work %6.2f ms per graph\n",
                         ggml_backend_name(bs[i]), splits[i] / n, inputs[i] / n, copy[i] / 1000.0 / n, work[i] / 1000.0 / n);
            accounted += (copy[i] + work[i]) / 1000.0 / n;
        }
    // what's left of the compute time: starting each split, waiting for it, switching devices
    std::fprintf(stderr, "profile:   between splits (starting, waiting, switching) %.2f ms per graph; CPU threads %d\n",
                 std::max(0.0, prof_.compute / n - accounted), n_threads_last_);
    if (mb_worker_) {                                            // (0.9.13) the MoE mailbox's CPU worker
        const MoeWorker::Stats w = mb_worker_->take_stats();
        if (w.jobs > 0)
            std::fprintf(stderr, "profile:   MoE worker: computing %.2f ms, waiting for the GPU %.2f ms per graph; %.1f layers a graph, %.1f with nothing in RAM\n",
                         w.busy_ms / n, w.wait_ms / n, w.jobs / n, w.empty / n);
    }
    prof_ = {};
}

Model::Graph Model::build(int n_tok, int n_kv_end, bool want_routing, int n_logits, bool want_hidden, int snapshots,
                          const std::vector<SeqGroup>* groups, std::vector<uint8_t>* mem) {
    const Hparams& hp = hp_;
    const int n_kv = kv_span(n_kv_end), n_past = n_kv_end - n_tok;   // (attn_block takes the span as n_past + n_tok)
    const SeqGroup one{0, n_tok};
    const std::vector<SeqGroup> single(1, one);
    const std::vector<SeqGroup>& grp = groups ? *groups : single;
    const int hd = hp.head_dim;

    if (!mem) drop_reuse();                                        // (its memory is about to be built over)
    Graph g;
    std::vector<uint8_t>& gm = mem ? *mem : graph_mem(n_tok == 1 ? 0 : 1, n_tok);
    ggml_init_params ip{ gm.size(), gm.data(), /*no_alloc=*/true };
    ggml_context* c = g.ctx = ggml_init(ip);
    g.n_tok = n_tok;
    g.mb_ok = mb_on_ && mb_worker_ && n_tok <= mb_max_tok_ && !hot_only_;   // (see ffn_block: the mailbox)
    g.gf = ggml_new_graph_custom(c, graph_size_, false);

    g.inp = ggml_new_tensor_1d(c, GGML_TYPE_I32, n_tok);
    ggml_set_input(g.inp);
    g.mrope = build_mrope_;
    g.pos = ggml_new_tensor_1d(c, GGML_TYPE_I32, g.mrope ? 4 * n_tok : n_tok);
    ggml_set_input(g.pos);
    if (build_images_) {
        g.img = ggml_new_tensor_2d(c, GGML_TYPE_F32, hp.n_embd, n_tok);  ggml_set_input(g.img);
        g.keep = ggml_new_tensor_2d(c, GGML_TYPE_F32, 1, n_tok);         ggml_set_input(g.keep);
    }
    g.cells = ggml_new_tensor_1d(c, GGML_TYPE_I32, n_tok);
    ggml_set_input(g.cells);
    if (hp.mamba) { g.zero_id = ggml_new_tensor_1d(c, GGML_TYPE_I32, 1); ggml_set_input(g.zero_id); }
    // Mask (0 = visible, -inf = not): each token sees its own conversation's earlier positions (and itself).
    g.mask = ggml_new_tensor_2d(c, GGML_TYPE_F16, n_kv, n_tok);
    ggml_set_input(g.mask);
    if (kv_chunk_any() && kv_chunk_rows(n_tok, n_kv) > 0 && n_kv > kv_chunk_rows(n_tok, n_kv)) {
        g.mask_piece_rows = kv_chunk_rows(n_tok, n_kv);
        for (int r0 = 0; r0 < n_kv; r0 += g.mask_piece_rows) {
            ggml_tensor* mp = ggml_new_tensor_2d(c, GGML_TYPE_F16, std::min(g.mask_piece_rows, n_kv - r0), n_tok);
            ggml_set_input(mp);
            g.mask_pieces.push_back(mp);
        }
    }
    if (hp.n_swa > 0) {                                                    // the same, limited to the last n_swa tokens
        // (rings: over the rings' slots in use, see swa_R_, with each token's slot as an input)
        const int n_kv_swa = swa_R_ ? (swa_kv_build_ > 0 ? swa_kv_build_ : swa_R_ * n_seq_max()) : n_kv;
        g.mask_swa = ggml_new_tensor_2d(c, GGML_TYPE_F16, n_kv_swa, n_tok);
        ggml_set_input(g.mask_swa);
        if (swa_R_) { g.cells_swa = ggml_new_tensor_1d(c, GGML_TYPE_I32, n_tok); ggml_set_input(g.cells_swa); }
    }
    if (!hp.rope_ff.empty()) {
        g.rope_ff = ggml_new_tensor_1d(c, GGML_TYPE_F32, (int64_t)hp.rope_ff.size());
        ggml_set_input(g.rope_ff);
    }
    if (hp.ink) {                                                          // Inkling 2: see fill_ink_inputs
        g.ink_tau = ggml_new_tensor_3d(c, GGML_TYPE_F32, 1, 1, n_tok);       ggml_set_input(g.ink_tau);
        g.ink_rel = ggml_new_tensor_2d(c, GGML_TYPE_I32, n_kv, n_tok);       ggml_set_input(g.ink_rel);
        g.ink_rel_swa = ggml_new_tensor_2d(c, GGML_TYPE_I32, g.mask_swa->ne[0], n_tok);   ggml_set_input(g.ink_rel_swa);
    }
    if (ple_embd_) {                                                       // Flash-Next: the n-gram rows of every token
        g.ngram = ggml_new_tensor_1d(c, GGML_TYPE_I32, (int64_t)hp.ngram.heads() * n_tok);
        ggml_set_input(g.ngram);
    }
    if (qsa_long_ && qsa_gpu_) {                                           // QSA's masks on the GPU (see qsa_mask_gpu)
        const int R = qsa_[0].ratio;
        const int nc = (n_tok + R - 1) / R + 1;                            // the blocks a step of n_tok can touch
        g.qsa_nbt  = n_kv / R;
        g.qsa_crow = ggml_new_tensor_1d(c, GGML_TYPE_I32, (int64_t)nc * R); ggml_set_input(g.qsa_crow);
        g.qsa_clast = ggml_new_tensor_1d(c, GGML_TYPE_I32, nc);            ggml_set_input(g.qsa_clast);
        g.qsa_cpos = ggml_new_tensor_1d(c, GGML_TYPE_I32, nc);             ggml_set_input(g.qsa_cpos);
        g.qsa_nb   = ggml_new_tensor_2d(c, GGML_TYPE_F32, 1, n_tok);       ggml_set_input(g.qsa_nb);
    }

    ggml_tensor* x = ggml_get_rows(c, tok_embd_, g.inp);                   // [n_embd, n_tok]
    if (hp.embd_scale > 0) x = ggml_scale(c, x, hp.embd_scale);           // (Gemma)
    if (tok_norm_) x = ggml_mul(c, ggml_rms_norm(c, x, hp.rms_eps), tok_norm_);   // (Inkling 2: the embedding normed)
    // Gemma 4 E2B/E4B: per-layer inputs [ple, n_layer, n_tok]: each token's own rows of a table (scaled by sqrt(ple)),
    // plus a projection of the (scaled) embedding (by 1/sqrt(width), then normed), the two added and scaled by 1/sqrt(2)
    ggml_tensor* g4_pl = nullptr;
    if (g4_ple_tok_) {
        const int P = hp.g4_ple, NL = hp.n_layer;
        ggml_tensor* pe = ggml_scale(c, ggml_get_rows(c, g4_ple_tok_, g.inp), std::sqrt((float)P));     // [P NL, n]
        ggml_tensor* pr = ggml_scale(c, ggml_mul_mat(c, g4_ple_proj_, x), 1.0f / std::sqrt((float)hp.n_embd));
        pr = ggml_mul(c, ggml_rms_norm(c, ggml_reshape_3d(c, pr, P, NL, n_tok), hp.rms_eps), g4_ple_norm_);
        g4_pl = ggml_scale(c, ggml_add(c, pr, ggml_reshape_3d(c, pe, P, NL, n_tok)), 1.0f / std::sqrt(2.0f));
    }
    if (g.img) x = ggml_add(c, ggml_mul(c, x, g.keep), g.img);             // images' words in place of their tokens
    // ---- Flash-Next's hyper-connections (Hugging Face's Qwen4ExpTextGatedResidual) ----
    // The residual stream is HC copies of the width, [HC * E, n_tok], starting as HC copies of the embedding. Before
    // each block, the copies are normed one by one (hc_norm), low-rank mixing weights are made from all of them,
    // sigmoid(up(silu(down(normed) / HC))), and the block's input is the mean over the copies of weights x normed.
    // The block's output is added back to every copy, times 2 sigmoid(inject(normed) / HC) for that copy.
    const int HC = hp.hc, E = hp.n_embd;
    // TIERLM_TRACE=1 (debugging): name some of each layer's results so step() prints a summary of each one
    static const bool trace = std::getenv("TIERLM_TRACE") != nullptr;
    auto tr = [&](ggml_tensor* t, const char* what, int layer) {
        if (trace && t) ggml_format_name(t, "tr:%s-%d", what, layer);
        return t;
    };
    auto gnorm = [&](ggml_tensor* t, ggml_tensor* w, int64_t T) {          // RMS norm over each copy, times w
        return hc_norm(c, g.gf, t, w, E, HC, T, hp.rms_eps);
    };
    auto hc_mix = [&](ggml_tensor* X, ggml_tensor* nw, ggml_tensor* down, ggml_tensor* up, ggml_tensor* injw, ggml_tensor** inj,
                      ggml_tensor* di = nullptr) {
        return hc_read(c, gnorm(X, nw, n_tok), down, up, injw, inj, di, HC, E, n_tok, strided_views_ok(), g.gf, hc_pre_);   // [E, n_tok]
    };
    auto hc_add = [&](ggml_tensor* X, ggml_tensor* y, ggml_tensor* inj) { return hc_inject(c, X, y, inj, HC, E, n_tok); };
    // ---- Flash-Next's per-layer embedding (Hugging Face's Qwen4ExpTextPLELayer) ----
    // The token's n-gram rows (heads x ple_dim numbers) give one value for the width and a key for every copy;
    // each copy's normed activations gate the value: g = sum(key x query) / sqrt(E), sign(g) sqrt(|g|), sigmoid.
    // The gated values, normed, go through a dilated causal convolution (taps ngram_size apart) with silu, added
    // to the gated values. The convolution's last inputs are kept per conversation (Layer::ple_states).
    auto ple = [&](const Layer& L, ggml_tensor* X) -> ggml_tensor* {
        const int NH = hp.ngram.heads(), D = hp.ple_dim, K = hp.ple_kernel, DIL = hp.ngram.ngram, SL = hp.ple_state_len();
        const int64_t C = (int64_t)HC * E;
        ggml_tensor* emb = ggml_get_rows(c, ple_embd_, g.ngram);
        if (ple_embd_scale_ != 1.0f) emb = ggml_scale(c, emb, ple_embd_scale_);          // (FP8 tables: see ple_embd_scale_)
        emb = ggml_reshape_2d(c, emb, (int64_t)D * NH, n_tok);
        ggml_tensor* key = gnorm(ggml_mul_mat(c, L.ple_key, emb), L.ple_norm_key, n_tok);   // [C, n_tok]
        ggml_tensor* val = ggml_mul_mat(c, L.ple_value, emb);                               // [E, n_tok]
        ggml_tensor* qry = gnorm(X, L.ple_norm_query, n_tok);
        ggml_tensor* gt = ggml_sum_rows(c, ggml_reshape_3d(c, ggml_mul(c, key, qry), E, HC, n_tok));   // [1, HC, n_tok]
        gt = ggml_scale(c, gt, 1.0f / std::sqrt((float)E));
        gt = ggml_mul(c, ggml_sgn(c, gt), ggml_sqrt(c, ggml_clamp(c, ggml_abs(c, gt), 1e-6f, 3.0e38f)));
        ggml_tensor* gv = ggml_mul(c, ggml_repeat_4d(c, ggml_reshape_3d(c, val, E, 1, n_tok), E, HC, n_tok, 1), ggml_sigmoid(c, gt));
        gv = ggml_reshape_2d(c, gv, C, n_tok);                                               // [C, n_tok]
        ggml_tensor* gvn = gnorm(gv, L.ple_norm_conv, n_tok);
        // the taps, one [C, 1] each (channel c's taps are K numbers in a row: turned once, [C, K], and tap k is its
        // k-th column)
        std::vector<ggml_tensor*> w(K);
        {
            ggml_tensor* all = ggml_cont(c, ggml_transpose(c, ggml_reshape_2d(c, L.ple_conv, K, C)));
            if (all->type != GGML_TYPE_F32) all = ggml_cast(c, all, GGML_TYPE_F32);
            for (int k = 0; k < K; ++k) w[k] = ggml_view_2d(c, all, C, 1, all->nb[1], (size_t)k * all->nb[1]);
        }
        ggml_tensor* co = nullptr;
        for (int gi = 0, t0 = 0; gi < (int)grp.size(); t0 += grp[gi].n, ++gi) {
            const int n = grp[gi].n;
            ggml_tensor* st = L.ple_states[grp[gi].seq];                                     // [C, SL]
            ggml_tensor* cur = n == n_tok ? gvn : ggml_view_2d(c, gvn, C, n, gvn->nb[1], (size_t)t0 * gvn->nb[1]);
            ggml_tensor* xc = ggml_concat(c, st, cur, 1);                                    // [C, SL + n]
            ggml_build_forward_expand(g.gf, ggml_cpy(c, ggml_view_2d(c, xc, C, SL, xc->nb[1], (size_t)n * xc->nb[1]), st));
            if (snapshots > 1) {
                // For dropping the last d tokens: the inputs kept as they were before them (as DeltaNet's rollback).
                auto& rb = g.ple_rollback[(int)(&L - layers_.data())];
                rb.assign(std::min(snapshots, n), nullptr);
                for (int d = 1; d < (int)rb.size(); ++d) {
                    rb[d] = ggml_cont(c, ggml_view_2d(c, xc, C, SL, xc->nb[1], (size_t)(n - d) * xc->nb[1]));
                    ggml_set_output(rb[d]);
                    ggml_build_forward_expand(g.gf, rb[d]);
                }
            }
            ggml_tensor* sum = nullptr;
            for (int k = 0; k < K; ++k) {
                ggml_tensor* tap = ggml_mul(c, ggml_view_2d(c, xc, C, n, xc->nb[1], (size_t)k * DIL * xc->nb[1]), w[k]);
                sum = sum ? ggml_add(c, sum, tap) : tap;
            }
            sum = ggml_silu(c, sum);
            co = co ? ggml_concat(c, co, sum, 1) : sum;
        }
        return ggml_add(c, gv, co);
    };
    if (HC) x = ggml_reshape_2d(c, ggml_repeat_4d(c, ggml_reshape_3d(c, x, E, 1, n_tok), E, HC, n_tok, 1), (int64_t)E * HC, n_tok);
    // Remember which layer created each tensor, so a layer split can keep RAM layers wholly on the CPU.
    ggml_tensor* mark = nullptr;
    auto tag = [&](int layer) {
        for (ggml_tensor* t = mark ? ggml_get_next_tensor(c, mark) : ggml_get_first_tensor(c); t; t = ggml_get_next_tensor(c, t)) {
            if (layer >= 0 && pin_layers_) g.owner.push_back({t, layer});
            mark = t;
        }
    };
    if (hp.ink) x = ink_layers(c, g, x, n_tok, n_kv, grp, snapshots, want_routing, tag);
    // The layers in the order they run: once each, or a loop's layers [loop_lo, loop_hi) once a pass (each later pass
    // with its own caches: loop_slot; guessing ahead may run fewer passes, see set_loop_draft). (layer, pass)
    std::vector<std::pair<int, int>> visits;
    if (!hp.ink) {
        const int NL = (int)layers_.size(), passes = hp.looped() ? (loop_draft_ > 0 ? loop_draft_ : hp.loop_passes) : 1;
        const int lo = hp.looped() ? hp.loop_lo : NL, hi = hp.looped() ? hp.loop_hi : NL;
        for (int li = 0; li < lo; ++li) visits.push_back({li, 0});
        for (int p = 0; p < passes; ++p) for (int li = lo; li < hi; ++li) visits.push_back({li, p});
        for (int li = hi; li < NL; ++li) visits.push_back({li, 0});
    }
    // ---- SenseNova-Loop's mHC (see Hparams::mhc), as its Hugging Face code computes it ----
    // The streams are [E, MS, n] (stream s's numbers at s E). A router reads them all, normed together (eps 1e-6, no
    // weight): pre (MS), post (MS), and the mixing matrix's logits (MS x MS, row r = the stream written, column c =
    // the stream read), plus the bias. The block's input is the streams weighted by sigmoid(pre); after the block the
    // streams become mix x streams + 2 sigmoid(post) x the block's output. The mixing matrix: softmax over c, then
    // normalised over r, then (c, r) again, mhc_iters times in all: ggml's dsv4_hc_comb does exactly that with its
    // "dst" as c and "src" as r (its logits are laid out as ours, dst + hc src), so its result is turned for hc_post.
    const int MS = hp.mhc;
    ggml_tensor* mhc_one = nullptr;
    if (MS && !hp.mhc_fixed) {
        mhc_one = ggml_new_tensor_1d(c, GGML_TYPE_F32, 3); ggml_set_input(mhc_one);
        g.in_f32.push_back({mhc_one, std::vector<float>(3, 1.0f)});
    }
    auto mhc_in = [&](ggml_tensor* X, ggml_tensor* w, ggml_tensor* bias, ggml_tensor** post, ggml_tensor** comb) {
        ggml_tensor* raw = ggml_mul_mat(c, w, ggml_rms_norm(c, X, 1e-6f));               // [2 MS (+ MS^2), n]
        ggml_tensor* lg = ggml_add(c, raw, bias);
        auto rows = [&](int from) { return ggml_view_2d(c, lg, MS, n_tok, lg->nb[1], (size_t)from * ggml_element_size(lg)); };
        ggml_tensor* pre = ggml_sigmoid(c, rows(0));
        *post = ggml_scale(c, ggml_sigmoid(c, rows(MS)), 2.0f);
        *comb = nullptr;
        if (!hp.mhc_fixed) {
            ggml_tensor* m = ggml_dsv4_hc_comb(c, raw, mhc_one, bias, 0.0f, hp.mhc_iters);   // [c, r, n]
            *comb = ggml_cont(c, ggml_permute(c, m, 1, 0, 2, 3));                            // [r, c, n]: hc_post's [dst, src]
        }
        ggml_tensor* in = ggml_dsv4_hc_pre(c, ggml_reshape_3d(c, X, E, MS, n_tok), pre);    // [E, n]
        return hp.mhc_pre_scale != 1.0f ? ggml_scale(c, in, hp.mhc_pre_scale) : in;
    };
    auto mhc_out = [&](ggml_tensor* X, ggml_tensor* y, ggml_tensor* post, ggml_tensor* comb) {
        return ggml_reshape_2d(c, ggml_dsv4_hc_post(c, whole(c, y), ggml_reshape_3d(c, X, E, MS, n_tok), post, comb),
                               (int64_t)E * MS, n_tok);
    };
    // ---- NemoChonk (see Hparams::nemochonk) ----
    // The streams are [E, NS, n] (stream s's numbers at s E). A read: sum over s of read[s] x_s (then the part's RMS
    // norm); a write: x_s = x_s keep[s] + y write[s], keep being the retention matrix's diagonal.
    const int NS = hp.nc_streams;
    auto nc_read = [&](ggml_tensor* X, ggml_tensor* r) {
        ggml_tensor* m = ggml_mul(c, ggml_reshape_3d(c, X, E, NS, n_tok), ggml_reshape_3d(c, r, 1, NS, 1));
        ggml_tensor* sum = nullptr;
        for (int k = 0; k < NS; ++k) {
            ggml_tensor* v = ggml_view_2d(c, m, E, n_tok, m->nb[2], (size_t)k * m->nb[1]);
            sum = sum ? ggml_add(c, sum, v) : v;
        }
        return sum;                                                          // [E, n]
    };
    auto nc_write = [&](ggml_tensor* X, ggml_tensor* y, ggml_tensor* w, ggml_tensor* mix) {
        ggml_tensor* keep = ggml_reshape_3d(c, ggml_cont(c, ggml_view_2d(c, mix, 1, NS, (size_t)(NS + 1) * mix->nb[0], 0)), 1, NS, 1);
        ggml_tensor* yw = ggml_mul(c, ggml_repeat_4d(c, ggml_reshape_3d(c, whole(c, y), E, 1, n_tok), E, NS, n_tok, 1),
                                   ggml_reshape_3d(c, w, 1, NS, 1));
        return ggml_reshape_2d(c, ggml_add(c, ggml_mul(c, ggml_reshape_3d(c, X, E, NS, n_tok), keep), yw), (int64_t)E * NS, n_tok);
    };
    // GDP: Gated DeltaNet whose token is gdp_updates steps of the delta rule, each with its own key, value and strength,
    // the decay on the first only and the query read after the last; run as ggml's delta net over U steps a token (the
    // query zero but on the last, the decay zero but on the first). The values are padded to the keys' width (the
    // padded part of the memory stays zero); the output is the real part.
    auto nc_gdp = [&](const Layer& L, ggml_tensor* h, int li, int rk) -> ggml_tensor* {
        const int S = hp.ssm_state, Hh = hp.ssm_v_heads, U = hp.gdp_updates, Dv = hp.gdp_vdim, CD = hp.ssm_conv_dim(), KC = hp.ssm_conv;
        ggml_tensor* qkv = ggml_concat(c, ggml_concat(c, ggml_mul_mat(c, L.wq, h), ggml_mul_mat(c, L.wk, h), 0), ggml_mul_mat(c, L.wv, h), 0);
        ggml_tensor* z    = ggml_mul_mat(c, L.wgate, h);                     // [Dv Hh, n]
        ggml_tensor* b_in = ggml_mul_mat(c, L.ssm_beta, h);                  // [Hh U, n]: update by update
        ggml_tensor* a_in = ggml_mul_mat(c, L.ssm_alpha, h);                 // [Hh, n]
        const int K_op = snapshots > 1 ? U * (snapshots - 1) + 1 : 1;       // (memory kept per step: U a token)
        auto l2 = [&](ggml_tensor* t) { return ggml_scale(c, ggml_rms_norm(c, t, 1e-6f / S), 1.0f / std::sqrt((float)S)); };
        auto run = [&](int sq, int t0, int n) -> ggml_tensor* {
            const bool all = n == n_tok;
            auto cols = [&](ggml_tensor* t) { return all ? t : ggml_view_2d(c, t, t->ne[0], n, t->nb[1], (size_t)t0 * t->nb[1]); };
            ggml_tensor* conv_state = L.conv_states[sq];
            ggml_tensor* ssm_state  = L.ssm_states[sq];
            ggml_tensor* cs  = ggml_reshape_3d(c, conv_state, KC - 1, CD, 1);
            ggml_tensor* q_in = all ? qkv : ggml_cont(c, cols(qkv));
            ggml_tensor* cin = ggml_concat(c, cs, ggml_transpose(c, ggml_reshape_3d(c, q_in, CD, n, 1)), 0);
            ggml_build_forward_expand(g.gf, ggml_cpy(c, ggml_view_3d(c, cin, KC - 1, CD, 1, cin->nb[1], cin->nb[2],
                                                                     (size_t)n * ggml_element_size(cin)), cs));
            ggml_tensor* co = ggml_silu(c, ggml_ssm_conv(c, cin, L.ssm_conv1d));   // [CD, n, 1]
            const size_t es = ggml_element_size(co), rs = co->nb[1];
            ggml_tensor* qh = l2(ggml_view_3d(c, co, S, Hh, n, S * es, rs, 0));                         // [S, Hh, n]
            ggml_tensor* kh = ggml_cont(c, ggml_view_4d(c, co, S, Hh, U, n, S * es, (size_t)S * Hh * es, rs, (size_t)S * Hh * es));
            kh = l2(ggml_reshape_3d(c, kh, S, Hh, (int64_t)U * n));                                     // step u + U t
            ggml_tensor* vh = ggml_cont(c, ggml_view_4d(c, co, Dv, Hh, U, n, Dv * es, (size_t)Dv * Hh * es, rs,
                                                        (size_t)S * Hh * (1 + U) * es));
            if (Dv < S) vh = ggml_pad(c, vh, S - Dv, 0, 0, 0);
            vh = ggml_reshape_3d(c, vh, S, Hh, (int64_t)U * n);
            ggml_tensor* qx = ggml_reshape_3d(c, ggml_pad_ext(c, ggml_reshape_4d(c, qh, S, Hh, 1, n), 0, 0, 0, 0, U - 1, 0, 0, 0), S, Hh, (int64_t)U * n);
            ggml_tensor* dec = ggml_mul(c, ggml_softplus(c, ggml_add(c, cols(a_in), L.ssm_dt)), L.ssm_a);  // [Hh, n] log decays
            dec = ggml_reshape_4d(c, ggml_pad_ext(c, ggml_reshape_4d(c, dec, 1, Hh, 1, n), 0, 0, 0, 0, 0, U - 1, 0, 0), 1, Hh, (int64_t)U * n, 1);
            ggml_tensor* beta = ggml_reshape_4d(c, ggml_sigmoid(c, ggml_cont(c, cols(b_in))), 1, Hh, (int64_t)U * n, 1);
            tr(co, "gdp_conv", li); tr(dec, "gdp_decay", li);
            ggml_tensor* st  = ggml_reshape_4d(c, ssm_state, S, S, Hh, 1);
            ggml_tensor* res = ggml_gated_delta_net(c, qx, kh, vh, dec, beta, st, K_op);
            const int64_t steps = (int64_t)U * n;
            ggml_tensor* out = ggml_view_3d(c, res, Dv, Hh, n, (size_t)S * 4, (size_t)S * Hh * U * 4, (size_t)(U - 1) * S * Hh * 4);
            ggml_tensor* ns  = ggml_view_1d(c, res, (int64_t)S * S * Hh, (size_t)S * Hh * steps * 4);
            ggml_build_forward_expand(g.gf, ggml_cpy(c, ns, ggml_view_1d(c, ssm_state, (int64_t)S * S * Hh, 0)));
            if (snapshots > 1) {                                             // (see the DeltaNet layers: a token back is U steps)
                ggml_set_output(res);
                auto& rb = g.rollback[rk];
                rb.resize(std::min(snapshots, n));
                for (int d = 1; d < (int)rb.size(); ++d) {
                    rb[d].first = ggml_view_3d(c, res, S, S, Hh, (size_t)S * 4, (size_t)S * S * 4,
                                               ((size_t)S * Hh * steps + (size_t)U * d * S * S * Hh) * 4);
                    rb[d].second = ggml_cont(c, ggml_view_3d(c, cin, KC - 1, CD, 1, cin->nb[1], cin->nb[2], (size_t)(n - d) * ggml_element_size(cin)));
                    ggml_set_output(rb[d].second);
                    ggml_build_forward_expand(g.gf, rb[d].first);
                    ggml_build_forward_expand(g.gf, rb[d].second);
                }
            }
            // the gated norm, gate first: rms_norm(out silu(z)) w, per head
            ggml_tensor* z_in = ggml_reshape_3d(c, all ? z : ggml_cont(c, cols(z)), Dv, Hh, n);
            ggml_tensor* on = ggml_mul(c, ggml_rms_norm(c, ggml_mul(c, ggml_cont(c, out), ggml_silu(c, z_in)), hp.rms_eps),
                                       ggml_reshape_2d(c, L.ssm_norm, Dv, Hh));
            return ggml_reshape_2d(c, on, (int64_t)Dv * Hh, n);
        };
        ggml_tensor* on = nullptr;
        for (int gi = 0, t0 = 0; gi < (int)grp.size(); t0 += grp[gi].n, ++gi) {
            ggml_tensor* part = run(grp[gi].seq, t0, grp[gi].n);
            on = on ? ggml_concat(c, on, part, 1) : part;
        }
        return ggml_mul_mat(c, L.ssm_out, on);
    };
    auto nc_block = [&](const Layer& L, int li, int rk) {
        if (li == 0) x = ggml_reshape_2d(c, ggml_repeat_4d(c, ggml_reshape_3d(c, x, E, 1, n_tok), E, NS, n_tok, 1), (int64_t)E * NS, n_tok);
        auto normed = [&](ggml_tensor* t, ggml_tensor* w) { return ggml_mul(c, ggml_rms_norm(c, t, hp.rms_eps), w); };
        ggml_tensor* h = normed(nc_read(x, L.nc_ra), L.attn_norm);
        ggml_tensor* sh = L.nc_rm ? normed(nc_read(x, L.nc_rm), L.nc_short_norm) : nullptr;   // the experts' read: before the mixer
        ggml_tensor* mo = L.recurrent ? nc_gdp(L, h, li, rk) : attn_nc(c, g, L, h, n_tok, n_past);
        x = nc_write(x, tr(mo, "attn_out", li), L.nc_wa, L.nc_ma);
        if (L.nc_rf) {
            ggml_tensor* fh = normed(nc_read(x, L.nc_rf), L.ffn_norm);
            ggml_tensor* fo = sh ? ffn_block(c, g, L, sh, n_tok, want_routing, nullptr, fh) : ffn_block(c, g, L, fh, n_tok, want_routing);
            x = nc_write(x, tr(fo, "ffn_out", li), L.nc_wf, L.nc_mf);
        }
        if (li == hp.n_layer - 1) x = nc_read(x, nc_head_read_);           // out of the streams (output_norm follows)
    };
    int prev_li = -1;
    // A DFlash drafter's taps: the attention input of the layers it reads (after the hyper-connection read)
    std::vector<ggml_tensor*> dtaps(want_hidden && dfl_ ? dfl_->cf.taps.size() : 0, nullptr);
    for (size_t vi = 0; vi < visits.size(); ++vi) {
        const int li = visits[vi].first, pass = visits[vi].second;
        tag(prev_li);
        prev_li = li;
        const Layer& L = pass ? loop_slot(li, pass) : layers_[li];
        // (a later pass's DeltaNet undo points: after the layers', see accept)
        const int rk = pass ? hp.n_layer + (pass - 1) * hp.loop_n() + li - hp.loop_lo : li;
        if (hp.nemochonk) { nc_block(L, li, rk); continue; }
        const bool mhc = MS && li >= hp.mhc_lo && li < hp.mhc_hi;
        ggml_tensor *m_post = nullptr, *m_comb = nullptr;
        if (mhc && li == hp.mhc_lo)                                          // into the streams: MS copies
            x = ggml_reshape_2d(c, ggml_repeat_4d(c, ggml_reshape_3d(c, x, E, 1, n_tok), E, MS, n_tok, 1), (int64_t)E * MS, n_tok);
        // ---- attention ----
        ggml_tensor* inj = nullptr;                                          // (Flash-Next: each copy's share)
        if (li == 0) tr(x, "in", -1);
        if (HC && L.ple_key) x = ggml_add(c, x, tr(ple(L, x), "ple", li));
        ggml_tensor* h = HC ? hc_mix(x, L.hc_a_norm, L.hc_a_down, L.hc_a_up, L.hc_a_inj, &inj, L.hc_a_di)
                       : mhc ? ggml_mul(c, ggml_rms_norm(c, mhc_in(x, L.mhc_a_w, L.mhc_a_b, &m_post, &m_comb), hp.rms_eps), L.attn_norm)
                            : ggml_mul(c, ggml_rms_norm(c, x, hp.rms_eps), L.attn_norm);
        tr(h, "mix_attn", li); tr(inj, "inj_attn", li);
        if (!dtaps.empty() && pass == 0 && li < (int)dfl_->tap_slot.size() && dfl_->tap_slot[li] >= 0) dtaps[dfl_->tap_slot[li]] = h;
        auto add_back = [&](ggml_tensor* d) { x = HC ? hc_add(x, d, inj) : mhc ? mhc_out(x, d, m_post, m_comb) : ggml_add(c, x, d); };
        if (hp.mamba && L.kind == Hparams::kMamba) {
            // ---- Mamba-2 (Nemotron's running memory) ----
            // One projection gives, per token: z (the output gate), x with B and C (through a short causal
            // convolution and silu), and dt (a step size per head). Each head keeps a state [head width, m_state]:
            //   state = state * exp(dt * A) + dt * x (outer) B,   y = state . C + D * x
            // with dt = softplus(dt + bias), A < 0 per head, and each group's B and C shared by its heads. Then
            // y * silu(z), normed group by group, and back to the model's width.
            const int DI = hp.m_inner, MH = hp.m_heads, DS = hp.m_state, MG = hp.m_groups, KC = hp.ssm_conv;
            const int HDM = DI / MH, CC = hp.ssm_conv_dim();
            ggml_tensor* zx = ggml_mul_mat(c, L.ssm_in, h);                       // [2 DI + 2 MG DS + MH, n_tok]
            if (L.ssm_in_s) zx = ggml_mul(c, zx, L.ssm_in_s);                     // (4-bit files: a scale beside the weights)
            const size_t ez = ggml_element_size(zx);
            auto run = [&](int sq, int t0, int n) -> ggml_tensor* {
                auto rows = [&](int64_t w, int64_t off) {                         // rows [off, off + w) of this conversation's tokens
                    return ggml_cont(c, ggml_view_2d(c, zx, w, n, zx->nb[1], (size_t)t0 * zx->nb[1] + (size_t)off * ez));
                };
                ggml_tensor* conv_state = L.conv_states[sq];
                ggml_tensor* ssm_state  = L.ssm_states[sq];
                ggml_tensor* z = rows(DI, 0);
                // Causal convolution over the last KC inputs: [the KC-1 saved from before | this batch]
                ggml_tensor* cs  = ggml_reshape_3d(c, conv_state, KC - 1, CC, 1);
                ggml_tensor* cin = ggml_concat(c, cs, ggml_transpose(c, ggml_reshape_3d(c, rows(CC, DI), CC, n, 1)), 0);
                ggml_build_forward_expand(g.gf, ggml_cpy(c, ggml_view_3d(c, cin, KC - 1, CC, 1, cin->nb[1], cin->nb[2],
                                                                         (size_t)n * ggml_element_size(cin)), cs));
                ggml_tensor* co = ggml_ssm_conv(c, cin, L.ssm_conv1d);            // [CC, n, 1]
                if (L.ssm_conv_b) co = ggml_add(c, co, L.ssm_conv_b);
                co = ggml_silu(c, co);
                const size_t es = ggml_element_size(co), rs = co->nb[1];
                ggml_tensor* xh = ggml_view_4d(c, co, HDM, MH, n, 1, HDM * es, rs, rs * n, 0);
                ggml_tensor* B  = ggml_view_4d(c, co, DS, MG, n, 1, DS * es, rs, rs * n, (size_t)DI * es);
                ggml_tensor* C  = ggml_view_4d(c, co, DS, MG, n, 1, DS * es, rs, rs * n, (size_t)(DI + MG * DS) * es);
                ggml_tensor* dtb = ggml_add(c, rows(MH, DI + CC), L.ssm_dt);     // [MH, n]: before the softplus
                ggml_tensor* y = nullptr;
                std::vector<ggml_tensor*> back;                                   // the state as it was d tokens back (d >= 1)
                // ggml's scan runs on the CPU and on CUDA (where it also keeps the undo points of a check of guesses:
                // 139 tok/s on an RTX 5090 against 114 written out). Vulkan's scan doesn't keep undo points, so on a
                // GPU other than CUDA a check of guesses has the recurrence written out with ordinary operations,
                // token by token, which keeps the states between the tokens.
                static const int unroll_env = [] { const char* e = std::getenv("TIERLM_MAMBA_UNROLL"); return e ? std::atoi(e) : -1; }();
                const int dev = li < (int)layer_dev_.size() ? layer_dev_[li] : -1;
                const bool cuda_dev = dev >= 0 && dev < (int)gpus_.size() &&
                                      cuda_like(ggml_backend_dev_name(ggml_backend_get_device(gpus_[dev])));
                const bool unroll = unroll_env >= 0 ? n <= unroll_env : snapshots > 1 && dev >= 0 && !cuda_dev;
                if (unroll) {
                    const int R = MH / MG;
                    ggml_tensor* dts = ggml_softplus(c, dtb);                                           // [MH, n]
                    ggml_tensor* dA  = ggml_exp(c, ggml_mul(c, dts, ggml_reshape_2d(c, L.ssm_a, MH, 1)));
                    ggml_tensor* xdt = ggml_mul(c, ggml_reshape_3d(c, ggml_cont(c, xh), HDM, MH, n), ggml_reshape_3d(c, dts, 1, MH, n));
                    auto heads = [&](ggml_tensor* t) {                             // each group's B or C for its R heads in a row
                        t = ggml_repeat_4d(c, ggml_reshape_4d(c, ggml_cont(c, t), DS, 1, MG, n), DS, R, MG, n);
                        return ggml_reshape_3d(c, t, DS, MH, n);
                    };
                    ggml_tensor *Bh = heads(B), *Ch = heads(C);
                    ggml_tensor* S = ssm_state;                                                          // [DS, HDM, MH]
                    std::vector<ggml_tensor*> states;
                    for (int t = 0; t < n; ++t) {
                        auto col = [&](ggml_tensor* a, int64_t d0, int64_t d1, int64_t d2) {             // token t of [.., .., n]
                            const size_t per = (size_t)(ggml_nelements(a) / n) * ggml_element_size(a);
                            return ggml_reshape_3d(c, ggml_view_1d(c, a, ggml_nelements(a) / n, (size_t)t * per), d0, d1, d2);
                        };
                        ggml_tensor* outer = ggml_mul(c, ggml_repeat_4d(c, col(Bh, DS, 1, MH), DS, HDM, MH, 1), col(xdt, 1, HDM, MH));
                        S = ggml_add(c, ggml_mul(c, S, col(dA, 1, 1, MH)), outer);
                        states.push_back(S);
                        ggml_tensor* yt = ggml_reshape_2d(c, ggml_sum_rows(c, ggml_mul(c, S, col(Ch, DS, 1, MH))), DI, 1);
                        y = y ? ggml_concat(c, y, yt, 1) : yt;                                           // [DI, t + 1]
                    }
                    y = ggml_reshape_4d(c, y, HDM, MH, n, 1);
                    ggml_build_forward_expand(g.gf, ggml_cpy(c, S, ssm_state));
                    for (int d = 1; d < std::min(snapshots, n); ++d) back.push_back(ggml_cont(c, states[n - 1 - d]));
                } else {
                    ggml_tensor* st = ggml_reshape_4d(c, ssm_state, DS, HDM, MH, 1);
                    // Outputs [HDM, MH, n], then the new state. With snapshots > 1 the scan also keeps the state as it
                    // was 1, 2, ... tokens back, so a speculative check can be undone for the tokens that weren't accepted.
                    ggml_tensor* res = ggml_ssm_scan(c, st, xh, ggml_reshape_3d(c, dtb, MH, n, 1), L.ssm_a, B, C, g.zero_id,
                                                     std::max(1, std::min(snapshots, n)));       // (the scan does the softplus)
                    const size_t y_bytes = (size_t)DI * n * 4, st_bytes = (size_t)DS * DI * 4;
                    y = ggml_view_4d(c, res, HDM, MH, n, 1, (size_t)HDM * 4, (size_t)DI * 4, y_bytes, 0);
                    ggml_tensor* ns = ggml_view_1d(c, res, (int64_t)DS * DI, y_bytes);
                    ggml_build_forward_expand(g.gf, ggml_cpy(c, ns, ggml_view_1d(c, ssm_state, (int64_t)DS * DI, 0)));
                    if (snapshots > 1) ggml_set_output(res);
                    for (int d = 1; d < std::min(snapshots, n); ++d)
                        back.push_back(ggml_view_3d(c, res, DS, HDM, MH, (size_t)DS * 4, (size_t)DS * HDM * 4, y_bytes + (size_t)d * st_bytes));
                }
                if (snapshots > 1) {
                    auto& rb = g.rollback[li];
                    rb.resize(std::min(snapshots, n));
                    for (int d = 1; d < (int)rb.size(); ++d) {
                        rb[d].first = back[d - 1];
                        rb[d].second = ggml_cont(c, ggml_view_3d(c, cin, KC - 1, CC, 1, cin->nb[1], cin->nb[2],
                                                                 (size_t)(n - d) * ggml_element_size(cin)));
                        if (unroll) ggml_set_output(rb[d].first);                 // (the scan's: views of its one result)
                        ggml_set_output(rb[d].second);
                        ggml_build_forward_expand(g.gf, rb[d].first);
                        ggml_build_forward_expand(g.gf, rb[d].second);
                    }
                }
                y = ggml_add(c, y, ggml_mul(c, xh, L.ssm_d));                     // D: each head's own share of x
                y = ggml_mul(c, ggml_reshape_2d(c, ggml_cont(c, y), DI, n), ggml_silu(c, z));
                if (L.ssm_norm) {                                                 // each group normed on its own
                    y = ggml_mul(c, ggml_rms_norm(c, ggml_reshape_3d(c, y, DI / MG, MG, n), hp.rms_eps), L.ssm_norm);
                    y = ggml_reshape_2d(c, y, DI, n);
                }
                return y;
            };
            ggml_tensor* y = nullptr;
            for (int gi = 0, t0 = 0; gi < (int)grp.size(); t0 += grp[gi].n, ++gi) {
                ggml_tensor* part = run(grp[gi].seq, t0, grp[gi].n);
                y = y ? ggml_concat(c, y, part, 1) : part;
            }
            ggml_tensor* o = ggml_mul_mat(c, L.ssm_out, y);
            if (L.ssm_out_s) o = ggml_mul(c, o, L.ssm_out_s);
            add_back(tr(o, "mamba_out", li));
            continue;
        }
        if (hp.mamba) {                                                           // attention alone, or the experts alone
            add_back(L.kind == Hparams::kAttn ? tr(attn_block(c, g, L, h, n_tok, n_past), "attn_out", li)
                                              : tr(ffn_block(c, g, L, h, n_tok, want_routing), "ffn_out", li));
            continue;
        }
        if (L.recurrent) {
            // ---- Gated DeltaNet (linear attention with a running memory) ----
            const int S = hp.ssm_state, Hk = hp.ssm_k_heads, Hv = hp.ssm_v_heads, CD = hp.ssm_conv_dim(), KC = hp.ssm_conv;
            const int R = Hv / Hk;                                               // value heads per key head
            ggml_tensor *qkv, *z;
            if (L.ssm_in) {
                // Older Qwen3-Next files: per key head [q | k | R values | R gates]. Gather into [all q | all k | all v].
                ggml_tensor* m  = ggml_reshape_3d(c, ggml_mul_mat(c, L.ssm_in, h), 2 * S + 2 * R * S, Hk, n_tok);
                const size_t e = ggml_element_size(m);
                auto part = [&](int64_t w, int64_t off) {
                    return ggml_cont_2d(c, ggml_view_3d(c, m, w, Hk, n_tok, m->nb[1], m->nb[2], (size_t)off * e), w * Hk, n_tok);
                };
                qkv = ggml_concat(c, ggml_concat(c, part(S, 0), part(S, S), 0), part((int64_t)R * S, 2 * S), 0);   // [CD, n_tok]
                z   = part((int64_t)R * S, 2 * S + (int64_t)R * S);                                                 // [S*Hv, n_tok]
            } else if (L.wqkv_z && n_tok == 1 && joined_one_mm()) {           // one token: one product, its two parts
                ggml_tensor* m = ggml_mul_mat(c, L.wqkv_z, h);
                qkv = ggml_view_2d(c, m, CD, 1, m->nb[1], 0);
                z   = ggml_view_2d(c, m, (int64_t)S * Hv, 1, m->nb[1], (size_t)CD * ggml_element_size(m));
            } else if (L.wqkv_z) {                                               // (one tensor: its two row ranges)
                ggml_tensor* w = L.wqkv_z;
                qkv = ggml_mul_mat(c, ggml_view_2d(c, w, w->ne[0], CD, w->nb[1], 0), h);
                z   = ggml_mul_mat(c, ggml_view_2d(c, w, w->ne[0], (int64_t)S * Hv, w->nb[1], (size_t)CD * w->nb[1]), h);
            } else {
                qkv = ggml_mul_mat(c, L.wqkv, h);                                // [CD, n_tok]
                z   = ggml_mul_mat(c, L.wgate, h);                               // [S*Hv, n_tok]
            }
            ggml_tensor *b_in, *a_in;                                            // [Hv, n_tok] each
            if (L.ssm_ba) {                                                      // Qwen3-Next: per key head [R betas | R alphas]
                ggml_tensor* ba = ggml_reshape_3d(c, ggml_mul_mat(c, L.ssm_ba, h), 2 * R, Hk, n_tok);
                const size_t e = ggml_element_size(ba);
                b_in = ggml_cont_2d(c, ggml_view_3d(c, ba, R, Hk, n_tok, ba->nb[1], ba->nb[2], 0), Hv, n_tok);
                a_in = ggml_cont_2d(c, ggml_view_3d(c, ba, R, Hk, n_tok, ba->nb[1], ba->nb[2], (size_t)R * e), Hv, n_tok);
            } else if (L.ssm_beta_alpha && n_tok == 1 && joined_one_mm()) {
                ggml_tensor* m = ggml_mul_mat(c, L.ssm_beta_alpha, h);
                b_in = ggml_view_2d(c, m, Hv, 1, m->nb[1], 0);
                a_in = ggml_view_2d(c, m, Hv, 1, m->nb[1], (size_t)Hv * ggml_element_size(m));
            } else if (L.ssm_beta_alpha) {
                ggml_tensor* w = L.ssm_beta_alpha;
                b_in = ggml_mul_mat(c, ggml_view_2d(c, w, w->ne[0], Hv, w->nb[1], 0), h);
                a_in = ggml_mul_mat(c, ggml_view_2d(c, w, w->ne[0], Hv, w->nb[1], (size_t)Hv * w->nb[1]), h);
            } else {
                b_in = ggml_mul_mat(c, L.ssm_beta, h);
                a_in = ggml_mul_mat(c, L.ssm_alpha, h);
            }
            // One conversation's tokens [t0, t0 + n) through the convolution and the memory, with that
            // conversation's saved inputs and memory; returns the gated, normed output [S*Hv, n].
            auto run = [&](int sq, int t0, int n) -> ggml_tensor* {
                const bool all = n == n_tok;
                auto cols = [&](ggml_tensor* t) {                                 // columns [t0, t0 + n) of [rows, n_tok]
                    return all ? t : ggml_view_2d(c, t, t->ne[0], n, t->nb[1], (size_t)t0 * t->nb[1]);
                };
                ggml_tensor* conv_state = L.conv_states[sq];
                ggml_tensor* ssm_state  = L.ssm_states[sq];
                ggml_tensor* beta = ggml_sigmoid(c, cols(b_in));                     // how strongly to write, per head
                beta = ggml_reshape_4d(c, beta, 1, Hv, n, 1);
                // log of the memory's decay: -exp(A_log) * softplus(alpha + dt_bias)  (ssm_a holds -exp(A_log))
                ggml_tensor* dec = ggml_mul(c, ggml_softplus(c, ggml_add(c, cols(a_in), L.ssm_dt)), L.ssm_a);
                dec = ggml_reshape_4d(c, dec, 1, Hv, n, 1);
                // Causal convolution over the last KC inputs: [the KC-1 saved from before | this batch]
                ggml_tensor* cs  = ggml_reshape_3d(c, conv_state, KC - 1, CD, 1);
                ggml_tensor* q_in = all ? qkv : ggml_cont(c, cols(qkv));
                ggml_tensor* cin = ggml_concat(c, cs, ggml_transpose(c, ggml_reshape_3d(c, q_in, CD, n, 1)), 0);
                ggml_build_forward_expand(g.gf, ggml_cpy(c, ggml_view_3d(c, cin, KC - 1, CD, 1, cin->nb[1], cin->nb[2],
                                                                         (size_t)n * ggml_element_size(cin)), cs));
                ggml_tensor* co = ggml_silu(c, ggml_ssm_conv(c, cin, L.ssm_conv1d)); // [CD, n, 1]
                tr(q_in, "dn_qkv", li); tr(co, "dn_conv", li); tr(dec, "dn_decay", li); tr(beta, "dn_beta", li);
                const size_t es = ggml_element_size(co), rs = co->nb[1];
                ggml_tensor* qh = ggml_view_4d(c, co, S, Hk, n, 1, S * es, rs, rs * n, 0);
                ggml_tensor* kh = ggml_view_4d(c, co, S, Hk, n, 1, S * es, rs, rs * n, (size_t)S * Hk * es);
                ggml_tensor* vh = ggml_view_4d(c, co, S, Hv, n, 1, S * es, rs, rs * n, (size_t)2 * S * Hk * es);
                // l2-normalise q and k: x / sqrt(sum(x^2) + eps), written with rms_norm so every backend has it
                auto l2 = [&](ggml_tensor* t) { return ggml_scale(c, ggml_rms_norm(c, t, hp.rms_eps / S), 1.0f / std::sqrt((float)S)); };
                qh = l2(qh);
                kh = l2(kh);
                tr(qh, "dn_q", li); tr(kh, "dn_k", li);
                if (hp.v_grouped && R > 1) {
                    // Value heads grouped by key head (head j uses key head j / R): repeat each key head R times in place.
                    auto rep_heads = [&](ggml_tensor* t) {
                        t = ggml_repeat_4d(c, ggml_reshape_4d(c, t, S, 1, Hk, n), S, R, Hk, n);
                        return ggml_reshape_4d(c, t, S, Hv, n, 1);
                    };
                    qh = rep_heads(qh);
                    kh = rep_heads(kh);
                }
                ggml_tensor* st  = ggml_reshape_4d(c, ssm_state, S, S, Hv, 1);
                // Outputs, then the new memory. With snapshots > 1 the op also keeps the memory as it was 1, 2, ...
                // tokens back, so a speculative check can be undone for the tokens that weren't accepted.
                ggml_tensor* res = ggml_gated_delta_net(c, qh, kh, vh, dec, beta, st, snapshots);
                ggml_tensor* out = ggml_view_4d(c, res, S, Hv, n, 1, (size_t)S * 4, (size_t)S * Hv * 4, (size_t)S * Hv * n * 4, 0);
                ggml_tensor* ns  = ggml_view_1d(c, res, (int64_t)S * S * Hv, (size_t)S * Hv * n * 4);
                ggml_build_forward_expand(g.gf, ggml_cpy(c, ns, ggml_view_1d(c, ssm_state, (int64_t)S * S * Hv, 0)));
                if (snapshots > 1) {
                    // For dropping the last d tokens: the memory d tokens back, and the convolution's last inputs before
                    // them. Kept as outputs until Model::accept() has used them. (One conversation only.)
                    ggml_set_output(res);
                    auto& rb = g.rollback[rk];
                    rb.resize(std::min(snapshots, n));
                    for (int d = 1; d < (int)rb.size(); ++d) {
                        rb[d].first = ggml_view_3d(c, res, S, S, Hv, (size_t)S * 4, (size_t)S * S * 4,
                                                   ((size_t)S * Hv * n + (size_t)d * S * S * Hv) * 4);
                        rb[d].second = ggml_cont(c, ggml_view_3d(c, cin, KC - 1, CD, 1, cin->nb[1], cin->nb[2],
                                                                 (size_t)(n - d) * ggml_element_size(cin)));
                        ggml_set_output(rb[d].second);
                        ggml_build_forward_expand(g.gf, rb[d].first);      // views get their memory only as graph nodes
                        ggml_build_forward_expand(g.gf, rb[d].second);
                    }
                }
                // Gated norm: rms_norm(out) * w * silu(z) (Flash-Next: sigmoid(z)), then back to the model width
                ggml_tensor* z_in = all ? z : ggml_cont(c, cols(z));
                tr(out, "dn_out", li); tr(z_in, "dn_z", li);
                ggml_tensor* z4 = ggml_reshape_4d(c, z_in, S, Hv, n, 1);
                ggml_tensor* on = ggml_mul(c, ggml_mul(c, ggml_rms_norm(c, out, hp.rms_eps), L.ssm_norm),
                                           hp.dn_sigmoid_gate ? ggml_sigmoid(c, z4) : ggml_silu(c, z4));
                return ggml_reshape_2d(c, on, (int64_t)S * Hv, n);
            };
            ggml_tensor* on = nullptr;
            for (int gi = 0, t0 = 0; gi < (int)grp.size(); t0 += grp[gi].n, ++gi) {
                ggml_tensor* part = run(grp[gi].seq, t0, grp[gi].n);
                on = on ? ggml_concat(c, on, part, 1) : part;
            }
            add_back(tr(ggml_mul_mat(c, L.ssm_out, on), "attn_out", li));
        } else {
            ggml_tensor* ao = attn_block(c, g, L, h, n_tok, n_past);
            if (L.attn_post_norm) ao = ggml_mul(c, ggml_rms_norm(c, ao, hp.rms_eps), L.attn_post_norm);   // (Gemma)
            add_back(tr(ao, "attn_out", li));
        }
        tr(x, "res_attn", li);

        h = HC ? hc_mix(x, L.hc_f_norm, L.hc_f_down, L.hc_f_up, L.hc_f_inj, &inj, L.hc_f_di)
               : mhc ? ggml_mul(c, ggml_rms_norm(c, mhc_in(x, L.mhc_f_w, L.mhc_f_b, &m_post, &m_comb), hp.rms_eps), L.ffn_norm)
               : ggml_mul(c, ggml_rms_norm(c, x, hp.rms_eps), L.ffn_norm);
        tr(h, "mix_ffn", li); tr(inj, "inj_ffn", li);
        ggml_tensor* fo;
        if (hp.gemma4 && L.router) {
            // Gemma 4's 26B A4B: the dense MLP on the usual input, and beside it the experts, on the residual stream
            // normed their own way (the router reads it normed without weight, scaled by its own weights and by
            // 1/sqrt(width)); each path normed, then added
            ggml_tensor* xn = ggml_rms_norm(c, x, hp.rms_eps);
            // One token: h kept to the end of the step. The MLP is narrower than the model here, so otherwise its
            // GeGLU's output can take h's memory, and the GPU then won't run gate, up and GeGLU as one kernel (it
            // would write what it still reads). TIERLM_G4_KEEP_H=0: as before.
            static const bool keep_h = !(std::getenv("TIERLM_G4_KEEP_H") && !std::strcmp(std::getenv("TIERLM_G4_KEEP_H"), "0"));
            if (keep_h && n_tok == 1) ggml_set_output(h);
            ggml_tensor* mlp = ggml_mul_mat(c, L.down, ggml_geglu_split(c, ggml_mul_mat(c, L.gate, h), ggml_mul_mat(c, L.up, h)));
            mlp = ggml_mul(c, ggml_rms_norm(c, mlp, hp.rms_eps), L.ffn_post_norm1);
            ggml_tensor* rin = ggml_scale(c, ggml_mul(c, xn, L.router_scale), 1.0f / std::sqrt((float)hp.n_embd));
            ggml_tensor* moe = ffn_block(c, g, L, ggml_mul(c, xn, L.ffn_pre_norm2), n_tok, want_routing, rin);
            moe = ggml_mul(c, ggml_rms_norm(c, moe, hp.rms_eps), L.ffn_post_norm2);
            fo = ggml_add(c, mlp, moe);
        } else fo = ffn_block(c, g, L, h, n_tok, want_routing);
        if (L.ffn_post_norm) fo = ggml_mul(c, ggml_rms_norm(c, fo, hp.rms_eps), L.ffn_post_norm);           // (Gemma)
        add_back(tr(fo, "ffn_out", li));
        if (L.ple_gate && g4_pl) {                                          // Gemma 4 E2B/E4B: this layer's per-layer input
            ggml_tensor* pl = ggml_view_2d(c, g4_pl, hp.g4_ple, n_tok, g4_pl->nb[2], (size_t)li * g4_pl->nb[1]);
            ggml_tensor* p = ggml_mul(c, ggml_gelu(c, ggml_mul_mat(c, L.ple_gate, x)), pl);
            p = ggml_mul(c, ggml_rms_norm(c, ggml_mul_mat(c, L.ple_proj, p), hp.rms_eps), L.ple_post);
            x = ggml_add(c, x, p);
        }
        if (L.out_scale) x = ggml_mul(c, x, L.out_scale);                  // Gemma 4: the layer's output scale
        if (mhc && li == hp.mhc_hi - 1) {                                   // out of the streams: their mean
            ggml_tensor* sum = nullptr;
            for (int k = 0; k < MS; ++k) {
                ggml_tensor* v = ggml_view_2d(c, x, E, n_tok, x->nb[1], (size_t)k * E * ggml_element_size(x));
                sum = sum ? ggml_add(c, sum, v) : v;
            }
            x = ggml_scale(c, sum, 1.0f / MS);
        }
        tr(x, "res", li);
    }
    tag(hp.ink ? (int)layers_.size() - 1 : prev_li);

    if (!g.orders.empty()) {                                               // every layer's picks in one tensor
        // (Nemotron: blocks pick different numbers of experts, so the lists are joined end to end instead)
        bool even = true;
        for (ggml_tensor* o : g.orders) even &= o->ne[0] == g.orders[0]->ne[0];
        ggml_tensor* r = even ? g.orders[0] : ggml_reshape_1d(c, g.orders[0], ggml_nelements(g.orders[0]));
        for (size_t l = 1; l < g.orders.size(); ++l)
            r = even ? ggml_concat(c, r, g.orders[l], 1)                                       // [n_used, n_tok * L]
                     : ggml_concat(c, r, ggml_reshape_1d(c, g.orders[l], ggml_nelements(g.orders[l])), 0);
        ggml_set_output(r);
        ggml_build_forward_expand(g.gf, r);
        g.routing = r;
    }

    if (!dtaps.empty() && std::all_of(dtaps.begin(), dtaps.end(), [](ggml_tensor* t) { return t != nullptr; })) {
        ggml_tensor* t = ggml_cont(c, dtaps[0]);                            // [n_taps * n_embd, n_tok]
        for (size_t j = 1; j < dtaps.size(); ++j) t = ggml_concat(c, t, ggml_cont(c, dtaps[j]), 0);
        g.taps = t; ggml_set_output(t); ggml_build_forward_expand(g.gf, t);
    }
    if (want_hidden && HC) {                                                // [HC * E, n_tok]: the copies, for the MTP block
        g.hidden = ggml_cont(c, x); ggml_set_output(g.hidden); ggml_build_forward_expand(g.gf, g.hidden);
    }
    x = HC ? whole(c, hc_mix(x, out_hc_norm_, out_hc_down_, out_hc_up_, nullptr, nullptr))   // the last mixer
           : ggml_mul(c, ggml_rms_norm(c, x, hp.rms_eps), out_norm_);
    tr(x, "final", -1);
    if (want_hidden && !HC) { g.hidden = x; ggml_set_output(x); }          // [n_embd, n_tok]: what the MTP head reads
    ggml_tensor* last;
    if (groups) {                                                           // several conversations: each one's last token
        g.out_idx = ggml_new_tensor_1d(c, GGML_TYPE_I32, (int64_t)grp.size());
        ggml_set_input(g.out_idx);
        last = ggml_get_rows(c, x, g.out_idx);                              // [n_embd, n_groups]
    } else {
        n_logits = std::max(1, std::min(n_logits, n_tok));                 // predictions for the last n_logits positions
        last = ggml_view_2d(c, x, hp.n_embd, n_logits, x->nb[1], (size_t)(n_tok - n_logits) * x->nb[1]);
    }
    g.logits = ggml_mul_mat(c, output_, last);                             // [n_vocab, n_logits]
    if (hp.final_softcap > 0)                                               // (Gemma 2/4: cap tanh(logits / cap))
        g.logits = ggml_scale(c, ggml_tanh(c, ggml_scale(c, g.logits, 1.0f / hp.final_softcap)), hp.final_softcap);
    if (g.logits->ne[0] > hp.n_vocab)                                       // (Inkling 2: the table's padding dropped)
        g.logits = ggml_cont(c, ggml_view_2d(c, g.logits, hp.n_vocab, g.logits->ne[1], g.logits->nb[1], 0));
    ggml_set_output(g.logits);
    ggml_build_forward_expand(g.gf, g.logits);
    return g;
}

} // namespace tierlm
