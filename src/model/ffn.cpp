// src/model/ffn.cpp: part of tierlm::Model, cut from src/model.cpp (S0, rebuild/contracts/SPLIT_PLAN.md).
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

// Feed-forward for one layer: dense SwiGLU, or mixture of experts (with an optional shared expert).
// Returns the output to be added to the residual stream.
// Makes the expert ids of each token distinct (see the hot-expert split in ffn_block). ids is I32
// [n_used, n_tok]; userdata is the number of experts in the part. A repeated id is replaced by the lowest id
// this token does not use yet (the placement keeps every part at least n_used experts big).
void distinct_ids(ggml_tensor* dst, const ggml_tensor* a, int ith, int nth, void* userdata) {
    if (ith != 0) return;
    (void)nth;
    const int64_t n_used = a->ne[0], n_tok = a->ne[1];
    for (int64_t t = 0; t < n_tok; ++t) {
        const int32_t* in = (const int32_t*)((const char*)a->data + t * a->nb[1]);
        int32_t* out = (int32_t*)((char*)dst->data + t * dst->nb[1]);
        // userdata: the part's size; negative for a RAM part read from the file, whose "no expert here" is the size
        // itself (out of range: it has no zero expert), moved to an unused expert like a repeat (its weight is 0)
        const int32_t n_part = std::abs((int32_t)(intptr_t)userdata);
        for (int64_t k = 0; k < n_used; ++k) out[k] = in[k];
        for (int64_t k = 0; k < n_used; ++k) {
            bool dup = out[k] < 0 || out[k] >= n_part;
            for (int64_t j = 0; j < k; ++j) if (out[j] == out[k]) { dup = true; break; }
            if (!dup) continue;
            for (int32_t cand = 0; cand < n_part; ++cand) {
                bool used = false;
                for (int64_t j = 0; j < n_used; ++j) if (out[j] == cand) { used = true; break; }
                if (!used) { out[k] = cand; break; }
            }
        }
    }
}

// For the RAM part of a split layer when the CPU computes it (a few tokens): picks that point at the zero expert
// (the part's last one; userdata is the part's size) become -1, which the CPU kernel skips, writing zeros. So
// the CPU computes only the experts that live in RAM, instead of multiplying the zero expert out as well.
// A RAM pick left out (TIERLM_COLD_SKIP): its id becomes -1, so the CPU skips it, where its weight b is 0.
static void drop_unweighted_ids(ggml_tensor* dst, const ggml_tensor* a, const ggml_tensor* b, int ith, int nth, void* userdata) {
    (void)nth; (void)userdata;
    if (ith != 0) return;
    for (int64_t t = 0; t < a->ne[1]; ++t) {
        const int32_t* in = (const int32_t*)((const char*)a->data + t * a->nb[1]);
        const float* w = (const float*)((const char*)b->data + t * b->nb[2]);
        int32_t* out = (int32_t*)((char*)dst->data + t * dst->nb[1]);
        for (int64_t k = 0; k < a->ne[0]; ++k) out[k] = w[k * (b->nb[1] / sizeof(float))] == 0.0f ? -1 : in[k];
    }
}

void skip_zero_ids(ggml_tensor* dst, const ggml_tensor* a, int ith, int nth, void* userdata) {
    if (ith != 0) return;
    (void)nth;
    const int32_t u = (int32_t)(intptr_t)userdata;
    const int32_t zero = u > 0 ? u - 1 : -u;                  // negative: read from the file, no zero expert (see distinct_ids)
    for (int64_t t = 0; t < a->ne[1]; ++t) {
        const int32_t* in = (const int32_t*)((const char*)a->data + t * a->nb[1]);
        int32_t* out = (int32_t*)((char*)dst->data + t * dst->nb[1]);
        for (int64_t k = 0; k < a->ne[0]; ++k) out[k] = in[k] == zero ? -1 : in[k];
    }
}

// The SSD tier: once the router has picked a layer's experts, the operating system is asked to start reading each
// chosen expert's weights from the drive (all of them at once, in large reads), before the CPU gets to them, instead
// of the CPU waiting on one small page read after another. The ids pass through unchanged. userdata: the Layer.
static std::atomic<unsigned long long> g_ssd_ahead{0};   // bytes asked for ahead (TIERLM_SSD_LOG=1 prints them)
static void prefetch_experts(ggml_tensor* dst, const ggml_tensor* a, int ith, int nth, void* userdata) {
    (void)nth;
    if (ith != 0) return;
    std::memcpy(dst->data, a->data, ggml_nbytes(a));
    if (std::getenv("TIERLM_SSD_PREFETCH") && std::string(std::getenv("TIERLM_SSD_PREFETCH")) == "0") return;
    const auto* pf = (const SsdPrefetch*)userdata;
    const int64_t n_expert = pf->n_expert;
    std::vector<char> seen((size_t)n_expert, 0);
    if (pf->keep) {                                              // the keep set counts the picks; the ones it holds need no reading
        std::vector<int32_t> ids;
        ids.reserve((size_t)(a->ne[0] * a->ne[1]));
        for (int64_t t = 0; t < a->ne[1]; ++t) {
            const int32_t* in = (const int32_t*)((const char*)a->data + t * a->nb[1]);
            for (int64_t k = 0; k < a->ne[0]; ++k) ids.push_back(in[k]);
        }
        pf->keep->picked(pf->layer, ids.data(), (int)ids.size(), &seen);   // (kept: marked seen)
    }
    for (int64_t t = 0; t < a->ne[1]; ++t) {
        const int32_t* in = (const int32_t*)((const char*)a->data + t * a->nb[1]);
        for (int64_t k = 0; k < a->ne[0]; ++k) {
            const int32_t e = in[k];
            if (e < 0 || e >= n_expert || seen[e]) continue;
            seen[e] = 1;
            for (const ggml_tensor* x : pf->parts)
                if (x) { MappedFile::prefetch((const char*)x->data + (size_t)e * x->nb[2], x->nb[2]); g_ssd_ahead += x->nb[2]; }
        }
    }
    static const bool log = std::getenv("TIERLM_SSD_LOG") != nullptr;
    static auto last = std::chrono::steady_clock::now();
    if (log && (std::chrono::steady_clock::now() - last > std::chrono::seconds(2) || std::string(std::getenv("TIERLM_SSD_LOG")) == "2")) {
        last = std::chrono::steady_clock::now();
        std::fprintf(stderr, "SSD tier: %.2f GB asked for ahead so far\n", g_ssd_ahead.load() / 1e9);
    }
}

// TIERLM_ROUTING_FUSED=0: the router's steps where they fall and its weights' sum unclamped, as before 0.9.8.3.
static bool routing_fused() {
    static const bool on = !(std::getenv("TIERLM_ROUTING_FUSED") && !std::strcmp(std::getenv("TIERLM_ROUTING_FUSED"), "0"));
    return on;
}
ggml_tensor* Model::ffn_block(ggml_context* c, Graph& g, const Layer& L, ggml_tensor* h, int n_tok, bool want_routing,
                              ggml_tensor* router_in, ggml_tensor* shared_in) {
    const Hparams& hp = hp_;
    // relu squared (Nemotron); NemoChonk clamps first: relu(c tanh(x / c))^2
    auto relu2 = [&](ggml_tensor* t) {
        if (hp.relu2_clamp > 0) t = ggml_scale(c, ggml_tanh(c, ggml_scale(c, t, 1.0f / hp.relu2_clamp)), hp.relu2_clamp);
        return ggml_sqr(c, ggml_relu(c, t));
    };
    ggml_tensor* const sh_in = shared_in ? shared_in : h;
        if (!L.router && !L.gate && L.up) return ggml_mul_mat(c, L.down, relu2(ggml_mul_mat(c, L.up, h)));   // (NemoChonk: no gate)
        if (!L.router) {
            // ---- dense SwiGLU feed-forward (dense models, and Flint's first layers) ----
            // one SwiGLU step (not silu, then multiply): the GPU then does both multiplies and it in one kernel
            ggml_tensor* act = hp.gelu_ffn ? ggml_geglu_split(c, ggml_mul_mat(c, L.gate, h), ggml_mul_mat(c, L.up, h))   // (Gemma)
                                           : ggml_swiglu_split(c, ggml_mul_mat(c, L.gate, h), ggml_mul_mat(c, L.up, h));
            return ggml_mul_mat(c, L.down, act);
        }
        // ---- mixture of experts ----
        // (Nemotron: each block has its own number of experts and of experts per token)
        const int NE = hp.n_expert_at(L.index), NU = hp.n_used_at(L.index);
        ggml_tensor* scores = ggml_mul_mat(c, L.router, router_in ? router_in : h);   // [n_expert, n_tok]
        if (L.router_b) scores = ggml_add(c, scores, L.router_b);
        // Most families: softmax over all experts, then the top ones' probabilities. gpt-oss: the top scores, then
        // softmax over just those (same top experts either way: softmax keeps the order).
        ggml_tensor* probs = hp.dsv4 ? ggml_sqrt(c, ggml_softplus(c, scores))     // DeepSeek V4: sqrt(softplus)
                           : hp.expert_sigmoid ? ggml_sigmoid(c, scores)          // Flint: each expert's own sigmoid
                           : hp.expert_softmax_first ? ggml_soft_max(c, scores) : scores;
        // Which experts: by probs, or (DeepSeek V3) by probs plus a per-expert bias, and only from the best groups.
        ggml_tensor* choice = L.exp_probs_b ? ggml_add(c, probs, L.exp_probs_b) : probs;
        if (hp.n_group > 1) {
            // each group's score: the sum of its two best (V3) or its best (V2); groups below the topk_group-th best
            // are shut out by a large negative amount
            const int G = hp.n_group, per = NE / G;
            ggml_tensor* c3 = ggml_reshape_3d(c, ggml_cont(c, choice), per, G, n_tok);
            ggml_tensor* srt = ggml_argsort(c, c3, GGML_SORT_ORDER_DESC);  // [per, G, n_tok]
            const int top = hp.group_sum2 ? std::min(2, per) : 1;
            ggml_tensor* best = ggml_get_rows(c, ggml_reshape_4d(c, c3, 1, per, G, n_tok),
                                              ggml_view_3d(c, srt, top, G, n_tok, srt->nb[1], srt->nb[2], 0));   // [1, top, G, n_tok]
            ggml_tensor* gs = ggml_sum_rows(c, ggml_reshape_3d(c, best, top, G, n_tok));                       // [1, G, n_tok]
            gs = ggml_reshape_2d(c, gs, G, n_tok);
            ggml_tensor* gsrt = ggml_argsort(c, gs, GGML_SORT_ORDER_DESC); // [G, n_tok]
            ggml_tensor* kth = ggml_get_rows(c, ggml_reshape_3d(c, gs, 1, G, n_tok),
                                             ggml_view_2d(c, gsrt, 1, n_tok, gsrt->nb[1], (size_t)(hp.topk_group - 1) * gsrt->nb[0]));   // [1, 1, n_tok]
            ggml_tensor* thr = ggml_reshape_2d(c, kth, 1, n_tok);
            // kept: score >= the topk_group-th best (step of score - threshold, nudged so the threshold group counts)
            ggml_tensor* keep = ggml_step(c, ggml_scale_bias(c, ggml_sub(c, gs, ggml_repeat(c, thr, gs)), 1.0f, 1e-6f));
            ggml_tensor* pen = ggml_scale_bias(c, keep, 1e9f, -1e9f);      // 0 kept, -1e9 shut out
            c3 = ggml_add(c, c3, ggml_repeat(c, ggml_reshape_3d(c, pen, 1, G, n_tok), c3));
            choice = ggml_reshape_2d(c, c3, NE, n_tok);
        }
        if (hot_only_ && L.hot_bias_g) choice = ggml_add(c, choice, L.hot_bias_g);   // (set_hot_only: the best of those in VRAM)
        ggml_tensor* order = ggml_argsort(c, choice, GGML_SORT_ORDER_DESC); // [n_expert, n_tok] best first
        ggml_tensor* sel   = ggml_view_2d(c, order, NU, n_tok, order->nb[1], 0);   // top n_used
        if (L.d4_tid2eid) sel = ggml_get_rows(c, L.d4_tid2eid, g.inp);    // DeepSeek V4's first layers: a table by token
        // Routing for the dashboard and expert learning: just the chosen experts, copied out compactly. The rankings
        // themselves are not made outputs, so the GPU can still fuse the router's steps; all layers are joined and
        // read back in one go at the end (see build), instead of one GPU read per layer.
        if (want_routing) { g.orders.push_back(ggml_cont(c, sel)); g.order_layers.push_back(L.index); }   // [n_used, n_tok]
        ggml_tensor* w     = ggml_get_rows(c, ggml_reshape_3d(c, probs, 1, NE, n_tok), sel); // [1, n_used, n_tok]
        if (!hp.expert_softmax_first)
            w = ggml_reshape_3d(c, ggml_soft_max(c, ggml_reshape_2d(c, w, NU, n_tok)), 1, NU, n_tok);
        if (hp.expert_renorm) {                                             // chosen weights sum to 1
            ggml_tensor* w2 = ggml_reshape_2d(c, w, NU, n_tok);
            // (the sum held above a floor that a softmax's top picks never reach below, as llama.cpp does: with it, the
            // steps are the pattern the CUDA engine runs as one kernel, see routing_fused below)
            w2 = ggml_div(c, w2, routing_fused() ? ggml_clamp(c, ggml_sum_rows(c, w2), 6.103515625e-5f, INFINITY) : ggml_sum_rows(c, w2));
            w = ggml_reshape_3d(c, w2, 1, NU, n_tok);
        }
        // Inkling 2 (see ink_layers' lean): its softcaps' two factors go with the weights here, and the picks'
        // outputs are summed with one product instead of an addition a pick.
        static const bool ink_lean = std::getenv("TIERLM_INK_PLAIN") == nullptr;
        const bool cap_lean = ink_lean && hp.situ_beta > 0 && L.gate_up_x;
        const float w_scale = (hp.expert_scale != 0.0f ? hp.expert_scale : 1.0f) * (cap_lean ? hp.situ_beta * hp.situ_lbeta : 1.0f);
        if (w_scale != 1.0f) w = ggml_scale(c, w, w_scale);
        // The router's steps (softmax, ranking, the picks' weights, their sum) put in the graph now, one after another:
        // the CUDA engine then runs them as one kernel (topk-moe) instead of about eight, as it would if the experts'
        // products came in between, which is where they'd land otherwise (the weights are used only after them).
        if (routing_fused() && g.gf) ggml_build_forward_expand(g.gf, w);
        ggml_tensor* sel_flat = nullptr;                                     // the picks in a row, made once for all the lookups by pick
        auto sel1d = [&] { return sel_flat ? sel_flat : (sel_flat = ggml_reshape_1d(c, ggml_cont(c, sel), (int64_t)NU * n_tok)); };
        if (L.exp_scale)                                                     // Gemma 4: each expert's own scale
            w = ggml_mul(c, w, ggml_reshape_3d(c, ggml_get_rows(c, ggml_reshape_2d(c, L.exp_scale, 1, NE), sel1d()), 1, NU, n_tok));
        // LatentMoE (Nemotron): the experts read and write a narrower width, between a down and an up projection;
        // the router above and the shared expert below work at the model's.
        ggml_tensor* hx    = L.lat_down ? ggml_mul_mat(c, L.lat_down, h) : h;
        const int64_t XW   = hx->ne[0];
        ggml_tensor* h3    = ggml_reshape_3d(c, hx, XW, 1, n_tok);
        ggml_tensor* xin   = h3;                                            // what the experts read (see overlap below)
        // Experts with a scale each beside their weights (NVFP4 files): what a pick's matrix gives is times its expert's
        // scale, [1, n_used, n_tok]. By the router's own picks, so a split layer's two parts (whose ids are places in
        // their own tensors) share them.
        auto pick_scale = [&](ggml_tensor* sc) -> ggml_tensor* {
            if (!sc) return nullptr;
            return ggml_reshape_3d(c, ggml_get_rows(c, ggml_reshape_2d(c, sc, 1, NE), sel1d()), 1, NU, n_tok);
        };
        ggml_tensor *s_gu = pick_scale(L.x_scale_gu), *s_gate = pick_scale(L.x_scale_gate), *s_up = pick_scale(L.x_scale_up);
        // The chosen experts' outputs, weighted and summed: [n_embd, n_tok]. ids: [n_used, n_tok] into these tensors.
        auto experts = [&](ggml_tensor* gate_up_x, ggml_tensor* gate_x, ggml_tensor* up_x, ggml_tensor* down_x,
                           ggml_tensor* ids, ggml_tensor* wt, ggml_tensor* gate_b = nullptr, ggml_tensor* up_b = nullptr,
                           ggml_tensor* down_b = nullptr, ggml_tensor* bias_ids = nullptr) {
            if (!bias_ids) bias_ids = ids;                                   // (a split layer: the router's own ids, see below)
            ggml_tensor *up, *gate = nullptr, *gu_all = nullptr;             // (gu_all: gate and up in one, when stored so)
            auto scaled = [&](ggml_tensor* t, ggml_tensor* s) { return s ? ggml_mul(c, t, s) : t; };   // (see pick_scale)
            if (hp.expert_relu2) up = scaled(ggml_mul_mat_id(c, up_x, xin, ids), s_up);   // Nemotron: no gate
            else if (gate_up_x) {                                                 // [2*n_ff_exp, n_used, n_tok]: gate, then up
                ggml_tensor* gu = scaled(ggml_mul_mat_id(c, gate_up_x, xin, ids), s_gu);
                const int64_t f = gu->ne[0] / 2;
                gu_all = gu;
                gate = ggml_view_3d(c, gu, f, gu->ne[1], gu->ne[2], gu->nb[1], gu->nb[2], 0);
                up   = ggml_view_3d(c, gu, f, gu->ne[1], gu->ne[2], gu->nb[1], gu->nb[2], f * gu->nb[0]);
            } else {
                up   = scaled(ggml_mul_mat_id(c, up_x, xin, ids), s_up);               // [n_ff_exp, n_used, n_tok]
                gate = scaled(ggml_mul_mat_id(c, gate_x, xin, ids), s_gate);
            }
            if (up_b)   up   = ggml_add_id(c, up, up_b, bias_ids);            // each pick gets its own expert's bias
            if (gate_b) gate = ggml_add_id(c, gate, gate_b, bias_ids);
            if (hp.dsv4 && hp.d4_clamp[L.index] > 0) {                      // DeepSeek V4: SwiGLU's inputs clamped
                const float lim = hp.d4_clamp[L.index];
                gate = ggml_clamp(c, ggml_cont(c, gate), -INFINITY, lim);
                up = ggml_clamp(c, ggml_cont(c, up), -lim, lim);
            }
            ggml_tensor* lean_act = nullptr;
            if (cap_lean && gu_all) {
                // Inkling 2: capped gate and up, cap(t, b) = b tanh(t / b), and act = cap(gate, beta) cap(up, lbeta)
                // sigmoid(gate). Both tanh at once over [gate; up], each row divided by its cap first (capv, an input);
                // beta lbeta is in the picks' weights (w_scale above).
                ggml_tensor* gu = gu_all;                                      // [2 f, n_used, n_tok]: gate, then up
                const int64_t f = gu->ne[0] / 2;
                if (!g.ink_capv) {
                    std::vector<float> v((size_t)(2 * f), 1.0f / hp.situ_lbeta);
                    std::fill(v.begin(), v.begin() + f, 1.0f / hp.situ_beta);
                    g.ink_capv = ggml_new_tensor_1d(c, GGML_TYPE_F32, 2 * f);
                    ggml_set_input(g.ink_capv);
                    g.in_f32.push_back({g.ink_capv, std::move(v)});
                }
                ggml_tensor* th = ggml_tanh(c, ggml_mul(c, gu, g.ink_capv));
                ggml_tensor* tg = ggml_view_3d(c, th, f, th->ne[1], th->ne[2], th->nb[1], th->nb[2], 0);
                ggml_tensor* tu = ggml_view_3d(c, th, f, th->ne[1], th->ne[2], th->nb[1], th->nb[2], f * th->nb[0]);
                ggml_tensor* sg = ggml_sigmoid(c, gu);                         // (of both halves: one step, where the gate's alone needs a copy first)
                sg = ggml_view_3d(c, sg, f, sg->ne[1], sg->ne[2], sg->nb[1], sg->nb[2], 0);
                lean_act = ggml_mul(c, ggml_mul(c, tg, tu), sg);
            } else if (hp.situ_beta > 0) {                                  // Inkling 2: capped gate and up
                gate = ggml_cont(c, gate); up = ggml_cont(c, up);
                auto cap = [&](ggml_tensor* t, float b) { return ggml_scale(c, ggml_tanh(c, ggml_scale(c, t, 1.0f / b)), b); };
                up = ggml_mul(c, cap(up, hp.situ_lbeta), ggml_sigmoid(c, gate));
                gate = cap(gate, hp.situ_beta);
            }
            ggml_tensor* act  = lean_act ? lean_act
                              : hp.situ_beta > 0 ? ggml_mul(c, gate, up)
                              : hp.expert_relu2 ? relu2(up)
                              : hp.swiglu_oai ? ggml_swiglu_oai(c, gate_up_x ? ggml_cont(c, gate) : gate,
                                                                gate_up_x ? ggml_cont(c, up) : up, 1.702f, 7.0f)
                              : hp.gelu_ffn ? ggml_geglu_split(c, gate, up)                          // (Gemma 4)
                              : ggml_swiglu_split(c, gate, up);   // one step (gate_up: on the two halves in place)
            ggml_tensor* down = ggml_mul_mat_id(c, down_x, act, ids);        // [n_embd, n_used, n_tok]
            if (down_b) down = ggml_add_id(c, down, down_b, bias_ids);
            if (ink_lean && hp.ink && !down_b) {                             // the picks' outputs times their weights, summed: one product
                ggml_tensor* dp = ggml_cont(c, ggml_permute(c, down, 1, 0, 2, 3));                    // [n_used, width, n_tok]
                ggml_tensor* s1 = ggml_mul_mat(c, dp, ggml_reshape_3d(c, ggml_is_contiguous(wt) ? wt : ggml_cont(c, wt), NU, 1, n_tok));   // [width, 1, n_tok]
                ggml_mul_mat_set_prec(s1, GGML_PREC_F32);
                return ggml_reshape_2d(c, s1, XW, n_tok);
            }
            down = ggml_mul(c, down, wt);                                    // weight each expert's output
            ggml_tensor* sum = nullptr;
            for (int e = 0; e < NU; ++e) {
                ggml_tensor* s = ggml_view_2d(c, down, XW, n_tok, down->nb[2], e * down->nb[1]);
                sum = sum ? ggml_add(c, sum, s) : s;
            }
            return sum;
        };
        ggml_tensor* moe;
        ggml_tensor* sh_early = nullptr;                                     // the shared expert, if made before the RAM experts
        auto shared_expert = [&]() {
            if (!L.gate_s) return ggml_mul_mat(c, L.down_s, relu2(ggml_mul_mat(c, L.up_s, sh_in)));   // Nemotron, NemoChonk
            if (L.gate_up_sj && !(hp.dsv4 && hp.d4_clamp_s[L.index] > 0)) {      // (see Layer::gate_up_sj)
                ggml_tensor* sh = ggml_mul_mat(c, L.down_s, ggml_swiglu(c, ggml_mul_mat(c, L.gate_up_sj, h)));
                if (L.gate_inp_s) sh = ggml_mul(c, sh, ggml_sigmoid(c, ggml_mul_mat(c, L.gate_inp_s, h)));
                return sh;
            }
            ggml_tensor *sg = ggml_mul_mat(c, L.gate_s, h), *su = ggml_mul_mat(c, L.up_s, h);
            if (hp.dsv4 && hp.d4_clamp_s[L.index] > 0) {
                const float lim = hp.d4_clamp_s[L.index];
                sg = ggml_clamp(c, sg, -INFINITY, lim); su = ggml_clamp(c, su, -lim, lim);
            }
            ggml_tensor* sh = ggml_swiglu_split(c, sg, su);
            sh = ggml_mul_mat(c, L.down_s, sh);                              // [n_embd, n_tok]
            if (L.gate_inp_s) sh = ggml_mul(c, sh, ggml_sigmoid(c, ggml_mul_mat(c, L.gate_inp_s, h)));   // gate: [1, n_tok]
            return sh;
        };
        // A loop's layers (Inkling 2's): their RAM experts are never copied over by the scheduler (they are streamed, a
        // pass at a time, where the card has a stream: see setup_stream). ggml keeps one GPU copy of a weight for
        // the whole step, and the loop reads a layer's experts again two and three passes later, so every loop layer's
        // RAM experts would be in VRAM at once: 7.9 GB of working memory on an 8 GB RTX 3070 Laptop with the busiest
        // experts in VRAM, 6.1 GB with all experts in RAM. Layers outside the loop are read once and handed over as usual.
        const bool in_loop = hp.looped() && L.index >= hp.loop_lo && L.index < hp.loop_hi;
        // (0.9.13) The mailbox (see moe_worker.h): the GPU posts the layer's input, picks and weights to pinned host
        // memory and goes on with the VRAM experts and the shared expert; the CPU worker computes the RAM picks with its
        // own small graph (the same experts() as here, so the same sums) and the GPU picks up their sum when it needs it.
        // No split of the graph, no copies through the scheduler. The worker's graph is made first: if it can't be,
        // the layer goes the usual way.
        auto mailbox = [&](bool split) -> ggml_tensor* {
            ggml_moe_mailbox* mb = L.mb;
            const int od = (int)(split ? L.down_xc : L.down_x)->ne[1];
            if (XW != mb->x_dim || NU != mb->n_used || od != mb->out_dim || n_tok > mb->max_tok) return nullptr;
            if (!g.moe_jobs) g.moe_jobs = std::make_shared<MoeJobs>();
            MoeJob j;
            j.mb = mb; j.n_tok = n_tok; j.n_used = NU; j.out_dim = od;
            j.ids.assign((size_t)NU * n_tok, -1);
            if (split) {
                const int32_t u = L.cold_mapped ? -(int32_t)L.down_xc->ne[2] : (int32_t)L.down_xc->ne[2];
                j.map_cold = (const int32_t*)L.map_cold->data;
                j.none = u > 0 ? u - 1 : -u;
            }
            ggml_init_params ip{ ggml_tensor_overhead() * 256 + ggml_graph_overhead_custom(512, false), nullptr, true };
            j.ctx = ggml_init(ip);
            if (!j.ctx) return nullptr;
            char* base = (char*)mb;
            ggml_tensor* xt = ggml_new_tensor_3d(j.ctx, GGML_TYPE_F32, XW, 1, n_tok);
            xt->data = base + ggml_moe_mailbox_x_off(NU, mb->max_tok);
            ggml_tensor* wt = ggml_new_tensor_3d(j.ctx, GGML_TYPE_F32, 1, NU, n_tok);
            wt->data = base + ggml_moe_mailbox_w_off(NU, mb->max_tok);
            ggml_tensor* it = ggml_new_tensor_2d(j.ctx, GGML_TYPE_I32, NU, n_tok);
            it->data = j.ids.data();
            ggml_tensor *w_gu = split ? L.gate_up_xc : L.gate_up_x, *w_g = split ? L.gate_xc : L.gate_x,
                        *w_u = split ? L.up_xc : L.up_x, *w_dn = split ? L.down_xc : L.down_x;
            // the fused path (see MoeFused) where it applies: plain SwiGLU experts, weights in the file's layout in RAM
            auto plain = [&](const ggml_tensor* t) {
                if (!t) return true;
                if (!t->buffer || !ggml_backend_buffer_is_host(t->buffer) || !ggml_is_contiguous(t)) return false;
                const std::string bn = ggml_backend_buffer_name(t->buffer);
                if (bn.find("REPACK") != std::string::npos || bn.find("AMX") != std::string::npos) return false;
                const ggml_type_traits_cpu* tr = mb_fns_.traits ? mb_fns_.traits(t->type) : nullptr;
                return tr && tr->vec_dot;
            };
            const bool fuse = mb_fused_ && !hp.expert_relu2 && !hp.swiglu_oai && !hp.gelu_ffn && hp.situ_beta <= 0 &&
                              !(hp.dsv4 && hp.d4_clamp[L.index] > 0) && w_dn && (w_gu || (w_g && w_u)) &&
                              plain(w_gu) && plain(w_g) && plain(w_u) && plain(w_dn) && w_dn->ne[1] == od;
            ggml_tensor* out = nullptr;
            if (fuse) {
                auto fu = std::make_unique<MoeFused>();
                fu->fn = mb_fns_;
                fu->xw = (int)XW; fu->nu = NU; fu->d = od; fu->ff = (int)w_dn->ne[0];
                if (w_gu) { fu->gu = (const char*)w_gu->data; fu->gu_rs = w_gu->nb[1]; fu->gu_es = w_gu->nb[2]; fu->t_gu = w_gu->type; }
                else {
                    fu->g = (const char*)w_g->data; fu->g_rs = w_g->nb[1]; fu->g_es = w_g->nb[2]; fu->t_g = w_g->type;
                    fu->u = (const char*)w_u->data; fu->u_rs = w_u->nb[1]; fu->u_es = w_u->nb[2]; fu->t_u = w_u->type;
                }
                fu->dn = (const char*)w_dn->data; fu->dn_rs = w_dn->nb[1]; fu->dn_es = w_dn->nb[2]; fu->t_dn = w_dn->type;
                ggml_tensor* args_a[2] = { xt, it };
                ggml_tensor* a = ggml_custom_4d(j.ctx, GGML_TYPE_F32, 2 * fu->ff, NU, n_tok, 1, args_a, 2, moe_fused_a, GGML_N_TASKS_MAX, fu.get());
                ggml_tensor* args_b[3] = { a, it, wt };
                out = ggml_custom_4d(j.ctx, GGML_TYPE_F32, od, n_tok, 1, 1, args_b, 3, moe_fused_b, GGML_N_TASKS_MAX, fu.get());
                out->data = base + ggml_moe_mailbox_out_off(NU, mb->max_tok, mb->x_dim);   // straight into the mailbox
                j.out_direct = true;
                j.fused = std::move(fu);
            } else {
                ggml_context* const c0 = c;
                ggml_tensor* const x0 = xin;
                c = j.ctx; xin = xt;
                out = split ? experts(w_gu, w_g, w_u, w_dn, it, wt) : experts(w_gu, w_g, w_u, w_dn, it, wt);
                if (out->view_src || !ggml_is_contiguous(out)) out = ggml_cont(c, out);
                c = c0; xin = x0;
            }
            ggml_set_output(out);
            j.gf = ggml_new_graph_custom(j.ctx, 512, false);
            ggml_build_forward_expand(j.gf, out);
            j.galloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(mb_cpu_));
            if (!j.galloc || !ggml_gallocr_alloc_graph(j.galloc, j.gf)) {
                if (j.galloc) ggml_gallocr_free(j.galloc);
                ggml_free(j.ctx);
                return nullptr;
            }
            j.ids_t = it; j.out_t = out;
            g.moe_jobs->jobs.push_back(std::move(j));
            // the GPU's side
            ggml_tensor* x2  = ggml_is_contiguous(hx) ? ggml_reshape_2d(c, hx, XW, n_tok) : ggml_cont_2d(c, hx, XW, n_tok);
            ggml_tensor* ids = ggml_is_contiguous(sel) ? sel : ggml_cont(c, sel);
            ggml_tensor* wc  = ggml_is_contiguous(w) ? w : ggml_cont(c, w);
            ggml_tensor* post = ggml_moe_post(c, x2, ids, wc, split ? L.map_hot_g : nullptr, split ? (int)L.down_xh->ne[2] : 1, mb);
            ggml_build_forward_expand(g.gf, post);
            ggml_tensor* hot = nullptr;
            if (split) {
                ggml_tensor* msk = ggml_reshape_3d(c, ggml_get_rows(c, L.hot_mask_g, sel1d()), 1, NU, n_tok);
                hot = experts(L.gate_up_xh, L.gate_xh, L.up_xh, L.down_xh, post, ggml_mul(c, w, msk));
                ggml_build_forward_expand(g.gf, hot);
            }
            if (L.up_s) { sh_early = shared_expert(); ggml_build_forward_expand(g.gf, sh_early); }
            ggml_tensor* cold = ggml_moe_wait(c, post, od, mb);
            return hot ? ggml_add(c, cold, hot) : cold;                  // (cold first, as below)
        };
        ggml_tensor* via_mb = L.mb && g.mb_ok ? mailbox(L.map_hot != nullptr) : nullptr;
        if (via_mb) {
            moe = via_mb;
        } else if (L.map_hot) {
            // Hot-expert split: each pick is computed by the part that holds it (VRAM or RAM); in the other part it
            // goes to the all-zero expert with weight 0, so it adds nothing. The sum is the same as unsplit.
            // Looked up for the whole ranking (contiguous), then the top n_used rows are used, like sel.
            // Only the chosen experts are looked up (until 0.9.1 the whole ranking was, NE rows a token: 512 for
            // Flash-Next, on the CPU in every layer; at 2,048-token batches that was most of a long prompt's time).
            ggml_tensor* sel_c = ggml_cont(c, sel);
            g.cpu_ops.push_back(sel_c);
            ggml_tensor* sel1 = ggml_reshape_1d(c, sel_c, (int64_t)NU * n_tok);
            auto lookup = [&](ggml_tensor* map) {                            // [n_used, n_tok]: map[sel]
                return ggml_reshape_2d(c, ggml_get_rows(c, map, sel1), NU, n_tok);
            };
            // Made contiguous on the CPU before they go anywhere: a strided view copied to the GPU as an input
            // gave CUDA bad ids (an illegal memory access on an RTX 3070).
            // A token's picks that live in the other part all point at the zero expert, so the same id can repeat
            // within one token. GPU kernels assume a token never picks an expert twice (CUDA's sorter then writes
            // past its buffer), so the repeats are moved to distinct unused experts of this part; their weight is
            // 0 there, so the sum does not change.
            // The RAM part needs it only for big batches (a prompt): those are handed to the GPU, which copies the
            // experts over (ggml's op offload, from 32 tokens). For a few tokens the CPU does it: there the zero-expert
            // picks become -1 and are skipped (see skip_zero_ids), so the CPU computes only the experts in RAM.
            auto remap = [&](ggml_tensor* map, const ggml_tensor* part, bool distinct) {
                ggml_tensor* ids = ggml_cont(c, lookup(map));
                g.cpu_ops.push_back(ids);
                const int64_t n_part = part == L.down_xc && L.cold_mapped ? -part->ne[2] : part->ne[2];
                return ggml_map_custom1(c, ids, distinct ? distinct_ids : skip_zero_ids, 1, (void*)(intptr_t)n_part);
            };
            // All the bookkeeping runs on the CPU, next to the RAM experts, so the work changes device only twice
            // per layer (to the CPU after the router, back to the GPU for the VRAM experts), as with whole layers.
            ggml_tensor* mcont  = ggml_cont(c, lookup(L.hot_mask));
            ggml_tensor* mask   = ggml_reshape_3d(c, mcont, 1, NU, n_tok);
            ggml_tensor* w_hot  = ggml_mul(c, w, mask);                     // [1, n_used, n_tok]
            ggml_tensor* w_cold = ggml_sub(c, w, w_hot);
            if (hot_only_ && L.map_hot_g) {
                // Only the VRAM part (set_hot_only): the router picked the best of the experts in VRAM (see hot_bias_g
                // above), so every pick is there and the RAM part is skipped. Their places in the VRAM part come from
                // its VRAM copy of the map, so the whole step stays on the GPU. Not the model's sum: used only for
                // guesses, which the whole model checks.
                ggml_tensor* sidx  = ggml_reshape_1d(c, ggml_cont(c, sel), (int64_t)NU * n_tok);
                ggml_tensor* ids_h = ggml_reshape_2d(c, ggml_get_rows(c, L.map_hot_g, sidx), NU, n_tok);
                ggml_tensor* ids_b = (L.up_xb || L.gate_xb || L.down_xb) ? ggml_cont(c, sel) : nullptr;
                moe = experts(L.gate_up_xh, L.gate_xh, L.up_xh, L.down_xh, ids_h, w, L.gate_xbh, L.up_xbh, L.down_xbh, ids_b);
            } else {
            // Handing the RAM experts' work to the GPU means copying all of a layer's RAM experts over for the batch,
            // the same cost whatever its size, so it only pays for big batches (see cold_offload_min_): below that
            // the CPU computes just the picks that are in RAM, as it does for a reply's steps.
            static const int offload_batch = [] { const char* e = getenv("GGML_OP_OFFLOAD_MIN_BATCH"); return e ? atoi(e) : 32; }();
            // Streamed (see setup_stream): the RAM experts are read from their VRAM slot, filled ahead on another queue
            // (stream_on_: this step is big enough for it, see stream_ready; that is a smaller size than the copy's)
            // (a turn is a visit of a streamed layer, in the order they run: a loop's layers have one a pass, 0.9.7)
            const int turn = (int)g.stream_marks.size();
            const bool streamed = stream_on_ && L.stream_turn >= 0 && turn < (int)stream_.visits.size() &&
                                  stream_.visits[turn] == L.index;
            const bool cold_gpu = streamed || (!in_loop && n_tok >= std::max(offload_batch, cold_offload_min_));
            const auto* sl = streamed ? &stream_.slots[turn] : nullptr;
            ggml_tensor* gu_c = streamed ? (*sl)[0] : L.gate_up_xc;
            ggml_tensor* g_c  = streamed ? (*sl)[1] : L.gate_xc;
            ggml_tensor* u_c  = streamed ? (*sl)[2] : L.up_xc;
            ggml_tensor* d_c  = streamed ? (*sl)[3] : L.down_xc;
            if (cold_gpu && !streamed)                                   // (handed over by the scheduler: counted for Data movement)
                for (ggml_tensor* t : {gu_c, g_c, u_c, d_c}) if (t) g.lent_bytes += (double)ggml_nbytes(t);
            ggml_tensor* ids_c  = remap(L.map_cold, L.down_xc, cold_gpu);
            ggml_tensor* ids_h  = remap(L.map_hot, L.down_xh, true);
            if (cold_skip_ > 0.0f && !cold_gpu) {
                // TIERLM_COLD_SKIP=x (experimental): a RAM pick whose share of the picks' weight is below x is left out
                // (the CPU skips it), and the rest are scaled up to the picks' whole weight. The VRAM picks always
                // run. Faster (RAM experts are the slow part), but not the model's exact sum: an approximation.
                ggml_tensor* wc   = ggml_cont(c, w);                                              // [1, NU, n_tok]
                ggml_tensor* sw   = ggml_sum_rows(c, ggml_reshape_2d(c, wc, NU, n_tok));           // [1, n_tok]
                ggml_tensor* sh   = ggml_div(c, wc, ggml_reshape_3d(c, ggml_clamp(c, sw, 1e-12f, INFINITY), 1, 1, n_tok));
                ggml_tensor* keep = ggml_step(c, ggml_scale_bias(c, sh, 1.0f, -cold_skip_));      // 1: share above x
                ggml_tensor* cm   = ggml_scale_bias(c, mask, -1.0f, 1.0f);                         // 1: a RAM pick
                ggml_tensor* drop = ggml_mul(c, cm, ggml_scale_bias(c, keep, -1.0f, 1.0f));        // 1: left out
                ggml_tensor* wk   = ggml_mul(c, wc, ggml_scale_bias(c, drop, -1.0f, 1.0f));        // the weights kept
                ggml_tensor* sk   = ggml_sum_rows(c, ggml_reshape_2d(c, wk, NU, n_tok));
                ggml_tensor* sc   = ggml_reshape_3d(c, ggml_div(c, sw, ggml_clamp(c, sk, 1e-12f, INFINITY)), 1, 1, n_tok);
                w_hot  = ggml_mul(c, w_hot, sc);
                w_cold = ggml_mul(c, ggml_mul(c, w_cold, ggml_scale_bias(c, drop, -1.0f, 1.0f)), sc);
                ids_c  = ggml_map_custom2(c, ids_c, w_cold, drop_unweighted_ids, 1, nullptr);
                std::set<ggml_tensor*> seen;                                // all of it on the CPU, with the other bookkeeping
                std::function<void(ggml_tensor*)> put = [&](ggml_tensor* t) {
                    if (!t || t == probs || t == order || t->op == GGML_OP_NONE || !seen.insert(t).second) return;
                    const bool view = t->op == GGML_OP_VIEW || t->op == GGML_OP_RESHAPE || t->op == GGML_OP_PERMUTE || t->op == GGML_OP_TRANSPOSE;
                    if (!view) g.cpu_ops.push_back(t);
                    for (ggml_tensor* src : t->src) put(src);
                };
                for (ggml_tensor* t : {w_hot, w_cold, ids_c}) put(t);
            }
            // Biases (gpt-oss) aren't split: each part has all of them (RAM: the file's; VRAM: a copy) and adds them
            // by the router's own ids. A pick that lives in the other part gets a bias here too, on top of the zero
            // expert's zeros, and then its weight of 0, so it still adds nothing.
            ggml_tensor* ids_b = nullptr;
            if (L.up_xb || L.gate_xb || L.down_xb) { ids_b = ggml_cont(c, sel); g.cpu_ops.push_back(ids_b); }
            for (ggml_tensor* t : {mcont->src[0]->view_src, mcont, w_hot, w_cold, ids_c, ids_c->src[0]->src[0]->view_src, ids_h, ids_h->src[0]->src[0]->view_src})
                if (t) g.cpu_ops.push_back(t);
            // The router weights of the chosen experts (picked out of probs, renormalized, scaled) too.
            std::function<void(ggml_tensor*, int)> on_cpu = [&](ggml_tensor* t, int depth) {
                if (!t || t == probs || t == order || depth > 8) return;
                const bool view = t->op == GGML_OP_VIEW || t->op == GGML_OP_RESHAPE || t->op == GGML_OP_PERMUTE || t->op == GGML_OP_TRANSPOSE;
                if (!view && t->op != GGML_OP_NONE) g.cpu_ops.push_back(t);
                for (ggml_tensor* src : t->src) if (src && src != probs && src != order) on_cpu(src, depth + 1);
            };
            on_cpu(w, 0);
            ggml_build_forward_expand(g.gf, w_cold);                        // weights first, then the lookups: one hand-off
            ggml_tensor *cold, *hot;
            if (overlap_) {
                // CPU and GPU at once: all the bookkeeping first (CPU), then the VRAM experts and the shared expert
                // (GPU: the scheduler starts them and goes on), then the RAM experts (CPU, while the GPU works).
                // The sum is the same as below, in the same order, so the result doesn't change.
                // The RAM experts' input is copied to the CPU with the bookkeeping, so their own step has nothing
                // to fetch from the GPU and needn't wait for it.
                ggml_tensor* h_cpu = ggml_cont(c, h3);
                g.cpu_ops.push_back(h_cpu);
                for (ggml_tensor* t : {w_hot, ids_c, ids_h, h_cpu, ids_b}) if (t) ggml_build_forward_expand(g.gf, t);
                hot = experts(L.gate_up_xh, L.gate_xh, L.up_xh, L.down_xh, ids_h, w_hot, L.gate_xbh, L.up_xbh, L.down_xbh, ids_b);
                ggml_build_forward_expand(g.gf, hot);
                if (L.up_s) { sh_early = shared_expert(); ggml_build_forward_expand(g.gf, sh_early); }
                xin = h_cpu;
                cold = experts(gu_c, g_c, u_c, d_c, ids_c, w_cold, L.gate_xb, L.up_xb, L.down_xb, ids_b);
                xin = h3;
            } else {
                cold = experts(gu_c, g_c, u_c, d_c, ids_c, w_cold, L.gate_xb, L.up_xb, L.down_xb, ids_b);
                hot  = experts(L.gate_up_xh, L.gate_xh, L.up_xh, L.down_xh, ids_h, w_hot, L.gate_xbh, L.up_xbh, L.down_xbh, ids_b);
            }
            if (!cold_gpu) {                                                // (the scheduler may hand it to the GPU: keep it on the CPU,
                                                                            // whose ids skip the VRAM part's picks with -1)
                std::set<ggml_tensor*> seen;
                std::function<void(ggml_tensor*)> pin = [&](ggml_tensor* t) {
                    if (!t || t == ids_c || t == ids_b || t == w_cold || t == h3 || t == xin || t == s_gu || t == s_gate || t == s_up ||
                        t->op == GGML_OP_NONE || !seen.insert(t).second) return;      // (what the part reads: not its own steps)
                    g.cpu_ops.push_back(t);
                    for (ggml_tensor* src : t->src) pin(src);
                };
                pin(cold);
            }
            if (streamed) {                                                 // the slot is free once this is done
                ggml_tensor* mk = cold;
                while (mk->op == GGML_OP_VIEW || mk->op == GGML_OP_RESHAPE) mk = mk->src[0];
                g.stream_marks.push_back({mk, turn});
            }
            moe = ggml_add(c, cold, hot);                                   // cold first: the graph runs the RAM part, then the VRAM part
            }
        } else {
            ggml_tensor* ids = sel;
            if (L.ssd && n_tok < 32) {                                       // experts on the drive: read the picks ahead
                ids = ggml_cont(c, sel);
                g.cpu_ops.push_back(ids);
                ids = ggml_map_custom1(c, ids, prefetch_experts, 1, (void*)L.ssd);
                g.cpu_ops.push_back(ids);
            }
            moe = experts(L.gate_up_x, L.gate_x, L.up_x, L.down_x, ids, w, L.gate_xb, L.up_xb, L.down_xb);
            // All of a layer's experts in RAM (not split): ggml's CUDA engine hands their work to the GPU from 32 tokens,
            // copying all of them over for the batch. Since 0.9.1 it can (pinned, not repacked), so below the same size
            // as split layers (cold_offload_min_) they stay on the CPU, or a short message pays for the copy:
            // gpt-oss-120b (38 GB of experts in RAM) took 0.7 s for a 34-token message.
            const ggml_tensor* wx = L.down_x;
            const bool in_ram = wx && wx->buffer && ggml_backend_buffer_is_host(wx->buffer) && main_ != cpu_;
            if (in_ram && n_tok > 1 && (n_tok < cold_offload_min_ || in_loop)) {
                std::set<ggml_tensor*> seen;
                std::function<void(ggml_tensor*)> pin = [&](ggml_tensor* t) {
                    if (!t || t == ids || t == w || t == h3 || t == xin || t->op == GGML_OP_NONE || !seen.insert(t).second) return;
                    const bool view = t->op == GGML_OP_VIEW || t->op == GGML_OP_RESHAPE || t->op == GGML_OP_PERMUTE || t->op == GGML_OP_TRANSPOSE;
                    if (!view) g.cpu_ops.push_back(t);
                    for (ggml_tensor* src : t->src) pin(src);
                };
                pin(moe);
            }
        }
        if (L.routed_norm) moe = ggml_mul(c, ggml_rms_norm(c, moe, hp.rms_eps), L.routed_norm);   // (NemoChonk: normed first)
        if (L.lat_up) moe = ggml_mul_mat(c, L.lat_up, moe);                  // back to the model's width
        if (L.up_s) moe = ggml_add(c, moe, sh_early ? sh_early : shared_expert());   // shared expert
        return moe;
}

} // namespace tierlm
