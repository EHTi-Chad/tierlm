// src/model/ink.cpp: part of tierlm::Model, cut from src/model.cpp (S0, rebuild/contracts/SPLIT_PLAN.md).
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include "tmem.h"
#include <windows.h>
#endif
#include "model.h"
#include "gguf_split.h"
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "backends.h"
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

// ---- Inkling 2 (see Hparams::ink), as Hugging Face's Inkling2(Loop)TextModel computes it ----
// x: the normed embedding [n_embd, n_tok]. Returns the last depth mixer's output (before the final norm).
ggml_tensor* Model::ink_layers(ggml_context* c, Graph& g, ggml_tensor* x, int n_tok, int n_kv, const std::vector<SeqGroup>& grp,
                               int snapshots, bool want_routing, const std::function<void(int)>& tag) {
    const Hparams& hp = hp_;
    const int E = hp.n_embd, K = hp.ink_conv;
    const bool one = grp.size() == 1;
    tag(-1);
    // Attention over the depth: the earlier blocks' outputs and cur, each normed (no weight), mixed by attention with
    // nq learned queries (the same at every position). Returns [E, nq, n_tok].
    // Inkling 2 on a GPU: a token's step is thousands of small GPU steps (Mini, an RTX 5090: 8,157, and 13.3 ms for
    // them, whatever they compute), so its time goes with their number. lean: the same values from fewer steps
    // (TIERLM_INK_PLAIN=1, developers: as first written, to compare).
    static const bool lean = std::getenv("TIERLM_INK_PLAIN") == nullptr;
    // (lean: the blocks' outputs normed and stacked once for all the mixers that read the same blocks; a norm is per
    // vector, so it is the same whether a vector is normed alone or in the stack)
    std::map<std::vector<ggml_tensor*>, ggml_tensor*> stacks;                 // [E, blocks, n_tok], the latest block first
    std::function<ggml_tensor*(const std::vector<ggml_tensor*>&)> stack_of = [&](const std::vector<ggml_tensor*>& bl) -> ggml_tensor* {
        if (bl.empty()) return nullptr;
        auto it = stacks.find(bl);
        if (it != stacks.end()) return it->second;
        ggml_tensor* top = ggml_rms_norm(c, ggml_reshape_3d(c, bl.back(), E, 1, n_tok), 1e-6f);
        ggml_tensor* under = stack_of(std::vector<ggml_tensor*>(bl.begin(), bl.end() - 1));
        return stacks[bl] = under ? ggml_concat(c, top, under, 1) : top;
    };
    auto mix = [&](const std::vector<ggml_tensor*>& blocks, ggml_tensor* cur, ggml_tensor* query, int nq) -> ggml_tensor* {
        ggml_tensor* S = ggml_reshape_3d(c, cur, E, 1, n_tok);
        if (lean) {
            S = ggml_rms_norm(c, S, 1e-6f);
            if (ggml_tensor* under = stack_of(blocks)) S = ggml_concat(c, under, S, 1);
        } else {
            for (ggml_tensor* b : blocks) S = ggml_concat(c, ggml_reshape_3d(c, b, E, 1, n_tok), S, 1);
            S = ggml_rms_norm(c, S, 1e-6f);                                   // [E, nb, n_tok]
        }
        const int64_t nb = S->ne[1];
        ggml_tensor* sc;
        if (lean && n_tok == 1)                                               // (one token: the scores laid out as used)
            sc = ggml_reshape_3d(c, ggml_mul_mat(c, ggml_reshape_2d(c, S, E, nb), ggml_reshape_2d(c, query, E, nq)), nb, nq, 1);
        else {
            sc = ggml_mul_mat(c, ggml_reshape_2d(c, query, E, nq), ggml_reshape_2d(c, S, E, nb * n_tok));   // [nq, nb n_tok]
            sc = ggml_cont(c, ggml_permute(c, ggml_reshape_3d(c, sc, nq, nb, n_tok), 1, 0, 2, 3));      // [nb, nq, n_tok]
        }
        sc = ggml_soft_max_ext(c, sc, nullptr, 1.0f / std::sqrt((float)E), 0.0f);
        return ggml_mul_mat(c, ggml_cont(c, ggml_permute(c, S, 1, 0, 2, 3)), sc);                     // [E, nq, n_tok]
    };
    auto pick = [&](ggml_tensor* m, int j) {                                  // query j's output of mix: [E, n_tok]
        if (lean && m->ne[1] == 1) return ggml_reshape_2d(c, m, E, n_tok);    // (the only one: as it is)
        ggml_tensor* v = ggml_view_2d(c, m, E, n_tok, m->nb[2], (size_t)j * m->nb[1]);
        return lean && n_tok == 1 ? v : ggml_cont(c, v);                      // (one token: one vector, contiguous already)
    };
    // Each vector (over ne0) times scale, then scaled down to a length of at most thr. lean: ggml's l2 norm divides by
    // the length or its eps, whichever is larger (every engine), so with eps thr, times thr, it is that clip in one
    // step: t thr / max(|t|, thr). unscaled: without the last "times thr", for the caller to fold into a later scale.
    auto clip = [&](ggml_tensor* t, ggml_tensor* scale, float thr, bool unscaled = false) {
        if (scale) t = ggml_mul(c, t, scale);
        if (lean) {
            ggml_tensor* d = ggml_l2_norm(c, t, thr);
            return unscaled ? d : ggml_scale(c, d, thr);
        }
        ggml_tensor* d = ggml_scale_bias(c, ggml_sqrt(c, ggml_sum_rows(c, ggml_sqr(c, t))), 1.0f, 1e-6f);
        ggml_tensor* f = ggml_clamp(c, ggml_div(c, ggml_fill(c, d, thr), d), -INFINITY, 1.0f);
        return ggml_mul(c, t, f);
    };
    // A loop layer's message gate: (1 - forget) cur + gain msg, both from the normed pair through a low-rank projection
    auto gate = [&](const Layer& L, int k, ggml_tensor* cur, ggml_tensor* msg) {
        // [2E, n_tok]. (lean: the pair side by side [E, 2, n_tok], normed vector by vector, is that already)
        ggml_tensor* in = lean ? ggml_reshape_2d(c, ggml_rms_norm(c, ggml_concat(c, ggml_reshape_3d(c, cur, E, 1, n_tok),
                                                                                  ggml_reshape_3d(c, msg, E, 1, n_tok), 1), hp.rms_eps), 2 * E, n_tok)
                               : ggml_concat(c, ggml_rms_norm(c, cur, hp.rms_eps), ggml_rms_norm(c, msg, hp.rms_eps), 0);
        ggml_tensor* lo = ggml_mul_mat(c, L.ink_down[k], in);
        ggml_tensor *gain, *forget;
        if (L.ink_gf4) {                                                      // (packed: both from one product)
            ggml_tensor* gf = ggml_tanh(c, ggml_mul_mat(c, ggml_view_2d(c, L.ink_gf4, L.ink_gf4->ne[0], 2 * E, L.ink_gf4->nb[1],
                                                                        (size_t)k * L.ink_gf4->nb[2]), lo));   // [2E, n_tok]
            gain = ggml_view_2d(c, gf, E, n_tok, gf->nb[1], 0);
            forget = ggml_view_2d(c, gf, E, n_tok, gf->nb[1], (size_t)E * ggml_element_size(gf));
        } else {
            gain = ggml_tanh(c, ggml_mul_mat(c, L.ink_gain[k], lo));
            forget = ggml_tanh(c, ggml_mul_mat(c, L.ink_forget[k], lo));
        }
        return ggml_add(c, ggml_sub(c, cur, ggml_mul(c, forget, cur)), ggml_mul(c, gain, msg));
    };
    std::map<int, ggml_tensor*> zero_sinks;                                    // one zero score per head (the sink's value)
    auto sinks0 = [&](int nh) {
        auto it = zero_sinks.find(nh);
        if (it != zero_sinks.end()) return it->second;
        ggml_tensor* t = ggml_new_tensor_1d(c, GGML_TYPE_F32, nh);
        ggml_set_input(t);
        g.in_f32.push_back({t, std::vector<float>(nh, 0.0f)});
        return zero_sinks[nh] = t;
    };
    // One layer (physical li) in the pass whose cache is S; msgs: [E, 4, n_tok] from the previous pass, or null.
    std::vector<ggml_tensor*> blocks;
    auto layer = [&](int li, Layer& S, ggml_tensor* msgs) {
        const Layer& L = layers_[li];
        const bool swa = L.swa;
        const int nh = hp.nh_at(li), kvh = hp.kvh_at(li), hd = hp.hd_at(li), kvd = hd * kvh, D = hp.ink_rel_dim;
        const int ext = swa ? hp.n_swa : hp.ink_rel_extent;
        // Short causal convolutions, conversation by conversation, each with its last K - 1 inputs kept in the
        // state at channel offset off ([K - 1, channels], time first): out = (x + conv(x) [+ per-token taps]) / sqrt(...)
        std::vector<std::pair<int64_t, ggml_tensor*>> conv_in;               // (one conversation: its inputs, for undo)
        // (raw: without the last division, for what is normed next: see v)
        auto conv = [&](ggml_tensor* xin, ggml_tensor* w, ggml_tensor* dyn, int64_t off, bool raw = false) -> ggml_tensor* {
            const int64_t C = xin->ne[0];
            ggml_tensor* out = nullptr;
            for (int gi = 0, t0 = 0; gi < (int)grp.size(); t0 += grp[gi].n, ++gi) {
                const int n = grp[gi].n;
                ggml_tensor* st = S.ink_states[grp[gi].seq];
                ggml_tensor* sv = ggml_view_3d(c, st, K - 1, C, 1, st->nb[1], st->nb[1] * C, (size_t)off * st->nb[1]);
                ggml_tensor* xs = one ? xin : ggml_cont(c, ggml_view_2d(c, xin, C, n, xin->nb[1], (size_t)t0 * xin->nb[1]));
                ggml_tensor* cin = ggml_concat(c, sv, ggml_transpose(c, ggml_reshape_3d(c, xs, C, n, 1)), 0);   // [K-1+n, C, 1]
                ggml_build_forward_expand(g.gf, ggml_cpy(c, ggml_view_3d(c, cin, K - 1, C, 1, cin->nb[1], cin->nb[2],
                                                                         (size_t)n * ggml_element_size(cin)), sv));
                if (one) conv_in.push_back({off, cin});
                ggml_tensor* co = ggml_reshape_2d(c, ggml_ssm_conv(c, cin, w), C, n);                  // [C, n]
                if (dyn) {                                                    // per-token taps, one per key/value head
                    const int64_t nhd = dyn->ne[0] / K;
                    ggml_tensor* dg = one ? dyn : ggml_cont(c, ggml_view_2d(c, dyn, dyn->ne[0], n, dyn->nb[1], (size_t)t0 * dyn->nb[1]));
                    dg = ggml_reshape_3d(c, dg, K, nhd, n);
                    for (int lag = 0; lag < K; ++lag) {
                        ggml_tensor* tap = ggml_cont(c, ggml_view_3d(c, dg, 1, nhd, n, dg->nb[1], dg->nb[2], (size_t)lag * dg->nb[0]));
                        ggml_tensor* win = ggml_view_2d(c, cin, n, C, cin->nb[1], (size_t)(K - 1 - lag) * ggml_element_size(cin));
                        win = ggml_reshape_3d(c, ggml_cont(c, ggml_transpose(c, win)), C / nhd, nhd, n);
                        co = ggml_add(c, co, ggml_reshape_2d(c, ggml_mul(c, win, tap), C, n));
                    }
                }
                ggml_tensor* r = ink_fold_id_.count(w) ? co : ggml_add(c, xs, co);   // (folded in at load: see there)
                if (!raw && !ink_fold_sc_.count(w)) r = ggml_scale(c, r, 1.0f / std::sqrt((float)((dyn ? 2 : 1) * K + 1)));
                out = out ? ggml_concat(c, out, r, 1) : r;
            }
            return out;
        };
        ggml_tensor* inp = x;
        // ---- attention ----
        ggml_tensor* in[3] = {x, x, x};                                       // the query's, key's and value's inputs
        ggml_tensor* m3 = nullptr;                                            // (full attention: the three side by side [E, 3, n_tok])
        if (L.ink_ares) {
            ggml_tensor* m = mix(blocks, x, L.ink_ares, swa ? 1 : 3);
            if (!swa) m3 = m;
            for (int j = 0; j < 3; ++j) in[j] = pick(m, swa ? 0 : j);
        }
        // the three inputs normed and side by side [E, 3] (one token), or [E, 3, n_tok]: in[j] are then views of it
        auto views_of = [&](ggml_tensor* st) { for (int j = 0; j < 3; ++j) in[j] = pick(ggml_reshape_3d(c, st, E, 3, n_tok), j); };
        ggml_tensor* norm3 = L.ink_qkvn ? ggml_reshape_3d(c, L.ink_qkvn, E, 3, 1) : nullptr;   // (full attention, packed)
        if (msgs && lean && n_tok == 1 && L.ink_down4 && L.ink_gf4 && (swa || norm3)) {
            // One token: the q, k and v gates as one, each with its own slice of the packs (a product of 3 at once),
            // and their outputs normed together
            ggml_tensor* msg3 = ggml_view_3d(c, msgs, E, 1, 3, msgs->nb[1], msgs->nb[1], 0);                 // [E, 1, 3]
            ggml_tensor* cur3 = m3 ? ggml_reshape_3d(c, m3, E, 1, 3) : ggml_repeat(c, ggml_reshape_3d(c, in[0], E, 1, 1), msg3);
            ggml_tensor* pair = ggml_rms_norm(c, ggml_concat(c, cur3, msg3, 1), hp.rms_eps);                   // [E, 2, 3]
            ggml_tensor* lo = ggml_mul_mat(c, ggml_view_3d(c, L.ink_down4, L.ink_down4->ne[0], L.ink_down4->ne[1], 3,
                                                           L.ink_down4->nb[1], L.ink_down4->nb[2], 0),
                                           ggml_reshape_3d(c, pair, 2 * E, 1, 3));                              // [rank, 1, 3]
            ggml_tensor* gf = ggml_tanh(c, ggml_mul_mat(c, ggml_view_3d(c, L.ink_gf4, L.ink_gf4->ne[0], L.ink_gf4->ne[1], 3,
                                                                        L.ink_gf4->nb[1], L.ink_gf4->nb[2], 0), lo));   // [2E, 1, 3]
            ggml_tensor* gain = ggml_view_3d(c, gf, E, 1, 3, gf->nb[1], gf->nb[2], 0);
            ggml_tensor* forget = ggml_view_3d(c, gf, E, 1, 3, gf->nb[1], gf->nb[2], (size_t)E * ggml_element_size(gf));
            ggml_tensor* g3 = ggml_add(c, ggml_sub(c, cur3, ggml_mul(c, forget, cur3)), ggml_mul(c, gain, msg3));
            ggml_tensor* st = ggml_rms_norm(c, ggml_reshape_3d(c, g3, E, 3, 1), hp.rms_eps);
            views_of(ggml_mul(c, st, swa ? L.attn_norm : norm3));
        } else if (lean && !msgs && m3 && norm3) {                            // the three normed at once
            views_of(ggml_mul(c, ggml_rms_norm(c, m3, hp.rms_eps), norm3));
        } else {
        if (msgs) for (int j = 0; j < 3; ++j) in[j] = gate(L, j, in[j], pick(msgs, j));
        if (swa && msgs) for (int j = 0; j < 3; ++j) in[j] = ggml_mul(c, ggml_rms_norm(c, in[j], hp.rms_eps), L.attn_norm);
        else if (swa) { in[0] = ggml_mul(c, ggml_rms_norm(c, in[0], hp.rms_eps), L.attn_norm); in[1] = in[2] = in[0]; }
        else {
            in[0] = ggml_mul(c, ggml_rms_norm(c, in[0], hp.rms_eps), L.ink_qn);
            in[1] = ggml_mul(c, ggml_rms_norm(c, in[1], hp.rms_eps), L.ink_kn);
            in[2] = ggml_mul(c, ggml_rms_norm(c, in[2], hp.rms_eps), L.ink_vn);
        }
        }
        // The products that read the query's input, as one where packed (and with the key's and value's when those
        // read the same input: sliding-window layers outside the loop's later passes); each part a view of it
        ggml_tensor *qp = nullptr, *rp = nullptr, *gp = nullptr, *kp = nullptr, *vp = nullptr;
        if (L.ink_qx) {
            const bool kv_too = swa && in[1] == in[0] && in[2] == in[0];
            const int64_t nq = (int64_t)hd * nh, nr = (int64_t)D * nh;
            ggml_tensor* W = kv_too ? L.ink_qx : ggml_view_2d(c, L.ink_qx, L.ink_qx->ne[0], 2 * nq + nr, L.ink_qx->nb[1], 0);
            ggml_tensor* y = ggml_mul_mat(c, W, in[0]);
            auto part = [&](int64_t at, int64_t len) {
                ggml_tensor* v = ggml_view_2d(c, y, len, n_tok, y->nb[1], (size_t)at * ggml_element_size(y));
                return n_tok == 1 ? v : ggml_cont(c, v);
            };
            qp = part(0, nq); rp = part(nq, nr); gp = part(nq + nr, nq);
            if (kv_too) { kp = part(2 * nq + nr, kvd); vp = part(2 * nq + nr + kvd, kvd); }
        }
        // (lean: the query's clip without its last scale, folded into the scores' scale below)
        ggml_tensor* q = clip(ggml_reshape_3d(c, qp ? qp : ggml_mul_mat(c, L.wq, in[0]), hd, nh, n_tok), L.ink_qclip, hp.ink_qk_clip, true);
        const float q_fold = lean ? hp.ink_qk_clip : 1.0f;
        ggml_tensor* k = conv(kp ? kp : ggml_mul_mat(c, L.wk, in[1]), L.ink_kconv, swa ? nullptr : ggml_mul_mat(c, L.ink_kconvp, in[1]), 0);
        // (lean: the values are normed next, and y / s normed with eps is y normed with eps s^2: no division)
        ggml_tensor* v = conv(vp ? vp : ggml_mul_mat(c, L.wv, in[2]), L.ink_vconv, swa ? nullptr : ggml_mul_mat(c, L.ink_vconvp, in[2]), kvd, lean);
        k = clip(ggml_reshape_3d(c, k, hd, kvh, n_tok), nullptr, hp.ink_qk_clip);
        v = ggml_rms_norm(c, ggml_reshape_3d(c, v, hd, kvh, n_tok), lean ? hp.rms_eps * (float)((swa ? 1 : 2) * K + 1) : hp.rms_eps);
        ggml_tensor* r = clip(ggml_reshape_3d(c, rp ? rp : ggml_mul_mat(c, L.ink_rel, in[0]), D, nh, n_tok), L.ink_relclip, hp.ink_rel_clip);
        if (!swa) { q = ggml_mul(c, q, g.ink_tau); r = ggml_mul(c, r, g.ink_tau); }
        // The bias by distance, less the token's sink score (so a zero sink after the softmax stands for it):
        // [ext + 1 rows (the last: beyond the table, zero), nh, n_tok], then each cell's row
        ggml_tensor* sink = ggml_mul_mat(c, L.ink_sink, in[0]);                                    // [nh, n_tok]
        ggml_tensor* tab = ggml_mul_mat(c, ggml_pad(c, L.ink_relb, 0, 1, 0, 0), r);                 // [ext+1, nh, n_tok]
        tab = ggml_sub(c, tab, ggml_reshape_3d(c, sink, 1, nh, n_tok));
        tab = ggml_cont(c, ggml_permute(c, tab, 1, 0, 2, 3));                                        // [nh, ext+1, n_tok]
        ggml_tensor* idx = swa ? g.ink_rel_swa : g.ink_rel;
        ggml_tensor* bias = ggml_get_rows(c, tab, idx);                                              // [nh, n_at, n_tok]
        bias = ggml_cont(c, ggml_permute(c, bias, 2, 0, 1, 3));                                      // [n_at, n_tok, nh]
        (void)ext;
        // keys and values into this pass's cache, then attention over it
        ggml_tensor* krows = ggml_reshape_2d(c, S.k_cache, kvd, S.k_cache->ne[2]);
        ggml_tensor* vrows = ggml_reshape_2d(c, S.v_cache, kvd, S.v_cache->ne[2]);
        ggml_tensor* where = ringed(S) ? g.cells_swa : g.cells;
        ggml_build_forward_expand(g.gf, ggml_set_rows(c, krows, ggml_reshape_2d(c, k, kvd, n_tok), where));
        ggml_build_forward_expand(g.gf, ggml_set_rows(c, vrows, ggml_reshape_2d(c, v, kvd, n_tok), where));
        const int n_at = (int)idx->ne[0];
        ggml_tensor* kall = ggml_view_3d(c, S.k_cache, hd, kvh, n_at, S.k_cache->nb[1], S.k_cache->nb[2], 0);
        ggml_tensor* vall = ggml_view_3d(c, S.v_cache, hd, kvh, n_at, S.v_cache->nb[1], S.v_cache->nb[2], 0);
        ggml_tensor* o = nullptr;
        // Writing (a token or two, 0.9.7): flash attention, the bias by distance and the mask as one mask per head
        // (ggml's vector kernel reads one since tierlm's change 7, docs/GGML_CHANGES.md), the cache read as it is.
        // Worked out in the open, the scores, their softmax and the values turned back into numbers and transposed
        // were all as long as the conversation, 48 times a word: Inkling 2 Mini, all in VRAM on an RTX 5090, wrote
        // at 84 tok/s after a short question and 49 after a 2,800-token prompt.
        if (ink_fa() && n_tok <= 2 && hd % 64 == 0 && hd <= 256 && n_at % 256 == 0) {
            ggml_tensor* m = ggml_add(c, bias, ggml_cast(c, swa ? g.mask_swa : g.mask, GGML_TYPE_F32));   // [n_at, n_tok, nh]
            m = ggml_cast(c, m, GGML_TYPE_F16);
            ggml_tensor* fo = ggml_flash_attn_ext(c, ggml_permute(c, q, 0, 2, 1, 3), ggml_permute(c, kall, 0, 2, 1, 3),
                                                  ggml_permute(c, vall, 0, 2, 1, 3), m, q_fold / std::sqrt((float)hd), 0.0f, 0.0f);
            ggml_flash_attn_ext_add_sinks(fo, sinks0(nh));
            ggml_flash_attn_ext_set_prec(fo, GGML_PREC_F32);
            o = ggml_reshape_2d(c, fo, (int64_t)hd * nh, n_tok);                                     // [hd nh, n_tok]
        } else {
        ggml_tensor* kq = ggml_mul_mat(c, ggml_permute(c, kall, 0, 2, 1, 3), ggml_permute(c, q, 0, 2, 1, 3));   // [n_at, n_tok, nh]
        ggml_mul_mat_set_prec(kq, GGML_PREC_F32);
        kq = ggml_add(c, ggml_scale(c, kq, q_fold / std::sqrt((float)hd)), bias);
        kq = ggml_soft_max_ext(c, kq, swa ? g.mask_swa : g.mask, 1.0f, 0.0f);
        ggml_soft_max_add_sinks(kq, sinks0(nh));
        // A quantized cache (8-bit and below, since 0.9.5): the keys are read as they are (a product takes them), the
        // values turned back into numbers first, as the transposed copy below can't be made of blocks. Until 0.9.5
        // Inkling 2 took a 16-bit cache whatever was asked: 1.1 GB at 32K, which on an 8 GB card was four layers'
        // attention left in RAM.
        if (tmem::type_packed(vall->type)) vall = ggml_cast(c, vall, GGML_TYPE_F32);
        o = ggml_mul_mat(c, ggml_cont(c, ggml_permute(c, vall, 1, 2, 0, 3)), kq);                    // [hd, n_tok, nh]
        o = ggml_reshape_2d(c, ggml_cont(c, ggml_permute(c, o, 0, 2, 1, 3)), (int64_t)hd * nh, n_tok);
        }
        o = ggml_mul(c, o, ggml_sigmoid(c, gp ? gp : ggml_mul_mat(c, L.ink_gate, in[0])));
        o = conv(ggml_mul_mat(c, L.wo, o), L.ink_aconv, nullptr, 2 * kvd);
        // ---- the residual: a block's first layer starts a new one (its input joins the blocks) ----
        ggml_tensor* res;
        if (li % hp.ink_res_block == 0) { blocks.push_back(inp); res = o; }
        else res = ggml_add(c, inp, o);
        // ---- experts ----
        ggml_tensor* f = pick(mix(blocks, res, L.ink_fres, 1), 0);
        if (msgs) f = gate(L, 3, f, pick(msgs, 3));
        f = ffn_block(c, g, L, ggml_mul(c, ggml_rms_norm(c, f, hp.rms_eps), L.ffn_norm), n_tok, want_routing);
        f = conv(f, L.ink_fconv, nullptr, 2 * kvd + E);
        x = ggml_add(c, res, f);
        if (one && snapshots > 1) {
            // For dropping the last d tokens: the state as it was d tokens back (each convolution's inputs before them)
            auto& rb = g.ink_rollback[S.ink_states[0]];
            const int n = n_tok;
            rb.assign(std::min(snapshots, n), nullptr);
            std::sort(conv_in.begin(), conv_in.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
            for (int d = 1; d < (int)rb.size(); ++d) {
                ggml_tensor* st = nullptr;
                for (auto& [off, cin] : conv_in) {
                    ggml_tensor* part = ggml_view_3d(c, cin, K - 1, cin->ne[1], 1, cin->nb[1], cin->nb[2], (size_t)(n - d) * ggml_element_size(cin));
                    st = st ? ggml_concat(c, st, part, 1) : ggml_cont(c, part);
                }
                rb[d] = ggml_cont(c, ggml_reshape_2d(c, st, K - 1, st->ne[1]));
                ggml_set_output(rb[d]);
                ggml_build_forward_expand(g.gf, rb[d]);
            }
        }
        tag(li);
    };
    const bool loop = hp.loop_passes > 1;
    const int lo = loop ? hp.loop_lo : hp.n_layer, hi = loop ? hp.loop_hi : hp.n_layer;
    const int passes = loop_draft_ > 0 ? loop_draft_ : hp.loop_passes;   // (guessing ahead: fewer, see set_loop_draft)
    // A loop layer's four message queries [H, 4]: for its q, k, v and experts' input. The earlier layout keeps all the
    // layers' in two tensors of the whole model, [H, 2 per loop layer] each: the first holds layer i's q and experts'
    // queries (columns 2i and 2i + 1), the second its k and v queries.
    std::vector<ggml_tensor*> msgq_made((size_t)std::max(0, hi - lo), nullptr);
    auto msgq = [&](int li) -> ggml_tensor* {
        if (layers_[li].ink_msgq) return layers_[li].ink_msgq;
        ggml_tensor*& q = msgq_made[(size_t)(li - lo)];
        if (!q) {
            const int i = li - lo;
            auto cols = [&](ggml_tensor* t, int at, int n) { return ggml_view_2d(c, t, t->ne[0], n, t->nb[1], (size_t)at * t->nb[1]); };
            q = ggml_concat(c, ggml_concat(c, cols(ink_res_q_, 2 * i, 1), cols(ink_kv_q_, 2 * i, 2), 1), cols(ink_res_q_, 2 * i + 1, 1), 1);
        }
        return q;
    };
    for (int li = 0; li < lo; ++li) layer(li, layers_[li], nullptr);
    if (loop) {
        ggml_tensor* pre = x;
        const std::vector<ggml_tensor*> pre_blocks = blocks;
        for (int p = 0; p < passes; ++p) {
            std::vector<ggml_tensor*> bank;                                   // the previous pass: its later blocks...
            ggml_tensor* bank_out = nullptr;                                  // ...and its output
            if (p > 0) {
                bank.assign(blocks.begin() + (std::ptrdiff_t)pre_blocks.size() + 1, blocks.end());
                bank_out = x;
                x = pre;
                blocks = pre_blocks;
            }
            for (int li = lo; li < hi; ++li)
                layer(li, loop_slot(li, p), p > 0 ? mix(bank, bank_out, msgq(li), 4) : nullptr);
        }
    }
    for (int li = hi; li < hp.n_layer; ++li) layer(li, layers_[li], nullptr);
    (void)n_kv;
    return pick(mix(blocks, x, ink_out_res_, 1), 0);
}

} // namespace tierlm
