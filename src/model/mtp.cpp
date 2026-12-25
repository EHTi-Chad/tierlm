// src/model/mtp.cpp: part of tierlm::Model, cut from src/model.cpp (S0, rebuild/contracts/SPLIT_PLAN.md).
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif
#include "bf16_q8.h"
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

// The MTP draft block (multi-token prediction, as trained with Qwen3.5 / 3.6 / 3.8 and Qwen3-Next). At position p
// it reads the token at p and the model's final hidden state at p - 1, and predicts the token at p + 1:
//   x = eh_proj([rms(embed(token)) * enorm ; rms(h) * hnorm]), then one full-attention layer with its own KV
//   cache, then the shared final norm and output head.
// Its own final hidden state can stand in for the model's, to draft several tokens ahead.
// The draft block's best token and its probability, worked out where the logits are (the GPU): a guess then copies
// 8 bytes back instead of the whole row (1 MB for a 248K-word vocabulary), and the CPU doesn't scan it. The
// probability is the softmax's at the best token, as Speculator::step worked it out from the row.
static bool mtp_gpu_pick() { static const bool on = !(std::getenv("TIERLM_MTP_GPU_PICK") && !std::strcmp(std::getenv("TIERLM_MTP_GPU_PICK"), "0")); return on; }
void Model::mtp_pick_nodes(ggml_context* c, Graph& g) {
    if (!mtp_gpu_pick()) return;
    const int64_t V = g.logits->ne[0];
    g.top = ggml_argmax(c, g.logits);                                                // [1] I32
    ggml_tensor* sm = ggml_soft_max(c, g.logits);                                     // [V, 1]
    g.top_p = ggml_get_rows(c, ggml_reshape_2d(c, sm, 1, V), g.top);                  // [1, 1]
    ggml_set_output(g.top); ggml_set_output(g.top_p);
    ggml_build_forward_expand(g.gf, g.top); ggml_build_forward_expand(g.gf, g.top_p);
}

Model::Graph Model::build_mtp(int n_tok, int n_past, std::vector<uint8_t>* mem, bool images) {
    const Hparams& hp = hp_;
    const Layer& L = *mtp_;
    const int n_kv = kv_span(n_past + n_tok);
    Graph g;
    std::vector<uint8_t>& gm = mem ? *mem : graph_mem(2, n_tok);
    ggml_init_params ip{ gm.size(), gm.data(), /*no_alloc=*/true };
    ggml_context* c = g.ctx = ggml_init(ip);
    g.gf = ggml_new_graph_custom(c, kGraphSize, false);
    g.n_tok = n_tok;
    g.inp = ggml_new_tensor_1d(c, GGML_TYPE_I32, n_tok);  ggml_set_input(g.inp);
    // Rotary positions apart from the cache's places: after an image the conversation's positions run ahead of its
    // places (see step), and an image's own words have 3-part positions and their own embeddings (`images`: a
    // prompt step with image words in it).
    g.mrope = images && hp.mrope;
    g.pos = ggml_new_tensor_1d(c, GGML_TYPE_I32, g.mrope ? 4 * n_tok : n_tok);  ggml_set_input(g.pos);
    g.cells = ggml_new_tensor_1d(c, GGML_TYPE_I32, n_tok);  ggml_set_input(g.cells);
    if (images) {
        g.img = ggml_new_tensor_2d(c, GGML_TYPE_F32, hp.n_embd, n_tok);  ggml_set_input(g.img);
        g.keep = ggml_new_tensor_2d(c, GGML_TYPE_F32, 1, n_tok);         ggml_set_input(g.keep);
    }
    g.h_in = ggml_new_tensor_2d(c, GGML_TYPE_F32, hp.hidden_width(), n_tok);  ggml_set_input(g.h_in);
    if (flash_attn_ || hp.nemochonk) { g.mask = ggml_new_tensor_2d(c, GGML_TYPE_F16, n_kv, n_tok); ggml_set_input(g.mask); }
    auto embed = [&] {                                            // the tokens' embeddings, images' words in their places
        ggml_tensor* e = ggml_get_rows(c, L.mtp_embd ? L.mtp_embd : tok_embd_, g.inp);
        return g.img ? ggml_add(c, ggml_mul(c, e, g.keep), g.img) : e;
    };
    if (hp.hc) {
        // Flash-Next: the model's hc copies (before its last mixer) are normed one by one; each copy, beside the
        // normed embedding, goes through eh_proj, which gives the block's own hc copies. Then one full-attention
        // block with its stream mixers, as in the model, and the block's own last mixer before the output head.
        // Its copies stand in for the model's, to draft further ahead.
        const int HC = hp.hc, E = hp.n_embd;
        auto gnorm = [&](ggml_tensor* t, ggml_tensor* w) {                  // RMS norm over each copy, times w
            return hc_norm(c, g.gf, t, w, E, HC, n_tok, hp.rms_eps);
        };
        auto mix = [&](ggml_tensor* X, ggml_tensor* nw, ggml_tensor* down, ggml_tensor* up, ggml_tensor* injw, ggml_tensor** inj,
                       ggml_tensor* di = nullptr) {
            return hc_read(c, gnorm(X, nw), down, up, injw, inj, di, HC, E, n_tok, strided_views_ok(), g.gf, hc_pre_);
        };
        auto add = [&](ggml_tensor* X, ggml_tensor* y, ggml_tensor* inj) { return hc_inject(c, X, y, inj, HC, E, n_tok); };
        ggml_tensor* e = ggml_mul(c, ggml_rms_norm(c, embed(), hp.rms_eps), L.enorm);              // [E, n_tok]
        ggml_tensor* e3 = ggml_repeat_4d(c, ggml_reshape_3d(c, e, E, 1, n_tok), E, HC, n_tok, 1);   // [E, HC, n_tok]
        ggml_tensor* hn = ggml_reshape_3d(c, gnorm(g.h_in, L.hnorm), E, HC, n_tok);
        ggml_tensor* x = ggml_mul_mat(c, L.eh_proj, ggml_concat(c, e3, hn, 0));                      // [E, HC, n_tok]
        x = ggml_reshape_2d(c, x, (int64_t)E * HC, n_tok);
        ggml_tensor* inj = nullptr;
        ggml_tensor* h = mix(x, L.hc_a_norm, L.hc_a_down, L.hc_a_up, L.hc_a_inj, &inj, L.hc_a_di);
        x = add(x, attn_block(c, g, L, h, n_tok, n_past), inj);
        h = mix(x, L.hc_f_norm, L.hc_f_down, L.hc_f_up, L.hc_f_inj, &inj, L.hc_f_di);
        x = add(x, ffn_block(c, g, L, h, n_tok, false), inj);
        g.hidden = ggml_cont(c, x); ggml_set_output(g.hidden); ggml_build_forward_expand(g.gf, g.hidden);   // [HC * E, n_tok]
        ggml_tensor* o = whole(c, mix(x, L.hc_head_norm, L.hc_head_down, L.hc_head_up, nullptr, nullptr));   // [E, n_tok]
        ggml_tensor* last = ggml_view_2d(c, o, E, 1, o->nb[1], (size_t)(n_tok - 1) * o->nb[1]);
        g.logits = ggml_mul_mat(c, L.head ? L.head : output_, last);
        ggml_set_output(g.logits);
        ggml_build_forward_expand(g.gf, g.logits);
        mtp_pick_nodes(c, g);
        return g;
    }

    ggml_tensor* e = ggml_mul(c, ggml_rms_norm(c, embed(), hp.rms_eps), L.enorm);
    ggml_tensor* hn = ggml_mul(c, ggml_rms_norm(c, g.h_in, hp.rms_eps), L.hnorm);
    ggml_tensor* x = ggml_mul_mat(c, L.eh_proj, ggml_concat(c, e, hn, 0));  // [n_embd, n_tok]
    ggml_tensor* h = ggml_mul(c, ggml_rms_norm(c, x, hp.rms_eps), L.attn_norm);
    if (hp.nemochonk) {
        // NemoChonk's MTP block: one stream; its sparse MQA, then its experts on the block's input (the shortcut,
        // normed its own way) with the shared expert on the stream after the attention
        ggml_tensor* sh = L.nc_short_norm ? ggml_mul(c, ggml_rms_norm(c, x, hp.rms_eps), L.nc_short_norm) : nullptr;
        x = ggml_add(c, x, attn_nc(c, g, L, h, n_tok, n_past));
        h = ggml_mul(c, ggml_rms_norm(c, x, hp.rms_eps), L.ffn_norm);
        x = ggml_add(c, x, sh ? ffn_block(c, g, L, sh, n_tok, false, nullptr, h) : ffn_block(c, g, L, h, n_tok, false));
    } else {
    x = ggml_add(c, x, attn_block(c, g, L, h, n_tok, n_past));
    h = ggml_mul(c, ggml_rms_norm(c, x, hp.rms_eps), L.ffn_norm);
    x = ggml_add(c, x, ffn_block(c, g, L, h, n_tok, false));
    }
    x = ggml_mul(c, ggml_rms_norm(c, x, hp.rms_eps), L.head_norm ? L.head_norm : out_norm_);
    g.hidden = x; ggml_set_output(x);
    ggml_tensor* last = ggml_view_2d(c, x, hp.n_embd, 1, x->nb[1], (size_t)(n_tok - 1) * x->nb[1]);
    g.logits = ggml_mul_mat(c, L.head ? L.head : output_, last);
    ggml_set_output(g.logits);
    ggml_build_forward_expand(g.gf, g.logits);
    mtp_pick_nodes(c, g);
    return g;
}

std::vector<float> Model::mtp_eval(const int32_t* ids, const float* h, int n_tok, int pos0, int n_threads, std::vector<float>* h_out,
                                   MtpOut want, MtpPick* pick) {
    using pclk = std::chrono::steady_clock;
    const auto p0 = pclk::now();
    if (!mtp_) throw std::runtime_error("this model has no MTP draft block loaded");
    {                                                             // (TIERLM_ENGINE=2: the block on the engine, model_engine.cpp)
        std::vector<float> elg;
        if (engine_mtp(ids, h, n_tok, pos0, h_out, (int)want, pick, elg)) return elg;
    }
    std::lock_guard<std::recursive_mutex> dev_lock(device_mutex());   // another loaded model waits for this step
    if (pos0 + n_tok > max_ctx_) throw std::runtime_error("MTP: past the end of the context");
    release_pending();
    if (!sched_) sched_make();                                   // (loaded without one: see own_load_)
    const Hparams& hp = hp_;
    // One token (each guess, and catching up after a check that kept none): the kept plan, run again (see Plan).
    // A few tokens (catching up after a check): a second plan, so the main scheduler keeps the check's graph placed.
    bool any_image = false;                                       // (image words: a prompt step, built for them)
    for (int i = 0; i < n_tok; ++i) any_image = any_image || is_image_id(ids[i]);
    if (!any_image && mtpk_.sched && n_tok > mtpk_w_ && n_tok <= 9) {   // a few tokens, as many at a time as the plan takes
        std::vector<float> lg, part;
        if (h_out) h_out->clear();
        for (int off = 0; off < n_tok; off += mtpk_w_) {
            const int k = std::min(mtpk_w_, n_tok - off);
            lg = mtp_eval(ids + off, h + (size_t)off * hp.hidden_width(), k, pos0 + off, n_threads, h_out ? &part : nullptr,
                          off + k >= n_tok ? want : MtpOut::Nothing, pick);
            if (h_out) h_out->insert(h_out->end(), part.begin(), part.end());
        }
        return lg;
    }
    Plan* const P = any_image ? nullptr : n_tok == 1 && mtp1_.sched ? &mtp1_ : n_tok > 1 && n_tok <= mtpk_w_ && mtpk_.sched ? &mtpk_ : nullptr;
    const bool plan = P != nullptr;
    ReuseKey key{kv_span(pos0 + n_tok)};
    key.n_tok = n_tok;
    ggml_backend_sched* sc = plan ? P->sched : sched_;
    const bool rebuilt = plan && !(P->g.ctx && P->key == key);
    if (plan && !(P->g.ctx && P->key == key)) {
        drop_plan(*P);
        P->g = build_mtp(n_tok, pos0, &P->mem);
        P->g.kept = true;
        P->key = key;
        ggml_backend_sched_reset(sc);
        if (!ggml_backend_sched_alloc_graph(sc, P->g.gf)) { drop_plan(*P); throw std::runtime_error("failed to allocate compute memory"); }
    }
    Graph built;
    if (!plan) {
        built = build_mtp(n_tok, pos0, nullptr, any_image);
        drop_reuse();
        ggml_backend_sched_reset(sched_);
        if (!ggml_backend_sched_alloc_graph(sched_, built.gf)) { ggml_free(built.ctx); throw std::runtime_error("failed to allocate compute memory"); }
    }
    Graph& g = plan ? P->g : built;
    // Each place's rotary position: the conversation's own (they run ahead of the places after an image, whose
    // words have 3-part positions); for the guesses, which the model hasn't read yet, the positions that follow.
    {
        static const std::vector<std::array<int, 3>> none;
        const auto& sr = seq_rope_.empty() ? none : seq_rope_[0];
        const int have = (int)sr.size(), next = seq_next_.empty() ? have : seq_next_[0];
        std::vector<int32_t> cells(n_tok), pos(g.mrope ? 4 * (size_t)n_tok : n_tok, 0);
        for (int i = 0; i < n_tok; ++i) {
            const int at = pos0 + i;
            cells[i] = at;
            if (at >= have && is_image_id(ids[i])) { if (!plan) ggml_free(g.ctx); throw std::runtime_error("MTP: an image's words the model hasn't read"); }
            const std::array<int, 3> r = at < have ? sr[at] : std::array<int, 3>{next + at - have, next + at - have, next + at - have};
            pos[i] = r[0];
            if (g.mrope) { pos[n_tok + i] = r[1]; pos[2 * n_tok + i] = r[2]; }
        }
        // (an input no step reads has no memory: NemoChonk's draft block uses no positions)
        if (g.cells->buffer) ggml_backend_tensor_set(g.cells, cells.data(), 0, sizeof(int32_t) * n_tok);
        if (g.pos->buffer) ggml_backend_tensor_set(g.pos, pos.data(), 0, sizeof(int32_t) * pos.size());
    }
    if (g.img) {                                                  // images: their words replace the embeddings
        std::vector<int32_t> tid(ids, ids + n_tok);
        std::vector<float> keep(n_tok, 1.0f), words((size_t)hp.n_embd * n_tok, 0.0f);
        for (int t = 0; t < n_tok; ++t) {
            if (!is_image_id(ids[t])) continue;
            const ImageRec* im = image_of(ids[t]);
            if (!im) { ggml_free(g.ctx); throw std::runtime_error("an image this conversation refers to is no longer known; send it again"); }
            std::copy_n(im->words.data() + (size_t)(ids[t] - im->first) * hp.n_embd, hp.n_embd, words.data() + (size_t)t * hp.n_embd);
            tid[t] = 0; keep[t] = 0.0f;
        }
        ggml_backend_tensor_set(g.inp, tid.data(), 0, sizeof(int32_t) * n_tok);
        ggml_backend_tensor_set(g.keep, keep.data(), 0, sizeof(float) * n_tok);
        ggml_backend_tensor_set(g.img, words.data(), 0, sizeof(float) * words.size());
    } else ggml_backend_tensor_set(g.inp, ids, 0, sizeof(int32_t) * n_tok);
    ggml_backend_tensor_set(g.h_in, h, 0, sizeof(float) * (size_t)hp.hidden_width() * n_tok);
    kv_ensure(kv_span(pos0 + n_tok));                              // (0.9.13: the draft block's cache grows too, see kv_grow_)
    if (g.mask) {
        const int n_kv = kv_span(pos0 + n_tok);                    // padded columns are future: -inf
        const ggml_fp16_t zero = half_of(0.0f), ninf = half_of(-INFINITY);
        std::vector<ggml_fp16_t> mask((size_t)n_kv * n_tok);
        for (int t = 0; t < n_tok; ++t) {                         // (row t: columns up to pos0 + t seen, the rest not)
            ggml_fp16_t* row = mask.data() + (size_t)t * n_kv;
            const int seen = std::min(n_kv, std::max(0, pos0 + t + 1));
            std::fill(row, row + seen, zero);
            std::fill(row + seen, row + n_kv, ninf);
        }
        ggml_backend_tensor_set(g.mask, mask.data(), 0, sizeof(ggml_fp16_t) * mask.size());
    }
    set_n_threads(cpu_, n_threads);
    const auto p1 = pclk::now();
    if (ggml_backend_sched_graph_compute(sc, g.gf) != GGML_STATUS_SUCCESS) {
        if (plan) drop_plan(*P); else ggml_free(g.ctx);
        throw std::runtime_error("graph compute failed");
    }
    if (std::getenv("TIERLM_PROFILE")) ggml_backend_sched_synchronize(sc);   // (so compute and read-out are timed apart)
    const auto p2 = pclk::now();
    std::vector<float> out;
    if (want == MtpOut::Pick && pick && g.top && g.top_p) {       // the best token and its probability: 8 bytes
        ggml_backend_tensor_get(g.top, &pick->tok, 0, sizeof(int32_t));
        ggml_backend_tensor_get(g.top_p, &pick->p, 0, sizeof(float));
    } else if (want != MtpOut::Nothing) {
        read_out(g.logits, out, hp.n_vocab);
        if (want == MtpOut::Pick && pick) {                       // (TIERLM_MTP_GPU_PICK=0: worked out here)
            const float* lg = out.data();
            int32_t d = 0;
            for (int i = 1; i < hp.n_vocab; ++i) if (lg[i] > lg[d]) d = i;
            double sum = 0.0;                                     // (tokens e^-20 below the best add nothing that matters)
            for (int i = 0; i < hp.n_vocab; ++i) if (lg[i] > lg[d] - 20.0f) sum += std::exp((double)(lg[i] - lg[d]));
            pick->tok = d; pick->p = (float)(1.0 / sum);
            out.clear();
        }
    }
    if (h_out) {
        h_out->resize((size_t)hp.hidden_width() * n_tok);
        ggml_backend_tensor_get(g.hidden, h_out->data(), 0, sizeof(float) * h_out->size());
    }
    if (std::getenv("TIERLM_PROFILE") && n_tok == 1) {           // every 64 one-token steps: where their time went
        auto& q = prof_mtp_;
        const auto p3 = pclk::now();
        auto msd = [](pclk::time_point a, pclk::time_point b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
        q.calls++; q.rebuilt += rebuilt; q.inputs += msd(p0, p1); q.compute += msd(p1, p2); q.out += msd(p2, p3);
        q.splits += ggml_backend_sched_get_n_splits(sc);
        if (q.calls >= 64) {
            const double n = q.calls;
            std::fprintf(stderr, "profile: draft block, %d one-token steps (%s): %.2f ms each = inputs %.2f + compute %.2f + read out %.2f; "
                         "%.1f splits; graph laid out again %d times\n", q.calls, want == MtpOut::Logits ? "whole row" : want == MtpOut::Pick ? (g.top ? "best token from the GPU" : "best token here") : "nothing back",
                         (q.inputs + q.compute + q.out) / n, q.inputs / n, q.compute / n, q.out / n, q.splits / n, q.rebuilt);
            q = {};
        }
    }
    if (!plan) ggml_free(g.ctx);
    return out;
}

} // namespace tierlm
