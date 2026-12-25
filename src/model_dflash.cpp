// The DFlash 2 drafter's runtime (see dflash.h): its context ring, its two graphs, and its guesses.
#include "bf16_q8.h"
#include "card_mem.h"
#include "model.h"
#include "backends.h"
#include "ggml-backend.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

namespace tierlm {

// Rows of the context graph: the context grows by the tokens a check keeps (1 to block), and by a prompt's last
// `window` tokens; one graph of this many rows (padded) serves both, so it's laid out once.
static constexpr int kCtxRows = 64, kCtxRowsSmall = 8;

const DflashConfig* Model::dflash_config() const { return dfl_ ? &dfl_->cf : nullptr; }
const std::string& Model::dflash_path() const { static const std::string none; return dfl_ ? dfl_->dir : none; }
int Model::dflash_tap_width() const { return dfl_ ? (int)dfl_->cf.taps.size() * hp_.n_embd : 0; }

void Model::dflash_forget(int from) {
    if (!dfl_) return;
    engine_dflash_forget(from);                  // (TIERLM_ENGINE=2: the engine's ring too)
    for (int& p : dfl_->ring_pos) if (p >= from) p = -1;
}

void Model::dflash_runtime(bool graphs) {
    Dflash& D = *dfl_;
    if (D.sched) return;
    const DflashConfig& cf = D.cf;
    const int64_t KD = (int64_t)cf.n_kv * cf.head_dim, B = cf.block, H = cf.hidden;
    // the large matrices in Q8_0 (see Dflash::q8_tab; read as Q8_0 by the loader since Dec 25: nothing to do then)
    static const bool q8 = !(std::getenv("TIERLM_DFLASH_Q8") && !std::strcmp(std::getenv("TIERLM_DFLASH_Q8"), "0"));
    if (q8 && D.w.fc && D.w.fc->type == GGML_TYPE_BF16 && D.w.fc->buffer) {
        std::vector<ggml_tensor**> mats = {&D.w.fc, &D.w.sel_proj};
        for (DflashLayer& L : D.w.layers)
            for (ggml_tensor** t : {&L.wq, &L.wk, &L.wv, &L.wo, &L.gate, &L.up, &L.down, &L.aconv_proj, &L.mconv_proj}) mats.push_back(t);
        mats.erase(std::remove_if(mats.begin(), mats.end(), [](ggml_tensor** t) { return (*t)->type != GGML_TYPE_BF16 || (*t)->ne[0] % 32 != 0; }), mats.end());
        D.q8_tab = std::make_unique<TensorTab>();
        D.q8_tab->room(mats.size());
        // TIERLM_DFLASH_NVFP4=1 (to measure): the layers' large matrices (q, k, v, o, gate, up, down) in NVFP4 instead,
        // about half Q8_0's bytes a guess; the rest stay Q8_0
        static const bool nv = std::getenv("TIERLM_DFLASH_NVFP4") && std::getenv("TIERLM_DFLASH_NVFP4")[0] == '1';
        std::vector<ggml_type> tys;
        for (ggml_tensor** t : mats) {
            bool big = false;
            for (DflashLayer& L : D.w.layers)
                for (ggml_tensor** b : {&L.wq, &L.wk, &L.wv, &L.wo, &L.gate, &L.up, &L.down}) big = big || b == t;
            tys.push_back(nv && big && (*t)->ne[0] % 64 == 0 ? GGML_TYPE_NVFP4 : GGML_TYPE_Q8_0);
        }
        std::vector<ggml_tensor*> qs;
        for (size_t mi = 0; mi < mats.size(); ++mi) {
            ggml_tensor** t = mats[mi];
            qs.push_back(D.q8_tab->add(ggml_get_name(*t), tys[mi], (*t)->ne[0], (*t)->ne[1]));
        }
        D.q8_buf = card_alloc_n(ggml_backend_buffer_get_type(D.w.fc->buffer), qs.data(), (int)qs.size(), gpus_.size() == 1);
        if (!D.q8_buf) throw std::runtime_error("DFlash: no memory for the drafter's Q8_0 weights");
        std::vector<ggml_bf16_t> raw;
        std::vector<float> f;
        std::vector<uint8_t> qd;
        for (size_t i = 0; i < mats.size(); ++i) {
            ggml_tensor* t = *mats[i];
            const int64_t n0 = t->ne[0], n1 = t->ne[1];
            raw.resize((size_t)n0 * n1); f.resize((size_t)n0 * n1); qd.resize(ggml_nbytes(qs[i]));
            ggml_backend_tensor_get(t, raw.data(), 0, ggml_nbytes(t));
            ggml_bf16_to_fp32_row(raw.data(), f.data(), n0 * n1);
            ggml_quantize_chunk(tys[i], f.data(), qd.data(), 0, n1, n0, nullptr);
            ggml_backend_tensor_set(qs[i], qd.data(), 0, qd.size());
            *mats[i] = qs[i];
        }
    }
    if (!graphs) return;                         // (the new engine has a ring of its own and needs no graph)
    // the ring: per layer, keys and values of the last `window` positions (F16), on the card with the weights
    D.ring_tab = std::make_unique<TensorTab>();
    D.ring_tab->room(2 * D.w.layers.size());
    for (DflashLayer& L : D.w.layers) {
        L.k_ring = D.ring_tab->add("ring." + std::to_string(D.ring_tab->size()), GGML_TYPE_F16, KD, cf.window);
        L.v_ring = D.ring_tab->add("ring." + std::to_string(D.ring_tab->size()), GGML_TYPE_F16, KD, cf.window);
    }
    D.ring_buf = card_alloc_n(ggml_backend_get_default_buffer_type(main_), D.ring_tab->data(), (int)D.ring_tab->size(), gpus_.size() == 1);
    if (!D.ring_buf) throw std::runtime_error("DFlash: no memory for the drafter's context");
    ggml_backend_buffer_clear(D.ring_buf, 0);
    std::fill(D.ring_pos.begin(), D.ring_pos.end(), -1);
    std::vector<ggml_backend*> backends(gpus_.begin(), gpus_.end());
    if (std::find(backends.begin(), backends.end(), cpu_) == backends.end()) backends.push_back(cpu_);
    D.sched = ggml_backend_sched_new(backends.data(), nullptr, (int)backends.size(), 8192, false, true);
    D.sched_ctx = ggml_backend_sched_new(backends.data(), nullptr, (int)backends.size(), 4096, false, true);
    D.sched_ctx8 = ggml_backend_sched_new(backends.data(), nullptr, (int)backends.size(), 4096, false, true);
    if (!D.sched || !D.sched_ctx || !D.sched_ctx8) throw std::runtime_error("DFlash: couldn't set up the drafter's scheduler");
    // the block: the token chosen and block - 1 mask tokens -> each mask place's top candidates and selector input
    {
        ggml_init_params ip{ ggml_tensor_overhead() * 8192 + ggml_graph_overhead_custom(8192, false), nullptr, true };
        ggml_context* c = D.ctx_blk = ggml_init(ip);
        D.b_ids = ggml_new_tensor_1d(c, GGML_TYPE_I32, B); ggml_set_input(D.b_ids);
        D.b_pos = ggml_new_tensor_1d(c, GGML_TYPE_I32, B); ggml_set_input(D.b_pos);
        D.b_mask = ggml_new_tensor_2d(c, GGML_TYPE_F16, cf.window + B, B); ggml_set_input(D.b_mask);
        ggml_tensor* emb = ggml_get_rows(c, tok_embd_, D.b_ids);                        // [H, B] (the model's own table)
        ggml_tensor* h = dflash_block_nodes(c, D.w, cf, emb, D.b_pos, D.b_mask);
        ggml_tensor* hm = ggml_view_2d(c, h, H, B - 1, h->nb[1], h->nb[1]);              // the mask places
        ggml_tensor* logits = ggml_mul_mat(c, output_, hm);                              // [V(+pad), B - 1]
        if (logits->ne[0] > hp_.n_vocab) logits = ggml_cont(c, ggml_view_2d(c, logits, hp_.n_vocab, B - 1, logits->nb[1], 0));
        D.b_top = ggml_top_k(c, logits, cf.sel_k);                                       // [k, B - 1] I32
        // the candidates' logits: their output rows against the mask places (a gather of single numbers from the
        // logits cost 0.18 ms on an RTX 5090; these are k x (B - 1) dot products)
        {
            const int64_t K = cf.sel_k;
            ggml_tensor* rows = ggml_get_rows(c, output_, ggml_reshape_1d(c, D.b_top, K * (B - 1)));   // [H, k (B - 1)]
            rows = ggml_reshape_3d(c, rows, H, K, B - 1);
            ggml_tensor* prod = ggml_mul(c, rows, ggml_reshape_3d(c, hm, H, 1, B - 1));          // [H, k, B - 1]
            D.b_val = ggml_sum_rows(c, prod);                                                   // [1, k, B - 1]
        }
        D.b_proj = ggml_mul_mat(c, D.w.sel_proj, hm);                                    // [rank, B - 1]
        for (ggml_tensor* t : {D.b_top, D.b_val, D.b_proj}) ggml_set_output(t);
        D.gf_blk = ggml_new_graph_custom(c, 8192, false);
        for (ggml_tensor* t : {D.b_top, D.b_val, D.b_proj}) ggml_build_forward_expand(D.gf_blk, t);
    }
    // the context's update: kCtxRows tokens' taps -> keys and values in the ring
    {
        ggml_init_params ip{ ggml_tensor_overhead() * 4096 + ggml_graph_overhead_custom(4096, false), nullptr, true };
        ggml_context* c = D.ctx_ctx = ggml_init(ip);
        D.c_taps = ggml_new_tensor_2d(c, GGML_TYPE_F32, (int64_t)cf.taps.size() * H, kCtxRows); ggml_set_input(D.c_taps);
        D.c_pos = ggml_new_tensor_1d(c, GGML_TYPE_I32, kCtxRows); ggml_set_input(D.c_pos);
        D.c_cells = ggml_new_tensor_1d(c, GGML_TYPE_I64, kCtxRows); ggml_set_input(D.c_cells);
        D.gf_ctx = ggml_new_graph_custom(c, 4096, false);
        dflash_ctx_nodes(c, D.gf_ctx, D.w, cf, D.c_taps, D.c_pos, D.c_cells);
    }
    {   // the same for up to kCtxRowsSmall tokens (a check's kept ones)
        ggml_init_params ip{ ggml_tensor_overhead() * 4096 + ggml_graph_overhead_custom(4096, false), nullptr, true };
        ggml_context* c = D.ctx_ctx8 = ggml_init(ip);
        D.c8_taps = ggml_new_tensor_2d(c, GGML_TYPE_F32, (int64_t)cf.taps.size() * H, kCtxRowsSmall); ggml_set_input(D.c8_taps);
        D.c8_pos = ggml_new_tensor_1d(c, GGML_TYPE_I32, kCtxRowsSmall); ggml_set_input(D.c8_pos);
        D.c8_cells = ggml_new_tensor_1d(c, GGML_TYPE_I64, kCtxRowsSmall); ggml_set_input(D.c8_cells);
        D.gf_ctx8 = ggml_new_graph_custom(c, 4096, false);
        dflash_ctx_nodes(c, D.gf_ctx8, D.w, cf, D.c8_taps, D.c8_pos, D.c8_cells);
    }
    if (!ggml_backend_sched_alloc_graph(D.sched, D.gf_blk) || !ggml_backend_sched_alloc_graph(D.sched_ctx, D.gf_ctx) ||
        !ggml_backend_sched_alloc_graph(D.sched_ctx8, D.gf_ctx8))
        throw std::runtime_error("DFlash: no memory for the drafter's working memory");
}

void Model::dflash_context(const float* taps, int n_tok, int pos0, int n_threads) {
    if (!dfl_ || n_tok <= 0) return;
    if (engine_dflash_context(taps, n_tok, pos0)) return;     // (TIERLM_ENGINE=2: the drafter on the engine)
    std::lock_guard<std::recursive_mutex> dev_lock(device_mutex());
    dflash_runtime();
    Dflash& D = *dfl_;
    const DflashConfig& cf = D.cf;
    const auto t0 = std::chrono::steady_clock::now();
    // only the last `window` tokens can still be seen
    const int skip = std::max(0, n_tok - cf.window);
    taps += (size_t)skip * dflash_tap_width(); pos0 += skip; n_tok -= skip;
    const size_t W = (size_t)dflash_tap_width();
    const bool small = n_tok <= kCtxRowsSmall;            // (one small update: a check's kept tokens)
    const int R = small ? kCtxRowsSmall : kCtxRows;
    ggml_backend_sched* sc = small ? D.sched_ctx8 : D.sched_ctx;
    ggml_cgraph* gf = small ? D.gf_ctx8 : D.gf_ctx;
    ggml_tensor *ct = small ? D.c8_taps : D.c_taps, *cp = small ? D.c8_pos : D.c_pos, *cc = small ? D.c8_cells : D.c_cells;
    std::vector<float> rows((size_t)R * W);
    std::vector<int32_t> pos(R);
    std::vector<int64_t> cells(R);
    set_n_threads(cpu_, n_threads);
    for (int off = 0; off < n_tok; off += R) {
        const int k = std::min(R, n_tok - off);
        for (int i = 0; i < R; ++i) {                            // (padded with the last row again: the same write twice)
            const int src = std::min(i, k - 1), p = pos0 + off + src;
            std::copy_n(taps + (size_t)(off + src) * W, W, rows.begin() + (size_t)i * W);
            pos[i] = p;
            cells[i] = p % cf.window;
        }
        ggml_backend_tensor_set(ct, rows.data(), 0, rows.size() * sizeof(float));
        ggml_backend_tensor_set(cp, pos.data(), 0, pos.size() * sizeof(int32_t));
        ggml_backend_tensor_set(cc, cells.data(), 0, cells.size() * sizeof(int64_t));
        if (ggml_backend_sched_graph_compute(sc, gf) != GGML_STATUS_SUCCESS) throw std::runtime_error("DFlash: the context update failed");
        for (int i = 0; i < k; ++i) D.ring_pos[(pos0 + off + i) % cf.window] = pos0 + off + i;
    }
    ggml_backend_sched_synchronize(sc);
    D.ctx_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

// TIERLM_Q4X_GUESS_LOG (tests): each DFlash guess, where it ran, its tokens and how sure each was, to compare runs
static void dflash_log(const char* where, int pos, const Model::DflashGuess& g) {
    static const bool on = std::getenv("TIERLM_Q4X_GUESS_LOG") != nullptr;
    if (!on) return;
    std::fprintf(stderr, "dflash guesses (%s) at %d:", where, pos);
    for (size_t i = 0; i < g.toks.size(); ++i) std::fprintf(stderr, " %d/%.9g", g.toks[i], i < g.sure.size() ? g.sure[i] : 0.0f);
    std::fprintf(stderr, "\n");
}

Model::DflashGuess Model::dflash_guess(int32_t anchor, int pos, int n_threads, bool sample, std::mt19937* rng) {
    DflashGuess out;
    if (!dfl_) return out;
    if (engine_dflash_guess(anchor, pos, sample, rng, out)) { dflash_log("engine", pos, out); return out; }   // (TIERLM_ENGINE=2: the drafter on the engine)
    std::lock_guard<std::recursive_mutex> dev_lock(device_mutex());
    dflash_runtime();
    Dflash& D = *dfl_;
    const DflashConfig& cf = D.cf;
    const int B = cf.block, R = cf.window, K = cf.sel_k, S = B - 1;
    const auto t0 = std::chrono::steady_clock::now();
    std::vector<int32_t> ids(B, cf.mask_id), ps(B);
    ids[0] = anchor;
    for (int i = 0; i < B; ++i) ps[i] = pos + i;
    // what each place sees: the context before the block, within the window, and the block up to itself
    const ggml_fp16_t zero = half_of(0.0f), ninf = half_of(-INFINITY);
    std::vector<ggml_fp16_t> mask((size_t)(R + B) * B, ninf);
    for (int t = 0; t < B; ++t) {
        ggml_fp16_t* row = mask.data() + (size_t)t * (R + B);
        const int q = pos + t;
        for (int s = 0; s < R; ++s) {
            const int rp = D.ring_pos[s];
            if (rp >= 0 && rp < pos && q - rp < cf.window) row[s] = zero;
        }
        for (int j = 0; j <= t; ++j) row[R + j] = zero;
    }
    ggml_backend_tensor_set(D.b_ids, ids.data(), 0, ids.size() * sizeof(int32_t));
    ggml_backend_tensor_set(D.b_pos, ps.data(), 0, ps.size() * sizeof(int32_t));
    ggml_backend_tensor_set(D.b_mask, mask.data(), 0, mask.size() * sizeof(ggml_fp16_t));
    set_n_threads(cpu_, n_threads);
    if (ggml_backend_sched_graph_compute(D.sched, D.gf_blk) != GGML_STATUS_SUCCESS) throw std::runtime_error("DFlash: the drafter's step failed");
    std::vector<int32_t> top((size_t)K * S);
    std::vector<float> val((size_t)K * S), proj((size_t)cf.sel_rank * S);
    ggml_backend_tensor_get(D.b_top, top.data(), 0, top.size() * sizeof(int32_t));
    ggml_backend_tensor_get(D.b_val, val.data(), 0, val.size() * sizeof(float));
    ggml_backend_tensor_get(D.b_proj, proj.data(), 0, proj.size() * sizeof(float));
    std::vector<float> u(S, 0.0f), q;
    std::vector<int> chosen;
    if (sample && rng) { std::uniform_real_distribution<float> ud(0.0f, 1.0f); for (float& x : u) x = ud(*rng); }
    out.toks = D.sel.walk(top.data(), val.data(), proj.data(), S, anchor, sample ? 1.0f : 0.0f, sample ? u.data() : nullptr, &q, &chosen);
    for (int e = 0; e < S; ++e) {
        out.sure.push_back(q[(size_t)e * K + chosen[e]]);
        if (sample) {
            std::vector<std::pair<int32_t, float>> w;
            for (int c = 0; c < K; ++c) w.push_back({top[(size_t)e * K + c], q[(size_t)e * K + c]});
            out.q.push_back(std::move(w));
        }
    }
    dflash_log("ggml", pos, out);
    D.guess_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    if (++D.guesses == 256 && std::getenv("TIERLM_PROFILE")) {
        std::fprintf(stderr, "profile: DFlash drafter, 256 guesses: %.2f ms each, context updates %.2f ms each\n", D.guess_ms / 256, D.ctx_ms / 256);
        D.guesses = 0; D.guess_ms = D.ctx_ms = 0;
    }
    return out;
}

}
