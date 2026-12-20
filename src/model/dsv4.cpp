// src/model/dsv4.cpp: part of tierlm::Model, cut from src/model.cpp (S0, rebuild/contracts/SPLIT_PLAN.md).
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

// ---------------- DeepSeek V4 (deepseek4) ----------------
// The stream mixers' weights for each token (Hugging Face's DeepseekV4HyperConnection, after its projection): in
// a = [pre (hc) | post (hc) | comb (hc x hc, row k = the input stream, column j = the output stream)] raw, with
// b = base, c = scale [3]. Out, in the same layout: pre = sigmoid(raw scale0 + base) + eps, post = 2 sigmoid(...),
// comb = softmax over j (+ eps), then made doubly stochastic: columns, then rows and columns again (iters in all).
// On the CPU: a few dozen numbers a token, where ggml would need a long chain of tiny steps.
struct D4HcParams { int hc, iters; float eps; };
static void d4_hc_weights(ggml_tensor* dst, const ggml_tensor* a, const ggml_tensor* b, const ggml_tensor* c, int ith, int nth, void* ud) {
    const D4HcParams& P = *(const D4HcParams*)ud;
    const int HC = P.hc, W = (2 + HC) * HC;
    const float* base = (const float*)b->data;
    const float* scale = (const float*)c->data;
    for (int64_t t = ith; t < a->ne[1]; t += nth) {
        const float* m = (const float*)((const char*)a->data + t * a->nb[1]);
        float* o = (float*)((char*)dst->data + t * dst->nb[1]);
        for (int i = 0; i < HC; ++i) {
            o[i] = 1.0f / (1.0f + std::exp(-(m[i] * scale[0] + base[i]))) + P.eps;
            o[HC + i] = 2.0f / (1.0f + std::exp(-(m[HC + i] * scale[1] + base[HC + i])));
        }
        float* cm = o + 2 * HC;                                       // cm[k * HC + j]
        for (int k = 0; k < HC; ++k) {
            float mx = -INFINITY;
            for (int j = 0; j < HC; ++j) { cm[k * HC + j] = m[2 * HC + k * HC + j] * scale[2] + base[2 * HC + k * HC + j]; mx = std::max(mx, cm[k * HC + j]); }
            float s = 0;
            for (int j = 0; j < HC; ++j) { cm[k * HC + j] = std::exp(cm[k * HC + j] - mx); s += cm[k * HC + j]; }
            for (int j = 0; j < HC; ++j) cm[k * HC + j] = cm[k * HC + j] / s + P.eps;
        }
        auto cols = [&] { for (int j = 0; j < HC; ++j) { float s = 0; for (int k = 0; k < HC; ++k) s += cm[k * HC + j]; for (int k = 0; k < HC; ++k) cm[k * HC + j] /= s + P.eps; } };
        auto rows = [&] { for (int k = 0; k < HC; ++k) { float s = 0; for (int j = 0; j < HC; ++j) s += cm[k * HC + j]; for (int j = 0; j < HC; ++j) cm[k * HC + j] /= s + P.eps; } };
        cols();
        for (int it = 1; it < P.iters; ++it) { rows(); cols(); }
        (void)W;
    }
}

Model::Graph Model::build_dsv4(int n_tok, int n_past, bool want_routing, int n_logits, bool want_hidden, std::vector<uint8_t>* mem) {
    const Hparams& hp = hp_;
    const int E = hp.n_embd, HC = hp.d4_hc, H = hp.n_head, HD = hp.head_dim, ROT = hp.n_rot, W = hp.d4_win;
    const int ID = hp.d4_id, IH = hp.d4_ih, OG = hp.d4_og, OL = hp.d4_ol;
    const int p0 = n_past, p1 = n_past + n_tok;
    if (!mem) drop_reuse();
    Graph g;
    std::vector<uint8_t>& gm = mem ? *mem : graph_mem(n_tok == 1 ? 0 : 1, n_tok);
    ggml_init_params ip{ gm.size(), gm.data(), /*no_alloc=*/true };
    ggml_context* c = g.ctx = ggml_init(ip);
    g.gf = ggml_new_graph_custom(c, graph_size_, false);
    g.inp = ggml_new_tensor_1d(c, GGML_TYPE_I32, n_tok); ggml_set_input(g.inp);
    g.pos = ggml_new_tensor_1d(c, GGML_TYPE_I32, n_tok); ggml_set_input(g.pos);
    g.cells = ggml_new_tensor_1d(c, GGML_TYPE_I32, n_tok); ggml_set_input(g.cells);   // (unused: step sets it if placed)
    auto in_i32 = [&](std::vector<int32_t> v, int64_t ne0, int64_t ne1 = 1) {
        ggml_tensor* t = ggml_new_tensor_2d(c, GGML_TYPE_I32, ne0, ne1); ggml_set_input(t);
        g.in_i32.push_back({t, std::move(v)});
        return t;
    };
    auto in_f32 = [&](std::vector<float> v, int64_t ne0, int64_t ne1 = 1) {
        ggml_tensor* t = ggml_new_tensor_2d(c, GGML_TYPE_F32, ne0, ne1); ggml_set_input(t);
        g.in_f32.push_back({t, std::move(v)});
        return t;
    };
    std::vector<ggml_tensor*> writes;                                    // memory updates: run after everything reads it
    // positions: the tokens', and negated (the output is rotated back)
    std::vector<int32_t> negp(n_tok);
    for (int t = 0; t < n_tok; ++t) negp[t] = -(p0 + t);
    ggml_tensor* pos_neg = in_i32(negp, n_tok);
    ggml_tensor* cff = hp.d4_rope_ff.empty() ? nullptr : in_f32(hp.d4_rope_ff, (int64_t)hp.d4_rope_ff.size());
    // RoPE on the last ROT dims of each row of t [dim, heads, n]: plain (base rope_base) or the compressed layers'
    auto rope = [&](ggml_tensor* t, ggml_tensor* pos, bool comp) {
        ggml_tensor* r = ggml_rope_ext(c, t, pos, comp ? cff : nullptr, ROT, 0, 0, comp ? hp.d4_cbase : hp.rope_base,
                                       1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
        return ggml_rope_set_offset(r, (int)t->ne[0] - ROT);
    };
    auto rms_w = [&](ggml_tensor* t, ggml_tensor* w) { return ggml_mul(c, ggml_rms_norm(c, t, hp.rms_eps), w); };

    // ---- what this step reads and writes, the same for every layer of a kind ----
    // the window: the keys of positions [qa, p1), from the ring (before p0) and this step (from p0)
    const int WR = d4_ring(W), qa = std::max(0, p0 - (W - 1)), nk = p1 - qa;
    std::vector<int32_t> widx(nk);
    for (int q = qa; q < p1; ++q) widx[q - qa] = q < p0 ? q % WR : WR + (q - p0);
    std::vector<float> wmask((size_t)nk * n_tok, -INFINITY);
    for (int t = 0; t < n_tok; ++t)
        for (int q = qa; q < p1; ++q) if (q <= p0 + t && q > p0 + t - W) wmask[(size_t)t * nk + (q - qa)] = 0.0f;
    ggml_tensor* w_idx = in_i32(widx, nk);
    ggml_tensor* w_mask = in_f32(wmask, nk, n_tok);
    const int nw = std::min(n_tok, WR);                                  // ring writes: the last nw positions
    std::vector<int32_t> wslot(nw);
    for (int i = 0; i < nw; ++i) wslot[i] = (p1 - nw + i) % WR;
    ggml_tensor* w_slot = in_i32(wslot, nw);
    // compression at ratio m: the entries that complete in this step, the rows each reads, padding, positions;
    // and which entries each token may see
    struct Comp { int m = 0, ea = 0, eb = 0, rr = 0, nr = 0; ggml_tensor *idx = nullptr, *pad = nullptr, *epos = nullptr, *eidx = nullptr, *slot = nullptr, *vis = nullptr; };
    std::map<int, Comp> comps;
    for (int il = 0; il < hp.n_layer; ++il) {
        const int m = hp.d4_ratio_at(il);
        if (!m || comps.count(m)) continue;
        Comp k; k.m = m;
        const bool ov = m == 4;
        const int S = ov ? 2 * m : m;
        k.rr = d4_ring(ov ? 8 : m);
        k.ea = (p0 + m) / m - 1; k.eb = p1 / m;
        const int ne = std::max(0, k.eb - k.ea);
        if (ne > 0) {
            std::vector<int32_t> idx((size_t)S * ne), ep(ne), ei(ne);
            std::vector<float> pad((size_t)S * ne, 0.0f);
            for (int e = k.ea; e < k.eb; ++e) {
                const int i = e - k.ea;
                ep[i] = e * m; ei[i] = e;
                for (int j = 0; j < S; ++j) {
                    const int q = ov ? (e - 1) * m + j : e * m + j;
                    if (q < 0) { idx[(size_t)i * S + j] = 0; pad[(size_t)i * S + j] = -INFINITY; continue; }
                    idx[(size_t)i * S + j] = q < p0 ? q % k.rr : k.rr + (q - p0);
                }
            }
            k.idx = in_i32(idx, (int64_t)S * ne);
            k.pad = in_f32(pad, S, ne);
            k.epos = in_i32(ep, ne);
            k.eidx = in_i32(ei, ne);
        }
        k.nr = std::min(n_tok, k.rr);
        std::vector<int32_t> sl(k.nr);
        for (int i = 0; i < k.nr; ++i) sl[i] = (p1 - k.nr + i) % k.rr;
        k.slot = in_i32(sl, k.nr);
        if (k.eb > 0) {
            std::vector<float> vis((size_t)k.eb * n_tok, -INFINITY);
            for (int t = 0; t < n_tok; ++t) for (int e = 0; e < k.eb && e < (p0 + t + 1) / m; ++e) vis[(size_t)t * k.eb + e] = 0.0f;
            k.vis = in_f32(vis, k.eb, n_tok);
        }
        comps[m] = k;
    }

    // ---- the streams ----
    ggml_tensor* x = ggml_get_rows(c, tok_embd_, g.inp);                // [E, n]
    ggml_tensor* X = ggml_reshape_2d(c, ggml_repeat_4d(c, ggml_reshape_3d(c, x, E, 1, n_tok), E, HC, n_tok, 1), (int64_t)E * HC, n_tok);
    static D4HcParams hcp;
    hcp = {HC, hp.d4_hc_iters, hp.d4_hc_eps};
    // a block's input from the streams, and how its output goes back. With 4 streams (DeepSeek V4), ggml's fused
    // hyper-connection ops (dsv4_hc_comb, _pre, _post), which run on the GPU; otherwise d4_hc_weights on the CPU.
    const bool fused = HC == 4;
    auto hc_in = [&](ggml_tensor* Xs, const Layer& L, int k, ggml_tensor** post, ggml_tensor** comb) {
        ggml_tensor* mix = ggml_mul_mat(c, L.d4_hc_fn[k], ggml_rms_norm(c, Xs, hp.rms_eps));       // [(2+HC)HC, n]
        ggml_tensor* X3 = ggml_reshape_3d(c, Xs, E, HC, n_tok);
        if (fused) {
            const size_t es = ggml_element_size(mix);
            auto lin = [&](int which) {                                  // raw * scale[which] + base, [HC, n]
                ggml_tensor* v = ggml_view_2d(c, mix, HC, n_tok, mix->nb[1], (size_t)which * HC * es);
                v = ggml_mul(c, v, ggml_view_1d(c, L.d4_hc_scale[k], 1, (size_t)which * ggml_element_size(L.d4_hc_scale[k])));
                return ggml_add(c, v, ggml_view_1d(c, L.d4_hc_base[k], HC, (size_t)which * HC * ggml_element_size(L.d4_hc_base[k])));
            };
            ggml_tensor* pre = ggml_scale_bias(c, ggml_sigmoid(c, lin(0)), 1.0f, hp.d4_hc_eps);
            *post = ggml_scale(c, ggml_sigmoid(c, lin(1)), 2.0f);
            *comb = ggml_dsv4_hc_comb(c, mix, L.d4_hc_scale[k], L.d4_hc_base[k], hp.d4_hc_eps, hp.d4_hc_iters);   // [j, k, n]
            return ggml_dsv4_hc_pre(c, X3, pre);                         // [E, n]
        }
        ggml_tensor* w = ggml_map_custom3(c, mix, L.d4_hc_base[k], L.d4_hc_scale[k], d4_hc_weights, 1, &hcp);
        g.cpu_ops.push_back(w);
        const size_t es = ggml_element_size(w);
        ggml_tensor* pre = ggml_view_2d(c, w, HC, n_tok, w->nb[1], 0);
        *post = ggml_view_2d(c, w, HC, n_tok, w->nb[1], (size_t)HC * es);
        *comb = ggml_view_3d(c, w, HC, HC, n_tok, (size_t)HC * es, w->nb[1], (size_t)2 * HC * es);   // [j, k, n]
        ggml_tensor* s = nullptr;
        for (int i = 0; i < HC; ++i) {
            ggml_tensor* v = ggml_mul(c, ggml_view_2d(c, X3, E, n_tok, X3->nb[2], (size_t)i * X3->nb[1]),
                                      ggml_view_2d(c, pre, 1, n_tok, pre->nb[1], (size_t)i * es));
            s = s ? ggml_add(c, s, v) : v;
        }
        return s;                                                        // [E, n]
    };
    auto hc_out = [&](ggml_tensor* Xs, ggml_tensor* y, ggml_tensor* post, ggml_tensor* comb) {
        ggml_tensor* X3 = ggml_reshape_3d(c, Xs, E, HC, n_tok);
        if (fused) return ggml_reshape_2d(c, ggml_dsv4_hc_post(c, ggml_cont(c, y), X3, post, comb), (int64_t)E * HC, n_tok);
        ggml_tensor* Xt = ggml_cont(c, ggml_permute(c, X3, 1, 0, 2, 3));                 // [HC (k), E, n]
        ggml_tensor* Ck = ggml_cont(c, ggml_permute(c, comb, 1, 0, 2, 3));               // [k, j, n]
        ggml_tensor* R  = ggml_mul_mat(c, Xt, Ck);                                       // [E, j, n]
        ggml_tensor* yr = ggml_repeat_4d(c, ggml_reshape_3d(c, ggml_cont(c, y), E, 1, n_tok), E, HC, n_tok, 1);
        ggml_tensor* pw = ggml_mul(c, yr, ggml_reshape_3d(c, ggml_cont(c, post), 1, HC, n_tok));
        return ggml_reshape_2d(c, ggml_add(c, R, pw), (int64_t)E * HC, n_tok);
    };

    // ---- the compressor: entries completed in this step, [D, ne] (null if none); ring writes queued ----
    auto compress = [&](const Layer& L, ggml_tensor* hs, const Comp& k, ggml_tensor* kvw, ggml_tensor* gw, ggml_tensor* ape,
                        ggml_tensor* nrm, ggml_tensor* rkv, ggml_tensor* rgate, int D) -> ggml_tensor* {
        const bool ov = k.m == 4;
        const int wid = ov ? 2 * D : D, S = ov ? 2 * k.m : k.m, ne = std::max(0, k.eb - k.ea);
        ggml_tensor* kvb = ggml_mul_mat(c, kvw, hs);                         // [wid, n]
        ggml_tensor* gb  = ggml_mul_mat(c, gw, hs);
        (void)L;
        // ring writes: the last nr positions' raw rows
        auto tail = [&](ggml_tensor* t) { return ggml_view_2d(c, t, wid, k.nr, t->nb[1], (size_t)(n_tok - k.nr) * t->nb[1]); };
        writes.push_back(ggml_set_rows(c, rkv, tail(kvb), k.slot));
        writes.push_back(ggml_set_rows(c, rgate, tail(gb), k.slot));
        if (ne == 0) return nullptr;
        ggml_tensor* skv = ggml_get_rows(c, ggml_concat(c, rkv, kvb, 1), k.idx);   // [wid, S ne]
        ggml_tensor* sg  = ggml_get_rows(c, ggml_concat(c, rgate, gb, 1), k.idx);
        sg = ggml_add(c, ggml_reshape_3d(c, sg, wid, k.m, (int64_t)(S / k.m) * ne), ape);   // + positional bias per slot
        ggml_tensor *kv3, *g3;                                                // [D, S, ne]
        if (ov) {
            // slots [0, m): the window before (its first D channels); [m, 2m): this window (its last D)
            ggml_tensor* k4 = ggml_reshape_4d(c, skv, wid, k.m, 2, ne);
            ggml_tensor* g4 = ggml_reshape_4d(c, sg, wid, k.m, 2, ne);
            const size_t ek = ggml_element_size(k4), eg = ggml_element_size(g4);
            auto half = [&](ggml_tensor* t4, int which, size_t es) {
                return ggml_view_3d(c, t4, D, k.m, ne, t4->nb[1], t4->nb[3], (size_t)which * (D * es + t4->nb[2]));
            };
            kv3 = ggml_concat(c, half(k4, 0, ek), half(k4, 1, ek), 1);
            g3  = ggml_concat(c, half(g4, 0, eg), half(g4, 1, eg), 1);
        } else {
            kv3 = ggml_reshape_3d(c, skv, D, S, ne);
            g3  = ggml_reshape_3d(c, sg, D, S, ne);
        }
        g3 = ggml_add(c, g3, ggml_reshape_3d(c, k.pad, 1, S, ne));         // padding (the first window's "before")
        ggml_tensor* gt = ggml_soft_max(c, ggml_cont(c, ggml_permute(c, g3, 1, 0, 2, 3)));   // [S, D, ne], over S
        ggml_tensor* kt = ggml_cont(c, ggml_permute(c, kv3, 1, 0, 2, 3));
        ggml_tensor* s  = ggml_reshape_2d(c, ggml_sum_rows(c, ggml_mul(c, kt, gt)), D, ne);   // [D, ne]
        s = rms_w(s, nrm);
        return ggml_reshape_2d(c, rope(ggml_reshape_3d(c, s, D, 1, ne), k.epos, true), D, ne);
    };
    // every entry so far, [D, eb]: the cache's (before ea) and this step's; this step's are written to the cache
    auto entries = [&](const Comp& k, ggml_tensor* cache, ggml_tensor* fresh, int D) -> ggml_tensor* {
        ggml_tensor* old = nullptr;
        if (k.ea > 0) {
            old = ggml_view_2d(c, cache, D, k.ea, cache->nb[1], 0);
            if (old->type != GGML_TYPE_F32) old = ggml_cast(c, old, GGML_TYPE_F32);
        }
        if (fresh) writes.push_back(ggml_set_rows(c, cache, fresh, k.eidx));
        if (!fresh) return old;
        return old ? ggml_concat(c, old, fresh, 1) : fresh;
    };

    for (int li = 0; li < (int)layers_.size(); ++li) {
        const Layer& L = layers_[li];
        const int m = hp.d4_ratio_at(li);
        const bool comp = m != 0;
        // ---- attention ----
        ggml_tensor *post, *comb;
        ggml_tensor* hs = rms_w(hc_in(X, L, 0, &post, &comb), L.attn_norm);        // [E, n]
        ggml_tensor* qr = rms_w(ggml_mul_mat(c, L.d4_q_a, hs), L.d4_q_a_norm);       // [QL, n]
        ggml_tensor* q  = ggml_rms_norm(c, ggml_reshape_3d(c, ggml_mul_mat(c, L.d4_q_b, qr), HD, H, n_tok), hp.rms_eps);
        q = rope(q, g.pos, comp);                                                  // [HD, H, n]
        ggml_tensor* kv = rms_w(ggml_mul_mat(c, L.d4_kv, hs), L.d4_kv_norm);
        kv = ggml_reshape_2d(c, rope(ggml_reshape_3d(c, kv, HD, 1, n_tok), g.pos, comp), HD, n_tok);
        ggml_tensor* Kw = ggml_get_rows(c, ggml_concat(c, L.d4_win, kv, 1), w_idx);   // [HD, nk]
        writes.push_back(ggml_set_rows(c, L.d4_win, ggml_view_2d(c, kv, HD, nw, kv->nb[1], (size_t)(n_tok - nw) * kv->nb[1]), w_slot));
        ggml_tensor* Ks = Kw;
        ggml_tensor* Ms = w_mask;                                                  // [keys, n]
        ggml_tensor *Ksel = nullptr, *Msel = nullptr;                              // CSA: [HD, K, n], [K, 1, n]
        if (comp) {
            const Comp& k = comps.at(m);
            ggml_tensor* fresh = compress(L, hs, k, L.d4_c_kv, L.d4_c_gate, L.d4_c_ape, L.d4_c_norm, L.d4_c_rkv, L.d4_c_rgate, HD);
            // CSA reads only the top_k entries a token picks: gathered straight from the cache (this step's written
            // first), not all of them converted every step. HCA attends to every entry: [HD, eb] in f32.
            ggml_tensor* ce = nullptr;
            if (m == 4 && k.eb > 0)
                ce = ggml_view_2d(c, fresh ? ggml_set_rows(c, L.d4_ce, fresh, k.eidx) : L.d4_ce, HD, k.eb, L.d4_ce->nb[1], 0);
            else if (m != 4) ce = entries(k, L.d4_ce, fresh, HD);              // (null: none yet)
            if (m == 4) {
                ggml_tensor* ifresh = compress(L, hs, k, L.d4_ic_kv, L.d4_ic_gate, L.d4_ic_ape, L.d4_ic_norm, L.d4_i_rkv, L.d4_i_rgate, ID);
                ggml_tensor* ie = entries(k, L.d4_ie, ifresh, ID);                 // [ID, eb]
                if (ce && ie) {
                    // the indexer: score every entry, keep the top_k per token
                    ggml_tensor* iq = rope(ggml_reshape_3d(c, ggml_mul_mat(c, L.d4_i_q_b, qr), ID, IH, n_tok), g.pos, true);
                    // per token: sum over heads of w[h] relu(entry . q[h]); scored in chunks of tokens, so the
                    // scores ([heads, entries] a token) of a long prompt never all exist at once
                    ggml_tensor* wts = ggml_scale(c, ggml_mul_mat(c, L.d4_i_proj, hs), 1.0f / std::sqrt((float)IH * ID));  // [IH, n]
                    const int K = std::min(hp.d4_itopk, k.eb);
                    const int tc = (int)std::max<int64_t>(1, std::min<int64_t>(n_tok, ((int64_t)1 << 25) / ((int64_t)k.eb * IH)));
                    ggml_tensor* top = nullptr;
                    for (int t0 = 0; t0 < n_tok; t0 += tc) {
                        const int nt = std::min(tc, n_tok - t0);
                        ggml_tensor* iqc = ggml_view_2d(c, iq, ID, (int64_t)IH * nt, iq->nb[1], (size_t)t0 * iq->nb[2]);
                        ggml_tensor* sc = ggml_relu_inplace(c, ggml_mul_mat(c, iqc, ie));                       // [IH nt, eb]
                        ggml_tensor* sp = ggml_permute(c, ggml_reshape_3d(c, sc, IH, nt, k.eb), 0, 2, 1, 3);   // [IH, eb, nt]
                        ggml_tensor* wc = ggml_reshape_3d(c, ggml_view_2d(c, wts, IH, nt, wts->nb[1], (size_t)t0 * wts->nb[1]), IH, 1, nt);
                        ggml_tensor* score = ggml_reshape_2d(c, ggml_mul_mat(c, ggml_cont(c, sp), wc), k.eb, nt);
                        score = ggml_add(c, score, ggml_view_2d(c, k.vis, k.eb, nt, k.vis->nb[1], (size_t)t0 * k.vis->nb[1]));
                        ggml_tensor* tk = ggml_cont(c, ggml_top_k(c, score, K));                                // [K, nt]
                        top = top ? ggml_concat(c, top, tk, 1) : tk;
                    }
                    Ksel = ggml_reshape_3d(c, ggml_get_rows(c, ce, ggml_reshape_1d(c, top, (int64_t)K * n_tok)), HD, K, n_tok);
                    Msel = ggml_reshape_3d(c, ggml_get_rows(c, ggml_reshape_3d(c, k.vis, 1, k.eb, n_tok), top), K, 1, n_tok);
                }
            } else if (ce) {                                                       // HCA: every entry, masked by position
                Ks = ggml_concat(c, Kw, ce, 1);
                Ms = ggml_concat(c, w_mask, k.vis, 0);
            }
        }
        // logits [keys, n, H]; a sink per head; one shared head of keys = values
        const float scale = 1.0f / std::sqrt((float)HD);
        ggml_tensor* qp = ggml_permute(c, q, 0, 2, 1, 3);                         // [HD, n, H]
        ggml_tensor* lg = ggml_add(c, ggml_mul_mat(c, Ks, qp), ggml_reshape_3d(c, Ms, Ms->ne[0], n_tok, 1));
        const int64_t Kn = Ks->ne[1];
        int64_t Kc = 0;
        if (Ksel) {
            ggml_tensor* lc = ggml_add(c, ggml_mul_mat(c, Ksel, q), Msel);        // [K, H, n]
            Kc = lc->ne[0];
            lg = ggml_concat(c, lg, ggml_cont(c, ggml_permute(c, lc, 0, 2, 1, 3)), 0);   // [Kn + K, n, H]
        }
        ggml_tensor* pr = ggml_soft_max_ext(c, lg, nullptr, scale, 0.0f);
        ggml_soft_max_add_sinks(pr, L.sinks);
        ggml_tensor* ps = ggml_view_3d(c, pr, Kn, n_tok, H, pr->nb[1], pr->nb[2], 0);
        // (contiguous: CUDA's matrix-vector kernel needs the rows' stride even when the keys are, and Kn + K may not be)
        if (Ksel) ps = ggml_cont(c, ps);
        ggml_tensor* out = ggml_mul_mat(c, ggml_cont(c, ggml_transpose(c, Ks)), ps);   // [HD, n, H]
        if (Ksel) {
            ggml_tensor* pc = ggml_cont(c, ggml_permute(c, ggml_view_3d(c, pr, Kc, n_tok, H, pr->nb[1], pr->nb[2], (size_t)Kn * ggml_element_size(pr)), 0, 2, 1, 3));   // [K, H, n]
            ggml_tensor* oc = ggml_mul_mat(c, ggml_cont(c, ggml_permute(c, Ksel, 1, 0, 2, 3)), pc);   // [HD, H, n]
            out = ggml_add(c, out, ggml_permute(c, oc, 0, 2, 1, 3));
        }
        out = ggml_cont(c, ggml_permute(c, out, 0, 2, 1, 3));                    // [HD, H, n]
        out = rope(out, pos_neg, comp);                                           // rotated back by its own position
        // grouped output projection: each group of heads down to OL, then all of them up to E
        const int64_t per = (int64_t)H * HD / OG;
        ggml_tensor* og = ggml_cont(c, ggml_permute(c, ggml_reshape_3d(c, out, per, OG, n_tok), 0, 2, 1, 3));   // [per, n, OG]
        ggml_tensor* oa = ggml_mul_mat(c, ggml_reshape_3d(c, L.d4_o_a, per, OL, OG), og);   // [OL, n, OG]
        ggml_tensor* ao = ggml_mul_mat(c, L.d4_o_b, ggml_reshape_2d(c, ggml_cont(c, ggml_permute(c, oa, 0, 2, 1, 3)), (int64_t)OG * OL, n_tok));
        X = hc_out(X, ao, post, comb);
        // ---- experts ----
        ggml_tensor* hf = rms_w(hc_in(X, L, 1, &post, &comb), L.ffn_norm);
        X = hc_out(X, ffn_block(c, g, L, hf, n_tok, want_routing), post, comb);
    }
    if (!g.orders.empty()) {
        ggml_tensor* r = g.orders[0];
        for (size_t l = 1; l < g.orders.size(); ++l) r = ggml_concat(c, r, g.orders[l], 1);
        ggml_set_output(r); ggml_build_forward_expand(g.gf, r); g.routing = r;
    }
    // the last mixer: the streams into one (sigmoid weights, no Sinkhorn), then the final norm
    ggml_tensor* mix = ggml_mul_mat(c, d4_out_fn_, ggml_rms_norm(c, X, hp.rms_eps));   // [HC, n]
    ggml_tensor* pre = ggml_scale_bias(c, ggml_sigmoid(c, ggml_add(c, ggml_mul(c, mix, d4_out_scale_), d4_out_base_)), 1.0f, hp.d4_hc_eps);
    {
        ggml_tensor* X3 = ggml_reshape_3d(c, X, E, HC, n_tok);
        ggml_tensor* s = nullptr;
        for (int i = 0; i < HC; ++i) {
            ggml_tensor* v = ggml_mul(c, ggml_view_2d(c, X3, E, n_tok, X3->nb[2], (size_t)i * X3->nb[1]),
                                      ggml_view_2d(c, pre, 1, n_tok, pre->nb[1], (size_t)i * ggml_element_size(pre)));
            s = s ? ggml_add(c, s, v) : v;
        }
        x = rms_w(s, out_norm_);
    }
    if (want_hidden) { g.hidden = x; ggml_set_output(x); }
    n_logits = std::max(1, std::min(n_logits, n_tok));
    ggml_tensor* last = ggml_view_2d(c, x, E, n_logits, x->nb[1], (size_t)(n_tok - n_logits) * x->nb[1]);
    g.logits = ggml_mul_mat(c, output_, last);
    ggml_set_output(g.logits);
    ggml_build_forward_expand(g.gf, g.logits);
    for (ggml_tensor* w : writes) ggml_build_forward_expand(g.gf, w);   // (after everything that reads the memory)
    return g;
}

} // namespace tierlm
