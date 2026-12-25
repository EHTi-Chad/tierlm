// src/model/attn.cpp: part of tierlm::Model, cut from src/model.cpp (S0, rebuild/contracts/SPLIT_PLAN.md).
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

// Full attention for one layer: projections, QK-norm, RoPE, writing this batch's keys and values into the layer's
// cache at positions [n_past, n_past + n_tok), then attention over everything cached so far. Returns the output
// projection (to be added to the residual stream). Shared by the model's layers and the MTP draft head.
// Multi-head latent attention (DeepSeek V2/V3, Kimi K2.x): as Hugging Face's DeepseekV3Attention computes it, but on
// the compressed cache. Hugging Face expands every cached token into full per-head keys and values (kv_b); here the
// same products are taken in the compressed space instead: each head's query (its unrotated part) goes through k_b
// into the kv_lora-sized space, attention runs over the cached [compressed | rotated] vectors (one "head" shared by
// all, as in multi-query attention), and each head's result goes through v_b. q.k and the weighted sum of v are the
// same sums in another order, so the result is the same; the cache is kv_lora + n_rot numbers per token per layer.
ggml_tensor* Model::attn_mla(ggml_context* c, Graph& g, const Layer& L, ggml_tensor* h, int n_tok, int n_past) {
    const Hparams& hp = hp_;
    const int H = hp.n_head, R = hp.kv_lora, P = hp.n_rot, N = hp.nope, Vd = hp.v_dim, n_kv = kv_span(n_past + n_tok);
    // queries: [N + P, H, n_tok]
    ggml_tensor* q = L.wq ? ggml_mul_mat(c, L.wq, h)
                          : ggml_mul_mat(c, L.wq_b, ggml_mul(c, ggml_rms_norm(c, ggml_mul_mat(c, L.wq_a, h), hp.rms_eps), L.q_a_norm));
    q = ggml_reshape_3d(c, q, N + P, H, n_tok);
    const size_t es = ggml_element_size(q);
    ggml_tensor* q_nope = ggml_view_3d(c, q, N, H, n_tok, q->nb[1], q->nb[2], 0);
    ggml_tensor* q_pe   = ggml_view_3d(c, q, P, H, n_tok, q->nb[1], q->nb[2], (size_t)N * es);
    // this token's compressed key/value (normalised) and shared rotated key: [R + P, n_tok]
    ggml_tensor* kv = ggml_mul_mat(c, L.wkv_a, h);
    ggml_tensor* ckv = ggml_view_2d(c, kv, R, n_tok, kv->nb[1], 0);
    ckv = ggml_mul(c, ggml_rms_norm(c, ggml_cont(c, ckv), hp.rms_eps), L.kv_a_norm);
    ggml_tensor* k_pe = ggml_view_3d(c, kv, P, 1, n_tok, kv->nb[1], kv->nb[1], (size_t)R * ggml_element_size(kv));
    ggml_tensor* ff = g.rope_ff ? g.rope_ff : rope_freqs_;
    q_pe = ggml_rope_ext(c, ggml_cont(c, q_pe), g.pos, ff, P, 0, hp.n_ctx, hp.rope_base, hp.rope_scale, 0.0f, hp.rope_attn_factor, 32.0f, 1.0f);
    k_pe = ggml_rope_ext(c, ggml_cont(c, k_pe), g.pos, ff, P, 0, hp.n_ctx, hp.rope_base, hp.rope_scale, 0.0f, hp.rope_attn_factor, 32.0f, 1.0f);
    // into the cache: [R + P] per token
    ggml_tensor* krow = ggml_concat(c, ckv, ggml_reshape_2d(c, k_pe, P, n_tok), 0);
    ggml_tensor* krows = ggml_reshape_2d(c, L.k_cache, R + P, L.k_cache->ne[2]);
    ggml_tensor* where = g.cells ? g.cells : g.pos;
    ggml_build_forward_expand(g.gf, ggml_set_rows(c, krows, krow, where));
    // each head's query in the compressed space: k_b[h] (N x R) applied to its unrotated part -> [R, n_tok, H]
    ggml_tensor* qn = ggml_permute(c, q_nope, 0, 2, 1, 3);                // [N, n_tok, H]
    ggml_tensor* kb = L.wk_b->ne[2] == H ? L.wk_b : ggml_reshape_3d(c, L.wk_b, N, R, H);
    ggml_tensor* q_lat = ggml_mul_mat(c, kb, qn);                         // [R, n_tok, H]
    ggml_tensor* Q = ggml_concat(c, q_lat, ggml_permute(c, q_pe, 0, 2, 1, 3), 0);   // [R + P, n_tok, H]
    ggml_tensor* kall = ggml_view_3d(c, L.k_cache, R + P, 1, n_kv, L.k_cache->nb[1], L.k_cache->nb[2], 0);
    ggml_tensor* K = ggml_permute(c, kall, 0, 2, 1, 3);                   // [R + P, n_kv, 1]
    ggml_tensor* vall = ggml_view_3d(c, L.k_cache, R, 1, n_kv, L.k_cache->nb[1], L.k_cache->nb[2], 0);   // the compressed part
    const float scale = hp.kq_scale;
    ggml_tensor* o;                                                       // [R, n_tok, H]
    if (flash_attn_) {
        o = ggml_flash_attn_ext(c, Q, K, ggml_permute(c, vall, 0, 2, 1, 3), g.mask, scale, 0.0f, 0.0f);   // [R, H, n_tok]
        o = ggml_permute(c, o, 0, 2, 1, 3);
    } else {
        ggml_tensor* kq = ggml_mul_mat(c, K, Q);                          // [n_kv, n_tok, H]
        kq = ggml_soft_max_ext(c, kq, g.mask, scale, 0.0f);
        ggml_tensor* Vt = ggml_cont(c, ggml_permute(c, vall, 1, 2, 0, 3)); // [n_kv, R, 1]
        o = ggml_mul_mat(c, Vt, kq);                                      // [R, n_tok, H]
    }
    // each head's result out of the compressed space: v_b[h] (R -> Vd), then all heads through the output projection
    ggml_tensor* vb = L.wv_b->ne[2] == H ? L.wv_b : ggml_reshape_3d(c, L.wv_b, R, Vd, H);
    ggml_tensor* ov = ggml_mul_mat(c, vb, ggml_cont(c, o));              // [Vd, n_tok, H]
    ov = ggml_cont(c, ggml_permute(c, ov, 0, 2, 1, 3));                   // [Vd, H, n_tok]
    return ggml_mul_mat(c, L.wo, ggml_reshape_2d(c, ov, (int64_t)Vd * H, n_tok));
}

// ---- QSA: Flash-Next's sparse attention (Hugging Face's Qwen4ExpTextQSAIndexer) ----
// For each query: its conversation's visible positions are cut into complete blocks of `ratio` tokens; each block's
// key is the mean of its tokens' indexer keys, normed (k_norm) and rotated to the block's first position. The query's
// indexer heads, normed (q_norm) and rotated, score each block: sum over heads of relu(q . key) / sqrt(dim). The
// budget / ratio best blocks are kept, with the positions after the last complete block; everything else this query
// could see is masked out. With no more complete blocks than that, all are kept: plain attention.
static void qsa_op(ggml_tensor* dst, const ggml_tensor* a, const ggml_tensor* b, const ggml_tensor* c, int ith, int nth, void* ud) {
    const auto* call = (const Model::QsaCall*)ud;
    call->m->qsa_mask(call->m->qsa_layer(call->i), a, b, c, dst, ith, nth);
}

// One block's key: the mean of its tokens' raw indexer keys, normed (k_norm) and rotated to its first position.
static void qsa_rotate(const Hparams& hp, float* v, const std::array<int, 3>& pos) {
    const int P = hp.n_rot, half = P / 2;                    // NeoX halves of the first n_rot numbers, 3-part positions
    for (int i = 0; i < half; ++i) {
        int which = 0;                                       // Hugging Face's recomposition_frequencies (T, then H, W)
        if (hp.mrope) {
            if (i % 3 == 1 && i < 3 * hp.mrope_sections[1]) which = 1;
            else if (i % 3 == 2 && i < 3 * hp.mrope_sections[2]) which = 2;
        }
        const double th = pos[which] * std::pow((double)hp.rope_base, -2.0 * i / P);
        const float cs = (float)std::cos(th), sn = (float)std::sin(th), x0 = v[i], x1 = v[i + half];
        v[i] = x0 * cs - x1 * sn;
        v[i + half] = x1 * cs + x0 * sn;
    }
}
static void qsa_rms(const Hparams& hp, float* v, const std::vector<float>& w) {
    const int D = hp.qsa_dim;
    double ss = 0; for (int i = 0; i < D; ++i) ss += (double)v[i] * v[i];
    const float r = (float)(1.0 / std::sqrt(ss / D + hp.rms_eps));
    for (int i = 0; i < D; ++i) v[i] = v[i] * r * w[i];
}
void Model::qsa_block_key(const QsaLayer& Q, const float* const* raw, const std::array<int, 3>& pos, float* out) const {
    const int D = hp_.qsa_dim;
    for (int i = 0; i < D; ++i) out[i] = 0.0f;
    for (int j = 0; j < Q.ratio; ++j) for (int i = 0; i < D; ++i) out[i] += raw[j][i];
    for (int i = 0; i < D; ++i) out[i] /= Q.ratio;
    qsa_rms(hp_, out, Q.kn);
    qsa_rotate(hp_, out, pos);
}

void Model::qsa_mask(const QsaLayer& Q, const ggml_tensor* mask, const ggml_tensor* qraw, const ggml_tensor* kraw, ggml_tensor* dst,
                     int ith, int nth) const {
    const Hparams& hp = hp_;
    const int n_kv = (int)mask->ne[0], n_tok = (int)mask->ne[1], D = hp.qsa_dim, NH = hp.qsa_heads, R = Q.ratio;
    const int top = hp.qsa_budget / R;
    const ggml_fp16_t ninf = half_of(-INFINITY);
    const QsaBatch& B = qsa_batch_;
    std::vector<float> key(D), qh((size_t)NH * D), score;
    std::vector<int> order;
    for (int t = 0; t < n_tok; ++t) {
        // rows split between threads; each copies its rows of the mask first
        if (t % nth != ith) continue;
        std::memcpy((char*)dst->data + (size_t)t * dst->nb[1], (const char*)mask->data + (size_t)t * mask->nb[1], (size_t)n_kv * sizeof(ggml_fp16_t));
        const int s = B.seq[t], p = B.pos[t], vis = p + 1, nb = vis / R;
        if (nb <= top) continue;                             // within the budget: plain attention
        const auto& stored = Q.keys[s];
        auto raw = [&](int q) -> const float* {              // a position's raw indexer key: stored, or from this batch
            if ((size_t)(q + 1) * D <= stored.size() && !B.at.count({s, q})) return stored.data() + (size_t)q * D;
            const int bt = B.at.at({s, q});
            return (const float*)((const char*)kraw->data + (size_t)bt * kraw->nb[1]);
        };
        auto rope_of = [&](int q) -> std::array<int, 3> {
            auto it = B.at.find({s, q});
            if (it != B.at.end()) return B.rope[it->second];
            return seq_rope_[s][q];
        };
        // the query's heads, normed and rotated
        for (int hh = 0; hh < NH; ++hh) {
            float* v = qh.data() + (size_t)hh * D;
            std::memcpy(v, (const char*)qraw->data + (size_t)t * qraw->nb[1] + (size_t)hh * D * sizeof(float), D * sizeof(float));
            qsa_rms(hp, v, Q.qn);
            qsa_rotate(hp, v, B.rope[t]);
        }
        score.assign(nb, 0.0f);
        const std::vector<float>& cached = Q.blocks[s];         // blocks finished before this step
        std::vector<const float*> parts(R);
        for (int bi = 0; bi < nb; ++bi) {
            const float* bk;
            if ((size_t)(bi + 1) * D <= cached.size()) bk = cached.data() + (size_t)bi * D;
            else {                                               // a block that this step finished: made here
                for (int j = 0; j < R; ++j) parts[j] = raw(bi * R + j);
                qsa_block_key(Q, parts.data(), rope_of(bi * R), key.data());
                bk = key.data();
            }
            float sc = 0;
            for (int hh = 0; hh < NH; ++hh) {
                const float* v = qh.data() + (size_t)hh * D;
                float d = 0; for (int i = 0; i < D; ++i) d += v[i] * bk[i];
                sc += std::max(0.0f, d);
            }
            score[bi] = sc / std::sqrt((float)D);
        }
        order.resize(nb);
        for (int bi = 0; bi < nb; ++bi) order[bi] = bi;
        std::partial_sort(order.begin(), order.begin() + top, order.end(), [&](int x, int y) { return score[x] > score[y]; });
        std::vector<char> keep(nb, 0);
        for (int k = 0; k < top; ++k) keep[order[k]] = 1;
        ggml_fp16_t* row = (ggml_fp16_t*)((char*)dst->data + (size_t)t * dst->nb[1]);
        for (int q = 0; q < nb * R; ++q)
            if (!keep[q / R]) row[seq_cells_[s][q]] = ninf;
    }
}

// QSA's mask made by the graph, on the layer's device: the same choice as qsa_mask (above), for one conversation whose
// cells are its positions. Each complete block's key from the cache of raw keys kc (mean of its R tokens' keys, normed,
// rotated to its first position), every query's score for every block (sum over the indexer's heads of relu(q . key),
// / sqrt(dim)), the budget / R best of the blocks each query can see kept, the rest of them masked out: the causal
// mask, seen as [R, blocks, tokens], gets -inf where a block is left out. Blocks a query can't see yet (or not all of
// them: the last, unfinished one) are left as the causal mask has them. Raw keys are kept as f16 (the CPU keeps f32):
// near-ties can rank differently. Ties (scores of exactly 0, all heads below zero) are broken differently from the
// CPU's sort too; both keep budget / R of them.
ggml_tensor* Model::qsa_mask_gpu(ggml_context* c, Graph& g, const Layer& L, ggml_tensor* kc, ggml_tensor* qr, ggml_tensor* mask, int n_tok) {
    const Hparams& hp = hp_;
    const int D = hp.qsa_dim, NH = hp.qsa_heads, R = qsa_[L.qsa].ratio, top = hp.qsa_budget / R;
    const int64_t nbt = g.qsa_nbt;                                        // blocks the mask covers: n_kv / R
    // No more blocks than the budget keeps: every one is kept, so the causal mask is the answer (a graph measured
    // for a short span, as after remake_kv, would otherwise ask top_k for more blocks than there are)
    if (nbt <= top) return mask;
    // The blocks' keys [D, nbt]. A block's key is final once its last token is in, so a step makes only the keys of
    // the few blocks it touches (g.qsa_crow: their tokens' raw keys in kc, this step's included); making every
    // block's key at each step was most of what a check far into a long context cost over a short one (72K tokens:
    // 18K blocks a layer, 12 layers). A finished block's key is kept where its last token's raw key was (g.qsa_clast):
    // nothing reads that raw key again unless the conversation is cut back into the block, and then the token is read
    // again and writes it anew before the block's key is made again. A block not yet whole gets a key from what's
    // there, in a row its last token will write over: it can't be seen (g.qsa_nb). So every R-th row of kc, from row
    // R - 1, is the blocks' keys (as f16, like the raw keys).
    const int64_t nc = g.qsa_clast->ne[0];
    ggml_tensor* raw = ggml_get_rows(c, kc, g.qsa_crow);                                  // [D, nc * R], f32
    raw = ggml_cont(c, ggml_permute(c, ggml_reshape_3d(c, raw, D, R, nc), 1, 0, 2, 3));   // [R, D, nc]
    ggml_tensor* ck = ggml_reshape_2d(c, ggml_mean(c, raw), D, nc);
    ck = ggml_mul(c, ggml_rms_norm(c, ck, hp.rms_eps), L.idx_k_norm);
    ck = ggml_rope_ext(c, ggml_reshape_3d(c, ck, D, 1, nc), g.qsa_cpos, nullptr, hp.n_rot, GGML_ROPE_TYPE_NEOX, hp.n_ctx,
                       hp.rope_base, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
    ggml_tensor* kc2 = ggml_set_rows(c, kc, ggml_reshape_2d(c, ck, D, nc), g.qsa_clast);
    ggml_tensor* bk = ggml_cast(c, ggml_view_2d(c, kc2, D, nbt, kc2->nb[1] * R, (size_t)(R - 1) * kc2->nb[1]), GGML_TYPE_F32);
    // the queries' heads [D, NH, n_tok], normed and rotated
    ggml_tensor* q = ggml_mul(c, ggml_rms_norm(c, ggml_reshape_3d(c, qr, D, NH, n_tok), hp.rms_eps), L.idx_q_norm);
    q = ggml_rope_ext(c, q, g.pos, nullptr, hp.n_rot, GGML_ROPE_TYPE_NEOX, hp.n_ctx, hp.rope_base, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
    // scores [nbt, n_tok], head by head (all heads at once would hold nbt x NH x n_tok numbers)
    ggml_tensor* sc = nullptr;
    for (int hh = 0; hh < NH; ++hh) {
        ggml_tensor* qh = ggml_cont(c, ggml_view_2d(c, q, D, n_tok, q->nb[2], (size_t)hh * q->nb[1]));
        ggml_tensor* s = ggml_relu(c, ggml_mul_mat(c, bk, qh));
        sc = sc ? ggml_add(c, sc, s) : s;
    }
    sc = ggml_scale(c, sc, 1.0f / std::sqrt((float)D));
    // which blocks each query can see whole: block b < (pos + 1) / R
    ggml_tensor* bi  = ggml_reshape_2d(c, ggml_arange(c, 0.0f, (float)nbt, 1.0f), nbt, 1);
    ggml_tensor* vis = ggml_step(c, ggml_scale_bias(c, ggml_sub(c, ggml_add(c, ggml_scale(c, sc, 0.0f), g.qsa_nb), bi), 1.0f, -0.5f));
    // the best `top` of those (blocks it can't see score -1e30: never picked while any it can see is left)
    ggml_tensor* idx = ggml_top_k(c, ggml_add(c, sc, ggml_scale_bias(c, vis, 1e30f, -1e30f)), top);   // [top, n_tok]
    ggml_tensor* zero = ggml_reshape_3d(c, ggml_scale(c, ggml_cont(c, ggml_view_2d(c, sc, top, n_tok, sc->nb[1], 0)), 0.0f), 1, top, n_tok);
    ggml_tensor* sel = ggml_reshape_3d(c, ggml_scale_bias(c, sc, 0.0f, -1e9f), 1, nbt, n_tok);
    sel = ggml_reshape_2d(c, ggml_set_rows(c, sel, zero, idx), nbt, n_tok);   // 0: picked, -1e9: not
    // -1e9 only where a block it can see whole wasn't picked: min(0, sel + (1 - vis) * 2e9)
    ggml_tensor* bm = ggml_neg(c, ggml_relu(c, ggml_neg(c, ggml_add(c, sel, ggml_scale_bias(c, vis, -2e9f, 2e9f)))));
    bm = ggml_cast(c, ggml_reshape_3d(c, bm, 1, nbt, n_tok), GGML_TYPE_F16);   // (-1e9 becomes -inf)
    ggml_tensor* m3 = ggml_add(c, ggml_reshape_3d(c, mask, R, nbt, n_tok), bm);   // each block's R positions
    return ggml_reshape_2d(c, m3, mask->ne[0], mask->ne[1]);
}

// Gemma 4's attention (see Hparams::gemma4): the layer's own head size and key/value heads; q and k normed per head
// (weights), v normed without one; a full layer without a value projection uses its key's projection (before the
// norm); sliding layers rotate with rope_base_swa, full ones with rope_base and the file's frequency factors
// (rope_freqs: proportional RoPE, rotating only the first part of each head); attention scale 1. A layer past
// kv_from reads the cache of the last earlier layer of its kind and writes none.
ggml_tensor* Model::attn_gemma4(ggml_context* c, Graph& g, const Layer& L, ggml_tensor* h, int n_tok, int n_past) {
    const Hparams& hp = hp_;
    const int il = L.index, hd = hp.hd_at(il), kvh = hp.kvh_at(il), nrot = hp.rot_at(il), n_kv = kv_span(n_past + n_tok);
    const bool swa = L.swa;
    const float base = swa ? hp.rope_base_swa : hp.rope_base, rscale = swa ? 1.0f : hp.rope_scale;
    ggml_tensor* ff = swa ? nullptr : rope_freqs_;
    auto rope = [&](ggml_tensor* t) {
        return ggml_rope_ext(c, t, g.pos, ff, nrot, GGML_ROPE_TYPE_NEOX, hp.n_ctx, base, rscale, 0.0f, 1.0f, 32.0f, 1.0f);
    };
    ggml_tensor* q = ggml_reshape_3d(c, ggml_mul_mat(c, L.wq, h), hd, hp.n_head, n_tok);
    q = rope(ggml_mul(c, ggml_rms_norm(c, q, hp.rms_eps), L.q_norm));
    if (hp.kv_src(il) < 0) {                                              // this layer's keys and values, into its cache
        ggml_tensor* kr = ggml_reshape_3d(c, ggml_mul_mat(c, L.wk, h), hd, kvh, n_tok);
        ggml_tensor* v = L.wv ? ggml_reshape_3d(c, ggml_mul_mat(c, L.wv, h), hd, kvh, n_tok) : kr;
        ggml_tensor* k = rope(ggml_mul(c, ggml_rms_norm(c, kr, hp.rms_eps), L.k_norm));
        v = ggml_rms_norm(c, v, hp.rms_eps);
        ggml_tensor* where = ringed(L) ? g.cells_swa : g.cells ? g.cells : g.pos;
        ggml_build_forward_expand(g.gf, ggml_set_rows(c, ggml_reshape_2d(c, L.k_cache, (int64_t)hd * kvh, L.k_cache->ne[2]),
                                                      ggml_reshape_2d(c, k, (int64_t)hd * kvh, n_tok), where));
        ggml_build_forward_expand(g.gf, ggml_set_rows(c, ggml_reshape_2d(c, L.v_cache, (int64_t)hd * kvh, L.v_cache->ne[2]),
                                                      ggml_reshape_2d(c, v, (int64_t)hd * kvh, n_tok), where));
    }
    const int n_at = ringed(L) ? (int)g.mask_swa->ne[0] : n_kv;           // (rings: the slots in use)
    ggml_tensor* kall = ggml_view_3d(c, L.k_cache, hd, kvh, n_at, L.k_cache->nb[1], L.k_cache->nb[2], 0);
    ggml_tensor* vall = ggml_view_3d(c, L.v_cache, hd, kvh, n_at, L.v_cache->nb[1], L.v_cache->nb[2], 0);
    ggml_tensor* Q = ggml_permute(c, q, 0, 2, 1, 3);                     // [hd, n_tok, n_head]
    ggml_tensor* K = ggml_permute(c, kall, 0, 2, 1, 3);                  // [hd, n_kv, kvh]
    ggml_tensor* mask = swa ? g.mask_swa : g.mask;
    ggml_tensor* o;
    if (flash_attn_) {
        o = ggml_flash_attn_ext(c, Q, K, ggml_permute(c, vall, 0, 2, 1, 3), mask, 1.0f, 0.0f, 0.0f);   // [hd, n_head, n_tok]
    } else {
        ggml_tensor* kq = ggml_soft_max_ext(c, ggml_mul_mat(c, K, Q), mask, 1.0f, 0.0f);   // [n_kv, n_tok, n_head]
        o = ggml_mul_mat(c, ggml_cont(c, ggml_permute(c, vall, 1, 2, 0, 3)), kq);           // [hd, n_tok, n_head]
        o = ggml_cont(c, ggml_permute(c, o, 0, 2, 1, 3));
    }
    return ggml_mul_mat(c, L.wo, ggml_reshape_2d(c, o, (int64_t)hd * hp.n_head, n_tok));
}

// NemoChonk's sparse MQA (see Hparams::nemochonk): one key/value head of head_dim, no positions; a token attends to
// at most nc_topk earlier ones (itself included), the ones its indexer scores highest: per indexer head a query (from
// the input LayerNormed), one key per position (LayerNormed), score = sum over heads of w[h] relu(q[h] . key) with
// w the head weights x 1 / sqrt(nc_id nc_ih). A cache row is the key then the indexer's key (head_dim + nc_id), so
// the indexer's keys go wherever the cache does; the value rows are as wide, the rest unused.
ggml_tensor* Model::attn_nc(ggml_context* c, Graph& g, const Layer& L, ggml_tensor* h, int n_tok, int n_past) {
    const Hparams& hp = hp_;
    const int hd = hp.head_dim, ID = hp.nc_id, IH = hp.nc_ih, H = hp.n_head, row = hd + ID, n_kv = kv_span(n_past + n_tok);
    auto layer_norm = [&](ggml_tensor* t, ggml_tensor* w, ggml_tensor* b) { return ggml_add(c, ggml_mul(c, ggml_norm(c, t, hp.ln_eps), w), b); };
    ggml_tensor* q = ggml_reshape_3d(c, ggml_mul_mat(c, L.wq, h), hd, H, n_tok);
    ggml_tensor* k = ggml_mul_mat(c, L.wk, h);                                   // [hd, n]
    ggml_tensor* v = ggml_mul_mat(c, L.wv, h);
    ggml_tensor* ik = layer_norm(ggml_mul_mat(c, L.nc_ik, h), L.nc_ikn, L.nc_ikn_b);   // [ID, n]
    ggml_tensor* where = g.cells ? g.cells : g.pos;
    ggml_tensor* kset = ggml_set_rows(c, ggml_reshape_2d(c, L.k_cache, row, L.k_cache->ne[2]), ggml_concat(c, k, ik, 0), where);
    ggml_tensor* vset = ggml_set_rows(c, ggml_reshape_2d(c, L.v_cache, row, L.v_cache->ne[2]), ggml_pad(c, v, ID, 0, 0, 0), where);
    ggml_build_forward_expand(g.gf, kset);
    ggml_build_forward_expand(g.gf, vset);
    const size_t knb = L.k_cache->nb[2], vnb = L.v_cache->nb[2];
    ggml_tensor* kall = ggml_view_3d(c, L.k_cache, hd, 1, n_kv, knb, knb, 0);
    ggml_tensor* vall = ggml_view_3d(c, L.v_cache, hd, 1, n_kv, vnb, vnb, 0);
    ggml_tensor* mask = g.mask;                                                  // [n_kv, n_tok]
    static const bool trace = std::getenv("TIERLM_TRACE") != nullptr;
    auto tr = [&](ggml_tensor* t, const char* what) { if (trace && t) ggml_format_name(t, "tr:%s-%d", what, L.index); return t; };
    tr(q, "nc_q"); tr(k, "nc_k"); tr(v, "nc_v"); tr(ik, "nc_ik");
    if (n_kv > hp.nc_topk) {
        // the scores [n_kv, n_tok], the causal mask added (a position it can't see is never picked while one it can
        // see is left), the best nc_topk kept: 0 in the mask, the rest of what it could see -inf
        ggml_tensor* ikall = ggml_view_2d(c, L.k_cache, ID, n_kv, knb, tmem::row_bytes(L.k_cache->type, hd));
        ggml_tensor* iq = ggml_mul_mat(c, L.nc_iq, layer_norm(h, L.nc_iqn, L.nc_iqn_b));              // [ID IH, n]
        ggml_tensor* sc = ggml_relu(c, ggml_mul_mat(c, ikall, ggml_reshape_2d(c, iq, ID, (int64_t)IH * n_tok)));   // [n_kv, IH n]
        ggml_tensor* sp = ggml_cont(c, ggml_permute(c, ggml_reshape_3d(c, sc, n_kv, IH, n_tok), 1, 0, 2, 3)); // [IH, n_kv, n]
        ggml_tensor* w  = ggml_scale(c, ggml_mul_mat(c, L.nc_iw, h), 1.0f / std::sqrt((float)ID * IH));     // [IH, n]
        ggml_tensor* score = ggml_reshape_2d(c, ggml_mul_mat(c, sp, ggml_reshape_3d(c, w, IH, 1, n_tok)), n_kv, n_tok);
        ggml_tensor* idx = ggml_top_k(c, ggml_add(c, score, ggml_cast(c, mask, GGML_TYPE_F32)), hp.nc_topk);   // [topk, n]
        // (made from the scores before the mask: 0 x -inf would be NaN)
        ggml_tensor* zero = ggml_reshape_3d(c, ggml_scale(c, ggml_cont(c, ggml_view_2d(c, score, hp.nc_topk, n_tok, score->nb[1], 0)), 0.0f), 1, hp.nc_topk, n_tok);
        ggml_tensor* sel = ggml_reshape_3d(c, ggml_scale_bias(c, score, 0.0f, -1e30f), 1, n_kv, n_tok);
        sel = ggml_reshape_2d(c, ggml_set_rows(c, sel, zero, idx), n_kv, n_tok);                       // 0: picked
        mask = ggml_cast(c, ggml_add(c, sel, ggml_cast(c, mask, GGML_TYPE_F32)), GGML_TYPE_F16);
    }
    const float scale = 1.0f / std::sqrt((float)hd);
    ggml_tensor* Q = ggml_permute(c, q, 0, 2, 1, 3);                             // [hd, n, H]
    ggml_tensor* K = ggml_permute(c, kall, 0, 2, 1, 3);                          // [hd, n_kv, 1]
    ggml_tensor* o;
    if (flash_attn_) {
        o = ggml_flash_attn_ext(c, Q, K, ggml_permute(c, vall, 0, 2, 1, 3), mask, scale, 0.0f, 0.0f);   // [hd, H, n]
    } else {
        ggml_tensor* kq = ggml_soft_max_ext(c, ggml_mul_mat(c, K, Q), mask, scale, 0.0f);         // [n_kv, n, H]
        o = ggml_mul_mat(c, ggml_cont(c, ggml_permute(c, vall, 1, 2, 0, 3)), kq);                // [hd, n, H]
        o = ggml_cont(c, ggml_permute(c, o, 0, 2, 1, 3));
    }
    return ggml_mul_mat(c, L.wo, ggml_reshape_2d(c, o, (int64_t)hd * H, n_tok));
}

ggml_tensor* Model::attn_block(ggml_context* c, Graph& g, const Layer& L, ggml_tensor* h, int n_tok, int n_past) {
    if (hp_.mla) return attn_mla(c, g, L, h, n_tok, n_past);
    if (hp_.gemma4) return attn_gemma4(c, g, L, h, n_tok, n_past);
    const Hparams& hp = hp_;
    const int hd = hp.head_dim, n_kv = kv_span(n_past + n_tok);     // padded: see kv_span
    const float scale = hp.kq_scale > 0 ? hp.kq_scale : 1.0f / std::sqrt((float)hd);
    // (Gemma: the sliding-window layers rotate positions with their own base, unscaled)
    const bool own_base = hp.rope_base_swa > 0 && L.swa;
    const float rbase = own_base ? hp.rope_base_swa : hp.rope_base, rscale = own_base ? 1.0f : hp.rope_scale;
        // Qwen3.5's attention layers project each head's query together with an output gate: [q | gate]
        ggml_tensor* qg = hp.gated_attn ? ggml_mul_mat(c, L.wq, h) : nullptr;    // [2*hd*n_head, n_tok]
        ggml_tensor* q = qg ? ggml_view_3d(c, qg, hd, hp.n_head, n_tok, 2 * hd * ggml_element_size(qg),
                                           2 * hd * hp.n_head * ggml_element_size(qg), 0)
                            : ggml_mul_mat(c, L.wq, h);                       // [n_head*hd, n_tok]
        ggml_tensor* k = ggml_mul_mat(c, L.wk, h);
        ggml_tensor* v = ggml_mul_mat(c, L.wv, h);
        if (L.bq) { q = ggml_add(c, q, L.bq); k = ggml_add(c, k, L.bk); v = ggml_add(c, v, L.bv); }
        if (hp.qk_norm == Hparams::kFull) {                                  // OLMoE: over the full width
            q = ggml_mul(c, ggml_rms_norm(c, q, hp.rms_eps), L.q_norm);
            k = ggml_mul(c, ggml_rms_norm(c, k, hp.rms_eps), L.k_norm);
        }
        if (!qg) q = ggml_reshape_3d(c, q, hd, hp.n_head, n_tok);
        k = ggml_reshape_3d(c, k, hd, hp.n_head_kv, n_tok);
        v = ggml_reshape_3d(c, v, hd, hp.n_head_kv, n_tok);
        if (hp.qk_norm == Hparams::kPerHead) {                               // Qwen3: per head
            q = ggml_mul(c, ggml_rms_norm(c, q, hp.rms_eps), L.q_norm);
            k = ggml_mul(c, ggml_rms_norm(c, k, hp.rms_eps), L.k_norm);
        }
        static const bool atrace = std::getenv("TIERLM_TRACE") != nullptr;   // (TIERLM_TRACE: the attention's own steps too)
        auto atr = [&](ggml_tensor* t, const char* what) { if (atrace && t) ggml_format_name(t, "tr:%s-%d", what, L.index); return t; };
        atr(v, "attn_v"); atr(q, "attn_qn");
        const int mode = hp.rope_neox ? GGML_ROPE_TYPE_NEOX : 0;
        ggml_tensor* ff = g.rope_ff ? g.rope_ff : rope_freqs_;           // YaRN (computed) or Llama 3.1 factors (file)
        if (L.rope) {                                                        // (Flint's full-attention layers: no positions)
            if (g.mrope) {                                                   // images: 3-part positions (interleaved)
                int sec[4] = { hp.mrope_sections[0], hp.mrope_sections[1], hp.mrope_sections[2], hp.mrope_sections[3] };
                q = ggml_rope_multi(c, q, g.pos, ff, hp.n_rot, sec, GGML_ROPE_TYPE_IMROPE, hp.n_ctx, hp.rope_base, hp.rope_scale, 0.0f, hp.rope_attn_factor, 32.0f, 1.0f);
                k = ggml_rope_multi(c, k, g.pos, ff, hp.n_rot, sec, GGML_ROPE_TYPE_IMROPE, hp.n_ctx, hp.rope_base, hp.rope_scale, 0.0f, hp.rope_attn_factor, 32.0f, 1.0f);
            } else {
                q = ggml_rope_ext(c, q, g.pos, ff, hp.n_rot, mode, hp.n_ctx, rbase, rscale, 0.0f, hp.rope_attn_factor, 32.0f, 1.0f);
                k = ggml_rope_ext(c, k, g.pos, ff, hp.n_rot, mode, hp.n_ctx, rbase, rscale, 0.0f, hp.rope_attn_factor, 32.0f, 1.0f);
            }
            atr(q, g.mrope ? "attn_qr_m" : "attn_qr");
        }

        // Write this batch's keys/values into the cache at their cells (g.cells; for one conversation alone, its
        // positions n_past, n_past + 1, ...).
        // Written by index rather than into a view at n_past, so the graph is the same from one token to the
        // next (CUDA graphs can replay it). Added to the graph first, so they run before the attention below.
        const size_t knb1 = L.k_cache->nb[1], knb2 = L.k_cache->nb[2];
        const size_t vnb1 = L.v_cache->nb[1], vnb2 = L.v_cache->nb[2];
        ggml_tensor* krows = ggml_reshape_2d(c, L.k_cache, hd * hp.n_head_kv, L.k_cache->ne[2]);
        ggml_tensor* vrows = ggml_reshape_2d(c, L.v_cache, hd * hp.n_head_kv, L.v_cache->ne[2]);
        ggml_tensor* where = ringed(L) ? g.cells_swa                        // (sliding-window layers with rings: their slots)
                           : g.cells ? g.cells : g.pos;                      // (the MTP block's cache: by position)
        // (TIERLM_KV_RAM: the cache is in RAM, so the writes into it and the attention over it run on the CPU; the
        // scheduler copies this batch's keys, values and queries over and the attention's result back)
        // A big prompt batch instead leaves them to the scheduler, which runs the attention on the card and copies the
        // cache over and the new rows back, as for a RAM layer's lent work: attention over a long prompt is the CPU's
        // slowest step.
        static const int kv_lend_min = [] { const char* e = getenv("GGML_OP_OFFLOAD_MIN_BATCH"); return std::max(32, e ? atoi(e) : 32); }();
        const bool kv_cpu = !kv_stream_ && L.index < (int)kv_ram_.size() && kv_ram_[L.index] && main_ != cpu_ &&
                            n_tok < std::max(kv_lend_min, cold_offload_min_);
        ggml_tensor* kset = ggml_set_rows(c, krows, ggml_reshape_2d(c, k, hd * hp.n_head_kv, n_tok), where);
        ggml_tensor* vset = ggml_set_rows(c, vrows, ggml_reshape_2d(c, v, hd * hp.n_head_kv, n_tok), where);
        if (kv_cpu) { g.cpu_ops.push_back(kset); g.cpu_ops.push_back(vset); }
        ggml_build_forward_expand(g.gf, kset);
        ggml_build_forward_expand(g.gf, vset);
        const int n_at = ringed(L) ? (int)g.mask_swa->ne[0] : n_kv;
        ggml_tensor* kall = ggml_view_3d(c, L.k_cache, hd, hp.n_head_kv, n_at, knb1, knb2, 0);   // all tokens so far, padded
        ggml_tensor* vall = ggml_view_3d(c, L.v_cache, hd, hp.n_head_kv, n_at, vnb1, vnb2, 0);

        ggml_tensor* Q = ggml_permute(c, q, 0, 2, 1, 3);                     // [hd, n_tok, n_head]
        ggml_tensor* K = ggml_permute(c, kall, 0, 2, 1, 3);                  // [hd, n_kv, n_head_kv]
        ggml_tensor* o;
        ggml_tensor* mask = L.swa ? g.mask_swa : g.mask;                     // sliding-window layers see the last n_swa tokens
        if (L.idx_k) {
            // QSA (Flash-Next): the indexer's keys for this batch are kept (read after the step); a query further than
            // the budget from its conversation's start attends only to the blocks the indexer ranks highest (the
            // mask is made on the CPU, see Model::qsa_mask). Within the budget it is plain attention.
            ggml_tensor* kr = ggml_mul_mat(c, L.idx_k, h);                   // [qsa_dim, n_tok]
            ggml_set_output(kr);
            ggml_build_forward_expand(g.gf, kr);
            g.qsa_k.push_back({L.qsa, kr});
            // ... and in the layer's own cache of them, by cell (where the GPU makes the masks from)
            ggml_tensor* kc = L.qsa_kc ? ggml_set_rows(c, L.qsa_kc, kr, where) : nullptr;
            if (kc) ggml_build_forward_expand(g.gf, kc);
            if (qsa_long_) {
                ggml_tensor* qr = ggml_mul_mat(c, L.idx_q, h);               // [qsa_heads * qsa_dim, n_tok]
                if (g.qsa_clast && kc) mask = qsa_mask_gpu(c, g, L, kc, qr, mask, n_tok);
                else {
                    mask = ggml_map_custom3(c, mask, qr, kr, qsa_op, GGML_N_TASKS_MAX, (void*)&qsa_calls_[L.qsa]);
                    g.cpu_ops.push_back(mask);
                }
            }
        }
        const bool streamed = kv_stream_ && L.index < (int)kv_ram_.size() && kv_ram_[L.index];
        const int piece = kv_chunk_rows(n_tok, n_at);
        if (flash_attn_ && !g.mask_pieces.empty() && piece == g.mask_piece_rows && mask == g.mask && piece > 0 && n_at > piece && !L.idx_k && !L.sinks &&
            hp.attn_softcap == 0 && !ringed(L) && (kv_stream_ || std::getenv("TIERLM_KV_CHUNK"))) {
            // (with split context memory, the layers whose keys and values stay on the card go in pieces too from 128K
            // rows: ggml's attention turns an 8-bit cache into 16-bit copies of all of it for a check of 3 or more
            // tokens, 2.1 GB a layer at 4 x 128K, which kept 4 x 256K off the card on an RTX 5090. Their pieces combine
            // on the card: nothing to copy, so no reason to split the graph.)
            // Attention in pieces of the cache. Each piece: flash attention over its rows, and the log of its scores'
            // softmax sum (log-sum-exp), from the scores and their softmax p as sum(p * s) - sum(p * log p). Two
            // results combine exactly: o = w o1 + (1 - w) o2 with w = sigmoid(l1 - l2), l = max + log(1 + e^-|l1 - l2|).
            // For a layer streamed from RAM whose context is too much to have on the card at once (kKvStageWhole: 4
            // connections x 256K, 2.28 GB a layer, times about 3 with the 16-bit copies of a prompt step) the combining
            // runs on the CPU: that splits the graph between pieces, so the card copies one piece at a time into the
            // same space.
            ggml_tensor *acc = nullptr, *lse = nullptr;
            const bool cut = streamed && (uint64_t)n_at * (knb2 + vnb2) > kKvStageWhole;   // (see kKvStageWhole)
            for (int r0 = 0, pk = 0; r0 < n_at; r0 += piece, ++pk) {
                const int rows = std::min(piece, n_at - r0);
                ggml_tensor* mc = g.mask_pieces[(size_t)pk];                                          // [rows, n_tok]
                ggml_tensor* Kc = ggml_permute(c, ggml_view_3d(c, L.k_cache, hd, hp.n_head_kv, rows, knb1, knb2, (size_t)r0 * knb2), 0, 2, 1, 3);
                ggml_tensor* Vc = ggml_permute(c, ggml_view_3d(c, L.v_cache, hd, hp.n_head_kv, rows, vnb1, vnb2, (size_t)r0 * vnb2), 0, 2, 1, 3);
                ggml_tensor* oc = ggml_flash_attn_ext(c, Q, Kc, Vc, mc, scale, 0.0f, 0.0f);          // [hd, n_head, n_tok]
                // the piece's log-sum-exp, [1, n_head, n_tok]
                ggml_tensor* kq = ggml_mul_mat(c, Kc, Q);                                            // [rows, n_tok, n_head]
                ggml_tensor* kqs = ggml_scale(c, kq, scale);
                ggml_tensor* mf = ggml_cast(c, mc, GGML_TYPE_F32);
                ggml_tensor* s = ggml_add(c, kqs, mf);
                ggml_tensor* p = ggml_soft_max(c, s);
                ggml_tensor* ps = ggml_mul(c, p, s);
                ggml_tensor* pe = ggml_scale_bias(c, p, 1.0f, 1e-30f);
                ggml_tensor* lp = ggml_log(c, pe);
                ggml_tensor* plp = ggml_mul(c, p, lp);
                ggml_tensor* s1 = ggml_sum_rows(c, ps);
                ggml_tensor* s2 = ggml_sum_rows(c, plp);
                ggml_tensor* ld = ggml_sub(c, s1, s2);
                ggml_tensor* lc = ggml_cont(c, ggml_permute(c, ld, 0, 2, 1, 3));                      // [1, n_head, n_tok]
                // A streamed layer's pieces are worked out on the card, said outright: their keys and values are
                // views of RAM, and between two combining steps pinned to the CPU nothing else tells the scheduler
                // so. Left to it, the scores of every piece went to the CPU (a 672-token step at 131,072 rows on an
                // RTX 5090: minutes, where the card takes a moment).
                if (streamed)
                    for (ggml_tensor* t : {oc, kq, kqs, mf, s, p, ps, pe, lp, plp, s1, s2, ld, lc}) g.gpu_ops.push_back(t);
                if (!acc) { acc = oc; lse = lc; continue; }
                ggml_tensor* d = ggml_sub(c, lc, lse);
                ggml_tensor* w = ggml_sigmoid(c, d);
                ggml_tensor* ad = ggml_abs(c, d);
                ggml_tensor* o2 = ggml_add(c, acc, ggml_mul(c, ggml_sub(c, oc, acc), w));
                ggml_tensor* l2 = ggml_add(c, ggml_scale(c, ggml_add(c, ggml_add(c, lse, lc), ad), 0.5f),
                                           ggml_log(c, ggml_scale_bias(c, ggml_exp(c, ggml_scale(c, ad, -1.0f)), 1.0f, 1.0f)));
                if (cut)
                    for (ggml_tensor* t : {d, w, ad, o2, l2}) g.cpu_ops.push_back(t);
                acc = o2; lse = l2;
            }
            o = acc;
        } else if (flash_attn_) {
            ggml_tensor* V = ggml_permute(c, vall, 0, 2, 1, 3);              // [hd, n_kv, n_head_kv], no copy
            o = ggml_flash_attn_ext(c, Q, K, V, mask, scale, 0.0f, hp.attn_softcap);   // [hd, n_head, n_tok]
            if (L.sinks) ggml_flash_attn_ext_add_sinks(o, L.sinks);          // gpt-oss: one more score per head, never attended to
            if (kv_cpu) g.cpu_ops.push_back(o);
            // QSA: past the budget a query sees the budget's worth of whole blocks and its own unfinished block, nothing
            // else. Told so, the GPU's attention gathers just those keys and values instead of going through the whole
            // cache behind the mask (ggml's sparse attention; it decides by sizes whether that pays: from about 16K
            // tokens of context for a check of 4). The sum is the same. Not for steps of 5 to 23 tokens: up to 4
            // queries each gather their own, more share one gather a tile of 8, and that loses to the mask until there
            // are several tiles (tierlm-attn-check on an RTX 5090, a q8_0 cache of 72K positions, per layer: 4 tokens
            // 0.28 ms told / 0.30 behind the mask, 7 tokens 0.52 / 0.34, 9 tokens 0.55 / 0.41, 24 tokens 0.55 / 0.58,
            // 256 tokens 2.2 / 4.5; at 256K positions 7 tokens 1.60 / 1.09). TIERLM_QSA_SPARSE=0: never told (as
            // before 0.9.4), 1: always.
            static const int qsa_sparse = std::getenv("TIERLM_QSA_SPARSE") ? std::atoi(std::getenv("TIERLM_QSA_SPARSE")) : -1;
            const int64_t nq = Q->ne[1];
            if (L.idx_k && qsa_long_ && L.qsa >= 0 && (qsa_sparse > 0 || (qsa_sparse < 0 && (nq <= 4 || nq >= 24))))
                ggml_flash_attn_ext_set_n_kv_max(o, hp.qsa_budget + qsa_[L.qsa].ratio);
        } else {
            ggml_tensor* kq = ggml_mul_mat(c, K, Q);                         // [n_kv, n_tok, n_head]
            float sm_scale = scale;
            if (hp.attn_softcap > 0) {                                       // cap tanh(scale qk / cap), then softmax
                kq = ggml_scale(c, ggml_tanh(c, ggml_scale(c, kq, scale / hp.attn_softcap)), hp.attn_softcap);
                sm_scale = 1.0f;
            }
            if (mask) {
                kq = ggml_soft_max_ext(c, kq, mask, sm_scale, 0.0f);         // mask: causal (and window)
                if (L.sinks) ggml_soft_max_add_sinks(kq, L.sinks);
            } else {
                kq = ggml_scale(c, kq, sm_scale);
                kq = ggml_diag_mask_inf(c, kq, n_past);                      // causal: no peeking ahead
                kq = ggml_soft_max(c, kq);
            }
            ggml_tensor* V = ggml_cont(c, ggml_permute(c, vall, 1, 2, 0, 3));   // [n_kv, hd, n_head_kv]
            o = ggml_mul_mat(c, V, kq);                                      // [hd, n_tok, n_head]
            if (kv_cpu) for (ggml_tensor* t : {kq, V, o}) g.cpu_ops.push_back(t);   // (the scores' steps follow kq)
            o = ggml_cont(c, ggml_permute(c, o, 0, 2, 1, 3));                // [hd, n_head, n_tok]
        }
        o = ggml_reshape_2d(c, o, hd * hp.n_head, n_tok);
        if (qg) {                                                            // output gate (Qwen3.5)
            ggml_tensor* gate = ggml_cont_2d(c, ggml_view_3d(c, qg, hd, hp.n_head, n_tok, 2 * hd * ggml_element_size(qg),
                                                             2 * hd * hp.n_head * ggml_element_size(qg), hd * ggml_element_size(qg)),
                                             hd * hp.n_head, n_tok);
            o = ggml_mul(c, o, ggml_sigmoid(c, gate));
        }
        atr(o, "attn_o");
        o = ggml_mul_mat(c, L.wo, o);
        return L.bo ? ggml_add(c, o, L.bo) : o;
}

} // namespace tierlm
