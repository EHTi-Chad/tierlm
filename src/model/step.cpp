// src/model/step.cpp: part of tierlm::Model, cut from src/model.cpp (S0, rebuild/contracts/SPLIT_PLAN.md).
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
#include "../gap_clock.h"
#include "model.h"
#include "gguf_split.h"
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "backends.h"
#include "card_mem.h"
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
#ifdef TIERLM_NEW_ENGINE
#include "core/registry.h"
#include "core/tensor_table.h"
#endif

namespace tierlm {

#ifdef TIERLM_NEW_ENGINE
// (N0, new engine) Model::step asks the family registry first. TIERLM_NEW_ENGINE=0: never (today's path only).
static bool new_engine_wanted() {
    static const bool on = !(std::getenv("TIERLM_NEW_ENGINE") && !std::strcmp(std::getenv("TIERLM_NEW_ENGINE"), "0"));
    return on;
}
// The TensorTable adapter's input: today's placed weights, one TensorDesc each, in the order the loader made them.
// Homes at the tensor level only (a buffer the CPU can read: RAM; another buffer: the card; none: not placed).
static void placed_tensors(const TensorTab& w, tlm::PlacedTensorTable& out) {
    out.clear();
    for (ggml_tensor* t : w) {
        tlm::TensorDesc d;
        d.name = tmem::name(t);
        d.n_dims = ggml_n_dims(t);
        for (int i = 0; i < 4; ++i) { d.ne[i] = t->ne[i]; d.nb[i] = t->nb[i]; }
        d.file_type = d.type = (tlm::Type)t->type;              // ggml's type numbers are the GGUF file's
        d.bytes = tmem::bytes(t);
        if (t->buffer && tmem::place_is_host(t->buffer)) { d.home = tlm::Home::Ram; d.host = t->data; }
        else if (t->buffer) { d.home = tlm::Home::Vram; d.device = 0; d.dev = t->data; }
        else d.home = tlm::Home::Ssd;
        (void)out.add(std::move(d));
    }
}
#endif

// Long prompts are processed in batches of up to batch_ tokens (batch_at), which bounds the memory a single graph needs.
std::vector<float> Model::eval(const std::vector<int32_t>& ids, int n_threads, std::vector<int32_t>* routing) {
    if (ids.empty()) return {};
    if (n_past_ + (int)ids.size() > max_ctx_) throw std::runtime_error("context full (" + std::to_string(max_ctx_) + " tokens)");
    if (routing) routing->clear();
    std::vector<float> lg;
    std::vector<int32_t> part;
    for (size_t off = 0; off < ids.size(); ) {
        const size_t n = std::min<size_t>((size_t)batch_at(n_past_), ids.size() - off);
        lg = eval_batch(ids.data() + off, (int)n, n_threads, routing ? &part : nullptr);
        if (routing) routing->insert(routing->end(), part.begin(), part.end());
        off += n;
    }
    return lg;
}

std::vector<float> Model::eval_batch(const int32_t* ids, int n_tok, int n_threads, std::vector<int32_t>* routing) {
    return eval_ex(ids, n_tok, n_threads, 1, false, 1, routing).logits;
}

void Model::release_pending() {
    if (pending_) { if (!((Graph*)pending_)->kept) ggml_free(((Graph*)pending_)->ctx); delete (Graph*)pending_; pending_ = nullptr; }
}

// Copies between tensors, all done when this returns. ggml_backend_tensor_copy waits for each copy on its own (CUDA:
// a cudaStreamSynchronize per copy), and a check whose guesses weren't all kept rolls back every DeltaNet layer's
// memory and convolution inputs (Flash-Next: about a hundred tensors), as does guessing with the model itself
// before and after its guesses: each one a round trip to the card. Copies on one CUDA card, both tensors in its
// memory, are queued on the card's stream instead (behind the step that wrote them, ahead of the next) and waited
// for once. Anything else (Vulkan, the CPU, two cards) is copied as before. TIERLM_COPY_SYNC=1: as before.
void Model::copy_many(const std::vector<std::pair<const ggml_tensor*, ggml_tensor*>>& cp) {
    static const bool each = std::getenv("TIERLM_COPY_SYNC") && std::strcmp(std::getenv("TIERLM_COPY_SYNC"), "0") != 0;
    auto cuda_of = [&](const ggml_tensor* t) -> ggml_backend_t {   // the CUDA backend whose memory holds t, if any
        ggml_backend_buffer_t b = t->view_src ? t->view_src->buffer : t->buffer;
        if (!b || tmem::place_is_host(b)) return nullptr;
        ggml_backend_dev_t d = tmem::kind_device(tmem::place_kind(b));
        for (ggml_backend_t g : gpus_)
            if (tmem::queue_device(g) == d) return cuda_like(tmem::queue_name(g)) ? g : nullptr;
        return nullptr;
    };
    if (!each && gpus_.size() == 1) {                              // (what ggml's graph still has queued on the card comes first)
        tmem::queue_wait(gpus_[0]);
        if (card_copy_many(cp)) return;
    }
    std::vector<ggml_backend_t> used;
    for (const auto& [src, dst] : cp) {
        ggml_backend_t b = each ? nullptr : cuda_of(src);
        if (b && cuda_of(dst) == b) {
            ggml_backend_tensor_copy_async(b, b, src, dst);
            if (std::find(used.begin(), used.end(), b) == used.end()) used.push_back(b);
        } else ggml_backend_tensor_copy(src, dst);
    }
    for (ggml_backend_t b : used) tmem::queue_wait(b);
}

void Model::accept(int n_keep) {
    if (tlm_pending_n_ > 0) {                                     // (engine, TIERLM_ENGINE=2) its check: it advances its own state
        const int n = tlm_pending_n_, d = n - n_keep;
        tlm_pending_n_ = 0;
        std::lock_guard<std::recursive_mutex> dev_lock(device_mutex());
        const bool done = tlm_pending_committed_;                  // (accepted on the card: the engine advanced already)
        tlm_pending_committed_ = false;
        if (!done && tlm_accept_(tlm_, n_keep) != 0) {
            const std::string why = tlm_err_(tlm_);
            engine_free();
            tlm_on_ = false;
            throw std::runtime_error("the new engine's accept failed (" + why + "); it is off from now on");
        }
        if (d > 0) { n_past_ -= d; free_cells_from(0, n_past_); }
        return;
    }
    if (!pending_) return;
    engine_settle();
    Graph& g = *(Graph*)pending_;
    const int d = g.n_tok - n_keep;                               // tokens to drop
    std::lock_guard<std::recursive_mutex> dev_lock(device_mutex());
    if (d > 0) {
        // (checked before anything is rewound, so a refusal leaves the state whole)
        for (auto& [li, rb] : g.rollback) if (d >= (int)rb.size()) throw std::runtime_error("speculative rollback deeper than its snapshots");
        for (auto& [li, rb] : g.ple_rollback) if (d >= (int)rb.size()) throw std::runtime_error("speculative rollback deeper than its snapshots");
        for (auto& [st, rb] : g.ink_rollback) if (d >= (int)rb.size()) throw std::runtime_error("speculative rollback deeper than its snapshots");
        n_past_ -= d;                                             // attention layers: just forget their keys/values
        free_cells_from(0, n_past_);
        std::vector<std::pair<const ggml_tensor*, ggml_tensor*>> cp;
        for (auto& [li, rb] : g.rollback) {                       // DeltaNet layers: restore the memory d tokens back
            Layer& L = li < hp_.n_layer ? layers_[li] : loop_slots_[li - hp_.n_layer];   // (a loop's later passes after the layers)
            cp.push_back({rb[d].first, L.ssm_state_t});
            cp.push_back({rb[d].second, L.conv_state});
        }
        for (auto& [li, rb] : g.ple_rollback) cp.push_back({rb[d], layers_[li].ple_states[0]});   // Flash-Next's PLE convolutions: their kept inputs too
        for (auto& [st, rb] : g.ink_rollback) cp.push_back({rb[d], st});   // Inkling 2's convolutions: likewise
        copy_many(cp);
    }
    release_pending();
}

Model::EvalOut Model::eval_ex(const int32_t* ids, int n_tok, int n_threads, int n_logits, bool want_hidden, int snapshots,
                              std::vector<int32_t>* routing) {
    std::lock_guard<std::recursive_mutex> dev_lock(device_mutex());   // another loaded model waits for this step
    release_pending();                                            // an unanswered check counts as fully accepted
    return step(ids, n_tok, n_threads, n_logits, want_hidden, snapshots, routing, nullptr);
}

std::vector<std::vector<float>> Model::eval_seqs(const std::vector<SeqInput>& in, int n_threads, std::vector<int32_t>* routing,
                                                 std::vector<std::vector<float>>* spare) {
    std::lock_guard<std::recursive_mutex> dev_lock(device_mutex());
    release_pending();
    std::vector<std::vector<float>> out(in.size());
    if (routing) routing->clear();
    size_t need = 0;
    for (const SeqInput& x : in) {
        if (x.seq < 0 || x.seq >= n_seq_max()) throw std::runtime_error("no such conversation: " + std::to_string(x.seq));
        need += x.ids.size();
    }
    if ((int)need > n_free_) throw std::runtime_error("context full (" + std::to_string(max_ctx_) + " tokens, shared by all conversations)");
    // Packed into batches of at most batch_ tokens; a long input is spread over several, and its logits come
    // from the batch holding its last token.
    std::vector<size_t> done(in.size(), 0);
    std::vector<int32_t> part;
    for (;;) {
        std::vector<int32_t> ids;
        std::vector<SeqGroup> groups;
        std::vector<int> which;
        const int most = batch_at(cells_end());                    // (fewer at a time when the cache is long)
        for (size_t i = 0; i < in.size() && (int)ids.size() < most; ++i) {
            const size_t left = in[i].ids.size() - done[i];
            if (!left) continue;
            const int n = (int)std::min<size_t>(left, (size_t)(most - (int)ids.size()));
            ids.insert(ids.end(), in[i].ids.begin() + done[i], in[i].ids.begin() + done[i] + n);
            groups.push_back({in[i].seq, n});
            which.push_back((int)i);
            done[i] += n;
        }
        if (ids.empty()) break;
        EvalOut r = step(ids.data(), (int)ids.size(), n_threads, 1, false, 1, routing ? &part : nullptr, &groups);
        if (routing) routing->insert(routing->end(), part.begin(), part.end());
        const size_t V = (size_t)hp_.n_vocab;
        for (size_t k = 0; k < which.size(); ++k)
            if (done[which[k]] == in[which[k]].ids.size()) {
                if (spare && !spare->empty()) { out[which[k]] = std::move(spare->back()); spare->pop_back(); }
                out[which[k]].assign(r.logits.begin() + k * V, r.logits.begin() + (k + 1) * V);
            }
        if (seq_region_) seq_lg_ = std::move(r.logits);            // (for the next step, see engine_shared)
    }
    return out;
}

// The graphs kept placed on the main scheduler (a reply's one-token graph, the check's): gone when another graph is
// about to be built and placed there.
void Model::drop_reuse() {
    if (reuse_.ctx) ggml_free(reuse_.ctx);
    reuse_ = Graph();
    if (check_main_) drop_plan(check_);
}

void Model::drop_plan(Plan& p) {
    if (!p.g.ctx) return;
    if (pending_ && ((Graph*)pending_)->ctx == p.g.ctx) { delete (Graph*)pending_; pending_ = nullptr; }   // (it was this graph)
    ggml_free(p.g.ctx);
    p.g = Graph();
}

void Model::drop_plans() { drop_reuse(); drop_plan(check_); drop_plan(mtp1_); drop_plan(mtpk_); }

// After a step: its tokens and positions are now the conversations' (the n-gram history, the rotary positions, the next
// position), QSA's whole blocks are made, and the count of tokens in the first conversation.
void Model::step_done(const int32_t* ids, int n_tok, const std::vector<int>& tok_seq, const std::vector<int>& tok_pos,
                      const std::vector<std::array<int, 3>>& rope) {
    const Hparams& hp = hp_;
    if (hp.any_ple())                                             // Flash-Next: the tokens, for later n-grams
        for (int t = 0; t < n_tok; ++t) {
            auto& v = seq_tok_[tok_seq[t]];
            if ((int)v.size() != tok_pos[t]) v.resize(tok_pos[t]);
            v.push_back(is_image_id(ids[t]) ? (hp.ple_image_tok >= 0 ? hp.ple_image_tok : hp.ngram.eos) : ids[t]);
        }
    for (int t = 0; t < n_tok; ++t) {                            // the positions are now part of the conversations
        auto& r = seq_rope_[tok_seq[t]];
        if ((int)r.size() != tok_pos[t]) r.resize(tok_pos[t]);
        r.push_back(rope[t]);
        const auto& p = rope[t];
        seq_next_[tok_seq[t]] = std::max(seq_next_[tok_seq[t]], is_image_id(ids[t]) ? seq_next_[tok_seq[t]] : p[0] + 1);
    }
    for (int t = 0; t < n_tok; ++t)
        if (is_image_id(ids[t])) { const ImageRec* im = image_of(ids[t]); seq_next_[tok_seq[t]] = std::max(seq_next_[tok_seq[t]], rope[t][0] + std::max(im->rows, im->cols)); }
    qsa_make_blocks();                                             // (after the positions above, which they need)
    n_past_ = seq_past(0);
}

Model::EvalOut Model::step(const int32_t* ids, int n_tok, int n_threads, int n_logits, bool want_hidden, int snapshots,
                           std::vector<int32_t>* routing, const std::vector<SeqGroup>* groups) {
    const Hparams& hp = hp_;
    using clk = std::chrono::steady_clock;
    auto ms = [](clk::time_point a, clk::time_point b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
    auto t0 = clk::now();
    // Each token's conversation and position, and a cache cell for it.
    std::vector<int> tok_seq, tok_pos, cells;
    tok_seq.reserve(n_tok); tok_pos.reserve(n_tok); cells.reserve(n_tok);
    std::vector<std::pair<int, int>> undo;                        // (conversation, tokens before) if this step fails
    struct Undo {                                                 // on an exception: give the cells back
        Model& m; std::vector<std::pair<int, int>>& u; bool on = true;
        ~Undo() { if (on) for (auto [s, n] : u) m.free_cells_from(s, n); }
    } undo_guard{*this, undo};
    {
        const SeqGroup one{0, n_tok};
        const std::vector<SeqGroup> single(1, one);
        for (const SeqGroup& gr : groups ? *groups : single) {
            undo.push_back({gr.seq, seq_past(gr.seq)});
            const int p0 = seq_past(gr.seq);
            std::vector<int> got;
            try { got = alloc_cells(gr.seq, gr.n); }
            catch (...) { for (auto [s, n] : undo) free_cells_from(s, n); throw; }
            for (int i = 0; i < gr.n; ++i) { tok_seq.push_back(gr.seq); tok_pos.push_back(p0 + i); cells.push_back(got[i]); }
        }
    }
    // Each token's rotary position. Text: the conversation's next position. An image's word: (start, start + row,
    // start + column), start being where the image began; after the image, text continues at
    // start + max(rows, cols). Without images that is the token's index, as before.
    std::vector<std::array<int, 3>> rope(n_tok);
    bool any_image = false;
    {
        std::map<int, int> next;                                  // per conversation in this step
        for (int t = 0; t < n_tok; ++t) {
            const int s = tok_seq[t];
            auto it = next.find(s);
            if (it == next.end()) it = next.emplace(s, seq_next_[s]).first;
            const int32_t id = ids[t];
            if (!is_image_id(id)) { rope[t] = {it->second, it->second, it->second}; it->second++; continue; }
            const ImageRec* im = image_of(id);
            if (!im) throw std::runtime_error("an image this conversation refers to is no longer known; send it again");
            if (!hp.mrope) throw std::runtime_error("this model doesn't read images");
            any_image = true;
            const int k = id - im->first, row = k / im->cols, col = k % im->cols;
            // the image's start: this word's own position if it is the first, else the first word's
            int start;
            if (k == 0) start = it->second;
            else {
                const int back = t - k;                           // the first word, in this step or earlier
                if (back >= 0 && tok_seq[back] == s) start = rope[back][0];
                else {
                    const int idx = tok_pos[t] - k;
                    if (idx < 0 || idx >= (int)seq_rope_[s].size()) throw std::runtime_error("an image's words arrived out of order");
                    start = seq_rope_[s][idx][0];
                }
            }
            rope[t] = {start, start + row, start + col};
            it->second = start + std::max(im->rows, im->cols);
        }
    }
    const int n_kv_end = cells_end(), n_kv = kv_span(n_kv_end);
    // Rings (see swa_R_): each token's slot, and the slots attention covers (each conversation's part up to the ring
    // or its length, in steps of 256 like the cache)
    std::vector<int32_t> swa_cells;
    int n_kv_swa = 0;
    if (swa_R_) {
        swa_cells.resize(n_tok);
        std::map<int, int> len;
        for (int t = 0; t < n_tok; ++t) {
            swa_cells[t] = tok_seq[t] * swa_R_ + tok_pos[t] % swa_R_;
            int& l = len[tok_seq[t]];
            l = std::max(l, tok_pos[t] + 1);
        }
        for (auto [sq, l] : len) n_kv_swa = std::max(n_kv_swa, sq * swa_R_ + std::min(swa_R_, l));
        n_kv_swa = std::min((n_kv_swa + 255) / 256 * 256, swa_R_ * n_seq_max());
    }
    std::vector<int32_t> live_routing;                            // live hot experts need the picks even if the caller doesn't
    if (!routing && !live_.empty() && !live_frozen_) routing = &live_routing;
    build_images_ = any_image; build_mrope_ = any_image;
    if (!qsa_.empty()) {                                          // QSA: who's who in this step, and is anyone past the budget
        qsa_batch_ = QsaBatch();
        qsa_long_ = false;
        int rmin = 1 << 30;
        for (const QsaLayer& Q : qsa_) rmin = std::min(rmin, Q.ratio);
        for (int t = 0; t < n_tok; ++t) {
            qsa_batch_.seq.push_back(tok_seq[t]); qsa_batch_.pos.push_back(tok_pos[t]); qsa_batch_.rope.push_back(rope[t]);
            qsa_batch_.at[{tok_seq[t], tok_pos[t]}] = t;
            if ((tok_pos[t] + 1) / rmin > hp.qsa_budget / rmin) qsa_long_ = true;
        }
        // The masks on the GPU (qsa_mask_gpu) for one conversation whose cells are its positions, when every indexed
        // layer has the same ratio, the cache span is whole blocks and the GPU's keys are all there (qsa_kc_ok_).
        // Images (3-part positions) and several conversations: on the CPU. TIERLM_QSA_CPU=1: always on the CPU.
        static const bool qsa_cpu = std::getenv("TIERLM_QSA_CPU") && std::strcmp(std::getenv("TIERLM_QSA_CPU"), "0") != 0;
        qsa_gpu_ = false;
        if (qsa_long_ && !qsa_cpu && qsa_kc_ok_ && !any_image && !groups) {
            const int R = qsa_[0].ratio;
            bool ok = n_kv % R == 0;
            for (const QsaLayer& Q : qsa_) ok = ok && Q.ratio == R;
            for (const Layer& L : layers_) if (L.idx_k && !L.qsa_kc) ok = false;
            for (int t = 0; ok && t < n_tok; ++t) ok = tok_seq[t] == 0 && cells[t] == tok_pos[t];
            if (ok && !seq_cells_.empty()) {
                const auto& sc = seq_cells_[0];
                const size_t n = std::min(sc.size(), (size_t)tok_pos[0]);
                int off = 0;                                     // (no early way out: the compiler does 8 or 16 at a time)
                for (int q = 0; q < (int)n; ++q) off |= sc[(size_t)q] ^ q;
                ok = off == 0;
            }
            qsa_gpu_ = ok;
            if (ok && !qsa_bk_ok_) { qsa_upload_blocks(); qsa_bk_ok_ = true; }   // (the whole blocks so far; this step adds its own)
            static bool told = false;
            if (!told) { told = true; std::fprintf(stderr, "QSA: sparse-attention masks made %s\n", ok ? "by the GPU" : "on the CPU"); }
        }
        if (!qsa_gpu_) qsa_bk_ok_ = false;                         // (this step's blocks don't reach the GPU's cache of them)
    }
    // Replies, one token at a time, make the same graph over and over: positions, cache cells and masks are inputs,
    // and the cache span grows in steps of 256. So it is built, placed and allocated once and then run again, until
    // something about it changes (any other graph, or a new span). Saves ~3 ms a token. TIERLM_REUSE=0: always build.
    static const bool reuse_on = !(std::getenv("TIERLM_REUSE") && !std::strcmp(std::getenv("TIERLM_REUSE"), "0")) &&
                                 !std::getenv("TIERLM_DUMP_SCHED");
    // (DeepSeek V4: its graph's inputs depend on the position, so it's built every step)
    if (hp.dsv4 && groups && groups->size() > 1) throw std::runtime_error("DeepSeek V4 runs one conversation at a time");
    const bool cacheable = reuse_on && n_tok == 1 && !groups && !any_image && snapshots <= 1 && !hp.dsv4;
    // A check of guesses (an undoable step): its graph stays placed on the main scheduler until another graph needs it
    // (a prompt batch; see Plan and check_main_), so check after check runs the same graph again.
    const bool plan = reuse_on && check_main_ && snapshots > 1 && !groups && !any_image && !hp.dsv4;
    const bool own_prompt = tlm_on_ && !any_image && !groups && n_tok > 16 &&
                            (own_prompts_ || (snapshots <= 1 && tok_seq[0] == 0 && cells[0] == tok_pos[0] && engine_reads_prompt(n_tok, tok_pos[0], n_logits)));   // (the new engine reads it: the lent experts stay)
    gap_tick("step: cells, positions, sparse attention");
    lend_before_step((pool_ && tlm_on_) || own_prompt || (groups && seq_region_ && tlm_on_) ? std::min(n_tok, 16) : n_tok);                                     // (0.9.13: see lend_)
    kv_ensure(n_kv);                                             // (0.9.13: the span this step reads, see kv_grow_)
    stream_on_ = !plan && !groups && stream_ready(n_tok);
#ifdef TIERLM_NEW_ENGINE
    // (N0) The new engine first: a family registered for this architecture would run the step here. No family is
    // registered yet, and the core it binds to (Backend, ContextPool, GraphCache) is not in this build, so a registered
    // family is only reported once and today's path below runs, unchanged.
    if (new_engine_wanted() && tlm::has_family(hp.arch)) {
        static bool told = false;
        if (!told) {
            told = true;
            tlm::PlacedTensorTable placed;
            placed_tensors(wt_, placed);
            std::fprintf(stderr, "engine: a new-engine family is registered for %s (%zu tensors placed), but its core is not "
                                 "built yet: today's path runs\n", hp.arch.c_str(), placed.count());
        }
    }
#endif
    if (tlm_on_ && (n_tok == 1 || (n_tok <= 16 && engine_takes_windows()) || (n_tok > 16 && (engine_takes_prompts() || (!groups && engine_reads_short(n_tok, any_image)))))) {   // (engine) a reply's word (or a window) by the token engine
        EvalOut res;
        struct RopeOf { Model& m; ~RopeOf() { m.step_rope_ = nullptr; } } rope_of{*this};
        step_rope_ = &rope; step_rope_pos_ = tok_pos[0];
        gap_tick("step: lending, context memory");
        if (engine_step(ids, n_tok, tok_pos[0], cells[0], tok_seq[0], any_image, snapshots, want_hidden, n_logits, groups, res)) {
            gap_tick("step: keeping keys");
            stream_on_ = false;
            // (the experts it picked, when some are in RAM: the VRAM ones then follow the conversation, and the busiest are
            // learned, as with ggml's graph; else none)
            const bool picks = routing && engine_picks(n_tok, *routing);
            if (routing && !picks) routing->assign((size_t)n_tok * (hp.is_moe() ? hp.n_layer : 0) * hp.n_expert_used, -1);
            if (picks) {
                // TIERLM_ENGINE_ROUTE_DUMP=file (developers): each step's picks, int16 [n_tok][n_layer][n_used] after int32 n_tok
                static FILE* const dump = [] { const char* e = std::getenv("TIERLM_ENGINE_ROUTE_DUMP"); return e ? std::fopen(e, "wb") : nullptr; }();
                if (dump) {
                    const int32_t nt = n_tok;
                    std::vector<int16_t> v(routing->begin(), routing->end());
                    std::fwrite(&nt, sizeof nt, 1, dump); std::fwrite(v.data(), sizeof(int16_t), v.size(), dump); std::fflush(dump);
                }
            }
            if (picks && !live_.empty() && !live_frozen_ && (n_tok <= 16 || prompt_whole_ || groups)) adapt_hot(*routing, n_tok);   // (a prompt's windows did it themselves)
            auto t5 = clk::now();
            stats_.calls++; stats_.tokens += n_tok;
            stats_.compute_ms += ms(t0, t5);
            undo_guard.on = false;
            lend_after_alloc(n_tok);                             // (experts in RAM: a few more into the VRAM left; the next step's maps follow)
            step_done(ids, n_tok, tok_seq, tok_pos, rope);
            return res;
        }
    }
    engine_settle();                                              // (the new engine's queued commit before ggml's graph)
    if (own_prompt || (groups && seq_region_)) lend_before_step(n_tok);                     // (refused after all: ggml's graph needs the room)
    tlm_bk_ok_ = false;                                          // (engine: this step's keys reach the GPU's cache raw)
    const ReuseKey key{n_kv, routing != nullptr, n_logits, qsa_long_, want_hidden, n_tok, snapshots, hot_only_, qsa_gpu_, n_kv_swa, loop_draft_};
    const bool reuse = plan ? check_.g.ctx && key == check_.key : cacheable && reuse_.ctx && key == reuse_key_;
    if (!sched_) sched_make();                                   // (loaded without one: see own_load_)
    ggml_backend_sched* const sc = sched_;
    Graph built;
    if (!reuse) {
        if (plan) { drop_plan(check_); drop_reuse(); }              // (the one-token graph was placed there too)
        swa_kv_build_ = n_kv_swa;
        try {
            built = hp.dsv4 ? build_dsv4(n_tok, tok_pos[0], routing != nullptr, n_logits, want_hidden, nullptr)
                            : build(n_tok, n_kv_end, routing != nullptr, n_logits, want_hidden, snapshots, groups, plan ? &check_mem(n_tok) : nullptr);
        } catch (...) { swa_kv_build_ = 0; throw; }
        swa_kv_build_ = 0;
        if (plan) { built.kept = true; check_.g = built; check_.key = key; }
    }
    Graph& g = plan ? check_.g : reuse ? reuse_ : built;
    build_images_ = build_mrope_ = false;
    g.n_tok = n_tok;
    auto t1 = clk::now();

    if (!reuse) {
        ggml_backend_sched_reset(sc);
        pin_cpu_layers(g, sc);
        if (!ggml_backend_sched_alloc_graph(sc, g.gf)) {
            if (plan) drop_plan(check_); else ggml_free(g.ctx);
            throw std::runtime_error("failed to allocate compute memory");
        }
    }
    lend_after_alloc(n_tok);                                     // (0.9.13: see lend_)
    auto t2 = clk::now();
    // TIERLM_PLAN_DIFF=1 (debugging): a check's graph laid out again should be, to the GPU, the graph it was the last
    // time at this size (the same tensors at the same places with the same inputs), or the GPU's recording of it is
    // made again. Says what differs, if anything.
    if (plan && !reuse && std::getenv("TIERLM_PLAN_DIFF")) {
        struct Sig { const void *node, *data, *buffer, *view_src; size_t view_offs; const void *src[4], *src_data[4]; int64_t ne[4]; int op; };
        static std::vector<Sig> last[10];
        std::vector<Sig> now((size_t)ggml_graph_n_nodes(g.gf));
        for (size_t i = 0; i < now.size(); ++i) {
            const ggml_tensor* t = ggml_graph_node(g.gf, (int)i);
            Sig& x = now[i];
            std::memset(&x, 0, sizeof(x));
            x.node = t; x.data = t->data; x.buffer = t->buffer; x.view_src = t->view_src; x.view_offs = t->view_offs; x.op = (int)t->op;
            for (int j = 0; j < 4; ++j) { x.src[j] = t->src[j]; x.src_data[j] = t->src[j] ? t->src[j]->data : nullptr; x.ne[j] = t->ne[j]; }
        }
        std::vector<Sig>& was = last[std::min(n_tok, 9)];
        if (!was.empty()) {
            int n_diff = 0;
            std::string first;
            const size_t n = std::min(was.size(), now.size());
            for (size_t i = 0; i < n; ++i) {
                const Sig &a = was[i], &b = now[i];
                if (!std::memcmp(&a, &b, sizeof(Sig))) continue;
                if (++n_diff > 4) continue;
                const ggml_tensor* t = ggml_graph_node(g.gf, (int)i);
                first += "\n    node " + std::to_string(i) + " " + ggml_op_name(t->op) + " '" + t->name + "':";
                if (a.node != b.node) first += " the tensor itself";
                if (a.op != b.op) first += " op";
                if (a.data != b.data) first += " its place (by " + std::to_string((long long)((const char*)b.data - (const char*)a.data)) + ")";
                if (a.buffer != b.buffer) first += " buffer";
                if (a.view_src != b.view_src || a.view_offs != b.view_offs) first += " view";
                for (int j = 0; j < 4; ++j) {
                    if (a.src[j] != b.src[j]) first += " src" + std::to_string(j);
                    if (a.src_data[j] != b.src_data[j]) first += " src" + std::to_string(j) + "'s place";
                    if (a.ne[j] != b.ne[j]) first += " ne" + std::to_string(j);
                }
            }
            std::fprintf(stderr, "plan diff: a check of %d tokens laid out again: %zu nodes (%zu before), %d differ%s\n", n_tok, now.size(),
                         was.size(), n_diff, first.c_str());
        }
        was.swap(now);
    }
    if (std::getenv("TIERLM_DUMP_SCHED") && n_tok == 1) {           // debugging: where the work switches device
        ggml_backend_t prev = nullptr;
        int layer = -1, shown = 0;
        for (int i = 0; i < ggml_graph_n_nodes(g.gf) && shown < 60; ++i) {
            ggml_tensor* t = ggml_graph_node(g.gf, i);
            if (t->op == GGML_OP_FLASH_ATTN_EXT || (t->op == GGML_OP_SOFT_MAX && !flash_attn_)) ++layer;
            ggml_backend_t b = ggml_backend_sched_get_tensor_backend(sc, t);
            if (b == prev) continue;
            prev = b;
            ++shown;
            std::string srcs;
            for (int s = 0; s < GGML_MAX_SRC && t->src[s]; ++s) {
                ggml_tensor* x = t->src[s];
                ggml_backend_buffer* buf = x->view_src ? x->view_src->buffer : x->buffer;
                srcs += std::string(" [") + ggml_op_desc(x) + (buf ? std::string(" in ") + tmem::place_name(buf) : "") + "]";
            }
            std::fprintf(stderr, "switch at node %4d (layer ~%d): %-14s -> %-8s inputs:%s\n", i, layer, ggml_op_desc(t),
                         b ? tmem::queue_name(b) : "?", srcs.c_str());
        }
        std::fprintf(stderr, "splits %d\n", ggml_backend_sched_get_n_splits(sc));
        // TIERLM_DUMP_SCHED=2: also every step of layers 1-4 (op, where it runs, shape), and the step count per device
        if (std::atoi(std::getenv("TIERLM_DUMP_SCHED")) >= 2) {
            std::map<std::string, int> per_dev, per_op;
            layer = -1;
            for (int i = 0; i < ggml_graph_n_nodes(g.gf); ++i) {
                ggml_tensor* t = ggml_graph_node(g.gf, i);
                if (t->op == GGML_OP_FLASH_ATTN_EXT || (t->op == GGML_OP_SOFT_MAX && !flash_attn_)) ++layer;
                ggml_backend_t b = ggml_backend_sched_get_tensor_backend(sc, t);
                const bool view = t->op == GGML_OP_VIEW || t->op == GGML_OP_RESHAPE || t->op == GGML_OP_PERMUTE || t->op == GGML_OP_TRANSPOSE || t->op == GGML_OP_NONE;
                const std::string dev = b ? tmem::queue_name(b) : "?";
                if (!view) { per_dev[dev]++; per_op[ggml_op_desc(t)]++; }
                if (i < 400)
                    std::fprintf(stderr, "node %4d %-8s %-16s %-28s %lld x %lld x %lld%s\n", i, dev.c_str(), ggml_op_desc(t), t->name,
                                 (long long)t->ne[0], (long long)t->ne[1], (long long)t->ne[2], view ? " (view)" : "");
            }
            for (const auto& [d, n] : per_dev) std::fprintf(stderr, "steps on %s: %d per token\n", d.c_str(), n);
            std::vector<std::pair<int, std::string>> kinds;                // (and of each kind, the most first)
            for (const auto& [o, n] : per_op) kinds.push_back({n, o});
            std::sort(kinds.rbegin(), kinds.rend());
            std::string line;
            for (const auto& [n, o] : kinds) line += " " + o + " " + std::to_string(n);
            std::fprintf(stderr, "steps by kind:%s\n", line.c_str());
        }
    }

    if (g.img) {                                                  // images: their words replace the embeddings
        std::vector<int32_t> tid(ids, ids + n_tok);
        std::vector<float> keep(n_tok, 1.0f), words((size_t)hp.n_embd * n_tok, 0.0f);
        for (int t = 0; t < n_tok; ++t) {
            if (!is_image_id(ids[t])) continue;
            const ImageRec* im = image_of(ids[t]);
            std::copy_n(im->words.data() + (size_t)(ids[t] - im->first) * hp.n_embd, hp.n_embd, words.data() + (size_t)t * hp.n_embd);
            tid[t] = 0; keep[t] = 0.0f;
        }
        tmem::write(g.inp, tid.data(), 0, sizeof(int32_t) * n_tok);
        tmem::write(g.keep, keep.data(), 0, sizeof(float) * n_tok);
        tmem::write(g.img, words.data(), 0, sizeof(float) * words.size());
    } else tmem::write(g.inp, ids, 0, sizeof(int32_t) * n_tok);
    {
        std::vector<int32_t> pos(g.mrope ? 4 * (size_t)n_tok : n_tok, 0);
        for (int t = 0; t < n_tok; ++t) {
            pos[t] = rope[t][0];
            if (g.mrope) { pos[n_tok + t] = rope[t][1]; pos[2 * n_tok + t] = rope[t][2]; }
        }
        // (Nemotron rotates no positions: nothing reads them, so the graph gave them no memory)
        if (g.pos->buffer) tmem::write(g.pos, pos.data(), 0, sizeof(int32_t) * pos.size());
    }
    if (g.cells->buffer) tmem::write(g.cells, cells.data(), 0, sizeof(int32_t) * n_tok);
    if (g.cells_swa && g.cells_swa->buffer) tmem::write(g.cells_swa, swa_cells.data(), 0, sizeof(int32_t) * n_tok);
    if (g.qsa_clast) {                                            // QSA on the GPU: the blocks this step touches, tokens' whole blocks
        // The blocks this step touches (the last one again where it touches fewer than the graph has places for): their
        // tokens' rows in the raw keys, the row each one's key is kept in (its last token's), their first tokens' positions.
        const int R = qsa_[0].ratio, nc = (int)g.qsa_clast->ne[0];
        const auto& sr = seq_rope_.empty() ? std::vector<std::array<int, 3>>() : seq_rope_[0];
        int rows_max = 1 << 30;
        for (const Layer& L : layers_) if (L.qsa_kc) rows_max = std::min(rows_max, (int)L.qsa_kc->ne[1]);
        const int b0 = tok_pos[0] / R, b1 = std::min((tok_pos[0] + n_tok - 1) / R, rows_max / R - 1);
        std::vector<int32_t> crow((size_t)nc * R), clast(nc), cpos(nc);
        for (int j = 0; j < nc; ++j) {
            const int b = std::min(b0 + j, b1), q = b * R;
            clast[j] = q + R - 1;
            for (int r = 0; r < R; ++r) crow[(size_t)j * R + r] = q + r;
            if (q < (int)sr.size() && q < tok_pos[0]) cpos[j] = sr[q][0];
            else if (q >= tok_pos[0] && q - tok_pos[0] < n_tok) cpos[j] = rope[q - tok_pos[0]][0];
            else cpos[j] = q;                                       // (not written yet: can't be seen)
        }
        std::vector<float> nb(n_tok);
        for (int t = 0; t < n_tok; ++t) nb[t] = (float)((tok_pos[t] + 1) / R);
        if (g.qsa_crow->buffer) tmem::write(g.qsa_crow, crow.data(), 0, sizeof(int32_t) * crow.size());
        if (g.qsa_clast->buffer) tmem::write(g.qsa_clast, clast.data(), 0, sizeof(int32_t) * nc);
        if (g.qsa_cpos->buffer) tmem::write(g.qsa_cpos, cpos.data(), 0, sizeof(int32_t) * nc);
        if (g.qsa_nb->buffer) tmem::write(g.qsa_nb, nb.data(), 0, sizeof(float) * n_tok);
    }
    if (g.zero_id && g.zero_id->buffer) { const int32_t z = 0; tmem::write(g.zero_id, &z, 0, sizeof z); }
    if (g.ngram) {                                                 // Flash-Next: each token's n-gram rows
        const int NH = hp.ngram.heads(), back = std::max(1, hp.ngram.ngram) - 1;
        std::vector<int32_t> rows((size_t)NH * n_tok);
        // Each conversation's last tokens, this step's included: an n-gram reads only the `back` tokens before its
        // own (copying the whole conversation each step was half a megabyte at 128K). `first`: the position of h[0].
        struct Tail { int first = 0; std::vector<int32_t> h; };
        std::map<int, Tail> hist;
        for (int t = 0; t < n_tok; ++t) {
            const int s = tok_seq[t];
            auto it = hist.find(s);
            if (it == hist.end()) {
                const auto& all = seq_tok_[s];
                const int have = (int)std::min((size_t)tok_pos[t], all.size()), from = std::max(0, have - back);
                it = hist.emplace(s, Tail{from, std::vector<int32_t>(all.begin() + from, all.begin() + have)}).first;
            }
            Tail& tl = it->second;
            if (tl.first + (int)tl.h.size() != tok_pos[t]) throw std::runtime_error("the n-gram history is out of step with the conversation");
            tl.h.push_back(is_image_id(ids[t]) ? (hp.ple_image_tok >= 0 ? hp.ple_image_tok : hp.ngram.eos) : ids[t]);
            // the n-gram of position p reads p - back .. p; rows() takes the start of the conversation for positions
            // before 0, so the window is given from its first real position on (the conversation's start, or `back` back)
            const int p = tok_pos[t], lo = std::max(0, p - back);
            hp.ngram.rows(tl.h.data() + (lo - tl.first), (int64_t)(p - lo), rows.data() + (size_t)t * NH);
        }
        tmem::write(g.ngram, rows.data(), 0, sizeof(int32_t) * rows.size());
        // The table on the SSD tier: ask the drive for every row this step reads, all at once, before the graph
        // gathers them one page fault after another (16 random reads a token; Flash-Next IQ3_XXS on a 5090 ran
        // 40% slower until the rows it uses were in the file cache).
        if (place_.ssd_ngram && ple_embd_->buffer && tmem::place_is_host(ple_embd_->buffer) && !std::getenv("TIERLM_NO_NGRAM_PREFETCH")) {
            std::vector<std::pair<const void*, size_t>> r;
            r.reserve(rows.size());
            for (int32_t id : rows) r.push_back({(const char*)ple_embd_->data + (size_t)id * ple_embd_->nb[1], ple_embd_->nb[1]});
            MappedFile::prefetch_many(r);
        }
    }
    if (!hp.dsv4) fill_masks(g, n_kv, tok_seq, tok_pos);
    if (g.out_idx) {                                               // each conversation's last token
        std::vector<int32_t> idx;
        int t = 0;
        for (const SeqGroup& gr : *groups) { t += gr.n; idx.push_back(t - 1); }
        tmem::write(g.out_idx, idx.data(), 0, sizeof(int32_t) * idx.size());
    }
    if (g.rope_ff) tmem::write(g.rope_ff, hp.rope_ff.data(), 0, sizeof(float) * hp.rope_ff.size());
    for (auto& [t, v] : g.in_i32) if (t->buffer) tmem::write(t, v.data(), 0, sizeof(int32_t) * v.size());
    for (auto& [t, v] : g.in_f32) if (t->buffer) tmem::write(t, v.data(), 0, sizeof(float) * v.size());
    set_n_threads(cpu_, n_threads);
    n_threads_last_ = n_threads;
    auto t3 = clk::now();

    // TIERLM_TRACE=1: each named result's size, sum, RMS and the last token's first numbers, as it's computed
    static const bool trace = std::getenv("TIERLM_TRACE") != nullptr;
    if (trace) {
        ggml_backend_sched_set_eval_callback(sc, [](ggml_tensor* t, bool ask, void*) -> bool {
            const char* n = tmem::name(t);
            const bool mine = std::strncmp(n, "tr:", 3) == 0 && !std::strchr(n, ' ');   // (not the views made from it)
            if (ask) return mine;
            if (!mine || t->type != GGML_TYPE_F32) return true;
            const int64_t ne = tmem::count(t);
            std::vector<float> v((size_t)ne);
            if (ggml_is_contiguous(t)) tmem::read(t, v.data(), 0, tmem::bytes(t));
            else return true;
            double s = 0, ss = 0;
            for (float f : v) { s += f; ss += (double)f * f; }
            const int64_t last = ne - t->ne[0];                    // the last column's first numbers
            std::fprintf(stderr, "trace %-16s [%lld,%lld,%lld] sum %.6g rms %.6g | last: %.5g %.5g %.5g %.5g\n", n + 3,
                         (long long)t->ne[0], (long long)t->ne[1], (long long)t->ne[2], s, std::sqrt(ss / std::max<int64_t>(1, ne)),
                         v[(size_t)last], v[(size_t)last + 1], v[(size_t)last + 2], v[(size_t)last + 3]);
            return true;
        }, nullptr);
    }
    // TIERLM_OPPROF=1 (developers): time per kind of step (op and device), each one waited for, so the totals are
    // slower than a real run but show what grows with the number of tokens in a step. Printed every 32 steps of a size.
    static const bool opprof = std::getenv("TIERLM_OPPROF") != nullptr;
    if (std::getenv("TIERLM_SHOW_ROUTER") && n_tok == 1) {              // (developers: the raw nodes from the first softmax on)
        static bool shown = false;
        for (int i = 0; i < ggml_graph_n_nodes(g.gf) && !shown; ++i)
            if (std::strcmp(ggml_op_desc(ggml_graph_node(g.gf, i)), std::getenv("TIERLM_SHOW_ROUTER")) == 0 ||
                (!std::strcmp(std::getenv("TIERLM_SHOW_ROUTER"), "1") && ggml_graph_node(g.gf, i)->op == GGML_OP_SOFT_MAX)) {
                shown = true;
                for (int j = i; j < i + 14 && j < ggml_graph_n_nodes(g.gf); ++j) {
                    ggml_tensor* t = ggml_graph_node(g.gf, j);
                    int s0 = -1, s1 = -1;
                    for (int k = i; k < j; ++k) { if (t->src[0] == ggml_graph_node(g.gf, k)) s0 = k - i; if (t->src[1] == ggml_graph_node(g.gf, k)) s1 = k - i; }
                    std::fprintf(stderr, "router node %d: %s (src0 = node %d, src1 = node %d)\n", j - i, ggml_op_desc(t), s0, s1);
                }
            }
    }
    struct OpProf { Model* m; ggml_backend_sched* sc; clk::time_point last; std::map<std::string, double>* acc; std::map<std::string, int>* n; };
    static std::map<int, std::pair<int, std::map<std::string, double>>> opstats;
    static std::map<int, std::map<std::string, int>> opcounts;   // (how many of each, per step)
    OpProf op_state{this, sc, clk::now(), &opstats[n_tok].second, &opcounts[n_tok]};
    if (opprof && !trace) {
        ggml_backend_sched_set_eval_callback(sc, [](ggml_tensor* t, bool ask, void* ud) -> bool {
            const bool view = t->op == GGML_OP_VIEW || t->op == GGML_OP_RESHAPE || t->op == GGML_OP_PERMUTE ||
                              t->op == GGML_OP_TRANSPOSE || t->op == GGML_OP_NONE;
            if (ask) return !view;
            auto* st = (OpProf*)ud;
            const auto now = clk::now();
            ggml_backend_t b = ggml_backend_sched_get_tensor_backend(st->sc, t);
            std::string key = std::string(b ? tmem::queue_name(b) : "?") + " " + ggml_op_desc(t);
            static const bool names = std::getenv("TIERLM_OPPROF_NAMES") != nullptr;   // (by tensor name, layer numbers taken out)
            if (names) { std::string nm; for (const char* c = t->name; *c; ++c) if (!(*c >= '0' && *c <= '9')) nm += *c; key += " [" + nm + "]"; }
            if (t->op == GGML_OP_MUL_MAT_ID || t->op == GGML_OP_MUL_MAT) key += std::string(" ") + tmem::type_name(t->src[0]->type);
            (*st->acc)[key] += std::chrono::duration<double, std::milli>(now - st->last).count();
            (*st->n)[key]++;
            static int seq = std::getenv("TIERLM_OPPROF_SEQ") ? std::atoi(std::getenv("TIERLM_OPPROF_SEQ")) : 0;   // (the first N ops, in order)
            if (seq > 0 && t->ne[1] == 1 + 0 * seq) {}
            if (seq > 0) { --seq; std::fprintf(stderr, "opseq %s %s [%lld,%lld,%lld] <- %s%s%s\n", ggml_op_desc(t), t->name, (long long)t->ne[0], (long long)t->ne[1], (long long)t->ne[2],
                                                t->src[0] ? ggml_op_desc(t->src[0]) : "", t->src[1] ? ", " : "", t->src[1] ? (t->src[1]->name[0] ? t->src[1]->name : ggml_op_desc(t->src[1])) : ""); }
            st->last = now;
            return true;
        }, &op_state);
    }
    // Streamed: the first two streamed layers' RAM experts are sent now; each time a layer's are done with (its mark),
    // the layer two on is sent into the slot it frees, and the card waits for the next one's before going on.
    struct StreamCb { Model* m; std::unordered_map<const ggml_tensor*, int> at; };
    StreamCb scb{this, {}};
    const bool streaming = stream_on_ && !g.stream_marks.empty() && !opprof && !trace;
    const auto t_stream = clk::now();
    if (streaming) {
        stream_sent_ = 0;
        for (auto [t, k] : g.stream_marks) scb.at[t] = k;
        stream_send(0);
        stream_send(1);
        ggml_backend_event_wait(gpus_[0], stream_.ev[0]);
        ggml_backend_sched_set_eval_callback(sc, [](ggml_tensor* t, bool ask, void* ud) -> bool {
            auto* sb = (StreamCb*)ud;
            auto it = sb->at.find(t);
            if (ask) return it != sb->at.end();
            if (it == sb->at.end()) return true;
            const int k = it->second;
            Model* m = sb->m;
            m->stream_send(k + 2);
            if (k + 1 < (int)m->stream_.visits.size()) ggml_backend_event_wait(m->gpus_[0], m->stream_.ev[(k + 1) % 2]);
            return true;
        }, &scb);
    }
    // (0.9.13) the mailbox: the worker answers this graph's posts, in order (see moe_worker.h)
    const bool mb_run = mb_worker_ && g.moe_jobs && !g.moe_jobs->jobs.empty();
    if (mb_run) {
        // (its pool is never kept to the fast cores: with "fast cores first", the main CPU pool's threads are, and
        // spinning there between its few CPU steps they took turns with the worker's on the same cores, a Windows
        // time slice at each of its waits: seconds a token at 8 threads. Reading experts from RAM gains nothing
        // from those cores anyway.)
        set_n_threads(mb_cpu_, n_threads, false);
        mb_worker_->begin(g.moe_jobs.get());
    }
    const bool computed = ggml_backend_sched_graph_compute(sc, g.gf) == GGML_STATUS_SUCCESS;
    if (mb_run) {
        if (computed) ggml_backend_sched_synchronize(sc);
        if (!mb_worker_->end(!computed) && computed) {
            std::fprintf(stderr, "mailbox: the CPU worker didn't answer in time: off from now on\n");
            mb_on_ = false;
            stream_on_ = false;
            if (!plan && !reuse) ggml_free(g.ctx);
            drop_plans();
            throw std::runtime_error("the experts' CPU worker didn't answer (the mailbox is now off: try again)");
        }
    }
    if (streaming) {
        ggml_backend_sched_set_eval_callback(sc, nullptr, nullptr);
        tmem::queue_wait(stream_.copy);
        movement_.stream_steps++;
        movement_.stream_bytes += stream_sent_;
        movement_.stream_ms += std::chrono::duration<double, std::milli>(clk::now() - t_stream).count();
    } else if (computed && g.lent_bytes > 0) {
        // Handed to the GPU by the scheduler (a RAM layer's work, or RAM experts outside the stream): counted as a
        // long prompt's data too, over the step's time (the copies run alongside the GPU's work)
        movement_.stream_steps++;
        movement_.stream_bytes += g.lent_bytes;
        movement_.stream_ms += std::chrono::duration<double, std::milli>(clk::now() - t_stream).count();
    }
    stream_on_ = false;
    if (!computed) {
        if (plan) drop_plan(check_); else if (reuse) drop_reuse(); else ggml_free(g.ctx);
        throw std::runtime_error("graph compute failed");
    }
    if (opprof && !trace) {
        ggml_backend_sched_set_eval_callback(sc, nullptr, nullptr);
        auto& [cnt, acc] = opstats[n_tok];
        if (++cnt == (n_tok > 16 ? 3 : 32)) {                      // (prompt batches are few: every 3)
            std::vector<std::pair<double, std::string>> v;
            double tot = 0;
            auto& nc = opcounts[n_tok];
            int ops = 0;
            for (auto& [k, ms] : acc) { v.push_back({ms / cnt, k}); tot += ms / cnt; ops += nc[k]; }
            std::sort(v.rbegin(), v.rend());
            std::fprintf(stderr, "opprof: %d-token steps, %.2f ms each, %d ops each (each step waited for):", n_tok, tot, ops / cnt);
            const size_t shown = std::getenv("TIERLM_OPPROF_ALL") ? v.size() : 14;
            for (size_t i = 0; i < v.size() && i < shown; ++i) std::fprintf(stderr, "%s %s %.2f (%d)", i ? "," : "", v[i].second.c_str(), v[i].first, nc[v[i].second] / cnt);
            std::fprintf(stderr, "\n");
            cnt = 0; acc.clear(); nc.clear();
        }
    }
    auto t4 = clk::now();
    EvalOut res;
    read_out(g.logits, res.logits, (size_t)hp.n_vocab * g.logits->ne[1]);
    if (n_tok >= 256) check_room(n_tok);
    if (g.hidden) {
        read_out(g.hidden, res.hidden, (size_t)hp.hidden_width() * n_tok);
    }
    if (g.taps) read_out(g.taps, res.taps, (size_t)g.taps->ne[0] * n_tok);
    if (routing) {
        // [token][layer][pick] for every layer; layers without experts (Flint's dense first layers) get -1
        const int L = hp.is_moe() ? hp.n_layer : 0, K = hp.n_expert_used, R = (int)g.orders.size();
        routing->assign((size_t)n_tok * L * K, -1);
        extra_picks_.clear();
        if (g.routing) {                                                  // laid out [moe layer][token][pick]
            std::vector<int32_t> buf((size_t)tmem::count(g.routing));
            tmem::read(g.routing, buf.data(), 0, sizeof(int32_t) * buf.size());
            size_t at = 0;
            std::vector<uint8_t> seen((size_t)std::max(L, 1), 0);
            for (int r = 0; r < R; ++r) {
                const int l = g.order_layers[r];
                const int kl = std::min(K, hp.n_used_at(l));              // (a block that picks fewer leaves the rest -1)
                if (l < L && seen[l]++) {
                    // A later pass of a loop layer (Inkling 2): kept aside (see extra_picks_). Until 0.9.5 it took the
                    // first pass's place, so only the last pass counted toward the VRAM experts and the busiest.
                    const int E = hp.n_expert;
                    std::lock_guard<std::mutex> lk(extra_mu_);
                    if (extra_counts_.size() != (size_t)L * E) extra_counts_.assign((size_t)L * E, 0.0f);
                    for (int t = 0; t < n_tok; ++t)
                        for (int k = 0; k < kl; ++k) {
                            const int32_t e = buf[at + (size_t)t * kl + k];
                            if (e < 0 || e >= E) continue;
                            extra_picks_.push_back(l * E + e);
                            extra_counts_[(size_t)l * E + e] += 1.0f;
                        }
                } else
                    for (int t = 0; t < n_tok; ++t)
                        for (int k = 0; k < kl; ++k)
                            (*routing)[((size_t)t * L + l) * K + k] = buf[at + (size_t)t * kl + k];
                at += (size_t)kl * n_tok;
            }
        }
    }
    // TIERLM_ROUTE_DUMP=file (developers): every step's picks, for trying VRAM-expert rules on a real conversation
    // offline: int32 n_tok, n_layer, n_used, snapshots; then int16 picks [n_tok][n_layer][n_used].
    if (routing && !routing->empty()) {
        static FILE* const dump = [] { const char* e = std::getenv("TIERLM_ROUTE_DUMP"); return e ? std::fopen(e, "wb") : nullptr; }();
        static bool first = true;
        if (dump && first) {                                      // the VRAM experts at the start: int32 -1, layers, n_expert, 0;
            first = false;                                        // per layer int32 layer, slots; float score[E]; uint8 in VRAM[E]
            const int32_t head[4] = { -1, (int32_t)live_.size(), hp.n_expert, 0 };
            std::fwrite(head, sizeof(head), 1, dump);
            for (const LiveLayer& ll : live_) {
                const int32_t lh[2] = { ll.layer, ll.H };
                std::fwrite(lh, sizeof(lh), 1, dump);
                std::fwrite(ll.score.data(), sizeof(float), ll.score.size(), dump);
                std::vector<uint8_t> in(ll.slot_of.size());
                for (size_t e = 0; e < in.size(); ++e) in[e] = ll.slot_of[e] >= 0;
                std::fwrite(in.data(), 1, in.size(), dump);
            }
        }
        if (dump) {
            const int32_t head[4] = { n_tok, hp.n_layer, hp.n_expert_used, snapshots };
            std::fwrite(head, sizeof(head), 1, dump);
            std::vector<int16_t> picks(routing->size());
            for (size_t i = 0; i < picks.size(); ++i) picks[i] = (int16_t)(*routing)[i];
            std::fwrite(picks.data(), sizeof(int16_t), picks.size(), dump);
            std::fflush(dump);
        }
    }
    if (routing && !live_.empty() && !live_frozen_) adapt_hot(*routing, n_tok);
    for (auto [qi, kr] : g.qsa_k) {                                // QSA: this step's indexer keys, kept by position
        const int D = hp.qsa_dim;
        std::vector<float> k((size_t)D * n_tok);
        tmem::read(kr, k.data(), 0, k.size() * sizeof(float));
        for (int t = 0; t < n_tok; ++t) {
            auto& v = qsa_[qi].keys[tok_seq[t]];
            v.resize((size_t)tok_pos[t] * D);
            auto& bl = qsa_[qi].blocks[tok_seq[t]];                // blocks from here on are made again
            if (bl.size() > (size_t)(tok_pos[t] / qsa_[qi].ratio) * D) bl.resize((size_t)(tok_pos[t] / qsa_[qi].ratio) * D);
            v.insert(v.end(), k.begin() + (size_t)t * D, k.begin() + (size_t)(t + 1) * D);
        }
    }
    if (snapshots > 1) { pending_ = new Graph(g); }              // kept for accept()
    else if (plan) {}                                             // (a check that can't be undone: the plan stays)
    else if (cacheable) { if (!reuse) { reuse_ = g; reuse_key_ = key; } }   // kept to run again
    else ggml_free(g.ctx);
    auto t5 = clk::now();
    stats_.calls++; stats_.tokens += n_tok;
    stats_.build_ms += ms(t0, t1); stats_.alloc_ms += ms(t1, t2); stats_.input_ms += ms(t2, t3);
    stats_.compute_ms += ms(t3, t4); stats_.output_ms += ms(t4, t5);
    stats_.splits = ggml_backend_sched_get_n_splits(sc); stats_.copies = ggml_backend_sched_get_n_copies(sc);
    undo_guard.on = false;
    step_done(ids, n_tok, tok_seq, tok_pos, rope);
    if (std::getenv("TIERLM_PROFILE")) profile_step(n_tok, ms(t0, t3), ms(t3, t4), ms(t4, t5), ms(t0, t1), ms(t1, t2));
    if (n_tok > 64 && std::getenv("TIERLM_PROFILE_PROMPT"))       // a prompt's batches, one line each
        std::fprintf(stderr, "prompt batch: %d tokens at %d: build %.0f, alloc %.0f, inputs %.0f, compute %.0f, after %.0f ms "
                     "(%d splits, %d copies)\n", n_tok, n_past_ - n_tok, ms(t0, t1), ms(t1, t2), ms(t2, t3), ms(t3, t4), ms(t4, t5),
                     stats_.splits, stats_.copies);
    return res;
}

} // namespace tierlm
