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
#include "../prompt_times.h"
#include "../par_for.h"
#include "model.h"
#include "gguf_split.h"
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
namespace tierlm {

// Long prompts are processed in batches of up to batch_ tokens (batch_at).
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
            throw std::runtime_error("taking back guesses failed (" + why + "); load the model again");
        }
        if (d > 0) { n_past_ -= d; free_cells_from(0, n_past_); }
        return;
    }
}

Model::EvalOut Model::eval_ex(const int32_t* ids, int n_tok, int n_threads, int n_logits, bool want_hidden, int snapshots,
                              std::vector<int32_t>* routing) {
    std::lock_guard<std::recursive_mutex> dev_lock(device_mutex());   // another loaded model waits for this step
    return step(ids, n_tok, n_threads, n_logits, want_hidden, snapshots, routing, nullptr);
}

std::vector<std::vector<float>> Model::eval_seqs(const std::vector<SeqInput>& in, int n_threads, std::vector<int32_t>* routing,
                                                 std::vector<std::vector<float>>* spare) {
    std::lock_guard<std::recursive_mutex> dev_lock(device_mutex());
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
    if (!host_fast()) {                                            // (else made when they are sent to the card, after a restore or a step back: qsa_upload_blocks. Nothing else reads them)
        prompt_times::Scope pt(prompt_times::BLOCKS);
        qsa_make_blocks();                                         // (after the positions above, which they need)
    }
    n_past_ = seq_past(0);
}

Model::EvalOut Model::step(const int32_t* ids, int n_tok, int n_threads, int n_logits, bool want_hidden, int snapshots,
                           std::vector<int32_t>* routing, const std::vector<SeqGroup>* groups) {
    moves_now();                                                  // (moves no guess had room for)
    if (groups && groups->size() == 1 && n_seq_max() == 1) groups = nullptr;   // (one conversation, however it was asked for)
    const Hparams& hp = hp_;
    using clk = std::chrono::steady_clock;
    auto ms = [](clk::time_point a, clk::time_point b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
    auto t0 = clk::now();
    prompt_times::Scope pt_prep(prompt_times::PREPARE);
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
    const int n_kv = kv_span(cells_end());
    std::vector<int32_t> live_routing;                            // live hot experts need the picks even if the caller doesn't
    if (!routing && !live_.empty() && !live_frozen_) routing = &live_routing;
    gap_tick("step: cells, positions, sparse attention");
    if (!tlm_on_) throw std::runtime_error("this model's engine stopped after an error; load the model again");
    lend_before_step(std::min(n_tok, 16));                        // (a prompt is read by the engine: the lent experts stay)
    if (n_tok <= 16 || seq_region_ > 0) prompt_mem_step(1);
    kv_ensure(n_kv);                                             // (0.9.13: the span this step reads, see kv_grow_)
    if (n_tok > 16 && !any_image && !groups && snapshots <= 1) prompt_mem_step(n_tok);   // (the prompt reader's memory, see prompt_lend_)
    {
        EvalOut res;
        struct RopeOf { Model& m; ~RopeOf() { m.step_rope_ = nullptr; } } rope_of{*this};
        step_rope_ = &rope; step_rope_pos_ = tok_pos[0];
        gap_tick("step: lending, context memory");
        engine_threads(n_threads);
        pt_prep.stop();
        if (engine_step(ids, n_tok, tok_pos[0], cells[0], tok_seq[0], any_image, snapshots, want_hidden, n_logits, groups, res)) {
            gap_tick("step: keeping keys");
            // (the experts it picked, when some are in RAM: the VRAM ones then follow the conversation, and the busiest are
            // learned; else none)
            prompt_times::Scope pt_picks(prompt_times::PICKS);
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
            const bool follow = picks && !live_.empty() && !live_frozen_ && (n_tok <= 16 || prompt_whole_ || groups);
            const bool wait = follow && !groups && moves_wait(n_tok);          // (made while the next guess runs: moves_now)
            if (wait) { moves_routing_ = *routing; moves_tok_ = n_tok; }
            else if (follow) adapt_hot(*routing, n_tok);   // (a prompt's windows did it themselves)
            pt_picks.stop();
            prompt_times::Scope pt_room(prompt_times::ROOM);
            auto t5 = clk::now();
            stats_.calls++; stats_.tokens += n_tok;
            stats_.compute_ms += ms(t0, t5);
            undo_guard.on = false;
            if (n_tok >= 256 || room_warm_) check_room(n_tok);   // (is the card nearly full? without a caller from Dec 25 to 27)
            if (!wait) lend_after_alloc(n_tok);                             // (experts in RAM: a few more into the VRAM left; the next step's maps follow)
            pt_room.stop();
            step_done(ids, n_tok, tok_seq, tok_pos, rope);
            return res;
        }
    }
    // (nothing was written: the cells go back as this throws)
    throw std::runtime_error("tierlm's engine can't run this step: " + (tlm_why_.empty() ? std::string("no reason given") : tlm_why_));
}

} // namespace tierlm
