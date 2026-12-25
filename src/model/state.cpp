// src/model/state.cpp: part of tierlm::Model, cut from src/model.cpp (S0, rebuild/contracts/SPLIT_PLAN.md).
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
#include "card_mem.h"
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

// ggml's scheduler gives any op without weights of its own (norms, RoPE, attention over the cache...) to the
// GPU if it can run it, even in the middle of a layer whose weights are in RAM. Each such op costs two
// GPU<->CPU hand-offs, which on Windows cost more than the GPU saves. So in a layer split, every op of a RAM
// layer is pinned to the CPU, and the work changes device once per token.
void Model::pin_cpu_layers(const Graph& g, ggml_backend_sched* sc) {
    if (!sc) sc = sched_;
    // Debugging: TIERLM_CPU_OPS=SSM_CONV,GATED_DELTA_NET,... runs those op types on the CPU, to find which
    // GPU kernel disagrees with the reference.
    if (const char* ops = std::getenv("TIERLM_CPU_OPS"); ops && main_ != cpu_) {
        const std::string list = std::string(",") + ops + ",";
        for (int i = 0; i < ggml_graph_n_nodes(g.gf); ++i) {
            ggml_tensor* t = ggml_graph_node(g.gf, i);
            if (list.find(std::string(",") + ggml_op_name(t->op) + ",") != std::string::npos)
                ggml_backend_sched_set_tensor_backend(sc, t, cpu_);
        }
    }
    for (ggml_tensor* t : g.cpu_ops) ggml_backend_sched_set_tensor_backend(sc, t, cpu_);
    // (said for every return below, and last: nothing after it may send these to the CPU)
    struct GpuOps { const Graph& g; ggml_backend_sched* sc; ggml_backend_t gpu;
                    ~GpuOps() { if (gpu) for (ggml_tensor* t : g.gpu_ops) ggml_backend_sched_set_tensor_backend(sc, t, gpu); } }
        gpu_ops_last{g, sc, gpus_.empty() || main_ == cpu_ ? nullptr : gpus_[0]};
    if (!pin_layers_) return;
    // A big prompt batch with the RAM layers' weights pinned (0.9.7): a RAM layer's work is left to the scheduler
    // instead of pinned to the CPU, so the GPU does it, copying the weights over (from cold_offload_min_ tokens, as for
    // RAM experts) and the layer's memory (cache, running memories) in and its updates back: what writes into a RAM
    // tensor stays with it. Until 0.9.7 a RAM layer ran wholly on the CPU, prompts too: Qwen3.8-27B Q8_0 on a 16 GB
    // RTX 5080 (35 of 64 layers in RAM) read a 2,212-token prompt at 19 tok/s. Qwen3.8-27B Q6_K, an RTX 5090 held
    // to 12 GB (34 layers in RAM, 8 threads), 1,739 tokens: 75 tok/s on the CPU; 229 with only the products with
    // weights handed over (the rest of the layer stayed on the CPU); 1,421 all of it. TIERLM_LEND=0: as before.
    static const int offload_batch = [] { const char* e = getenv("GGML_OP_OFFLOAD_MIN_BATCH"); return e ? atoi(e) : 32; }();
    static const bool lend_off = std::getenv("TIERLM_LEND") && !std::strcmp(std::getenv("TIERLM_LEND"), "0");
    const bool lend = !lend_off && gpus_.size() == 1 && (place_.pinned_weights > 0 || lend_plain_) &&
                      g.n_tok >= std::max(offload_batch, cold_offload_min_);
    if (lend) g.lent_bytes = (double)(place_.cpu_weights - std::min<uint64_t>(place_.cpu_weights, ram_table_bytes()));   // (Data movement)
    // A view computes nothing: it is its source's memory, so it can only be where its source is. A layer that takes a
    // view of what another device holds or made must not pin it (Inkling 2's depth mixers reshape every earlier
    // block's output and the embedding's, and take columns of query tables that are weights of the whole model):
    // those are left to the scheduler, which puts a view with its source and copies for the step that reads it.
    std::unordered_map<const ggml_tensor*, int> dev_of;
    for (const auto& [t, layer] : g.owner)
        if (layer >= 0 && layer < (int)layer_dev_.size()) dev_of[t] = layer_dev_[layer];
    for (const auto& [t, layer] : g.owner) {
        if (layer < 0 || layer >= (int)layer_dev_.size()) continue;
        const int d = layer_dev_[layer];
        static const bool pin_views = std::getenv("TIERLM_PIN_VIEWS") != nullptr;   // (developers: every view pinned, as before 0.9.4)
        if (const ggml_tensor* src = pin_views ? nullptr : t->view_src) {
            const auto it = dev_of.find(src);
            const bool here = it != dev_of.end() ? it->second == d             // made by a layer on this device,
                                                 : src->op == GGML_OP_NONE && !src->buffer;   // or an input of the graph
            if (!here) continue;
        }
        if (d < 0) { if (!lend) ggml_backend_sched_set_tensor_backend(sc, t, cpu_); }
        else if (gpus_.size() > 1) ggml_backend_sched_set_tensor_backend(sc, t, gpus_[d]);
    }
}

// ---- the cache's cells, shared by the conversations ----
std::vector<int> Model::alloc_cells(int s, int n) {
    if (n > n_free_) throw std::runtime_error("context full (" + std::to_string(max_ctx_) + " tokens" +
                                              (n_seq_max() > 1 ? ", shared by all conversations)" : ")"));
    std::vector<int> got;
    got.reserve(n);
    auto& mine = seq_cells_[s];
    if (seq_region_ > 0) {                                        // (its own cells, in order)
        if ((int)mine.size() + n > seq_region_) throw std::runtime_error("context full (" + std::to_string(seq_region_) + " tokens for each conversation)");
        for (int i = 0; i < n; ++i) {
            const int p = (int)mine.size(), c = s * seq_region_ + p;
            cell_seq_[c] = s; cell_pos_[c] = p;
            mine.push_back(c); got.push_back(c);
            hi_ = std::max(hi_, c + 1);
        }
        n_free_ -= n;
        return got;
    }
    for (int c = free_lo_; (int)got.size() < n; ++c) {
        if (c >= (int)cell_seq_.size()) throw std::runtime_error("context cells out of step (no free cell found)");
        if (cell_seq_[c] >= 0) continue;
        cell_seq_[c] = s;
        cell_pos_[c] = (int)mine.size();
        mine.push_back(c);
        got.push_back(c);
        free_lo_ = c + 1;
        hi_ = std::max(hi_, c + 1);
    }
    n_free_ -= n;
    return got;
}

void Model::free_cells_from(int s, int n) {
    auto& mine = seq_cells_[s];
    n = std::max(0, n);
    // Rings: cut back further than they keep, the window the next token reads has been written over: from the start
    if (swa_R_ && n > 0 && n < (int)mine.size() && std::max(0, n - hp_.n_swa + 1) + swa_R_ <= (int)mine.size() - 1) n = 0;
    for (int i = n; i < (int)mine.size(); ++i) {
        const int c = mine[i];
        cell_seq_[c] = cell_pos_[c] = -1;
        free_lo_ = std::min(free_lo_, c);
        ++n_free_;
    }
    if ((int)mine.size() > n) mine.resize(n);
    while (hi_ > 0 && cell_seq_[hi_ - 1] < 0) --hi_;
    rope_truncate(s, n);
}

// Images: the 3-part positions of a conversation's first n positions are kept; the next text position is one
// past the largest of them.
void Model::rope_truncate(int s, int n) {
    if (s >= (int)seq_rope_.size()) return;
    auto& r = seq_rope_[s];
    if ((int)r.size() > n) r.resize(std::max(0, n));
    if (s < (int)seq_tok_.size() && (int)seq_tok_[s].size() > n) seq_tok_[s].resize(std::max(0, n));
    for (QsaLayer& Q : qsa_)
    {
        if (s < (int)Q.keys.size() && Q.keys[s].size() > (size_t)std::max(0, n) * hp_.qsa_dim) Q.keys[s].resize((size_t)std::max(0, n) * hp_.qsa_dim);
        const size_t nb = (size_t)std::max(0, n) / Q.ratio;     // blocks still whole
        if (s < (int)Q.blocks.size() && Q.blocks[s].size() > nb * hp_.qsa_dim) Q.blocks[s].resize(nb * hp_.qsa_dim);
    }
    int next = 0;
    for (const auto& p : r) next = std::max(next, std::max(p[0], std::max(p[1], p[2])) + 1);
    seq_next_[s] = next;
}

const Model::ImageRec* Model::image_of(int32_t id) const {
    for (const ImageRec& im : images_)
        if (id >= im.first && id < im.first + im.rows * im.cols) return &im;
    return nullptr;
}

int32_t Model::find_image(uint64_t key) {
    std::lock_guard<std::recursive_mutex> dev_lock(device_mutex());   // steps read the images under this lock
    for (ImageRec& im : images_) if (im.key == key) { im.used = ++image_clock_; return im.first; }
    return -1;
}

int32_t Model::add_image(uint64_t key, std::vector<float> words, int rows, int cols) {
    if (rows <= 0 || cols <= 0 || words.size() != (size_t)rows * cols * hp_.n_embd)
        throw std::runtime_error("image words don't match the model (is the vision file for this model?)");
    std::lock_guard<std::recursive_mutex> dev_lock(device_mutex());
    if (const int32_t f = find_image(key); f >= 0) return f;
    // Forget the least recently used images beyond ~1 GB (they can be added again; cached conversations that
    // used them simply read the new ids again).
    size_t bytes = words.size() * sizeof(float);
    for (const ImageRec& im : images_) bytes += im.words.size() * sizeof(float);
    while (bytes > ((size_t)1 << 30) && !images_.empty()) {
        auto old = std::min_element(images_.begin(), images_.end(), [](const ImageRec& a, const ImageRec& b) { return a.used < b.used; });
        bytes -= old->words.size() * sizeof(float);
        images_.erase(old);
    }
    if ((int64_t)next_image_id_ + (int64_t)rows * cols >= INT32_MAX) next_image_id_ = kImageIdBase;   // (never in practice)
    ImageRec im;
    im.key = key; im.first = next_image_id_; im.rows = rows; im.cols = cols; im.words = std::move(words); im.used = ++image_clock_;
    next_image_id_ += rows * cols;
    images_.push_back(std::move(im));
    return images_.back().first;
}

int Model::cells_end() const { return hi_; }

int Model::ctx_in_use() const {
    if (!seq_region_) return hi_;
    size_t most = 0;
    for (const auto& c : seq_cells_) most = std::max(most, c.size());
    return (int)most * n_seq_max();
}

void Model::clear_state(int s) {
    engine_settle();                                              // (the new engine's queued commit first)
    std::vector<uint8_t> zeros;
    for (Layer& L : layers_)
        for (ggml_tensor* t : {L.recurrent ? L.conv_states[s] : nullptr, L.recurrent ? L.ssm_states[s] : nullptr,
                               s < (int)L.ple_states.size() ? L.ple_states[s] : nullptr})
            if (t) {
                zeros.assign(tmem::bytes(t), 0);
                tmem::write(t, zeros.data(), 0, zeros.size());
            }
    for (ggml_tensor* t : loop_states_of(s)) {                     // Inkling 2's convolutions' inputs, a loop's later passes
        zeros.assign(tmem::bytes(t), 0);
        tmem::write(t, zeros.data(), 0, zeros.size());
    }
}

std::vector<ggml_tensor*> Model::loop_states_of(int s) const {
    std::vector<ggml_tensor*> v;
    for (const Layer& L : layers_) if (s < (int)L.ink_states.size()) v.push_back(L.ink_states[s]);
    for (const Layer& L : loop_slots_) {
        if (s < (int)L.ink_states.size()) v.push_back(L.ink_states[s]);
        if (s < (int)L.conv_states.size()) { v.push_back(L.conv_states[s]); v.push_back(L.ssm_states[s]); }
    }
    return v;
}

// Each token sees the cells of its own conversation up to its own position (sliding-window layers: only the last
// n_swa of those). Cells of other conversations, free cells and the padding past the last used cell: -inf.
void Model::fill_masks(Graph& g, int n_kv, const std::vector<int>& tok_seq, const std::vector<int>& tok_pos) {
    const int n_tok = (int)tok_seq.size();
    const ggml_fp16_t zero = half_of(0.0f), ninf = half_of(-INFINITY);
    std::vector<ggml_fp16_t> mask((size_t)n_kv * n_tok, ninf);
    const int end = std::min(n_kv, hi_);
    // Usually a conversation's cells are its positions (cell q holds position q: one conversation, never cut in the
    // middle): how far that holds, per conversation, so those rows' seen part is one fill. Past it, its own list is
    // walked (positions up to p), not the whole cache. (Each row walked was 1.1 ms for a 9-token check at 128K.)
    std::map<int, int> plain;                                     // conversation: positions [0, n) are cells [0, n)
    for (int t = 0; t < n_tok; ++t) {
        ggml_fp16_t* row = mask.data() + (size_t)t * n_kv;
        const int s = tok_seq[t], p = tok_pos[t];
        const auto& mine = seq_cells_[s];
        auto it = plain.find(s);
        if (it == plain.end()) {
            int n = 0;
            const int most = (int)mine.size();
            while (n < most && mine[n] == n) ++n;
            it = plain.emplace(s, n).first;
        }
        const int run = std::min(it->second, p + 1);                // positions [0, run) in cells [0, run)
        std::fill(row, row + std::min(run, end), zero);
        for (int q = run; q <= p && q < (int)mine.size(); ++q) if (mine[q] < end) row[mine[q]] = zero;
    }
    // (a mask no layer uses, as with a model whose layers are all sliding-window or none are, gets no memory: skipped)
    if (g.mask && g.mask->buffer) tmem::write(g.mask, mask.data(), 0, sizeof(ggml_fp16_t) * mask.size());
    if (!g.mask_pieces.empty() && g.mask_piece_rows > 0) {
        // (finite, so a piece of the cache where a token sees nothing still has a sum: about e^-30000 of the others,
        // which is 0 in every float; with -inf its softmax would be 0/0)
        const ggml_fp16_t fin = half_of(-30000.0f);
        std::vector<ggml_fp16_t> mf;
        for (size_t k = 0; k < g.mask_pieces.size(); ++k) {
            ggml_tensor* mp = g.mask_pieces[k];
            if (!mp || !mp->buffer) continue;
            const int r0 = (int)k * g.mask_piece_rows, rows = (int)mp->ne[0];
            mf.resize((size_t)rows * n_tok);
            for (int t = 0; t < n_tok; ++t) {
                const ggml_fp16_t* src = mask.data() + (size_t)t * n_kv + r0;
                ggml_fp16_t* dst = mf.data() + (size_t)t * rows;
                for (int r = 0; r < rows; ++r) dst[r] = src[r] == ninf ? fin : src[r];
            }
            tmem::write(mp, mf.data(), 0, sizeof(ggml_fp16_t) * mf.size());
        }
    }
    if (g.mask_swa && g.mask_swa->buffer && swa_R_) {            // rings: each token's window, by slot
        const int W = (int)g.mask_swa->ne[0];
        std::vector<ggml_fp16_t> m((size_t)W * n_tok, ninf);
        for (int t = 0; t < n_tok; ++t) {
            ggml_fp16_t* row = m.data() + (size_t)t * W;
            const int s = tok_seq[t], p = tok_pos[t];
            for (int q = std::max(0, p - hp_.n_swa + 1); q <= p; ++q) {
                const int slot = s * swa_R_ + q % swa_R_;
                if (slot < W) row[slot] = zero;
            }
        }
        tmem::write(g.mask_swa, m.data(), 0, sizeof(ggml_fp16_t) * m.size());
    } else if (g.mask_swa && g.mask_swa->buffer) {
        for (int t = 0; t < n_tok; ++t) {
            ggml_fp16_t* row = mask.data() + (size_t)t * n_kv;
            const auto& mine = seq_cells_[tok_seq[t]];
            for (int q = 0; q <= tok_pos[t] - hp_.n_swa && q < (int)mine.size(); ++q) if (mine[q] < end) row[mine[q]] = ninf;
        }
        tmem::write(g.mask_swa, mask.data(), 0, sizeof(ggml_fp16_t) * mask.size());
    }
    if (hp_.ink) fill_ink_inputs(g, n_kv, tok_seq, tok_pos);
}

// Inkling 2's inputs: each token's log scale (full-attention layers), and per token and cache cell, the row of the
// relative-bias table to add: the distance back to that cell's position when it is within the table, else the last
// row (zero bias; cells the mask hides get it too). Sliding layers' tables cover their window.
void Model::fill_ink_inputs(Graph& g, int n_kv, const std::vector<int>& tok_seq, const std::vector<int>& tok_pos) {
    const int n_tok = (int)tok_seq.size();
    if (g.ink_tau && g.ink_tau->buffer) {
        std::vector<float> tau(n_tok);
        for (int t = 0; t < n_tok; ++t)
            tau[t] = 1.0f + hp_.ink_log_alpha * std::log(std::max(1.0f, (float)(tok_pos[t] + 1) / (float)hp_.ink_log_floor));
        tmem::write(g.ink_tau, tau.data(), 0, sizeof(float) * tau.size());
    }
    const int end = std::min(n_kv, hi_);
    auto by_cells = [&](ggml_tensor* dst, int ext) {              // by cache cell (each conversation's own list)
        const int W = (int)dst->ne[0];
        std::vector<int32_t> idx((size_t)W * n_tok, ext);
        for (int t = 0; t < n_tok; ++t) {
            int32_t* row = idx.data() + (size_t)t * W;
            const auto& mine = seq_cells_[tok_seq[t]];
            const int p = tok_pos[t];
            for (int q = std::max(0, p - ext + 1); q <= p && q < (int)mine.size(); ++q)
                if (mine[q] < end && mine[q] < W) row[mine[q]] = p - q;
        }
        tmem::write(dst, idx.data(), 0, sizeof(int32_t) * idx.size());
    };
    if (g.ink_rel && g.ink_rel->buffer) by_cells(g.ink_rel, hp_.ink_rel_extent);
    if (g.ink_rel_swa && g.ink_rel_swa->buffer) {
        if (!swa_R_) by_cells(g.ink_rel_swa, hp_.n_swa);
        else {                                                    // rings: by slot
            const int W = (int)g.ink_rel_swa->ne[0], ext = hp_.n_swa;
            std::vector<int32_t> idx((size_t)W * n_tok, ext);
            for (int t = 0; t < n_tok; ++t) {
                int32_t* row = idx.data() + (size_t)t * W;
                const int s = tok_seq[t], p = tok_pos[t];
                for (int q = std::max(0, p - ext + 1); q <= p; ++q) {
                    const int slot = s * swa_R_ + q % swa_R_;
                    if (slot < W) row[slot] = p - q;
                }
            }
            tmem::write(g.ink_rel_swa, idx.data(), 0, sizeof(int32_t) * idx.size());
        }
    }
}

void Model::seq_reset(int s) {
    if (s == 0) { reset(); return; }
    std::lock_guard<std::recursive_mutex> dev_lock(device_mutex());
    free_cells_from(s, 0);
    if (hp_.hybrid) clear_state(s);
}

void Model::seq_truncate(int s, int n) {
    if (s == 0) { truncate(n); return; }
    if (n >= seq_past(s)) return;
    if (hp_.hybrid || hp_.dsv4) { seq_reset(s); return; }      // the running memory can't be rewound
    std::lock_guard<std::recursive_mutex> dev_lock(device_mutex());   // (another conversation's step uses the cell tables)
    free_cells_from(s, n);
}

void Model::reset() {
    engine_settle();                                              // (the new engine's queued commit first)
    release_pending();
    std::lock_guard<std::recursive_mutex> dev_lock(device_mutex());
    n_past_ = 0;
    free_cells_from(0, 0);
    if (hp_.hybrid) clear_state(0);                             // clear the running memory
    ckpts_.clear();
}

void Model::checkpoint() {
    engine_settle();                                              // (the new engine's queued commit first)
    if (!hp_.hybrid) return;
    release_pending();
    std::lock_guard<std::recursive_mutex> dev_lock(device_mutex());
    while (!ckpts_.empty() && ckpts_.back().n_past >= n_past_) ckpts_.pop_back();   // (one here already, or past the end: replaced)
    Snapshot ck;
    ck.n_past = n_past_;
    auto grab = [&](ggml_tensor* t) {
        ck.parts.emplace_back(tmem::bytes(t));
        tmem::read(t, ck.parts.back().data(), 0, tmem::bytes(t));
        ck.bytes += tmem::bytes(t);
    };
    for (const auto& L : layers_) {
        if (L.conv_state) { grab(L.conv_state); grab(L.ssm_state_t); }
        if (!L.ple_states.empty()) grab(L.ple_states[0]);
    }
    if (mtp_ && mtp_->conv_state) { grab(mtp_->conv_state); grab(mtp_->ssm_state_t); }
    for (ggml_tensor* t : loop_states_of(0)) grab(t);
    ckpts_.push_back(std::move(ck));
    // Too many, or too much RAM: the one whose neighbours are closest together goes (never the first or the last),
    // so the ones kept stay spread over the conversation.
    static const size_t max_n = [] { const char* e = std::getenv("TIERLM_ANCHORS"); return (size_t)std::max(1, e ? std::atoi(e) : 12); }();
    static const size_t max_bytes = [] { const char* e = std::getenv("TIERLM_ANCHORS_MB"); return (size_t)(e ? std::atoll(e) : 1536) << 20; }();
    auto total = [&] { size_t n = 0; for (const Snapshot& c : ckpts_) n += c.bytes; return n; };
    while (ckpts_.size() > 1 && (ckpts_.size() > max_n || total() > max_bytes)) {
        size_t drop = 0;
        int gap = INT_MAX;
        for (size_t i = 1; i + 1 < ckpts_.size(); ++i) {
            const int g = ckpts_[i + 1].n_past - ckpts_[i - 1].n_past;
            if (g < gap) { gap = g; drop = i; }
        }
        ckpts_.erase(ckpts_.begin() + (std::ptrdiff_t)drop);       // (two left: the earlier one)
    }
}

void Model::truncate(int n) {
    engine_settle();                                              // (the new engine's queued commit first)
    release_pending();
    if (n >= n_past_) return;
    // DeepSeek V4: its rings keep d4_slack positions more than they need, so going back that far is just forgetting;
    // further back, what's needed may have been written over: start again
    if (hp_.dsv4 && n_past_ - n > d4_slack) { reset(); return; }
    if (hp_.hybrid) {                                           // the running memory can't be rewound...
        while (!ckpts_.empty() && (ckpts_.back().n_past > n || ckpts_.back().n_past > n_past_)) ckpts_.pop_back();
        if (ckpts_.empty()) { reset(); return; }
        const Snapshot& ck = ckpts_.back();                     // ...but it can go back to the last checkpoint before n
        std::lock_guard<std::recursive_mutex> dev_lock(device_mutex());
        n_past_ = ck.n_past;
        free_cells_from(0, n_past_);
        rope_truncate(0, n_past_);
        size_t i = 0;
        auto put = [&](ggml_tensor* t) { const auto& p = ck.parts.at(i++); tmem::write(t, p.data(), 0, p.size()); };
        for (const auto& L : layers_) {
            if (L.conv_state) { put(L.conv_state); put(L.ssm_state_t); }
            if (!L.ple_states.empty()) put(L.ple_states[0]);
        }
        if (mtp_ && mtp_->conv_state) { put(mtp_->conv_state); put(mtp_->ssm_state_t); }
        for (ggml_tensor* t : loop_states_of(0)) put(t);
        if ((int)seq_cells_[0].size() != n_past_) reset();          // (rings: further back than they hold, start again)
        return;
    }
    std::lock_guard<std::recursive_mutex> dev_lock(device_mutex());   // (another conversation's step uses the cell tables)
    n_past_ = n < 0 ? 0 : n;
    free_cells_from(0, n_past_);
    n_past_ = (int)seq_cells_[0].size();                          // (rings: maybe from the start, see free_cells_from)
}

// Conversation 0's positions, in order, as runs of consecutive cache cells: {first cell, count} (one run when it
// has the cache to itself). The KV cache keeps cell c at offset c * nb[2] in each K and V tensor; the MTP block's
// cache is by position (one run from 0). DeltaNet layers' memories are small and copied whole.
static std::vector<std::pair<int, int>> runs_of(const std::vector<int>& cells) {
    std::vector<std::pair<int, int>> r;
    for (int c : cells) {
        if (!r.empty() && r.back().first + r.back().second == c) ++r.back().second;
        else r.push_back({c, 1});
    }
    return r;
}

Model::Snapshot Model::save() const {
    engine_settle();                                              // (the new engine's queued commit first)
    std::lock_guard<std::recursive_mutex> dev_lock(device_mutex());
    Snapshot s;
    s.n_past = n_past_;
    s.rope = seq_rope_[0];
    if (!seq_tok_.empty()) s.tok = seq_tok_[0];
    for (const QsaLayer& Q : qsa_) s.qsa.push_back(Q.keys[0]);
    const auto runs = runs_of(seq_cells_[0]);
    const std::vector<std::pair<int, int>> by_pos(n_past_ ? 1 : 0, {0, n_past_});
    auto grab = [&](ggml_tensor* t, size_t n) {
        s.parts.emplace_back(n);
        if (n) tmem::read(t, s.parts.back().data(), 0, n);
        s.bytes += n;
    };
    auto grab_rows = [&](ggml_tensor* t, const std::vector<std::pair<int, int>>& rs) {
        const size_t row = t->nb[2];
        s.parts.emplace_back((size_t)n_past_ * row);
        size_t off = 0;
        for (auto [c, n] : rs) { tmem::read(t, s.parts.back().data() + off, (size_t)c * row, (size_t)n * row); off += (size_t)n * row; }
        s.bytes += s.parts.back().size();
    };
    auto layer = [&](const Layer& L, bool mtp) {
        if (L.conv_state) { grab(L.conv_state, tmem::bytes(L.conv_state)); grab(L.ssm_state_t, tmem::bytes(L.ssm_state_t)); }
        if (!L.ple_states.empty()) grab(L.ple_states[0], tmem::bytes(L.ple_states[0]));
        if (!L.ink_states.empty()) grab(L.ink_states[0], tmem::bytes(L.ink_states[0]));
        if (L.k_cache && !mtp && hp_.kv_src(L.index) < 0 && ringed(L)) {   // rings: conversation 0's part whole
            grab(L.k_cache, (size_t)swa_R_ * L.k_cache->nb[2]);
            if (L.v_cache) grab(L.v_cache, (size_t)swa_R_ * L.v_cache->nb[2]);
        } else if (L.k_cache && (mtp || hp_.kv_src(L.index) < 0)) { grab_rows(L.k_cache, mtp ? by_pos : runs); if (L.v_cache) grab_rows(L.v_cache, mtp ? by_pos : runs); }
        if (L.d4_win) {                                           // DeepSeek V4: its rings whole, the entries made so far
            const int m = hp_.d4_ratio_at(L.index);
            grab(L.d4_win, tmem::bytes(L.d4_win));
            for (ggml_tensor* t : {L.d4_c_rkv, L.d4_c_rgate, L.d4_i_rkv, L.d4_i_rgate}) if (t) grab(t, tmem::bytes(t));
            for (ggml_tensor* t : {L.d4_ce, L.d4_ie}) if (t) grab(t, std::min(tmem::bytes(t), (size_t)(n_past_ / m) * t->nb[1]));
        }
    };
    for (const auto& L : layers_) layer(L, false);
    if (mtp_) layer(*mtp_, true);
    for (const auto& L : loop_slots_) layer(L, false);
    return s;
}

void Model::restore(const Snapshot& s) {
    engine_settle();                                              // (the new engine's queued commit first)
    release_pending();
    ckpts_.clear();
    std::lock_guard<std::recursive_mutex> dev_lock(device_mutex());
    n_past_ = 0;
    free_cells_from(0, 0);
    alloc_cells(0, s.n_past);                                     // throws if the other conversations left no room
    kv_ensure(cells_end());                                       // (0.9.13: the rows about to be written, see kv_grow_)
    n_past_ = s.n_past;
    seq_rope_[0] = s.rope;
    if ((int)seq_rope_[0].size() != s.n_past) {                   // (saved by a model without 3-part positions)
        seq_rope_[0].resize(s.n_past);
        for (int i = 0; i < s.n_past; ++i) seq_rope_[0][i] = {i, i, i};
    }
    rope_truncate(0, s.n_past);
    if (!seq_tok_.empty()) {
        if (hp_.any_ple() && (int)s.tok.size() != s.n_past) throw std::runtime_error("saved conversation doesn't match this model");
        seq_tok_[0] = s.tok;
    }
    if (!qsa_.empty()) {
        if (s.qsa.size() != qsa_.size()) throw std::runtime_error("saved conversation doesn't match this model");
        for (size_t i = 0; i < qsa_.size(); ++i) { qsa_[i].keys[0] = s.qsa[i]; qsa_[i].blocks[0].clear(); }   // (made again after the next step)
        qsa_upload();                                             // and the GPU's copy
    }
    const auto runs = runs_of(seq_cells_[0]);
    const std::vector<std::pair<int, int>> by_pos(s.n_past ? 1 : 0, {0, s.n_past});
    size_t i = 0;
    auto next = [&](ggml_tensor* t) -> const std::vector<uint8_t>& {
        if (i >= s.parts.size()) throw std::runtime_error("saved conversation doesn't match this model");
        const auto& p = s.parts[i++];
        if (p.size() > tmem::bytes(t)) throw std::runtime_error("saved conversation doesn't match this model");
        return p;
    };
    auto put = [&](ggml_tensor* t) { const auto& p = next(t); if (!p.empty()) tmem::write(t, p.data(), 0, p.size()); };
    auto put_rows = [&](ggml_tensor* t, const std::vector<std::pair<int, int>>& rs) {
        const auto& p = next(t);
        const size_t row = t->nb[2];
        if (p.size() != (size_t)s.n_past * row) throw std::runtime_error("saved conversation doesn't match this model");
        size_t off = 0;
        for (auto [c, n] : rs) { tmem::write(t, p.data() + off, (size_t)c * row, (size_t)n * row); off += (size_t)n * row; }
    };
    auto layer = [&](const Layer& L, bool mtp) {
        if (L.conv_state) { put(L.conv_state); put(L.ssm_state_t); }
        if (!L.ple_states.empty()) put(L.ple_states[0]);
        if (!L.ink_states.empty()) put(L.ink_states[0]);
        if (L.k_cache && !mtp && hp_.kv_src(L.index) < 0 && ringed(L)) { put(L.k_cache); if (L.v_cache) put(L.v_cache); }
        else if (L.k_cache && (mtp || hp_.kv_src(L.index) < 0)) { put_rows(L.k_cache, mtp ? by_pos : runs); if (L.v_cache) put_rows(L.v_cache, mtp ? by_pos : runs); }
        if (L.d4_win) {
            put(L.d4_win);
            for (ggml_tensor* t : {L.d4_c_rkv, L.d4_c_rgate, L.d4_i_rkv, L.d4_i_rgate, L.d4_ce, L.d4_ie}) if (t) put(t);
        }
    };
    for (const auto& L : layers_) layer(L, false);
    if (mtp_) layer(*mtp_, true);
    for (const auto& L : loop_slots_) layer(L, false);
    if (i != s.parts.size()) throw std::runtime_error("saved conversation doesn't match this model");
}

const char* Model::kv_type() const { return tmem::type_name((ggml_type)kv_t_); }

bool Model::draft_ok() const {
    if (!qsa_.empty() || hp_.mamba) return false;                  // (Flash-Next's indexer keys, Mamba: not yet)
    for (const Layer& L : layers_) if (!L.ple_states.empty()) return false;
    return true;
}

bool Model::draft_mark() {
    engine_settle();                                              // (the new engine's queued commit first)
    std::lock_guard<std::recursive_mutex> dev_lock(device_mutex());
    if (!draft_ok()) return false;
    if (draft_keep_.empty() && (hp_.hybrid || hp_.ink)) {          // the copies, made once, beside the originals
        // (DeltaNet layers: their memory and convolution inputs; Inkling 2: the convolutions' inputs, every layer and
        // loop pass, of every conversation; draft_pass_: the pass each belongs to, so a guess copies only the ones its
        // passes write)
        std::map<ggml_backend_buffer_type_t, std::vector<std::pair<ggml_tensor*, ggml_tensor*>>> by;
        std::map<ggml_backend_buffer_type_t, std::vector<int>> pass_of;
        draft_tab_ = std::make_unique<TensorTab>();
        draft_tab_->room(2 * (layers_.size() + loop_slots_.size()) * (size_t)std::max<size_t>(1, n_seq_max()));
        auto keep = [&](ggml_tensor* t, int pass) {
            if (!t || !t->buffer) return;
            ggml_backend_buffer_type_t bt = tmem::place_kind(t->buffer);
            by[bt].push_back({t, draft_tab_->add("keep." + std::to_string(draft_tab_->size()), t->type, 4, t->ne)});
            pass_of[bt].push_back(pass);
        };
        for (const Layer& L : layers_) {
            keep(L.ssm_state_t, 0); keep(L.conv_state, 0);
            for (ggml_tensor* t : L.ink_states) keep(t, 0);
        }
        for (size_t i = 0; i < loop_slots_.size(); ++i) {
            const int pass = 1 + (int)(i / (size_t)std::max(1, hp_.loop_n()));
            for (ggml_tensor* t : loop_slots_[i].ink_states) keep(t, pass);
            keep(loop_slots_[i].ssm_state_t, pass); keep(loop_slots_[i].conv_state, pass);
        }
        for (auto& [bt, prs] : by) {
            std::vector<ggml_tensor*> to;
            for (auto& pr : prs) to.push_back(pr.second);
            ggml_backend_buffer_t b = card_alloc_n(bt, to.data(), (int)to.size(), gpus_.size() == 1);
            if (!b) {
                for (auto bb : draft_buf_) tmem::place_free(bb);
                draft_buf_.clear(); draft_keep_.clear(); draft_pass_.clear(); draft_tab_.reset();
                return false;
            }
            draft_buf_.push_back(b);
            for (auto& pr : prs) draft_keep_.push_back(pr);
            for (int p : pass_of[bt]) draft_pass_.push_back(p);
        }
    }
    release_pending();
    draft_pos_ = n_past_;
    draft_passes_ = loop_draft_ > 0 ? loop_draft_ : hp_.loop_passes;
    std::vector<std::pair<const ggml_tensor*, ggml_tensor*>> cp;
    for (size_t i = 0; i < draft_keep_.size(); ++i)
        if (draft_pass_[i] < draft_passes_) cp.push_back({draft_keep_[i].first, draft_keep_[i].second});
    copy_many(cp);
    return true;
}

void Model::draft_rewind() {
    engine_settle();                                              // (the new engine's queued commit first)
    std::lock_guard<std::recursive_mutex> dev_lock(device_mutex());
    if (draft_pos_ < 0) return;
    release_pending();
    if (n_past_ > draft_pos_) {
        n_past_ = draft_pos_;
        free_cells_from(0, n_past_);
        rope_truncate(0, n_past_);
    }
    std::vector<std::pair<const ggml_tensor*, ggml_tensor*>> cp;
    for (size_t i = 0; i < draft_keep_.size(); ++i)
        if (draft_pass_[i] < draft_passes_) cp.push_back({draft_keep_[i].second, draft_keep_[i].first});
    copy_many(cp);
    draft_pos_ = -1;
}

bool Model::has_split_experts() const {
    // (and set_hot_only can be used: every split layer has at least as many experts in VRAM as a token picks)
    bool any = false;
    for (const Layer& L : layers_) {
        if (!L.map_hot) continue;
        if (!L.map_hot_g || !L.down_xh || L.down_xh->ne[2] - 1 < hp_.n_used_at(L.index)) return false;
        any = true;
    }
    return any;
}

bool Model::integrated_gpu() const {
    return dev_ && tmem::dev_type((ggml_backend_dev_t)dev_) == GGML_BACKEND_DEVICE_TYPE_IGPU;
}

void Model::device_memory(size_t& free, size_t& total) const {
    free = total = 0;
    if (dev_) card_room((ggml_backend_dev_t)dev_, &free, &total);
}

} // namespace tierlm
