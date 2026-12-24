// src/model/stream.cpp: part of tierlm::Model, cut from src/model.cpp (S0, rebuild/contracts/SPLIT_PLAN.md).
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

// Streamed prompt batches. With a prompt batch big enough for the GPU to do the RAM experts' work (cold_offload_min_),
// ggml's scheduler copies each split layer's RAM experts over just before the layer, and the card waits for the copy:
// Flash-Next on the RTX 5090 (30 GB of them, pinned), about 0.9 s of each 2,048- or 4,096-token batch. Here they go
// into one of two VRAM slots on a second queue of the card instead, the next layer's while this one computes. A
// layer's slot is filled again (for the layer two on) once its RAM experts' result is made; the card waits for a
// layer's copy only when it gets there. One CUDA card, layers whose RAM part is pinned (not read from the file).
// TIERLM_STREAM=0: as before.
void Model::setup_stream() {
    if (const char* e = std::getenv("TIERLM_STREAM"); e && !std::strcmp(e, "0")) return;
    if (gpus_.size() != 1 || main_ == cpu_) return;
    ggml_backend_dev_t dev = ggml_backend_get_device(gpus_[0]);
    if (!cuda_like(ggml_backend_dev_name(dev))) return;
    size_t dev_total = 0;
    {   size_t fr = 0;
        ggml_backend_dev_memory(dev, &fr, &dev_total);
    }
    ggml_backend_buffer_type_t host = ggml_backend_dev_host_buffer_type(dev);
    if (!host) return;
    ggml_backend_buffer_type_t vbuft = ggml_backend_get_default_buffer_type(gpus_[0]);
    auto bytes_of = [&](const ggml_tensor* t) -> size_t { return t ? GGML_PAD(ggml_backend_buft_get_alloc_size(vbuft, t), 256) : 0; };   // (CUDA pads quantized rows)
    std::vector<int> ls;
    size_t per = 0;
    for (int i = 0; i < (int)layers_.size(); ++i) {
        const Layer& L = layers_[i];
        if (!L.map_hot || L.cold_mapped || !L.down_xc || !L.down_xc->buffer) continue;
        if (ggml_backend_buffer_get_type(L.down_xc->buffer) != host) continue;   // (not pinned)
        ls.push_back(i);
        per = std::max(per, bytes_of(L.gate_up_xc) + bytes_of(L.gate_xc) + bytes_of(L.up_xc) + bytes_of(L.down_xc));
    }
    if (ls.size() < 2) return;
    {   // 24 GB cards and up: the two slots hold the biggest layer's RAM experts, about 1 GB each for Flash-Next. A
        // looped model (Inkling 2) on smaller cards too, when the slots are small (an eighth of the card at most):
        // without them its loop's RAM experts are worked out by the CPU on every pass of a prompt. Inkling 2 Mini
        // UD-Q8_K_XL held to 16 GB of an RTX 5090 (8 to 12 GB of experts in RAM, 4 threads): 3.1 s a 256-token step
        // that way, 0.39 s streamed (0.19 s all in VRAM), the same answers; replies 38-40 tok/s either way.
        const char* e = std::getenv("TIERLM_STREAM");
        const bool ok = dev_total >= ((size_t)23 << 30) || (hp_.looped() && 2 * per <= dev_total / 8);
        if (!ok && !(e && !std::strcmp(e, "1"))) return;
    }
    // The turns: the streamed layers' visits in the order they run (a loop's layers once a pass)
    std::vector<int> visits;
    {
        const std::set<int> in(ls.begin(), ls.end());
        auto add = [&](int i) { if (in.count(i)) visits.push_back(i); };
        const Hparams& hp = hp_;
        if (hp.looped()) {
            for (int i = 0; i < hp.loop_lo; ++i) add(i);
            for (int p = 0; p < hp.loop_passes; ++p) for (int i = hp.loop_lo; i < hp.loop_hi; ++i) add(i);
            for (int i = hp.loop_hi; i < hp.n_layer; ++i) add(i);
        } else visits = ls;
    }
    static const bool dbg = std::getenv("TIERLM_STREAM_DEBUG") != nullptr;
    if (dbg) std::fprintf(stderr, "stream: %zu layers, %zu bytes a slot\n", ls.size(), per);
    Stream& S = stream_;
    S.copy = ggml_backend_dev_init(dev, nullptr);
    S.ev[0] = S.copy ? ggml_backend_event_new(dev) : nullptr;
    S.ev[1] = S.copy ? ggml_backend_event_new(dev) : nullptr;
    S.buf = S.ev[0] && S.ev[1] ? ggml_backend_buft_alloc_buffer(vbuft, 2 * per) : nullptr;
    if (!S.buf) {
        std::fprintf(stderr, "note: long prompts: no second GPU queue or no room for its two slots (%.0f MB); copied as before\n", 2.0 * per / 1048576.0);
        for (auto*& e : S.ev) { if (e) ggml_backend_event_free(e); e = nullptr; }
        if (S.copy) ggml_backend_free(S.copy);
        S.copy = nullptr;
        return;
    }
    if (dbg) std::fprintf(stderr, "stream: queue, events and slots made\n");
    ggml_init_params ip{ 8 * visits.size() * ggml_tensor_overhead() + 1024, nullptr, /*no_alloc=*/true };
    S.ctx = ggml_init(ip);
    char* base = (char*)ggml_backend_buffer_get_base(S.buf);
    size_t zero_need = 0;
    for (int i : ls) layers_[i].stream_turn = 0;                     // (streamed: see visits for when)
    for (size_t k = 0; k < visits.size(); ++k) {
        Layer& L = layers_[visits[k]];
        size_t off = (k % 2) * per;
        S.pads.emplace_back();
        auto slot = [&](const ggml_tensor* src) -> ggml_tensor* {
            if (!src) return nullptr;
            ggml_tensor* t = ggml_dup_tensor(S.ctx, src);
            ggml_backend_tensor_alloc(S.buf, t, base + off);
            // CUDA pads a quantized tensor whose rows aren't a multiple of 512 wide and its matrix kernels read the
            // padding expecting zeros; the two layers sharing a slot lay out differently, so one's padding can hold
            // the other's weights (read as NaN scales: the reply came out as "!!!!"). Zeroed after each copy.
            const size_t pad = ggml_backend_buft_get_alloc_size(vbuft, src) - ggml_nbytes(src);
            if (pad > 0) {
                ggml_tensor* p = ggml_new_tensor_1d(S.ctx, GGML_TYPE_I8, (int64_t)pad);
                ggml_backend_tensor_alloc(S.buf, p, (char*)t->data + ggml_nbytes(src));
                S.pads.back().push_back(p);
                zero_need = std::max(zero_need, pad);
            }
            off += bytes_of(src);
            return t;
        };
        S.slots.push_back({slot(L.gate_up_xc), slot(L.gate_xc), slot(L.up_xc), slot(L.down_xc)});
        if (dbg && (k == 0 || k + 1 == visits.size())) std::fprintf(stderr, "stream: turn %zu (layer %d)'s slot tensors made\n", k, visits[k]);
    }
    if (zero_need) {
        S.zeros = ggml_backend_buft_alloc_buffer(host, zero_need);
        if (!S.zeros) { std::fprintf(stderr, "note: long prompts: no pinned memory for the slots' padding; copied as before\n"); return; }
        ggml_backend_buffer_clear(S.zeros, 0);
    }
    S.layers = ls;
    S.visits = visits;
    S.bytes = 2 * per;
    if (visits.size() > ls.size())
        std::fprintf(stderr, "long prompts: %zu split layers' RAM experts streamed through two %.0f MB VRAM slots, %zu times a step (the loop's passes)\n",
                     ls.size(), per / 1048576.0, visits.size());
    else
        std::fprintf(stderr, "long prompts: %zu split layers' RAM experts streamed through two %.0f MB VRAM slots\n", ls.size(), per / 1048576.0);
}

bool Model::stream_ready(int n_tok) const {
    static const int offload_batch = [] { const char* e = getenv("GGML_OP_OFFLOAD_MIN_BATCH"); return e ? atoi(e) : 32; }();
    return !stream_.layers.empty() && stream_.buf && n_tok >= std::max(offload_batch, stream_min_) &&
           !std::getenv("TIERLM_OPPROF") && !std::getenv("TIERLM_TRACE");
}

void Model::stream_send(int turn) {
    if (turn < 0 || turn >= (int)stream_.visits.size()) return;
    const Layer& L = layers_[stream_.visits[turn]];
    const auto& sl = stream_.slots[turn];
    const std::pair<ggml_tensor*, ggml_tensor*> parts[4] = { {sl[0], L.gate_up_xc}, {sl[1], L.gate_xc},
                                                             {sl[2], L.up_xc}, {sl[3], L.down_xc} };
    for (auto [dst, src] : parts)
        if (dst && src) { ggml_backend_tensor_set_async(stream_.copy, dst, src->data, 0, ggml_nbytes(src)); stream_sent_ += (double)ggml_nbytes(src); }
    const void* z = stream_.zeros ? ggml_backend_buffer_get_base(stream_.zeros) : nullptr;
    for (ggml_tensor* p : stream_.pads[turn]) if (z) ggml_backend_tensor_set_async(stream_.copy, p, z, 0, ggml_nbytes(p));
    ggml_backend_event_record(stream_.ev[turn % 2], stream_.copy);
}

// Reserves compute memory once, for the largest steps there will ever be, so it is not planned again on every token:
// a full batch at the end of the longest span it is read over and, in a longer context, the last (smaller) batch at
// the context's end. The memory goes with tokens + tokens x span + span, so between those two it is never more.
// Then the check of guesses, whose graph is kept on this scheduler (check_main_): 5 tokens wide (a DFlash drafter: its block), when that is a small
// part of the card (1/32: on a small card the memory holds weights that matter more, and a check that needs more
// makes the scheduler grow when it comes, as before); check_width_ becomes the widest check that fits in what is
// reserved by then, so a wider one is only made where it costs nothing.
// probe (TIERLM_MEM_PROBE=1, developers): prints what steps of other sizes would need, without reserving them.
bool Model::reserve_worst(bool probe) {
    const int n_res = std::min(own_prompts_ ? std::min(batch_, 256) : batch_, max_ctx_);   // (own_prompts_: ggml's graph is the fallback only)
    std::vector<std::pair<int, int>> steps;                        // (tokens, where the cache ends)
    if (probe) {
        for (int end : {16384, 65536, 131072, 262144})
            for (int n : {256, 1024, 2048, 4096, 8192})
                if (end <= max_ctx_ && n <= end) steps.push_back({n, end});
    } else if (hp_.dsv4 || batch_span_ <= 0 || max_ctx_ <= batch_span_ || own_prompts_) {
        // (own_prompts_: batch_at never gives ggml more than n_res; a second, wider step here kept 4.5 GB of the card empty)
        steps.push_back({n_res, max_ctx_});
    } else {
        steps.push_back({n_res, std::max(n_res, batch_span_)});
        const int G = batch_gran_;
        int b = G;
        while (b + G <= batch_ && (int64_t)(b + G) * max_ctx_ <= (int64_t)batch_ * batch_span_) b += G;
        steps.push_back({std::min(b, max_ctx_), max_ctx_});
    }
    // (split context memory in pieces: long contexts' prompt steps are smaller, see kv_stream_batch_cap)
    if (!probe) for (auto& st : steps) st.first = std::max(1, std::min(st.first, kv_stream_batch_cap(kv_span(st.second))));
    static const bool dbg = std::getenv("TIERLM_STREAM_DEBUG") != nullptr;
    const int nb = ggml_backend_sched_get_n_backends(sched_);
    // What a graph would need on the first GPU. Measuring lets go of the scheduler's own memory when the graph is
    // bigger than it (ggml frees the buffer it would have to grow), so everything is measured first and reserved last.
    auto gpu_size = [&](ggml_cgraph* gf) -> size_t {
        std::vector<size_t> sizes((size_t)nb, 0);
        ggml_backend_sched_reserve_size(sched_, gf, sizes.data());
        ggml_backend_sched_reset(sched_);
        for (int i = 0; i < nb; ++i) if (!gpus_.empty() && ggml_backend_sched_get_backend(sched_, i) == gpus_[0]) return sizes[i];
        return 0;
    };
    auto step_graph = [&](int n, int end) {
        qsa_long_ = qsa_gpu_ = !qsa_.empty() && kv_span(end) % qsa_[0].ratio == 0;   // (QSA: room for the GPU's masks)
        stream_on_ = stream_ready(n);
        if (dbg) std::fprintf(stderr, "stream: building the graph of %d tokens ending at %d (streamed: %d)\n", n, end, (int)stream_on_);
        Graph g = hp_.dsv4 ? build_dsv4(n, end - n, true, 1, false, nullptr) : build(n, end, true);
        qsa_long_ = qsa_gpu_ = stream_on_ = false;
        pin_cpu_layers(g);
        return g;
    };
    auto check_graph = [&](int w) {
        qsa_long_ = qsa_gpu_ = !qsa_.empty() && max_ctx_ % qsa_[0].ratio == 0;
        Graph g = build(w, max_ctx_, true, w, true, w, nullptr, &check_mem(w));
        qsa_long_ = qsa_gpu_ = false;
        pin_cpu_layers(g);
        return g;
    };
    auto check_size = [&](int w) -> size_t { Graph g = check_graph(w); const size_t sz = gpu_size(g.gf); ggml_free(g.ctx); return sz; };
    const bool checks = check_main_ && !hp_.dsv4 && !gpus_.empty();
    if (probe) {
        for (auto [n, end] : steps) {
            Graph g = step_graph(n, end);
            std::fprintf(stderr, "probe: %5d tokens ending at %6d: %.0f MB of VRAM\n", n, end, gpu_size(g.gf) / 1048576.0);
            ggml_free(g.ctx);
        }
        if (checks) for (int w : {2, 5, 7, 9}) if (w <= max_ctx_) std::fprintf(stderr, "probe: a check of %d tokens: %.0f MB of VRAM\n", w, check_size(w) / 1048576.0);
        return true;                                                   // (the caller reserves again)
    }
    // The check of the draft block's guesses stays placed on this scheduler: room for one of w0 tokens (TIERLM_PLAN_WIDTH,
    // default 5: 4 guesses; with a DFlash drafter its block) if the prompt steps don't already give it and it's a small share of the card; and the widest
    // check that fits in what is reserved is noted (check_width).
    int w_res = 0;
    if (checks) {
        size_t have = 0;
        for (auto [n, end] : steps) { Graph g = step_graph(n, end); have = std::max(have, gpu_size(g.gf)); ggml_free(g.ctx); }
        const char* we = std::getenv("TIERLM_PLAN_WIDTH");
        // (with a DFlash drafter: a whole block, 8 for Qwen4's: its guesses come all at once)
        const int w0 = std::min(we ? std::max(2, std::atoi(we)) : dfl_ ? std::min(9, std::max(5, dfl_->cf.block)) : 5, max_ctx_);
        size_t vfree = 0, vtotal = 0;
        device_memory(vfree, vtotal);
        const size_t c0 = check_size(w0);
        if (c0 > have && (std::getenv("TIERLM_PLANS") || (vtotal > 0 && c0 <= vtotal / 32))) { w_res = w0; have = c0; }
        check_width_ = w0;
        for (int w = 9; w > w0; --w) if (w <= max_ctx_ && check_size(w) <= have) { check_width_ = w; break; }
    }
    if (std::getenv("TIERLM_RESERVE_LOG"))                            // (what each engine's working memory must hold for each step)
        for (auto [n, end] : steps) {
            Graph g = step_graph(n, end);
            std::vector<size_t> sizes((size_t)nb, 0);
            ggml_backend_sched_reserve_size(sched_, g.gf, sizes.data());
            const int n_splits = ggml_backend_sched_get_n_splits(sched_);
            ggml_backend_sched_reset(sched_);
            for (int i = 0; i < nb; ++i)
                std::fprintf(stderr, "reserve: %d tokens ending at %d: %s wants %.0f MB (%d graph nodes, %d parts)\n", n, end,
                             ggml_backend_name(ggml_backend_sched_get_backend(sched_, i)), sizes[i] / 1048576.0, ggml_graph_n_nodes(g.gf), n_splits);
            ggml_free(g.ctx);
        }
    bool ok = true;
    for (auto [n, end] : steps) {
        Graph g = step_graph(n, end);
        ok = ggml_backend_sched_reserve(sched_, g.gf) && ok;
        ggml_free(g.ctx);
    }
    if (w_res > 0) {
        Graph g = check_graph(w_res);
        ok = ggml_backend_sched_reserve(sched_, g.gf) && ok;
        ggml_free(g.ctx);
    }
    return ok;
}

uint64_t Model::kv_staging_bytes() const {
    if (!kv_stream_) return 0;
    uint64_t row = 0;                                              // one cache row of the largest streamed layer, K + V
    for (const Layer& L : layers_)
        if (L.index < (int)kv_ram_.size() && kv_ram_[L.index] && L.k_cache && L.v_cache)
            row = std::max<uint64_t>(row, L.k_cache->nb[2] + L.v_cache->nb[2]);
    // (cut into pieces: two of them, one in use and the next being copied; else the layer's whole context)
    if (kv_chunk_rows(1, max_ctx_) > 0 && (uint64_t)max_ctx_ * row > kKvStageWhole)
        return 2 * (uint64_t)std::min(kv_chunk_rows(1, max_ctx_), max_ctx_) * row;
    return (uint64_t)max_ctx_ * row;
}
bool Model::kv_chunk_any() const { return kv_stream_ || std::getenv("TIERLM_KV_CHUNK") != nullptr; }
int Model::kv_chunk_rows(int n_tok, int n_kv) const {
    static const int env = [] { const char* e = std::getenv("TIERLM_KV_CHUNK"); return e ? std::max(0, std::atoi(e)) : -1; }();
    // (never more than kKvPiecesMax pieces: each is about 30 graph nodes a layer, and 4 connections x 256K in pieces
    // of 1,024 rows overflowed the graph's memory on an RTX 5090)
    const int least = (int)(((int64_t)n_kv + kKvPiecesMax - 1) / kKvPiecesMax + 255) / 256 * 256;
    if (env >= 0) return env == 0 ? 0 : std::max({256, env / 256 * 256, least});
    // Below 128K rows the whole context is copied at once, as before (q8_0, Qwen3.8-27B: about 0.6 GB with the
    // 16-bit copies of a prompt step), and a prompt step keeps its full size.
    if (n_kv < 131072) return 0;
    {   // (and whole above that while a layer's context is little enough to have on the card at once: kKvWholeMax)
        uint64_t row = 0;
        bool quant = false;
        for (const Layer& L : layers_)
            if (L.k_cache && L.v_cache) {
                row = std::max<uint64_t>(row, L.k_cache->nb[2] + L.v_cache->nb[2]);
                quant = quant || ggml_is_quantized(L.k_cache->type);
            }
        if ((uint64_t)n_kv * row * (quant ? 3 : 1) <= kKvWholeMax) return 0;
    }
    // Up to 32K rows; fewer when a step has many tokens, so a piece's scores (rows x tokens x heads, 4 bytes, a few
    // copies) stay under about 64 MB each: 32K rows up to 12 tokens with 40 heads, 3K rows for a prompt step of 128.
    const int64_t per_row = (int64_t)std::max(1, n_tok) * std::max(1, hp_.n_head) * 4;
    const int64_t rows = ((int64_t)64 << 20) / per_row;
    return std::max(least, (int)std::clamp<int64_t>(rows / 256 * 256, 1024, 32768));
}
// A prompt step over streamed context in pieces: tokens x the context's rows x heads x 4 bytes over kKvPiecesMax pieces
// stays under about 128 MB a piece (its scores; a few copies), so long contexts take fewer tokens a step (Qwen3.8-27B,
// 24 heads: about 650 tokens at 128K rows, 80 at 1M). INT_MAX when there are no pieces.
int Model::kv_stream_batch_cap(int n_kv) const {
    if (!kv_stream_ || std::getenv("TIERLM_KV_CHUNK") || kv_chunk_rows(1, n_kv) <= 0) return INT_MAX;
    const int64_t limit = ((int64_t)128 << 20) * kKvPiecesMax / ((int64_t)std::max(1, hp_.n_head) * 4);
    return (int)std::max<int64_t>(16, limit / std::max(1, n_kv) / 16 * 16);
}

int Model::batch_at(int n_past) const {
    if (own_prompts_) return tlm_on_ ? batch_ : std::min(batch_, 256);
    const int G = batch_gran_;                                     // (256; Inkling 2: 16)
    if (batch_span_ <= 0 || batch_ <= G) return std::min(batch_, kv_stream_batch_cap(kv_span(std::min(max_ctx_, n_past + batch_))));
    const int64_t most = (int64_t)batch_ * batch_span_;            // tokens x span of the largest step
    int b = batch_;
    // (the span a step of b tokens ends at: found from the top, in whole granules)
    while (b > G && (int64_t)b * kv_span(std::min(max_ctx_, n_past + b)) > most) b -= G;
    b = std::max(G, b);
    return std::min(b, kv_stream_batch_cap(kv_span(std::min(max_ctx_, n_past + b))));
}

} // namespace tierlm
