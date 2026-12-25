// (0.9.13) VRAM lent to experts: see Model::lend_ in model.h.
#include "model.h"
#include "backends.h"
#include "ggml-backend.h"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace tierlm {

int Model::lent_experts() const {
    int n = 0;
    for (const LendLayer& dl : lend_) n += (int)dl.expert.size();
    return n;
}

size_t Model::lent_bytes() const {
    size_t b = 0;
    for (const LendLayer& dl : lend_)
        for (const LendPart& p : dl.parts) b += dl.expert.size() * p.per;
    return b;
}

// A live layer's six maps, written whole from its places: its own experts (slot_of below H), its lent copies (slot_of
// above H, see lend_) and the rest in RAM. Between steps only (no step reads them now).
void Model::lend_maps(size_t k) {
    const LiveLayer& ll = live_[k];
    const int E = hp_.n_expert;
    std::vector<int32_t> mh((size_t)E), mc((size_t)E);
    std::vector<float> mk((size_t)E), hb((size_t)E);
    for (int e = 0; e < E; ++e) {
        const int s = ll.slot_of[e];
        const bool vram = s >= 0;
        mh[e] = vram ? s : ll.H;                                  // (H: the zero expert)
        mc[e] = vram ? (ll.mapped ? E : E - ll.H) : ll.cold_of[e];   // (E - H: the RAM part's zero expert; the file has none: E, skipped)
        mk[e] = vram ? 1.0f : 0.0f;
        hb[e] = vram ? 0.0f : -1e9f;
    }
    ggml_backend_tensor_set(ll.map_hot, mh.data(), 0, sizeof(int32_t) * E);
    ggml_backend_tensor_set(ll.map_cold, mc.data(), 0, sizeof(int32_t) * E);
    ggml_backend_tensor_set(ll.mask, mk.data(), 0, sizeof(float) * E);
    if (ll.map_hot_g) ggml_backend_tensor_set(ll.map_hot_g, mh.data(), 0, sizeof(int32_t) * E);
    if (ll.hot_bias_g) ggml_backend_tensor_set(ll.hot_bias_g, hb.data(), 0, sizeof(float) * E);
    if (ll.hot_mask_g) ggml_backend_tensor_set(ll.hot_mask_g, mk.data(), 0, sizeof(float) * E);
}

// Every lent copy given back: the maps first (their experts are in RAM again), then the memory, once nothing queued
// reads it. A long prompt's step does this before it is built, so its working memory has the room.
void Model::lend_drop() {
    if (!lend_buf_) return;
    bool any = false;
    for (size_t k = 0; k < lend_.size() && k < live_.size(); ++k) {
        LendLayer& dl = lend_[k];
        if (dl.expert.empty()) continue;
        LiveLayer& ll = live_[k];
        for (int e : dl.expert) ll.slot_of[e] = -1;
        dl.expert.clear();
        lend_maps(k);
        any = true;
    }
    if (!gpus_.empty()) ggml_backend_synchronize(gpus_[0]);
    size_t freed = 0;
    for (LendLayer& dl : lend_)
        for (LendPart& p : dl.parts)
            if (p.mapped > p.perm) {
                freed += lend_decommit_(lend_buf_, p.at + p.perm, p.mapped - p.perm);
                p.mapped = p.perm;
            }
    lend_full_ = false;
    static const bool log = std::getenv("TIERLM_LEND_LOG") != nullptr;
    if (log && (any || freed)) std::fprintf(stderr, "VRAM lent: given back for a long prompt (%.2f GB unmapped)\n", freed / 1e9);
}

// Up to max_experts more copies of the busiest experts in RAM, while the card has room beyond lend_margin_ (and a VRAM
// limit's). Their bytes are queued on the card's queue, so the step about to run sees them; the maps are written
// after. Called once a step's graph is allocated, so its working memory is already taken from what's free.
void Model::lend_fill(int max_experts) {
    if (!lend_buf_ || lend_full_ || gpus_.empty() || max_experts <= 0) return;
    ggml_backend_t gpu = gpus_[0];
    size_t fr = 0, tot = 0;
    ggml_backend_dev_memory(ggml_backend_get_device(gpu), &fr, &tot);
    long long room = (long long)fr - ((long long)limit_hide_mb_ << 20) - (long long)lend_margin_;
    if (room <= 0) {
        lend_full_ = true;
        static const bool log = std::getenv("TIERLM_LEND_LOG") != nullptr;
        if (log) std::fprintf(stderr, "VRAM lent: full at %lld MB free (margin %zu MB); main compute buffers %zu MB\n",
                              (long long)(fr >> 20) - limit_hide_mb_, lend_margin_ >> 20,
                              sched_ ? ggml_backend_sched_get_buffer_size(sched_, gpu) >> 20 : (size_t)0);
        return;
    }
    const int E = hp_.n_expert;
    struct Cand { float s; int k, e; };
    std::vector<Cand> cs;
    for (size_t k = 0; k < lend_.size() && k < live_.size(); ++k) {
        const LendLayer& dl = lend_[k];
        if (dl.parts.empty() || (int)dl.expert.size() >= dl.cap) continue;
        const LiveLayer& ll = live_[k];
        for (int e = 0; e < E; ++e)
            if (ll.slot_of[e] < 0 && ll.cold_of[e] >= 0 && ll.score[e] > 0.0f) cs.push_back({ll.score[e], (int)k, e});
    }
    static const bool why = std::getenv("TIERLM_LEND_LOG") != nullptr;
    if (cs.empty()) {
        lend_full_ = true;
        if (why) std::fprintf(stderr, "VRAM lent: no expert in RAM has been used yet, or every layer's room is taken (%zu layers)\n", lend_.size());
        return;
    }
    const size_t n_take = std::min(cs.size(), (size_t)max_experts * 4);   // (more than needed: some layers fill up)
    std::partial_sort(cs.begin(), cs.begin() + n_take, cs.end(), [](const Cand& a, const Cand& b) { return a.s > b.s; });
    const size_t g = lend_gran_;
    auto up = [g](size_t x) { return (x + g - 1) / g * g; };
    std::vector<char> touched(lend_.size(), 0);
    int n = 0;
    for (size_t i = 0; i < n_take && n < max_experts && !lend_full_; ++i) {
        const Cand& c = cs[i];
        LendLayer& dl = lend_[c.k];
        LiveLayer& ll = live_[c.k];
        if ((int)dl.expert.size() >= dl.cap || ll.slot_of[c.e] >= 0) continue;
        const size_t j = dl.expert.size();
        // map more of each part's room where slot j isn't mapped yet: 16 MB at a time (fewer pieces), never past it
        std::vector<size_t> grow(dl.parts.size(), 0);
        long long need = 0;
        for (size_t q = 0; q < dl.parts.size(); ++q) {
            const LendPart& p = dl.parts[q];
            const size_t want = (j + 1) * p.per + p.pad;
            if (want <= p.mapped) continue;
            const size_t end = up(p.at + p.cap + p.pad) - p.at;           // (the room's last piece ends here)
            size_t gsz = up(want - p.mapped);                    // (a piece of the card's granularity at a time: 2 MB)
            gsz = std::min(gsz, end - p.mapped);
            grow[q] = gsz;
            need += (long long)gsz;
        }
        if (need > room) { lend_full_ = true; if (why) std::fprintf(stderr, "VRAM lent: the next one needs %lld MB, %lld are free\n", need >> 20, room >> 20); break; }
        bool ok = true;
        for (size_t q = 0; q < dl.parts.size() && ok; ++q) {
            if (!grow[q]) continue;
            LendPart& p = dl.parts[q];
            if (lend_commit_(lend_buf_, p.at + p.mapped, grow[q])) p.mapped += grow[q];
            else ok = false;
        }
        room -= need;
        if (!ok) { lend_full_ = true; if (why) std::fprintf(stderr, "VRAM lent: the card gave no memory\n"); break; }
        // the expert's bytes: from its RAM place (pinned when the weights are) into lent slot j
        for (size_t q = 0; q < dl.parts.size() && q < ll.parts.size(); ++q) {
            const LendPart& p = dl.parts[q];
            const uint8_t* in_pool = pool_ && pool_->has(ll.layer, c.e) ? pool_->at(ll.layer, pool_part(ll.layer, ll.parts[q].cold))[c.e] : nullptr;
            const char* src = in_pool ? (const char*)in_pool : (const char*)ll.parts[q].cold->data + (size_t)ll.cold_of[c.e] * p.per;
            ggml_backend_tensor_set_async(gpu, p.view, src, (size_t)(ll.H + 1 + j) * p.per, p.per);
        }
        if (pool_ && pool_->has(ll.layer, c.e)) { ggml_backend_synchronize(gpu); pool_->drop(ll.layer, c.e); }   // (its bytes have been read: the place is free)
        dl.expert.push_back(c.e);
        ll.slot_of[c.e] = ll.H + 1 + (int)j;
        touched[c.k] = 1;
        ++n;
    }
    for (size_t k = 0; k < touched.size(); ++k) if (touched[k]) lend_maps(k);
    static const bool log = std::getenv("TIERLM_LEND_LOG") != nullptr;
    if (n && (log || lend_full_)) {
        static int told = 0;
        if (log || told++ < 3)
            std::fprintf(stderr, "VRAM lent: %d experts in VRAM beyond the fixed set (%.2f GB)%s\n", lent_experts(), lent_bytes() / 1e9,
                         lend_full_ ? ": the card is full" : "");
    }
}

// Before a step is built: a long prompt's step gives the lent copies back (its working memory needs the room); the
// first reply step after one gives back the long steps' working memory (the scheduler's buffers, the GPU engine's
// scratch), which the lent copies then take.
void Model::lend_before_step(int n_tok) {
    if (!lend_buf_) return;
    if (n_tok > lend_keep_tok_) {
        if (lent_experts() > 0) lend_drop();
        if (!stream_park_.empty() && !stream_unpark())
            std::fprintf(stderr, "VRAM lent: the stream's VRAM slots couldn't be made again: this prompt goes without them\n");
        lend_after_prompt_ = true;
        return;
    }
    if (lend_after_prompt_) {
        lend_after_prompt_ = false;
        static const bool log = std::getenv("TIERLM_LEND_LOG") != nullptr;
        auto free_mb = [&]() -> long long {
            size_t fr = 0, tot = 0;
            if (!gpus_.empty()) ggml_backend_dev_memory(ggml_backend_get_device(gpus_[0]), &fr, &tot);
            return (long long)(fr >> 20) - limit_hide_mb_;
        };
        const long long f0 = log ? free_mb() : 0;
        const size_t sb = sched_ && !gpus_.empty() ? ggml_backend_sched_get_buffer_size(sched_, gpus_[0]) : 0;
        drop_plans();                                            // (graphs placed in the buffers about to go)
        if (sched_) ggml_backend_sched_release_buffers(sched_);
        const long long f1 = log ? free_mb() : 0;
        if (lend_trim_ && !gpus_.empty()) lend_trim_(gpus_[0]);
        stream_park();
        const long long f2 = log ? free_mb() : 0;
        if (log) std::fprintf(stderr, "VRAM lent: after a long prompt, %lld MB free; %lld after its compute buffers (%zu MB) went, %lld "
                                      "after the engine's scratch and the stream's slots (%zu MB)\n", f0, f1, sb >> 20, f2,
                              stream_park_size_ >> 20);
        lend_full_ = false;
    }
}

// After a reply step's graph is allocated (its working memory taken): lend a few more, a step at a time, so the
// copies ride along with the reply instead of holding up its first token.
void Model::lend_after_alloc(int n_tok) {
    if (!lend_buf_ || n_tok > lend_keep_tok_ || lend_full_) return;
    static const int per_step = [] { const char* e = std::getenv("TIERLM_LEND_STEP"); return e ? std::max(1, std::atoi(e)) : 48; }();
    lend_fill(per_step);
}

// The stream's slots (setup_stream) given back: the buffer freed, each slot tensor's place in it kept.
void Model::stream_park() {
    if (!stream_.buf || !stream_.ctx) return;
    if (stream_.copy) ggml_backend_synchronize(stream_.copy);
    const char* base = (const char*)ggml_backend_buffer_get_base(stream_.buf);
    stream_park_.clear();
    for (ggml_tensor* t = ggml_get_first_tensor(stream_.ctx); t; t = ggml_get_next_tensor(stream_.ctx, t))
        if (t->buffer == stream_.buf) stream_park_.push_back({t, (size_t)((const char*)t->data - base)});
    stream_park_size_ = ggml_backend_buffer_get_size(stream_.buf);
    ggml_backend_buffer_free(stream_.buf);
    stream_.buf = nullptr;
    for (auto& [t, off] : stream_park_) { t->buffer = nullptr; t->data = nullptr; }
}

// ... and made again before a long prompt: a new buffer, each tensor at its old place in it
bool Model::stream_unpark() {
    if (stream_park_.empty() || gpus_.empty()) return false;
    ggml_backend_buffer_t b = ggml_backend_buft_alloc_buffer(ggml_backend_get_default_buffer_type(gpus_[0]), stream_park_size_);
    if (!b) return false;
    char* base = (char*)ggml_backend_buffer_get_base(b);
    for (auto& [t, off] : stream_park_) { t->buffer = b; t->data = base + off; }
    stream_.buf = b;
    stream_park_.clear();
    return true;
}

}  // namespace tierlm
