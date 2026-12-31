// (0.9.13) VRAM lent to experts: see Model::lend_ in model.h.
#include "tmem.h"
#include "model.h"
#include "backends.h"
#include "card_mem.h"
#include <algorithm>
#include <chrono>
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
        mc[e] = vram || ll.cold_of[e] < 0 ? (ll.mapped ? E : hp_.n_expert_at(ll.layer) - ll.H) : ll.cold_of[e];   // (E - H: the RAM part's zero expert; the file has none: E, skipped)
        mk[e] = vram ? 1.0f : 0.0f;
        hb[e] = vram ? 0.0f : -1e9f;
    }
    tmem::write(ll.map_hot, mh.data(), 0, sizeof(int32_t) * E);
    tmem::write(ll.map_cold, mc.data(), 0, sizeof(int32_t) * E);
    tmem::write(ll.mask, mk.data(), 0, sizeof(float) * E);
    if (ll.map_hot_g) tmem::write(ll.map_hot_g, mh.data(), 0, sizeof(int32_t) * E);
    if (ll.hot_bias_g) tmem::write(ll.hot_bias_g, hb.data(), 0, sizeof(float) * E);
    if (ll.hot_mask_g) tmem::write(ll.hot_mask_g, mk.data(), 0, sizeof(float) * E);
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
    if (!gpus_.empty()) tmem::queue_wait(gpus_[0]);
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

// Part of the lent copies given back: every layer's last ones, the least busy when they were lent, the same share of each.
void Model::lend_trim(long long bytes) {
    if (!lend_buf_) return;
    size_t freed = 0;
    while ((long long)freed < bytes && lent_experts() > 0) {
        const double share = std::min(1.0, 1.05 * (double)(bytes - (long long)freed) / (double)std::max<size_t>(1, lent_bytes()));
        for (size_t k = 0; k < lend_.size() && k < live_.size(); ++k) {
            LendLayer& dl = lend_[k];
            if (dl.expert.empty()) continue;
            const size_t go = std::min(dl.expert.size(), (size_t)(share * dl.expert.size()) + 1);
            for (size_t i = 0; i < go; ++i) { live_[k].slot_of[dl.expert.back()] = -1; dl.expert.pop_back(); }
            lend_maps(k);
        }
        if (!gpus_.empty()) tmem::queue_wait(gpus_[0]);
        const size_t g = lend_gran_;
        for (LendLayer& dl : lend_)
            for (LendPart& p : dl.parts) {
                const size_t keep = std::max(p.perm, dl.expert.empty() ? (size_t)0 : dl.expert.size() * p.per + p.pad);
                const size_t from = (p.at + keep + g - 1) / g * g - p.at;    // (whole pieces only, what its last expert reaches into stays)
                if (p.mapped <= from) continue;
                const size_t f = lend_decommit_(lend_buf_, p.at + from, p.mapped - from);
                p.mapped -= f;
                freed += f;
            }
    }
    lend_full_ = false;
}

// ---- the prompt reader's memory (see prompt_lend_ in engine.inc) ----
void* Model::prompt_range(size_t bytes) {
    if (!prompt_lend_ || !lend_buf_ || gpus_.empty()) return nullptr;
    prompt_mem_give();
    tmem::place_free(prompt_mem_);
    prompt_mem_ = nullptr;
    const CardMem cm = card_mem(gpus_[0]);
    if (!cm.alloc) return nullptr;
    prompt_mem_ = cm.alloc(cm.dev, bytes);
    return prompt_mem_ ? tmem::place_base(prompt_mem_) : nullptr;
}

void Model::prompt_mem_give() {
    prompt_step_ = -1;
    if (!prompt_mapped_) return;
    if (!gpus_.empty()) tmem::queue_wait(gpus_[0]);           // (the engine waited for its own work at the prompt's end)
    lend_decommit_(prompt_mem_, 0, tmem::place_size(prompt_mem_));
    prompt_mapped_ = 0;
    lend_full_ = false;
}

void Model::prompt_mem_step(int n_tok) {
    if (!prompt_mem_) return;
    if (n_tok <= 16) { prompt_mem_give(); return; }
    if (!prompt_mapped_ && n_tok <= prompt_lend_min_) return;
    // Pieces past 2,048 tokens: only as much of the range as this step's tokens need, and the next smaller size where there is no room.
    // A longer step after a short one: given back and taken again, once for each size
    constexpr int kSteps = 4;
    int pn[kSteps] = {};
    size_t pb[kSteps] = {};
    const int ns = engine_steps(pn, pb, kSteps);
    int at = 0;
    while (at + 1 < ns && pn[at] < n_tok) ++at;
    if (prompt_mapped_ && at <= prompt_step_) return;
    if (prompt_mapped_ && ns < 2) return;
    prompt_mem_give();
    prompt_step_ = at;
    const size_t whole = tmem::place_size(prompt_mem_), gran = std::max<size_t>(1, card_mem(gpus_[0]).granule);
    size_t need = whole;
    auto room = [&]() -> long long {
        size_t fr = 0, tot = 0;
        tmem::dev_memory(tmem::queue_device(gpus_[0]), &fr, &tot);
        return (long long)fr - ((long long)limit_hide_mb_ << 20) - (long long)lend_margin_;
    };
    static const bool log = std::getenv("TIERLM_LEND_LOG") != nullptr;
    const int had = lent_experts();
    long long r = room();
    long long back = 0;                                       // (what the lent experts could give: too little, and they stay)
    for (const LendLayer& dl : lend_) for (const LendPart& p : dl.parts) back += (long long)(p.mapped - p.perm);
    for (int i = at; i >= 0 && !prompt_mapped_; --i) {
        need = ns > 0 ? std::min(whole, (pb[i] + gran - 1) / gran * gran) : whole;
        if (r < (long long)need && r + back < (long long)need) continue;
        if (r < (long long)need) {
            lend_trim((long long)need - r);
            r = room();
            back = 0;
            for (const LendLayer& dl : lend_) for (const LendPart& p : dl.parts) back += (long long)(p.mapped - p.perm);
        }
        if (r < (long long)need || !lend_commit_(prompt_mem_, 0, need)) continue;
        if (ns > 0 && !engine_use_piece(pn[i])) { lend_decommit_(prompt_mem_, 0, whole); break; }
        prompt_mapped_ = need;
        static bool said = false;
        if (i < at && !said) {
            said = true;
            std::fprintf(stderr, "engine: this prompt is read %d tokens at once, not %d (the card has no room for more now)\n", pn[i], pn[at]);
        }
    }
    static bool told = false;
    if (!prompt_mapped_ && !told) {
        told = true;
        std::fprintf(stderr, "engine: a prompt is read 16 tokens at a time (its working memory needs %zu MB, the card has %lld)\n", need >> 20, std::max(0LL, r >> 20));
    }
    if (log) std::fprintf(stderr, "VRAM lent: the prompt reader %s %zu MB, %d of %d lent experts given back for it\n", prompt_mapped_ ? "has" : "didn't get", need >> 20, had - lent_experts(), had);
}

// Up to max_experts more copies of the busiest experts in RAM, while the card has room beyond lend_margin_ (and a VRAM
// limit's). Their bytes are queued on the card's queue, so the step about to run sees them; the maps are written
// after. Called after a step, so its working memory is already taken from what's free.
void Model::lend_fill(int max_experts) {
    if (!lend_buf_ || lend_full_ || gpus_.empty() || max_experts <= 0) return;
    Queue* gpu = gpus_[0];
    size_t fr = 0, tot = 0;
    tmem::dev_memory(tmem::queue_device(gpu), &fr, &tot);
    long long room = (long long)fr - ((long long)limit_hide_mb_ << 20) - (long long)lend_margin_;
    if (room <= 0) {
        lend_full_ = true;
        static const bool log = std::getenv("TIERLM_LEND_LOG") != nullptr;
        if (log) std::fprintf(stderr, "VRAM lent: full at %lld MB free (margin %zu MB)\n", (long long)(fr >> 20) - limit_hide_mb_, lend_margin_ >> 20);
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
            tmem::write_async(gpu, p.view, src, (size_t)(ll.H + 1 + j) * p.per, p.per);
        }
        if (pool_ && pool_->has(ll.layer, c.e)) { tmem::queue_wait(gpu); pool_->drop(ll.layer, c.e); }   // (its bytes have been read: the place is free)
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

// Between two steps, before the next one is built (no step reads the experts now, a guess that runs reads none): the card's free memory is
// looked at, ten times a second at most. Our own memory was taken when the experts were lent, so less than the margin means that
// another program took some (or that our working memory grew: the same answer).
void Model::lend_give_back() {
    static const bool on = std::getenv("TIERLM_LEND_GIVE") && std::getenv("TIERLM_LEND_GIVE")[0] == '1';
    if (!on || !lend_buf_ || gpus_.empty() || (!lend_gave_ && lent_experts() == 0)) return;
    const auto now = std::chrono::steady_clock::now();
    if (now - lend_look_ < std::chrono::milliseconds(100)) return;
    lend_look_ = now;
    constexpr long long kSlack = 64ll << 20, kSpare = 192ll << 20;   // (small ups and downs change nothing; lent again only with clearly more than the margin free)
    size_t fr = 0, tot = 0;
    tmem::dev_memory(tmem::queue_device(gpus_[0]), &fr, &tot);
    const long long left = (long long)fr - ((long long)limit_hide_mb_ << 20), margin = (long long)lend_margin_;
    static const bool log = std::getenv("TIERLM_LEND_LOG") != nullptr;
    if (left < margin - kSlack && lent_experts() > 0) {
        const int had = lent_experts();
        lend_trim(margin - left);
        lend_full_ = true;                                        // (not lent again at once: see below)
        lend_gave_ = true;
        lend_spare_ = {};
        static int told = 0;
        if (log || told++ < 3)
            std::fprintf(stderr, "VRAM lent: another program needs card memory (%lld MB were free, %lld are kept for others): %d of %d lent experts given back in %.1f ms\n",
                         std::max(0ll, left >> 20), margin >> 20, had - lent_experts(), had,
                         std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - now).count());
        return;
    }
    if (!lend_gave_) return;
    if (left < margin + kSpare) { lend_spare_ = {}; return; }
    if (lend_spare_.time_since_epoch().count() == 0) lend_spare_ = now;
    if (now - lend_spare_ < std::chrono::seconds(3)) return;
    lend_gave_ = false;
    lend_spare_ = {};
    lend_full_ = false;                                           // (the steps after this one lend again, a few experts each)
    if (log) std::fprintf(stderr, "VRAM lent: %lld MB are free again, experts are lent once more\n", left >> 20);
}

// Before a step that needs much working memory: the lent copies are given back; the first small step after one lends again.
void Model::lend_before_step(int n_tok) {
    if (!lend_buf_) return;
    if (n_tok > lend_keep_tok_) {
        if (lent_experts() > 0) lend_drop();
        lend_after_prompt_ = true;
    } else if (lend_after_prompt_) {
        lend_after_prompt_ = false;
        lend_full_ = false;
    }
    lend_give_back();
}

// After a reply step: lend a few more, a step at a time, so the
// copies ride along with the reply instead of holding up its first token.
void Model::lend_after_alloc(int n_tok) {
    if (!lend_buf_ || n_tok > lend_keep_tok_ || lend_full_) return;
    static const int per_step = [] { const char* e = std::getenv("TIERLM_LEND_STEP"); return e ? std::max(1, std::atoi(e)) : 48; }();
    lend_fill(per_step);
}

}  // namespace tierlm
