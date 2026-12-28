// src/model/live.cpp: part of tierlm::Model, cut from src/model.cpp (S0, rebuild/contracts/SPLIT_PLAN.md).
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
#include "model.h"
#include "card_mem.h"
#include "gguf_split.h"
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

// (experts.inc: only with the DFlash drafter on the engine, whose guess has room for them; one conversation)
bool Model::moves_wait(int n_tok) const {
    static const bool on = !(std::getenv("TIERLM_LIVE_BESIDE") && std::getenv("TIERLM_LIVE_BESIDE")[0] == '0');
    return on && n_tok <= 16 && dfl_ && tlm_ && tlm_on_ && tlm_dfl_guess_ && seq_region_ <= 0;
}
void Model::moves_now() {
    if (!moves_tok_) return;
    std::lock_guard<std::recursive_mutex> dev_lock(device_mutex());   // (a guess isn't made under it)
    const int n = moves_tok_;
    moves_tok_ = 0;
    adapt_hot(moves_routing_, n);
    lend_after_alloc(n);
}

// Live hot experts: after each step, count which experts the router picked in each split layer, and move the most
// wanted ones that sit in RAM into VRAM in place of the least wanted ones there. Scores fade by 3% a token, so a
// conversation's current topic counts most; a newcomer must beat the expert it replaces clearly (x1.3 + 0.5),
// so two experts of about equal use don't keep swapping. Each step copies at most TIERLM_LIVE_MB (default 32 MB)
// and two experts per layer, starting at a different layer each step so all get their turn. The copy is from the
// RAM part (which holds every expert) into the VRAM slot; then the three small maps change. Results don't change:
// each pick is computed in whichever part holds it, as with a fixed set. Called with the device lock held, after
// the step's work is done, so no graph is using the slot.
void Model::adapt_hot(const std::vector<int32_t>& routing, int n_tok) {
    const Hparams& hp = hp_;
    const int E = hp.n_expert, K = hp.n_expert_used, NL = hp.n_layer;
    RamPool* const pool = pool_.get();
    // How much to move per step: a share of the step's own time (TIERLM_LIVE_SHARE, default 8%), from how long the
    // last steps took and how fast moves went, at most TIERLM_LIVE_MB (default 32). Measured on an RTX 3070 laptop with
    // Qwen3.6-35B-A3B over five subjects: a fixed 32 MB per word spent a quarter of the time moving experts and ran
    // slower than not moving them at all (28.1 against 30.7 tok/s); 8 MB, about 8% of the time, was the fastest (33.1),
    // 4 MB as fast (fewer moves, a lower VRAM share), 16 MB a little slower.
    static const size_t cap_bytes = [] { const char* e = std::getenv("TIERLM_LIVE_MB"); return (size_t)((e ? std::atof(e) : 32.0) * 1024 * 1024); }();
    static const double share = [] { const char* e = std::getenv("TIERLM_LIVE_SHARE"); return e ? std::atof(e) : 0.08; }();
    static const bool eager = std::getenv("TIERLM_LIVE_EAGER") != nullptr;   // tests: swap at every chance
    const auto now0 = std::chrono::steady_clock::now();
    const bool prompt = n_tok > 16;                                             // (a speculative check is a few tokens: a word's step)
    if (!prompt && live_last_.time_since_epoch().count() != 0) {
        const double step = std::chrono::duration<double, std::milli>(now0 - live_last_).count();
        if (step > 0 && step < 5000) live_step_ms_ = live_step_ms_ > 0 ? 0.8 * live_step_ms_ + 0.2 * step : step;
    }
    // (what a step may spend adds up while unused, so a budget smaller than one expert still moves one now and then)
    size_t allowance = (size_t)8 << 20;                                         // (until moves have been timed)
    if (live_step_ms_ > 0 && live_ms_per_mb_ > 0) allowance = (size_t)(share * live_step_ms_ / live_ms_per_mb_ * 1024 * 1024);
    size_t budget_bytes = std::min(cap_bytes, live_credit_ + allowance);
    if (prompt || eager) budget_bytes = cap_bytes;                              // a prompt: a long step (tests: every chance)
    static const double prompt_ms = [] { const char* e = std::getenv("TIERLM_LIVE_PROMPT_MS"); return e ? std::atof(e) : 250.0; }();
    static const double prompt_hit = [] { const char* e = std::getenv("TIERLM_LIVE_PROMPT_HIT"); return e ? std::atof(e) : 0.62; }();
    const uint64_t picks0 = live_stats_.picks, hits0 = live_stats_.hits;
    static const int per_layer = [] { const char* e = std::getenv("TIERLM_LIVE_PER_LAYER"); return e ? std::max(0, std::atoi(e)) : 2; }();
    static const float margin = [] { const char* e = std::getenv("TIERLM_LIVE_MARGIN"); return e ? (float)std::atof(e) : 1.3f; }();
    if ((int)routing.size() < n_tok * NL * K) return;
    // The RAM parts are kept in the file's layout in plain host memory (see the repack choice in load), so an expert
    // is one contiguous slice to copy. Anything else is never read back (a repacked buffer can't be).
    for (const LiveLayer& ll : live_)
        for (const LivePart& p : ll.parts)
            if (!tmem::place_is_host(p.cold->buffer)) return;
    const float decay = std::pow(0.97f, (float)n_tok);
    for (LiveLayer& ll : live_) {
        for (float& s : ll.score) s *= decay;
        for (int t = 0; t < n_tok; ++t)
            for (int k = 0; k < K; ++k) {
                const int e = routing[((size_t)t * NL + ll.layer) * K + k];
                if (e < 0 || e >= E) continue;
                ll.score[e] += 1.0f;
                live_stats_.picks++;
                if (ll.slot_of[e] >= 0) live_stats_.hits++;
            }
    }
    if (!extra_picks_.empty()) {                                     // the loop layers' later passes (Inkling 2)
        std::vector<int> at((size_t)NL, -1);
        for (size_t i = 0; i < live_.size(); ++i) at[live_[i].layer] = (int)i;
        for (int32_t le : extra_picks_) {
            const int l = le / E, e = le % E;
            if (l < 0 || l >= NL || at[l] < 0) continue;
            LiveLayer& ll = live_[at[l]];
            ll.score[e] += 1.0f;
            live_stats_.picks++;
            if (ll.slot_of[e] >= 0) live_stats_.hits++;
        }
    }
    // After a prompt batch whose picks the VRAM experts served poorly (a new subject): as many moves as pay, so the
    // reply starts with the prompt's experts in VRAM instead of catching up 8% of a step at a time. How long it may
    // take goes by how poorly: nothing at 62% served or more, up to a quarter of a second at 45% or less (measured on
    // Flash-Next, RTX 5090: batches on the subject the experts suit were served 65-82%, a new subject's 42-54%; a
    // burst moves about 750 experts in 250 ms, and the next batch is then served 74-80%, so a long prompt pays once).
    // Not for a prompt the experts already suit: there the moves bring in the prompt's own experts in place of ones
    // the reply uses, and replies ran 4-6% slower.
    // TIERLM_LIVE_PROMPT_MS: the longest (0: never, as before 0.8.7); TIERLM_LIVE_PROMPT_HIT: the share where it starts.
    const uint64_t picks = live_stats_.picks - picks0, hits = live_stats_.hits - hits0;
    const double served = picks ? (double)hits / (double)picks : 1.0;
    // The share shown to the user is of all layers: one wholly in RAM can't be served from VRAM, one wholly in VRAM always is (before: 98 to 100% on an 8 GB
    // card where 26 of 40 layers had none of their experts in VRAM)
    std::vector<char> is_live((size_t)NL, 0);
    for (const LiveLayer& ll : live_) is_live[(size_t)ll.layer] = 1;
    for (int l = 0; l < NL; ++l) {
        if (is_live[l]) continue;
        const bool vram = l < (int)place_.ffn_vram.size() && place_.ffn_vram[l];
        for (int t = 0; t < n_tok; ++t)
            for (int k = 0; k < K; ++k) {
                const int e = routing[((size_t)t * NL + l) * K + k];
                if (e < 0 || e >= E) continue;
                live_stats_.picks++;
                live_stats_.hits += vram;
            }
    }
    for (int32_t le : extra_picks_) {                                // (and the loop layers' later passes)
        const int l = le / E;
        if (l < 0 || l >= NL || is_live[l]) continue;
        live_stats_.picks++;
        live_stats_.hits += l < (int)place_.ffn_vram.size() && place_.ffn_vram[l];
    }
    const double burst_ms = prompt && !eager ? prompt_ms * std::min(1.0, std::max(0.0, (prompt_hit - served) / 0.17)) : 0.0;
    const bool burst = burst_ms >= 10.0;
    if (burst) budget_bytes = live_ms_per_mb_ > 0 ? (size_t)(burst_ms / live_ms_per_mb_ * 1024 * 1024) : (size_t)(burst_ms / 250.0 * 256) << 20;
    const auto t0 = std::chrono::steady_clock::now();
    size_t spent = 0;
    const int n = (int)live_.size();
    // The copies go on the GPU's queue without waiting for each (one wait at the end): the incoming expert's bytes are
    // staged first, since its RAM slot receives the outgoing one. (TIERLM_LIVE_SYNC=1: wait for each copy, as before.)
    static const bool sync_each = std::getenv("TIERLM_LIVE_SYNC") != nullptr;
    Queue* gpu = sync_each || gpus_.empty() ? nullptr : gpus_[0];
    swap_buf_.clear();
    map_stage_.clear();
    if (gpu && map_stage_.capacity() < 4096) map_stage_.reserve(4096);
    // (a burst is staged 64 MB at a time: the copies queued so far are waited for when the staging memory is full)
    const size_t stage = std::min(budget_bytes, (size_t)64 << 20) + ((size_t)64 << 20);
    // The staging memory is pinned (0.9.7): copied to the card from ordinary memory, the incoming experts went at the
    // speed of ordinary memory, 15.8 to 22.3 GB/s on PCIe 5.0 x16 cards that take 57.9 from pinned memory (RTX 5080 and
    // 5090, tierlm-linktest). Held at its largest from then on: 128 MB at most. TIERLM_LIVE_PIN=0: ordinary memory.
    static const bool pin_off = std::getenv("TIERLM_LIVE_PIN") && !std::strcmp(std::getenv("TIERLM_LIVE_PIN"), "0");
    if (gpu && !pin_off && swap_pin_cap_ < stage) {
        if (swap_pin_) { tmem::queue_wait(gpu); tmem::place_free(swap_pin_); swap_pin_ = nullptr; swap_pin_cap_ = 0; }
        tmem::Kind host = tmem::dev_host_kind(tmem::queue_device(gpu));
        if (host) swap_pin_ = tmem::kind_alloc(host, stage);
        if (swap_pin_) swap_pin_cap_ = stage;
    }
    char* const pin = gpu && swap_pin_ ? (char*)tmem::place_base(swap_pin_) : nullptr;
    size_t pin_used = 0;
    // With pinned staging the copies go in batches (0.9.7): the moves are decided first, then the incoming experts'
    // bytes are copied into the staging memory by several threads at once, then all the transfers are queued. One
    // thread copying each piece as it was decided was most of a move's time: about 0.25 ms an expert on an RTX 5090
    // (16-17 GB/s both ways, on a link that takes 57.9 one way). A batch goes out when the staging memory is full, or
    // when a move would read a RAM slot an earlier move of the batch writes (its expert isn't there yet).
    struct Job { const Tensor* hot; char* ram; size_t at, per, off; bool back; };   // (back: the outgoing expert's bytes go to that RAM slot)
    std::vector<Job> jobs;
    std::set<const char*> pending;                       // RAM slots the queued batch writes
    bool queued = false;                                 // a batch is on the card's queue, reading the staging memory
    auto flush = [&]() {
        if (jobs.empty()) return;
        if (queued) tmem::queue_wait(gpu);       // (the staging memory is read by the batch before)
        size_t total = 0;
        for (const Job& j : jobs) total += j.per;
        const int nt = (int)std::clamp<size_t>(total >> 22, 1, (size_t)std::clamp((int)std::thread::hardware_concurrency() / 2, 1, 8));
        auto copy = [&](int t) {                         // (thread t: every nt-th job)
            for (size_t i = (size_t)t; i < jobs.size(); i += (size_t)nt) std::memcpy(pin + jobs[i].off, jobs[i].ram, jobs[i].per);
        };
        if (nt == 1) copy(0);
        else {
            std::vector<std::thread> th;
            for (int t = 1; t < nt; ++t) th.emplace_back(copy, t);
            copy(0);
            for (auto& x : th) x.join();
        }
        for (const Job& j : jobs) {
            if (j.back) tmem::read_async(gpu, (Tensor*)j.hot, j.ram, j.at, j.per);   // out: VRAM slot -> its RAM slot
            tmem::write_async(gpu, (Tensor*)j.hot, pin + j.off, j.at, j.per);   // in: staged -> VRAM slot
        }
        jobs.clear(); pending.clear(); pin_used = 0; queued = true;
    };
    if (gpu && !pin && swap_buf_.capacity() < stage) swap_buf_.reserve(stage);
    static int start = 0;
    start = n ? (start + 1) % n : 0;
    bool any = false;
    long long moved_total = 0;
    for (int pass = 0, moved = 1; moved && pass < (burst ? 64 : 1); ++pass) {     // (a burst: round after round while any layer moves one)
    moved = 0;
    for (int j = 0; j < n && spent < budget_bytes; ++j) {
        LiveLayer& ll = live_[(start + j) % n];
        size_t per_expert = 0;
        for (const LivePart& p : ll.parts) per_expert += (ll.mapped && !pool ? 1 : 2) * p.hot->nb[2];   // (both ways; from the file: one)
        for (int s = 0; s < per_layer && spent + per_expert <= budget_bytes; ++s) {
            int in = -1, out = -1;                               // the best expert in RAM, the worst in VRAM
            for (int e = 0; e < E; ++e) {
                if (ll.slot_of[e] < 0) { if ((in < 0 || ll.score[e] > ll.score[in]) && (!pool || pool->has(ll.layer, e))) in = e; }
                else if ((pool || ll.slot_of[e] < ll.H) && (out < 0 || ll.score[e] < ll.score[out])) out = e;   // (not a lent copy, see lend_; with a RAM pool those trade too: nothing else holds them)
            }
            if (in < 0 || out < 0 || ll.score[in] <= (eager ? ll.score[out] : ll.score[out] * margin + 0.5f)) break;
            // Trade places: `in` from its RAM slot into out's VRAM slot, `out` back into that RAM slot.
            // (with a RAM pool: the same trade, in's place in the pool)
            const int slot = ll.slot_of[out], cs = ll.cold_of[in];
            LendLayer* const lent = slot > ll.H ? &lend_[(size_t)((start + j) % n)] : nullptr;
            for (size_t q = 0; q < ll.parts.size(); ++q) {
                const LivePart p{lent ? lent->parts[q].view : ll.parts[q].hot, ll.parts[q].cold};
                const size_t per = p.hot->nb[2];
                char* ram = pool ? (char*)pool->at(ll.layer, pool_part(ll.layer, p.cold))[in] : (char*)p.cold->data + (size_t)cs * per;
                const bool back = pool || !ll.mapped;
                const bool on_card = gpu && p.hot->buffer && tmem::place_kind(p.hot->buffer) == tmem::queue_kind(gpu);
                if (on_card && pin && per <= swap_pin_cap_) {
                    if (pin_used + per > swap_pin_cap_ || pending.count(ram)) flush();
                    jobs.push_back({p.hot, ram, (size_t)slot * per, per, pin_used, back});
                    if (back) pending.insert(ram);
                    pin_used += per;
                } else if (on_card) {
                    flush();
                    if (queued) { tmem::queue_wait(gpu); queued = false; }   // (it may write this RAM slot)
                    if (swap_buf_.size() + per > swap_buf_.capacity()) { tmem::queue_wait(gpu); swap_buf_.clear(); }
                    const size_t off = swap_buf_.size();
                    swap_buf_.insert(swap_buf_.end(), ram, ram + per);          // (capacity reserved: never moves)
                    if (back) tmem::read_async(gpu, p.hot, ram, (size_t)slot * per, per);
                    tmem::write_async(gpu, p.hot, swap_buf_.data() + off, (size_t)slot * per, per);
                } else {
                    swap_buf_.assign(ram, ram + per);
                    if (back) tmem::read(p.hot, ram, (size_t)slot * per, per);
                    tmem::write(p.hot, swap_buf_.data(), (size_t)slot * per, per);
                }
            }
            if (pool) pool->trade(ll.layer, in, out);
            const int32_t h_in = slot, h_out = ll.H, c_in = ll.mapped ? E : hp.n_expert_at(ll.layer) - ll.H, c_out = ll.mapped ? out : cs;
            const float m_in = 1.0f, m_out = 0.0f;
            tmem::write(ll.map_hot, &h_in, sizeof(int32_t) * in, sizeof(int32_t));
            tmem::write(ll.map_hot, &h_out, sizeof(int32_t) * out, sizeof(int32_t));
            tmem::write(ll.map_cold, &c_in, sizeof(int32_t) * in, sizeof(int32_t));
            tmem::write(ll.map_cold, &c_out, sizeof(int32_t) * out, sizeof(int32_t));
            tmem::write(ll.mask, &m_in, sizeof(float) * in, sizeof(float));
            tmem::write(ll.mask, &m_out, sizeof(float) * out, sizeof(float));
            if (ll.map_hot_g) {
                const float b_in = 0.0f, b_out = -1e9f;
                // The VRAM copies of the maps: on the GPU's queue with the experts' bytes (each write waited for
                // on its own was four round trips to the card a move; a reply moves one or two a token). Their new
                // entries are staged where they stay put until the wait at the end.
                const bool queue = gpu && ll.map_hot_g->buffer && ll.hot_bias_g->buffer &&
                                   tmem::place_kind(ll.map_hot_g->buffer) == tmem::queue_kind(gpu) &&
                                   tmem::place_kind(ll.hot_bias_g->buffer) == tmem::queue_kind(gpu) &&
                                   (!ll.hot_mask_g || (ll.hot_mask_g->buffer &&
                                    tmem::place_kind(ll.hot_mask_g->buffer) == tmem::queue_kind(gpu)));
                if (queue) {
                    if (map_stage_.size() + 6 > map_stage_.capacity()) { tmem::queue_wait(gpu); map_stage_.clear(); }
                    uint32_t v[6];
                    std::memcpy(&v[0], &h_in, 4); std::memcpy(&v[1], &h_out, 4); std::memcpy(&v[2], &b_in, 4); std::memcpy(&v[3], &b_out, 4);
                    std::memcpy(&v[4], &m_in, 4); std::memcpy(&v[5], &m_out, 4);
                    const size_t at = map_stage_.size();
                    map_stage_.insert(map_stage_.end(), v, v + 6);                // (capacity reserved: never moves)
                    tmem::write_async(gpu, ll.map_hot_g, &map_stage_[at], sizeof(int32_t) * in, sizeof(int32_t));
                    tmem::write_async(gpu, ll.map_hot_g, &map_stage_[at + 1], sizeof(int32_t) * out, sizeof(int32_t));
                    tmem::write_async(gpu, ll.hot_bias_g, &map_stage_[at + 2], sizeof(float) * in, sizeof(float));
                    tmem::write_async(gpu, ll.hot_bias_g, &map_stage_[at + 3], sizeof(float) * out, sizeof(float));
                    if (ll.hot_mask_g) {
                        tmem::write_async(gpu, ll.hot_mask_g, &map_stage_[at + 4], sizeof(float) * in, sizeof(float));
                        tmem::write_async(gpu, ll.hot_mask_g, &map_stage_[at + 5], sizeof(float) * out, sizeof(float));
                    }
                } else {
                    tmem::write(ll.map_hot_g, &h_in, sizeof(int32_t) * in, sizeof(int32_t));
                    tmem::write(ll.map_hot_g, &h_out, sizeof(int32_t) * out, sizeof(int32_t));
                    tmem::write(ll.hot_bias_g, &b_in, sizeof(float) * in, sizeof(float));
                    tmem::write(ll.hot_bias_g, &b_out, sizeof(float) * out, sizeof(float));
                    if (ll.hot_mask_g) {
                        tmem::write(ll.hot_mask_g, &m_in, sizeof(float) * in, sizeof(float));
                        tmem::write(ll.hot_mask_g, &m_out, sizeof(float) * out, sizeof(float));
                    }
                }
            }
            ll.slot_of[in] = slot; ll.slot_of[out] = -1;
            if (lent) lent->expert[(size_t)(slot - ll.H - 1)] = in;
            else ll.in_slot[slot] = in;
            ll.cold_of[out] = c_out;
            ll.cold_of[in] = lent && ll.mapped ? in : -1;        // (a lent place is given back later: the expert must still know its place in the file)
            spent += per_expert;
            live_stats_.swaps++;
            ++moved_total;
            any = true; ++moved;
            if (ll.layer < (int)place_.hot.size()) {             // the dashboard's map of VRAM experts
                auto& v = place_.hot[ll.layer];
                v = ll.in_slot;
                std::sort(v.begin(), v.end());
            }
        }
    }
    }
    if (gpu) flush();
    if (any && gpu) tmem::queue_wait(gpu);                // the outgoing experts are in RAM before the CPU's next step
    const auto t1 = std::chrono::steady_clock::now();
    if (any) {
        const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        live_stats_.swap_ms += ms;
        live_stats_.swap_bytes += (double)spent;
        movement_.moves += moved_total;
        movement_.move_bytes += (double)spent;
        movement_.move_ms += ms;
        const double mb = spent / (1024.0 * 1024.0);
        if (mb > 0) live_ms_per_mb_ = live_ms_per_mb_ > 0 ? 0.8 * live_ms_per_mb_ + 0.2 * (ms / mb) : ms / mb;
    }
    if (prompt && std::getenv("TIERLM_LIVE_TRACE"))                // (developers: what each prompt batch found and did)
        std::fprintf(stderr, "live: prompt batch of %d tokens, VRAM experts served %.0f%% of its picks; moved %zu MB in %.0f ms%s\n", n_tok,
                     picks ? 100.0 * hits / picks : 0.0, spent >> 20, std::chrono::duration<double, std::milli>(t1 - t0).count(), burst ? " (burst)" : "");
    live_last_ = t1;
    live_credit_ = prompt || eager ? 0 : budget_bytes - std::min(spent, budget_bytes);
}

} // namespace tierlm
