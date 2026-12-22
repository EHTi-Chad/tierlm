#include "ssd_keep.h"
#include "mapped_file.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#ifdef _WIN32
#  ifndef NOMINMAX
#    define NOMINMAX
#  endif
#  include <windows.h>
#else
#  include <sys/mman.h>
#  include <unistd.h>
#endif

namespace tierlm {

static size_t page_size() {
#ifdef _WIN32
    static const size_t p = [] { SYSTEM_INFO si; GetSystemInfo(&si); return (size_t)si.dwPageSize; }();
#else
    static const size_t p = (size_t)sysconf(_SC_PAGESIZE);
#endif
    return p;
}

bool SsdKeep::enabled() {                                           // (0.9.12: off unless asked for, still being tested)
    const char* e = std::getenv("TIERLM_SSD_KEEP");
    return e && e[0] == '1';
}

SsdKeep::~SsdKeep() {
    {
        std::lock_guard<std::mutex> lk(mu_);
        stop_ = true;
    }
    cv_.notify_all();
    if (th_.joinable()) th_.join();
    for (const Layer& L : layers_)
        for (int e = 0; e < L.n_expert; ++e)
            if (L.kept[e].load()) unlock_expert(L, e);
    release_kept_ram(reserved_);
}

void SsdKeep::add_layer(int layer, int n_expert, const std::vector<Part>& parts) {
    if (started_ || n_expert <= 0) return;
    if ((int)of_layer_.size() <= layer) of_layer_.resize(layer + 1, -1);
    of_layer_[layer] = (int)layers_.size();
    layers_.emplace_back();
    Layer& L = layers_.back();
    L.index = layer;
    L.n_expert = n_expert;
    L.parts = parts;
    for (const Part& p : parts) L.bytes += p.stride;
    L.score.assign(n_expert, 0.0f);
    L.kept = std::vector<std::atomic<char>>(n_expert);
    for (auto& k : L.kept) k.store(0);
    experts_ += n_expert;
}

void SsdKeep::start(size_t budget, const std::vector<float>& usage, int n_layer) {
    if (started_ || layers_.empty() || !budget) return;
    budget_ = budget;
    // (nothing known yet: every expert a hair above nothing, so the RAM fills with some of them at once; picks then decide)
    for (Layer& L : layers_) std::fill(L.score.begin(), L.score.end(), 1e-3f);
    // seeds: earlier use, scaled so a few hundred new picks can overtake it
    for (Layer& L : layers_) {
        if (usage.empty() || (size_t)n_layer * L.n_expert > usage.size() || L.index >= n_layer) continue;
        const float* u = usage.data() + (size_t)L.index * L.n_expert;
        double sum = 0;
        for (int e = 0; e < L.n_expert; ++e) sum += u[e];
        if (sum <= 0) continue;
        for (int e = 0; e < L.n_expert; ++e) L.score[e] = 1e-3f + (float)(64.0 * L.n_expert * u[e] / sum / 8.0);
    }
    reserved_ = reserve_ram(budget_);
    started_ = true;
    since_ = 1 << 20;                                                // a first round straight away, from the seeds
    th_ = std::thread([this] { run(); });
}

void SsdKeep::picked(int layer, const int32_t* ids, int n, std::vector<char>* kept_out) {
    if (layer < 0 || layer >= (int)of_layer_.size() || of_layer_[layer] < 0) return;
    Layer& L = layers_[of_layer_[layer]];
    if (kept_out) kept_out->assign(L.n_expert, 0);
    long long p = 0, h = 0;
    {
        std::lock_guard<std::mutex> lk(mu_);
        for (int i = 0; i < n; ++i) {
            const int e = ids[i];
            if (e < 0 || e >= L.n_expert) continue;
            L.score[e] += 1.0f;
            ++p;
            if (L.kept[e].load(std::memory_order_relaxed)) { ++h; if (kept_out) (*kept_out)[e] = 1; }
        }
    }
    picks_ += p;
    hits_ += h;
    if ((since_ += p) >= 2048) cv_.notify_one();
}

bool SsdKeep::is_kept(int layer, int e) const {
    if (layer < 0 || layer >= (int)of_layer_.size() || of_layer_[layer] < 0) return false;
    const Layer& L = layers_[of_layer_[layer]];
    return e >= 0 && e < L.n_expert && L.kept[e].load(std::memory_order_relaxed);
}

SsdKeep::Stats SsdKeep::stats() const {
    Stats s;
    s.picks = picks_.load();
    s.hits = hits_.load();
    std::lock_guard<std::mutex> lk(mu_);
    s.kept_bytes = kept_bytes_;
    s.budget = budget_;
    s.kept = kept_n_;
    s.experts = experts_;
    return s;
}

// Locked: every page holding part of the expert (Windows' and Linux's locks aren't counted, so unlocking takes only the
// pages wholly inside it, and a page an expert shares with its neighbour stays as it was).
bool SsdKeep::lock_expert(const Layer& L, int e) {
    const size_t ps = page_size();
    for (const Part& p : L.parts) {
        const uintptr_t a = (uintptr_t)(p.base + (size_t)e * p.stride), b = a + p.stride;
        const uintptr_t lo = a / ps * ps, hi = (b + ps - 1) / ps * ps;
#ifdef _WIN32
        if (!VirtualLock((void*)lo, hi - lo)) return false;
#else
        if (mlock((const void*)lo, hi - lo) != 0) return false;
#endif
    }
    return true;
}

void SsdKeep::unlock_expert(const Layer& L, int e) {
    const size_t ps = page_size();
    for (const Part& p : L.parts) {
        const uintptr_t a = (uintptr_t)(p.base + (size_t)e * p.stride), b = a + p.stride;
        const uintptr_t lo = (a + ps - 1) / ps * ps, hi = b / ps * ps;
        if (hi <= lo) continue;
#ifdef _WIN32
        VirtualUnlock((void*)lo, hi - lo);
#else
        munlock((const void*)lo, hi - lo);
#endif
    }
}

void SsdKeep::run() {
    for (;;) {
        {
            std::unique_lock<std::mutex> lk(mu_);
            cv_.wait_for(lk, std::chrono::seconds(5), [this] { return stop_ || since_ >= 2048; });
            if (stop_) return;
            if (since_ == 0) {
                // idle: let go of some if other programs now need the RAM (checked every 5 s)
                unsigned long long total = 0, room = 0;
                if (!kept_bytes_ || !ram_room(total, room, kept_bytes_) || room >= kept_bytes_ + std::min<unsigned long long>(total / 4, 4ull << 30)) continue;
            }
            since_ = 0;
        }
        rebalance();
    }
}

void SsdKeep::rebalance() {
    // The budget for now: less if RAM got short (a quarter of RAM, or 4 GB on bigger PCs, stays free for everything else)
    size_t budget = budget_;
    if (const char* e = std::getenv("TIERLM_SSD_KEEP_MB"); !(e && *e)) {
        unsigned long long total = 0, room = 0;
        if (ram_room(total, room, kept_bytes_)) {
            const unsigned long long margin = std::min<unsigned long long>(total / 4, 4ull << 30);
            budget = (size_t)std::min<unsigned long long>(budget, room > margin ? room - margin : 0);
        }
    }
    // The new set: the highest scores that fit, all layers together (older picks fade)
    struct C { float s; int li, e; };
    std::vector<C> all;
    all.reserve(experts_);
    {
        std::lock_guard<std::mutex> lk(mu_);
        for (int li = 0; li < (int)layers_.size(); ++li)
            for (int e = 0; e < layers_[li].n_expert; ++e) {
                // (one already kept stays unless another is clearly busier: swapping two of about equal use only costs reads)
                all.push_back({layers_[li].kept[e].load() ? layers_[li].score[e] * 1.3f + 0.25f : layers_[li].score[e], li, e});
                layers_[li].score[e] *= 0.85f;
            }
    }
    std::sort(all.begin(), all.end(), [](const C& a, const C& b) { return a.s > b.s; });
    std::vector<std::vector<char>> want(layers_.size());
    for (size_t li = 0; li < layers_.size(); ++li) want[li].assign(layers_[li].n_expert, 0);
    size_t used = 0;
    for (const C& c : all) {
        if (c.s <= 0.0f) break;
        const size_t b = layers_[c.li].bytes;
        if (used + b > budget) continue;
        used += b;
        want[c.li][c.e] = 1;
    }
    // Out first (room), then in
    size_t kept = kept_bytes_;
    int n = kept_n_;
    for (size_t li = 0; li < layers_.size(); ++li)
        for (int e = 0; e < layers_[li].n_expert; ++e)
            if (layers_[li].kept[e].load() && !want[li][e]) {
                layers_[li].kept[e].store(0);
                unlock_expert(layers_[li], e);
                kept -= layers_[li].bytes; --n;
            }
    bool failed = false;
    for (size_t li = 0; li < layers_.size() && !failed; ++li)
        for (int e = 0; e < layers_[li].n_expert; ++e) {
            if (stop_) return;
            if (!want[li][e] || layers_[li].kept[e].load()) continue;
            if (!lock_expert(layers_[li], e)) { failed = true; break; }
            layers_[li].kept[e].store(1);
            kept += layers_[li].bytes; ++n;
        }
    {
        std::lock_guard<std::mutex> lk(mu_);
        kept_bytes_ = kept;
        kept_n_ = n;
        if (failed) budget_ = kept;                                     // (the system won't lock more: stay there)
    }
    static const bool log = std::getenv("TIERLM_SSD_LOG") != nullptr;
    if (log || failed)
        std::fprintf(stderr, "SSD tier: %d of %d experts kept in RAM (%.2f of %.2f GB)%s; %.1f%% of picks found them\n",
                     n, experts_, kept / 1e9, budget / 1e9, failed ? ", the system wouldn't lock more" : "",
                     picks_ ? 100.0 * hits_ / picks_ : 0.0);
}

}  // namespace tierlm
