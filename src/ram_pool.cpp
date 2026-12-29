#include "ram_pool.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <exception>
#include <functional>
#include <mutex>
#include <new>
#include <system_error>
#include <thread>

namespace tierlm {

static constexpr size_t kPage = 4096;                                    // (reads around the OS's cache: whole sectors)
static size_t region(size_t stride) { return (stride + kPage - 1) / kPage * kPage + kPage; }   // a part's room in a slot, at any offset in a sector

// A few threads that run one job together with the caller. A prompt's jobs come a fraction of a millisecond apart, so they look for the
// next one for a moment before they sleep.
struct RamPool::Crew {
    std::vector<std::thread> th;
    std::mutex mu;
    std::condition_variable cv;
    std::atomic<unsigned> turn{0};
    std::atomic<int> busy{0};
    std::atomic<bool> stop{false};
    const std::function<void()>* job = nullptr;
    explicit Crew(int n) {
        try { for (int i = 0; i < n; ++i) th.emplace_back([this] { run(); }); } catch (const std::system_error&) {}   // (fewer, then)
    }
    ~Crew() {
        { std::lock_guard<std::mutex> g(mu); stop = true; }
        cv.notify_all();
        for (auto& t : th) t.join();
    }
    void run() {
        for (unsigned seen = 0;;) {
            const auto t0 = std::chrono::steady_clock::now();
            while (turn.load(std::memory_order_acquire) == seen && !stop && std::chrono::steady_clock::now() - t0 < std::chrono::microseconds(300)) std::this_thread::yield();
            if (turn.load(std::memory_order_acquire) == seen) { std::unique_lock<std::mutex> g(mu); cv.wait(g, [&] { return stop || turn.load() != seen; }); }
            if (stop) return;
            ++seen;                                                      // (go waits for everyone: never more than one behind)
            (*job)();
            busy.fetch_sub(1, std::memory_order_release);
        }
    }
    void go(const std::function<void()>& f, const std::function<void()>& mine) {   // f on every thread and, after mine, here
        job = &f;
        busy = (int)th.size();
        { std::lock_guard<std::mutex> g(mu); turn.fetch_add(1, std::memory_order_release); }
        cv.notify_all();
        mine();
        f();
        while (busy.load(std::memory_order_acquire) > 0) std::this_thread::yield();
    }
};

RamPool::RamPool() = default;
RamPool::~RamPool() {
    if (kept_) release_kept_ram(kept_);
    if (mem_) ::operator delete(mem_, std::align_val_t(kPage));
}

int RamPool::add_file(const std::string& path) {
    for (size_t i = 0; i < files_.size(); ++i) if (files_[i]->path() == path) return (int)i;
    auto f = std::make_unique<DirectFile>();
    f->open(path);
    files_.push_back(std::move(f));
    return (int)files_.size() - 1;
}

void RamPool::add_layer(int layer, int n_expert, const Part (&parts)[kParts], bool passing) {
    if ((int)of_.size() <= layer) of_.resize((size_t)layer + 1, -1);
    of_[(size_t)layer] = (int)layers_.size();
    Layer L;
    L.passing = passing;
    L.index = layer; L.n = n_expert; L.first = (int)slot_of_.size();
    size_t need = 0;
    for (int k = 0; k < kParts; ++k) {
        L.parts[k] = parts[k];
        if (!parts[k].stride) continue;
        L.at[k].assign((size_t)n_expert, nullptr);
        need += region(parts[k].stride);
    }
    slot_bytes_ = std::max(slot_bytes_, need);
    slot_of_.resize(slot_of_.size() + (size_t)n_expert, -1);
    prev_.resize(slot_of_.size(), -1); next_.resize(slot_of_.size(), -1);
    layer_of_.resize(slot_of_.size(), (int)layers_.size());
    layers_.push_back(std::move(L));
}

size_t RamPool::slots_for(size_t budget) const { return slot_bytes_ ? std::min<size_t>(budget / slot_bytes_, slot_of_.size()) : 0; }

bool RamPool::start(size_t budget, const std::vector<std::pair<int, int>>& first, const std::vector<void*>& locked) {
    if (layers_.empty() || !slot_bytes_ || mem_ || locked_slots_) return false;
    slots_ = (int)slots_for(budget);
    if (slots_ < 512) return false;                                      // (well past one window's picks of a layer)
    size_ = (size_t)slots_ * slot_bytes_;
    // the caller's page-locked pieces first
    lock_per_ = (int)piece_slots();
    for (void* p : locked) {
        if (locked_slots_ >= slots_) break;
        lock_piece_.push_back((char*)p);
        locked_slots_ += std::min(lock_per_, slots_ - locked_slots_);
    }
    const size_t plain = size_ - locked_bytes();
    if (plain) {
        mem_ = (char*)::operator new(plain, std::align_val_t(kPage), std::nothrow);
        if (!mem_) { slots_ = locked_slots_ = 0; lock_piece_.clear(); return false; }
        kept_ = reserve_ram(plain);
    }
    for (int s = slots_ - 1; s >= 0; --s) free_.push_back(s);
    std::vector<std::pair<int, int>> batch;
    for (const auto& [l, e] : first) {
        if (free_.empty()) break;
        if (l < 0 || l >= (int)of_.size() || of_[(size_t)l] < 0) continue;
        const int it = item(l, e);
        if (slot_of_[(size_t)it] >= 0) continue;
        const int s = take_slot();
        slot_of_[(size_t)it] = s; ++held_;
        to_back(it);                                                     // (named first: used "last")
        batch.push_back({it, s});
        if (batch.size() == 48) { read(batch); batch.clear(); }
    }
    if (!batch.empty()) read(batch);
    st_ = Stats{};
    round_of_.assign(slot_of_.size(), 0);
    return true;
}

void RamPool::unlink(int it) {
    const int p = prev_[(size_t)it], n = next_[(size_t)it];
    if (p >= 0) next_[(size_t)p] = n; else if (head_ == it) head_ = n;
    if (n >= 0) prev_[(size_t)n] = p; else if (tail_ == it) tail_ = p;
    prev_[(size_t)it] = next_[(size_t)it] = -1;
}
void RamPool::to_front(int it) {
    if (head_ == it) return;
    unlink(it);
    next_[(size_t)it] = head_;
    if (head_ >= 0) prev_[(size_t)head_] = it;
    head_ = it;
    if (tail_ < 0) tail_ = it;
}
void RamPool::to_back(int it) {
    unlink(it);
    prev_[(size_t)it] = tail_;
    if (tail_ >= 0) next_[(size_t)tail_] = it;
    tail_ = it;
    if (head_ < 0) head_ = it;
}

int RamPool::take_slot() {
    if (!free_.empty()) { const int s = free_.back(); free_.pop_back(); return s; }
    const int it = tail_;
    if (it < 0) return -1;
    const int s = slot_of_[(size_t)it];
    unlink(it);
    slot_of_[(size_t)it] = -1; --held_;
    Layer& L = layers_[(size_t)layer_of_[(size_t)it]];
    for (auto& a : L.at) if (!a.empty()) a[(size_t)(it - L.first)] = nullptr;
    return s;
}

void RamPool::read(const std::vector<std::pair<int, int>>& what) {
    std::vector<DirectFile::Read> rd;
    for (const auto& [it, s] : what) {
        Layer& L = layers_[(size_t)layer_of_[(size_t)it]];
        const size_t e = (size_t)(it - L.first);
        char* p = slot_ptr(s);
        for (int k = 0; k < kParts; ++k) {
            const Part& P = L.parts[k];
            if (!P.stride) continue;
            const uint64_t a = P.off + e * P.stride, lo = a / kPage * kPage, hi = (a + P.stride + kPage - 1) / kPage * kPage;
            // (large: the model's file is mapped too, and Windows checks every read around its cache against the mapping, about
            //  0.15 ms each; an expert in 256 KB pieces took 3.7 ms, in 1 MB ones 2.2, the same drive 1.7 on a file not mapped)
            constexpr uint64_t kPiece = (uint64_t)4 << 20;
            for (uint64_t o = lo; o < hi; o += kPiece)
                rd.push_back({files_[(size_t)P.file].get(), o, p + (o - lo), (size_t)std::min<uint64_t>(kPiece, hi - o)});
            L.at[k][e] = (const uint8_t*)p + (a - lo);
            p += region(P.stride);
        }
    }
    const auto t0 = std::chrono::steady_clock::now();
    DirectFile::read_many(rd);                                           // (throws when the drive fails)
    st_.read_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    st_.reads += (long long)what.size();
}

void RamPool::acquire(int layer, const int* experts, int n) {
    std::vector<std::pair<int, int>> miss;
    for (int i = 0; i < n; ++i) {                                        // the ones here first: none of them is taken for the others
        const int it = item(layer, experts[i]);
        if (slot_of_[(size_t)it] >= 0) to_front(it);
        else miss.push_back({it, -1});
    }
    st_.picks += n;
    for (auto& [it, s] : miss) {
        s = take_slot();
        slot_of_[(size_t)it] = s; ++held_;
        to_front(it);
    }
    if (!miss.empty()) read(miss);
}

int RamPool::spare(int layer) {
    int it = tail_;
    for (int i = 0; i < 256 && it >= 0; ++i, it = prev_[(size_t)it]) {
        const int l = layers_[(size_t)layer_of_[(size_t)it]].index, r = round_of_[(size_t)it];
        if ((l < layer && r < round_) || (l > layer && r < round_ - 1)) return it;
    }
    return -1;
}

void RamPool::fetch(int layer, const int* experts, int n, char* dst, const uint8_t* (*part)[kParts]) {
    Layer& L = layers_[(size_t)of_[(size_t)layer]];
    struct Copy { char* to; const uint8_t* from; size_t n; };
    std::vector<Copy> cp;
    std::vector<DirectFile::Read> rd;
    long long missed = 0;
    if (layer < last_layer_) ++round_;                                   // (the next piece)
    last_layer_ = layer;
    for (int i = 0; i < n; ++i) {
        const size_t e = (size_t)experts[i];
        const bool here = slot_of_[(size_t)(L.first + experts[i])] >= 0;
        missed += !here;
        round_of_[(size_t)L.first + e] = round_;
        if (here) to_front(L.first + (int)e);
        char* p = dst + (size_t)i * slot_bytes_;
        for (int k = 0; k < kParts; ++k) {
            const Part& P = L.parts[k];
            part[i][k] = nullptr;
            if (!P.stride) continue;
            if (here) {
                constexpr size_t kBit = (size_t)256 << 10;                // (small enough to share out evenly)
                for (size_t o = 0; o < P.stride; o += kBit) cp.push_back({p + o, L.at[k][e] + o, std::min(kBit, P.stride - o)});
                part[i][k] = (const uint8_t*)p;
            } else {
                const uint64_t a = P.off + e * P.stride, lo = a / kPage * kPage, hi = (a + P.stride + kPage - 1) / kPage * kPage;
                constexpr uint64_t kPiece = (uint64_t)4 << 20;           // (as read)
                for (uint64_t o = lo; o < hi; o += kPiece)
                    rd.push_back({files_[(size_t)P.file].get(), o, p + (o - lo), (size_t)std::min<uint64_t>(kPiece, hi - o)});
                part[i][k] = (const uint8_t*)p + (a - lo);
            }
            p += region(P.stride);
        }
    }
    std::atomic<size_t> next{0};
    auto copy = [&] { for (size_t j; (j = next.fetch_add(1)) < cp.size();) {
        // (in small steps: a large memcpy may write around the cache, and the card then waits for the RAM twice)
        constexpr size_t kStep = 16384;
        for (size_t o = 0; o < cp[j].n; o += kStep) std::memcpy(cp[j].to + o, cp[j].from + o, std::min(kStep, cp[j].n - o));
    } };
    if (!crew_) crew_ = std::make_unique<Crew>(std::clamp((int)std::thread::hardware_concurrency() / 2 - 2, 0, 5));
    std::exception_ptr bad;
    const auto t0 = std::chrono::steady_clock::now();
    auto drive = [&] {
        if (rd.empty()) return;
        try { DirectFile::read_many(rd); } catch (...) { bad = std::current_exception(); }
        st_.read_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    };
    if (cp.empty()) drive(); else crew_->go(copy, drive);
    st_.picks += n; st_.reads += missed;
    if (bad) std::rethrow_exception(bad);
    // the ones just read stay where there is a place: a free one (an expert went to the card), or a spare expert's
    for (int i = 0; i < n && missed > 0 && !L.passing; ++i) {
        const int it = L.first + experts[i];
        if (slot_of_[(size_t)it] >= 0) continue;
        if (free_.empty()) {
            const int x = spare(layer);
            if (x < 0) break;
            const Layer& X = layers_[(size_t)layer_of_[(size_t)x]];
            drop(X.index, x - X.first);
        }
        const int s = take_slot();
        slot_of_[(size_t)it] = s; ++held_;
        to_front(it);
        char* p = slot_ptr(s);
        for (int k = 0; k < kParts; ++k) {
            const Part& P = L.parts[k];
            if (!P.stride) continue;
            std::memcpy(p, part[i][k], P.stride);
            L.at[k][(size_t)experts[i]] = (const uint8_t*)p;
            p += region(P.stride);
        }
    }
}

void RamPool::used(int layer, const int* experts, int n) {
    const Layer& L = layers_[(size_t)of_[(size_t)layer]];
    if (layer < last_layer_) ++round_;                                   // (as fetch)
    last_layer_ = layer;
    for (int i = 0; i < n; ++i) { round_of_[(size_t)(L.first + experts[i])] = round_; to_front(L.first + experts[i]); }
    st_.picks += n;
}

const uint8_t* const* RamPool::at(int layer, int part) const { const auto& a = layers_[(size_t)of_[(size_t)layer]].at[part]; return a.empty() ? nullptr : a.data(); }
bool RamPool::locked(int layer, int e) const {
    if (layer < 0 || layer >= (int)of_.size() || of_[(size_t)layer] < 0) return false;
    const int s = slot_of_[(size_t)item(layer, e)];
    return s >= 0 && s < locked_slots_;
}
bool RamPool::has(int layer, int e) const { return layer >= 0 && layer < (int)of_.size() && of_[(size_t)layer] >= 0 && slot_of_[(size_t)item(layer, e)] >= 0; }

void RamPool::trade(int layer, int in, int out) {
    const int a = item(layer, in), b = item(layer, out);
    if (slot_of_[(size_t)a] < 0) return;
    if (slot_of_[(size_t)b] >= 0) { drop(layer, in); return; }           // (its bytes are here already)
    Layer& L = layers_[(size_t)of_[(size_t)layer]];
    unlink(a);
    slot_of_[(size_t)b] = slot_of_[(size_t)a]; slot_of_[(size_t)a] = -1;
    for (auto& p : L.at) if (!p.empty()) { p[(size_t)out] = p[(size_t)in]; p[(size_t)in] = nullptr; }
    to_front(b);
}

void RamPool::drop(int layer, int e) {
    const int it = item(layer, e);
    if (slot_of_[(size_t)it] < 0) return;
    unlink(it);
    free_.push_back(slot_of_[(size_t)it]);
    slot_of_[(size_t)it] = -1; --held_;
    for (auto& p : layers_[(size_t)of_[(size_t)layer]].at) if (!p.empty()) p[(size_t)e] = nullptr;
}

RamPool::Stats RamPool::take_stats() {
    Stats s = st_;
    s.bytes = size_; s.slots = slots_; s.held = held_; s.experts = (int)slot_of_.size();
    st_ = Stats{};
    return s;
}

}  // namespace tierlm
