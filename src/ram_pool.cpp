#include "ram_pool.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <new>

namespace tierlm {

static constexpr size_t kPage = 4096;                                    // (reads around the OS's cache: whole sectors)
static size_t region(size_t stride) { return (stride + kPage - 1) / kPage * kPage + kPage; }   // a part's room in a slot, at any offset in a sector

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

void RamPool::add_layer(int layer, int n_expert, const Part (&parts)[kParts]) {
    if ((int)of_.size() <= layer) of_.resize((size_t)layer + 1, -1);
    of_[(size_t)layer] = (int)layers_.size();
    Layer L;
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

bool RamPool::start(size_t budget, const std::vector<std::pair<int, int>>& first) {
    if (layers_.empty() || !slot_bytes_ || mem_) return false;
    slots_ = (int)std::min<size_t>(budget / slot_bytes_, slot_of_.size());
    if (slots_ < 512) return false;                                      // (well past one window's picks of a layer)
    size_ = (size_t)slots_ * slot_bytes_;
    mem_ = (char*)::operator new(size_, std::align_val_t(kPage), std::nothrow);
    if (!mem_) { slots_ = 0; return false; }
    kept_ = reserve_ram(size_);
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
        char* p = mem_ + (size_t)s * slot_bytes_;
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

const uint8_t* const* RamPool::at(int layer, int part) const { const auto& a = layers_[(size_t)of_[(size_t)layer]].at[part]; return a.empty() ? nullptr : a.data(); }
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
