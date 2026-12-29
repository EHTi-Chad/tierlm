#pragma once
// The new engine's RAM pool: a model whose experts fit neither the card nor RAM (NemoChonk's 58 GB file on a 16 GB card
// and 32 GB of RAM). The whole expert tensors stay in the model's file; tierlm's own block of RAM holds as many experts as
// it has room for, always the ones used last, and an expert that isn't there is read from the drive into the place of the
// one unused longest. An expert that leaves VRAM takes the place of the one that went in. So a reply waits on the drive
// only for experts it hasn't used for a long time.
//
// Tried on paper first (4,500 real reply words, 2,600 experts in VRAM, 6,500 in RAM, Dec 22): 4.8 reads from the drive a
// word, against 10 to 21 with some layers whole in RAM and the rest left to Windows' file cache, and 12 with the busiest
// experts locked in RAM.
//
// One thread at a time uses it: the CPU worker during a step (acquire), the model between steps (the rest).
#include "platform/mapped_file.h"
#include <cstddef>
#include <algorithm>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace tierlm {

class RamPool {
public:
    struct Part { const char* mapped = nullptr; size_t stride = 0; int file = -1; uint64_t off = 0; };   // an expert tensor: expert e at off + e stride of the file
    struct Stats { long long picks = 0, reads = 0; double read_ms = 0; size_t bytes = 0; int slots = 0, held = 0, experts = 0; };
    static constexpr int kParts = 4;

    RamPool();
    ~RamPool();
    RamPool(const RamPool&) = delete;
    RamPool& operator=(const RamPool&) = delete;

    int add_file(const std::string& path);                               // -> Part::file; throws if it can't be opened
    // before start. passing: a layer whose experts replies read by another way: fetch takes them from the drive and none stays here
    void add_layer(int layer, int n_expert, const Part (&parts)[kParts], bool passing = false);
    bool knows(int layer) const { return layer >= 0 && layer < (int)of_.size() && of_[(size_t)layer] >= 0; }
    // Takes up to `budget` bytes and reads the experts named in `first` (layer, expert), in that order, until it is full.
    // locked (TIERLM_PIN_PARTS): page-locked RAM for the pool's first places, page aligned, in pieces of piece_slots() places each (the last one may
    // be for fewer, when it ends the pool); the rest of the pool is ordinary RAM. The pieces stay the caller's, to free after the pool is gone.
    // The experts named first go to the locked places.
    bool start(size_t budget, const std::vector<std::pair<int, int>>& first, const std::vector<void*>& locked = {});
    size_t slots_for(size_t budget) const;                               // the places start would make with this budget
    size_t piece_slots() const { return slot_bytes_ ? std::max<size_t>(1, ((size_t)256 << 20) / slot_bytes_) : 0; }
    size_t locked_bytes() const { return (size_t)locked_slots_ * slot_bytes_; }
    bool locked(int layer, int e) const;                                 // expert e is in the pool, in page-locked RAM

    // The worker: these experts of a layer (each once) are in RAM when it returns; they count as used now
    void acquire(int layer, const int* experts, int n);
    // A prompt's experts (many, each once), copied to dst (page aligned, slot_bytes() an expert) from the pool where it has
    // them, else straight from the drive. Called layer by layer, a prompt's piece after the other. An expert just read stays in the pool only in the
    // place of one this piece can't need any more (a layer already passed, not picked there) or the piece before didn't pick: with
    // plain last-used, a prompt that picks more than the pool holds would push out exactly what its next piece needs. part[i][k]: where part k of experts[i] is in dst, null for none
    void fetch(int layer, const int* experts, int n, char* dst, const uint8_t* (*part)[kParts]);
    // experts of a prompt's piece that are in the pool and are worked out where they lie, not fetched: they count as used now. Call it before the layer's
    // fetches. Until the next layer's first fetch none of them moves (spare never gives up one of the layer being read), so another thread may read them
    void used(int layer, const int* experts, int n);
    size_t slot_bytes() const { return slot_bytes_; }
    bool prompts_at_once = false;                                        // a prompt's experts are taken with fetch (set by the loader, sec_pool)
    // where expert e's rows of a part are: at(layer, part)[e], null when it isn't in the pool. Good until the next acquire
    const uint8_t* const* at(int layer, int part) const;
    bool has(int layer, int e) const;
    // expert `out` (leaving VRAM) gets the place of `in` (going there): its bytes are the caller's to write to at(..)[out]
    void trade(int layer, int in, int out);
    void drop(int layer, int e);                                         // its place is free (it is in VRAM now)
    Stats take_stats();

private:
    struct Layer { int index = -1, n = 0, first = 0; bool passing = false; Part parts[kParts]; std::vector<const uint8_t*> at[kParts]; };
    int item(int layer, int e) const { return layers_[(size_t)of_[(size_t)layer]].first + e; }
    void unlink(int it);
    void to_front(int it);
    void to_back(int it);
    int spare(int layer);                                                // an expert a prompt at this layer can do without, or -1
    int take_slot();                                                     // a free slot, else the one unused longest
    void read(const std::vector<std::pair<int, int>>& what);             // (item, slot): from the file
    std::vector<Layer> layers_;
    std::vector<int> of_;                                                // model layer -> layers_ index or -1
    std::vector<int> layer_of_;                                          // item -> layers_ index
    std::vector<int> slot_of_, prev_, next_;                             // item -> slot or -1; the use order, newest first
    std::vector<int> free_;
    std::vector<int> round_of_;                                          // item -> the prompt piece that picked it last
    int round_ = 2, last_layer_ = -1;                                    // the piece now, and the layer it is at
    int head_ = -1, tail_ = -1, held_ = 0, slots_ = 0;
    size_t slot_bytes_ = 0, kept_ = 0, size_ = 0;
    char* mem_ = nullptr;                                                // the places in ordinary RAM: those from locked_slots_ on
    std::vector<char*> lock_piece_;                                      // page-locked pieces of lock_per_ places each (the last may hold fewer): places 0 .. locked_slots_ - 1
    int lock_per_ = 0, locked_slots_ = 0;
    char* slot_ptr(int s) const {
        return s < locked_slots_ ? lock_piece_[(size_t)(s / lock_per_)] + (size_t)(s % lock_per_) * slot_bytes_ : mem_ + (size_t)(s - locked_slots_) * slot_bytes_;
    }
    std::vector<std::unique_ptr<DirectFile>> files_;
    struct Crew;                                                         // the threads fetch copies with, made at its first use
    std::unique_ptr<Crew> crew_;
    Stats st_;
};

}  // namespace tierlm
