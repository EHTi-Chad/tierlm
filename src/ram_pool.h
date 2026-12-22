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

    RamPool() = default;
    ~RamPool();
    RamPool(const RamPool&) = delete;
    RamPool& operator=(const RamPool&) = delete;

    int add_file(const std::string& path);                               // -> Part::file; throws if it can't be opened
    void add_layer(int layer, int n_expert, const Part (&parts)[kParts]);   // before start
    // Takes up to `budget` bytes and reads the experts named in `first` (layer, expert), in that order, until it is full.
    bool start(size_t budget, const std::vector<std::pair<int, int>>& first);

    // The worker: these experts of a layer (each once) are in RAM when it returns; they count as used now
    void acquire(int layer, const int* experts, int n);
    // where expert e's rows of a part are: at(layer, part)[e], null when it isn't in the pool. Good until the next acquire
    const uint8_t* const* at(int layer, int part) const;
    bool has(int layer, int e) const;
    // expert `out` (leaving VRAM) gets the place of `in` (going there): its bytes are the caller's to write to at(..)[out]
    void trade(int layer, int in, int out);
    void drop(int layer, int e);                                         // its place is free (it is in VRAM now)
    Stats take_stats();

private:
    struct Layer { int index = -1, n = 0, first = 0; Part parts[kParts]; std::vector<const uint8_t*> at[kParts]; };
    int item(int layer, int e) const { return layers_[(size_t)of_[(size_t)layer]].first + e; }
    void unlink(int it);
    void to_front(int it);
    void to_back(int it);
    int take_slot();                                                     // a free slot, else the one unused longest
    void read(const std::vector<std::pair<int, int>>& what);             // (item, slot): from the file
    std::vector<Layer> layers_;
    std::vector<int> of_;                                                // model layer -> layers_ index or -1
    std::vector<int> layer_of_;                                          // item -> layers_ index
    std::vector<int> slot_of_, prev_, next_;                             // item -> slot or -1; the use order, newest first
    std::vector<int> free_;
    int head_ = -1, tail_ = -1, held_ = 0, slots_ = 0;
    size_t slot_bytes_ = 0, kept_ = 0, size_ = 0;
    char* mem_ = nullptr;
    std::vector<std::unique_ptr<DirectFile>> files_;
    Stats st_;
};

}  // namespace tierlm
