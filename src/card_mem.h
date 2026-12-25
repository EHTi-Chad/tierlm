// The card's mapped memory for the loader: address ranges reserved at once, their memory mapped and given back piece by piece (experts lent
// VRAM, context memory that grows), by engine/core/backend_gpu.cu.
#pragma once
#include "tmem.h"

namespace tierlm {

struct CardMem {
    Device* dev = nullptr;
    size_t granule = 0;                                                  // the mapping unit; 0: the card or its driver can't do it
    Mem* (*alloc)(Device*, size_t) = nullptr;                            // the range, nothing mapped (freed by tmem::place_free)
    bool (*commit)(Mem*, size_t, size_t) = nullptr;                      // whole granules, nothing there yet; false: no room, nothing changed
    size_t (*decommit)(Mem*, size_t, size_t) = nullptr;                  // every piece that lies inside; the bytes given back
};
CardMem card_mem(Queue* gpu);

} // namespace tierlm
