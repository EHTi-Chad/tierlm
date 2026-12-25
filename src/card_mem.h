// The card's mapped memory for the loader: address ranges reserved at once, their memory mapped and given back piece by piece (experts lent
// VRAM, context memory that grows). By our own code (engine/core/backend_gpu.cu) where the build has it, else by ggml's.
// TIERLM_OWN_MEM=0: ggml's; =1: ours on AMD too (never run there, so off by default).
#pragma once
#include "ggml-backend.h"
#include <cstddef>

namespace tierlm {

struct CardMem {
    int dev = 0;                                                         // the card's number
    size_t granule = 0;                                                  // the mapping unit; 0: the card or its driver can't do it
    bool own = false;                                                    // our code, not ggml's
    ggml_backend_buffer_t (*alloc)(int, size_t) = nullptr;               // the range, nothing mapped (freed by ggml_backend_buffer_free)
    bool (*commit)(ggml_backend_buffer_t, size_t, size_t) = nullptr;     // whole granules, nothing there yet; false: no room, nothing changed
    size_t (*decommit)(ggml_backend_buffer_t, size_t, size_t) = nullptr; // every piece that lies inside; the bytes given back
};
CardMem card_mem(ggml_backend_t gpu);

} // namespace tierlm
