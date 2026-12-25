// The card's mapped memory for the loader: address ranges reserved at once, their memory mapped and given back piece by piece (experts lent
// VRAM, context memory that grows). By our own code (engine/core/backend_gpu.cu) where the build has it, else by ggml's.
// TIERLM_OWN_MEM=0: ggml's; =1: ours on AMD too (never run there, so off by default).
#pragma once
#include "ggml-backend.h"
#include <cstddef>
#include <utility>
#include <vector>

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

// The card's ordinary memory (weights, context memory that doesn't grow, drafters, pictures): the tensors placed in one buffer of type buft. Ours
// when buft is a card's own memory and the build and the switches say so, else ggml's. one_card: the model uses a single card (ggml copies
// between cards only from its own buffers). nullptr: no room. TIERLM_OWN_VRAM=0: ggml's for these alone; TIERLM_OWN_MEM=0: for everything.
ggml_backend_buffer_t card_alloc_n(ggml_backend_buffer_type_t buft, ggml_tensor** ts, int n, bool one_card = true);
ggml_backend_buffer_t card_alloc_ctx(ggml_context* ctx, ggml_backend_buffer_type_t buft, bool one_card = true);   // every tensor of ctx
// Pinned (page-locked) RAM, which a card copies from at the link's speed: host is the card's pinned type. card_alloc_n takes that type too (weights and
// context memory in RAM). Ours on NVIDIA; where Windows gives none, ordinary RAM, as before. TIERLM_OWN_PIN=0: ggml's for this alone.
ggml_backend_buffer_t pin_alloc(ggml_backend_buffer_type_t host, size_t bytes);
// The same without tensors: a piece of the card's memory, or of pinned RAM, whichever type buft is. nullptr: no room, or not a card's type.
ggml_backend_buffer_t card_alloc_raw(ggml_backend_buffer_type_t buft, size_t bytes);
// Copies between tensors in our own memory of one card, queued together and waited for once. false: some aren't, nothing copied.
bool card_copy_many(const std::vector<std::pair<const ggml_tensor*, ggml_tensor*>>& cp);
// A card's free and total memory, asked by our own code on NVIDIA (Windows), else by ggml's; any other device: ggml's. 0, 0: it couldn't be asked.
// TIERLM_OWN_ROOM=0: ggml's.
void card_room(ggml_backend_dev_t dev, size_t* free, size_t* total);
bool one_gpu();                                                          // the PC has one card (pictures: another card may help the one they are on)

} // namespace tierlm
