// The NVIDIA card as the loader, the server and the graphs of the models not moved yet see it: found, started, asked and fed by our own code
// (engine/core/backend_gpu.cu). ggml's card file (ggml-cuda.dll) is loaded only when one of ggml's graphs has to run on the card, so a
// model on our engine works without it. TIERLM_OWN_DEV=0: ggml's code finds and starts the card, as before.
#pragma once
struct ggml_backend_reg;

namespace tierlm {
// The card, to be registered in place of ggml's; nullptr: ggml's is to be used (switched off, no NVIDIA card or more than one, a card that shares
// the PC's RAM, a build that isn't in separate files, not Windows).
ggml_backend_reg* card_reg();
bool ggml_card_loaded();                                                 // ggml's card file has been needed
} // namespace tierlm
