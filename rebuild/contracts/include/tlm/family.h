// tierlm engine contracts: what a model family gives the core (family -> core).
//
// A family is a recipe of shared blocks (FAMILY_BLOCKS.md) for one or more GGUF architectures. It:
//   1. describe(): reads the metadata and says what it needs (caches, scratch, window widths, taps), before placement;
//   2. bind(): after placement, turns tensors into MatViews and caches into views, uploads small tables;
//   3. record_decode() / record_prompt(): enqueues its kernels on the core's stream, reading StepArgs from device
//      memory, so the core can capture one graph per window width and replay it;
//   4. reset() / accept(): the conversation-state calls the core can't do from the outside (recurrent undo copies).
// It never allocates conversation memory, never samples, never moves experts, never calls a vendor API.
//
// Owners: this file 1. Implementations: 4 (Qwen4 hand-tuned step), 5 (prompt reading), 9 (other families).
#pragma once
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "core.h"
#include "status.h"

namespace tlm {

class Drafter;

constexpr int kWidestWindow = 16;               // widest decode window (a check of 15 guesses and the token before them)

struct FamilyNeeds {
    std::vector<CacheSpec> caches;           // every piece of per-conversation memory
    int max_window = 1;                      // widest decode window the family records (>= 1)
    size_t scratch_decode[kWidestWindow + 1] = {};   // bytes, per width (index 0 unused)
    int prompt_rows = 0;                     // most rows a prompt chunk takes (0: prompts go through decode windows)
    size_t scratch_prompt = 0;               // bytes for a chunk of prompt_rows
    int tap_width = 0;                       // numbers per row in StepIo::taps (0: no taps)
    int n_moe_layers = 0, n_used = 0;        // sizes StepIo::picks (0: no routing feedback)
    int n_vocab = 0;                         // logits kept per row (padding dropped)
    bool rewindable = true;                  // false: state that only moves forward (truncate means checkpoint or restart)
};

// What the core tells the family before a step, on the host. Most families ignore it (the same values are in
// StepArgs on the device); families with host-side inputs (n-gram rows, sparse-attention block lists) use it to write
// their own device inputs before the replay.
struct StepInfo {
    int seq = 0;
    int64_t pos0 = 0;
    int n_tok = 0;
    const int32_t* tokens = nullptr;         // host copy
    bool undoable = false;
    bool prompt = false;
};

class Family {
public:
    virtual ~Family() = default;
    virtual const char* name() const = 0;

    // Before placement. May refuse (Code::NotSupported, with the reason): the caller keeps the old engine.
    virtual Status describe(const ModelInfo& info, FamilyNeeds& out) = 0;
    // Placement priority: what a tensor is for. Default by name in the core; a family overrides only its oddities.
    virtual Role role_of(const std::string& name) const { (void)name; return Role::Other; }
    // After placement and loading. Every pointer kept from here stays valid for the load.
    virtual Status bind(Core& core) = 0;

    // Host-side preparation of a step (optional).
    virtual Status before_step(const StepInfo& s) { (void)s; return Status::good(); }
    // Enqueue one decode window of `width` rows on `s`, reading StepArgs/StepIo from device memory. Called under graph
    // capture once per width when capturable(), else every step.
    virtual Status record_decode(int width, StreamH s) = 0;
    virtual bool capturable(int width) const { (void)width; return true; }
    // Enqueue one prompt chunk of `rows` rows (rows <= FamilyNeeds::prompt_rows). Logits for its last row only.
    virtual Status record_prompt(int rows, StreamH s) { (void)rows; (void)s; return Status::no(Code::NotSupported, "no prompt path"); }

    // Conversation `seq` starts again at position 0: forward-only state (recurrent memory, conv inputs) is cleared.
    virtual void reset(int seq) = 0;
    // After an undoable window of n_tok rows: keep the first n_keep. The core has already cut the KV rows; the family
    // puts back its Fixed caches from their undo copies.
    virtual void accept(int seq, int n_tok, int n_keep) = 0;
    // Host-side conversation state the core can't see (n-gram history, sparse-attention host keys), for save/restore.
    virtual void save_host(int seq, std::vector<uint8_t>& out) const { (void)seq; out.clear(); }
    virtual Status load_host(int seq, const std::vector<uint8_t>& in) { (void)seq; (void)in; return Status::good(); }

    // The family's own drafter (an MTP block in the file), or null.
    virtual Drafter* drafter() { return nullptr; }
};

// The registry: GGUF architecture name -> family. Families register themselves; the core looks up info.arch().
using FamilyMaker = std::unique_ptr<Family> (*)();
void register_family(const char* arch, FamilyMaker make);
std::unique_ptr<Family> make_family(const std::string& arch);   // null: no family for it (the old engine runs it)

} // namespace tlm
