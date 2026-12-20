// tierlm engine contracts: what the core gives a model family (core -> family).
//
// The core never names a model or a GPU vendor. A family reads metadata and tensors from here, asks for its
// per-conversation memory and scratch in FamilyNeeds (family.h), and from bind() on reads only fixed addresses:
// tensors, cache regions, expert maps, StepIo. Everything that changes from step to step (position, token count,
// which experts sit in VRAM) is in device memory that the core writes before each step, so a family's kernels can be
// recorded once per window width and replayed (PLAN.md architecture 1 and 4).
//
// Owners: ModelInfo/TensorTable: 2. ContextPool, Scratch, GraphCache, StepIo: 1 then 2. ExpertTable: 2 (placement)
// and 7 (RAM experts, live moves, lending).
#pragma once
#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

#include "backend.h"
#include "gguf.h"
#include "mailbox.h"
#include "status.h"
#include "tensor.h"

namespace tlm {

// ---------------------------------------------------------------------------------------------------------------
// Model metadata: the GGUF header with the "<arch>." prefix done for the family.
class ModelInfo {
public:
    explicit ModelInfo(const GgufModel& g) : g_(g) { g_.get_str("general.architecture", arch_); }
    const std::string& arch() const { return arch_; }
    const GgufModel& gguf() const { return g_; }
    std::string key(const char* suffix) const { return arch_ + "." + suffix; }
    int64_t num(const char* suffix, int64_t def) const { int64_t v; return g_.get_int(key(suffix), v) ? v : def; }
    double real(const char* suffix, double def) const { double v; return g_.get_float(key(suffix), v) ? v : def; }
    bool flag(const char* suffix, bool def) const { bool v; return g_.get_bool(key(suffix), v) ? v : def; }
    bool has(const char* suffix) const { return g_.type_of(key(suffix)) != KvType::None; }
    // a key that is one number for every layer or an array of one a layer (Nemotron, Gemma 4): n numbers either way
    std::vector<int64_t> per_layer(const char* suffix, int n, int64_t def = 0) const {
        std::vector<int64_t> v;
        if (g_.get_ints(key(suffix), v) && (int)v.size() >= n) { v.resize((size_t)n); return v; }
        return std::vector<int64_t>((size_t)n, num(suffix, def));
    }
private:
    const GgufModel& g_;
    std::string arch_;
};

// ---------------------------------------------------------------------------------------------------------------
// Per-conversation memory: the context-memory pool. A family declares each piece in FamilyNeeds::caches; the core
// places it (VRAM, else pinned RAM), grows it with the conversation and copies it for checkpoints, saves and restores.
// The family never allocates conversation memory itself, so nothing about a conversation is hidden from the core.
struct CacheSpec {
    enum Kind : uint8_t {
        Rows,       // one row per position (keys, values, latent KV, indexer keys, compressed entries): grows with the chat
        Ring,       // one row per position, `rows` of them reused in a ring (sliding-window layers, DeepSeek V4 windows)
        Fixed,      // `row_bytes` per conversation whatever its length (DeltaNet / Mamba state, conv inputs, PLE taps)
    };
    Kind kind = Rows;
    int layer = -1;
    int pass = 0;                   // looped models: each later pass of a loop layer has its own cache
    int part = 0;                   // the family's own number for it within the layer (0: keys, 1: values, ...)
    size_t row_bytes = 0;
    int64_t rows = 0;               // Rows: the most (the context length); Ring: the ring; Fixed: 1
    int undo = 0;                   // Fixed: extra copies for undoable steps (a check of W guesses needs W - 1)
    Type type = T_F16;              // what a row holds (F16, F32, Q8_0 ...), for the core's sizes and the page
};

struct CacheView {
    void* base = nullptr;           // device address of conversation `seq`'s row 0; stable for the whole load
    size_t row_bytes = 0;
    int64_t rows_reserved = 0;      // address space
    int64_t rows_mapped = 0;        // backed now: the core keeps this >= pos + window before calling the family
    void* undo_base = nullptr;      // Fixed with undo > 0: `undo` more copies of row 0, one after the other
    bool in_vram = true;            // false: pinned RAM (split context memory); the family reads it over the link
};

class ContextPool {
public:
    virtual ~ContextPool() = default;
    virtual int find(int layer, int pass, int part) const = 0;   // index into FamilyNeeds::caches, -1: none
    virtual CacheView view(int cache, int seq) const = 0;
    virtual int n_seq() const = 0;                               // conversations held at once
};

// ---------------------------------------------------------------------------------------------------------------
// Experts and their homes. One ExpertLayer per MoE layer. The VRAM part is a slot array; which expert is in which slot
// is a device array the kernels read (slot_of), so moves and loans change data, never a recorded graph.
struct ExpertPart {
    WeightRef vram;                 // ne2 = VRAM slots (own + lendable); slot s at vram.data + s * vram.nb2
    const void* ram = nullptr;      // host copy of every expert (null: none in RAM), expert e at ram + e * ram_stride
    size_t ram_stride = 0;
    Type ram_type = T_F32;          // may differ from vram.type (CPU repack)
    Layout ram_layout = Layout::File;
    const float* scale = nullptr;   // device: one output scale per expert, by expert id (NVFP4 files); may be null
};

// What a RAM expert computes, for the CPU worker (the family states its own maths; the core runs it).
struct CpuExpertRecipe {
    enum Act : uint8_t { SwiGlu, GeGlu, SwiGluOai, Relu2, SoftcapSwiGlu };
    Act act = SwiGlu;
    float clamp = 0.0f;             // SwiGluOai limit (gpt-oss 7), DeepSeek V4 per-layer clamp, relu2 tanh clamp
    float alpha = 0.0f;             // SwiGluOai 1.702; softcap gate cap
    float beta = 0.0f;              // softcap up cap
    const float* bias_gate = nullptr, * bias_up = nullptr, * bias_down = nullptr;   // host, per expert rows (gpt-oss)
};

struct ExpertLayer {
    int layer = -1;
    int n_expert = 0, n_used = 0;
    int x_dim = 0, ff = 0, out_dim = 0;   // input width (latent width for LatentMoE), expert width, output width
    ExpertPart gate_up, gate, up, down;   // gate_up or gate+up; up alone for relu2 experts; unused parts empty
    int32_t* slot_of = nullptr;     // device [n_expert]: VRAM slot, or -1 (in RAM)
    int slots_own = 0;              // slots always mapped
    int slots_cap = 0;              // slots the region could hold (own + lendable)
    bool all_vram = false;          // every expert has a slot: no mailbox needed this load
    Mailbox* mailbox = nullptr;     // host address (worker side); null when all_vram
    Mailbox* mailbox_dev = nullptr; // the address the post/wait kernels take
    int max_tok_mailbox = 0;        // steps of more tokens don't use the mailbox (prompt: experts streamed or lent)
};

class ExpertTable {
public:
    virtual ~ExpertTable() = default;
    virtual int n_layers() const = 0;
    virtual const ExpertLayer* layer(int il) const = 0;          // null: not a MoE layer
    // bind time: how the worker computes this layer's RAM experts
    virtual void set_cpu_recipe(int il, const CpuExpertRecipe& r) = 0;
};

// ---------------------------------------------------------------------------------------------------------------
// Fixed-address working memory. A family asks for its worst case per window width and per prompt chunk in FamilyNeeds;
// the core reserves it once. Prompt scratch lives in a region the core may unmap between prompts (lent to experts)
// and maps again before the next prompt_chunk (today's lend_).
class Scratch {
public:
    virtual ~Scratch() = default;
    virtual void* decode(int width) = 0;      // width 1 .. FamilyNeeds::max_window
    virtual void* prompt() = 0;               // mapped only during record_prompt
};

// The step's inputs and outputs at fixed device addresses, written / read by the core around each step.
struct StepArgs {                             // device; the kernels read it, the core writes it before each replay
    int32_t seq = 0;
    int32_t n_tok = 0;
    int64_t pos0 = 0;                         // position of tokens[0]
    int64_t kv_rows = 0;                      // rows attention covers (pos0 + n_tok, or the ring's rows in use)
    int32_t undo = 0;                         // 1: keep undo copies (a check of guesses)
    int32_t want_taps = 0;
    int32_t hot_only = 0;                     // self-drafting: VRAM experts only (today's set_hot_only)
    int32_t loop_passes = 0;                  // looped models drafting with fewer passes (0: all)
};

struct StepIo {
    StepArgs* args = nullptr;                 // device
    int32_t* tokens = nullptr;                // device [max rows]
    int32_t* cells = nullptr;                 // device [max rows]: cache row of each token (several conversations)
    float* image_rows = nullptr;              // device [n_embd, max rows] or null: image words replacing tokens
    float* logits = nullptr;                  // device [vocab_stride, logit_rows]: the family writes, the sampler reads
    int vocab_stride = 0;
    int logit_rows = 0;                       // max_window (decode) or 1 (prompt)
    int16_t* picks = nullptr;                 // device [n_tok, n_moe_layers, n_used] or null: what the routers chose
    float* taps = nullptr;                    // device [tap_width, max rows] or null: hidden states for drafters
};

// ---------------------------------------------------------------------------------------------------------------
// Captured graphs, kept by the core. Key: (kind, width). Dropped when the core changes an address a graph reads
// (context resized, model reloaded); never for expert moves or growth inside reserved regions.
class GraphCache {
public:
    virtual ~GraphCache() = default;
    // Replays the graph for key, recording it first with `launches` if there is none. Not capturable: runs launches.
    virtual Status run(int kind, int width, StreamH s, const std::function<Status()>& launches, bool capturable) = 0;
    virtual void drop_all() = 0;
};

// ---------------------------------------------------------------------------------------------------------------
// Everything a family may use. One per loaded model.
class Core {
public:
    virtual ~Core() = default;
    virtual const ModelInfo& info() const = 0;
    virtual const TensorTable& tensors() const = 0;
    virtual Backend& gpu() = 0;               // the card that runs the family's kernels
    virtual StreamH compute() = 0;            // the queue the family enqueues on
    virtual ContextPool& context() = 0;
    virtual ExpertTable& experts() = 0;
    virtual Scratch& scratch() = 0;
    virtual const StepIo& io() = 0;
    virtual GraphCache& graphs() = 0;
    // A small device copy of host numbers made at bind time (F32 copies of F16 norms, a rope table...). Freed with the model.
    virtual Status upload(const void* host, size_t bytes, void** dev) = 0;
};

} // namespace tlm
