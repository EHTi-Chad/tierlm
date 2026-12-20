// tierlm engine contracts: CPU work beside the card (Chad, Dec 19). Three kinds, each a worker with its own CPU kernels
// (engine/cpu, compartment 7: AVX2 / AVX-512 picked at run time, read through engine/quant.h; no ggml-cpu):
//   1. experts in RAM          - mailbox.h + CpuExpertRecipe (core.h). The family states the maths; the core runs it.
//   2. attention over context memory in RAM - relay.h (RELAY_ATTN) + CpuAttnRecipe below. The family states the maths;
//      the core runs it. Plain attention only (GQA, sliding window, sinks, softcap, f16 / q8_0 rows), as today.
//   3. whole layers in RAM     - relay.h (RELAY_LAYERS) + CpuLayers below. A layer is the family's own maths, so the
//      family gives the CPU version of its blocks (built from engine/cpu's shared CPU blocks); the core only hands over
//      the hidden state and the host addresses.
// There is no CPU-only mode: a load always has a card (`Core::gpu()`); the CPU takes what placement put in RAM.
//
// Owner: compartment 1 (this file). Worker and CPU kernels: 7. Families' CpuLayers: 4 and 9.
#pragma once
#include <cstddef>
#include <cstdint>
#include <vector>

#include "relay.h"
#include "status.h"
#include "tensor.h"

namespace tlm {

class ContextPool;

// Where a layer runs this load. Decided by placement (compartment 2) from the family's FamilyNeeds::cpu_layers and the
// room on the card, fixed for the load, so a recorded graph may depend on it.
enum class LayerHome : uint8_t {
    Gpu,            // everything on the card
    GpuCpuAttn,     // weights on the card, keys/values in RAM, attention on the CPU (RELAY_ATTN per layer)
    Cpu,            // weights, caches and maths in RAM (part of a RELAY_LAYERS run)
};

// What a RAM-cache attention layer computes, for the core's CPU attention worker.
struct CpuAttnRecipe {
    int layer = -1, pass = 0;
    int n_head = 0, n_head_kv = 0;
    int head_dim_k = 0, head_dim_v = 0;
    float scale = 1.0f;             // usually 1/sqrt(head_dim_k); the family's own value (Gemma: query_pre_attn_scalar)
    float softcap = 0.0f;           // 0: none (Gemma 2/3 style tanh cap on scores)
    int window = 0;                 // 0: every earlier row; > 0: the last `window` rows (sliding layers)
    const float* sinks = nullptr;   // host [n_head] or null: an extra logit per head that takes weight but gives no value (gpt-oss)
    int cache_k = -1, cache_v = -1; // indices into FamilyNeeds::caches; their CacheView::home is CacheHome::Ram
    // The relay's in row: q [n_head * head_dim_k], then k [n_head_kv * head_dim_k], then v [n_head_kv * head_dim_v],
    // rope and norms already applied on the card. The worker converts k, v to the cache's type (CacheSpec::type), writes
    // them at rows pos0.., attends causally over rows [0, kv_rows) (or the window), out row: [n_head * head_dim_v].
    int q_width() const { return n_head * head_dim_k; }
    int in_width() const { return n_head * head_dim_k + n_head_kv * (head_dim_k + head_dim_v); }
    int out_width() const { return n_head * head_dim_v; }
};

// Host view of one RAM-home cache for a CPU job (from ContextPool::view(...).host).
struct HostCache {
    void* rows = nullptr;           // row 0 of the conversation
    size_t row_bytes = 0;
    int64_t rows_mapped = 0;
    void* undo = nullptr;           // Fixed caches with undo copies, as CacheView::undo_base
};

// A family's CPU version of whole layers. Run by a core worker thread pool when a RELAY_LAYERS box is posted. It reads
// weights through host addresses (TensorDesc::host of RAM-home tensors) and its caches through HostCache; it must give the
// numbers its GPU recipe gives within the kernel tolerance (rule 7; checked per layer through the trace hook, family.h).
class CpuLayers {
public:
    virtual ~CpuLayers() = default;
    // Can layer il run on the CPU at all (some blocks may have no CPU version yet: placement then keeps them on the card).
    virtual bool can_run(int il) const = 0;
    // Numbers a row of the hidden state handed over (n_embd; hyper-connection families: every stream).
    virtual int width() const = 0;
    // After placement: the host addresses of the layers placement put in RAM, and their caches.
    virtual Status bind_host(const TensorTable& tensors, const ContextPool& pool, const std::vector<LayerHome>& homes) = 0;
    // Layers [lo, hi) over rows [pos0, pos0 + n_tok) of conversation seq; x is [width, n_tok] f32, in and out.
    // `threads` workers call this together with the same arguments and their own index (the family splits the rows).
    virtual Status run(int lo, int hi, int seq, int64_t pos0, int n_tok, float* x, int thread, int threads) = 0;
    // The CPU half of Family::accept / reset for the layers it holds (Fixed caches in RAM: host copies).
    virtual void accept(int seq, int n_tok, int n_keep) = 0;
    virtual void reset(int seq) = 0;
};

// The core's side, as a family sees it at bind time: which layers are where, and the relay boxes its kernels post to.
// One box per RELAY_LAYERS run and per GpuCpuAttn layer (and pass). The boxes live in mapped pinned memory.
class CpuWork {
public:
    virtual ~CpuWork() = default;
    virtual const std::vector<LayerHome>& homes() const = 0;           // [n_layer]
    // The run of Cpu layers starting at il (homes()[il] == Cpu and homes()[il - 1] != Cpu), or null.
    virtual RelayBox* layers_box(int il, int* hi_out) = 0;             // device address (what the post/wait kernels take)
    virtual RelayBox* attn_box(int il, int pass = 0) = 0;              // device address, null unless GpuCpuAttn
    // Bind time: what the attention worker computes for a GpuCpuAttn layer.
    virtual Status set_attn_recipe(const CpuAttnRecipe& r) = 0;
    // Bind time: the family's CPU layers (needed when any home is Cpu).
    virtual Status set_layers(CpuLayers* l) = 0;
    virtual int threads() const = 0;                                   // shared by all three workers
};

} // namespace tlm
