// gpt-oss family (GGUF architecture "gpt-oss": gpt-oss-20b, gpt-oss-120b, HyperNova-60B): the decode step as a recipe
// of engine/kernels' shared blocks plus the few gpt-oss pieces the library lacks (gpo_kernels.cuh), ggml-free.
//
// Plain C++ here (no GPU or ggml headers): what a caller hands over (Model: weights, caches and settings as device
// addresses and GGUF type numbers) and what it gets (Engine). Two callers, as for the qwen35 family:
//   - the family (family.cpp, tlm::Family "gpt-oss"): the core places everything and captures; Engine only enqueues on
//     the core's stream into the core's scratch (family mode);
//   - src/model_engine.cpp with TIERLM_ENGINE=2 (gpo_hook.patch): today's loader placed the weights and caches; Engine
//     owns its working memory, captures one graph per window width, copies logits back (standalone mode).
//
// gpt-oss has no recurrent state: a window's only lasting effect is its keys and values, written at each token's cell.
// A check's rejected tokens leave rows the next tokens overwrite, so accept() has nothing to put back (rings are sized
// so a window never writes over a row one of its own tokens, or a later kept token, still reads: see Layer::ring).
//
// Shapes the kernels take (checked at create): width a multiple of 32, attention heads 64, 128 or 256 wide with at most
// 16 query heads a KV head, rotated size even and <= 128 numbers, at most 512 experts and 16 picked, expert width a
// multiple of 32, f16 or q8_0 context memory, one conversation.
#pragma once
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace tlm {
namespace gpo {

struct Mat {                        // one weight matrix (or expert stack) on the card
    const void * data = nullptr;
    int type = 0;                   // GGUF type number (engine/quant.h tlm::Type)
    int64_t ne0 = 0, ne1 = 0, ne2 = 1;
    size_t nb1 = 0, nb2 = 0;        // bytes a row, bytes an expert
    bool valid() const { return data != nullptr && ne0 > 0 && ne1 > 0; }
};

enum KvKind : int { KV_F16 = 0, KV_Q8_0 = 1 };

struct Layer {
    bool swa = false;               // attends to the last Model::n_swa positions only (else to every earlier one)
    int ring = 0;                   // rows of a ring cache (cell = position mod ring), 0: one row a position (cell =
                                    // position). A ring must hold n_swa + 15 rows at least (a 16-token window's writes
                                    // never reach a row its first token reads)
    const float * attn_norm = nullptr;   // [E]
    const float * ffn_norm = nullptr;    // [E] post_attention_norm
    Mat wq, wk, wv, wo;
    const float * bq = nullptr, * bk = nullptr, * bv = nullptr, * bo = nullptr;   // F32 biases
    const float * sinks = nullptr;  // [n_head] one learned score a head (in the softmax, never attended to)
    void * k_cache = nullptr, * v_cache = nullptr;
    size_t k_row = 0, v_row = 0;    // bytes a cell
    // experts: router (+ bias), gate and up apart or joined (weights only: the biases are always apart, as in the files
    // and src/model/load.cpp), down; per-expert biases [n_expert][rows] F32
    Mat router, gate_up_x, gate_x, up_x, down_x;
    const float * router_b = nullptr;
    const float * gate_b = nullptr, * up_b = nullptr, * down_b = nullptr;
};

struct Model {
    int n_layer = 0, n_embd = 0;
    float rms_eps = 1e-5f;
    int n_head = 0, n_head_kv = 0, head_dim = 0, n_rot = 0;
    float rope_base = 150000.0f;
    std::vector<float> rope_ff;     // [n_rot / 2] per-pair divisors of the rotation frequency (YaRN as computed by
                                    // src/model/load.cpp, "truncate": false), empty: none
    float rope_attn_factor = 1.0f;  // cos and sin scaled by it (YaRN: 0.1 ln(factor) + 1)
    float kq_scale = 0.0f;          // 0: 1 / sqrt(head_dim)
    int n_swa = 128;                // sliding window (positions), > 0 when any layer slides
    int n_expert = 0, n_expert_used = 0, n_ff_exp = 0;
    float swiglu_alpha = 1.702f, swiglu_limit = 7.0f;
    int kv_type = KV_F16;
    int n_vocab = 0;
    int ctx = 0;                    // positions a Rows cache holds
    std::vector<Layer> layers;
    const float * out_norm = nullptr;
    Mat head;
    Mat tok_embd;                   // on the card: rows read from token ids on the card; unset: rows from the host
};

struct Options {
    int device = 0;
    bool graphs = true;             // standalone: one captured graph per width
    bool pdl = true;                // sm_90+: programmatic dependent launch
    bool graph_hash = false;        // print check G lines (TIERLM_GRAPH_HASH=1)
    bool want_hidden = false;       // write each row's hidden state after the final norm [n][E]
    // family mode (scratch set): enqueue on this stream, into this working memory, inputs and outputs at these device
    // addresses. Size: scratch_bytes(model).
    void * stream = nullptr;
    void * scratch = nullptr;
    const int32_t * dev_n_tok = nullptr;   // StepArgs fields (device)
    const int64_t * dev_pos0 = nullptr;
    const int32_t * dev_tokens = nullptr;  // [rows] token ids
    float * dev_logits = nullptr;          // [rows][vocab_stride]
    int vocab_stride = 0;
    float * dev_hidden = nullptr;          // want_hidden: [rows][E] (StepIo::taps)
};

struct TraceDst {                   // where the per-layer trace points land (family.h TracePoint order: trace_names)
    float * base = nullptr;         // device
    const size_t * offsets = nullptr;   // bytes, one a point
};

class Engine {
public:
    static Engine * create(const Model & m, const Options & o, std::string & err);
    static size_t scratch_bytes(const Model & m);
    virtual ~Engine() = default;

    // ---- standalone mode ----
    // n tokens (1..16) at positions pos0.. : token ids (read on the card from Model::tok_embd) or embedding rows [n][E]
    // as floats (tok_embd unset). undo: a check (nothing to keep apart: see the top of this file; accept(n_keep) only
    // checks the count). logits: [n][n_vocab] (or null). hidden (Options::want_hidden): [n][E] (or null).
    virtual int step(int n, int pos0, const int32_t * tokens, const float * embd, bool undo, float * logits, float * hidden = nullptr) = 0;
    virtual int accept(int n_keep) = 0;
    virtual const std::string & error() const = 0;

    // ---- family mode ----
    virtual int record(int width, const TraceDst * trace) = 0;    // one window on Options::stream

    // ---- checks ----
    // trace points every traced step writes (family.h): attn_out-L, ffn_out-L for each layer, then final
    virtual void trace_names(std::vector<std::string> & names, std::vector<int> & layers, std::vector<int> & widths) const = 0;
    struct GraphLine { std::string kind; int width; int nodes; uint64_t hash; };
    virtual std::vector<GraphLine> graph_lines() const = 0;
};

std::string graph_line_text(const Engine::GraphLine & g);

} // namespace gpo
} // namespace tlm
