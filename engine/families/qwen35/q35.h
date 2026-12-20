// qwen35 family (Qwen3.5 / 3.6 / 3.8 dense and MoE, Qwen3-Next): the decode step as a recipe of engine/kernels' shared
// blocks, ggml-free (phase 8).
//
// Plain C++ here (no GPU or ggml headers): what a caller hands over (Model: weights, caches and settings as device
// addresses and GGUF type numbers) and what it gets (Engine). Two callers:
//   - the family (family.cpp, tlm::Family "qwen35" / "qwen35moe" / "qwen3next"): the core places everything and captures;
//     Engine only enqueues on the core's stream into the core's scratch (family mode);
//   - src/model_engine.cpp with TIERLM_ENGINE=2 (README.md, "Routing TIERLM_ENGINE=2"): today's loader placed the
//     weights and caches; Engine owns its working memory, captures one graph per window width and undo setting, copies
//     logits back (standalone mode).
// The residual stream is one copy of the width (no hyper-connections): the library's per-copy norm with one copy is the
// plain RMS norm, and its inject epilogue with a multiplier of 1 is the plain residual add.
//
// Shapes the kernels take (checked at create): width a multiple of 32, DeltaNet heads 128 wide, attention heads 128 or
// 256 wide with at most 16 query heads a KV head, at most 512 experts and 16 picked, expert widths multiples of 32,
// convolution taps <= 8, f16 context memory, one conversation.
#pragma once
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace tlm {
namespace q35 {

struct Mat {                        // one weight matrix (or expert stack) on the card
    const void * data = nullptr;
    int type = 0;                   // GGUF type number (engine/quant.h tlm::Type)
    int64_t ne0 = 0, ne1 = 0, ne2 = 1;
    size_t nb1 = 0, nb2 = 0;        // bytes a row, bytes an expert
    bool valid() const { return data != nullptr && ne0 > 0 && ne1 > 0; }
};

enum Kind : int { DELTANET = 0, ATTENTION = 1 };

struct Layer {
    int kind = DELTANET;
    const float * attn_norm = nullptr;   // [E] (the file's 1 + w)
    const float * ffn_norm = nullptr;    // [E] post_attention_norm
    // Gated DeltaNet: q|k|v (+ z) apart or joined; beta/alpha apart, joined (qwen35), or per key head (qwen3next ssm_ba)
    Mat qkvz, qkv, z, ba, beta, alpha, ba_grouped, ssm_out;
    const float * conv_w = nullptr, * dt = nullptr, * a = nullptr, * ssm_norm = nullptr;
    float * conv_state = nullptr;   // [conv_dim][kc - 1], oldest first
    float * ssm_state = nullptr;    // [Hv][S][S], transposed per head
    // gated attention
    Mat wq, wk, wv, wo;             // wq: [q | gate] per head (2 hd rows a head)
    const float * q_norm = nullptr, * k_norm = nullptr;
    void * k_cache = nullptr, * v_cache = nullptr;   // f16 rows, one a position (cell = position)
    size_t k_row = 0, v_row = 0;                     // bytes a position
    // feed-forward: dense SwiGLU, or routed experts + a shared expert with a sigmoid gate
    Mat gate, up, down;
    Mat router, gate_up_x, gate_x, up_x, down_x;
    Mat gate_s, up_s, down_s, gate_inp_s;
};

struct Model {
    int n_layer = 0, n_embd = 0;
    float rms_eps = 1e-6f;
    int ssm_state = 0, ssm_k_heads = 0, ssm_v_heads = 0, ssm_conv = 0;
    bool v_grouped = false;         // qwen3next: value heads grouped by key head (else tiled)
    bool dn_sigmoid_gate = false;   // the gated norm's gate: silu(z) for these families
    int n_head = 0, n_head_kv = 0, head_dim = 0, n_rot = 0;
    float rope_base = 10000.0f, rope_scale = 1.0f, rope_attn_factor = 1.0f, kq_scale = 0.0f;
    int n_ff = 0;                   // dense FFN width (qwen35)
    int n_expert = 0, n_expert_used = 0, n_ff_exp = 0, n_ff_shexp = 0;
    bool expert_renorm = true;
    float expert_scale = 1.0f;
    int n_vocab = 0;
    int ctx = 0;                    // positions the caches hold
    std::vector<Layer> layers;
    const float * out_norm = nullptr;
    Mat head;
    Mat tok_embd;                   // on the card: rows read from token ids on the card; unset: rows from the host
    float embd_scale = 1.0f;
};

struct Options {
    int device = 0;
    bool graphs = true;             // standalone: one captured graph per width and undo setting
    bool pdl = true;                // sm_90+: programmatic dependent launch
    bool graph_hash = false;        // print check G lines (TIERLM_GRAPH_HASH=1)
    int tier_t_min = 99;            // tier T products / experts from this width on (off by default: see README)
    bool want_hidden = false;       // write each row's hidden state after the final norm [n][E] (what the MTP block reads)
    // family mode (scratch set): enqueue on this stream, into this working memory, inputs and outputs at these device
    // addresses. Size: scratch_bytes(model).
    void * stream = nullptr;
    void * scratch = nullptr;
    const int32_t * dev_n_tok = nullptr;   // StepArgs fields (device)
    const int64_t * dev_pos0 = nullptr;
    const int32_t * dev_undo = nullptr;
    const int32_t * dev_n_keep = nullptr;  // the kept count for the commit (device)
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
    // as floats (tok_embd unset). undo: a check: the conversation state stays as it was until accept(n_keep).
    // logits: [n][n_vocab] (or null). hidden (Options::want_hidden): [n][E], the hidden states after the final norm (or null).
    virtual int step(int n, int pos0, const int32_t * tokens, const float * embd, bool undo, float * logits, float * hidden = nullptr) = 0;
    virtual int accept(int n_keep) = 0;          // after an undo step: keep its first n_keep tokens' state
    virtual const std::string & error() const = 0;

    // ---- family mode ----
    virtual int record(int width, const TraceDst * trace) = 0;    // one window on Options::stream
    virtual int record_commit() = 0;                              // advance the state by *dev_n_keep tokens

    // ---- checks ----
    // trace points every traced step writes (family.h): attn_out-L, ffn_out-L for each layer, then final
    virtual void trace_names(std::vector<std::string> & names, std::vector<int> & layers, std::vector<int> & widths) const = 0;
    struct GraphLine { std::string kind; int width; int nodes; uint64_t hash; };
    virtual std::vector<GraphLine> graph_lines() const = 0;
};

std::string graph_line_text(const Engine::GraphLine & g);

} // namespace q35
} // namespace tlm
