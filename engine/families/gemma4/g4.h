// gemma4 family (Gemma 4 E2B / E4B with per-layer inputs, 26B-A4B MoE, 31B dense): the decode step as a recipe of
// engine/kernels' shared blocks plus the few kernels the library has no shared version of (g4_kernels.cuh), ggml-free.
//
// Plain C++ here (no GPU or ggml headers): what a caller hands over (Model: weights, caches and settings as device
// addresses and GGUF type numbers) and what it gets (Engine). Two callers, as for the qwen35 family:
//   - the family (family.cpp, tlm::Family "gemma4"): the core places everything and captures; Engine only enqueues on the
//     core's stream into the core's scratch (family mode);
//   - src/model_engine.cpp with TIERLM_ENGINE=2 (g4_hook.patch, README.md): today's loader placed the weights and caches;
//     Engine owns its working memory, captures one graph per window width, copies logits back (standalone mode).
//
// What the step does per token (the ggml path's build.cpp / attn.cpp attn_gemma4, in the same order):
//   x = embedding row * sqrt(E); E2B/E4B: per-layer inputs pl[layer] = (rms(proj(x) / sqrt(E)) * w + table row * sqrt(P)) / sqrt(2)
//   per layer: h = rms(x) * attn_norm; q, k, v products (k as v on full layers without attn_v; no k/v where the layer reads
//     an earlier layer's cache); q, k normed per head with weights, v normed without; NeoX rotation (sliding layers: own
//     base; full layers: the file base, linear scale and per-pair factors rope_freqs); attention with scale 1 over the
//     last n_swa positions (sliding) or all of them (full); x += rms(o) * post_attention_norm
//     h = rms(x) * ffn_norm; dense GeGLU (tanh) MLP, or (26B) that MLP beside the routed experts: router on
//     rms(x) * router_scale / sqrt(E), softmax over all, top k renormalised, each pick times its expert's scale, experts on
//     rms(x) * pre_ffw_norm_2, GeGLU; ffn = rms(rms(mlp) * post_ffw_norm_1 + rms(moe) * post_ffw_norm_2) * post_ffw_norm;
//     x += ffn; E2B/E4B: x += rms(proj(gelu(inp_gate(x)) * pl[layer])) * post_norm; x *= layer_output_scale
//   final: rms(x) * output_norm, head, logits = cap * tanh(logits / cap)
//
// Shapes the kernels take (checked at create): width a multiple of 256 (the per-copy norm's block), heads 128, 256 or 512
// wide (512: the family's own attention kernel) with at most 16 query heads a KV head, FFN and expert widths multiples of
// 32, per-layer input width a multiple of 32, at most 512 experts and 16 picked, f16 context memory, one conversation.
#pragma once
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace tlm {
namespace g4 {

struct Mat {                        // one weight matrix (or expert stack) on the card
    const void * data = nullptr;
    int type = 0;                   // GGUF type number (engine/quant.h tlm::Type)
    int64_t ne0 = 0, ne1 = 0, ne2 = 1;
    size_t nb1 = 0, nb2 = 0;        // bytes a row, bytes an expert
    bool valid() const { return data != nullptr && ne0 > 0 && ne1 > 0; }
};

struct Layer {
    bool swa = false;               // sliding-window layer (else full attention)
    int hd = 0, n_kv = 0, n_rot = 0;     // this layer's head size, key/value heads, rotated size
    int kv_src = -1;                // >= 0: reads that earlier layer's cache and writes none (no k / v products)
    const float * attn_norm = nullptr, * attn_post_norm = nullptr, * ffn_norm = nullptr, * ffn_post_norm = nullptr;
    Mat wq, wk, wv, wo;             // wv unset on a full layer: values are the keys' projection (before the key norm)
    const float * q_norm = nullptr, * k_norm = nullptr;
    void * k_cache = nullptr, * v_cache = nullptr;   // f16 rows; position p in cell p % ring (the source layer's, if shared)
    size_t k_row = 0, v_row = 0;                     // bytes a cell
    int ring = 0;                                    // cells (sliding layers: a ring of >= n_swa + 15; else the context)
    // feed-forward: the dense GeGLU MLP (every layer), and on MoE layers the experts beside it
    Mat gate, up, down;
    Mat router, gate_up_x, gate_x, up_x, down_x;
    const float * router_scale = nullptr;            // [E] ffn_gate_inp.scale
    const float * exp_scale = nullptr;               // [n_expert] ffn_down_exps.scale (each pick's output times it), or null
    const float * pre_norm2 = nullptr, * post_norm1 = nullptr, * post_norm2 = nullptr;
    // per-layer input (E2B / E4B)
    Mat ple_gate, ple_proj;         // inp_gate [E -> P], proj [P -> E]
    const float * ple_post = nullptr;
    const float * out_scale = nullptr;               // [1] layer_output_scale, or null
};

struct Model {
    int n_layer = 0, n_embd = 0, n_head = 0;
    float rms_eps = 1e-6f;
    int n_swa = 0;                  // sliding layers see positions pos - n_swa + 1 .. pos
    float rope_base = 10000.0f, rope_base_swa = 10000.0f, rope_scale = 1.0f;   // rope_scale: full layers' linear factor (1 / factor)
    const float * rope_freqs = nullptr;              // [hd_full / 2] full layers' per-pair factors, or null
    int n_expert = 0, n_expert_used = 0, n_ff_exp = 0;
    int n_ple = 0;                  // per-layer input width (0: none)
    float final_softcap = 0.0f;     // 0: none
    int n_vocab = 0;
    int ctx = 0;                    // positions the full layers' caches hold
    std::vector<Layer> layers;
    const float * out_norm = nullptr;
    Mat head;
    Mat tok_embd;                   // on the card: rows read by token id on the card; unset: rows from the host
    float embd_scale = 1.0f;        // sqrt(E)
    Mat ple_tok;                    // per_layer_token_embd [P * n_layer] a token: on the card, or unset (rows from the host)
    Mat ple_model_proj;             // per_layer_model_proj [E -> P * n_layer]
    const float * ple_norm = nullptr;                // [P] per_layer_proj_norm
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
    float * dev_hidden = nullptr;          // want_hidden: [rows][E]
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
    // n tokens (1..16) at positions pos0.. . Token ids are needed when the embedding or the per-layer table is on the card;
    // otherwise embedding rows [n][E] (already times sqrt(E), as the host makes them) and per-layer rows [n][P * n_layer]
    // (the table's rows as they are). undo: a check; nothing to undo here (no running state), kept for the callers' shape.
    // logits: [n][n_vocab] (or null). hidden (Options::want_hidden): [n][E] (or null).
    virtual int step(int n, int pos0, const int32_t * tokens, const float * embd, const float * ple_rows, bool undo,
                     float * logits, float * hidden = nullptr) = 0;
    virtual int accept(int n_keep) = 0;          // after an undo step (no state to put back: cache rows past it are rewritten)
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

} // namespace g4
} // namespace tlm
