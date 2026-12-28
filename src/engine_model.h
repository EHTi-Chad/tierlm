// What the loader hands the engine (model_engine.cpp): where each weight and each memory of a model lies, layer by layer. Nothing is owned here.
#pragma once
#include <cstddef>
#include <cstdint>

namespace tierlm { namespace em {

struct mat { const void* data; int type; int64_t ne0, ne1; size_t nb1; };                    // ne1 rows of ne0 numbers, nb1 bytes apart
struct exp { const void* data; int type; int64_t ne0, ne1, ne2; size_t nb1, nb2; };          // ne2 experts' matrices, nb2 bytes apart

enum { DELTANET = 0, ATTENTION = 1 };

// The stream mixer before a block: down and inject as one matrix (di) or two, then up.
struct mixer { const float* norm; mat di, down, inj, up; };

struct layer {
    int kind;                                    // DELTANET or ATTENTION
    mixer mix_attn, mix_ffn;
    // Gated DeltaNet: q, k, v and the gate z as one matrix or two; beta and alpha as one or two; its memories, written in place
    mat qkvz, ba, ssm_out, qkv, z, beta, alpha;
    const float *conv_w, *dt, *a, *ssm_norm;
    float *conv_state, *ssm_state;
    // gated attention, its context memory (row p at p * k_row bytes), and the sparse attention's indexer (kc: its keys, one row a position)
    mat wq, wk, wv, wo;
    const float *q_norm, *k_norm;
    const float *bq, *bk, *bv;                   // biases on q, k and v (Qwen2; null: none)
    // latent attention (model::mla): q's first product and its norm (none: wq reads the layer's input), the packed row's product and norm, and
    // each head's way in and out of the packed row (16-bit or 32-bit)
    mat wq_a, wkv_a;
    exp kb, vb;
    const float *q_a_norm, *kv_a_norm;
    const float* router_bias;                    // DeepSeek V3: added to the experts' chances when choosing
    void *k_cache, *v_cache;
    size_t k_row, v_row;
    mat idx_q, idx_k;
    const float *idx_q_norm, *idx_k_norm;
    void* kc;
    int qsa_ratio, qsa_slot;                     // ratio 0: no indexer; slot: its place among the step's keys
    // experts (gate and up as one matrix or two; sc_*: each expert's scale, may be null) and the shared expert
    mat router;
    exp gate_up, gate, up, down;
    const float *sc_gu, *sc_gate, *sc_up, *sc_down;
    mat gate_s, up_s, down_s, gate_inp_s;
    // the per-layer n-gram embedding (ple_key.data null: none here)
    mat ple_key, ple_value;
    const float *ple_norm_key, *ple_norm_query, *ple_norm_conv, *ple_conv;
    float* ple_state;
    const void* ple_conv_raw;                    // (the convolution when it isn't in 32-bit floats)
    int ple_conv_type;
    // SenseNova-Loop: the stream routers before attention and the feed-forward part (null: one stream), and where the streams begin and end
    const float *sn_aw, *sn_ab, *sn_fw, *sn_fb;
    int sn_enter, sn_leave;
};

struct model {
    int n_layer, n_embd, hc, hc_rank;
    int hc_prescaled;                            // the mixers' norms already hold 1 / hc
    float rms_eps;
    int ssm_state, ssm_k_heads, ssm_v_heads, ssm_conv, dn_sigmoid_gate;
    int v_grouped;                               // Qwen3-Next: value heads grouped by key head, beta and alpha (ba) per key head
    int n_head, n_head_kv, head_dim, n_rot;
    float rope_base, rope_scale, rope_attn_factor, kq_scale;
    int norm_whole;                              // q_norm and k_norm over all of a token's heads together (OLMoE), not each head
    int rope_pairs;                              // Llama's rotation: numbers next to each other, not halves
    const float* rope_ff;                        // each pair's frequency divisor, on the card (null: none)
    int qsa_heads, qsa_dim, qsa_budget, n_qsa;
    int ctx;                                     // positions the context memory holds
    int n_expert, n_expert_used, n_ff_exp, n_ff_shexp, expert_renorm;
    int mla, q_lora, kv_lora, nope, v_dim;       // DeepSeek's latent attention
    int n_ff_lead, router_sigmoid;               // the dense first layers' width; experts' chances each on its own
    float expert_scale;
    int ple_dim, ple_heads, ple_kernel, ple_dil;
    const layer* layers;
    const float* out_norm;
    mat out_down, out_up, head;
    int n_vocab;
    int sn, sn_iters, sn_fixed;                  // SenseNova-Loop: 2 streams in some layers, which come one a visit
    float sn_pre;
};

} } // namespace tierlm::em
