// src/model/hparams.h: Hparams, every family's switches (S1, rebuild/contracts/SPLIT_PLAN.md). Included by model.h.
#pragma once
#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>

namespace tierlm {

struct Hparams {
    std::string arch;
    int n_layer = 0, n_embd = 0, n_head = 0, n_head_kv = 0, head_dim = 0, n_rot = 0;
    int n_ff = 0;                     // dense FFN width
    int n_ff_exp = 0;                 // width of each expert (MoE)
    int n_expert = 0, n_expert_used = 0, n_vocab = 0, n_ctx = 0;
    float rope_base = 10000.0f, rope_scale = 1.0f, rms_eps = 1e-5f;
    // Variations
    bool rope_neox = false;           // rotate halves (NeoX) instead of adjacent pairs (original Llama)
    // Gemma 3 / 4: the embedding scaled by sqrt(n_embd); a norm after attention and after the feed-forward block too
    // (before each is added back); GELU (tanh) in the feed-forward block; sliding-window layers rotate positions with
    // their own base (rope_base_swa), the full ones with rope_base and the file's scaling
    bool gemma = false;
    float embd_scale = 0.0f;          // 0: none
    float rope_base_swa = 0.0f;       // 0: as the other layers
    bool gelu_ffn = false;
    float final_softcap = 0.0f;       // logits = cap tanh(logits / cap) (0: none)
    float attn_softcap = 0.0f;        // the same on the attention scores
    // Gemma 4: per layer, the head size, the key/value heads and the rotated size (sliding and full layers differ;
    // empty: head_dim, n_head_kv, n_rot everywhere). Full layers without their own value projection use the key's
    // (before its norm); values are normed (no weight); attention scale 1. The layers from kv_from on keep no cache
    // of their own: each reads that of the last layer before kv_from of its kind (sliding or full). The 26B A4B's
    // layers run a dense MLP and the experts side by side (see build). E2B / E4B: per-layer inputs (g4_ple wide).
    bool gemma4 = false;
    std::vector<int> hd_l, kvh_l, rot_l;
    // Muse Glimmer 1.5 (muse-glimmer), run as Gemma 3 (gemma is set too) with these differences: the embedding row is RMS-normed (no weights, no scale); SwiGLU; the
    // attention's output is gated by sigmoid of a matrix of its own (attn_gate); positions are rotated in adjacent pairs and only in the layers with a window
    // (rope_layer), with rope_base; the norms after a part use post_eps; logits = cap tanh(logit_scale * logits / cap).
    bool muse = false;
    float post_eps = 0.0f;            // the after-part norms' epsilon (0: rms_eps)
    float logit_scale = 1.0f;
    int kv_from = 0;
    int g4_ple = 0;
    std::vector<int> nh_l;            // per layer: the query heads (empty: n_head everywhere; Inkling 2's sliding layers)
    int nh_at(int il) const { return il >= 0 && il < (int)nh_l.size() && nh_l[il] ? nh_l[il] : n_head; }
    // Inkling 2 (Thinking Machines; "inkling2", "inkling2_loop"): no RoPE. Each attention layer's queries are scaled
    // per head and clipped to a length (qk_clip), keys clipped too, values normed; a bias by distance is read from each
    // token's own relative states (rel_dim per head, scaled and clipped to rel_clip, projected on a table of
    // rel_extent distances: the window's size in the sliding layers); one more score per token and head (a sink, zero
    // value); the output gated by sigmoid of the input. The full-attention layers scale queries and relative states by
    // 1 + log_alpha log(max(1, (pos + 1) / log_floor)). Short causal convolutions (conv taps) on the keys and values
    // (full layers: plus taps that depend on the token, per key/value head) and on both blocks' outputs, each with its
    // input added back and scaled. Instead of a plain residual, each layer reads the earlier blocks' outputs (a block
    // is res_block layers) mixed by attention with learned queries. Experts: sigmoid scores (a bias for choosing),
    // weights renormalised and scaled; softcapped SwiGLU, gate capped at situ_beta, up at situ_lbeta. Logits capped,
    // the padded vocabulary (output rows past n_vocab_real) dropped. The loop: layers [loop_lo, loop_hi) run
    // loop_passes times, each later pass from the same input, with messages from the previous pass (its last blocks
    // and output, mixed by 4 learned queries per layer) mixed into the queries', keys', values' and experts' inputs
    // through low-rank gates; each pass keeps its own cache (see Model::loop_slots_).
    bool ink = false;
    int ink_conv = 0, ink_rel_dim = 0, ink_rel_extent = 0, ink_res_block = 0, ink_log_floor = 0;
    float ink_qk_clip = 0, ink_rel_clip = 0, ink_log_alpha = 0, situ_beta = 0, situ_lbeta = 0;
    int ink_loop_rank = 0;
    bool ink_earlier = false;                 // the earlier layout of a looped file (arch "inkling2" with num_loops)
    int n_vocab_real = 0;             // logits kept (0: all the output rows); Inkling 2 pads its tables past it
    // A looped model (Inkling 2, and the looped layouts coming after it): layers [loop_lo, loop_hi) run loop_passes
    // times a token, each pass with its own cache (Model::loop_slots_); the layers after them read the last pass.
    // Guessing ahead with the model itself can run fewer passes (Model::set_loop_draft).
    int loop_lo = 0, loop_hi = 0, loop_passes = 1;
    int loop_n() const { return loop_hi - loop_lo; }
    bool looped() const { return loop_passes > 1 && loop_hi > loop_lo; }
    // The convolutions' saved inputs per layer: keys, values (head width x key/value heads each), both outputs
    static constexpr int kInkRing = 20;        // positions kept of the convolutions' inputs (engine/families/inkling: kInkRing)
    int ink_conv_ch(int il) const { return 2 * hd_at(il) * kvh_at(il) + 2 * n_embd; }
    int hd_at(int il) const { return il >= 0 && il < (int)hd_l.size() && hd_l[il] ? hd_l[il] : head_dim; }
    int kvh_at(int il) const { return il >= 0 && il < (int)kvh_l.size() && kvh_l[il] ? kvh_l[il] : n_head_kv; }
    int rot_at(int il) const { return il >= 0 && il < (int)rot_l.size() && rot_l[il] ? rot_l[il] : n_rot; }
    int kv_src(int il) const {
        if (kv_from <= 0 || il < kv_from || il >= n_layer) return -1;
        for (int j = kv_from - 1; j >= 0; --j) if (is_swa(j) == is_swa(il)) return j;
        return -1;
    }
    enum QkNorm { kNone, kFull, kPerHead } qk_norm = kNone;
    bool qkv_bias = false;            // biases on Q/K/V projections
    bool expert_renorm = false;       // renormalise the chosen experts' weights to sum to 1
    float expert_scale = 0.0f;        // multiply the chosen experts' weights by this (0 or 1 = leave as is)
    bool expert_softmax_first = true; // softmax over all experts, then pick; false: pick, then softmax over the picked
    bool expert_sigmoid = false;      // Flint: each expert scored by a sigmoid (no softmax), then the top ones picked
    int n_dense_lead = 0;             // Flint: the first layers have a dense feed-forward block instead of experts
    std::vector<bool> rope_layer;     // per layer: rotates positions (empty: all do). Flint: only sliding-window layers
    bool swiglu_oai = false;
    bool expert_bias = false;         // experts have biases (gpt-oss)          // gpt-oss experts: clamped SwiGLU, out = (clamp(up) + 1) * g * sigmoid(1.702 g), g = min(gate, 7)
    int n_swa = 0;                    // sliding-window attention: these layers see only the last n_swa tokens
    std::vector<bool> swa;            // per layer: uses the window
    bool is_swa(int il) const { return n_swa > 0 && il < (int)swa.size() && swa[il]; }
    // YaRN context extension, computed as Hugging Face does: per-dimension frequency factors (each rotation
    // frequency is divided by its factor) and the scale of cos/sin. Empty: no YaRN.
    std::vector<float> rope_ff;
    // Qwen3.5: positions in 3 parts (image/time, row, column), interleaved over the rotated dimensions in these
    // sizes (pairs of dimensions). Text has all three equal, which is plain RoPE; images differ (see add_image).
    bool mrope = false;
    int mrope_sections[4] = {0, 0, 0, 0};
    float rope_attn_factor = 1.0f;
    // DeepSeek V2/V3, Kimi K2, Moonlight (deepseek2): multi-head latent attention. Each token's keys and values are
    // kept as one small compressed vector (kv_lora numbers, normalised) plus a shared rotated key part (n_rot); the
    // cache holds just those, kv_lora + n_rot numbers per token per layer, and attention runs on them directly (each
    // head's query is turned into that space first). q_lora: queries are compressed too (0: one plain projection).
    bool mla = false;
    int q_lora = 0, kv_lora = 0, nope = 0, v_dim = 0;   // nope: the unrotated part of each head's key; v_dim: value size
    float kq_scale = 0.0f;            // attention scale (0: 1/sqrt(head_dim)); MLA: 1/sqrt(nope + n_rot), YaRN-scaled
    // Expert routing by groups (DeepSeek V3): experts come in n_group groups; only the topk_group best groups (by
    // the sum of their two best scores, or by their best score with softmax routing as in V2) may be picked from.
    int n_group = 0, topk_group = 0;
    bool group_sum2 = true;
    // Qwen3.8 Flash-Next (qwen4exp): hyper-connections. The residual stream is hc copies of the width (4 x 2560),
    // mixed into one input for each block and added back to every copy with its own weight. hc = 0: one stream.
    int hc = 0;
    // SenseNova-Loop (sensenova_loop): manifold-constrained hyper-connections (mHC) on layers [mhc_lo, mhc_hi): there
    // the residual stream is mhc copies of the width (2), made at mhc_lo from the one stream and averaged back into one
    // after mhc_hi - 1 (on every pass of a loop the range lies in). Before attention and before the MLP each layer reads
    // all the copies, normed together, through a small router [2 mhc + mhc^2 outputs]: the block's input is the
    // copies weighted by sigmoid(pre) (times mhc_pre_scale), and afterwards the copies are mixed by a matrix made
    // doubly stochastic by mhc_iters Sinkhorn steps (or left as they are: mhc_fixed) and each gets the block's output
    // times 2 sigmoid(post). mhc = 0: one stream.
    int mhc = 0, mhc_lo = 0, mhc_hi = 0, mhc_iters = 20;
    bool mhc_fixed = false;
    float mhc_pre_scale = 1.0f;
    bool sensenova = false;
    // The width of the hidden state the MTP draft block reads: the final-norm state (n_embd), or with
    // hyper-connections the hc copies before the last stream mixer (hc x n_embd).
    int hidden_width() const { return hc ? hc * n_embd : dsv4 ? d4_hc * n_embd : n_embd; }
    // Qwen3.5 / 3.6 / 3.8, dense and mixture of experts: the new engine runs them as Qwen4 with one stream and no mixers
    bool gptoss() const { return arch == "gpt-oss"; }
    bool qwen35() const { return arch == "qwen35" || arch == "qwen35moe" || arch == "qwen3next" || sensenova; }   // (SenseNova-Loop: with a loop and two streams; Qwen3-Next: the same, its DeltaNet heads in another order, v_grouped)
    bool plain_tf() const { return (arch == "llama" || arch == "qwen2" || arch == "qwen3") && n_expert == 0; }   // every layer attention and a dense part
    // Qwen3 MoE, OLMoE, Mixtral: the same attention, and routed experts without a shared one
    bool plain_moe() const { return (arch == "llama" || arch == "qwen3moe" || arch == "olmoe") && n_expert > 0; }
    bool deepseek() const { return arch == "deepseek2" && mla && n_expert > 0; }   // DeepSeek V2 / V3, Kimi K2, Moonlight, GLM-4.7-Flash
    bool one_stream() const { return qwen35() || plain_tf() || plain_moe() || deepseek(); }   // (the engine's step without stream mixers: q4x.h Model::plain)
    bool gemma3() const { return gemma && !gemma4 && n_expert == 0; }
    bool dense_reader() const { return (one_stream() && !is_moe()) || gemma3(); }   // (dense families whose prompts the engine reads at once)
    // ...and its per-layer embedding (PLE) on some layers: each token's hashed 2- and 3-grams look up rows of one
    // big table (ple_dim numbers per row, ngram.heads() rows per token), gated by the streams and smoothed by a
    // dilated causal convolution (ple_kernel taps, ngram_size apart).
    std::vector<bool> ple_layer;
    int ple_dim = 0, ple_kernel = 4;
    NgramHash ngram;
    bool any_ple() const { for (bool b : ple_layer) if (b) return true; return false; }
    int ple_state_len() const { return (ple_kernel - 1) * ngram.ngram; }   // inputs the convolution keeps
    // QSA (Qwen Sparse Attention, Flash-Next's attention layers): past qsa_budget tokens, each query attends only to
    // the blocks of qsa_ratio tokens an indexer ranks highest. Within the budget it is plain attention.
    int qsa_budget = 0;
    std::vector<int> qsa_ratio;       // per layer: tokens per indexed block (0: not a QSA layer)
    int qsa_heads = 0, qsa_dim = 0;   // the indexer's query heads and their size (one key head)
    int32_t ple_image_tok = -1;       // the token an image's words count as in the n-grams
    bool is_moe() const { return n_expert > 0; }
    // Hybrid (qwen35): Gated DeltaNet layers
    bool hybrid = false;
    std::vector<bool> recurrent;      // per layer: linear attention (true) or full attention (false)
    int ssm_conv = 0;                 // causal convolution width (4)
    int ssm_state = 0;                // head size of the linear attention (128)
    int ssm_k_heads = 0, ssm_v_heads = 0;
    bool v_grouped = false;
    bool dn_sigmoid_gate = false;   // Flash-Next: DeltaNet's output gate is sigmoid(z), not Qwen3.5's silu(z)
    int n_nextn = 0;                  // multi-token-prediction draft blocks in the file (after the n_layer layers)           // value heads grouped by key head (Qwen3-Next) instead of tiled (Qwen3.5)
    bool is_recurrent(int il) const { return hybrid && il < (int)recurrent.size() && recurrent[il]; }
    bool gated_attn = false;          // Qwen3.5: attention layers project [q | output gate] per head
    // Nemotron 3.5 (nemotron_h_moe): every block is one thing behind one norm: a Mamba-2 mixer (the running memory),
    // plain attention with no position encoding, or LatentMoE experts. block[il] says which.
    enum Block { kBoth = 0, kMamba, kAttn, kFfn };
    bool mamba = false;
    std::vector<int> block;           // per layer (empty: every layer is attention or DeltaNet, then feed-forward)
    int block_kind(int il) const { return il >= 0 && il < (int)block.size() ? block[il] : kBoth; }
    // Mamba-2: inner width, heads (m_inner / m_heads wide each), state size per inner channel, B/C groups
    int m_inner = 0, m_heads = 0, m_state = 0, m_groups = 0;
    // LatentMoE: the experts work at this width (0: the model's), between a down and an up projection; blocks have
    // their own number of experts, expert width and experts per token (n_expert / n_expert_used: the largest)
    int latent = 0;
    std::vector<int> n_expert_l, n_expert_used_l;
    bool expert_relu2 = false;        // experts are up, relu squared, down (no gate)
    int n_expert_at(int il) const { return il >= 0 && il < (int)n_expert_l.size() && n_expert_l[il] ? n_expert_l[il] : n_expert; }
    int n_used_at(int il) const { return il >= 0 && il < (int)n_expert_used_l.size() && n_expert_used_l[il] ? n_expert_used_l[il] : n_expert_used; }
    // The running memory of a recurrent layer, per conversation: the convolution's last inputs and the state
    int ssm_conv_dim() const {
        return mamba ? m_inner + 2 * m_groups * m_state
                     : ssm_k_heads * ssm_state * (1 + gdp_updates) + ssm_v_heads * gdp_updates * (gdp_vdim ? gdp_vdim : ssm_state);
    }
    int64_t ssm_mem_elems() const { return mamba ? (int64_t)m_state * m_inner : (int64_t)ssm_state * ssm_state * ssm_v_heads; }
    // DeepSeek V4 (deepseek4): hyper-connections (d4_hc streams, mixed by weights made from the streams, the mixing
    // matrix made doubly stochastic by d4_hc_iters Sinkhorn steps); attention with one key/value head that is both
    // (head_dim wide), a learned sink per head, partial interleaved RoPE on the last n_rot dims (undone on the output),
    // a grouped low-rank output projection (d4_og groups of d4_ol); each token sees the last d4_win tokens as they are
    // plus compressed entries of the past: per layer d4_ratio 0 (none), 4 (CSA: overlapping windows, the indexer
    // picks d4_itopk of them per token) or 128 (HCA: all of them). Compressed layers rotate with base d4_cbase and
    // YaRN (rope_scale, d4_yarn_*); the others plain with rope_base. Experts: sqrt(softplus) scores, the first
    // d4_hash layers routed by a token -> experts table, SwiGLU with clamped inputs (per layer).
    bool dsv4 = false;
    // Mistral's NemoChonk (nemochonk): the residual kept as nc_streams copies with fixed weights (each part reads a
    // weighted sum of them, normed, and writes its output to each with its own weight, each keeping a share of what it
    // had); GDP blocks (Gated DeltaNet with gdp_updates delta-rule steps a token, each its own key, value and strength;
    // values gdp_vdim wide, keys ssm_state) or sparse MQA blocks (one key/value head, no positions, at most nc_topk
    // earlier tokens, picked by an indexer of nc_ih heads nc_id wide); after them, per layer nc_ffn: '-' a dense
    // feed-forward part, 'E' latent experts (on a read of the streams taken at the block's start) with a shared expert,
    // 0 none. Every feed-forward part: relu(c tanh(x / c))^2, c = relu2_clamp.
    bool nemochonk = false;
    int nc_streams = 0, gdp_updates = 1, gdp_vdim = 0, nc_ih = 0, nc_id = 0, nc_topk = 0;
    std::vector<char> nc_ffn;
    float ln_eps = 1e-6f, relu2_clamp = 0.0f;
    std::vector<int> d4_ratio;
    int d4_hc = 0, d4_hc_iters = 20, d4_og = 0, d4_ol = 0, d4_win = 0, d4_ih = 0, d4_id = 0, d4_itopk = 0, d4_hash = 0;
    float d4_hc_eps = 1e-6f, d4_cbase = 160000.0f, d4_yarn_fast = 32.0f, d4_yarn_slow = 1.0f;
    int d4_yarn_orig = 0;
    std::vector<float> d4_clamp, d4_clamp_s;
    std::vector<float> d4_rope_ff;    // the compressed layers' YaRN, as per-dimension frequency factors (see rope_ff)
    int d4_ratio_at(int il) const { return il >= 0 && il < (int)d4_ratio.size() ? d4_ratio[il] : 0; }
};
using OlmoeHparams = Hparams;

} // namespace tierlm
