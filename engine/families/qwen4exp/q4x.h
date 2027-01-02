// qwen4exp family (Qwen4-35B-A3B, Qwen3.8 Flash-Next): the hand-tuned decode step (compartment 4, N1).
//
// Plain C++ here (no GPU headers): what a caller hands over (Model: the weights, caches and settings, as device
// addresses and GGUF type numbers) and what it gets (Engine). Two callers:
//   - src/model_engine.cpp (TIERLM_ENGINE=2): today's loader placed the weights and caches; Engine owns its working
//     memory, captures one graph per window width and copies logits back (standalone mode);
//   - the family (family.cpp, tlm::Family "qwen4exp"): the core places everything and captures; Engine only enqueues
//     on the core's stream into the core's scratch (family mode).
// Shapes the kernels take (checked at create): width a multiple of 256, DeltaNet heads 128 wide, attention heads 128
// or 256 wide, 1-8 stream copies, mixer rank a multiple of 32, convolution taps <= 8, n-gram history <= 32 rows.
#pragma once
#include <cstddef>
#include <cstdint>
#include <functional>
#include <random>
#include <string>
#include <utility>
#include <vector>

namespace tlm {
namespace q4x {

struct Mat {                        // one weight matrix (or expert stack) on the card
    const void * data = nullptr;
    int type = 0;                   // GGUF type number (engine/quant.h tlm::Type)
    int64_t ne0 = 0, ne1 = 0, ne2 = 1;
    size_t nb1 = 0, nb2 = 0;        // bytes a row, bytes an expert
    bool valid() const { return data != nullptr && ne0 > 0 && ne1 > 0; }
};

struct Mixer {                      // a stream mixer (hyper-connections read)
    const float * norm = nullptr;   // [HC E]
    Mat di;                         // down and inject in one tensor (rank + HC rows), or ...
    Mat down, inj;                  // ... apart
    Mat up;                         // [rank -> HC E]
    const float * hc_base = nullptr, * hc_scale = nullptr;   // DeepSeek V4's (down: its one matrix, norm: the block's own norm [E])
};

enum Kind : int { DELTANET = 0, ATTENTION = 1 };

// NemoChonk's layer (engine/families/nemochonk): what Layer below has no place for. Its GDP mixer uses Layer's wq / wk / wv,
// z, beta, alpha, ssm_out, conv_w ... ssm_state; its sparse MQA wq ... wo, idx_q, idx_k and the caches; its experts router,
// up, down, up_s, down_s, slot_of.
struct NcLayer {
    char ffn = 0;                   // after the mixer: '-' dense, 'E' latent experts, 0 nothing
    const float * ra = nullptr, * wa = nullptr, * ma = nullptr;      // the mixer's read, write [HC] and retention [HC][HC]
    const float * rf = nullptr, * wf = nullptr, * mf = nullptr;      // the feed-forward part's
    const float * rm = nullptr;                                      // the experts' own read (at the layer's start)
    const float * attn_norm = nullptr, * ffn_norm = nullptr, * exp_norm = nullptr, * routed_norm = nullptr;
    const float * iqn = nullptr, * iqn_b = nullptr, * ikn = nullptr, * ikn_b = nullptr;   // the indexer's LayerNorms
    const float * bias = nullptr;                                    // added to the experts' scores for the choice, or null
    Mat iw, up_d, down_d, lat_down, lat_up;
    // Nemotron 3.5 (Model::nm): a block's own number of experts and their width; its Mamba-2 mixer's (rows in Layer::qkvz, wo's place ssm_out)
    int ne = 0, ff = 0;
    const float * conv_b = nullptr, * ssm_d = nullptr;
    float in_scale = 1.0f, out_scale = 1.0f;                         // (NVFP4 files: a scale on each product)
};

// gpt-oss's layer (engine/families/gptoss): what Layer has no place for. Its norms are mix_attn.norm and mix_ffn.norm.
struct GpoLayer {
    bool swa = false;               // attends to the last Model::n_swa positions only
    int ring = 0;                   // rows of its ring (cell = position mod ring), 0: a row a position
    const float * bq = nullptr, * bk = nullptr, * bv = nullptr, * bo = nullptr, * sinks = nullptr, * router_b = nullptr;
    const float * gate_b = nullptr, * up_b = nullptr, * down_b = nullptr;   // on the card, [n_expert][rows], by expert id (split layers too)
};

// Gemma 4's layer (engine/families/gemma4): what Layer has no place for. mix_attn.norm and mix_ffn.norm are the norms before its attention and
// its dense part (gate_s, up_s, down_s; slot_of as for a plain dense model); the experts (26B) router, gate_up ... down with sc_down.
struct G4Layer {
    bool swa = false;
    int hd = 0, n_kv = 0, n_rot = 0, ring = 0;      // this layer's heads; rows of its context memory (cell = position mod ring)
    int kv_src = -1;                                // >= 0: reads that earlier layer's context memory (k_cache, v_cache are its) and writes none
    const float * attn_post = nullptr, * ffn_post = nullptr, * router_scale = nullptr, * pre2 = nullptr, * post1 = nullptr, * post2 = nullptr;
    const float * out_scale = nullptr, * ple_post = nullptr;
    Mat ple_gate, ple_out;                          // E2B / E4B's per-layer input
    Mat gate;                                       // Muse Glimmer: the attention output's gate [E -> n_head * hd]
};

// Latent attention (Model::mla; engine/families/deepseek, engine/kernels/mla.cuh): what Layer has no place for. Layer::wq is q's product (from the
// layer's input, or from wq_a's normed output), wo the last one; k_cache holds one row a token for every head.
struct MlaLayer {
    Mat wq_a, wkv_a;                                // [E -> q_lora] (none: q in one product), [E -> kv_lora + n_rot]
    Mat kb, vb;                                     // F16 or F32: [head][kv_lora rows][nope], [head][v_dim rows][kv_lora]
    const float * q_a_norm = nullptr, * kv_a_norm = nullptr;
};

// DeepSeek V4's layer (engine/families/deepseek4): what Layer has no place for. Layer::wq is q's second matrix, wo the output's.
struct D4Layer {
    int ratio = 0;                                  // tokens an entry packs: 0 none, 4 (picked by the indexer), 128 (all of them)
    int ring = 0, rr = 0;                           // rows of win and of keep (a token's row = its position mod rows)
    Mat q_a, kv, o_a, c_kv, c_gate, c_ape, i_q_b, i_proj, ic_kv, ic_gate, ic_ape;
    const float * q_a_norm = nullptr, * kv_norm = nullptr, * sinks = nullptr, * c_norm = nullptr, * ic_norm = nullptr;
    float * win = nullptr, * keep[4] = {};          // the last tokens' rows; the compressors' inputs (kv, gate, the indexer's kv, gate)
    uint8_t * ce = nullptr, * ie = nullptr;         // the entries, f16 (f32 with a 32-bit context memory)
    const int32_t * table = nullptr;                // the first layers: each token id's experts [vocab][n_expert_used]
    float clamp = 0.0f, clamp_s = 0.0f;             // the limit on the experts' and the shared expert's SwiGLU inputs (0: none)
};

// Inkling 2's layer (engine/families/inkling): what Layer has no place for. Layer::k_row, v_row; its norms and queries are all F32.
struct InkLayer {
    bool full = false;              // attends to every token before, with inputs of their own for q, k and v; else to the last Model::n_swa
    int ring = 0;                   // rows of a sliding layer's context memory (cell = position mod ring), 0: a row a position
    const float * norm[3] = {}, * ffn_norm = nullptr, * ares = nullptr, * fres = nullptr, * msgq[4] = {};   // q, k, v's norms; the queries over the depth ([3][E] or [E]); the loop's four
    const float * qclip = nullptr, * relclip = nullptr, * relb = nullptr, * kconv = nullptr, * vconv = nullptr, * aconv = nullptr, * fconv = nullptr;
    Mat gate, rel, sink, kcp, vcp, down[4], gain[4], forget[4];
    std::vector<void *> kc, vc;     // each pass's context memory
    std::vector<float *> st;        // and its convolutions' last inputs [kInkRing][k, v, attention out, experts out]
};

// SenseNova-Loop's layer (engine/families/sensenova): its two stream routers ([rows][2 E], [rows]; null: a layer on one stream), and where the one stream
// becomes two (enter) and the two one again (leave)
struct SnLayer {
    const float * aw = nullptr, * ab = nullptr, * fw = nullptr, * fb = nullptr;
    bool enter = false, leave = false;
};

struct Layer {
    int kind = DELTANET;
    SnLayer sn;
    InkLayer ink;
    MlaLayer mla;
    D4Layer d4;
    const float * router_bias = nullptr;            // Model::router_sigmoid: added to the chances when choosing [n_expert]
    G4Layer g4;
    NcLayer nc;
    GpoLayer gpo;
    Mixer mix_attn, mix_ffn;
    // Gated DeltaNet
    Mat qkvz, qkv, z, ba, beta, alpha, ssm_out;
    const float * conv_w = nullptr, * dt = nullptr, * a = nullptr, * ssm_norm = nullptr;
    float * conv_state = nullptr;   // [conv_dim][kc - 1], oldest first
    float * ssm_state = nullptr;    // [Hv][S][S], transposed per head
    int64_t conv_next = 0, ssm_next = 0, ple_next = 0;   // several conversations (Model::n_seq): floats from one's state to the next one's
    // gated attention (+ QSA indexer)
    Mat wq, wk, wv, wo;
    const float * q_norm = nullptr, * k_norm = nullptr;
    const float * bq = nullptr, * bk = nullptr, * bv = nullptr;   // biases on q, k and v (Qwen2)
    void * k_cache = nullptr, * v_cache = nullptr;   // rows of Model::kv_type, one a position
    size_t k_row = 0, v_row = 0;                     // bytes a position
    bool kv_host = false;                            // (set by the engine) they lie in page-locked RAM
    Mat idx_q, idx_k;
    const float * idx_q_norm = nullptr, * idx_k_norm = nullptr;
    void * kc = nullptr;            // indexer keys, f16 [ctx][qsa_dim]
    int qsa_ratio = 0, qsa_slot = -1;
    // experts
    Mat router, gate_up, gate, up, down;
    const float * sc_gu = nullptr, * sc_gate = nullptr, * sc_up = nullptr, * sc_down = nullptr;   // NVFP4 per-expert scales
    Mat gate_s, up_s, down_s, gate_inp_s;
    // Experts split between VRAM and RAM (standalone mode): router, gate_up / gate / up / down above are then the VRAM
    // slot arrays (expert slot s at data + s nb2), slot_of [n_expert] (host) each expert's slot or -1: in RAM, answered
    // by the caller's CPU worker through ram_mailbox(layer) (engine/kernels/mailbox.cuh). The per-expert scales above are
    // then host arrays by expert id [n_expert], read at create only: the engine keeps its own copy on the card in slot
    // order and set_slot_of moves it along with the experts.
    const int32_t * slot_of = nullptr;
    // a dense model's feed-forward part in RAM or on the drive (slot_of set, gate_s / up_s / down_s empty): where it lies in host memory, in the
    // file's layout, for prompts (q4x_prefill_dense.inc). ram_pinned: page-locked, so the card can copy from there itself
    Mat ram_gate, ram_up, ram_down;
    bool ram_pinned = false;
    // n-gram embedding (PLE)
    Mat ple_key, ple_value;
    const float * ple_norm_key = nullptr, * ple_norm_query = nullptr, * ple_norm_conv = nullptr;
    const float * ple_conv = nullptr;                // F32 taps, or ...
    const void * ple_conv_raw = nullptr;             // ... F16 / BF16 (made F32 at create)
    int ple_conv_type = 0;
    float * ple_state = nullptr;    // [SL][HC E]
};

struct MtpBlock {                   // Qwen4's MTP draft block (multi-token prediction): blk.<n_layer>
    bool on = false;
    Layer layer;                    // a full-attention layer with its own KV cache (no indexer: dense attention)
    Mat eh_proj;                    // [2E -> E]: [rms(embedding) enorm ; rms(copy k) hnorm] for each copy k
    const float * enorm = nullptr;  // [E]
    const float * hnorm = nullptr;  // [HC E]
    Mixer head;                     // its own last mixer (no inject)
    Mat embd;                       // the token embedding on the card, for chained guesses (mtp_chain); unset: no chain
    int draft_vocab = 0;            // > 0: chained guesses read a shortlist of the head's rows (capacity), see short_add
    // NemoChonk's block (Model::nc): one stream, layer.nc its norms, indexer and latent experts, then this norm and the head
    const float * head_norm = nullptr;
    Mat own_head;                   // its own output head; unset: the model's
    bool draft_vocab_check = false; // (tests) also the full head's pick, counted against the shortlist's
    float embd_scale = 1.0f;
};

// A DFlash 2 drafter (src/dflash.h): fc over the target's tapped layers into a ring of keys and values a layer, then a
// block (the token chosen, then mask tokens) through its layers with their per-token convolutions, the target's head
// over the mask places (top sel_k candidates each), and the candidate selector's walk, all on the card.
struct DflVec {                     // a small vector in the file's type (F32 / F16 / BF16; F32 copies made at create)
    const void * data = nullptr;
    int type = 0;
    int64_t n = 0;
};
struct DflLayer {
    DflVec in_norm, post_norm, q_norm, k_norm;
    DflVec aconv_base, mconv_base;  // [2][taps][E] (side, tap, channel)
    Mat wq, wk, wv, wo, gate, up, down;
    Mat aconv_proj, mconv_proj;     // [E -> 2 taps G]: rows (side, tap, group)
};
struct Drafter {
    bool on = false;
    int n_taps = 0, n_head = 0, n_kv = 0, head_dim = 0, ffn = 0, block = 0, window = 0;
    int conv_taps = 0, conv_group = 0, sel_rank = 0, sel_k = 0, mask_id = -1;
    float eps = 1e-6f, rope_theta = 1e7f;
    Mat fc, sel_proj;               // [taps E -> E], [E -> rank]
    Mat embd;                       // the target's token embedding on the card (the block's rows); unset: rows from the host
    Mat embd_ram;                       // (embd unset) the same table in page-locked RAM, as the card reads it: a guess queued behind a check takes its rows there
    DflVec hidden_norm, norm;
    std::vector<DflLayer> layers;
    const uint16_t * pred = nullptr, * succ = nullptr;   // the selector's codebooks, BF16 [vocab][rank] in host memory
    int draft_vocab = 0;            // > 0: the head reads the shortlist (short_add) instead of every row
};

struct Model {
    int n_layer = 0, n_embd = 0, hc = 0, hc_rank = 0;
    float rms_eps = 1e-6f;
    bool hc_prescaled = false;      // the mixers' norm weights hold the 1/HC already
    int ssm_state = 0, ssm_k_heads = 0, ssm_v_heads = 0, ssm_conv = 0;
    bool dn_sigmoid_gate = true;
    bool v_grouped = false;         // Qwen3-Next: value heads grouped by key head (else tiled), and ba per key head: [R betas | R alphas] each
    int n_head = 0, n_head_kv = 0, head_dim = 0, n_rot = 0;
    float rope_base = 10000.0f, rope_scale = 1.0f, rope_attn_factor = 1.0f, kq_scale = 0.0f;
    int qsa_heads = 0, qsa_dim = 0, qsa_budget = 0, n_qsa = 0;
    int n_expert = 0, n_expert_used = 0, n_ff_exp = 0, n_ff_shexp = 0;
    bool expert_renorm = true;
    float expert_scale = 1.0f;
    int n_vocab = 0;
    int ple_dim = 0, ple_heads = 0, ple_kernel = 0, ple_dil = 0;
    int ctx = 0;                    // positions the caches hold
    int n_seq = 1, seq_ctx = 0;     // conversations, and the rows of the caches each has: conversation s's position p is row s seq_ctx + p
                                    // (a multiple of the QSA block). Checks, MTP and DFlash work on conversation 0 only
    int rope_sec[4] = {0, 0, 0, 0}; // the 3-part positions' sections (interleaved: attn.cuh r3); 0: one part
    int kv_type = 0;                // the caches' type, kcommon.cuh's CtxType: 0 f16, 1 q8_0, 2 f32, 3 q5_0, 4 q4_0
    std::vector<Layer> layers;
    Mixer out;                      // the last mixer (no inject)
    Mat head;
    MtpBlock mtp;
    Drafter dfl;                    // (n_layer 0 with dfl.on: the drafter alone, for tests)
    // NemoChonk (nc): hc streams of fixed weights, GDP heads gdp_vdim wide with gdp_updates steps a token, qsa_heads x qsa_dim
    // the indexer and qsa_budget the positions it keeps, experts in a latent width, relu(c tanh(x / c))^2
    bool nc = false;
    int gdp_updates = 1, gdp_vdim = 0, latent = 0;
    float ln_eps = 1e-6f, relu2_clamp = 0.0f;
    const float * nc_head_read = nullptr, * nc_out_norm = nullptr;
    // Qwen3.5 / 3.6 / 3.8 (plain): one stream (hc 1) without mixers. A layer's mix_attn.norm and mix_ffn.norm are its two RMS norms [E],
    // out.norm the last one, and the hidden state is what comes after it. n_expert 0: dense, gate_s / up_s / down_s the feed-forward
    // part and n_ff_shexp its width; a layer with slot_of set (one entry, -1) has that part in RAM: the CPU worker answers it as expert
    // 0, the only pick, through ram_mailbox(layer). The MTP block: the same kind of layer, then MtpBlock::head_norm.
    bool plain = false;
    // Llama, Mistral, Qwen2, Qwen3 (plain, every layer attention): wq's rows without output gates (nh hd of them, not twice that), q_norm and k_norm
    // null where the model has none; rope_pairs: Llama's rotation of numbers next to each other; rope_ff_dev: each pair's frequency divisor, on the card
    bool rope_pairs = false;
    bool norm_whole = false;        // OLMoE: q_norm [nh hd] and k_norm [nkv hd], over all of a token's heads together
    const float * rope_ff_dev = nullptr;
    // SenseNova-Loop (sn, with plain; engine/families/sensenova): a layer a visit (the same weights, memories of its own); Layer::sn's on 2 streams.
    // sn_iters times the mixing matrix is normalised (sn_fixed: the streams are never mixed), sn_pre on the block's input
    bool sn = false, sn_fixed = false;
    int sn_iters = 0;
    float sn_pre = 1.0f;
    // gpt-oss (gpo, with plain): attention with biases, sinks and sliding windows, YaRN, experts with biases (engine/families/gptoss)
    bool gpo = false;
    int n_swa = 0;
    std::vector<float> rope_ff;     // per-pair divisors of the rotation frequency
    float swiglu_alpha = 1.702f, swiglu_limit = 7.0f;
    // DeepSeek V2 / V3 and their kin (mla, with plain): latent attention, head_dim = kv_lora + n_rot and n_head_kv 1; the first layers dense (no router;
    // gate_s / up_s / down_s of n_ff_lead), the rest experts beside a shared expert without a gate. rope_ff as for gpt-oss
    bool mla = false;
    int q_lora = 0, kv_lora = 0, nope = 0, v_dim = 0, n_ff_lead = 0;
    bool router_sigmoid = false;    // V3: each expert's chance on its own (sigmoid), chosen by chance + router_bias
    // DeepSeek V4 (d4; engine/families/deepseek4): hc = 4 streams, one key/value head, n_swa the window, qsa_heads x qsa_dim the indexer and qsa_budget
    // the entries it keeps, rope_base the window-only layers' and rope_base_swa (with rope_ff) the compressed layers', q_lora; no `plain`
    bool d4 = false;
    // Nemotron 3.5 (nm; engine/families/nemotron): one stream; a layer is one block: DELTANET a Mamba-2 mixer (ssm_state its heads' width, ssm_v_heads their number, nm_state
    // the numbers a channel keeps, nm_groups), ATTENTION without positions, or NcLayer::ffn 'E' latent experts. nc_out_norm the last norm
    bool nm = false;
    int nm_state = 0, nm_groups = 0;
    // Inkling 2 (ink; engine/families/inkling): one stream in blocks of ink_block layers, read over the depth; layers ink_lo .. ink_hi - 1 run ink_passes times
    bool ink = false;
    int ink_lo = 0, ink_hi = 0, ink_passes = 1, ink_block = 1, ink_conv = 0, ink_rd = 0, ink_ext = 0;
    float ink_qk = 0.0f, ink_rclip = 0.0f, ink_floor = 1.0f, ink_alpha = 0.0f, situ_b = 0.0f, situ_lb = 0.0f;
    const float * ink_tok_norm = nullptr, * ink_out_q = nullptr;
    int d4_og = 0, d4_ol = 0, d4_hc_iters = 20;     // the output's groups, and what each comes down to
    float d4_hc_eps = 1e-6f;
    // Gemma 4 (g4, with plain; engine/families/gemma4). n_head_kv and head_dim: the widest layer's. E2B / E4B: g4_ple the per-layer inputs'
    // width, ple_heads ple_dim (= g4_ple n_layer) floats a token come with each step (the table stays with the caller)
    bool g4 = false;
    int g4_ple = 0;
    bool g4_v_raw = false;          // Gemma 3: the values aren't normed (and kq_scale isn't 1)
    // Muse Glimmer 1.5 (with g4 and g4_v_raw): SwiGLU, G4Layer::gate, positions in neighbouring pairs and only where n_rot > 0, post_eps in the norms after a part,
    // logits = cap tanh(logit_scale * logits / cap). The embedding's rows come normed from the host.
    bool muse = false;
    float post_eps = 0.0f, logit_scale = 1.0f;
    Mat g4_ple_proj;
    const float * g4_ple_norm = nullptr, * g4_rope_freqs = nullptr;
    float rope_base_swa = 10000.0f, final_softcap = 0.0f;
    Mat tok_embd;                   // on the card: rows read by the step from token ids (family mode); else rows from the host
    float embd_scale = 1.0f;
};

struct Options {
    int device = 0;
    bool graphs = true;             // standalone: one captured graph per width (TIERLM_ENGINE_GRAPH=0: off)
    bool pdl = true;                // sm_90+: programmatic dependent launch (TIERLM_ENGINE_PDL=0: off)
    bool trace = false;             // standalone: print check L lines for every step (no graphs then)
    bool graph_hash = false;        // print check G lines (TIERLM_GRAPH_HASH=1)
    // drafter inputs every step writes (standalone: copied back with the logits; family mode: not yet):
    bool want_hidden = false;       // the stream's copies before the last mixer [n][HC E] (what an MTP block reads)
    bool want_picks = false;        // standalone: every step's expert picks copied back (last_picks)
    bool picks_rtx50 = false;       // want_picks only for the page's expert map: dropped unless this is Qwen4 on an RTX 50
    std::vector<int> tap_layers;    // DFlash taps: the attention mixer's output h of these layers, [n][taps E] in this order
    // family mode (scratch set): enqueue on this stream, into this working memory, inputs and outputs at these
    // device addresses. Sizes: scratch_bytes(model).
    void * stream = nullptr;
    void * scratch = nullptr;
    const int32_t * dev_n_tok = nullptr;   // StepArgs fields (device)
    const int64_t * dev_pos0 = nullptr;
    const int32_t * dev_undo = nullptr;
    const int32_t * dev_n_keep = nullptr;  // KeepReport::n_keep (device), for the device-side commit; may be null
    const int32_t * dev_tokens = nullptr;  // [max rows] token ids
    float * dev_logits = nullptr;          // [vocab_stride][rows]
    int vocab_stride = 0;
    const float * dev_ple_rows = nullptr;  // [rows][ple_heads ple_dim]: n-gram rows, staged by the family before a step
    // standalone, split layers (Layer::slot_of): the CPU worker that answers their mailboxes, armed around each step's
    // work (ram_begin before it is queued, ram_end after the stream is synchronised; false: the step can't be trusted)
    void (*ram_begin)(void * user) = nullptr;
    bool (*ram_end)(void * user, bool abort) = nullptr;
    void * ram_user = nullptr;
    // where layer's expert e lies in host memory now, in the file's layout: part [gate_up, gate, up, down], null for those the layer hasn't.
    // A prompt's experts are copied from there. Null: prompts with experts in RAM are refused
    bool (*ram_expert)(void * user, int layer, int e, const uint8_t ** part) = nullptr;
    void * ram_expert_user = nullptr;
    // works out np (expert, token) pairs of a layer on the processor, for experts ram_expert finds or ram_here says are in RAM: x [n_tok][E], out [np][E], unweighted. Called from
    // a helper thread of the engine's while a prompt is read, one call at a time. Null: every picked expert in RAM is copied to the card
    bool (*ram_pairs)(void * user, int layer, int n_tok, const float * x, int np, const int32_t * expert, const int32_t * tok, float * out) = nullptr;
    // experts that move in host memory or lie on a drive (a RAM pool), instead of ram_expert: copies n experts of a layer to dst (page aligned,
    // ram_fetch_bytes an expert), part[i][k] as above, inside dst. Called from the engine's own thread while a prompt is read
    bool (*ram_fetch)(void * user, int layer, const int * experts, int n, uint8_t * dst, const uint8_t * (*part)[4]) = nullptr;
    size_t ram_fetch_bytes = 0;
    bool (*ram_here)(void * user, int layer, int e) = nullptr;   // is it in RAM now (else on the drive)? Null: not known
    void (*ram_used)(void * user, int layer, const int * experts, int n) = nullptr;   // a RAM pool: these are read by ram_pairs, not fetched. Before the layer's first ram_fetch
    // (TIERLM_PIN_PARTS, TIERLM_Q4X_PREFILL_STAGE) does expert e of a layer lie in page-locked RAM, where ram_expert or ram_at finds it? Such a one is copied
    // to the card from where it lies; another goes through the engine's page-locked buffers, filled by its helper threads. Null: not known (all as ram_expert / ram_fetch do)
    bool (*ram_locked)(void * user, int layer, int e) = nullptr;
    // a RAM pool: where expert e lies in the pool now (part as ram_expert's), false when it isn't in RAM. After ram_used has named it, it stays there until the
    // prompt's piece has passed its layer. Called from the helper thread that calls ram_fetch. Null: every expert of a pool is taken with ram_fetch
    bool (*ram_at)(void * user, int layer, int e, const uint8_t ** part) = nullptr;
    // a dense model's feed-forward parts on a drive: the whole of layer's is asked for at once, before a prompt copies it. May be null
    void (*ram_dense_ahead)(void * user, int layer) = nullptr;
    void * ram_dense_user = nullptr;
    // Where the prompt reader's memory comes from, when the caller lends it (experts in RAM): an address range of so many bytes, with memory behind it only
    // while the caller says so (before every prefill, until its next call after one). Null: the engine's own, kept for good
    void * (*prompt_range)(void * user, size_t bytes) = nullptr;
    void * prompt_range_user = nullptr;
    int prefill_most = 0;           // tokens a prompt is read at once (0: 2,048; Qwen4's family: up to 8,192, the rest 4,096); TIERLM_Q4X_PREFILL_MAX wins
    bool prompts = false;           // make the prompt reader's memory with the engine, before anything else fills the card (experts in RAM)
    double ram_wait_ms = 2000.0;    // how long a step waits for a split layer's answer before it gives up
};

// Where a family's per-layer trace points land (family.h TracePoint order: see trace_names)
struct TraceDst {
    float * base = nullptr;         // device
    const size_t * offsets = nullptr;   // bytes, one a point
};

// A check accepted on the card (line m/k's engine/kernels/sampler.cuh): the reply's sampling settings (src/sampler.h's
// rules, to the bit) and what decides which guesses stay. All of it is read by the check's graph from device memory, so
// it may change from one check to the next at no cost.
constexpr int kCheckRecent = 1024;          // most recent tokens the penalties read
constexpr int kCheckBanned = 64;
constexpr int kCheckTopK = 1024;            // (top_k 0: this many)
using DraftList = std::vector<std::pair<int32_t, float>>;   // a guess's candidates and probabilities, or a row's
struct CheckRules {
    float temperature = 0.0f, top_p = 1.0f, min_p = 0.0f;   // temperature 0: greedy (the model's best token)
    float repeat_penalty = 1.0f, presence_penalty = 0.0f, frequency_penalty = 0.0f;
    int top_k = 0, repeat_last_n = 0;
    bool ratio = false;                     // speculative sampling (needs q) instead of matching the model's pick
    std::vector<int32_t> recent;            // the penalties' tokens before the anchor, newest first, skipped ones left out
    std::vector<int32_t> flags;             // [n] the anchor, then the guesses: 1 never in the recent list, 2 ends a reply
                                            // (a guess that ends the reply is produced, not kept); empty: none
    std::vector<int32_t> banned;            // never picked
    const std::vector<DraftList> * q = nullptr;     // ratio: a list per guess
    std::mt19937 * rng = nullptr;           // sampled: moved on by exactly the outputs the host's sampler would take
};
// Why a check with these rules can't be accepted on the card (null: it can)
inline const char * check_refuse(const CheckRules & r) {
    if (r.temperature > 0.0f && r.top_k > kCheckTopK) return "top_k above 1024";
    if (r.recent.size() > (size_t) kCheckRecent) return "more than 1024 recent tokens";
    if (r.banned.size() > (size_t) kCheckBanned) return "more than 64 banned tokens";
    if ((r.temperature > 0.0f || r.ratio) && !r.rng) return "no generator";
    if (r.ratio && !(r.temperature > 0.0f)) return "a ratio accept at temperature 0";
    if (r.ratio && r.q) for (const DraftList & l : *r.q) if (l.size() > (size_t) kCheckTopK) return "more than 1024 candidates for a guess";
    return nullptr;
}
struct CheckReport {
    int n_keep = 0;                         // guesses kept (the cache keeps the anchor and these)
    int n_out = 0;                          // tokens produced (the kept guesses, then the model's own, unless a stop)
    bool stop = false;                      // the last one is a guess that ends the reply
    int32_t tokens[16] = {};
};

// How a prompt of `rest` tokens is read in pieces of at most `max` (prefill_max()): every piece 17 tokens or more
inline int prefill_piece(int rest, int max) { return rest <= max ? rest : rest - max <= 16 ? rest / 2 : max; }

// Where the card can read this host memory itself (pinned and mapped), or null. For tables that stay in RAM.
const void * card_reads(const void * host);

class Engine {
public:
    static Engine * create(const Model & m, const Options & o, std::string & err);
    static size_t scratch_bytes(const Model & m);
    virtual ~Engine() = default;

    // ---- standalone mode ----
    // n tokens (1..16) at positions pos0.. : embedding rows [n][E] as floats (or null: token ids read on the card from
    // Model::tok_embd), n-gram rows [n][ple_heads ple_dim] (or null without PLE). undo: a check: the conversation state
    // stays as it was until accept(n_keep). logits: [n][n_vocab]; idx: [n][n_qsa qsa_dim] raw indexer keys (or null).
    // hidden / taps: Options::want_hidden / tap_layers outputs ([n][HC E], [n][taps E]), or null
    virtual int step(int n, int pos0, const float * embd, const int32_t * tokens, const float * ple, bool undo, float * logits, float * idx,
                     float * hidden = nullptr, float * taps = nullptr) = 0;
    // before a step, check or MTP call: its tokens' rotary positions, [n][3] (start, row, column; text: 3 equal), and those of the
    // first cell of the QSA block each token is in the last place of, [n][3]. Null: the cells (no picture in the conversation: a
    // picture of r x c words takes r c cells and moves the text after it on by max(r, c)). A token id below 0 in step(): a
    // picture's word, its row in embd.
    virtual void set_rope(const int * r3, const int * b3, int n) = 0;
    // before a step() without undo: its tokens' conversations and positions (Model::n_seq > 1), a conversation's tokens together and in
    // order. step()'s pos0 is then ignored; set_rope, if the positions aren't the rotary ones, as always. For that one step.
    virtual void set_shared(const int * seq, const int * pos, int n) = 0;
    // before a prefill(): which conversation reads it (0 unless set). For that one call.
    virtual void set_prefill_seq(int s) = 0;
    virtual int accept(int n_keep) = 0;          // after an undo step: keep its first n_keep tokens' state
    // The MTP block over n tokens at positions pos0..: embedding rows [n][E] (host floats), the stream copies it reads
    // [n][HC E]; out: its own copies [n][HC E] (for the next guess) or null, the last token's best guess and its
    // probability (picked on the card), and the last token's logits [n_vocab] or null (sampled drafting).
    virtual int mtp_step(int n, int pos0, const float * embd, const float * h_in, float * h_out, int32_t * tok, float * prob,
                         float * logits) = 0;
    // k guesses in one graph (MtpBlock::embd set): from the token at pos0 (its embedding row, host floats) and the copies
    // it reads, each guess's best token feeds the next on the card (its row read there, the block's own copies as input).
    // out: toks[k], probs[k]. No host round trip between the guesses.
    virtual int mtp_chain(int k, int pos0, const float * embd, const float * h_in, int32_t * toks, float * probs) = 0;
    // The draft vocabulary (MtpBlock::draft_vocab): tokens whose head rows the chained guesses read (ids already in are
    // skipped; past the capacity, the rest are left out). Its probabilities are over the shortlist alone.
    virtual int short_add(const int32_t * ids, int n) = 0;
    // (draft_vocab_check) guesses so far whose full-vocabulary best token was in the shortlist, and of those how many the
    // shortlist picked the same; guesses whose best token was outside it
    virtual void short_stats(long & in, long & same, long & out) const = 0;
    virtual const std::string & error() const = 0;
    // ---- a prompt read at once (TIERLM_Q4X_PREFILL) ----
    // n tokens (17..prefill_max()) at positions pos0..: embedding rows [n][E] (host floats), n-gram rows [n][ple_heads
    // ple_dim]; out: the last n_logits (<= 16, within the last 16-token chunk) tokens' logits, idx [n][n_qsa qsa_dim],
    // hidden [n][HC E] (the copies before the last mixer), taps [n][taps E] (each may be null). The conversation state
    // advances by all n (no undo). 2: this prompt isn't for this path (error() says why; nothing changed).
    virtual int prefill(int n, int pos0, const float * embd, const float * ple, int n_logits, float * logits, float * idx, float * hidden,
                        float * taps) = 0;
    // The same for several conversations in one pass (Model::n_seq > 1): segs, one a conversation, their tokens one after another in embd (or
    // prefill_ids) and ple, 17 or more in all, 16 conversations at most. logits: each segment's last token's, [nseg][n_vocab].
    struct PrefillSeg { int seq, n, pos0; };
    virtual int prefill_shared(const PrefillSeg * segs, int nseg, const float * embd, const float * ple, float * logits, float * idx) = 0;
    virtual std::string prefill_shared_refuse(const PrefillSeg * segs, int nseg) const = 0;
    virtual const int32_t * prefill_later_picks() const { return nullptr; }   // Inkling 2: the loop's later passes [(passes - 1) x loop layers][n][topk], or null
    virtual const int32_t * prefill_picks() const { return nullptr; }   // the last piece's expert picks [layer][n][topk] (NemoChonk; Qwen4 with experts in RAM), or null
    virtual int ram_lent() const { return 0; }     // feed-forward parts of RAM or the drive replies run on the card, from the prompt reader's memory
    virtual double prefill_sent() const { return 0; }   // bytes of weights the last piece had copied to the card from RAM or the drive
    virtual int prefill_max() const = 0;
    // With lent memory (Options::prompt_range) and pieces past 2,048 tokens: the piece sizes the range can be used for, smallest first, and the bytes
    // each needs from its start on (at most `most`; returns how many, 0: only the whole range). prefill_use: read in pieces of n from now on, between prefills
    virtual int prefill_steps(int * n, size_t * bytes, int most) const { (void) n; (void) bytes; (void) most; return 0; }
    virtual bool prefill_use(int n) { (void) n; return false; }
    // Work of the caller's that fits while the card is busy (both may be unset). while_guessing: called once dfl_guess's graph is on its way,
    // before the wait for it. late_ple: check() with pl null launches first and then has this fill the n-gram rows ([n][ple_heads ple_dim],
    // pinned host memory); the card reaches the layer that reads them later, and waits there if they aren't in yet. false: they can't
    // be read. takes_late_ple(): whether this engine's checks can.
    std::function<void()> while_guessing;
    std::function<bool(float *)> late_ple;
    // the next steps are guesses by the model itself: split layers pick among their experts in VRAM only (nothing asked of RAM or the drive)
    bool hot_only = false;
    virtual bool takes_late_ple() const { return false; }
    // set by the caller right before a check() whose kept rows it will give to dfl_take_taps next, from the card (out_taps null): the engine may then write
    // them and start the next guess right behind the check (TIERLM_Q4X_DFL_BESIDE=1). check() clears it.
    bool taps_stay = false;
    const int32_t * prefill_ids = nullptr;      // prefill() with embd null: the tokens, whose rows it reads on the card (Model::tok_embd)
    virtual std::string prefill_refuse(int n, int pos0, int n_logits) const = 0;   // why prefill() wouldn't take it ("" : it would)
    // ---- experts in RAM (Layer::slot_of) ----
    // A split layer's mailbox (host address, tlm/mailbox.h, sized by mailbox.cuh's mbx_size for per-pick answers), for
    // the caller's CPU worker (engine/cpu add_experts(..., per_pick = true)); null for other layers.
    virtual void * ram_mailbox(int layer) = 0;
    // The experts each layer picked in the last step or check: [n_layer][16][n_expert_used] (host memory, good until the
    // next one), or null: not kept (Options::want_picks)
    virtual const int32_t * last_picks() const = 0;
    // New homes for a split layer's experts (between steps, after their bytes moved): slot_of [n_expert]
    virtual int set_slot_of(int layer, const int32_t * slot_of) = 0;
    // ---- the DFlash drafter (Model::dfl) ----
    // n tokens' taps [n][taps E] (host floats) at positions pos0.. into the context ring. Rows are kept on the host and
    // written by the next guess's graph (up to 16 a graph; more run at once in graphs of 16), so a check's kept tokens
    // cost no launch of their own.
    virtual int dfl_context(const float * taps, int n, int pos0) = 0;
    // The first n rows of the last step's own taps (on the card) at positions pos0.. into the context ring, as
    // dfl_context with the same rows would, without their trip to the host and back: copied on the card now, written
    // by the next guess's graph. Must come before the next step (which writes its own taps there).
    virtual int dfl_take_taps(int n, int pos0) = 0;
    virtual int dfl_forget(int from) = 0;        // ring rows at positions >= from are no longer seen
    // A guess: the block from anchor at position pos (block - 1 guesses). uniforms: one a guess (sampled walk at
    // temperature 1) or null (greedy). out: toks / sure [block - 1]; cand / q [block - 1][sel_k] the candidates and
    // their probabilities (either may be null). rows: the anchor's and the mask token's embedding rows [2][E] (host
    // floats), needed when Drafter::embd is unset.
    virtual int dfl_guess(int32_t anchor, int pos, const float * uniforms, int32_t * toks, float * sure, int32_t * cand, float * q,
                          const float * rows = nullptr) = 0;
    // The same guess started now, without waiting for it: the card makes it while the host still hands out the last check's words. A
    // dfl_guess with the same anchor, place and uniforms then only waits and reads it; any other call drops it. 1: not started (no error).
    virtual int dfl_guess_ahead(int32_t, int, const float *, const float * = nullptr) { return 1; }   // (the last: rows, as dfl_guess)
    // (tests) the block from these embedding rows [block][E] instead of token ids (pending context rows written first):
    // its final hidden state [block][E], and every layer's ring keys [layers][window][kv head_dim] (as floats)
    virtual int dfl_debug(const float * emb, int pos, float * hidden, float * ring_k) = 0;
    // (tests) the last guess's candidate logits [block - 1][sel_k] and selector projections [block - 1][sel_rank]
    virtual int dfl_last(float * unary, float * proj) = 0;
    // A check on the card: tokens[0] the anchor, tokens[1..n-1] the guesses, at positions pos0..; the window, the accept
    // step and the state's advance by the kept tokens in one graph a width; only the report (and hidden / taps for the
    // rows, Options) comes back, no logits. false-ish return (1): see error(); the conversation state is then unchanged
    // only if the failure came before the graph ran.
    virtual int check(int n, int pos0, const int32_t * tokens, const float * embd, const float * ple, const CheckRules & r,
                      CheckReport & rep, float * idx, float * hidden, float * taps) = 0;
    // mtp_step for one token whose guess is to be drawn: the probabilities r's sampler picks with over the draft block's
    // logits (src/sampler.h's distribution(), to the bit; r.recent: every recent token, newest first), worked out on
    // the card, so no logits row comes back.
    virtual int mtp_dist(int pos0, const float * e, const float * h, float * h_out, const CheckRules & r, DraftList & dist) = 0;

    // k guesses in one graph, each drawn on the card from the probabilities r's sampler picks with (as mtp_dist's), the next one
    // reading it there. No penalties (their list would change from guess to guess): 1 with them. raw: the generator's next 2k
    // outputs; guess i takes 2i and 2i + 1, as draw_weighted would. out: toks[k], a list a guess, the last guess's copies h_out.
    virtual int mtp_chain_dist(int k, int pos0, const float * e, const float * h, float * h_out, const CheckRules & r, const uint32_t * raw,
                               int32_t * toks, std::vector<DraftList> & dist) = 0;

    // ---- family mode ----
    virtual int record(int width, const TraceDst * trace) = 0;    // one window on Options::stream
    virtual int record_commit() = 0;                              // advance state by *dev_n_keep tokens
    virtual void reset() = 0;                                     // zero the conversation state it owns (none: caches)

    // ---- checks ----
    // trace points every step writes when traced (family.h): attn_out-L, ffn_out-L for each layer, then final
    virtual void trace_names(std::vector<std::string> & names, std::vector<int> & layers, std::vector<int> & widths) const = 0;
    // check G: (kind, width, nodes, hash) of every graph recorded so far, in recording order
    struct GraphLine { std::string kind; int width; int nodes; uint64_t hash; };
    virtual std::vector<GraphLine> graph_lines() const = 0;

    // ---- standalone: the conversation state's commit after a check or accept() runs on a side stream, ordered before
    // the engine's next step on the card; settle() waits for it on the host (call before anything else reads or writes
    // the DeltaNet / n-gram state: another graph, a save, a reset) ----
    virtual int settle() = 0;
};

// "graph: decode tokens 1 nodes 312 hash 0123456789abcdef" (CHECK_LINES.md, G)
std::string graph_line_text(const Engine::GraphLine & g);

} // namespace q4x
} // namespace tlm
