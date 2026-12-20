    // src/model/layer.inc (inside class Model, S1): struct Layer: every family's tensors of one layer (owner 9; *_xh/_xc/map_hot/mb fields 7)
    struct Layer {
        ggml_tensor *attn_norm = nullptr, *wq = nullptr, *wk = nullptr, *wv = nullptr, *wo = nullptr;
        ggml_tensor *bq = nullptr, *bk = nullptr, *bv = nullptr, *q_norm = nullptr, *k_norm = nullptr;
        ggml_tensor *bo = nullptr, *sinks = nullptr;                          // gpt-oss: output bias, attention sinks
        ggml_tensor *router_b = nullptr, *gate_xb = nullptr, *up_xb = nullptr, *down_xb = nullptr;   // gpt-oss: biases
        bool rope = true;                        // rotates positions (see Hparams::rope_layer)
        int index = 0;                           // the layer's number
        const SsdPrefetch* ssd = nullptr;        // its experts are on the drive (the SSD tier): read them ahead
        // MLA (deepseek2): query compression (or plain wq), the compressed key/value projection with its norm, and
        // per head: k_b [nope, kv_lora] (a query's unrotated part into the compressed space), v_b [kv_lora, v_dim].
        ggml_tensor *wq_a = nullptr, *q_a_norm = nullptr, *wq_b = nullptr, *wkv_a = nullptr, *kv_a_norm = nullptr;
        ggml_tensor *wk_b = nullptr, *wv_b = nullptr;
        ggml_tensor* exp_probs_b = nullptr;      // router bias used only to choose experts (DeepSeek V3)
        // Flash-Next: the hyper-connection mixers before attention and before the experts (norm over each copy of
        // the width, low-rank mixing weights, and how much of the block's output each copy gets)...
        ggml_tensor *hc_a_norm = nullptr, *hc_a_down = nullptr, *hc_a_up = nullptr, *hc_a_inj = nullptr;
        ggml_tensor *hc_f_norm = nullptr, *hc_f_down = nullptr, *hc_f_up = nullptr, *hc_f_inj = nullptr;
        ggml_tensor *hc_a_di = nullptr, *hc_f_di = nullptr;   // (newer files: down and inject in one tensor, see hc_parts)
        // SenseNova-Loop: the mHC routers before attention and before the MLP (weight [mhc n_embd, 2 mhc + mhc^2], bias)
        ggml_tensor *mhc_a_w = nullptr, *mhc_a_b = nullptr, *mhc_f_w = nullptr, *mhc_f_b = nullptr;
        // DeltaNet's projections stored as one (newer conversions): [qkv rows | gate rows], [beta rows | alpha rows]
        ggml_tensor *wqkv_z = nullptr, *ssm_beta_alpha = nullptr;
        // ...and the per-layer embedding (on the layers that have one), with its convolution's saved inputs per
        // conversation ([hc * n_embd, ple_state_len] each)
        ggml_tensor *ple_key = nullptr, *ple_value = nullptr, *ple_norm_key = nullptr, *ple_norm_query = nullptr;
        ggml_tensor *ple_norm_conv = nullptr, *ple_conv = nullptr;
        std::vector<ggml_tensor*> ple_states;
        ggml_tensor *idx_q = nullptr, *idx_k = nullptr, *idx_q_norm = nullptr, *idx_k_norm = nullptr;   // QSA indexer
        // QSA: every position's raw indexer key, by cache cell [qsa_dim, ctx] f16; a whole block's last row holds the
        // block's key instead (see qsa_mask_gpu)
        ggml_tensor *qsa_kc = nullptr;
        ggml_tensor *attn_post_norm = nullptr, *ffn_post_norm = nullptr;   // Gemma: norms on the blocks' outputs
        ggml_tensor *ffn_pre_norm2 = nullptr, *ffn_post_norm1 = nullptr, *ffn_post_norm2 = nullptr;   // Gemma 4 MoE: the two paths' norms
        ggml_tensor *router_scale = nullptr, *exp_scale = nullptr;   // Gemma 4: the router input's scale, each expert's output scale
        ggml_tensor *out_scale = nullptr;        // Gemma 4: the layer's output scaled by this
        ggml_tensor *ple_gate = nullptr, *ple_proj = nullptr, *ple_post = nullptr;   // Gemma 4 E2B/E4B: per-layer input
        int qsa = -1;                            // its entry in qsa_
        bool swa = false;                                                     // sliding-window layer
        ggml_tensor *ffn_norm = nullptr;
        ggml_tensor *gate = nullptr, *up = nullptr, *down = nullptr;          // dense FFN
        ggml_tensor *router = nullptr, *gate_x = nullptr, *up_x = nullptr, *down_x = nullptr;   // experts
        ggml_tensor *gate_up_x = nullptr;                                     // gate+up experts in one tensor
        // Hot-expert split: the layer's busiest experts in VRAM (..._h, plus one all-zero expert at the end), the rest
        // in RAM (..._c, likewise). The router's picks are mapped to each part's own numbering; a pick that lives
        // in the other part goes to the zero expert with weight 0.
        ggml_tensor *gate_xh = nullptr, *up_xh = nullptr, *down_xh = nullptr, *gate_up_xh = nullptr;
        ggml_tensor *gate_xc = nullptr, *up_xc = nullptr, *down_xc = nullptr, *gate_up_xc = nullptr;
        ggml_tensor *gate_xbh = nullptr, *up_xbh = nullptr, *down_xbh = nullptr;   // the biases' VRAM copies (gpt-oss; whole)
        ggml_tensor *map_hot = nullptr, *map_cold = nullptr, *hot_mask = nullptr;   // [1, n_expert]
        // set_hot_only: the same in VRAM, so a step with only the VRAM experts doesn't visit the CPU: map_hot, and
        // a bias on the router's choice (0 in VRAM, -1e9 not), so the picks are the best of those in VRAM.
        ggml_tensor *map_hot_g = nullptr, *hot_bias_g = nullptr;
        ggml_tensor *hot_mask_g = nullptr;       // (0.9.13) hot_mask's VRAM copy, for the mailbox path (see moe_worker.h)
        ggml_moe_mailbox* mb = nullptr;          // (0.9.13) its mailbox: the RAM experts on the CPU worker, the graph unsplit
        bool cold_mapped = false;                // the RAM part is the file's whole expert tensor (see load: RAM short)
        int stream_turn = -1;                    // streamed prompt batches: 0 when this layer is streamed (see Stream::visits)
        ggml_tensor *up_s = nullptr, *gate_s = nullptr, *down_s = nullptr, *gate_inp_s = nullptr;   // shared expert
        // (0.9.12, not CUDA) gate_s and up_s as one tensor, when they lie one after the other in the same buffer
        // (a header over their memory, no copy): one product for both, then the GLU on its halves
        ggml_tensor *gate_up_sj = nullptr;
        ggml_tensor *k_cache = nullptr, *v_cache = nullptr;   // [head_dim, n_head_kv, max_ctx]
        // Hybrid models: Gated DeltaNet layer
        bool recurrent = false;
        ggml_tensor *wqkv = nullptr, *wgate = nullptr, *ssm_conv1d = nullptr, *ssm_dt = nullptr, *ssm_a = nullptr;
        ggml_tensor *ssm_beta = nullptr, *ssm_alpha = nullptr, *ssm_norm = nullptr, *ssm_out = nullptr;
        ggml_tensor *ssm_ba = nullptr, *ssm_in = nullptr;    // Qwen3-Next: fused beta/alpha, and older fused q/k/v/z
        ggml_tensor *conv_state = nullptr;       // [ssm_conv - 1, conv_dim]: the last few inputs
        // Nemotron: what the block is (Hparams::Block); Mamba-2's convolution bias, D and the scales NVFP4 files
        // keep beside in/out; LatentMoE's projections into and out of the experts' width
        int kind = 0;
        ggml_tensor *ssm_conv_b = nullptr, *ssm_d = nullptr, *ssm_in_s = nullptr, *ssm_out_s = nullptr;
        ggml_tensor *lat_down = nullptr, *lat_up = nullptr;
        // NemoChonk: the wide residual's read [streams], write [streams] and retention [streams x streams, diagonal]
        // around the mixer (a) and the feed-forward part (f); the experts' own read (at the block's start) and its
        // norm; the routed experts' norm (latent width); the indexer's query norm (LayerNorm with bias), query, key,
        // key norm (LayerNorm with bias) and head weights
        ggml_tensor *nc_ra = nullptr, *nc_wa = nullptr, *nc_ma = nullptr, *nc_rf = nullptr, *nc_wf = nullptr, *nc_mf = nullptr;
        ggml_tensor *nc_rm = nullptr, *nc_short_norm = nullptr, *routed_norm = nullptr;
        ggml_tensor *nc_iqn = nullptr, *nc_iqn_b = nullptr, *nc_iq = nullptr, *nc_ik = nullptr, *nc_ikn = nullptr, *nc_ikn_b = nullptr;
        ggml_tensor *nc_iw = nullptr;
        // MTP draft block only
        ggml_tensor *eh_proj = nullptr, *enorm = nullptr, *hnorm = nullptr, *mtp_embd = nullptr, *head_norm = nullptr, *head = nullptr;
        ggml_tensor *hc_head_norm = nullptr, *hc_head_down = nullptr, *hc_head_up = nullptr;   // (Flash-Next's draft block: its own last mixer)
        // Inkling 2 (see Hparams::ink): the output gate, query scale, sink scores, relative states (projection, scale)
        // and their bias table [rel_dim, extent]; the convolutions' taps [conv, channels] (keys, values, attention
        // output, experts' output) and, in full-attention layers, the per-token taps' projections and the separate
        // query/key/value input norms; the depth mixers' queries (attention input: 1 or 3, experts' input: 1); in loop
        // layers the 4 message queries and the q/k/v/ffn gates' down, gain and forget projections.
        ggml_tensor *ink_gate = nullptr, *ink_qclip = nullptr, *ink_sink = nullptr, *ink_rel = nullptr, *ink_relb = nullptr;
        ggml_tensor *ink_relclip = nullptr, *ink_kconv = nullptr, *ink_vconv = nullptr, *ink_aconv = nullptr, *ink_fconv = nullptr;
        ggml_tensor *ink_kconvp = nullptr, *ink_vconvp = nullptr, *ink_qn = nullptr, *ink_kn = nullptr, *ink_vn = nullptr;
        ggml_tensor *ink_ares = nullptr, *ink_fres = nullptr, *ink_msgq = nullptr;
        // experts stored with a scale each beside their weights (NVFP4 files): the gate+up, gate and up matrices'
        // (the down matrix's is exp_scale)
        ggml_tensor *x_scale_gu = nullptr, *x_scale_gate = nullptr, *x_scale_up = nullptr;
        ggml_tensor *ink_down[4] = {}, *ink_gain[4] = {}, *ink_forget[4] = {};
        // (packed at load, see Model::load_once: the tensors above are then views of these)
        ggml_tensor *ink_qx = nullptr;           // attn_q, attn_rel, attn_gate (and for sliding-window layers attn_k, attn_v) as one
        ggml_tensor *ink_qkvn = nullptr;         // the query's, key's and value's input norms [H, 3] (full-attention layers)
        ggml_tensor *ink_down4 = nullptr;        // the four loop gates' down projections [2H, rank, 4]
        ggml_tensor *ink_gf4 = nullptr;          // their gain and forget projections, each gate's one after the other [rank, 2H, 4]
        std::vector<ggml_tensor*> ink_states;    // per conversation: the convolutions' last inputs [conv - 1, channels]
        ggml_tensor *ssm_state_t = nullptr;      // [S, S, H_v]: the running memory
        std::vector<ggml_tensor*> conv_states, ssm_states;   // per conversation ([0]: conv_state, ssm_state_t)
        // DeepSeek V4: the stream mixers (fn, base, scale; [0] before attention, [1] before the experts), attention
        // (q down/norm/up, the one key/value head and its norm, grouped output down and up), the compressor (kv,
        // gate, its positional bias, norm) and the indexer (query up, head weights, and its own compressor); the
        // first layers' token -> experts table. Their memory: the last tokens' keys (a ring by position), the
        // compressed entries, and the last tokens' compressor inputs (rings): see Model::d4_ring.
        ggml_tensor *d4_hc_fn[2] = {}, *d4_hc_base[2] = {}, *d4_hc_scale[2] = {};
        ggml_tensor *d4_q_a = nullptr, *d4_q_a_norm = nullptr, *d4_q_b = nullptr, *d4_kv = nullptr, *d4_kv_norm = nullptr;
        ggml_tensor *d4_o_a = nullptr, *d4_o_b = nullptr;
        ggml_tensor *d4_c_kv = nullptr, *d4_c_gate = nullptr, *d4_c_ape = nullptr, *d4_c_norm = nullptr;
        ggml_tensor *d4_i_q_b = nullptr, *d4_i_proj = nullptr;
        ggml_tensor *d4_ic_kv = nullptr, *d4_ic_gate = nullptr, *d4_ic_ape = nullptr, *d4_ic_norm = nullptr;
        ggml_tensor *d4_tid2eid = nullptr;
        ggml_tensor *d4_win = nullptr;                       // [head_dim, ring]: the last tokens' keys (= values)
        ggml_tensor *d4_ce = nullptr, *d4_ie = nullptr;      // [head_dim | index dim, entries]: compressed entries
        ggml_tensor *d4_c_rkv = nullptr, *d4_c_rgate = nullptr, *d4_i_rkv = nullptr, *d4_i_rgate = nullptr;   // [width, ring]
    };
