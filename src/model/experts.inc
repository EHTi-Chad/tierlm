    // src/model/experts.inc (inside class Model, S1): live hot experts, lending, growing context memory (KvGrow), stream parking, extra picks (owner 7; KvGrow 2)
    // Live hot experts: per split layer, which expert each VRAM slot holds and how much each is wanted.
    struct LivePart { ggml_tensor *hot, *cold; };   // an expert tensor's VRAM part and its RAM part (the rest)
    struct LiveLayer {
        int layer = 0, H = 0;
        bool mapped = false;                     // its RAM part is the model's file, every expert at its own index: experts are copied in, none written back
        std::vector<int> slot_of, in_slot;       // expert -> VRAM slot (-1: not there); slot -> expert
        std::vector<int> cold_of;                // expert -> RAM slot (-1: in VRAM)
        std::vector<float> score;                // learned use, then recent picks (fading)
        std::vector<LivePart> parts;
        ggml_tensor *map_hot = nullptr, *map_cold = nullptr, *mask = nullptr;
        ggml_tensor *map_hot_g = nullptr, *hot_bias_g = nullptr;   // (their VRAM copies, see Layer)
        ggml_tensor *hot_mask_g = nullptr;
    };
    std::vector<LiveLayer> live_;
    // which of a layer's expert tensors this is, in the RAM pool's order (gate_up, gate, up, down)
    int pool_part(int layer, const ggml_tensor* cold) const { const Layer& y = layers_[(size_t)layer]; return cold == y.gate_up_xc ? 0 : cold == y.gate_xc ? 1 : cold == y.up_xc ? 2 : 3; }
    // (0.9.13) VRAM lent to experts. A long prompt's steps need far more working memory than a reply's (an RTX 5090
    // with Qwen4-35B-A3B and 4,096-token steps: 2.9 GB of compute buffers and 1.5 GB of the GPU engine's scratch,
    // against about 0.2 GB a reply's step), and that VRAM sat empty while replies were written: on a 16 GB card it
    // was more than the experts in VRAM had. Each split layer's VRAM part is laid out in a region whose memory is
    // mapped on demand (ggml_cuda_vmm_region): its own experts and zero expert first, always mapped, then room for
    // every other expert of the layer. While replies are written the room fills with copies of the busiest experts
    // in RAM (they stay in RAM too: giving them back costs nothing), up to what the card has free; a long prompt's
    // step gives them back first. The graphs see the whole region (Layer's VRAM parts are views over it), so lending
    // changes only the maps (and what's mapped), never a graph. Live layers only; the live moves leave the lent
    // copies alone.
    struct LendPart {
        ggml_tensor* view = nullptr;             // the whole region of this expert tensor (the graphs' VRAM part)
        size_t at = 0;                           // the buffer offset of its first lent slot (after the zero expert)
        size_t per = 0;                          // bytes an expert
        size_t pad = 0;                          // bytes past the last expert ggml's kernels may read (rows not a multiple of 512 wide): mapped too
        size_t perm = 0;                         // bytes from `at` always mapped (the rest of the zero expert's piece)
        size_t mapped = 0;                       // bytes from `at` mapped now (perm included)
        size_t cap = 0;                          // bytes from `at` the region has room for
    };
    struct LendLayer {
        int live = -1;                           // its entry in live_
        int cap = 0;                             // lent slots the region has room for
        std::vector<int> expert;                 // lent slot -> expert
        std::vector<LendPart> parts;
    };
    std::vector<LendLayer> lend_;
    ggml_backend_buffer_t lend_buf_ = nullptr;
    size_t lend_gran_ = 0;
    bool (*lend_commit_)(ggml_backend_buffer_t, size_t, size_t) = nullptr;
    size_t (*lend_decommit_)(ggml_backend_buffer_t, size_t, size_t) = nullptr;
    void (*lend_trim_)(ggml_backend_t) = nullptr;
    bool lend_after_prompt_ = false;             // a long prompt's step ran: its memory is given back at the next reply step
    bool lend_full_ = false;                     // the card had no more to lend (until the next long prompt)
    int lend_keep_tok_ = 64;                     // steps up to this many tokens keep the lent experts
    size_t lend_margin_ = (size_t)384 << 20;     // VRAM never lent (a check's and the drafter's working memory, the driver)
    std::vector<uint32_t> lend_stage_;           // the VRAM maps' new entries while their copies are queued
    void lend_maps(size_t k);
    // (0.9.13) Context memory that grows with the conversation (with lend_: one CUDA card, one conversation). Each
    // attention layer's keys and values (and QSA's indexer keys) are a region of their own whose memory is mapped as
    // the conversation reaches it, instead of all of the context at load: at 256K, 16-bit, Qwen4-35B-A3B's 5.4 GB
    // against the few hundred MB a chat uses, and the rest holds lent experts meanwhile. The placement still keeps
    // room for all of it (the lent experts give it back as the conversation grows). TIERLM_KV_GROW=0: off.
    struct KvGrow { ggml_tensor* t; ggml_backend_buffer_t buf; size_t row; int64_t rows; size_t mapped; };
    std::vector<KvGrow> kv_grow_;
    int kv_rows_ = 0;                            // rows every one of them has mapped
    void kv_ensure(int rows);
    size_t kv_unmapped() const;
    // The same growing context memory without lent experts, for a model whose weights are all on the card: the
    // placement keeps room for this many rows (0: not in use) and longer conversations take what the card has free.
    // At 256K, 16-bit, Qwen4-35B-A3B NVFP4 needs 33.7 GB of a 32.6 GB card with all of it allocated at load.
    int kv_solo_ = 0;
    bool kv_tight_told_ = false;
    size_t kv_spoken() const;
    // (the stream's two VRAM slots, see setup_stream: given back between long prompts while experts are lent, their
    // tensors' places in the buffer kept to be made again)
    std::vector<std::pair<ggml_tensor*, size_t>> stream_park_;
    size_t stream_park_size_ = 0;
    void stream_park();
    bool stream_unpark();
    void lend_drop();
    void lend_fill(int max_experts);
    void lend_before_step(int n_tok);
    void lend_after_alloc(int n_tok);
    mutable LiveStats live_stats_;
    Movement movement_;
    double stream_sent_ = 0;                     // (stream_send: this step's bytes)
    bool live_frozen_ = false;
    void adapt_hot(const std::vector<int32_t>& routing, int n_tok);
    // A layer visited more than once a token (Inkling 2's loop layers: three passes): the routing handed back has one
    // place per layer, the first pass's picks; the later passes' picks are kept here, as layer * n_expert + expert,
    // for the VRAM experts that follow the conversation (this step's) and for learning the busiest (summed until taken).
    std::vector<int32_t> extra_picks_;
    std::vector<float> extra_counts_;
    std::mutex extra_mu_;                        // (extra_counts_: added to by a step, taken by the server's threads)
