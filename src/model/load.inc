    // src/model/load.inc (inside class Model, S1): devices, scheduler, contexts, buffers, context memory, rings, global tensors (owner 2)
    Hparams hp_;
    ggml_backend* main_ = nullptr;               // device holding weights + cache (the first GPU)
    std::vector<ggml_backend*> gpus_;            // every GPU in use, main_ first
    ggml_backend* cpu_ = nullptr;                // fallback for ops the device can't run
    ggml_backend_sched* sched_ = nullptr;
    TensorTab wt_;                               // the weights' list (tensor_tab.h)
    ggml_context* pack_views_ = nullptr;
    TensorTab lend_t_;                           // (0.9.13) the views over lend_buf_ (LendPart::view)
    TensorTab join_t_;                           // headers over neighbouring tensors joined at load (Layer::gate_up_sj)         // views of tensors packed at load (Inkling 2), as the file's tensors
    std::unique_ptr<TensorTab> kv_tab_;          // the context memory's entries (made with it: see make_kv)
    std::vector<ggml_backend_buffer*> wbufs_;    // weight memory: one buffer in VRAM, one in system RAM
    std::vector<SsdPrefetch> ssd_pf_;            // per layer (sized at load, so Layer::ssd pointers stay valid)
    std::vector<std::unique_ptr<MappedFile>> maps_;   // the SSD tier's files (outlive wbufs_, freed in ~Model)
    std::unique_ptr<RamPool> pool_;              // (the new engine) the RAM part of a model whose experts fit neither VRAM nor RAM (ram_pool.h)
    std::unique_ptr<SsdKeep> ssd_keep_;              // the SSD tier's keep set (ssd_keep.h; freed before maps_)
    size_t kept_ram_ = 0;                         // RAM weights held in RAM for this model (keep_in_ram)
    Placement place_;
    EvalStats stats_;
    std::vector<ggml_backend_buffer*> kvbufs_;   // KV cache memory: VRAM part and RAM part
    std::vector<ggml_backend_buffer_type*> kv_bufts_;   // where each part of the cache goes: per GPU, then RAM
    void make_kv(int ctx, int n_seq);
    void free_kv();
    // Scratch for building graphs, one per kind (one token; several tokens; the MTP draft block): the GPU keeps a
    // recorded replay (CUDA graph) per graph, found by where it was built, so each kind keeps its own.
    // Each size of a few-token step (speculative checks, the draft block's steps) gets its own, too: the replay is
    // kept only while the graph built there stays the same, and checks of different sizes take turns.
    std::map<std::pair<int, int>, std::vector<uint8_t>> graph_mem_;
    size_t graph_mem_size_ = 0;
    std::vector<uint8_t>& graph_mem(int kind, int n_tok) {
        std::vector<uint8_t>& v = graph_mem_[{kind, n_tok <= 16 ? n_tok : 0}];
        if (v.size() < graph_mem_size_) v.resize(graph_mem_size_);
        return v;
    }
    ggml_tensor *tok_embd_ = nullptr, *out_norm_ = nullptr, *output_ = nullptr, *rope_freqs_ = nullptr;
    ggml_tensor *nc_head_read_ = nullptr;      // NemoChonk: the streams' last read, before output_norm
    ggml_tensor *g4_ple_tok_ = nullptr, *g4_ple_proj_ = nullptr, *g4_ple_norm_ = nullptr;   // Gemma 4 E2B/E4B: per-layer inputs
    ggml_tensor *tok_norm_ = nullptr, *ink_out_res_ = nullptr;   // Inkling 2: the embedding's norm, the last depth mixer's query
    ggml_tensor *ink_res_q_ = nullptr, *ink_kv_q_ = nullptr;     // (the earlier layout: all loop layers' message queries, see ink_layers)
    // Inkling 2: short convolutions whose weights were changed at load to give (x + conv(x)) themselves (ink_fold_id_)
    // and the division after it too (ink_fold_sc_), so the graph leaves out those steps (see the reading of weights)
    std::set<const ggml_tensor*> ink_fold_id_, ink_fold_sc_;
    // Inkling 2's loop: the caches of the loop layers' later passes, pass p >= 1 of layer i at
    // (p - 1) * (loop_hi - loop_lo) + i - loop_lo. Each holds only its own cache (index: the layer it repeats).
    std::vector<Layer> loop_slots_;
    Layer& loop_slot(int li, int pass) { return pass == 0 ? layers_[li] : loop_slots_[(size_t)(pass - 1) * hp_.loop_n() + li - hp_.loop_lo]; }
    ggml_tensor *ple_embd_ = nullptr;            // Flash-Next: the PLE n-gram table [ple_dim, rows]
    float ple_embd_scale_ = 1.0f;                // files with the table in 8-bit floats (FP8) keep one scale for all of it beside the table
    ggml_tensor *out_hc_norm_ = nullptr, *out_hc_down_ = nullptr, *out_hc_up_ = nullptr;   // the last stream mixer
    ggml_tensor *d4_out_fn_ = nullptr, *d4_out_base_ = nullptr, *d4_out_scale_ = nullptr;  // DeepSeek V4: the last stream mixer
    // DeepSeek V4's rings: positions are kept in slot pos % size, with room for d4_slack positions more than the
    // window or compressor needs, so a step of up to d4_slack tokens can be undone (speculative decoding) and the
    // conversation cut back that far; further back it is read again (truncate).
    static constexpr int d4_slack = 64;
    int d4_ring(int need) const { return need + d4_slack; }
    // Sliding-window layers (Gemma 3 and 4, gpt-oss) keep only a ring of swa_R_ positions per conversation instead
    // of the whole context: token index q of conversation s goes to slot s * swa_R_ + q % swa_R_. The ring holds the
    // window, a whole step (kRingStep tokens, the most a step writes: batch_ is capped to it) and kRingSlack more, so
    // a step never writes over what one of its own tokens reads, and a conversation can be cut back up to kRingSlack
    // tokens without reading anything again (further: read again from the start, see free_cells_from). 0: off (the
    // context isn't longer than the rings would be, or TIERLM_SWA_RING=0).
    static constexpr int kRingStep = 4096, kRingSlack = 1024;
    int swa_R_ = 0;
    int ring_extra_ = kRingStep + kRingSlack;   // swa_R_ = n_swa + this
    int swa_kv_build_ = 0;                       // the ring span the next build covers (0: all of it)
    bool ringed(const Layer& L) const;
    Graph build_dsv4(int n_tok, int n_past, bool want_routing, int n_logits, bool want_hidden, std::vector<uint8_t>* mem);
    std::vector<std::vector<int32_t>> seq_tok_;  // Flash-Next: each conversation's tokens (for the n-grams)
    // S2: load_once's state and its sections (src/model/load.cpp)
    struct LoadState;
    std::string homes_lines_;                    // check P lines of this load (TIERLM_SHOW_HOMES), printed by load
