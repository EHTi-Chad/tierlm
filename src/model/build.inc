    // src/model/build.inc (inside class Model, S1): a built graph (Graph), the block builders' and step's declarations (owners 9 and 1)
    Model() = default;
    struct Graph {
        ggml_context* ctx = nullptr;
        struct ggml_cgraph* gf = nullptr;
        ggml_tensor *inp = nullptr, *pos = nullptr, *mask = nullptr, *logits = nullptr;
        bool kept = false;                       // belongs to a kept plan (see Plan): not freed after its step
        std::shared_ptr<MoeJobs> moe_jobs;       // (0.9.13) the mailbox jobs of its split layers (see moe_worker.h)
        bool mb_ok = false;                      // (0.9.13) its expert layers may go through their mailboxes
        ggml_tensor *img = nullptr, *keep = nullptr;   // images: image words [n_embd, n_tok], 1 for text tokens [1, n_tok]
        bool mrope = false;                      // pos holds 4 x n_tok 3-part positions
        ggml_tensor *hidden = nullptr;           // final-norm hidden states of every position (for the MTP head)
        ggml_tensor *top = nullptr, *top_p = nullptr;   // MTP head: its best token (I32) and that token's probability
        ggml_tensor *taps = nullptr;             // a DFlash drafter's taps: [n_taps * n_embd, n_tok]
        ggml_tensor *mask_swa = nullptr;         // causal mask limited to the sliding window (models that use one)
        // Attention in pieces (see kv_chunk_rows): the causal mask with -30000 for "not visible", one tensor a piece
        // of mask_piece_rows cache rows (the last one shorter), [rows, n_tok]. Separate inputs, not views of one
        // mask: the scheduler copies a view to the card at its source's stride, a whole mask a piece (64 pieces a
        // layer: 86 GB of working memory asked for at 128K, and the split context memory gave way to whole layers).
        std::vector<ggml_tensor*> mask_pieces;
        int mask_piece_rows = 0;
        ggml_tensor *cells_swa = nullptr;        // with rings (swa_R_): where each token's key and value go in them
        ggml_tensor *rope_ff = nullptr;          // YaRN frequency factors (Hparams::rope_ff), as input
        ggml_tensor *h_in = nullptr;             // MTP head: the target model's hidden states, as input
        ggml_tensor *cells = nullptr;            // where each token's key and value go in the cache
        ggml_tensor *zero_id = nullptr;          // Mamba's scan: which state to start from (always the one given: 0)
        ggml_tensor *out_idx = nullptr;          // several conversations: the tokens whose logits are wanted
        ggml_tensor *ngram = nullptr;            // Flash-Next: each token's n-gram rows in the PLE table [heads * n_tok]
        std::vector<std::pair<int, ggml_tensor*>> qsa_k;   // QSA: per indexed layer, this batch's indexer keys
        // QSA on the GPU: the blocks a step touches (their tokens' rows of raw keys, the row each one's key is kept
        // in, their first tokens' positions); each token's complete blocks; the blocks the mask covers
        ggml_tensor *qsa_crow = nullptr, *qsa_clast = nullptr, *qsa_cpos = nullptr, *qsa_nb = nullptr;
        int64_t qsa_nbt = 0;
        int n_tok = 0;
        // Per layer (DeltaNet layers only): for dropping the last d tokens, rollback[layer][d] = {memory, conv inputs}
        std::map<int, std::vector<std::pair<ggml_tensor*, ggml_tensor*>>> rollback;
        // Per PLE layer (Flash-Next): the convolution's kept inputs as they were d tokens back, ple_rollback[layer][d]
        std::map<int, std::vector<ggml_tensor*>> ple_rollback;
        // Inkling 2: each token's log scale [1, 1, n_tok]; the relative-bias row per cache cell and token [n_kv, n_tok]
        // (full-attention layers; sliding layers: their cells or ring slots); per layer and pass (key: the state
        // tensor) the convolutions' inputs as they were d tokens back, ink_rollback[state][d]
        ggml_tensor *ink_tau = nullptr, *ink_rel = nullptr, *ink_rel_swa = nullptr;
        ggml_tensor *ink_capv = nullptr;         // (the experts' softcaps: 1 / cap for each row of gate and up, as input)
        std::map<ggml_tensor*, std::vector<ggml_tensor*>> ink_rollback;
        std::vector<ggml_tensor*> orders;        // each layer's chosen experts (when routing is wanted)
        std::vector<int> order_layers;           // the layer each of orders belongs to
        ggml_tensor* routing = nullptr;          // all of them joined: [n_used, n_tok * n_layer], one read
        std::vector<std::pair<ggml_tensor*, int>> owner;   // every op tensor of each layer, with its layer
        std::vector<ggml_tensor*> cpu_ops;       // small ops that must run on the CPU (hot-expert bookkeeping)
        std::vector<ggml_tensor*> gpu_ops;       // ops that must run on the card (attention in pieces over context memory in RAM)
        std::vector<std::pair<ggml_tensor*, int>> stream_marks;   // streamed prompt batch: each split layer's RAM experts' result, its turn
        mutable double lent_bytes = 0;           // (0.9.7) RAM weights the scheduler copies to the GPU this step, for Data movement
        // inputs made with the graph (DeepSeek V4: which ring rows and entries each step reads and writes, masks)
        std::vector<std::pair<ggml_tensor*, std::vector<int32_t>>> in_i32;
        std::vector<std::pair<ggml_tensor*, std::vector<float>>> in_f32;
    };
    // A batch's tokens, conversation by conversation (contiguous): n tokens of conversation seq.
    struct SeqGroup { int seq, n; };
    // n_kv_end: the cache positions attention covers (all used ones), at least n_tok.
    Graph build(int n_tok, int n_kv_end, bool want_routing, int n_logits = 1, bool want_hidden = false, int snapshots = 1,
                const std::vector<SeqGroup>* groups = nullptr, std::vector<uint8_t>* mem = nullptr);
    struct Layer;
    ggml_tensor* attn_block(ggml_context* c, Graph& g, const Layer& L, ggml_tensor* h, int n_tok, int n_past);
    ggml_tensor* attn_mla(ggml_context* c, Graph& g, const Layer& L, ggml_tensor* h, int n_tok, int n_past);
    ggml_tensor* ffn_block(ggml_context* c, Graph& g, const Layer& L, ggml_tensor* h, int n_tok, bool want_routing,
                           ggml_tensor* router_in = nullptr,    // (Gemma 4: the router reads its own input)
                           ggml_tensor* shared_in = nullptr);   // (NemoChonk: the shared expert reads its own)
    ggml_tensor* attn_nc(ggml_context* c, Graph& g, const Layer& L, ggml_tensor* h, int n_tok, int n_past);
    ggml_tensor* attn_gemma4(ggml_context* c, Graph& g, const Layer& L, ggml_tensor* h, int n_tok, int n_past);
    // Inkling 2: every layer (and loop pass) from the normed embedding to the last depth mixer's output
    ggml_tensor* ink_layers(ggml_context* c, Graph& g, ggml_tensor* x, int n_tok, int n_kv, const std::vector<SeqGroup>& grp,
                            int snapshots, bool want_routing, const std::function<void(int)>& tag);
    void pin_cpu_layers(const Graph& g, ggml_backend_sched* sc = nullptr);        // keep every op of a RAM layer on the CPU
    std::vector<float> eval_batch(const int32_t* ids, int n_tok, int n_threads, std::vector<int32_t>* routing);
    void release_pending();
    // Copies between tensors (src, dst), all done when it returns; on a CUDA card waited for together (see model.cpp)
    void copy_many(const std::vector<std::pair<const ggml_tensor*, ggml_tensor*>>& cp);
    // One graph: n_tok tokens of conversation 0 (groups null), or of the conversations in groups.
    EvalOut step(const int32_t* ids, int n_tok, int n_threads, int n_logits, bool want_hidden, int snapshots,
                 std::vector<int32_t>* routing, const std::vector<SeqGroup>* groups);
    Graph build_mtp(int n_tok, int n_past, std::vector<uint8_t>* mem = nullptr, bool images = false);
    void mtp_pick_nodes(ggml_context* c, Graph& g);              // (the draft block's best token, on the GPU)
    // Every GPU in use is CUDA (or there is none: the CPU): their unary ops take strided views (see hc_read)
    bool strided_views_ok() const;
    void* pending_ = nullptr;                    // Graph of the last undoable batch, until accept()
