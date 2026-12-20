    // src/model/homes.inc (inside class Model, S1): layers, the MTP block, where each layer's context memory lives (owner 2)
    std::vector<Layer> layers_;
    std::unique_ptr<Layer> mtp_;                 // the MTP draft block, when loaded
    std::vector<bool> layer_kv_gpu_;             // per layer: KV cache in VRAM
    uint64_t kv_streamed_bytes_ = 0;              // split context memory: the keys and values streamed from RAM
    std::string kv_split_why_;                    // the split context memory's choice for this load, in plain words (the page)
    // Attention over context memory streamed from RAM works through it in pieces of this many cache rows (TIERLM_KV_CHUNK;
    // 0: one piece), so the card copies a piece at a time into the same small space (see attn_block). Also used on every
    // layer when TIERLM_KV_CHUNK is set, to test the pieces' sums against whole attention.
    int kv_chunk_rows(int n_tok, int n_kv) const;
    int kv_stream_batch_cap(int n_kv) const;      // (a prompt step's most tokens when its streamed attention is in pieces)
    static constexpr int kKvPiecesMax = 64;       // (at most this many pieces a layer: the graph grows with them)
    // A streamed layer's keys and values for one step, when they are this much or less, are copied to the card
    // whole (its pieces then combine on the card, like a layer whose context memory is there); only above it is
    // the graph cut between pieces, on the CPU, so one piece is on the card at a time. Cutting costs a round trip
    // to the CPU a piece: a 624-token prompt step at 131,072 rows on an RTX 5090 took 4 s cut, against about 1 s
    // for 1,024 tokens whole. 1.25 GB: every single conversation up to 256K at 16 bits (1.07 GB a layer) stays
    // whole; 4 x 256K at 8 bits (2.28 GB) is cut.
    static constexpr uint64_t kKvStageWhole = (uint64_t)1280 << 20;
    // Pieces at all: only when a layer's context for the step, as the card's attention takes it whole (an 8-bit
    // cache with 16-bit copies of itself beside it for a step of 3 or more tokens: about 3 times its size; a 16-bit
    // one as it is), is more than this. Whole is much the faster for a prompt: each piece's softmax total costs the
    // scores worked out a second time and several passes over them (Qwen3.8-27B Q8_K_L at 256K on an RTX 5090,
    // past 131K rows: 656 tokens in 2.6 s in pieces, 1,024 in 0.7 s whole). 1.75 GB: one conversation up to 256K
    // stays whole at 8 or 16 bits; 512K, or 4 x 128K, goes in pieces.
    static constexpr uint64_t kKvWholeMax = (uint64_t)1792 << 20;
    bool kv_chunk_any() const;                    // (may a graph use pieces at all: then it gets mask_pieces)
    bool kv_stream_ = false;                     // TIERLM_KV_STREAM: those keys and values copied to the card each step
    std::vector<bool> kv_ram_;                   // per layer: keys and values in RAM, the layer on the card (TIERLM_KV_RAM)
    std::vector<int> layer_dev_;                 // per layer: the GPU (index into gpus_) holding its KV cache, or -1 for RAM
