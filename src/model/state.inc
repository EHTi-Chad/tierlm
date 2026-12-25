    // src/model/state.inc (inside class Model, S1): step_done, conversation cells, images, streamed prompt batches (owner 1; stream 7)
    void step_done(const int32_t* ids, int n_tok, const std::vector<int>& tok_seq, const std::vector<int>& tok_pos,
                   const std::vector<std::array<int, 3>>& rope);
    std::string device_name_;
    int max_ctx_ = 0, n_past_ = 0;               // n_past_: conversation 0's tokens (seq_cells_[0].size())
    // The cache's positions ("cells"): which conversation uses each and for which of its positions (-1: free);
    // per conversation, the cell of each of its positions. Cells are handed out lowest first, so a single
    // conversation's positions are its cells, as before.
    std::vector<int> cell_seq_, cell_pos_;
    std::vector<std::vector<int>> seq_cells_;
    // Several conversations on the engine: each has this many cells of its own, conversation s's position p in cell s seq_region_ + p.
    // 0: cells handed out lowest first, to whoever asks (one conversation)
    int seq_region_ = 0;
    // Their steps' word scores (1 MB a conversation): kept from step to step. Fresh ones cost 0.7 ms a step for two (Windows hands out new pages)
    std::vector<float> seq_lg_, seq_rows_;
    // (Qwen3.5) per conversation: each position's 3-part position, and the next text position
    std::vector<std::vector<std::array<int, 3>>> seq_rope_;
    std::vector<int> seq_next_;
    void rope_truncate(int s, int n);
    struct ImageRec { uint64_t key = 0; int32_t first = 0; int rows = 0, cols = 0; std::vector<float> words; uint64_t used = 0; };
    std::vector<ImageRec> images_;
    int32_t next_image_id_ = kImageIdBase;
    uint64_t image_clock_ = 0;
    const ImageRec* image_of(int32_t id) const;
    int n_free_ = 0, hi_ = 0, free_lo_ = 0;   // hi_: one past the highest used cell
    std::vector<int> alloc_cells(int s, int n);   // n more positions for conversation s; throws when full
    void free_cells_from(int s, int n);          // conversation s keeps its first n positions
    int cells_end() const;                       // one past the highest cell in use
    std::vector<Tensor*> loop_states_of(int s) const;   // conversation s: Inkling 2's convolution inputs (every layer and pass), a loop's later passes' running memories
    void clear_state(int s);
    uint64_t weights_bytes_ = 0, kv_bytes_ = 0;
    void* dev_ = nullptr;                        // Device* of the main device
    bool flash_attn_ = true, kv_f32_ = false;
    int kv_t_ = 1;                               // NumType of the KV cache (NT_F16)
    int batch_ = 256, n_expert_used_file_ = 0;
