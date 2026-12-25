    // src/model/state.inc (inside class Model, S1): step_done, conversation cells, images, streamed prompt batches (owner 1; stream 7)
    void step_done(const int32_t* ids, int n_tok, const std::vector<int>& tok_seq, const std::vector<int>& tok_pos,
                   const std::vector<std::array<int, 3>>& rope);
    bool lend_plain_ = false;                    // layer split, RAM layers not pinned: prompts still lent to the GPU (see load)
    bool pin_layers_ = false;                    // layer split: RAM layers must run entirely on the CPU
    std::string device_name_;
    int max_ctx_ = 0, n_past_ = 0;               // n_past_: conversation 0's tokens (seq_cells_[0].size())
    // The cache's positions ("cells"): which conversation uses each and for which of its positions (-1: free);
    // per conversation, the cell of each of its positions. Cells are handed out lowest first, so a single
    // conversation's positions are its cells, as before.
    std::vector<int> cell_seq_, cell_pos_;
    std::vector<std::vector<int>> seq_cells_;
    // Several conversations on the new engine: each has this many cells of its own, conversation s's position p in cell s seq_region_ + p.
    // 0: cells handed out lowest first, to whoever asks (one conversation, or ggml's graph)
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
    bool build_images_ = false, build_mrope_ = false;   // set by step() for build()
    int n_free_ = 0, graph_size_ = 16384, hi_ = 0, free_lo_ = 0;   // hi_: one past the highest used cell
    std::vector<int> alloc_cells(int s, int n);   // n more positions for conversation s; throws when full
    void free_cells_from(int s, int n);          // conversation s keeps its first n positions
    int cells_end() const;                       // one past the highest cell in use
    void fill_masks(Graph& g, int n_kv, const std::vector<int>& tok_seq, const std::vector<int>& tok_pos);
    std::vector<ggml_tensor*> loop_states_of(int s) const;   // conversation s: Inkling 2's convolution inputs (every layer and pass), a loop's later passes' running memories
    void clear_state(int s);
    void fill_ink_inputs(Graph& g, int n_kv, const std::vector<int>& tok_seq, const std::vector<int>& tok_pos);                     // DeltaNet memories of conversation s back to zero
    uint64_t weights_bytes_ = 0, kv_bytes_ = 0;
    void* dev_ = nullptr;                        // ggml_backend_dev_t of the main device
    bool flash_attn_ = true, kv_f32_ = false;
    int kv_t_ = 1;                               // ggml_type of the KV cache (GGML_TYPE_F16)
    int batch_ = 256, n_expert_used_file_ = 0;
    int batch_span_ = 65536;                     // (batch_at: TIERLM_BATCH_SPAN, 0: batches never shrink)
    int batch_gran_ = 256;                       // (batch_at: the smallest step, and what steps shrink by)
    int cold_offload_min_ = 32;                  // (see load: when the GPU takes over the RAM experts' work in a batch)
    int stream_min_ = 512;                       // ... and from which a streamed layer's are (see setup_stream)
    // Streamed prompt batches (see setup_stream): the split layers' RAM experts are copied into two VRAM slots on a
    // second GPU queue, the next layer's while this one computes, instead of by the scheduler before each layer.
    struct Stream {
        ggml_backend* copy = nullptr;            // the second queue (another CUDA engine on the same card)
        ggml_backend_buffer* buf = nullptr;      // the two slots
        ggml_context* ctx = nullptr;             // the slot tensors, one set per streamed layer (two layers share a slot)
        ggml_backend_event* ev[2] = {nullptr, nullptr};
        std::vector<int> layers;                 // the streamed layers, in order
        std::vector<int> visits;                 // the turns: the streamed layers' visits as they run (a loop's: once a pass)
        std::vector<std::array<ggml_tensor*, 4>> slots;   // per turn: its slot tensors (gate_up, gate, up, down)
        size_t bytes = 0;                        // both slots
        std::vector<std::vector<ggml_tensor*>> pads;   // per turn: the CUDA row padding after each slot tensor (zeroed after each copy)
        ggml_backend_buffer* zeros = nullptr;    // as many zeros as the biggest padding, pinned (a copy from ordinary memory
                                                 // waits for the queue: the next layer's work then waited for the copies)
    };
    Stream stream_;
    bool stream_on_ = false;                     // this batch is streamed (built with the slots)
    void setup_stream();
    bool stream_ready(int n_tok) const;          // a batch this big is streamed
    bool reserve_worst(bool probe = false);      // compute memory for the largest steps (see batch_at)
    void stream_send(int turn);                  // copy that turn's layer into its slot (on the second queue), then mark it
