    // src/model/drafting.inc (inside class Model, S1): the DFlash drafter; step output, check widths, drafting modes (owner 6; read_out/plans 1)
    // A DFlash drafter: its weights (in wt_, "dflash." + the file's names), the selector's tables (read from the
    // file where it lies), the context ring, and two graphs of its own: the block (always block tokens) and the
    // context's update (up to block tokens at a time, padded), each on a scheduler of its own.
    struct Dflash {
        std::string dir, file;
        DflashConfig cf;
        DflashWeights w;
        DflashSelector sel;
        std::unique_ptr<MappedFile> map;          // the file, for the selector's tables
        std::vector<int> ring_pos;                // per ring row: its position, or -1
        std::vector<int> tap_slot;                // per model layer: which tap its attention input is (-1: none)
        std::unique_ptr<TensorTab> ring_tab;
        ggml_backend_buffer* ring_buf = nullptr;
        ggml_backend_sched *sched = nullptr, *sched_ctx = nullptr;
        std::vector<uint8_t> mem_blk, mem_ctx;
        ggml_context *ctx_blk = nullptr, *ctx_ctx = nullptr;
        ggml_cgraph *gf_blk = nullptr, *gf_ctx = nullptr;
        ggml_tensor *b_ids = nullptr, *b_pos = nullptr, *b_mask = nullptr, *b_top = nullptr, *b_val = nullptr, *b_proj = nullptr;
        ggml_tensor *c_taps = nullptr, *c_pos = nullptr, *c_cells = nullptr;
        // (0.9.11) a smaller update for a check's few kept tokens: 64 rows for 3 cost 0.65 ms on an RTX 5090
        // (0.9.11) the drafter's large matrices in Q8_0, made from its BF16 ones on first use: BF16 products of a few
        // rows were slow on CUDA (its 10240 x 2048 projection: 0.25 ms for 8 rows). TIERLM_DFLASH_Q8=0: BF16 as read.
        // Since Dec 25 the loader turns them into Q8_0 as it reads the file, and nothing is made here: the BF16 ones used to stay on the
        // card beside these (about 0.5 GB). TIERLM_OWN_DRAFT_Q8=0: as before.
        std::unique_ptr<TensorTab> q8_tab;
        ggml_backend_buffer* q8_buf = nullptr;
        ggml_backend_sched* sched_ctx8 = nullptr;
        ggml_context* ctx_ctx8 = nullptr;
        ggml_cgraph* gf_ctx8 = nullptr;
        ggml_tensor *c8_taps = nullptr, *c8_pos = nullptr, *c8_cells = nullptr;
        bool blk_placed = false;                  // gf_blk is the graph the scheduler holds
        double guess_ms = 0, ctx_ms = 0; int guesses = 0;   // (TIERLM_PROFILE)
    };
    std::unique_ptr<Dflash> dfl_;
    void dflash_runtime(bool graphs = true);      // the ring and the graphs, on first use; false: only the weights as the new engine reads them
    // A check's graph is built in memory of its own size's: built again (after a prompt step, or a check of another
    // size, took the scheduler) its tensors are where they were, and the GPU engine, which keeps a recorded run of each
    // graph it has seen twice (by its first tensor and what it holds), runs the recording again instead of warming up
    // and recording anew. Sharing one memory, a check of another size cost the next checks 3 to 13 ms each.
    std::vector<uint8_t> check_mems_[10];
    std::vector<uint8_t>& check_mem(int n_tok) {
        std::vector<uint8_t>& v = check_mems_[std::min(std::max(n_tok, 0), 9)];
        if (v.size() < graph_mem_size_) v.resize(graph_mem_size_);
        return v;
    }
    // Reading a step's results back from the GPU through pinned memory: a straight copy, where an ordinary vector made
    // the driver go through its own buffer first (and zeroed the vector first). TIERLM_PINNED_OUT=0: as before 0.9.10.
    ggml_backend_buffer* out_pin_ = nullptr;
    void read_out(const ggml_tensor* t, std::vector<float>& v, size_t n);
    int mtpk_w_ = 9; bool check_main_ = false;                                      // the check's graph stays placed on sched_
    int check_width_ = 5;                                          // tokens in a check that sched_'s memory holds (see check_width)
    void drop_plan(Plan& p);
    void drop_plans();                                             // reuse_ and both plans (the cache changes size)
    bool overlap_ = true;                                          // CPU and GPU at once on split expert layers
    int loop_draft_ = 0;                                           // set_loop_draft: passes a guess runs (0: all)
    bool hot_only_ = false;                                        // set_hot_only: only the experts in VRAM
