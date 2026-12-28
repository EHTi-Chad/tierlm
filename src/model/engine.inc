    // src/model/engine.inc (inside class Model, S1): drafting state and the engine's handles (owner 4)
    int draft_pos_ = -1;                                           // draft_mark: where the conversation was
    std::vector<std::pair<Tensor*, Tensor*>> draft_keep_; // (a running memory, its copy)
    std::vector<int> draft_pass_;                                  // (the loop pass each belongs to: 0 outside a loop)
    int draft_passes_ = 1;                                         // draft_mark: the passes the guesses run
    std::unique_ptr<TensorTab> draft_tab_;                         // (the copies' entries)
    std::vector<Mem*> draft_buf_;
    float cold_skip_ = 0.0f;                                       // TIERLM_COLD_SKIP (see the split expert layers)
    std::vector<Snapshot> ckpts_;                                  // (see checkpoint) in order of position
    void engine_threads(int n);                                    // the panel's CPU threads, for the part in RAM
    void profile_step(int n_tok, double prep_ms, double compute_ms, double out_ms, double build_ms = 0, double alloc_ms = 0);
    bool hc_pre_ = false;                        // the stream mixers' norm weights hold their 1/HC (see load; hc_read)
    // (engine, see model_engine.cpp) the new engine's handle, for replies' one-token steps
    void* tlm_ = nullptr;
    bool tlm_on_ = true, tlm_tried_ = false, tlm_bk_ok_ = false;   // (bk: the QSA block keys in the GPU's cache are the engine's)
    bool mtp_off_ = false, dfl_off_ = false;     // the MTP block, the drafter: loaded, but the engine can't run it (no guessing with it)
    std::string tlm_why_;                        // why it isn't used (said once)
    // Qwen4 with experts in RAM and its prompt reader on: the VRAM (MB) kept for the reader's memory, which is made with the engine. 0: not used
    int prompt_room_mb_ = 0;
    int prompt_most_ = 0;                        // tokens a prompt is read at once (0: 2,048), smaller on a small card: TIERLM_Q4X_PREFILL_FIT
    // Qwen4's family: long prompts in pieces of 4,096 or 8,192 tokens (TIERLM_Q4X_PREFILL_PIECE), as many as this card has room for, settled at load.
    // 0: not asked for, or no room: as prompt_most_ says
    int prompt_piece_ = 0;
    int prompt_piece_want(int batch) const;
    int prompt_room_want() const;
    // The prompt reader's memory lent to experts between prompts (Chad's 3070 laptop, Dec 27; TIERLM_PROMPT_LEND=0: off): an address range the engine
    // knows, memory behind it only while a prompt is read. It comes from what lent experts hold (the last ones lent go), and they come back
    // with the reply, so it costs replies little. No room (a small card, a conversation that fills its context memory): that prompt 16 tokens at a time.
    bool prompt_lend_ = false, prompt_none_ = false;   // (none: no room for it at all, decided at load)
    Mem* prompt_mem_ = nullptr;
    int prompt_kept_mb_ = 0;                     // room the load kept for it (lent experts have it between prompts)
    size_t prompt_mapped_ = 0;                   // its bytes while mapped
    int prompt_step_ = -1;                       // the largest piece size tried since it was last given back (an index into engine_steps), -1: none
    int engine_steps(int* n, size_t* bytes, int most) const;       // Engine::prefill_steps, prefill_use
    bool engine_use_piece(int n);
    int prompt_lend_min_ = 64;                   // prompts longer than this take it
    int prompt_room_kept() const { return prompt_lend_ ? 0 : prompt_room_mb_; }
    void* prompt_range(size_t bytes);            // (the engine asks when it is made)
    void prompt_mem_step(int n_tok);             // before a step: mapped for a prompt, given back for a reply
    void prompt_mem_give();
    bool prompt_mem_ready() const { return !prompt_mem_ || prompt_mapped_ > 0; }
    bool experts_all_on_card() const { for (const Layer& y : layers_) if (y.up_xh || (y.up_x && y.up_x->buffer && tmem::place_is_host(y.up_x->buffer))) return false; return true; }
    // a dense model with feed-forward parts in RAM or on the drive: its prompts stream them over the bus (q4x_prefill_dense.inc), so many tokens at once
    bool dense_in_ram() const { return hp_.dense_reader() && place_.cpu_weights + place_.ssd_weights > ram_table_bytes() && place_.ffn_gpu < hp_.n_layer; }
    int dense_piece() const;
    bool prompt_whole_ = false;                  // the last step was a prompt the engine read at once (its picks: prompt_picks_)
    // A model with a RAM pool: its prompts read at once too, the experts copied from the pool or the drive (RamPool::fetch), when the pool
    // holds nearly all of them. With many left on the drive the reader's memory costs replies more than prompts gain (sec_pool in load.cpp).
    // TIERLM_POOL_PREFILL=0: always 16 tokens at a time; =1: always at once
    bool pool_blocks_reader() const { return pool_ && !pool_->prompts_at_once; }
    // Several conversations (connections) on the new engine: Qwen3.5 to 3.8, Qwen4 and NemoChonk; the others take one at a time.
    static bool own_conns(const std::string& arch, int parallel) {
        return parallel <= 1 || (parallel <= 64 && (arch == "qwen4exp" || arch == "nemochonk" || arch == "qwen35" || arch == "qwen35moe" || arch == "qwen3next" || arch == "sensenova_loop"));
    }
    bool engine_shared(const int32_t* ids, int n_tok, const std::vector<SeqGroup>& groups, EvalOut& res);   // a step of several conversations
    int engine_mb_ = 0;                          // what the engine took of the card when it was made at load, MB
    bool engine_at_load();                       // makes it; false: it can't take this model (tlm_why_ says why)
    // Are the readers that take a prompt at once on for this model? On unless TIERLM_Q4X_PREFILL=0 (every family that has one) or
    // TIERLM_NC_PREFILL=0 (NemoChonk's alone, whatever the other says).
    static bool prompt_switch(bool nemochonk) {
        const char* n = nemochonk ? std::getenv("TIERLM_NC_PREFILL") : nullptr;
        const char* e = n && *n ? n : std::getenv("TIERLM_Q4X_PREFILL");
        return !(e && e[0] == '0');
    }
    bool tlm_v2_ = false;                        // on
    void* (*tlm_create_)(int, const void*, char*, size_t) = nullptr;
    int (*tlm_step_)(void*, const float*, const float*, int, float*, float*) = nullptr;
    const char* (*tlm_err_)(void*) = nullptr;
    void (*tlm_free_)(void*) = nullptr;
    std::vector<float> tlm_idx_, tlm_embd_, tlm_ple_;
    bool engine_step(const int32_t* ids, int n_tok, int pos, int cell, int seq, bool image, int snapshots, bool want_hidden,
                     int n_logits, const void* groups, EvalOut& res);
    bool engine_make();
    std::vector<int32_t> prompt_extra_;           // (the same prompt: a loop's later passes, as extra_picks_)
    std::vector<int32_t> prompt_picks_;           // (a prompt read in windows: every window's picks, [token][layer][pick])
    bool engine_picks(int n_tok, std::vector<int32_t>& routing);   // the engine's last step's expert picks, as a graph's routing is laid out
    std::string engine_nc_model();
    std::string engine_gpo_model();
    std::string engine_d4_model();
    std::string engine_nm_model();
    std::string engine_ink_model();
    std::string engine_latent_experts(int i, void* layer, int NE);   // (layer: the engine's, tlm::q4x::Layer)
    std::string engine_g4_model();
    void engine_g4_rows(const int32_t* ids, int n, float* out);   // Gemma 4 E2B / E4B: the tokens' rows of the per-layer table               // (NemoChonk's weights for the engine; "": done, else why not)
    void engine_free();
    // windows of 2-16 tokens: a check of guesses (undoable, accept() keeps n_keep) or a plain window
    int (*tlm_window_)(void*, int, const float*, const float*, int, int, float*, float*) = nullptr;
    int (*tlm_accept_)(void*, int) = nullptr;
    int tlm_pending_n_ = 0;                      // tokens of the engine's last undoable window (0: none pending)
    int (*tlm_mtp_)(void*, int, int, const float*, const float*, float*, int32_t*, float*, float*) = nullptr;
    int (*tlm_mtpk_)(void*, int, int, const float*, const float*, int32_t*, float*) = nullptr;
    int (*tlm_short_add_)(void*, const int32_t*, int) = nullptr;
    void (*tlm_short_stats_)(void*, long*, long*, long*) = nullptr;
    size_t tlm_short_seen_ = 0;                  // conversation tokens already offered to the draft vocabulary
    // the DFlash drafter on the engine (TIERLM_Q4X_DFLASH=0: off); false: not taken
    int (*tlm_dfl_ctx_)(void*, const float*, int, int) = nullptr;
    int (*tlm_dfl_forget_)(void*, int) = nullptr;
    int (*tlm_dfl_guess_)(void*, int32_t, int, const float*, int32_t*, float*, int32_t*, float*) = nullptr;
    int (*tlm_dfl_last_)(void*, float*, float*) = nullptr;
    int (*tlm_dfl_take_)(void*, int, int) = nullptr;
    int (*tlm_dfl_ahead_)(void*, int32_t, int, const float*) = nullptr;
    struct DflAhead { bool on = false, sample = false; int32_t anchor = -1; int pos = -1; std::mt19937* rng = nullptr; std::mt19937 before, after; std::vector<float> u; };
    DflAhead dfl_ah_;                            // the guess started ahead (engine_dflash_ahead)
    bool dflash_offer(int32_t anchor);
    std::vector<int32_t> ngram_first_ids_;       // the n-gram rows read while the card guessed (engine_ngram_first)
    std::vector<float> ngram_first_;
    void engine_ngram_read(const int32_t* ids, int n, float* out) const;
    void engine_ngram_first(int32_t anchor, int pos);
    bool tlm_taps_keep_ = false;                 // the next step's taps stay on the card for the drafter (not copied out)
    int tlm_taps_n_ = 0, tlm_taps_pos_ = -1;     // the last step's taps on the card: rows, first position
    long tlm_dfl_card_ = 0;                      // (TIERLM_Q4X_DFLASH_CHECK) context updates taken from the card's taps
    long tlm_dfl_walks_ = 0, tlm_dfl_walk_same_ = 0;   // (TIERLM_Q4X_DFLASH_CHECK) walks the host's walk agreed with
    // (TIERLM_ENGINE=2, TIERLM_Q4X_PREFILL=1) prompts of 17+ tokens read at once by the engine (engine_window takes them)
    int (*tlm_prefill_)(void*, int, int, const float*, const float*, int, float*, float*, float*, float*) = nullptr;
    int (*tlm_prefill_max_)(void*) = nullptr;
    bool (*tlm_prefill_ok_)(void*, int, int, int) = nullptr;
    void engine_ramx_sync();                     // experts in RAM: the engine follows their moves
    void engine_ngram_ahead(const std::vector<int32_t>& rows);   // the n-gram table on the drive: these rows read together
    bool engine_dflash_context(const float* taps, int n_tok, int pos0);
    bool engine_dflash_forget(int from);
    bool engine_dflash_guess(int32_t anchor, int pos, bool sample, std::mt19937* rng, DflashGuess& out);
    bool engine_takes_windows();
    bool engine_takes_prompts();                 // (TIERLM_Q4X_PREFILL=1) prompts of 17+ tokens may go to engine_step
    bool engine_reads_prompt(int n, int pos, int n_logits) const;   // (Qwen4, experts in RAM) this prompt will be read at once by the engine
    bool engine_reads_short(int n, bool image) const;   // (a short text prompt, or a picture, goes to the new engine, in windows of 16)
    void engine_rope_at(int pos, int n);              // (the rotary positions of the next engine call: past a picture they aren't the cells)
    const std::vector<std::array<int, 3>>* step_rope_ = nullptr;   // (this step's own, from cell step_rope_pos_ on)
    int step_rope_pos_ = 0;
    // checks accepted on the card: armed by the Speculator for one check (its settings and lists);
    // engine_window then runs the engine's check (window + accept + the state's advance) and keeps only the report
    int (*tlm_check_)(void*, int, int, const int32_t*, const float*, const float*, const CardCheck*, int32_t*, int*, int*,
                      float*, float*, float*) = nullptr;
    int (*tlm_mtpd_)(void*, int, const float*, const float*, float*, const CardCheck*, Weights*) = nullptr;
    bool tlm_chk_armed_ = false, tlm_chk_done_ = false, tlm_pending_committed_ = false;
    CardCheck tlm_chk_;
    std::vector<int32_t> tlm_chk_prod_;
    int tlm_chk_keep_ = 0;
    // the MTP draft block on the engine; false: not taken (mtp_eval's graph runs it)
    bool engine_mtp(const int32_t* ids, const float* h, int n_tok, int pos0, std::vector<float>* h_out, int want, void* pick,
                    std::vector<float>& logits);
    void engine_embd_rows(const int32_t* ids, int n, float* out);                 // windows (and hidden-state steps) may go to engine_step
    bool engine_window(const int32_t* ids, int n_tok, int pos, int snapshots, int n_logits, bool want_hidden, EvalOut& res, int before = 0);
