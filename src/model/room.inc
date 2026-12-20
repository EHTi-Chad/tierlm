    // src/model/room.inc (inside class Model, S1): the VRAM room watch, and adapt_hot's staging buffers (owner 2; staging 7)
    void check_room(int n_tok);                  // after a long prompt's step: is the card nearly full? (see vram_short_mb)
    std::string note_path_, note_key_;           // where load noted the VRAM kept free, and this kind's line
    int vram_short_mb_ = 0;
    // (0.9.13) A VRAM limit as a card of that size: the card's free memory beyond the limit, at placement, which the
    // room checks (room_start, check_room) leave out, and the limit itself (0: none). See limit_like_card.
    int limit_hide_mb_ = 0, limit_mb_ = 0;
    bool room_done_ = false, room_told_ = false; // (check_room: acted on, and said, once a load)
    bool room_others_told_ = false;              // (check_room: other programs filling the card, said once a load)
    bool room_warm_ = false;                     // (check_room: this is load's made-up step)
    // What other programs hold of the card, so their VRAM isn't taken for this model's working memory (see
    // check_room): the card's used memory less this program's own (process_vram_bytes), where the system says.
    void room_start(int need_mb, bool lower_ok); // (load: once everything is on the card)
    bool room_others(int& others_mb) const;      // (what other programs hold now; false: not known here)
    bool room_own_ok_ = false;                   // this program's own share of the card is known
    int room_others0_mb_ = 0;                    // what other programs held when the load finished
    int room_unfilled_mb_ = 0;                   // VRAM the placement left unused (a whole layer didn't fit in it)
    int note_need_mb_ = 0;                       // what load measured this model to need free, before any "min" note
    bool room_lower_ok_ = false, room_lowered_ = false;   // (a "min" note may be lowered; was, this load)
    std::vector<char> swap_buf_;                 // (adapt_hot: the incoming experts on their way, without a pinned one)
    ggml_backend_buffer* swap_pin_ = nullptr;    // (adapt_hot: the same in pinned memory, see there)
    size_t swap_pin_cap_ = 0;
    std::vector<uint32_t> map_stage_;            // (adapt_hot: the VRAM maps' new entries on their way)
    double live_step_ms_ = 0, live_ms_per_mb_ = 0;   // (adapt_hot: a step's time, and moving's cost per MB, both averaged)
    std::chrono::steady_clock::time_point live_last_{};
    size_t live_credit_ = 0;                     // (adapt_hot: moving budget left unused by earlier steps)
