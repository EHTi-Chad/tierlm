    // src/model/drafting.inc (inside class Model, S1): the DFlash drafter; step output, check widths, drafting modes (owner 6; read_out/plans 1)
    // A DFlash drafter: its weights (in wt_, "dflash." + the file's names; its large BF16 matrices as Q8_0, made as the loader reads the
    // file) and the selector's tables (read from the file where it lies).
    struct Dflash {
        std::string dir, file;
        DflashConfig cf;
        DflashWeights w;
        DflashSelector sel;
        std::unique_ptr<MappedFile> map;          // the file, for the selector's tables
        std::vector<int> tap_slot;                // per model layer: which tap its attention input is (-1: none)
        double guess_ms = 0, ctx_ms = 0; int guesses = 0;   // (TIERLM_PROFILE)
    };
    std::unique_ptr<Dflash> dfl_;
    int check_width_ = 5;                                          // tokens in a check of guesses at most (see check_width)
    int loop_draft_ = 0;                                           // set_loop_draft: passes a guess runs (0: all)
    bool hot_only_ = false;                                        // set_hot_only: only the experts in VRAM
