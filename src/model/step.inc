    // src/model/step.inc (inside class Model, S1): profiling, kv_span, the reused graph and kept plans (owner 1)
    struct { int graphs = 0; double tokens = 0, prep = 0, build = 0, alloc = 0, compute = 0, out = 0; } prof_;   // TIERLM_PROFILE
    struct { int calls = 0, rebuilt = 0; double inputs = 0, compute = 0, out = 0, splits = 0; } prof_mtp_;   // TIERLM_PROFILE: the draft block's one-token steps
    // Attention covers the cache in steps of 256 positions (the extra ones are masked out), so the graph keeps the
    // same shapes from one token to the next and the GPU can replay it (CUDA graphs) instead of launching each op.
    int kv_span(int n) const { const int s = (n + 255) / 256 * 256; return s < max_ctx_ ? s : (n > max_ctx_ ? n : max_ctx_); }
    // a reply's one-token graph, kept to run again (see step)
    struct ReuseKey {
        int n_kv = 0; bool routing = false; int n_logits = 0; bool qsa_long = false; bool hidden = false;
        int n_tok = 1, snapshots = 1; bool hot_only = false, qsa_gpu = false; int n_kv_swa = 0, loop_draft = 0;
        bool operator==(const ReuseKey& o) const {
            return loop_draft == o.loop_draft && n_kv == o.n_kv && n_kv_swa == o.n_kv_swa && routing == o.routing && n_logits == o.n_logits && qsa_long == o.qsa_long && hidden == o.hidden &&
                   n_tok == o.n_tok && snapshots == o.snapshots && hot_only == o.hot_only && qsa_gpu == o.qsa_gpu;
        }
    };
    Graph reuse_;
    ReuseKey reuse_key_;
    void drop_reuse();
    // Guessing ahead runs three kinds of graph in turn: the draft block for one token (once per guess), the model's
    // check of the guesses, and the draft block catching up. One scheduler holds one placed graph, so each of them
    // used to be built and placed again every time: about 4 ms of a 45 ms check on an RTX 5090, and the same again
    // over the draft block's steps. The check and the draft block's one-token step each get a scheduler of their
    // own (with its own working memory), so their graphs stay placed and are run again, like a reply's one-token
    // graph above. Only for models with a draft block, and when the check's memory is a small part of the card.
    // TIERLM_PLANS=0: as before.
    // Since 0.9.4 the check's graph is kept on the main scheduler instead (check_main_): that one holds the working
    // memory of a whole prompt batch, idle while a reply is written, so the check needs none of its own (695 MB for
    // Flash-Next on an RTX 5090: 330 more experts in VRAM) and a wider check costs no memory either. The draft
    // block's catching-up step (2 to 9 tokens), which used the main scheduler between checks, has its own small one.
    struct Plan { Graph g; ReuseKey key; ggml_backend_sched* sched = nullptr; std::vector<uint8_t> mem; };
    Plan check_, mtp1_, mtpk_;
