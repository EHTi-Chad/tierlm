    // src/model/step.inc (inside class Model, S1): profiling, kv_span, the reused graph and kept plans (owner 1)
    struct { int graphs = 0; double tokens = 0, prep = 0, build = 0, alloc = 0, compute = 0, out = 0; } prof_;   // TIERLM_PROFILE
    struct { int calls = 0, rebuilt = 0; double inputs = 0, compute = 0, out = 0, splits = 0; } prof_mtp_;   // TIERLM_PROFILE: the draft block's one-token steps
    // Attention covers the cache in steps of 256 positions (the extra ones are masked out), so the graph keeps the
    // same shapes from one token to the next and the GPU can replay it (CUDA graphs) instead of launching each op.
    int kv_span(int n) const { const int s = (n + 255) / 256 * 256; return s < max_ctx_ ? s : (n > max_ctx_ ? n : max_ctx_); }
