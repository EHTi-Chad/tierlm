    // src/model/build.inc (inside class Model, S1): the declarations of a step (owners 9 and 1)
    Model() = default;
    // A batch's tokens, conversation by conversation (contiguous): n tokens of conversation seq.
    struct SeqGroup { int seq, n; };
    std::vector<float> eval_batch(const int32_t* ids, int n_tok, int n_threads, std::vector<int32_t>* routing);
    // One step: n_tok tokens of conversation 0 (groups null), or of the conversations in groups. Throws when the engine can't take it.
    EvalOut step(const int32_t* ids, int n_tok, int n_threads, int n_logits, bool want_hidden, int snapshots,
                 std::vector<int32_t>* routing, const std::vector<SeqGroup>* groups);
