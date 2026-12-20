    // src/model/qsa.inc (inside class Model, S1): QSA host state (owner 4)
    std::vector<QsaLayer> qsa_;
    std::vector<QsaCall> qsa_calls_;            // the mask-making op's userdata, one per indexed layer
    QsaBatch qsa_batch_;
    bool qsa_long_ = false;                      // this step has a query past the budget: build the sparse masks
    bool qsa_kc_ok_ = true;                      // qsa_kc holds every position's key (false after a restore until qsa_upload)
    // qsa_kc holds the key of every whole block of conversation 0 in the block's last row. The GPU's mask-making steps
    // keep it so; after any other step (within the budget, with an image, several conversations) or a restore the
    // keys are sent again from the host's copy before the next one (qsa_upload_blocks).
    bool qsa_bk_ok_ = false;
    void qsa_upload_blocks();
    void qsa_make_blocks();
    bool qsa_gpu_ = false;                       // ... made by the graph (on the layer's device), not on the CPU (see qsa_mask_gpu)
    ggml_tensor* qsa_mask_gpu(ggml_context* c, Graph& g, const Layer& L, ggml_tensor* kc, ggml_tensor* qr, ggml_tensor* mask, int n_tok);
    void qsa_upload();                           // the CPU's copy of conversation 0's indexer keys into qsa_kc (after a restore)
