    // src/model/qsa.inc (inside class Model, S1): QSA host state (owner 4)
    std::vector<QsaLayer> qsa_;
    bool qsa_kc_ok_ = true;                      // qsa_kc holds every position's key (false after a restore until qsa_upload)
    // qsa_kc holds the key of every whole block of conversation 0 in the block's last row. The GPU's mask-making steps
    // keep it so; after any other step (within the budget, with an image, several conversations) or a restore the
    // keys are sent again from the host's copy before the next one (qsa_upload_blocks).
    bool qsa_bk_ok_ = false;
    void qsa_upload_blocks();
    void qsa_make_blocks();
    int expect_tokens_ = 0;                      // (the prompt being read ends here: the keys' memory is taken once)
    void qsa_upload();                           // the CPU's copy of conversation 0's indexer keys into qsa_kc (after a restore)
