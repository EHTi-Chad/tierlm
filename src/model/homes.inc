    // src/model/homes.inc (inside class Model, S1): layers, the MTP block, where each layer's context memory lives (owner 2)
    std::vector<Layer> layers_;
    std::unique_ptr<Layer> mtp_;                 // the MTP draft block, when loaded
    std::vector<bool> layer_kv_gpu_;             // per layer: KV cache in VRAM
    uint64_t kv_streamed_bytes_ = 0;              // split context memory: the keys and values streamed from RAM
    std::string kv_split_why_;                    // the split context memory's choice for this load, in plain words (the page)
    bool kv_stream_ = false;                     // TIERLM_KV_STREAM: those keys and values copied to the card each step
    int kv_layers_out_ = 0;                      // whole layers' keys and values in RAM, read there by the card
    std::vector<bool> kv_ram_;                   // per layer: keys and values in RAM, the layer on the card (TIERLM_KV_RAM)
    std::vector<int> layer_dev_;                 // per layer: the GPU (index into gpus_) holding its KV cache, or -1 for RAM
