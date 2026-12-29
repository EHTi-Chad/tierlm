#pragma once
#include "tmem.h"
// DFlash 2 block drafters (0.9.11): a small model of its own that guesses a whole block of tokens in one pass.
//
// How it works (RadixArk's Qwen4-35B-A3B-Dflash2, the SGLang "DFlash2DraftModel" format):
//  - The drafter reads the target model's own hidden states from a few of its layers (the attention input of layers
//    target_layer_ids + 1, after the hyper-connection read), joined and squeezed to its width by `fc` and normed.
//    For every token the conversation has, those become keys and values in each drafter layer (its "context"),
//    the last `window` of them kept in a ring.
//  - To guess, it runs one block: the token just chosen, then block_size - 1 mask tokens, through its layers
//    (attention over the context and the block, causally; each attention and MLP input and output passes through a
//    short convolution along the block whose weights each token makes from itself).
//  - Each of the block's mask places gives top_k candidate tokens through the target model's own output layer, and a
//    small "candidate selector" scores how well each candidate follows the one before it (low-rank tables over the
//    vocabulary); walking the best path gives block_size - 1 guesses in one go.
//  - The target model checks the guesses in one pass, as with any guess; its hidden states for the kept tokens join
//    the drafter's context.
// Everything here is tierlm's own code, written from the published format (config.json and the tensors' names and
// shapes) and the description in the DFlash paper (arXiv 2602.06036).
#include <cstdint>
#include <cstdlib>
#include <string>
#include <vector>

namespace tierlm {

struct DflashConfig {
    int hidden = 2048, n_layer = 5, n_head = 16, n_kv = 2, head_dim = 128, ffn = 6144;
    int block = 8, window = 2048, conv_taps = 2, conv_group = 16, sel_rank = 256, sel_k = 16;
    int mask_id = -1;
    int vocab = 0;
    float eps = 1e-6f, rope_theta = 10000000.0f;
    std::vector<int> taps;              // the target's layer ids (their outputs = the next layer's input)
    // From a drafter's folder (config.json); throws with a message saying what's wrong.
    static DflashConfig from_json_file(const std::string& path);
};

// One safetensors file: its tensors' names, types, shapes (torch order) and byte offsets in the file.
struct SafeTensor { std::string name, dtype; std::vector<int64_t> shape; uint64_t offset = 0, bytes = 0; };
std::vector<SafeTensor> read_safetensors_header(const std::string& path);

struct DflashLayer {
    Tensor *in_norm = nullptr, *post_norm = nullptr;
    Tensor *wq = nullptr, *wk = nullptr, *wv = nullptr, *wo = nullptr, *q_norm = nullptr, *k_norm = nullptr;
    Tensor *gate = nullptr, *up = nullptr, *down = nullptr;
    Tensor *aconv_base = nullptr, *aconv_proj = nullptr, *mconv_base = nullptr, *mconv_proj = nullptr;
};
struct DflashWeights {
    Tensor *fc = nullptr, *hidden_norm = nullptr, *norm = nullptr, *sel_proj = nullptr;
    std::vector<DflashLayer> layers;
};

// TIERLM_DFL_TEMP: a sampled guess is drawn at this temperature (0.05 to 1; default 0.4; 1: as until Dec 28). The keep test uses the
// chances it was drawn with, so replies are as exact at any of them; at 0.4 more guesses are kept (rebuild/results/5080-2026-12-28-replies).
inline float dflash_temp() {
    static const float t = [] { const char* e = std::getenv("TIERLM_DFL_TEMP"); const double v = e ? std::atof(e) : 0.4; return (float)(v >= 0.05 && v <= 1.0 ? v : 1.0); }();
    return t;
}

// The candidate selector's tables (on the CPU, BF16 rows straight from the file): [vocab, rank] each.
struct DflashSelector {
    const uint16_t* pred = nullptr;     // predecessor codebook
    const uint16_t* succ = nullptr;     // successor codebook
    int rank = 0, k = 0;
    // The path through the candidates: ids/unary [slots x k], proj [slots x rank] (the selector's projection of each
    // slot's hidden state), anchor = the token before slot 0. temperature 0: the best edge each time; otherwise drawn
    // with uniforms (one per slot). Returns the tokens; q (if not null) gets each slot's probabilities over its k
    // candidates (temperature 1 when greedy, for how sure the guess is), chosen[slot] its index.
    std::vector<int32_t> walk(const int32_t* ids, const float* unary, const float* proj, int slots, int32_t anchor,
                              float temperature, const float* uniforms, std::vector<float>* q, std::vector<int>* chosen) const;
};

}
