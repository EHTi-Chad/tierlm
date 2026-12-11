#pragma once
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
#include "ggml.h"
#include <cstdint>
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
    ggml_tensor *in_norm = nullptr, *post_norm = nullptr;
    ggml_tensor *wq = nullptr, *wk = nullptr, *wv = nullptr, *wo = nullptr, *q_norm = nullptr, *k_norm = nullptr;
    ggml_tensor *gate = nullptr, *up = nullptr, *down = nullptr;
    ggml_tensor *aconv_base = nullptr, *aconv_proj = nullptr, *mconv_base = nullptr, *mconv_proj = nullptr;
    ggml_tensor *k_ring = nullptr, *v_ring = nullptr;   // [head_dim * n_kv, window] f16: the context's keys and values
};
struct DflashWeights {
    ggml_tensor *fc = nullptr, *hidden_norm = nullptr, *norm = nullptr, *sel_proj = nullptr;
    std::vector<DflashLayer> layers;
};

// The context's keys and values for n new tokens: taps [n_taps * hidden, n] (the target's), pos [n] I32 (positions),
// cells [n] I64 (ring rows). Adds the writes to gf.
void dflash_ctx_nodes(ggml_context* c, ggml_cgraph* gf, const DflashWeights& w, const DflashConfig& cf,
                      ggml_tensor* taps, ggml_tensor* pos, ggml_tensor* cells);
// The block: emb [hidden, block] (the token chosen, then mask tokens), pos [block] I32, mask [window + block, block]
// F16 (0 = seen, -inf = not), giving the block's final hidden states [hidden, block].
ggml_tensor* dflash_block_nodes(ggml_context* c, const DflashWeights& w, const DflashConfig& cf,
                                ggml_tensor* emb, ggml_tensor* pos, ggml_tensor* mask);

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
