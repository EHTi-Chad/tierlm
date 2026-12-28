// An embedding model (BERT, nomic-embed) on the card by our own kernels (engine/kernels/vision.cuh, engine/core/embed_gpu.inc): the whole text at
// once, every token sees every other. The weights stay on the card.
#pragma once
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include "status.h"

namespace tlm {

// Matrices: f16, rows together. Biases and gate may be null. Norms come after each half of a block.
struct EmbBlock {
    const uint16_t * qkv, * out, * up, * gate, * down;                       // [3E][E] (q, k, v), [E][E], [F][E], [F][E], [E][F]
    const float * qkv_b, * out_b, * up_b, * down_b, * ln1, * ln1_b, * ln2, * ln2_b;
};
struct EmbModel {
    int E = 0, H = 0, FF = 0;
    float eps = 1e-12f, rope_base = 0;                                       // 0: no rotary positions
    const float * ln = nullptr, * ln_b = nullptr;                            // the first norm, over the token rows
    std::vector<EmbBlock> blocks;
};

class Embedder {                                                             // one text at a time (the caller takes turns)
public:
    virtual ~Embedder() = default;
    // rows: [N][E], the tokens' rows with types and learned positions added. out: [N][E]. Waits for it.
    virtual Status run(const float * rows, int N, float * out) = 0;
    virtual void threads(int) {}                                             // the processor's: how many threads to use
};
bool embed_fits(const EmbModel & m);                                         // the shapes our kernels take
size_t embed_need(const EmbModel & m, int N);                                // the card's memory, texts of up to N tokens
Status embed_open(int device, const EmbModel & m, int N, std::unique_ptr<Embedder> & out);     // copies the weights to the card

// The same on the processor (engine/cpu/embed_cpu.cpp). A matrix keeps the file's block type when embed_cpu_type says so, else floats (type 0).
struct EmbCpuMat { std::vector<uint8_t> data; int type = 0; size_t rs = 0; int rows = 0; std::vector<float> bias; };
struct EmbCpuBlock {
    std::vector<EmbCpuMat> qkv;                                              // joined, or q, k and v
    EmbCpuMat out, up, gate, down;                                           // gate: may be empty
    std::vector<float> ln1, ln1_b, ln2, ln2_b;
};
struct EmbCpuModel {
    int E = 0, H = 0, FF = 0;
    float eps = 1e-12f, rope_base = 0;
    std::vector<float> ln, ln_b;
    std::vector<EmbCpuBlock> blocks;
};
bool embed_cpu_type(int type, int n);                                        // rows of n numbers of this block type can be used as they are
Status embed_open_cpu(EmbCpuModel && m, std::unique_ptr<Embedder> & out);

} // namespace tlm
