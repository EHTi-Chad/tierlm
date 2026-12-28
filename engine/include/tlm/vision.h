// A picture read on the card by our own kernels (engine/kernels/vision.cuh, engine/core/vision_gpu.cu). The weights stay in the PC's RAM and
// stream through two small places on the card, one block of the transformer in each, so a card filled by a chat model reads pictures too.
#pragma once
#include <cstddef>
#include <cstdint>
#include <vector>

#include "status.h"

namespace tlm {

// Matrices: f16, rows together (as in the file). Everything in RAM, best page-locked. Biases may be null.
struct VisBlock {
    const uint16_t * qkv, * out, * up, * down;
    const float * ln1, * ln1_b, * qkv_b, * out_b, * ln2, * ln2_b, * up_b, * down_b;
};
struct VisModel {
    int E = 0, H = 0, FF = 0, in = 0, out = 0, merge = 2, positions = 0;     // in: numbers a patch; out: the chat model's width
    float eps = 1e-6f, rope_base = 10000.0f;
    const uint16_t * patch = nullptr; const float * patch_b = nullptr;        // [E][in]
    const float * pos = nullptr;                                             // [positions][E]
    std::vector<VisBlock> blocks;
    const float * post = nullptr, * post_b = nullptr;
    const uint16_t * mm0 = nullptr, * mm2 = nullptr; const float * mm0_b = nullptr, * mm2_b = nullptr;
};
// N patches: [N][in] numbers, their row and column, and 4 rows of the position table with a weight each ([4][N]).
struct VisPicture { int N = 0; const float * patches = nullptr; const int * rows = nullptr, * cols = nullptr, * tap_idx = nullptr; const float * tap_w = nullptr; };

bool vision_fits(const VisModel & m);                    // the shapes our kernels take
size_t vision_need(const VisModel & m, int N);           // the card's memory a picture takes while it is read
// out: [N / merge^2][m.out]. OutOfMemory: the card has no room for it (nothing is left on it). Waits until the picture is read.
Status vision_read(int device, const VisModel & m, const VisPicture & p, float * out);

} // namespace tlm
