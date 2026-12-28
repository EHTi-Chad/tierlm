// tierlm engine: the prompt's NVFP4 experts on the RTX 50's own 4-bit tensor cores (gemm_nv4.cu). W4A4: the activations go to NVFP4 too,
// which costs accuracy; TIERLM_Q4X_PREFILL_NV4 (off by default) turns it on. Called through plain functions: the kernels exist for sm_120a only.
#pragma once
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

namespace tlm {

// a row of K activations as NVFP4: K / 64 blocks of 36 bytes (4 scales, 32 bytes of codes, in the file's order), then its f32 scale. With more than one term
// (kNv4Terms at most) a number is the sum of that many 4-bit ones: the second is what the first one's rounding left, the third what both did, each term's blocks
// after the one's before, one f32 scale at the end. The products are cheap enough (8 times f16's rate on paper) to be made once a term
constexpr int kNv4Terms = 3;
constexpr int nv4_row_bytes(int K, int terms = 1) { return terms * (K / 64 * 36) + 8; }

struct Nv4Args {
    const uint8_t * w, * w2; int64_t row_bytes, exp_bytes;      // weights as the file has them; w2: a second matrix of the same shape, or null
    int M, K;
    const uint8_t * x; int64_t x_stride; const int * in_idx;    // activations (nv4_row_bytes); packed column -> input column (null: the same)
    float * y, * y2; int64_t y_stride;
    float scale; const float * sc, * sc2;                       // the tensor's scale; the experts' own (or null)
    const int * t_exp, * t_p0, * t_n, * ntiles;                 // tiles of prefill_moe.cuh's plan
    int terms;                                                  // of x (1 to kNv4Terms)
};

bool nv4_can(int cc_major, int cc_minor);                       // is there code here for this card?
// tiles x bn columns (16, 32 or 64)
cudaError_t nv4_gemm(cudaStream_t s, bool pdl, int cc_major, int bn, int tiles, const Nv4Args & a);
// n rows of K floats -> NVFP4 rows. tries: how many scales a group of 16 tries, the least squared error kept (1: the usual one, max / 6)
cudaError_t nv4_quant(cudaStream_t s, bool pdl, int cc_major, const float * x, int64_t stride, int K, int n, uint8_t * out, int tries, int terms = 1);
// the same of silu(gate) x up, a row being [gate F][up F]
cudaError_t nv4_quant_swiglu(cudaStream_t s, bool pdl, int cc_major, const float * gu, int64_t stride, int F, int n, uint8_t * out, int tries, int terms = 1);

} // namespace tlm
