// src/model/internal.h: helpers shared by more than one of src/model/*.cpp (S0, rebuild/contracts/SPLIT_PLAN.md).
// Only those files include it.
#pragma once
#include "model.h"
#include "ggml.h"
#include <cstdint>
#include <cstring>

// (0.9.12) ggml's CUDA engine, built for NVIDIA ("CUDA0") or for AMD with ROCm/HIP ("ROCm0"): the same code, so the
// same paths in tierlm (pinned weights, streaming, the fused kernels, graphs)
static inline bool cuda_like(const char* name) {
    return name && (std::strncmp(name, "CUDA", 4) == 0 || std::strncmp(name, "ROCm", 4) == 0);
}

namespace tierlm {

static constexpr int kGraphSize = 16384;

// expert ids as ggml custom ops (ffn.cpp; also used by load.cpp)
void distinct_ids(ggml_tensor* dst, const ggml_tensor* a, int ith, int nth, void* userdata);
void skip_zero_ids(ggml_tensor* dst, const ggml_tensor* a, int ith, int nth, void* userdata);
// stream mixers and helpers (build.cpp; also used by load.cpp and mtp.cpp)
ggml_tensor* hc_inject(ggml_context* c, ggml_tensor* X, ggml_tensor* y, ggml_tensor* inj, int HC, int E, int64_t n_tok);
ggml_tensor* whole(ggml_context* c, ggml_tensor* t);
ggml_tensor* hc_norm(ggml_context* c, ggml_cgraph* gf, ggml_tensor* t, ggml_tensor* w, int E, int HC, int64_t T, float eps);
ggml_tensor* hc_read(ggml_context* c, ggml_tensor* xn, ggml_tensor* down, ggml_tensor* up, ggml_tensor* injw,
                     ggml_tensor** inj, ggml_tensor* di, int HC, int E, int64_t n_tok, bool strided_ok, ggml_cgraph* gf = nullptr,
                     bool pre = false);

} // namespace tierlm
