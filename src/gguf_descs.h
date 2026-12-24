// A model file's tensor list as ggml descriptors, for the parts of the app whose tensors are still ggml's (load.cpp,
// vision.cpp, encoder.cpp, model_map.cpp). Goes with them.
#pragma once
#include "ggml.h"
#include "gguf_read.h"

namespace tierlm::gg {

// Null: out of memory, or a tensor type or name ggml doesn't take. The caller frees it (ggml_free).
inline ggml_context* tensor_descs(const File* f) {
    const int64_t n = n_tensors(f);
    ggml_context* c = ggml_init({ (size_t)(n + 1) * ggml_tensor_overhead(), nullptr, /*no_alloc=*/true });
    if (!c) return nullptr;
    for (int64_t i = 0; i < n; ++i) {
        const int t = tensor_type(f, i);
        const std::string name = tensor_name(f, i);
        if (t < 0 || t >= GGML_TYPE_COUNT || ggml_type_size((ggml_type)t) == 0 || name.size() >= GGML_MAX_NAME) { ggml_free(c); return nullptr; }
        ggml_set_name(ggml_new_tensor(c, (ggml_type)t, tensor_dims(f, i), tensor_ne(f, i)), name.c_str());
    }
    return c;
}

}  // namespace tierlm::gg
