#include <algorithm>
#include "model_map.h"
#include "gguf_split.h"
#include "gguf_read.h"
#include <cstdlib>
#include <stdexcept>

namespace tierlm {

const char* role_name(Role r) {
    switch (r) {
        case Role::Embedding:    return "embedding";
        case Role::Output:       return "output";
        case Role::Attention:    return "attention";
        case Role::Norm:         return "norm";
        case Role::DenseFFN:     return "dense_ffn";
        case Role::Experts:      return "experts";
        case Role::SharedExpert: return "shared_expert";
        case Role::Router:       return "router";
        default:                 return "other";
    }
}

static Role classify(const std::string& n) {
    auto has = [&](const char* s) { return n.find(s) != std::string::npos; };
    if (has("token_embd"))                       return Role::Embedding;
    if (has("norm"))                             return Role::Norm;
    if (n.rfind("output", 0) == 0)               return Role::Output;
    if (has("ffn_gate_inp"))                     return Role::Router;
    if (has("_shexp"))                           return Role::SharedExpert;
    if (has("_exps"))                            return Role::Experts;
    if (has("attn_"))                            return Role::Attention;
    if (has("ffn_"))                             return Role::DenseFFN;
    return Role::Other;
}

static int get_u32(gg::File* g, const std::string& key) {
    int64_t id = gg::find_key(g, key.c_str());
    if (id >= 0 && gg::kv_type(g, id) == gg::Arr &&            // a number per layer (Nemotron): the largest
        (gg::arr_type(g, id) == gg::I32 || gg::arr_type(g, id) == gg::U32)) {
        int mx = 0;
        const int32_t* d = (const int32_t*)gg::arr_data(g, id);
        for (size_t i = 0; i < gg::arr_len(g, id); ++i) mx = std::max(mx, (int)d[i]);
        return mx;
    }
    if (id < 0 || gg::kv_type(g, id) != gg::U32) return 0;
    return (int) gg::val_u32(g, id);
}

ModelMap load_model_map(const std::string& path) {
    gg::File* g = gg::open(path);
    if (!g) throw std::runtime_error("failed to read GGUF: " + path);

    ModelMap m;
    m.path = path;
    int64_t aid = gg::find_key(g, "general.architecture");
    if (aid >= 0 && gg::kv_type(g, aid) == gg::Str) m.arch = gg::val_str(g, aid);
    m.n_layers       = get_u32(g, m.arch + ".block_count");
    m.n_experts      = get_u32(g, m.arch + ".expert_count");
    m.n_experts_used = get_u32(g, m.arch + ".expert_used_count");

    // Tensors can be spread over several files (a split model); part 1 holds the settings read above.
    const SplitInfo split = gguf_split_info(path);
    if (!split.missing.empty()) { gg::close(g); throw std::runtime_error("missing part: " + split.missing); }
    m.parts = split.count;
    for (int part = 0; part < split.count; ++part) {
        gg::File* gp = g;
        if (part > 0) {
            gp = gg::open(split.paths[part]);
            if (!gp) { gg::close(g); throw std::runtime_error("failed to read GGUF: " + split.paths[part]); }
        }
        const size_t data_off = gg::data_offset(gp);
        const int64_t n = gg::n_tensors(gp);
        for (int64_t i = 0; i < n; ++i) {
            TensorInfo t;
            t.name   = gg::tensor_name(gp, i);
            t.type   = gg::tensor_type_name(gp, i);
            t.bytes  = gg::tensor_size(gp, i);
            t.offset = data_off + gg::tensor_offset(gp, i);
            t.part   = part;
            t.role   = classify(t.name);
            if (t.name.rfind("blk.", 0) == 0) t.layer = std::atoi(t.name.c_str() + 4);
            for (int d = 0; d < gg::tensor_dims(gp, i); ++d) t.shape.push_back(gg::tensor_ne(gp, i)[d]);
            m.total_bytes += t.bytes;
            m.tensors.push_back(std::move(t));
        }
        if (part > 0) gg::close(gp);
    }
    gg::close(g);
    return m;
}

}
