#include "dflash.h"
#include "json.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>

namespace tierlm {

using json = nlohmann::json;

static std::string read_text(const std::string& path) {
    std::ifstream f(std::filesystem::u8path(path), std::ios::binary);
    if (!f) throw std::runtime_error("can't read " + path);
    return std::string((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}

DflashConfig DflashConfig::from_json_file(const std::string& path) {
    const json j = json::parse(read_text(path));
    DflashConfig cf;
    auto num = [&](const json& o, const char* key, auto& out) {
        if (o.contains(key) && o[key].is_number()) out = o[key].get<std::remove_reference_t<decltype(out)>>();
    };
    num(j, "hidden_size", cf.hidden);
    num(j, "num_hidden_layers", cf.n_layer);
    num(j, "num_attention_heads", cf.n_head);
    num(j, "num_key_value_heads", cf.n_kv);
    num(j, "head_dim", cf.head_dim);
    num(j, "intermediate_size", cf.ffn);
    num(j, "vocab_size", cf.vocab);
    num(j, "rms_norm_eps", cf.eps);
    num(j, "rope_theta", cf.rope_theta);
    num(j, "sliding_window", cf.window);
    num(j, "block_size", cf.block);
    if (!j.contains("dflash_config") || !j["dflash_config"].is_object()) throw std::runtime_error("not a DFlash drafter: config.json has no dflash_config");
    const json& d = j["dflash_config"];
    num(d, "block_size", cf.block);
    num(d, "mask_token_id", cf.mask_id);
    num(d, "conv_kernel_size", cf.conv_taps);
    num(d, "conv_group_size", cf.conv_group);
    num(d, "selector_rank", cf.sel_rank);
    num(d, "selector_top_k", cf.sel_k);
    if (d.contains("target_layer_ids") && d["target_layer_ids"].is_array())
        for (const auto& v : d["target_layer_ids"]) cf.taps.push_back(v.get<int>());
    // What this code does: DFlash 2 (block drafting, convolutions, candidate selector), GQA attention, plain RMS norms.
    auto refuse = [&](bool bad, const std::string& what) { if (bad) throw std::runtime_error("this DFlash drafter " + what + ", which tierlm doesn't support yet"); };
    refuse(cf.taps.empty(), "names no target layers");
    refuse(cf.mask_id < 0, "has no mask token");
    refuse(cf.sel_rank <= 0 || cf.sel_k <= 0, "has no candidate selector (DFlash 1)");
    refuse(cf.conv_taps < 1 || cf.hidden % std::max(1, cf.conv_group) != 0, "has a convolution of another shape");
    refuse(j.value("use_gemma_norm", false), "uses Gemma norms");
    refuse(d.contains("attention_mode") && d["attention_mode"].is_string() && d["attention_mode"] != "gqa", "uses another kind of attention");
    refuse(d.contains("final_logit_softcapping") && !d["final_logit_softcapping"].is_null(), "caps its logits");
    refuse(d.contains("output_multiplier") && d["output_multiplier"].is_number() && d["output_multiplier"].get<double>() != 1.0, "scales its logits");
    refuse(cf.n_head % std::max(1, cf.n_kv) != 0, "has heads that don't divide");
    return cf;
}

std::vector<SafeTensor> read_safetensors_header(const std::string& path) {
    std::ifstream f(std::filesystem::u8path(path), std::ios::binary);
    if (!f) throw std::runtime_error("can't read " + path);
    uint64_t n = 0;
    f.read(reinterpret_cast<char*>(&n), 8);
    if (!f || n == 0 || n > (64u << 20)) throw std::runtime_error(path + " is not a safetensors file");
    std::string hdr(n, '\0');
    f.read(hdr.data(), (std::streamsize)n);
    if (!f) throw std::runtime_error(path + ": its header is cut short");
    f.seekg(0, std::ios::end);
    const uint64_t file_size = (uint64_t)f.tellg();
    const json j = json::parse(hdr);
    std::vector<SafeTensor> out;
    for (auto it = j.begin(); it != j.end(); ++it) {
        if (it.key() == "__metadata__") continue;
        const json& t = it.value();
        SafeTensor s;
        s.name = it.key();
        s.dtype = t.at("dtype").get<std::string>();
        for (const auto& v : t.at("shape")) s.shape.push_back(v.get<int64_t>());
        const uint64_t a = t.at("data_offsets").at(0).get<uint64_t>(), b = t.at("data_offsets").at(1).get<uint64_t>();
        if (b < a || 8 + n + b > file_size) throw std::runtime_error(path + ": tensor " + s.name + " runs past the end of the file");
        s.offset = 8 + n + a;
        s.bytes = b - a;
        uint64_t elems = 1;
        for (int64_t d : s.shape) { if (d < 0) throw std::runtime_error(path + ": a negative size"); elems *= (uint64_t)d; }
        const uint64_t es = s.dtype == "BF16" || s.dtype == "F16" ? 2 : s.dtype == "F32" ? 4 : 0;
        if (es == 0) throw std::runtime_error(path + ": tensor " + s.name + " is " + s.dtype + " (tierlm reads BF16, F16 and F32)");
        if (elems * es != s.bytes) throw std::runtime_error(path + ": tensor " + s.name + " has the wrong size");
        out.push_back(std::move(s));
    }
    return out;
}

// RMS norm times a weight kept in the file's type (cast for the multiply: a few thousand numbers)
static ggml_tensor* rnorm(ggml_context* c, ggml_tensor* x, ggml_tensor* w, float eps) {
    return ggml_mul(c, ggml_rms_norm(c, x, eps), w->type == GGML_TYPE_F32 ? w : ggml_cast(c, w, GGML_TYPE_F32));
}

void dflash_ctx_nodes(ggml_context* c, ggml_cgraph* gf, const DflashWeights& w, const DflashConfig& cf,
                      ggml_tensor* taps, ggml_tensor* pos, ggml_tensor* cells) {
    const int64_t n = taps->ne[1], D = cf.head_dim, KV = cf.n_kv;
    ggml_tensor* x = rnorm(c, ggml_mul_mat(c, w.fc, taps), w.hidden_norm, cf.eps);          // [hidden, n]
    for (const DflashLayer& L : w.layers) {
        ggml_tensor* k = ggml_reshape_3d(c, ggml_mul_mat(c, L.wk, x), D, KV, n);
        k = rnorm(c, k, L.k_norm, cf.eps);
        k = ggml_rope_ext(c, k, pos, nullptr, (int)D, GGML_ROPE_TYPE_NEOX, 0, cf.rope_theta, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
        ggml_tensor* v = ggml_mul_mat(c, L.wv, x);                                            // [D * KV, n]
        ggml_build_forward_expand(gf, ggml_set_rows(c, L.k_ring, ggml_reshape_2d(c, k, D * KV, n), cells));
        ggml_build_forward_expand(gf, ggml_set_rows(c, L.v_ring, v, cells));
    }
}

// The convolution along the block (DFlash 2): out[t] = sum over taps j of (base[side][j] + delta[t][side][j][group])
// * h[t - j], h[t - j] counted only inside the block. coef [groups, taps, 2, T] is made from the sublayer's input.
static ggml_tensor* block_conv(ggml_context* c, ggml_tensor* h, ggml_tensor* coef, ggml_tensor* base, int side,
                               const DflashConfig& cf) {
    const int64_t H = cf.hidden, gs = cf.conv_group, G = H / gs, T = h->ne[1], taps = cf.conv_taps;
    ggml_tensor* hb = ggml_reshape_3d(c, h, gs, G, T);
    ggml_tensor* basef = base->type == GGML_TYPE_F32 ? base : ggml_cast(c, base, GGML_TYPE_F32);   // [H, taps, 2]
    ggml_tensor* out = nullptr;
    for (int64_t j = 0; j < taps && j < T; ++j) {
        ggml_tensor* b = ggml_view_1d(c, basef, H, (size_t)(side * taps + j) * H * basef->nb[0]);
        b = ggml_repeat_4d(c, ggml_reshape_3d(c, b, gs, G, 1), gs, G, T, 1);
        ggml_tensor* d = ggml_view_2d(c, coef, G, T, coef->nb[3], (size_t)j * coef->nb[1] + (size_t)side * coef->nb[2]);
        ggml_tensor* cfj = ggml_add(c, b, ggml_reshape_3d(c, ggml_cont(c, d), 1, G, T));         // [gs, G, T]
        ggml_tensor* src = hb;
        if (j > 0) {                                                                            // h shifted down j places
            ggml_tensor* head = ggml_view_3d(c, hb, gs, G, T - j, hb->nb[1], hb->nb[2], 0);
            ggml_tensor* zero = ggml_scale(c, ggml_view_3d(c, hb, gs, G, j, hb->nb[1], hb->nb[2], 0), 0.0f);
            src = ggml_concat(c, zero, head, 2);
        }
        ggml_tensor* term = ggml_mul(c, cfj, src);
        out = out ? ggml_add(c, out, term) : term;
    }
    return ggml_reshape_2d(c, out, H, T);
}

ggml_tensor* dflash_block_nodes(ggml_context* c, const DflashWeights& w, const DflashConfig& cf,
                                ggml_tensor* emb, ggml_tensor* pos, ggml_tensor* mask) {
    const int64_t T = emb->ne[1], D = cf.head_dim, NH = cf.n_head, KV = cf.n_kv, R = cf.window;
    const int64_t G = cf.hidden / cf.conv_group;
    const float scale = 1.0f / std::sqrt((float)D);
    ggml_tensor *hidden = emb, *residual = nullptr;
    for (const DflashLayer& L : w.layers) {
        ggml_tensor* x;
        if (!residual) { residual = hidden; x = rnorm(c, hidden, L.in_norm, cf.eps); }
        else { residual = ggml_add(c, hidden, residual); x = rnorm(c, residual, L.in_norm, cf.eps); }
        // ---- attention, with its convolutions ----
        ggml_tensor* ca = ggml_reshape_4d(c, ggml_mul_mat(c, L.aconv_proj, x), G, cf.conv_taps, 2, T);
        x = block_conv(c, x, ca, L.aconv_base, 0, cf);
        ggml_tensor* q = ggml_reshape_3d(c, ggml_mul_mat(c, L.wq, x), D, NH, T);
        ggml_tensor* k = ggml_reshape_3d(c, ggml_mul_mat(c, L.wk, x), D, KV, T);
        ggml_tensor* v = ggml_reshape_3d(c, ggml_mul_mat(c, L.wv, x), D, KV, T);
        q = ggml_rope_ext(c, rnorm(c, q, L.q_norm, cf.eps), pos, nullptr, (int)D, GGML_ROPE_TYPE_NEOX, 0, cf.rope_theta, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
        k = ggml_rope_ext(c, rnorm(c, k, L.k_norm, cf.eps), pos, nullptr, (int)D, GGML_ROPE_TYPE_NEOX, 0, cf.rope_theta, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
        // The ring (F16) joined with the block's keys and values, through flash attention: the ring in F32 for an
        // ordinary product cost 0.2 ms a guess on an RTX 5090 in casts and joins. TIERLM_DFLASH_FA=0: as before.
        static const bool fa = !(std::getenv("TIERLM_DFLASH_FA") && !std::strcmp(std::getenv("TIERLM_DFLASH_FA"), "0"));
        ggml_tensor* o;
        if (fa) {
            ggml_tensor* K = ggml_concat(c, ggml_reshape_3d(c, L.k_ring, D, KV, R), ggml_cast(c, k, GGML_TYPE_F16), 2);   // [D, KV, R + T]
            ggml_tensor* V = ggml_concat(c, ggml_reshape_3d(c, L.v_ring, D, KV, R), ggml_cast(c, v, GGML_TYPE_F16), 2);
            o = ggml_flash_attn_ext(c, ggml_permute(c, q, 0, 2, 1, 3), ggml_permute(c, K, 0, 2, 1, 3), ggml_permute(c, V, 0, 2, 1, 3),
                                    mask, scale, 0.0f, 0.0f);                                  // [D, NH, T]
            ggml_flash_attn_ext_set_prec(o, GGML_PREC_F32);
            o = ggml_reshape_2d(c, o, D * NH, T);
        } else {
            // (the ring in F32 for the join: concat takes F32 on every engine, and the ring is window x 256 numbers)
            ggml_tensor* K = ggml_concat(c, ggml_cast(c, ggml_reshape_3d(c, L.k_ring, D, KV, R), GGML_TYPE_F32), k, 2);   // [D, KV, R + T]
            ggml_tensor* V = ggml_concat(c, ggml_cast(c, ggml_reshape_3d(c, L.v_ring, D, KV, R), GGML_TYPE_F32), v, 2);
            ggml_tensor* kq = ggml_mul_mat(c, ggml_permute(c, K, 0, 2, 1, 3), ggml_permute(c, q, 0, 2, 1, 3));   // [R + T, T, NH]
            kq = ggml_soft_max_ext(c, kq, mask, scale, 0.0f);
            ggml_tensor* vt = ggml_cont(c, ggml_permute(c, V, 1, 2, 0, 3));                       // [R + T, D, KV]
            o = ggml_mul_mat(c, vt, kq);                                                           // [D, T, NH]
            o = ggml_reshape_2d(c, ggml_cont(c, ggml_permute(c, o, 0, 2, 1, 3)), D * NH, T);
        }
        o = block_conv(c, ggml_mul_mat(c, L.wo, o), ca, L.aconv_base, 1, cf);
        residual = ggml_add(c, o, residual);
        x = rnorm(c, residual, L.post_norm, cf.eps);
        // ---- MLP, with its convolutions ----
        ggml_tensor* cm = ggml_reshape_4d(c, ggml_mul_mat(c, L.mconv_proj, x), G, cf.conv_taps, 2, T);
        x = block_conv(c, x, cm, L.mconv_base, 0, cf);
        ggml_tensor* m = ggml_mul(c, ggml_silu(c, ggml_mul_mat(c, L.gate, x)), ggml_mul_mat(c, L.up, x));
        hidden = block_conv(c, ggml_mul_mat(c, L.down, m), cm, L.mconv_base, 1, cf);
    }
    residual = residual ? ggml_add(c, hidden, residual) : hidden;
    return rnorm(c, residual, w.norm, cf.eps);
}

static inline float bf16f(uint16_t v) { uint32_t u = (uint32_t)v << 16; float f; std::memcpy(&f, &u, 4); return f; }

std::vector<int32_t> DflashSelector::walk(const int32_t* ids, const float* unary, const float* proj, int slots, int32_t anchor,
                                          float temperature, const float* uniforms, std::vector<float>* q, std::vector<int>* chosen) const {
    std::vector<int32_t> out;
    if (q) q->assign((size_t)slots * k, 0.0f);
    if (chosen) chosen->assign(slots, 0);
    std::vector<float> a(rank), s(k);
    int32_t prev = anchor;
    for (int e = 0; e < slots; ++e) {
        // score[c] = unary[c] + < pred[prev] * proj[e], succ[cand c] >
        const uint16_t* pr = pred + (size_t)prev * rank;
        for (int r = 0; r < rank; ++r) a[r] = bf16f(pr[r]) * proj[(size_t)e * rank + r];
        for (int ci = 0; ci < k; ++ci) {
            const uint16_t* sr = succ + (size_t)ids[(size_t)e * k + ci] * rank;
            float dot = 0.0f;
            for (int r = 0; r < rank; ++r) dot += a[r] * bf16f(sr[r]);
            s[ci] = unary[(size_t)e * k + ci] + dot;
        }
        const float t = temperature > 0.0f ? temperature : 1.0f;
        const float top = *std::max_element(s.begin(), s.end());
        double sum = 0.0;
        std::vector<double> p(k);
        for (int ci = 0; ci < k; ++ci) { p[ci] = std::exp((double)(s[ci] - top) / t); sum += p[ci]; }
        int pick = (int)(std::max_element(s.begin(), s.end()) - s.begin());
        if (temperature > 0.0f && uniforms) {
            double u = uniforms[e] * sum, acc = 0.0;
            pick = k - 1;
            for (int ci = 0; ci < k; ++ci) { acc += p[ci]; if (u < acc) { pick = ci; break; } }
        }
        if (q) for (int ci = 0; ci < k; ++ci) (*q)[(size_t)e * k + ci] = (float)(p[ci] / sum);
        if (chosen) (*chosen)[e] = pick;
        prev = ids[(size_t)e * k + pick];
        out.push_back(prev);
    }
    return out;
}

}
