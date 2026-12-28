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
