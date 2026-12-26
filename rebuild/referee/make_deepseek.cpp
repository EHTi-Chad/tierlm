// make_deepseek TOKENIZER.gguf OUT.gguf lite|v3|glm: a TEST file. A small DeepSeek model of random numbers (5 layers, 64 experts) with the head counts and sizes of
// DeepSeek-V2-Lite (q in one product, softmax, YaRN), V3 (128 heads, sigmoid and bias, YaRN, k_b and v_b apart) or GLM-4.7-Flash (20 heads of 192 + 64, values of 256).
// EXPERTS=256 in the environment: so many a layer, half as wide (the RAM pool wants 512 of them). The tokenizer comes from the first file. What it writes means nothing, but the exact answer can be worked out (plain_ref). Build: make_deepseek.bat OUTDIR
#define main plain_ref_main
#include "plain_ref.cpp"
#undef main
static uint16_t to_half(float f) { uint32_t x; std::memcpy(&x, &f, 4); const uint32_t s = x >> 16 & 0x8000, m = x & 0x7fffff; const int e = (int) (x >> 23 & 255) - 112; if (e >= 31) return (uint16_t) (s | 0x7bff); if (e <= 0) return (uint16_t) s; const uint32_t v = (uint32_t) e << 10 | m >> 13; return (uint16_t) (s | (v + (m >> 12 & 1))); }
struct Rng { uint64_t s; float g() { double t = 0; for (int i = 0; i < 6; ++i) { s ^= s << 13; s ^= s >> 7; s ^= s << 17; t += (double) (s >> 11) / 9007199254740992.0; } return (float) ((t - 3) * 1.41421356); } };
struct W { std::string n; std::vector<uint64_t> d; uint32_t t; float sd, mid; uint64_t o = 0, size = 0; };
int main(int argc, char ** argv) {
    if (argc < 4) return 1;
    open(argv[1]); const std::string kind = argv[3]; const bool v3 = kind == "v3", glm = kind == "glm"; const uint64_t VO = TT.at("token_embd.weight").d[1];
    const uint32_t E = 2048, L = 5, H = v3 ? 128 : glm ? 20 : 16, QL = v3 ? 1536 : glm ? 768 : 0, R = 512, NR = 64, NP = glm ? 192 : 128, VD = glm ? 256 : 128, F = 6144, NE = std::getenv("EXPERTS") ? (uint32_t) std::atoi(std::getenv("EXPERTS")) : 64, FE = NE > 64 ? 256 : 512, NU = v3 ? 8 : 6, NS = 2, LD = v3 ? 3 : 1;
    std::string kvs; uint64_t nkv = 0; auto raw = [&](const void * p, size_t n) { kvs.append((const char *) p, n); }; auto rs = [&](const std::string & s) { const uint64_t n = s.size(); raw(&n, 8); kvs += s; };
    auto key = [&](const std::string & k, uint32_t t) { rs(k); raw(&t, 4); ++nkv; }; const std::string A = "deepseek2."; auto u = [&](const char * k, uint32_t v) { key(A + k, 4); raw(&v, 4); }; auto f = [&](const char * k, float v) { key(A + k, 6); raw(&v, 4); };
    key("general.architecture", 8); rs("deepseek2"); u("block_count", L); u("context_length", 163840); u("embedding_length", E); u("feed_forward_length", F); u("attention.head_count", H); u("attention.head_count_kv", H); f("rope.freq_base", glm ? 1e6f : 1e4f);
    f("attention.layer_norm_rms_epsilon", glm ? 1e-5f : 1e-6f); u("expert_used_count", NU); u("expert_count", NE); u("leading_dense_block_count", LD); u("vocab_size", (uint32_t) VO); if (QL) u("attention.q_lora_rank", QL); u("attention.kv_lora_rank", R); u("attention.key_length", R + NR); u("attention.value_length", R);
    u("attention.key_length_mla", NP + NR); u("attention.value_length_mla", VD); u("rope.dimension_count", NR); u("expert_feed_forward_length", FE); u("expert_shared_count", NS); f("expert_weights_scale", v3 ? 2.5f : glm ? 1.8f : 1.f); key(A + "expert_weights_norm", 7); kvs += (char) (v3 || glm); u("expert_gating_func", v3 || glm ? 2 : 1);
    if (!glm) { key(A + "rope.scaling.type", 8); rs("yarn"); f("rope.scaling.factor", 40.f); u("rope.scaling.original_context_length", 4096); f("rope.scaling.yarn_log_multiplier", v3 ? 0.1f : 0.0707f); }
    { uint64_t a = 24, nk; std::memcpy(&nk, mm + 16, 8); auto u32 = [&] { uint32_t v; std::memcpy(&v, mm + a, 4); a += 4; return v; }; auto u64 = [&] { uint64_t v; std::memcpy(&v, mm + a, 8); a += 8; return v; }; auto str = [&] { const uint64_t n = u64(); std::string s((const char *) mm + a, n); a += n; return s; };
      static const int sz[13] = {1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8};
      for (uint64_t i = 0; i < nk; ++i) { const uint64_t k0 = a; const std::string k = str(); const uint32_t t = u32(); if (t == 8) str(); else if (t == 9) { const uint32_t e = u32(); const uint64_t n = u64(); if (e == 8) for (uint64_t j = 0; j < n; ++j) str(); else a += n * sz[e]; } else a += sz[t]; if (k.rfind("tokenizer.", 0) == 0) { kvs.append((const char *) mm + k0, a - k0); ++nkv; } } }
    std::vector<W> w; auto add = [&](const std::string & n, std::vector<uint64_t> d, uint32_t t, float gain, float mid = 0) { const float in = d.size() > 1 ? (float) d[0] : 1.f; w.push_back({n, d, t, gain / std::sqrt(in), mid}); };   // gain: how large the output is for an input of size 1
    add("token_embd.weight", {E, VO}, 8, std::sqrt((float) E)); add("output_norm.weight", {E}, 0, .1f, 1); add("output.weight", {E, VO}, 8, 3);
    for (uint32_t l = 0; l < L; ++l) { const std::string b = "blk." + std::to_string(l) + "."; add(b + "attn_norm.weight", {E}, 0, .1f, 1); add(b + "ffn_norm.weight", {E}, 0, .1f, 1);
        if (QL) { add(b + "attn_q_a.weight", {E, QL}, 8, 1); add(b + "attn_q_a_norm.weight", {QL}, 0, .1f, 1); add(b + "attn_q_b.weight", {QL, (uint64_t) H * (NP + NR)}, 8, 1.6f); } else add(b + "attn_q.weight", {E, (uint64_t) H * (NP + NR)}, 8, 1.6f);
        add(b + "attn_kv_a_mqa.weight", {E, R + NR}, 8, 1); add(b + "attn_kv_a_norm.weight", {R}, 0, .1f, 1); if (v3) { add(b + "attn_k_b.weight", {NP, R, H}, 8, std::sqrt((float) NP / R)); add(b + "attn_v_b.weight", {R, VD, H}, 8, 1); } else add(b + "attn_kv_b.weight", {R, (uint64_t) H * (NP + VD)}, 8, 1);
        add(b + "attn_output.weight", {(uint64_t) H * VD, E}, 8, 1);
        if (l < LD) { add(b + "ffn_gate.weight", {E, F}, 8, 1); add(b + "ffn_up.weight", {E, F}, 8, 1); add(b + "ffn_down.weight", {F, E}, 8, 1); }
        else { add(b + "ffn_gate_inp.weight", {E, NE}, 0, 1); if (v3 || glm) add(b + "exp_probs_b.bias", {NE}, 0, .1f); for (const char * s : {"gate", "up", "down"}) { const bool dn = s[0] == 'd'; const std::string p = b + "ffn_" + s; add(p + "_exps.weight", {dn ? FE : E, dn ? E : FE, NE}, 8, 1); add(p + "_shexp.weight", {dn ? FE * NS : E, dn ? E : FE * NS}, 8, 1); } } }
    uint64_t at = 0; for (W & x : w) { uint64_t c = 1; for (uint64_t d : x.d) c *= d; x.size = x.t == 8 ? c / 32 * 34 : c * 4; x.o = at; at += (x.size + 31) / 32 * 32; }
    std::ofstream o(argv[2], std::ios::binary); auto wr = [&](const void * p, uint64_t n) { o.write((const char *) p, (std::streamsize) n); }; const uint64_t nt = w.size(); wr(mm, 8); wr(&nt, 8); wr(&nkv, 8); wr(kvs.data(), kvs.size());
    for (W & x : w) { const uint64_t n = x.n.size(); const uint32_t nd = (uint32_t) x.d.size(); wr(&n, 8); wr(x.n.data(), n); wr(&nd, 4); wr(x.d.data(), 8 * nd); wr(&x.t, 4); wr(&x.o, 8); }
    auto pad = [&] { while ((uint64_t) o.tellp() % 32) o.put(0); }; pad();
    uint64_t seed = 1; for (W & x : w) { std::vector<uint8_t> v(x.size); const int64_t rows = x.t == 8 ? (int64_t) x.size / 34 : (int64_t) x.size / 4, P = 4096; const uint64_t s0 = ++seed * 0x9e3779b97f4a7c15ull;
        par((rows + P - 1) / P, [&](int64_t p) { Rng r{s0 ^ (uint64_t) (p + 1) * 0xbf58476d1ce4e5b9ull}; for (int64_t i = p * P; i < std::min(rows, (p + 1) * P); ++i) { if (x.t == 0) { const float z = x.mid + x.sd * r.g(); std::memcpy(&v[i * 4], &z, 4); continue; }
            float z[32], m = 0; for (float & q : z) { q = x.sd * r.g(); m = std::max(m, std::fabs(q)); } const uint16_t h = to_half(m / 127); const float d = half(h); std::memcpy(&v[i * 34], &h, 2); for (int j = 0; j < 32; ++j) v[i * 34 + 2 + j] = (uint8_t) (int8_t) std::clamp(std::round(z[j] / d), -127.f, 127.f); } });
        wr(v.data(), x.size); pad(); }
    std::printf("%s: %zu tensors, %.2f GB\n", argv[2], w.size(), (double) o.tellp() / 1e9);
}
