// make_deepseek4 TOKENIZER.gguf OUT.gguf: a TEST file. A small DeepSeek V4 of random numbers (6 layers: window only, CSA, HCA, CSA, HCA, window only; the first routed by the token) with the
// real model's attention sizes: 64 heads of 512, one key and value head, a window of 128, entries of 4 and of 128 tokens, an indexer of 64 heads of 128. EXPERTS= (64), TOP= entries a token
// reads (512; a small number tests the choice in short texts), CLAMP= (10; a small number tests it). What it writes means nothing; the exact answer comes from plain_ref. Build: make_deepseek4.bat OUTDIR
#define main plain_ref_main
#include "plain_ref.cpp"
#undef main
static uint16_t to_half(float f) { uint32_t x; std::memcpy(&x, &f, 4); const uint32_t s = x >> 16 & 0x8000, m = x & 0x7fffff; const int e = (int) (x >> 23 & 255) - 112; if (e >= 31) return (uint16_t) (s | 0x7bff); if (e <= 0) return (uint16_t) s; const uint32_t v = (uint32_t) e << 10 | m >> 13; return (uint16_t) (s | (v + (m >> 12 & 1))); }
struct Rng { uint64_t s; float g() { double t = 0; for (int i = 0; i < 6; ++i) { s ^= s << 13; s ^= s >> 7; s ^= s << 17; t += (double) (s >> 11) / 9007199254740992.0; } return (float) ((t - 3) * 1.41421356); } };
struct W { std::string n; std::vector<uint64_t> d; uint32_t t; float sd, mid; uint64_t o = 0, size = 0; };
static int env(const char * k, int d) { const char * e = std::getenv(k); return e ? std::atoi(e) : d; }
int main(int argc, char ** argv) {
    if (argc < 3) return 1;
    open(argv[1]); const uint64_t VO = TT.at("token_embd.weight").d[1];
    const uint32_t E = 4096, L = 6, H = 64, HD = 512, QL = 1024, OG = 8, OL = 1024, IH = 64, ID = 128, NE = env("EXPERTS", 64), NU = 6, FE = NE > 64 ? 256 : 512, HC = 4, HASH = 1; const uint32_t R[L] = {0, 4, 128, 4, 128, 0}; const float CL = std::getenv("CLAMP") ? (float) std::atof(std::getenv("CLAMP")) : 10.f;
    std::string kvs; uint64_t nkv = 0; auto raw = [&](const void * p, size_t n) { kvs.append((const char *) p, n); }; auto rs = [&](const std::string & s) { const uint64_t n = s.size(); raw(&n, 8); kvs += s; };
    auto key = [&](const std::string & k, uint32_t t) { rs(k); raw(&t, 4); ++nkv; }; const std::string A = "deepseek4."; auto u = [&](const char * k, uint32_t v) { key(A + k, 4); raw(&v, 4); }; auto f = [&](const char * k, float v) { key(A + k, 6); raw(&v, 4); };
    auto arr = [&](const char * k, uint32_t t, const void * d, uint64_t n) { key(A + k, 9); raw(&t, 4); raw(&n, 8); raw(d, 4 * n); };
    key("general.architecture", 8); rs("deepseek4"); u("block_count", L); u("context_length", 1048576); u("embedding_length", E); u("vocab_size", (uint32_t) VO); u("attention.head_count", H); u("attention.head_count_kv", 1); u("attention.key_length", HD); u("attention.value_length", HD); u("rope.dimension_count", 64);
    f("rope.freq_base", 1e4f); f("attention.layer_norm_rms_epsilon", 1e-6f); key(A + "rope.scaling.type", 8); rs("yarn"); f("rope.scaling.factor", 16.f); u("rope.scaling.original_context_length", 65536); f("rope.scaling.yarn_beta_fast", 32.f); f("rope.scaling.yarn_beta_slow", 1.f);
    u("attention.q_lora_rank", QL); u("attention.sliding_window", 128); u("expert_count", NE); u("expert_used_count", NU); u("expert_gating_func", 4); u("expert_feed_forward_length", FE); u("expert_shared_count", 1); f("expert_weights_scale", 1.5f); key(A + "expert_weights_norm", 7); kvs += (char) 1;
    const float c[L] = {CL, CL, CL, CL, CL, CL}; arr("swiglu_clamp_exp", 6, c, L); arr("swiglu_clamp_shexp", 6, c, L); arr("attention.compress_ratios", 5, R, L); u("attention.indexer.head_count", IH); u("attention.indexer.key_length", ID); u("attention.indexer.top_k", env("TOP", 512));
    u("attention.output_group_count", OG); u("attention.output_lora_rank", OL); f("attention.compress_rope_freq_base", 1.6e5f); u("hyper_connection.count", HC); u("hyper_connection.sinkhorn_iterations", 20); f("hyper_connection.epsilon", 1e-6f); u("hash_layer_count", HASH);
    { uint64_t a = 24, nk; std::memcpy(&nk, mm + 16, 8); auto u32 = [&] { uint32_t v; std::memcpy(&v, mm + a, 4); a += 4; return v; }; auto u64 = [&] { uint64_t v; std::memcpy(&v, mm + a, 8); a += 8; return v; }; auto str = [&] { const uint64_t n = u64(); std::string s((const char *) mm + a, n); a += n; return s; };
      static const int sz[13] = {1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8};
      for (uint64_t i = 0; i < nk; ++i) { const uint64_t k0 = a; const std::string k = str(); const uint32_t t = u32(); if (t == 8) str(); else if (t == 9) { const uint32_t e = u32(); const uint64_t n = u64(); if (e == 8) for (uint64_t j = 0; j < n; ++j) str(); else a += n * sz[e]; } else a += sz[t]; if (k.rfind("tokenizer.", 0) == 0) { kvs.append((const char *) mm + k0, a - k0); ++nkv; } } }
    std::vector<W> w; auto add = [&](const std::string & n, std::vector<uint64_t> d, uint32_t t, float gain, float mid = 0) { const float in = d.size() > 1 ? (float) d[0] : 1.f; w.push_back({n, d, t, gain / std::sqrt(in), mid}); };   // gain: how large the output is for an input of size 1
    const uint64_t MX = (2 + HC) * HC; auto hc = [&](const std::string & s, uint64_t rows, uint64_t sc) { add(s + "_fn.weight", {HC * E, rows}, 0, 1); add(s + "_base.weight", {rows}, 0, .5f); add(s + "_scale.weight", {sc}, 0, .2f, 1); };
    add("token_embd.weight", {E, VO}, 8, std::sqrt((float) E)); add("output_norm.weight", {E}, 0, .1f, 1); add("output.weight", {E, VO}, 8, 3); hc("output_hc", HC, 1);
    for (uint32_t l = 0; l < L; ++l) { const std::string b = "blk." + std::to_string(l) + "."; hc(b + "hc_attn", MX, 3); hc(b + "hc_ffn", MX, 3); add(b + "attn_norm.weight", {E}, 0, .1f, 1); add(b + "ffn_norm.weight", {E}, 0, .1f, 1);
        add(b + "attn_q_a.weight", {E, QL}, 8, 1); add(b + "attn_q_a_norm.weight", {QL}, 0, .1f, 1); add(b + "attn_q_b.weight", {QL, (uint64_t) H * HD}, 8, 1); add(b + "attn_kv.weight", {E, HD}, 8, 1); add(b + "attn_kv_a_norm.weight", {HD}, 0, .3f, 2); add(b + "attn_output_a.weight", {H * HD / OG, (uint64_t) OG * OL}, 8, 1); add(b + "attn_output_b.weight", {(uint64_t) OG * OL, E}, 8, 2); add(b + "attn_sinks.weight", {H}, 0, 1);
        if (R[l]) { const uint64_t two = R[l] == 4 ? 2 : 1; auto comp = [&](const std::string & s, uint64_t D) { add(s + "_kv.weight", {E, two * D}, 8, 1); add(s + "_gate.weight", {E, two * D}, 8, 1); add(s + "_ape.weight", {two * D, R[l]}, 0, 20); add(s + "_norm.weight", {D}, 0, .3f, 2); }; comp(b + "attn_compressor", HD);
            if (R[l] == 4) { comp(b + "indexer_compressor", ID); add(b + "indexer.attn_q_b.weight", {QL, (uint64_t) IH * ID}, 8, 1); add(b + "indexer.proj.weight", {E, IH}, 8, 1); } }
        add(b + "ffn_gate_inp.weight", {E, NE}, 0, 1); if (l < HASH) add(b + "ffn_gate_tid2eid.weight", {NU, VO}, 26, 1); else add(b + "exp_probs_b.bias", {NE}, 0, 1.f);
        for (const char * s : {"gate", "up", "down"}) { const bool dn = s[0] == 'd'; const std::string p = b + "ffn_" + s; add(p + "_exps.weight", {dn ? FE : E, dn ? E : FE, NE}, 8, 1); add(p + "_shexp.weight", {dn ? FE : E, dn ? E : FE}, 8, 1); } }
    uint64_t at = 0; for (W & x : w) { uint64_t c = 1; for (uint64_t d : x.d) c *= d; x.size = x.t == 8 ? c / 32 * 34 : c * 4; x.o = at; at += (x.size + 31) / 32 * 32; }
    std::ofstream o(argv[2], std::ios::binary); auto wr = [&](const void * p, uint64_t n) { o.write((const char *) p, (std::streamsize) n); }; const uint64_t nt = w.size(); wr(mm, 8); wr(&nt, 8); wr(&nkv, 8); wr(kvs.data(), kvs.size());
    for (W & x : w) { const uint64_t n = x.n.size(); const uint32_t nd = (uint32_t) x.d.size(); wr(&n, 8); wr(x.n.data(), n); wr(&nd, 4); wr(x.d.data(), 8 * nd); wr(&x.t, 4); wr(&x.o, 8); }
    auto pad = [&] { while ((uint64_t) o.tellp() % 32) o.put(0); }; pad();
    uint64_t seed = 1; for (W & x : w) { std::vector<uint8_t> v(x.size); const int64_t rows = x.t == 8 ? (int64_t) x.size / 34 : (int64_t) x.size / 4, P = 4096; const uint64_t s0 = ++seed * 0x9e3779b97f4a7c15ull;
        par((rows + P - 1) / P, [&](int64_t p) { Rng r{s0 ^ (uint64_t) (p + 1) * 0xbf58476d1ce4e5b9ull}; for (int64_t i = p * P; i < std::min(rows, (p + 1) * P); ++i) { if (x.t == 26) { const int32_t id = (int32_t) ((i / NU * 7919 + i % NU * 11 + (i / NU >> 5)) % NE); std::memcpy(&v[i * 4], &id, 4); continue; } if (x.t == 0) { const float z = x.mid + x.sd * r.g(); std::memcpy(&v[i * 4], &z, 4); continue; }
            float z[32], m = 0; for (float & q : z) { q = x.sd * r.g(); m = std::max(m, std::fabs(q)); } const uint16_t h = to_half(m / 127); const float d = half(h); std::memcpy(&v[i * 34], &h, 2); for (int j = 0; j < 32; ++j) v[i * 34 + 2 + j] = (uint8_t) (int8_t) std::clamp(std::round(z[j] / d), -127.f, 127.f); } });
        wr(v.data(), x.size); pad(); }
    std::printf("%s: %zu tensors, %.2f GB\n", argv[2], w.size(), (double) o.tellp() / 1e9);
}
