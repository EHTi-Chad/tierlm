// SenseNova-Loop (sn_ref.inc), Inkling 2 (ink_ref.inc), Nemotron 3.5 (nm_ref.inc), DeepSeek V4 (v4_ref.inc), DeepSeek V2 / V3 (and Kimi K2, Moonlight, GLM-4.7-Flash), Llama / Mistral, Qwen2, Qwen3 (dense), Gemma 3, Qwen3 MoE, OLMoE, Mixtral, and Qwen3-Next and Qwen3.5 to 3.8 with experts worked out in plain full-precision maths on the processor, no graphics card and none of the engine's code:
// is the engine right?   plain_ref MODEL.gguf ids.txt engine.txt [engine2.txt ...]
// engine.txt: `tierlm-logits MODEL --step IDS` or TIERLM_PROMPT_LENS, with TIERLM_STEP_TOP=100. Weights: F32, F16, BF16, Q8_0, Q5_0, Q4_K, Q5_K, Q6_K, MXFP4, NVFP4, IQ4_NL, IQ1 to IQ3. A model in parts: its first file.
// EXACT=file: the exact answer is saved there, or read from it if it is there (one file per model and ids), so more engine runs cost seconds.
// Q8IN=1: every product's input rounded to 8 bits a block of 32, as the engine does. Build: plain_ref.bat
#include <windows.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <thread>
#include <vector>
#include "../../engine/quant.h"      // (only its reading of the IQ1 to IQ3 formats)
using V = std::vector<float>;
struct T { std::vector<uint64_t> d; uint32_t t; uint64_t o; const uint8_t * b; };       // b: where its file's weights start
static const uint8_t * mm; static uint64_t base; static std::map<std::string, T> TT; static std::map<std::string, double> K; static std::map<std::string, std::vector<double>> KA; static std::string arch, scaling;
static float half(uint16_t h) { const int e = h >> 10 & 31, m = h & 1023; const float s = h & 0x8000 ? -1.f : 1.f; return s * (e == 0 ? std::ldexp((float) m, -24) : e == 31 ? INFINITY : std::ldexp((float) (m + 1024), e - 25)); }
static void open_part(const char * p) {
    HANDLE f = CreateFileA(p, GENERIC_READ, FILE_SHARE_READ, 0, OPEN_EXISTING, 0, 0), m = CreateFileMappingA(f, 0, PAGE_READONLY, 0, 0, 0);
    mm = m ? (const uint8_t *) MapViewOfFile(m, FILE_MAP_READ, 0, 0, 0) : nullptr; if (!mm) { std::printf("can't open %s\n", p); std::exit(1); }
    uint64_t a = 4; auto u32 = [&] { uint32_t v; std::memcpy(&v, mm + a, 4); a += 4; return v; }; auto u64 = [&] { uint64_t v; std::memcpy(&v, mm + a, 8); a += 8; return v; };
    auto str = [&] { const uint64_t n = u64(); std::string s((const char *) mm + a, n); a += n; return s; };
    static const int sz[13] = {1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8};
    u32(); const uint64_t nt = u64(), nk = u64();
    for (uint64_t i = 0; i < nk; ++i) { const std::string k = str(); const uint32_t t = u32();
        if (t == 8) { const std::string s = str(); if (k == "general.architecture") arch = s; if (k.find("rope.scaling.type") != k.npos) scaling = s; }
        else if (t == 9) { const uint32_t e = u32(); const uint64_t n = u64(); if (e == 8) for (uint64_t j = 0; j < n; ++j) str(); else { if (n < 4096 && e >= 4 && e <= 6) for (uint64_t j = 0; j < n; ++j) { int32_t x; float y; std::memcpy(&x, mm + a + 4 * j, 4); std::memcpy(&y, mm + a + 4 * j, 4); KA[k].push_back(e == 6 ? (double) y : (double) x); } if (n < 4096 && e == 7) for (uint64_t j = 0; j < n; ++j) KA[k].push_back(mm[a + j]); a += n * sz[e]; } }
        else { double v = 0; const uint8_t * q = mm + a; if (t == 4) { uint32_t x; std::memcpy(&x, q, 4); v = x; } else if (t == 5) { int32_t x; std::memcpy(&x, q, 4); v = x; } else if (t == 6) { float x; std::memcpy(&x, q, 4); v = x; }
               else if (t == 10 || t == 11) { int64_t x; std::memcpy(&x, q, 8); v = (double) x; } else if (t == 12) std::memcpy(&v, q, 8); else v = *q; K[k] = v; a += sz[t]; } }
    std::vector<std::string> mine;
    for (uint64_t i = 0; i < nt; ++i) { const std::string n = str(); mine.push_back(n); T x; const uint32_t nd = u32(); for (uint32_t j = 0; j < nd; ++j) x.d.push_back(u64()); x.t = u32(); x.o = u64(); TT[n] = x; }
    const uint64_t al = K.count("general.alignment") ? (uint64_t) K["general.alignment"] : 32; base = (a + al - 1) / al * al; for (const std::string & n : mine) TT[n].b = mm + base;
}
static void open(const char * p) {                          // a model in parts (-00001-of-00004): the first one's name
    open_part(p); const int n = K.count("split.count") ? (int) K["split.count"] : 1; std::string s = p; const size_t at = s.rfind("-00001-of-"); if (n > 1 && at == s.npos) { std::printf("give the first part of %d\n", n); std::exit(1); }
    for (int i = 2; i <= n; ++i) { char b[8]; std::snprintf(b, sizeof b, "%05d", i); s.replace(at + 1, 5, b); open_part(s.c_str()); }
}
static bool has(const std::string & n) { return TT.count(n) > 0; }
static void row(const T & t, uint64_t r, float * out) {
    const uint64_t k = t.d[0]; const uint8_t * p = t.b + t.o;
    if (t.t == 0) std::memcpy(out, p + r * k * 4, k * 4);
    else if (t.t == 1 || t.t == 30) for (uint64_t i = 0; i < k; ++i) { uint16_t h; std::memcpy(&h, p + (r * k + i) * 2, 2); if (t.t == 1) out[i] = half(h); else { const uint32_t b = (uint32_t) h << 16; std::memcpy(out + i, &b, 4); } }
    else if (t.t == 8) for (uint64_t b = 0; b < k / 32; ++b) { const uint8_t * q = p + (r * (k / 32) + b) * 34; uint16_t h; std::memcpy(&h, q, 2); const float d = half(h); for (int i = 0; i < 32; ++i) out[32 * b + i] = d * (int8_t) q[2 + i]; }
    else if (t.t == 12) for (uint64_t b = 0; b < k / 256; ++b) {                  // Q4_K: 8 blocks of 32, 6-bit scales and minimums, then 4-bit numbers
        const uint8_t * q = p + (r * (k / 256) + b) * 144, * s = q + 4, * w = q + 16; uint16_t a, c; std::memcpy(&a, q, 2); std::memcpy(&c, q + 2, 2); const float d = half(a), dm = half(c);
        for (int j = 0; j < 8; ++j) { const int ls = j < 4 ? s[j] & 63 : (s[j + 4] & 15) | (s[j - 4] >> 6 << 4), lm = j < 4 ? s[j + 4] & 63 : (s[j + 4] >> 4) | (s[j] >> 6 << 4);
            for (int i = 0; i < 32; ++i) { const uint8_t v = w[j / 2 * 32 + i]; out[256 * b + 32 * j + i] = d * ls * (j & 1 ? v >> 4 : v & 15) - dm * lm; } } }
    else if (t.t == 13) for (uint64_t b = 0; b < k / 256; ++b) {                  // Q5_K: Q4_K's scales, the fifth bits apart
        const uint8_t * q = p + (r * (k / 256) + b) * 176, * s = q + 4, * h = q + 16, * w = q + 48; uint16_t a, c; std::memcpy(&a, q, 2); std::memcpy(&c, q + 2, 2); const float d = half(a), dm = half(c);
        for (int j = 0; j < 8; ++j) { const int ls = j < 4 ? s[j] & 63 : (s[j + 4] & 15) | (s[j - 4] >> 6 << 4), lm = j < 4 ? s[j + 4] & 63 : (s[j + 4] >> 4) | (s[j] >> 6 << 4);
            for (int i = 0; i < 32; ++i) { const uint8_t v = w[j / 2 * 32 + i]; out[256 * b + 32 * j + i] = d * ls * ((j & 1 ? v >> 4 : v & 15) + (h[i] >> j & 1) * 16) - dm * lm; } } }
    else if (t.t == 39) for (uint64_t b = 0; b < k / 32; ++b) {                   // MXFP4: a power of 2 for 32 numbers of 0, 1, 2, 3, 4, 6, 8, 12 (halves) and a sign
        static const float kv[8] = {0, 1, 2, 3, 4, 6, 8, 12}; const uint8_t * q = p + (r * (k / 32) + b) * 17; const float d = std::ldexp(1.f, (int) q[0] - 128);
        for (int i = 0; i < 32; ++i) { const uint8_t v = q[1 + i % 16] >> (i / 16 * 4) & 15; out[32 * b + i] = (v & 8 ? -d : d) * kv[v & 7]; } }
    else if (t.t == 14) for (uint64_t b = 0; b < k / 256; ++b) {                  // Q6_K: low 4 bits, high 2 bits, 16 scales, one scale of those
        const uint8_t * q = p + (r * (k / 256) + b) * 210; uint16_t a; std::memcpy(&a, q + 208, 2); const float d = half(a);
        for (int i = 0; i < 256; ++i) { const int g = i / 128, o = i % 128, l = o % 32, z = o / 32; const int lo = q[g * 64 + (z % 2) * 32 + l] >> (z / 2 * 4) & 15, hi = q[128 + g * 32 + l] >> (2 * z) & 3; out[256 * b + i] = d * (int8_t) q[192 + i / 16] * ((lo | hi << 4) - 32); } }
    else if (t.t == 40) for (uint64_t b = 0; b < k / 64; ++b) {                   // NVFP4: 4 scales in 8-bit floats, 64 numbers of 0, .5, 1, 1.5, 2, 3, 4, 6 and a sign (an expert's own scale: mul)
        static const float kv[8] = {0, .5f, 1, 1.5f, 2, 3, 4, 6}; const uint8_t * q = p + (r * (k / 64) + b) * 36;
        for (int i = 0; i < 64; ++i) { const uint8_t c = q[i / 16], v = q[4 + i / 16 * 8 + i % 8] >> (i % 16 / 8 * 4) & 15; const int e = c >> 3 & 15, m = c & 7; const float d = e ? std::ldexp(1 + m / 8.f, e - 7) : std::ldexp((float) m, -9); out[64 * b + i] = (v & 8 ? -d : d) * kv[v & 7]; } }
    else if (t.t == 6) for (uint64_t b = 0; b < k / 32; ++b) {                    // Q5_0: a scale, 32 fifth bits, 32 numbers of 4 bits, all less 16
        const uint8_t * q = p + (r * (k / 32) + b) * 22; uint16_t h; uint32_t hi; std::memcpy(&h, q, 2); std::memcpy(&hi, q + 2, 4); const float d = half(h);
        for (int i = 0; i < 32; ++i) out[32 * b + i] = d * ((float) ((q[6 + i % 16] >> (i / 16 * 4) & 15) | (hi >> i & 1) << 4) - 16); }
    else if (t.t == 20) for (uint64_t b = 0; b < k / 32; ++b) {                   // IQ4_NL: a scale, then 32 numbers of a table of 16
        static const float nl[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113}; const uint8_t * q = p + (r * (k / 32) + b) * 18; uint16_t h; std::memcpy(&h, q, 2); const float d = half(h);
        for (int i = 0; i < 32; ++i) out[32 * b + i] = d * nl[q[2 + i % 16] >> (i / 16 * 4) & 15]; }
    else if ((t.t >= 16 && t.t <= 19) || t.t == 21 || t.t == 22 || t.t == 29) { const uint64_t bb = tlm::qtype_info((int) t.t).bytes; for (uint64_t b = 0; b < k / 256; ++b) for (int i = 0; i < 256; ++i) out[256 * b + i] = tlm::deq((int) t.t, p + (r * (k / 256) + b) * bb, i); }   // IQ1 to IQ3
    else if (tlm::is_block_type((int) t.t)) { const tlm::TypeInfo ti = tlm::qtype_info((int) t.t); for (uint64_t b = 0; b < k / ti.blk; ++b) for (int i = 0; i < ti.blk; ++i) out[ti.blk * b + i] = tlm::deq((int) t.t, p + (r * (k / ti.blk) + b) * ti.bytes, i); }   // the rest (Q2_K, Q3_K, IQ4_XS, Q2_0, ...): the engine's own reading
    else { std::printf("weight type %u isn't read here\n", t.t); std::exit(1); }
}
static V vec(const std::string & n) { V v(TT.at(n).d[0]); row(TT.at(n), 0, v.data()); return v; }
template <class F> static void par(int64_t n, F f) { const int w = (int) std::max(2u, std::thread::hardware_concurrency() / 2); std::vector<std::thread> t; for (int i = 0; i < w; ++i) t.emplace_back([=] { for (int64_t j = n * i / w; j < n * (i + 1) / w; ++j) f(j); }); for (auto & x : t) x.join(); }
static bool q8in = false; static int N;
static void rq(V & x) { if (q8in) for (size_t b = 0; b + 32 <= x.size(); b += 32) { float m = 0; for (int i = 0; i < 32; ++i) m = std::max(m, std::fabs(x[b + i])); const float d = m / 127; if (d > 0) for (int i = 0; i < 32; ++i) x[b + i] = std::round(x[b + i] / d) * d; } }
static V mul(const std::string & n, const V & x, int64_t e = 0) {                 // x: rows of the matrix's width -> as many of its height; e: which expert's
    const T & t = TT.at(n); const int64_t k = t.d[0], r = t.d[1]; const int N = (int) (x.size() / k); V y((size_t) N * r); const std::string sn = n.substr(0, n.size() - 6) + "scale"; float sc = 1; if (has(sn)) sc = vec(sn)[(size_t) e];
    par(r, [&](int64_t i) { thread_local V w; w.resize(k); row(t, e * r + i, w.data()); for (int c = 0; c < N; ++c) { const float * p = &x[(size_t) c * k]; float s[16] = {}; for (int64_t j = 0; j + 16 <= k; j += 16) for (int l = 0; l < 16; ++l) s[l] += w[j + l] * p[j + l]; double z = 0; for (float l : s) z += l; y[(size_t) c * r + i] = (float) z; } });
    if (sc != 1) for (float & v : y) v *= sc;
    return y;
}
static float eps;
static void rms(V & x, int64_t k, const V * w) { for (size_t r = 0; r < x.size(); r += k) { double s = 0; for (int64_t i = 0; i < k; ++i) s += (double) x[r + i] * x[r + i]; const float f = (float) (1 / std::sqrt(s / k + eps)); for (int64_t i = 0; i < k; ++i) x[r + i] *= f * (w ? (*w)[i] : 1); } }
#include "v4_ref.inc"
#include "nm_ref.inc"
#include "ink_ref.inc"
#include "sn_ref.inc"
#include "muse_ref.inc"
int main(int argc, char ** argv) {
    if (argc < 3) return 1;
    open(argv[1]); q8in = std::getenv("Q8IN") != nullptr; const std::string A = arch + "."; auto kv = [&](const char * k, double d) { return K.count(A + k) ? K[A + k] : d; };
    std::vector<int> ids; { std::ifstream f(argv[2]); for (int t; f >> t;) ids.push_back(t); } N = (int) ids.size();
    const int L = (int) kv("block_count", 0), E = (int) kv("embedding_length", 0), H = (int) kv("attention.head_count", 1), G = (int) kv("attention.head_count_kv", H), D = (int) kv("attention.key_length", E / H), nr = (int) kv("rope.dimension_count", D);
    eps = (float) kv("attention.layer_norm_rms_epsilon", kv("attention.layer_norm_epsilon", 1e-6)); const double rb = kv("rope.freq_base", 10000), fs = scaling == "linear" ? 1 / kv("rope.scaling.factor", 1) : 1; V ff(nr / 2, 1.f); if (has("rope_freqs.weight")) ff = vec("rope_freqs.weight");
    std::printf("%s: %d layers, width %d, heads %d / %d x %d, rope_freqs %d, biases %d, q and k norms %d, tied head %d\n", arch.c_str(), L, E, H, G, D, has("rope_freqs.weight"), has("blk.0.attn_q.bias"), has("blk.0.attn_q_norm.weight"), !has("output.weight"));
    // Qwen3-Next, Qwen3.5 to 3.8: 3 layers in 4 are gated DeltaNet, attention has an output gate, and a shared expert with a gate of its own is added to the routed ones
    const int HK = (int) kv("ssm.group_count", 0), HV = (int) kv("ssm.time_step_rank", 0), S = (int) kv("ssm.state_size", 0), KC = (int) kv("ssm.conv_kernel", 0); const bool nx = arch == "qwen3next"; auto silu = [](float z) { return z / (1 + std::exp(-z)); };
    // Gemma 3: the embedding times sqrt(E), a norm after each part too, GELU, and 5 layers in 6 that see the last SW tokens only, with their own rotation base
    const bool g3 = arch == "gemma3"; const int SW = g3 ? (int) kv("attention.sliding_window", 0) : 0, pat = (int) kv("attention.sliding_window_pattern", 6); const double sb = kv("rope.freq_base_swa", 10000);
    const double as = g3 && L == 62 ? std::sqrt((double) E / H) : std::sqrt((double) D); bool sw = false; auto act = [&](float z) { return g3 ? 0.5f * z * (1 + std::tanh(0.7978845608f * (z + 0.044715f * z * z * z))) : z / (1 + std::exp(-z)); };
    auto rot = [&](V & x) { par(N, [&](int64_t c) { for (int h = 0; h < (int) (x.size() / N / D); ++h) { float * p = &x[(size_t) c * (x.size() / N) + h * D];
        for (int i = 0; i < nr / 2; ++i) { const double th = c * (sw ? 1 : fs) * std::pow(sw ? sb : rb, -2.0 * i / nr) / ff[i]; float & a = arch == "llama" ? p[2 * i] : p[i], & b = arch == "llama" ? p[2 * i + 1] : p[i + nr / 2]; const double u = a, v = b; a = (float) (u * std::cos(th) - v * std::sin(th)); b = (float) (u * std::sin(th) + v * std::cos(th)); } } }); };
    // DeepSeek with YaRN (Hugging Face's _compute_yarn_parameters): each frequency between its own and its own / factor, and the scores times ym squared
    const bool ds = arch == "deepseek2"; V yf(nr / 2, 1.f); double ym = 1; if (ds && scaling == "yarn" && kv("rope.scaling.factor", 1) > 1) {
        const double F = kv("rope.scaling.factor", 1), og = kv("rope.scaling.original_context_length", 0); auto cr = [&](double r) { return nr * std::log(og / (r * 2 * 3.14159265358979323846)) / (2 * std::log(rb)); };
        const double lo = std::max(0.0, std::floor(cr(kv("rope.scaling.yarn_beta_fast", 32)))), hi = std::min(nr - 1.0, std::ceil(cr(kv("rope.scaling.yarn_beta_slow", 1)))); ym = 1 + kv("rope.scaling.yarn_log_multiplier", 0.1) * std::log(F);
        for (int i = 0; i < nr / 2; ++i) { const double e = 1 - std::clamp((i - lo) / std::max(hi - lo, 0.001), 0.0, 1.0); yf[i] = (float) (1 / ((1 - e) / F + e)); } }
    V x((size_t) N * E); for (int c = 0; c < N; ++c) row(TT.at("token_embd.weight"), ids[c], &x[(size_t) c * E]); if (g3) for (float & v : x) v *= std::sqrt((float) E);
    const char * ex = std::getenv("EXACT"); V keep; if (FILE * f = ex ? std::fopen(ex, "rb") : nullptr) { _fseeki64(f, 0, SEEK_END); keep.resize(_ftelli64(f) / 4); _fseeki64(f, 0, SEEK_SET); if (std::fread(keep.data(), 4, keep.size(), f) != keep.size() || keep.empty() || keep.size() % N) { std::printf("%s is no answer for these ids\n", ex); return 1; } std::fclose(f); }
    const bool nm = arch == "nemotron_h_moe", ink = arch.rfind("inkling2", 0) == 0, sn = arch == "sensenova_loop", mu = arch == "muse-glimmer", v4 = arch == "deepseek4" || nm || ink || sn || mu; if (v4 && keep.empty()) x = mu ? muse_hidden(ids) : sn ? sn_hidden(ids) : ink ? ink_hidden(ids) : nm ? nm_hidden(ids) : v4_hidden(ids);   // (v4: a model of its own file)
    for (int l = 0; l < (keep.empty() && !v4 ? L - (int) kv("nextn_predict_layers", 0) : 0); ++l) {   // (block_count counts the draft block, which is no layer of the model)
        const std::string B = "blk." + std::to_string(l) + "."; sw = SW > 0 && pat > 0 && (l + 1) % pat != 0; V n = vec(B + "attn_norm.weight"), h = x; rms(h, E, &n); rq(h); V y;
        if (has(B + "ssm_out.weight")) {
            const int CD = (2 * HK + HV) * S, R = HV / HK; V p, z; if (!has(B + "ssm_in.weight")) { p = mul(B + "attn_qkv.weight", h); z = mul(B + "attn_gate.weight", h); }
            else { const V a = mul(B + "ssm_in.weight", h); const int W = CD + HV * S, U = W / HK; for (int c = 0; c < N; ++c) for (int t = 0; t < 4; ++t) for (int g = 0; g < HK; ++g) { const int w = t < 2 ? S : R * S, at = t < 2 ? t * S : 2 * S + (t - 2) * w; const float * s = &a[(size_t) c * W + g * U + at]; (t == 3 ? z : p).insert((t == 3 ? z : p).end(), s, s + w); } }   // (an older file: key head by key head)
            V be, al, cv(p.size()), o((size_t) N * HV * S), W((size_t) CD * KC); const V dt = vec(B + "ssm_dt.bias"), A = vec(B + "ssm_a"), nw = vec(B + "ssm_norm.weight");
            if (nx) be = mul(B + "ssm_ba.weight", h); else { be = mul(B + "ssm_beta.weight", h); al = mul(B + "ssm_alpha.weight", h); }
            for (int i = 0; i < CD; ++i) row(TT.at(B + "ssm_conv1d.weight"), i, &W[(size_t) i * KC]);
            par(N, [&](int64_t c) { for (int i = 0; i < CD; ++i) { double t = 0; for (int j = 0; j < KC; ++j) if (c - (KC - 1) + j >= 0) t += (double) W[(size_t) i * KC + j] * p[(size_t) (c - (KC - 1) + j) * CD + i]; cv[(size_t) c * CD + i] = silu((float) t); } });
            // a value head's memory M (S x S), token by token: M = M g; M += beta (v - M k) k'; out = M q / sqrt(S). Its key head: v / R in Qwen3-Next (beta and alpha beside each other there, key head by key head), v % HK in Qwen3.5
            par(HV, [&](int64_t v) { const int kh = (int) (nx ? v / R : v % HK); std::vector<double> M((size_t) S * S), q(S), k(S);
                for (int c = 0; c < N; ++c) { const float * x = &cv[(size_t) c * CD]; double sq = 0, sk = 0; for (int i = 0; i < S; ++i) { q[i] = x[kh * S + i]; k[i] = x[(HK + kh) * S + i]; sq += q[i] * q[i]; sk += k[i] * k[i]; }
                    for (int i = 0; i < S; ++i) { q[i] /= std::sqrt(sq + eps); k[i] /= std::sqrt(sk + eps); }
                    const double br = nx ? be[(size_t) c * 2 * HV + kh * 2 * R + v % R] : be[(size_t) c * HV + v], ar = nx ? be[(size_t) c * 2 * HV + kh * 2 * R + R + v % R] : al[(size_t) c * HV + v];
                    const double b = 1 / (1 + std::exp(-br)), g = std::exp(std::log1p(std::exp(ar + dt[(size_t) v])) * A[(size_t) v]); double ss = 0; float * u = &o[((size_t) c * HV + v) * S];
                    for (int j = 0; j < S; ++j) { double * m = &M[(size_t) j * S], d = 0, t = 0; for (int i = 0; i < S; ++i) { m[i] *= g; d += m[i] * k[i]; } d = b * (x[(2 * HK + v) * S + j] - d); for (int i = 0; i < S; ++i) { m[i] += d * k[i]; t += m[i] * q[i]; } t /= std::sqrt((double) S); ss += t * t; u[j] = (float) t; }
                    const float f = (float) (1 / std::sqrt(ss / S + eps)); for (int j = 0; j < S; ++j) u[j] *= f * nw[j] * silu(z[((size_t) c * HV + v) * S + j]); } });
            rq(o); y = mul(B + "ssm_out.weight", o); for (size_t i = 0; i < x.size(); ++i) x[i] += y[i];
        } else if (has(B + "attn_kv_a_mqa.weight")) {
            // DeepSeek: q and [k | v] through narrow products with a norm between; a head's key is [NP numbers unpacked | nr rotated ones all heads share]. Written as the paper has it:
            // every head's keys and values unpacked (the engine never does that)
            const int R = (int) kv("attention.kv_lora_rank", 0), QL = (int) kv("attention.q_lora_rank", 0); const V kn = vec(B + "attn_kv_a_norm.weight"); V q;
            if (has(B + "attn_q_a.weight")) { q = mul(B + "attn_q_a.weight", h); const V qn = vec(B + "attn_q_a_norm.weight"); rms(q, QL, &qn); rq(q); q = mul(B + "attn_q_b.weight", q); } else q = mul(B + "attn_q.weight", h);
            const V a = mul(B + "attn_kv_a_mqa.weight", h); V c0((size_t) N * R), kr((size_t) N * nr); for (int c = 0; c < N; ++c) { std::copy_n(&a[(size_t) c * (R + nr)], R, &c0[(size_t) c * R]); std::copy_n(&a[(size_t) c * (R + nr) + R], nr, &kr[(size_t) c * nr]); }
            rms(c0, R, &kn); const int QW = (int) (q.size() / N / H), NP = QW - nr; int VD = 0; V kk, vv; auto turn = [&](float * p, int c) { for (int i = 0; i < nr / 2; ++i) { const double th = c * fs * std::pow(rb, -2.0 * i / nr) / yf[i], u = p[2 * i], v = p[2 * i + 1]; p[2 * i] = (float) (u * std::cos(th) - v * std::sin(th)); p[2 * i + 1] = (float) (u * std::sin(th) + v * std::cos(th)); } };
            if (has(B + "attn_kv_b.weight") && !has(B + "attn_k_b.weight")) { const V b = mul(B + "attn_kv_b.weight", c0); const int W = (int) (b.size() / N / H); VD = W - NP; kk.resize((size_t) N * H * NP); vv.resize((size_t) N * H * VD);
                for (size_t i = 0; i < (size_t) N * H; ++i) { std::copy_n(&b[i * W], NP, &kk[i * NP]); std::copy_n(&b[i * W + NP], VD, &vv[i * VD]); } }
            else { const T & tk = TT.at(B + "attn_k_b.weight"), & tv = TT.at(B + "attn_v_b.weight"); if ((int) tk.d[0] != NP || (int) tv.d[0] != R) { std::printf("k_b and v_b in an order not read here\n"); return 1; } VD = (int) tv.d[1]; kk.assign((size_t) N * H * NP, 0); vv.resize((size_t) N * H * VD);
                par(H, [&](int64_t z) { V w(std::max(NP, R)); for (int r = 0; r < R; ++r) { row(tk, z * R + r, w.data()); for (int c = 0; c < N; ++c) for (int i = 0; i < NP; ++i) kk[((size_t) c * H + z) * NP + i] += w[i] * c0[(size_t) c * R + r]; }
                    for (int r = 0; r < VD; ++r) { row(tv, z * VD + r, w.data()); for (int c = 0; c < N; ++c) { double t = 0; for (int i = 0; i < R; ++i) t += (double) w[i] * c0[(size_t) c * R + i]; vv[((size_t) c * H + z) * VD + r] = (float) t; } } }); }
            for (int c = 0; c < N; ++c) { turn(&kr[(size_t) c * nr], c); for (int z = 0; z < H; ++z) turn(&q[((size_t) c * H + z) * QW + NP], c); }
            V o((size_t) N * H * VD); par(N, [&](int64_t c) { std::vector<double> s(c + 1); for (int z = 0; z < H; ++z) { const float * p = &q[((size_t) c * H + z) * QW]; double m = -1e300; for (int64_t j = 0; j <= c; ++j) { double t = 0; const float * k = &kk[((size_t) j * H + z) * NP], * r = &kr[(size_t) j * nr]; for (int i = 0; i < NP; ++i) t += (double) p[i] * k[i]; for (int i = 0; i < nr; ++i) t += (double) p[NP + i] * r[i]; s[j] = t * ym * ym / std::sqrt((double) QW); m = std::max(m, s[j]); }
                double t = 0; for (double & x : s) { x = std::exp(x - m); t += x; } std::vector<double> y(VD); for (int64_t j = 0; j <= c; ++j) for (int i = 0; i < VD; ++i) y[i] += s[j] / t * vv[((size_t) j * H + z) * VD + i]; for (int i = 0; i < VD; ++i) o[((size_t) c * H + z) * VD + i] = (float) y[i]; } });
            rq(o); y = mul(B + "attn_output.weight", o); for (size_t i = 0; i < x.size(); ++i) x[i] += y[i];
        } else {
        V q = mul(B + "attn_q.weight", h), k = mul(B + "attn_k.weight", h), v = mul(B + "attn_v.weight", h);
        auto bias = [&](V & y, const char * s) { if (!has(B + s)) return; const V b = vec(B + s); for (size_t i = 0; i < y.size(); ++i) y[i] += b[i % b.size()]; };
        V og; if (q.size() == (size_t) N * 2 * H * D) { V a((size_t) N * H * D); og.resize(a.size()); for (size_t i = 0; i < a.size(); ++i) { a[i] = q[i / D * 2 * D + i % D]; og[i] = q[i / D * 2 * D + D + i % D]; } q = a; }   // per head [query | output gate]
        bias(q, "attn_q.bias"); bias(k, "attn_k.bias"); bias(v, "attn_v.bias");
        if (has(B + "attn_q_norm.weight")) { const V a = vec(B + "attn_q_norm.weight"), b = vec(B + "attn_k_norm.weight"); rms(q, a.size(), &a); rms(k, b.size(), &b); }
        rot(q); rot(k); V o((size_t) N * H * D);
        par(N, [&](int64_t c) { std::vector<double> s(c + 1); for (int a = 0; a < H; ++a) { const int g = a * G / H; double m = -1e300; const float * p = &q[((size_t) c * H + a) * D];
            const int64_t j0 = sw ? std::max<int64_t>(0, c - SW + 1) : 0; for (int64_t j = 0; j < j0; ++j) s[j] = -1e300; for (int64_t j = j0; j <= c; ++j) { double z = 0; for (int i = 0; i < D; ++i) z += (double) p[i] * k[((size_t) j * G + g) * D + i]; s[j] = z / as; m = std::max(m, s[j]); }
            double t = 0; for (double & z : s) { z = std::exp(z - m); t += z; } std::vector<double> y(D); for (int64_t j = 0; j <= c; ++j) for (int i = 0; i < D; ++i) y[i] += s[j] / t * v[((size_t) j * G + g) * D + i]; for (int i = 0; i < D; ++i) o[((size_t) c * H + a) * D + i] = (float) y[i]; } });
        for (size_t i = 0; i < og.size(); ++i) o[i] /= 1 + std::exp(-og[i]);
        rq(o); y = mul(B + "attn_output.weight", o); if (g3) { n = vec(B + "post_attention_norm.weight"); rms(y, E, &n); } for (size_t i = 0; i < x.size(); ++i) x[i] += y[i];
        }
        n = vec(B + (HK ? "post_attention_norm.weight" : "ffn_norm.weight")); h = x; rms(h, E, &n);
        if (has(B + "ffn_gate_inp.weight")) {                                     // the likeliest NU experts of a softmax over all, their chances made to add up to 1 (OLMoE: not)
            const int NU = (int) kv("expert_used_count", 0), NE = (int) kv("expert_count", 0); const bool sig = ds && kv("expert_gating_func", 0) == 2, renorm = ds ? kv("expert_weights_norm", 0) != 0 : arch != "olmoe"; const double ws = ds ? kv("expert_weights_scale", 1) : 1; V eb(NE, 0.f); if (sig && has(B + "exp_probs_b.bias")) eb = vec(B + "exp_probs_b.bias"); else if (sig && has(B + "exp_probs_b.weight")) eb = vec(B + "exp_probs_b.weight");
            const V h0 = h; auto mul2 = [&](const std::string & s, const V & a) { const V w = vec(s); V r(N); for (int c = 0; c < N; ++c) { double t = 0; for (int i = 0; i < E; ++i) t += (double) w[i] * a[(size_t) c * E + i]; r[c] = (float) t; } return r; };
            V lg = mul(B + "ffn_gate_inp.weight", h); std::vector<std::vector<std::pair<int, float>>> who(NE); rq(h);
            if (ds) for (int c = 0; c < N; ++c) { const float * p = &lg[(size_t) c * NE]; std::vector<double> pr(NE); double s = 0, t = 0; const float m = *std::max_element(p, p + NE); for (int e = 0; e < NE; ++e) s += pr[e] = sig ? 1 / (1 + std::exp(-(double) p[e])) : std::exp((double) p[e] - m); if (!sig) for (double & z : pr) z /= s;
                std::vector<int> o(NE); for (int e = 0; e < NE; ++e) o[e] = e; std::partial_sort(o.begin(), o.begin() + NU, o.end(), [&](int i, int j) { return pr[i] + eb[i] > pr[j] + eb[j]; }); for (int i = 0; i < NU; ++i) t += pr[o[i]]; for (int i = 0; i < NU; ++i) who[o[i]].push_back({c, (float) (pr[o[i]] / (renorm ? t : 1) * ws)}); }
            else for (int c = 0; c < N; ++c) { const float * p = &lg[(size_t) c * NE]; const float m = *std::max_element(p, p + NE); double s = 0, t = 0; for (int e = 0; e < NE; ++e) s += std::exp((double) p[e] - m);
                std::vector<int> o(NE); for (int e = 0; e < NE; ++e) o[e] = e; std::partial_sort(o.begin(), o.begin() + NU, o.end(), [&](int i, int j) { return p[i] > p[j]; });
                for (int i = 0; i < NU; ++i) t += std::exp((double) p[o[i]] - m) / s; for (int i = 0; i < NU; ++i) who[o[i]].push_back({c, (float) (std::exp((double) p[o[i]] - m) / s / (renorm ? t : 1))}); }
            for (int e = 0; e < NE; ++e) { if (e == 0 && has(B + "ffn_gate_shexp.weight")) {
                    const V sg = ds ? V(N, 1e30f) : mul2(B + "ffn_gate_inp_shexp.weight", h0); V g = mul(B + "ffn_gate_shexp.weight", h), u = mul(B + "ffn_up_shexp.weight", h); for (size_t i = 0; i < g.size(); ++i) g[i] = silu(g[i]) * u[i];
                    rq(g); const V y = mul(B + "ffn_down_shexp.weight", g); for (int c = 0; c < N; ++c) for (int i = 0; i < E; ++i) x[(size_t) c * E + i] += y[(size_t) c * E + i] / (1 + std::exp(-sg[c])); }
                if (who[e].empty()) continue; V in; for (auto & w : who[e]) in.insert(in.end(), &h[(size_t) w.first * E], &h[(size_t) w.first * E] + E);
                V g = mul(B + "ffn_gate_exps.weight", in, e), u = mul(B + "ffn_up_exps.weight", in, e); for (size_t i = 0; i < g.size(); ++i) g[i] = g[i] / (1 + std::exp(-g[i])) * u[i];
                rq(g); const V y = mul(B + "ffn_down_exps.weight", g, e); for (size_t j = 0; j < who[e].size(); ++j) for (int i = 0; i < E; ++i) x[(size_t) who[e][j].first * E + i] += who[e][j].second * y[j * E + i]; }
            continue;
        }
        rq(h); V g = mul(B + "ffn_gate.weight", h), u = mul(B + "ffn_up.weight", h); for (size_t i = 0; i < g.size(); ++i) g[i] = act(g[i]) * u[i];
        rq(g); y = mul(B + "ffn_down.weight", g); if (g3) { n = vec(B + "post_ffw_norm.weight"); rms(y, E, &n); } for (size_t i = 0; i < x.size(); ++i) x[i] += y[i];
    }
    V n = vec((nm || sn) && std::getenv("MTP_HIDDEN") ? "blk." + std::to_string(L - 1) + ".nextn.shared_head_norm.weight" : "output_norm.weight"); rms(x, E, &n); rq(x); V lg = !keep.empty() ? keep : mul(has("output.weight") ? "output.weight" : "token_embd.weight", x); if (ink && keep.empty()) { const size_t a = lg.size() / N, b = (size_t) kv("vocab_size_unpadded", (double) a); const float cap = (float) kv("final_logit_softcapping", 0); V z; for (int c = 0; c < N; ++c) for (size_t i = 0; i < b; ++i) { const float v = lg[c * a + i]; z.push_back(cap > 0 ? cap * std::tanh(v / cap) : v); } lg = z; }
    if (mu && keep.empty()) { const float sc = (float) kv("logit_scale", 1), cap = (float) kv("final_logit_softcapping", 0); for (float & v : lg) { v *= sc; if (cap > 0) v = cap * std::tanh(v / cap); } }   // Muse: the logits scaled, then capped
    if (ex && keep.empty()) if (FILE * f = std::fopen(ex, "wb")) { std::fwrite(lg.data(), 4, lg.size(), f); std::fclose(f); } const size_t W = lg.size() / N; double nll = 0;
    for (int c = 0; c < N; ++c) { float * p = &lg[c * W]; const float m = *std::max_element(p, p + W); double s = 0; for (size_t i = 0; i < W; ++i) s += std::exp((double) p[i] - m); for (size_t i = 0; i < W; ++i) p[i] = (float) (p[i] - m - std::log(s)); if (c + 1 < N) nll -= p[ids[c + 1]]; }
    std::printf("exact: perplexity %.3f over %d tokens\n", std::exp(nll / (N - 1)), N);
    for (int f = 3; f < argc; ++f) {
        std::ifstream in(argv[f]); double kl = 0, worst = 0; int cnt = 0, top = 0, at = 0;
        for (std::string line; std::getline(in, line);) { std::stringstream ss(line); int c; if (!(ss >> c) || c >= N) continue; std::map<int, double> P; std::pair<double, int> b{-1e9, -1}; double lo = 0; for (std::string w; ss >> w;) { const size_t j = w.find(':'); const int i = std::stoi(w); const double z = std::stod(w.substr(j + 1)); P[i] = z; b = std::max(b, {z, i}); lo = std::min(lo, z); }
            if (P.size() < 2) continue;
            const float * p = &lg[c * W]; std::vector<int> o(W); for (size_t i = 0; i < W; ++i) o[i] = (int) i; std::partial_sort(o.begin(), o.begin() + 50, o.end(), [&](int i, int j) { return p[i] > p[j]; });
            double z = 0; for (int i = 0; i < 50; ++i) z += std::exp((double) p[o[i]]) * (p[o[i]] - (P.count(o[i]) ? P[o[i]] : lo - 1)); kl += z; if (z > worst) { worst = z; at = c; } ++cnt; top += o[0] == b.second; }
        std::printf("%-14s %d positions: mean KL %.5f, worst %.4f (at %d), same first word %.1f%%\n", argv[f], cnt, kl / std::max(cnt, 1), worst, at, 100.0 * top / std::max(cnt, 1));
    }
}
