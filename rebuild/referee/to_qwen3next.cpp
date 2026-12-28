// to_qwen3next IN.gguf OUT.gguf [LAYERS]: a TEST file. A Qwen3.5 / 3.6 model with experts, written as Qwen3-Next stores the same maths: value heads grouped by key
// head (not tiled), beta and alpha in one matrix, key head by key head (ssm_ba). It must answer as IN does. ssm_out's columns change places too, inside its blocks,
// so it becomes Q8_0. LAYERS (a multiple of 4): only the first so many, each with twice the experts (its own, and those of the layer LAYERS further on, by turns)
// and 10 used a word, as Qwen3-Next's 80B has; what that writes means nothing, but the exact answer can be worked out. OLD=1 in the
// environment: q, k, v and the gate in one tensor, key head by key head (ssm_in), as the first Qwen3-Next files have them. Build: to_qwen3next.bat OUTDIR
#define main plain_ref_main
#include "plain_ref.cpp"
#undef main
struct Out { std::string n; T t; uint64_t size; int kind; const T * a; const T * b; };  // kind: 0 copied, 1 rows moved, 2 columns moved, 3 beta and alpha, 4 heads of the settings, 5 two layers' experts by turns
static uint64_t bytes(const T & t) { uint64_t c = 1; for (uint64_t d : t.d) c *= d; const uint64_t s = t.t == 0 ? c * 4 : t.t == 1 || t.t == 30 ? c * 2 : t.t == 8 ? c / 32 * 34 : t.t == 12 ? c / 256 * 144 : t.t == 14 ? c / 256 * 210 : 0; if (!s) { std::printf("type %u isn't copied here\n", t.t); std::exit(1); } return s; }
int main(int argc, char ** argv) {
    if (argc < 3) return 1;
    open(argv[1]); if (arch != "qwen35moe") { std::printf("not a qwen35moe file\n"); return 1; }
    const std::string A = arch + "."; const int HK = (int) K[A + "ssm.group_count"], HV = (int) K[A + "ssm.time_step_rank"], S = (int) K[A + "ssm.state_size"], R = HV / HK, L = argc > 3 ? std::atoi(argv[3]) : 0;
    const bool old = std::getenv("OLD") != nullptr;
    auto from = [&](int v) { return v / R + v % R * HK; };                        // grouped value head v's place in IN
    std::ofstream f(argv[2], std::ios::binary); auto w32 = [&](uint32_t v) { f.write((const char *) &v, 4); }; auto w64 = [&](uint64_t v) { f.write((const char *) &v, 8); }; auto ws = [&](const std::string & s) { w64(s.size()); f.write(s.data(), (std::streamsize) s.size()); };
    uint64_t a = 24, nk, kept = 0; std::memcpy(&nk, mm + 16, 8); std::string kvs;  // the settings, renamed
    auto u32 = [&] { uint32_t v; std::memcpy(&v, mm + a, 4); a += 4; return v; }; auto u64 = [&] { uint64_t v; std::memcpy(&v, mm + a, 8); a += 8; return v; }; auto str = [&] { const uint64_t n = u64(); std::string s((const char *) mm + a, n); a += n; return s; };
    static const int sz[13] = {1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8};
    for (uint64_t i = 0; i < nk; ++i) { std::string k = str(); const uint64_t v0 = a; const uint32_t t = u32(); if (t == 8) str(); else if (t == 9) { const uint32_t e = u32(); const uint64_t n = u64(); if (e == 8) for (uint64_t j = 0; j < n; ++j) str(); else a += n * sz[e]; } else a += sz[t];
        std::string v((const char *) mm + v0, a - v0); if (k.find("dimension_sections") != k.npos || k.find("nextn") != k.npos) continue;
        if (k == "general.architecture") { v.resize(4); const uint64_t n = 9; v.append((const char *) &n, 8); v += "qwen3next"; }
        auto num = [&](uint32_t x) { std::memcpy(&v[4], &x, 4); }; if (L && k == A + "block_count") num(L); if (L && k == A + "expert_count") num(2 * (uint32_t) K[k]); if (L && k == A + "expert_used_count") num(10);
        if (k.rfind(A, 0) == 0) k = "qwen3next." + k.substr(A.size()); const uint64_t n = k.size(); kvs.append((const char *) &n, 8); kvs += k; kvs += v; ++kept; }
    std::vector<Out> outs; std::vector<std::pair<uint64_t, std::string>> order; for (auto & e : TT) order.push_back({e.second.o, e.first}); std::sort(order.begin(), order.end()); uint64_t at = 0;
    for (auto & [off, n] : order) { const T & t = TT[n]; T x = t; int kind = 0; const T * b = nullptr; std::string o = n; int l = -1; auto is = [&](const char * s) { return n.size() > std::strlen(s) && n.compare(n.size() - std::strlen(s), std::string::npos, s) == 0; };
        if (std::sscanf(n.c_str(), "blk.%d.", &l) == 1 && l >= (L ? L : (int) (K[A + "block_count"] - K[A + "nextn_predict_layers"]))) continue;
        if (is("attn_qkv.weight") || is("attn_gate.weight") || is("ssm_conv1d.weight")) kind = 1; else if (is("ssm_out.weight")) { kind = 2; x.t = 8; } else if (is("ssm_dt.bias") || is("ssm_a")) kind = 4;
        if (old && is("attn_gate.weight")) continue; if (old && is("attn_qkv.weight")) { kind = 6; o = n.substr(0, n.size() - 15) + "ssm_in.weight"; b = &TT[n.substr(0, n.size() - 15) + "attn_gate.weight"]; if (b->t != t.t) { std::printf("qkv and gate of two types\n"); return 1; } x.d[1] += b->d[1]; }
        if (is("ssm_alpha.weight")) continue; if (is("ssm_beta.weight")) { kind = 3; o = n.substr(0, n.size() - 11) + "ba.weight"; b = &TT[n.substr(0, n.size() - 11) + "alpha.weight"]; if (b->t != t.t) { std::printf("beta and alpha of two types\n"); return 1; } x.d[1] *= 2; }
        else if (L && (is("_exps.weight") || is("ffn_gate_inp.weight"))) { kind = 5; b = &TT[n.substr(0, 4) + std::to_string(l + L) + n.substr(n.find('.', 4))]; if (b->t != t.t || b->d != t.d) { std::printf("%s: two types\n", n.c_str()); return 1; } x.d.back() *= 2; }
        x.o = at; const uint64_t s = bytes(x); at += (s + 31) / 32 * 32; outs.push_back({o, x, s, kind, &t, b}); }
    f.write((const char *) mm, 8); w64(outs.size()); w64(kept); f.write(kvs.data(), (std::streamsize) kvs.size());
    for (auto & o : outs) { ws(o.n); w32((uint32_t) o.t.d.size()); for (uint64_t d : o.t.d) w64(d); w32(o.t.t); w64(o.t.o); }
    auto pad = [&] { while ((uint64_t) f.tellp() % 32) f.put(0); }; pad();
    for (auto & o : outs) { const uint8_t * p = mm + base + o.a->o; const uint64_t rows = o.a->d.size() > 1 ? o.a->d[1] : 0, rb = rows ? bytes(*o.a) / rows : 0; auto w = [&](const uint8_t * q, uint64_t n) { f.write((const char *) q, (std::streamsize) n); };
        if (o.kind == 0) w(p, o.size);
        else if (o.kind == 1) { const uint64_t v0 = rows - (uint64_t) HV * S; w(p, v0 * rb); for (int v = 0; v < HV; ++v) w(p + (v0 + (uint64_t) from(v) * S) * rb, S * rb); }   // (the value heads are the last rows; the gate: all of them)
        else if (o.kind == 3) { const uint8_t * q = mm + base + o.b->o; for (int h = 0; h < HK; ++h) { for (int g = 0; g < R; ++g) w(p + from(h * R + g) * rb, rb); for (int g = 0; g < R; ++g) w(q + from(h * R + g) * rb, rb); } }
        else if (o.kind == 6) { const uint8_t * z = mm + base + o.b->o; for (int h = 0; h < HK; ++h) { w(p + (uint64_t) h * S * rb, S * rb); w(p + (uint64_t) (HK + h) * S * rb, S * rb);
                for (int g = 0; g < R; ++g) w(p + (uint64_t) (2 * HK + from(h * R + g)) * S * rb, S * rb); for (int g = 0; g < R; ++g) w(z + (uint64_t) from(h * R + g) * S * rb, S * rb); } }
        else if (o.kind == 4) for (int v = 0; v < HV; ++v) w(p + 4 * from(v), 4);
        else if (o.kind == 5) { const uint8_t * q = mm + base + o.b->o; const uint64_t ne = o.a->d.back(), eb = bytes(*o.a) / ne; for (uint64_t e = 0; e < ne; ++e) { w(p + e * eb, eb); w(q + e * eb, eb); } }
        else { const int64_t k = (int64_t) o.a->d[0]; std::vector<uint8_t> out(o.size); par((int64_t) rows, [&](int64_t r) { V x((size_t) k), y((size_t) k); row(*o.a, r, x.data()); for (int v = 0; v < HV; ++v) std::copy_n(&x[(size_t) from(v) * S], S, &y[(size_t) v * S]);
                for (int64_t b = 0; b < k / 32; ++b) { float m = 0; for (int i = 0; i < 32; ++i) m = std::max(m, std::fabs(y[b * 32 + i])); uint8_t * q = &out[(size_t) (r * k / 32 + b) * 34];
                    const float d0 = m / 127; int e = d0 > 0 ? std::max(-14, std::ilogb(d0)) : -14; int fr = d0 > 0 ? (int) std::ceil(std::ldexp(d0, 10 - e)) : 0; if (fr >= 2048) { fr = 1024; ++e; } const uint16_t hf = (uint16_t) (fr >= 1024 ? (e + 15) << 10 | (fr - 1024) : fr); std::memcpy(q, &hf, 2); const float d = half(hf);
                    for (int i = 0; i < 32; ++i) q[2 + i] = (uint8_t) (int8_t) (d > 0 ? std::lround(y[b * 32 + i] / d) : 0); } }); w(out.data(), out.size()); }
        pad(); }
    std::printf("written, %.2f GB, %zu tensors\n", (double) f.tellp() / 1e9, outs.size()); return f ? 0 : 1;
}
