// to_nvfp4 IN.gguf OUT.gguf: a TEST file. IN's routed experts turned into NVFP4 (blocks of 64 with a scale an expert beside them, as NVIDIA's files have
// them), all else as it was, so the engine's NVFP4 path can be run with a family no NVFP4 file is at hand for. Not a good quantization: made from a file that is
// already 4-bit. Build: to_nvfp4.bat OUTDIR
#define main plain_ref_main
#include "plain_ref.cpp"
#undef main
static float value(uint8_t c) { const int e = c >> 3, m = c & 7; return e ? std::ldexp(1 + m / 8.f, e - 7) : std::ldexp((float) m, -9); }
static std::vector<float> table() { std::vector<float> v; for (int c = 0; c < 127; ++c) v.push_back(value((uint8_t) c)); return v; }
static const std::vector<float> VT = table();
static uint8_t code(float x) {                                                    // the nearest unsigned 8-bit float (4 exponent bits, 3 of fraction)
    const int i = (int) (std::lower_bound(VT.begin(), VT.end(), x) - VT.begin()); return (uint8_t) (i >= 127 ? 126 : i > 0 && x - VT[i - 1] < VT[i] - x ? i - 1 : i);
}
struct Out { std::string n; T t; uint64_t size; const T * from; int kind; };      // kind: 0 copied, 1 NVFP4, 2 its scales
int main(int argc, char ** argv) {
    if (argc < 3) return 1;
    open(argv[1]);
    uint64_t a = 24, nk; std::memcpy(&nk, mm + 16, 8);                            // the settings, copied as they are: find where they end
    auto u32 = [&] { uint32_t v; std::memcpy(&v, mm + a, 4); a += 4; return v; }; auto u64 = [&] { uint64_t v; std::memcpy(&v, mm + a, 8); a += 8; return v; };
    auto str = [&] { const uint64_t n = u64(); a += n; };
    static const int sz[13] = {1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8};
    for (uint64_t i = 0; i < nk; ++i) { str(); const uint32_t t = u32(); if (t == 8) str(); else if (t == 9) { const uint32_t e = u32(); const uint64_t n = u64(); if (e == 8) for (uint64_t j = 0; j < n; ++j) str(); else a += n * sz[e]; } else a += sz[t]; }
    std::vector<Out> outs; std::vector<std::pair<uint64_t, std::string>> order; for (auto & e : TT) order.push_back({e.second.o, e.first}); std::sort(order.begin(), order.end());
    uint64_t at = 0; auto put = [&](Out o) { o.t.o = at; at += (o.size + 31) / 32 * 32; outs.push_back(o); };
    for (auto & [off, n] : order) { const T & t = TT[n]; uint64_t c = 1; for (uint64_t d : t.d) c *= d;
        if (n.find("_exps.weight") != n.npos) { T x = t; x.t = 40; put({n, x, c / 64 * 36, &t, 1}); T s; s.t = 0; s.d = {t.d[2]}; put({n.substr(0, n.size() - 6) + "scale", s, t.d[2] * 4, &t, 2}); }
        else { const uint64_t size = t.t == 0 ? c * 4 : t.t == 1 || t.t == 30 ? c * 2 : t.t == 8 ? c / 32 * 34 : t.t == 12 ? c / 256 * 144 : t.t == 14 ? c / 256 * 210 : 0; if (!size) { std::printf("type %u isn't copied here\n", t.t); return 1; } put({n, t, size, &t, 0}); } }
    if (K.count("general.alignment") && K["general.alignment"] != 32) { std::printf("an alignment other than 32\n"); return 1; }
    std::ofstream f(argv[2], std::ios::binary); auto w32 = [&](uint32_t v) { f.write((const char *) &v, 4); }; auto w64 = [&](uint64_t v) { f.write((const char *) &v, 8); };
    f.write((const char *) mm, 8); w64(outs.size()); f.write((const char *) mm + 16, (std::streamsize) (a - 16));
    for (auto & o : outs) { w64(o.n.size()); f.write(o.n.data(), (std::streamsize) o.n.size()); w32((uint32_t) o.t.d.size()); for (uint64_t d : o.t.d) w64(d); w32(o.t.t); w64(o.t.o); }
    auto pad = [&] { while ((uint64_t) f.tellp() % 32) f.put(0); }; pad();
    static const float kv[8] = {0, .5f, 1, 1.5f, 2, 3, 4, 6}; V scales; double err = 0, all = 0;
    for (auto & o : outs) {
        if (o.kind == 0) f.write((const char *) mm + base + o.from->o, (std::streamsize) o.size);
        else if (o.kind == 2) f.write((const char *) scales.data(), (std::streamsize) o.size);
        else {
            const int64_t k = (int64_t) o.from->d[0], r = (int64_t) o.from->d[1], ne = (int64_t) o.from->d[2]; std::vector<uint8_t> q(o.size); scales.assign((size_t) ne, 1); std::vector<double> es((size_t) ne), as((size_t) ne);
            par(ne, [&](int64_t e) { V w((size_t) (k * r)); float m = 0; for (int64_t i = 0; i < r; ++i) row(*o.from, e * r + i, &w[i * k]); for (float v : w) m = std::max(m, std::fabs(v));
                const float s = m > 0 ? m / (6 * 448.f) : 1; scales[(size_t) e] = s;      // (448: the largest block scale an 8-bit float holds)
                for (int64_t b = 0; b < k * r / 64; ++b) { uint8_t * p = &q[(size_t) ((e * k * r / 64 + b) * 36)];
                    for (int g = 0; g < 4; ++g) { const float * x = &w[b * 64 + g * 16]; float t = 0; for (int i = 0; i < 16; ++i) t = std::max(t, std::fabs(x[i])); p[g] = code(t / s / 6); const float d = value(p[g]) * s;
                        for (int i = 0; i < 16; ++i) { const float u = d > 0 ? std::fabs(x[i]) / d : 0; int n = 0; for (int j = 1; j < 8; ++j) if (std::fabs(u - kv[j]) < std::fabs(u - kv[n])) n = j;
                            const float h = kv[n] * d; es[e] += (h - std::fabs(x[i])) * (h - std::fabs(x[i])); as[e] += x[i] * x[i]; const int c = n | (x[i] < 0 ? 8 : 0); p[4 + g * 8 + i % 8] |= (uint8_t) (i < 8 ? c : c << 4); } } } });
            f.write((const char *) q.data(), (std::streamsize) q.size()); for (double v : es) err += v; for (double v : as) all += v;
        }
        pad();
    }
    std::printf("written, %.2f GB, the experts' numbers off by %.1f%% on average\n", (double) f.tellp() / 1e9, 100 * std::sqrt(err / all));
}
