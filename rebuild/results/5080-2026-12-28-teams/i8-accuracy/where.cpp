// where.cpp DATADIR PREFIX IDS LAYER NTOK : where gemm_i8's error comes from, worked out on the processor in doubles, on real weight rows and inputs.
// Inputs: the tokens' embeddings through the layer's own norms (attention and feed-forward inputs), and for the down matrix silu(gate x) * (up x) of those: real numbers
// of layer LAYER's shapes, but not the stream a real layer LAYER > 0 would see (no layers are run before it).
// Each line: the weights' form x the inputs' form -> rms error of the outputs / rms of the exact outputs (exact: the file's weights, float inputs).
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>
#include <algorithm>
typedef std::vector<float> V;
static std::string dir, pre;
static std::vector<uint8_t> blob(const std::string & n) { FILE * f = fopen((dir + "/" + pre + "." + n + ".bin").c_str(), "rb"); if (!f) { printf("no %s\n", n.c_str()); exit(1); }
    fseek(f, 0, SEEK_END); long long s = _ftelli64(f); fseek(f, 0, SEEK_SET); std::vector<uint8_t> b((size_t) s); fread(b.data(), 1, b.size(), f); fclose(f); return b; }
static float h2f(uint16_t h) { int e = (h >> 10) & 31, m = h & 1023; float v = e == 0 ? std::ldexp((float) m, -24) : std::ldexp((float) (m + 1024), e - 25); return h & 0x8000 ? -v : v; }
struct Q8 { std::vector<uint8_t> b; int K; int64_t M; const uint8_t * row(int64_t r) const { return b.data() + r * (K / 32 * 34); }
    void get(int64_t r, float * o) const { const uint8_t * p = row(r); for (int u = 0; u < K / 32; ++u) { uint16_t h; memcpy(&h, p + 34 * u, 2); float d = h2f(h); for (int i = 0; i < 32; ++i) o[32 * u + i] = (float) (int8_t) p[34 * u + 2 + i] * d; } } };
static Q8 q8(const std::string & n, int K) { Q8 q; q.b = blob(n); q.K = K; q.M = (int64_t) q.b.size() / (K / 32 * 34); return q; }
// v rounded to 8-bit codes with one scale for every `run` numbers (run 0: the whole row), bits: 8 -> codes -127..127
static void rq(const float * v, float * o, int K, int run, int top = 127) { if (!run) run = K; for (int a = 0; a < K; a += run) { float mx = 0; for (int i = a; i < a + run; ++i) mx = std::max(mx, std::fabs(v[i]));
    const float r = mx > 0 ? (float) top / mx : 0, d = mx / top; for (int i = a; i < a + run; ++i) o[i] = (float) std::nearbyint(v[i] * r) * d; } }
static uint16_t f2h(float f) { // round to nearest even
    uint32_t x; memcpy(&x, &f, 4); uint32_t s = (x >> 16) & 0x8000, a = x & 0x7fffffff; if (a >= 0x47800000) return s | 0x7c00; if (a < 0x33000000) return s;
    int e = (int) (a >> 23) - 127; uint32_t m = (a & 0x7fffff) | 0x800000; int sh = e < -14 ? 13 + (-14 - e) : 13; uint32_t q = m >> sh, rem = m & ((1u << sh) - 1), half = 1u << (sh - 1);
    if (rem > half || (rem == half && (q & 1))) ++q; if (e < -14) return s | q; return s | (uint16_t) (((e + 15) << 10) + (q - 1024)); }
static void tof16(const float * v, float * o, int K) { for (int i = 0; i < K; ++i) o[i] = h2f(f2h(v[i])); }
int main(int argc, char ** argv) {
    dir = argv[1]; pre = argv[2]; const int L = atoi(argv[4]), N = atoi(argv[5]); const std::string bl = "blk." + std::to_string(L) + ".";
    std::vector<int> ids; { FILE * f = fopen(argv[3], "r"); int v; while ((int) ids.size() < N + 300 && fscanf(f, "%d", &v) == 1) ids.push_back(v); fclose(f); ids.erase(ids.begin(), ids.begin() + 300); }
    const int E = 3072 * 0 + (int) (blob(bl + "attn_norm.weight").size() / 4);
    Q8 emb = q8("token_embd.weight", E);
    auto normed = [&](const char * n) { auto g = blob(bl + n); V x((size_t) N * E); for (int t = 0; t < N; ++t) { float * o = &x[(size_t) t * E]; emb.get(ids[t], o); double s = 0; for (int i = 0; i < E; ++i) s += (double) o[i] * o[i];
        const float r = (float) (1.0 / std::sqrt(s / E + 1e-5)); for (int i = 0; i < E; ++i) { float gg; memcpy(&gg, &g[4 * i], 4); o[i] *= r * gg; } } return x; };
    V xa = normed("attn_norm.weight"), xf = normed("ffn_norm.weight");
    Q8 wq = q8(bl + "attn_q.weight", E), wu = q8(bl + "ffn_up.weight", E), wg = q8(bl + "ffn_gate.weight", E); const int F = (int) wu.M; Q8 wd = q8(bl + "ffn_down.weight", F);
    V xd((size_t) N * F);
    #pragma omp parallel for
    for (int r = 0; r < F; ++r) { V a(E), b(E); wg.get(r, a.data()); wu.get(r, b.data()); for (int t = 0; t < N; ++t) { double g = 0, u = 0; const float * x = &xf[(size_t) t * E];
        for (int k = 0; k < E; ++k) { g += (double) a[k] * x[k]; u += (double) b[k] * x[k]; } xd[(size_t) t * F + r] = (float) (g / (1 + std::exp(-g)) * u); } }
    if (argc > 6) { auto dump = [&](const char * n, const V & v) { FILE * f = fopen((std::string(argv[6]) + "." + n + ".f32").c_str(), "wb"); fwrite(v.data(), 4, v.size(), f); fclose(f); };
        dump("attn", xa); dump("ffn", xf); dump("down", xd); printf("inputs of %d tokens written\n", N); return 0; }     // (where.exe ... NTOK OUT: the three inputs as floats, [token][K], for i8o_gpu)
    struct Case { const char * name; const Q8 * w; const V * x; int K; } cases[] = {{"attn_q", &wq, &xa, E}, {"ffn_up", &wu, &xf, E}, {"ffn_down", &wd, &xd, F}};
    for (const Case & c : cases) {
        const int K = c.K, R = (int) std::min<int64_t>(c.w->M, 384), st = (int) (c.w->M / R);
        // forms of the inputs
        const char * xn[] = {"float", "a8/32 (old)", "a8 then /64", "a8 then /128", "a8 then /256", "a8 then /row", "float to /64", "float to /128", "float to /256", "float to /row", "a8 then f16", "float to f16", "float to 9 bits /128", "float to 10 bits /128"};
        const int NX = 14; std::vector<V> X(NX, V((size_t) N * K));
        for (int t = 0; t < N; ++t) { const float * x = c.x->data() + (size_t) t * K; auto o = [&](int i) { return &X[i][(size_t) t * K]; };
            memcpy(o(0), x, K * 4); for (int a = 0; a < K; a += 32) { float mx = 0; for (int i = a; i < a + 32; ++i) mx = std::max(mx, std::fabs(x[i])); const float d = mx / 127.0f; for (int i = a; i < a + 32; ++i) o(1)[i] = mx == 0 ? 0 : std::round(x[i] / d) * d; }
            rq(o(1), o(2), K, 64); rq(o(1), o(3), K, 128); rq(o(1), o(4), K, 256); rq(o(1), o(5), K, 0); rq(x, o(6), K, 64); rq(x, o(7), K, 128); rq(x, o(8), K, 256); rq(x, o(9), K, 0);
            tof16(o(1), o(10), K); tof16(x, o(11), K); rq(x, o(12), K, 128, 255); rq(x, o(13), K, 128, 511); }
        const char * wn[] = {"file's own", "then /64", "then /128", "then /256", "then /row", "own codes, scales as 10-bit multipliers /128", "then f16", "two digits /128 (16 bits)"};
        const int NW = 8; std::vector<V> Wf(NW, V((size_t) R * K));
        for (int r = 0; r < R; ++r) { auto o = [&](int i) { return &Wf[i][(size_t) r * K]; }; c.w->get((int64_t) r * st, o(0)); rq(o(0), o(1), K, 64); rq(o(0), o(2), K, 128); rq(o(0), o(3), K, 256); rq(o(0), o(4), K, 0);
            const uint8_t * p = c.w->row((int64_t) r * st); for (int a = 0; a < K; a += 128) { float d[4], mx = 0; for (int u = 0; u < 4; ++u) { uint16_t h; memcpy(&h, p + 34 * (a / 32 + u), 2); d[u] = h2f(h); mx = std::max(mx, d[u]); }
                for (int u = 0; u < 4; ++u) { const float m = mx > 0 ? std::nearbyint(d[u] / mx * 1023.0f) : 0; for (int i = 0; i < 32; ++i) o(5)[a + 32 * u + i] = (float) (int8_t) p[34 * (a / 32 + u) + 2 + i] * m * (mx / 1023.0f); } }
            tof16(o(0), o(6), K); rq(o(0), o(7), K, 128, 127 * 254); }
        std::vector<double> ex((size_t) R * N); double n2 = 0;
        auto prod = [&](const V & w, const V & x, std::vector<double> & y) {
            #pragma omp parallel for
            for (int r = 0; r < R; ++r) for (int t = 0; t < N; ++t) { double s = 0; const float * a = &w[(size_t) r * K], * b = &x[(size_t) t * K]; for (int k = 0; k < K; ++k) s += (double) a[k] * b[k]; y[(size_t) r * N + t] = s; } };
        prod(Wf[0], X[0], ex); for (double v : ex) n2 += v * v;
        // how unequal the blocks of a run are: mean over runs of 4 max128^2 / sum of the four max32^2 (1: all four alike)
        double ux = 0, uw = 0; long nx = 0, nw = 0; auto uneq = [&](const float * v, double & u, long & n) { for (int a = 0; a + 128 <= K; a += 128) { double s = 0, m = 0; for (int b = 0; b < 4; ++b) { float mx = 0; for (int i = 0; i < 32; ++i) mx = std::max(mx, std::fabs(v[a + 32 * b + i])); s += (double) mx * mx; m = std::max(m, (double) mx * mx); } if (s > 0) { u += 4 * m / s; ++n; } } };
        for (int t = 0; t < N; ++t) uneq(&X[0][(size_t) t * K], ux, nx); for (int r = 0; r < R; ++r) uneq(&Wf[0][(size_t) r * K], uw, nw);
        printf("\n== layer %d %s: %d rows of %lld (every %d), K %d, %d tokens. A run's largest block against its four (1 = alike): inputs %.2f, weights %.2f\n", L, c.name, R, (long long) c.w->M, st, K, N, ux / nx, uw / nw);
        std::vector<double> y(ex.size());
        auto line = [&](int wi, int xi, const char * tag) { prod(Wf[wi], X[xi], y); double e = 0; for (size_t i = 0; i < y.size(); ++i) e += (y[i] - ex[i]) * (y[i] - ex[i]); printf("  %-46s x %-22s %.5f  %s\n", wn[wi], xn[xi], std::sqrt(e / n2), tag); fflush(stdout); return std::sqrt(e / n2); };
        const double old_ = line(0, 1, "<- the old kernels"), now = line(2, 3, "<- gemm_i8 as it is");
        printf("  (as it is / old: %.2f times the error, %.2f times its square)\n", now / old_, now * now / old_ / old_);
        line(2, 0, "(a) only the weights rounded again, /128"); line(0, 3, "(b) only the inputs rounded again, /128"); line(0, 7, "(b') inputs rounded once, straight to /128"); line(2, 1, "weights /128, inputs as old");
        line(1, 0, "(c) weights alone, run 64"); line(3, 0, "(c) weights alone, run 256"); line(4, 0, "(c) weights alone, whole row");
        line(0, 2, "(c) inputs alone, run 64"); line(0, 4, "(c) inputs alone, run 256"); line(0, 5, "(c) inputs alone, whole row"); line(0, 6, ""); line(0, 8, ""); line(0, 9, "");
        line(5, 1, "fix: own codes, integer scales; inputs as old"); line(5, 3, "fix: own codes, integer scales; inputs /128"); line(7, 3, "fix: weights in 16 bits; inputs /128");
        line(6, 10, "fix: both sides f16 from the old 8-bit inputs"); line(6, 11, "fix: both sides f16 from floats"); line(0, 12, "inputs 9 bits"); line(0, 13, "inputs 10 bits");
    }
}
