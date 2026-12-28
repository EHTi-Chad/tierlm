// PR #2 SIMD scan vs the old scalar scan on adversarial rows: NaN, +-inf, signed zeros, heavy ties, unaligned starts.
#include "sampler.h"
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <vector>
namespace old_server {
struct Sampling { float temperature = 0.7f, top_p = 0.9f, min_p = 0.05f, repeat_penalty = 1.1f; float presence_penalty = 0.0f, frequency_penalty = 0.0f; int top_k = 40, repeat_last_n = 64; };
int32_t sample(const float*, size_t, const Sampling&, const std::vector<int32_t>&, std::mt19937&);
std::vector<std::pair<int32_t, float>> distribution(const float*, size_t, const Sampling&, const std::vector<int32_t>&);
}
int main(int argc, char** argv) {
    const int cases = argc > 1 ? atoi(argv[1]) : 20000;
    std::mt19937 g(1234);
    const size_t vs[] = {9, 15, 16, 17, 63, 64, 65, 1000, 4099, 32000, 151936, 248320};
    long checks = 0, fail = 0, nan_rows = 0;
    const float NaN = std::numeric_limits<float>::quiet_NaN(), INF = std::numeric_limits<float>::infinity();
    for (int c = 0; c < cases; ++c) {
        size_t nv = vs[g() % (sizeof vs / sizeof *vs)];
        if (nv > 50000 && c % 8) nv = 4099;               // keep it fast: big vocabs on 1 case in 8
        const size_t off = g() % 4;                       // unaligned row start
        std::vector<float> buf(nv + 4);
        float* lg = buf.data() + off;
        const int mode = g() % 6;
        std::normal_distribution<float> nd(0.f, 3.f);
        for (size_t i = 0; i < nv; ++i) {
            float v = nd(g);
            if (mode == 1) v = std::round(v);             // many ties
            if (mode == 2) v = (g() % 3) ? 0.0f : -0.0f;  // signed zeros only
            if (mode == 3 && g() % 50 == 0) v = -INF;
            if (mode == 4 && g() % 97 == 0) v = INF;
            lg[i] = v;
        }
        const size_t head = 1100;                          // NaNs only after the heap's first fill (top_k <= 1024 + pen)
        std::vector<char> isn(nv, 0);
        if ((mode == 5 || mode == 3 || g() % 4 == 0) && nv > head + 8) {
            ++nan_rows;
            for (size_t i = head; i < nv; ++i) if (g() % 13 == 0) { lg[i] = NaN; isn[i] = 1; }
            for (size_t i = head; i + 8 <= nv; i += 64) { lg[i] = NaN; isn[i] = 1; }   // leading NaN of a group
        }
        tierlm::Sampling a; old_server::Sampling b;
        const float temps[] = {0.f, 0.3f, 0.7f, 1.0f, 1.5f};
        a.temperature = b.temperature = temps[g() % 5];
        const int ks[] = {0, 1, 5, 40, 64, 200};
        a.top_k = b.top_k = ks[g() % 6];
        a.top_p = b.top_p = (g() % 2) ? 1.0f : 0.9f;
        a.min_p = b.min_p = (g() % 2) ? 0.0f : 0.05f;
        a.repeat_penalty = b.repeat_penalty = (g() % 2) ? 1.0f : 1.1f;
        a.presence_penalty = b.presence_penalty = (g() % 3) ? 0.f : 1.5f;
        a.frequency_penalty = b.frequency_penalty = (g() % 3) ? 0.f : 0.3f;
        std::vector<int32_t> recent;
        for (int r = 0, n = g() % 80; r < n; ++r) { int32_t t = g() % nv; if (!isn[t]) recent.push_back(t); }
        auto da = tierlm::distribution(lg, nv, a, recent);
        auto db = old_server::distribution(lg, nv, b, recent);
        ++checks;
        if (da.size() != db.size() || (da.size() && memcmp(da.data(), db.data(), da.size() * sizeof da[0]))) { ++fail; if (fail < 5) printf("dist mismatch case %d nv %zu\n", c, nv); }
        std::mt19937 ra(c), rb(c);
        for (int d = 0; d < 8; ++d) {
            ++checks;
            if (tierlm::sample(lg, nv, a, recent, ra) != old_server::sample(lg, nv, b, recent, rb) || ra != rb) { ++fail; if (fail < 5) printf("draw mismatch case %d\n", c); }
        }
    }
    printf("%ld checks, %ld failed (%d cases, %ld rows with NaNs)\n", checks, fail, cases, nan_rows);
    return fail != 0;
}
