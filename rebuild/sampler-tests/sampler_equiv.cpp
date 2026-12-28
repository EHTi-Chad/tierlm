// Equivalence test: the sampler moved to src/sampler.* against verbatim copies of the old code
// (old_server_sampler.cpp from tools/server.cpp, old_speculate_accept.cpp from src/speculate.cpp).
// Synthetic logits (random, quantised to force ties, -inf masks, one-hot rows) over many settings and seeds.
// Requires: identical tokens, bit-identical distributions, identical mt19937 state afterwards.
// Build: see build.sh. Exit 0 = all equal.
#include "sampler.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <random>
#include <vector>

namespace old_server {
struct Sampling {
    float temperature = 0.7f, top_p = 0.9f, min_p = 0.05f, repeat_penalty = 1.1f;
    float presence_penalty = 0.0f, frequency_penalty = 0.0f;
    int top_k = 40, repeat_last_n = 64;
};
int32_t sample(const float* lg, size_t nv, const Sampling& s, const std::vector<int32_t>& recent, std::mt19937& rng);
std::vector<std::pair<int32_t, float>> distribution(const float* lg, size_t nv, const Sampling& s, const std::vector<int32_t>& recent);
}
namespace old_spec {
using W = std::vector<std::pair<int32_t, float>>;
struct Ctx {
    std::function<W(const float*, const std::vector<int32_t>&)> dist_;
    std::mt19937* rng_ = nullptr;
    int32_t draw(const W& w);
    static float prob_of(const W& w, int32_t t);
};
void part3(Ctx& self, const float* logits, size_t V, int32_t x, const std::vector<int32_t>& drafts, const std::vector<W>& qs,
           const std::function<int32_t(const float*, const std::vector<int32_t>&)>& sample,
           const std::function<bool(int32_t)>& stop, std::vector<int32_t>& produced_out, std::vector<int32_t>& accepted_out);
}

static long g_checks = 0, g_fail = 0;
static void expect(bool ok, const char* what, long cs) {
    ++g_checks;
    if (!ok && ++g_fail <= 20) std::fprintf(stderr, "MISMATCH %s (case %ld)\n", what, cs);
}

static old_server::Sampling to_old(const tierlm::Sampling& s) {
    old_server::Sampling o;
    o.temperature = s.temperature; o.top_p = s.top_p; o.min_p = s.min_p; o.repeat_penalty = s.repeat_penalty;
    o.presence_penalty = s.presence_penalty; o.frequency_penalty = s.frequency_penalty;
    o.top_k = s.top_k; o.repeat_last_n = s.repeat_last_n;
    return o;
}

static bool same_dist(const std::vector<std::pair<int32_t, float>>& a, const std::vector<std::pair<int32_t, float>>& b) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i)
        if (a[i].first != b[i].first || std::memcmp(&a[i].second, &b[i].second, sizeof(float))) return false;
    return true;
}

// A row of logits of one of several shapes.
static void make_row(std::vector<float>& lg, size_t nv, int shape, std::mt19937& g) {
    lg.resize(nv);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    const float scale = (shape % 3 == 0) ? 3.0f : (shape % 3 == 1) ? 12.0f : 0.5f;
    for (auto& v : lg) v = nd(g) * scale;
    switch (shape % 6) {
    case 1: for (auto& v : lg) v = std::round(v);                       break;   // many exact ties
    case 2: for (auto& v : lg) v = std::round(v * 0.25f);               break;   // huge ties
    case 3: for (size_t i = 0; i < nv; i += 3) lg[i] = -INFINITY;       break;   // banned tokens (unend)
    case 4: { std::fill(lg.begin(), lg.end(), -INFINITY); lg[g() % nv] = 0.0f; } break;   // forced token
    case 5: for (auto& v : lg) v = -std::fabs(v);                       break;   // all negative (penalty sign path)
    default: break;
    }
}

int main(int argc, char** argv) {
    const long n_cases = argc > 1 ? std::atol(argv[1]) : 4000;
    std::mt19937 g(20261219);
    const size_t vocabs[] = {1, 2, 5, 7, 8, 9, 15, 16, 17, 64, 100, 1000, 4097, 32000, 151936};
    const float temps[] = {0.0f, -1.0f, 0.05f, 0.3f, 0.7f, 1.0f, 1.5f, 5.0f};
    const int topks[] = {0, 1, 2, 5, 40, 100, 2000};
    const float topps[] = {0.01f, 0.3f, 0.9f, 0.95f, 1.0f};
    const float minps[] = {0.0f, 0.05f, 0.2f, 0.9f};
    const float reps[] = {1.0f, 1.1f, 1.3f, 0.5f, 0.1f, 10.0f, 0.0f};
    const float pres[] = {0.0f, 1.5f, -2.0f, 0.3f};
    const float freqs[] = {0.0f, 0.5f, -1.0f};
    const int lastns[] = {0, 1, 8, 64, 4096, -5};
    long draws = 0, accepts_m = 0, accepts_r = 0;
    std::vector<float> lg;
    for (long cs = 0; cs < n_cases; ++cs) {
        const size_t nv = vocabs[g() % (sizeof vocabs / sizeof *vocabs)];
        if (nv > 40000 && (cs % 8)) continue;                               // (big vocabularies: fewer, they're slow)
        tierlm::Sampling s;
        s.temperature = temps[g() % 8]; s.top_k = topks[g() % 7]; s.top_p = topps[g() % 5]; s.min_p = minps[g() % 4];
        s.repeat_penalty = reps[g() % 7]; s.presence_penalty = pres[g() % 4]; s.frequency_penalty = freqs[g() % 3];
        s.repeat_last_n = lastns[g() % 6];
        if (cs % 5 == 0) s = tierlm::Sampling();                            // the defaults, often
        const old_server::Sampling so = to_old(s);
        make_row(lg, nv, (int)(g() % 6), g);
        std::vector<int32_t> recent(g() % 100);
        for (auto& t : recent) t = (g() % 10 == 0) ? (int32_t)(g() % (nv + 50)) - 20 : (int32_t)(g() % std::min<size_t>(nv, 30));
        if (!recent.empty() && g() % 3 == 0) recent.assign(recent.size(), recent[0]);   // one token many times

        expect(same_dist(old_server::distribution(lg.data(), nv, so, recent), tierlm::distribution(lg.data(), nv, s, recent)), "distribution", cs);
        const uint32_t seed = g();
        std::mt19937 ra(seed), rb(seed);
        for (int k = 0; k < 16; ++k) {
            const int32_t a = old_server::sample(lg.data(), nv, so, recent, ra), b = tierlm::sample(lg.data(), nv, s, recent, rb);
            expect(a == b, "sample", cs);
            ++draws;
            if (k % 4 == 3) make_row(lg, nv, (int)(g() % 6), g);
        }
        expect(ra == rb, "rng state after sample", cs);

        // Speculative acceptance on k+1 rows: guesses either the row's best, a random token or a stop token.
        if (nv > 5000) continue;
        const int k = (int)(g() % 6);
        std::vector<float> rows((size_t)(k + 1) * nv);
        std::vector<int32_t> guesses(k);
        std::vector<tierlm::Weights> qs(k);
        for (int i = 0; i <= k; ++i) {
            make_row(lg, nv, (int)(g() % 6), g);
            std::copy(lg.begin(), lg.end(), rows.begin() + (size_t)i * nv);
            if (i == k) break;
            std::vector<float> q = lg;                                       // the draft: a perturbed copy of the row
            std::normal_distribution<float> nd(0.0f, 0.7f);
            for (auto& v : q) if (std::isfinite(v)) v += nd(g);
            tierlm::Sampling sq = s; sq.temperature = s.temperature > 0 ? s.temperature : 0.7f;
            qs[i] = tierlm::distribution(q.data(), nv, sq, {});
            const int how = (int)(g() % 4);
            guesses[i] = how == 0 ? (int32_t)(g() % nv) : how == 3 && g() % 2 ? 0 : qs[i][g() % qs[i].size()].first;
            if (g() % 7 == 0) qs[i] = {{guesses[i], 1.0f}};                  // (a lookup guess: no draw)
        }
        const int32_t x = (int32_t)(g() % nv);
        auto stop = [](int32_t t) { return t == 0; };
        auto ctx_recent = [&](const std::vector<int32_t>& extra) {
            std::vector<int32_t> r = recent;
            r.insert(r.end(), extra.begin(), extra.end());
            return r;
        };
        const uint32_t seed2 = g();
        // match
        {
            std::mt19937 r1(seed2), r2(seed2);
            old_spec::Ctx c;
            std::vector<int32_t> p1, a1;
            old_spec::part3(c, rows.data(), nv, x, guesses, qs,
                            [&](const float* row, const std::vector<int32_t>& acc) { return old_server::sample(row, nv, so, ctx_recent(acc), r1); },
                            stop, p1, a1);
            const tierlm::AcceptOut o = tierlm::accept_by_match(rows.data(), nv, guesses,
                            [&](const float* row, const std::vector<int32_t>& acc) { return tierlm::sample(row, nv, s, ctx_recent(acc), r2); }, stop);
            expect(p1 == o.produced && a1 == o.accepted, "accept_by_match", cs);
            expect(r1 == r2, "rng state after accept_by_match", cs);
            ++accepts_m;
        }
        // ratio (speculative sampling; the server only uses it with temperature > 0)
        if (s.temperature > 0) {
            std::mt19937 r1(seed2), r2(seed2);
            old_spec::Ctx c;
            c.dist_ = [&](const float* row, const std::vector<int32_t>& ctx) { return old_server::distribution(row, nv, so, ctx_recent(ctx)); };
            c.rng_ = &r1;
            std::vector<int32_t> p1, a1;
            old_spec::part3(c, rows.data(), nv, x, guesses, qs, nullptr, stop, p1, a1);
            const tierlm::AcceptOut o = tierlm::accept_by_ratio(rows.data(), nv, x, guesses, qs,
                            [&](const float* row, const std::vector<int32_t>& ctx) { return tierlm::distribution(row, nv, s, ctx_recent(ctx)); }, r2, stop);
            expect(p1 == o.produced && a1 == o.accepted, "accept_by_ratio", cs);
            expect(r1 == r2, "rng state after accept_by_ratio", cs);
            ++accepts_r;
        }
    }
    std::printf("%ld checks, %ld failed: %ld seeded draws, %ld match-accept checks, %ld ratio-accept checks\n",
                g_checks, g_fail, draws, accepts_m, accepts_r);
    return g_fail ? 1 : 0;
}
