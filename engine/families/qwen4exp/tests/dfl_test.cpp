// The DFlash 2 drafter on the engine (host emulator), alone (Model::n_layer 0):
//   1. parity: tools/dflash_check.cpp's shapes with random weights (F32, BF16 or Q8_0: the third argument), the
//      context of 20 tokens, then the block from 8 random embedding rows; inputs, weights (as the engine read them) and
//      the engine's ring and block output written in dflash_check's format for tests/dflash_ref.py
//   2. the guess: the top candidates of each mask place against the head's logits recomputed from the block's hidden
//      state (in double), the full head and a shortlist; the walk on the card against DflashSelector::walk's sums on
//      the host (greedy and sampled): same tokens, same probabilities
//   3. widths: the context written a row a guess (each folded into the guess's graph) or in one go: the same guesses,
//      bit for bit
// usage: dfl_test OUT.bin [f32|bf16|q8]
#include "../q4x.h"
#include "../../../quant.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <random>
#include <string>
#include <vector>

using namespace tlm;
using namespace tlm::q4x;

namespace {

std::mt19937 rng(1234);
std::string mode = "f32";
FILE * out = nullptr;

uint16_t f2h(float f) {                 // (normal range is enough here: Q8_0 scales)
    uint32_t x; std::memcpy(&x, &f, 4);
    const uint32_t s = (x >> 16) & 0x8000; int e = (int) ((x >> 23) & 0xff) - 127 + 15; uint32_t m = x & 0x7fffff;
    if (e <= 0) return (uint16_t) s;
    uint32_t h = s | ((uint32_t) e << 10) | (m >> 13);
    const uint32_t rest = m & 0x1fff;
    if (rest > 0x1000 || (rest == 0x1000 && (h & 1))) ++h;
    return (uint16_t) h;
}
uint16_t f2bf(float f) { uint32_t x; std::memcpy(&x, &f, 4); const uint32_t r = 0x7fff + ((x >> 16) & 1); return (uint16_t) ((x + r) >> 16); }
float bf(uint16_t b) { uint32_t x = (uint32_t) b << 16; float f; std::memcpy(&f, &x, 4); return f; }

struct Owned { std::vector<uint8_t> bytes; std::vector<float> vals; std::vector<int64_t> ne; };
std::map<std::string, Owned> store;
std::vector<std::string> order;

void dump(const std::string & name, const std::vector<float> & v, std::vector<int64_t> ne) {
    while (ne.size() < 4) ne.push_back(1);
    const int32_t nl = (int32_t) name.size(), nd = 4;
    std::fwrite(&nl, 4, 1, out); std::fwrite(name.data(), 1, nl, out); std::fwrite(&nd, 4, 1, out);
    for (int i = 0; i < 4; ++i) std::fwrite(&ne[i], 8, 1, out);
    std::fwrite(v.data(), 4, v.size(), out);
}
std::vector<float> randn(size_t n, float scale) { std::normal_distribution<float> d(0.0f, scale); std::vector<float> v(n); for (float & f : v) f = d(rng); return v; }

// a weight matrix [rows][k] in the test's type; the values as the engine reads them kept for the dump
Mat mat(const std::string & name, int64_t k, int64_t rows, float scale, bool keep_f32 = false) {
    Owned & o = store[name];
    order.push_back(name);
    o.ne = {k, rows};
    o.vals = randn((size_t) (k * rows), scale);
    Mat w; w.ne0 = k; w.ne1 = rows;
    const std::string md = keep_f32 ? "f32" : mode;
    if (md == "bf16") {
        o.bytes.resize((size_t) k * rows * 2);
        uint16_t * p = (uint16_t *) o.bytes.data();
        for (size_t i = 0; i < o.vals.size(); ++i) { p[i] = f2bf(o.vals[i]); o.vals[i] = bf(p[i]); }
        w.type = T_BF16; w.nb1 = (size_t) k * 2;
    } else if (md == "q8") {
        const int64_t nb = k / 32;
        o.bytes.resize((size_t) rows * nb * 34);
        for (int64_t r = 0; r < rows; ++r)
            for (int64_t b = 0; b < nb; ++b) {
                float * x = o.vals.data() + r * k + b * 32;
                float amax = 0.0f;
                for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(x[i]));
                const float d = amax / 127.0f;
                uint8_t * blk = o.bytes.data() + (size_t) (r * nb + b) * 34;
                const uint16_t dh = f2h(d);
                std::memcpy(blk, &dh, 2);
                const float dd = h2f(dh);
                for (int i = 0; i < 32; ++i) {
                    const int q = d == 0.0f ? 0 : (int) std::lround(x[i] / d);
                    blk[2 + i] = (uint8_t) (int8_t) q;
                    x[i] = dd * (float) q;
                }
            }
        w.type = T_Q8_0; w.nb1 = (size_t) nb * 34;
    } else {
        o.bytes.resize(o.vals.size() * 4);
        std::memcpy(o.bytes.data(), o.vals.data(), o.bytes.size());
        w.type = T_F32; w.nb1 = (size_t) k * 4;
    }
    w.data = o.bytes.data();
    return w;
}
DflVec vec(const std::string & name, std::vector<int64_t> ne, float scale, float add = 0.0f) {
    Owned & o = store[name];
    order.push_back(name);
    o.ne = ne;
    int64_t n = 1;
    for (int64_t d : ne) n *= d;
    o.vals = randn((size_t) n, scale);
    for (float & f : o.vals) f += add;
    DflVec v;
    if (mode == "bf16") {           // (16-bit vectors: the engine's F32 copies at create)
        o.bytes.resize((size_t) n * 2);
        uint16_t * p = (uint16_t *) o.bytes.data();
        for (int64_t i = 0; i < n; ++i) { p[i] = f2bf(o.vals[(size_t) i]); o.vals[(size_t) i] = bf(p[i]); }
        v.type = T_BF16;
    } else { o.bytes.resize((size_t) n * 4); std::memcpy(o.bytes.data(), o.vals.data(), o.bytes.size()); v.type = T_F32; }
    v.data = o.bytes.data(); v.n = n;
    return v;
}

// DflashSelector::walk (src/dflash.cpp), as the host runs it
std::vector<int32_t> walk(const std::vector<uint16_t> & pred, const std::vector<uint16_t> & succ, int rank, int k, const int32_t * ids,
                          const float * unary, const float * proj, int slots, int32_t anchor, float temperature, const float * u, std::vector<float> & q) {
    std::vector<int32_t> res;
    q.assign((size_t) slots * k, 0.0f);
    std::vector<float> a(rank), s(k);
    int32_t prev = anchor;
    for (int e = 0; e < slots; ++e) {
        const uint16_t * pr = pred.data() + (size_t) prev * rank;
        for (int r = 0; r < rank; ++r) a[r] = bf(pr[r]) * proj[(size_t) e * rank + r];
        for (int ci = 0; ci < k; ++ci) {
            const uint16_t * sr = succ.data() + (size_t) ids[(size_t) e * k + ci] * rank;
            float dot = 0.0f;
            for (int r = 0; r < rank; ++r) dot += a[r] * bf(sr[r]);
            s[ci] = unary[(size_t) e * k + ci] + dot;
        }
        const float t = temperature > 0.0f ? temperature : 1.0f;
        const float top = *std::max_element(s.begin(), s.end());
        double sum = 0.0;
        std::vector<double> p(k);
        for (int ci = 0; ci < k; ++ci) { p[ci] = std::exp((double) (s[ci] - top) / t); sum += p[ci]; }
        int pick = (int) (std::max_element(s.begin(), s.end()) - s.begin());
        if (temperature > 0.0f && u) {
            double uu = u[e] * sum, acc = 0.0;
            pick = k - 1;
            for (int ci = 0; ci < k; ++ci) { acc += p[ci]; if (uu < acc) { pick = ci; break; } }
        }
        for (int ci = 0; ci < k; ++ci) q[(size_t) e * k + ci] = (float) (p[ci] / sum);
        prev = ids[(size_t) e * k + pick];
        res.push_back(prev);
    }
    return res;
}

// DFL_TEST_TRACE=FILE: every guess's tokens, sureness, candidates and probabilities (and the block's hidden states and
// ring) appended raw, to compare two builds bit for bit (cmp)
FILE * trace = nullptr;
void tr(const void * p, size_t n) { if (trace && p) std::fwrite(p, 1, n, trace); }
int g_S1 = 0, g_K = 0;
int tg(Engine * e, int32_t anchor, int pos, const float * u, int32_t * toks, float * sure, int32_t * cand, float * q, const float * rows = nullptr) {
    const int rc = e->dfl_guess(anchor, pos, u, toks, sure, cand, q, rows);
    tr(toks, (size_t) g_S1 * 4); tr(sure, (size_t) g_S1 * 4); tr(cand, (size_t) g_S1 * g_K * 4); tr(q, (size_t) g_S1 * g_K * 4);
    return rc;
}

} // namespace

int main(int argc, char ** argv) {
    if (argc < 2) { std::fprintf(stderr, "usage: dfl_test OUT.bin [f32|bf16|q8]\n"); return 1; }
    if (argc > 2) mode = argv[2];
    // (DFL_TEST_N / _R / _V / _K: a longer context, a larger window, vocabulary or candidate count than the defaults, for kernels that work in pieces)
    auto envi = [](const char * n, int dflt) { const char * v = std::getenv(n); return v && std::atoi(v) > 0 ? std::atoi(v) : dflt; };
    const int H = 256, NT = 3, N = envi("DFL_TEST_N", 20), B = 8, R = envi("DFL_TEST_R", 32), D = 64, NH = 4, KV = 2, F = 512, TAPS = 2, GS = 16, G = H / GS, L = 2;
    const int V = envi("DFL_TEST_V", 512), RANK = 32, K = envi("DFL_TEST_K", 8);
    if (const char * t = std::getenv("DFL_TEST_TRACE")) trace = std::fopen(t, "ab");
    g_S1 = B - 1; g_K = K;
    Model m;
    m.n_layer = 0; m.n_embd = H; m.n_vocab = V; m.ctx = 4096;
    Drafter & d = m.dfl;
    d.on = true; d.n_taps = NT; d.n_head = NH; d.n_kv = KV; d.head_dim = D; d.ffn = F; d.block = B; d.window = R;
    d.conv_taps = TAPS; d.conv_group = GS; d.sel_rank = RANK; d.sel_k = K; d.mask_id = V - 1; d.eps = 1e-6f; d.rope_theta = 10000.0f;
    d.fc = mat("fc", (int64_t) NT * H, H, 0.03f);
    d.hidden_norm = vec("hidden_norm", {H}, 0.3f);
    d.norm = vec("norm", {H}, 0.3f);
    for (int l = 0; l < L; ++l) {
        const std::string p = "l" + std::to_string(l) + ".";
        DflLayer y;
        y.in_norm = vec(p + "in_norm", {H}, 0.3f); y.post_norm = vec(p + "post_norm", {H}, 0.3f);
        y.wq = mat(p + "wq", H, D * NH, 0.06f); y.wk = mat(p + "wk", H, D * KV, 0.06f); y.wv = mat(p + "wv", H, D * KV, 0.06f);
        y.wo = mat(p + "wo", D * NH, H, 0.06f);
        y.q_norm = vec(p + "q_norm", {D}, 0.3f); y.k_norm = vec(p + "k_norm", {D}, 0.3f);
        y.gate = mat(p + "gate", H, F, 0.06f); y.up = mat(p + "up", H, F, 0.06f); y.down = mat(p + "down", F, H, 0.04f);
        y.aconv_base = vec(p + "aconv_base", {H, TAPS, 2}, 0.5f); y.aconv_proj = mat(p + "aconv_proj", H, 2 * TAPS * G, 0.05f);
        y.mconv_base = vec(p + "mconv_base", {H, TAPS, 2}, 0.5f); y.mconv_proj = mat(p + "mconv_proj", H, 2 * TAPS * G, 0.05f);
        d.layers.push_back(y);
    }
    d.sel_proj = mat("sel_proj", H, RANK, 0.1f);
    m.head = mat("head", H, V, 0.1f);
    d.embd = mat("tok_embd", H, V, 1.0f, true);
    std::vector<uint16_t> pred((size_t) V * RANK), succ((size_t) V * RANK);
    { auto a = randn(pred.size(), 0.3f), b = randn(succ.size(), 0.3f); for (size_t i = 0; i < pred.size(); ++i) { pred[i] = f2bf(a[i]); succ[i] = f2bf(b[i]); } }
    d.pred = pred.data(); d.succ = succ.data();
    Options o;
    o.graphs = false;
    std::string why;
    Engine * e = Engine::create(m, o, why);
    if (!e) { std::fprintf(stderr, "dfl_test: no engine: %s\n", why.c_str()); return 1; }
    int bad = 0;
    // 1. parity
    const std::vector<float> taps = randn((size_t) N * NT * H, 1.0f), emb = randn((size_t) B * H, 1.0f);
    if (e->dfl_context(taps.data(), N, 0)) { std::fprintf(stderr, "dfl_context: %s\n", e->error().c_str()); return 1; }
    std::vector<float> hid((size_t) B * H), ring((size_t) L * R * KV * D);
    if (e->dfl_debug(emb.data(), N, hid.data(), ring.data())) { std::fprintf(stderr, "dfl_debug: %s\n", e->error().c_str()); return 1; }
    tr(hid.data(), hid.size() * 4); tr(ring.data(), ring.size() * 4);
    out = std::fopen(argv[1], "wb");
    for (const std::string & n : order) if (n != "head" && n != "tok_embd" && n != "sel_proj") dump(n, store[n].vals, store[n].ne);
    for (int l = 0; l < L; ++l)
        dump("l" + std::to_string(l) + ".k_ring", std::vector<float>(ring.begin() + (size_t) l * R * KV * D, ring.begin() + (size_t) (l + 1) * R * KV * D), {D * KV, R});
    dump("taps", taps, {NT * H, N});
    dump("emb", emb, {H, B});
    dump("out_hidden", hid, {H, B});
    std::fclose(out);
    std::printf("dfl_test (%s weights): wrote %s\n", mode.c_str(), argv[1]);

    // 2. the guess: candidates against the head's logits from the block's hidden state, and the walk
    const int S1 = B - 1;
    auto cands_ok = [&](const int32_t * cand, const std::vector<float> & h, const std::vector<char> * allowed, const char * what) {
        int ok = 0, near = 0;
        for (int s = 0; s < S1; ++s) {
            const float * x = h.data() + (size_t) (s + 1) * H;
            std::vector<std::pair<double, int>> lg;
            double scale = 0.0;
            for (int t = 0; t < V; ++t) {
                if (allowed && !(*allowed)[(size_t) t]) continue;
                double z = 0.0;
                for (int i = 0; i < H; ++i) z += (double) store["head"].vals[(size_t) t * H + i] * x[i];
                lg.push_back({-z, t}); scale = std::max(scale, std::fabs(z));
            }
            std::sort(lg.begin(), lg.end());
            std::vector<int> want, got(cand + (size_t) s * K, cand + (size_t) (s + 1) * K);
            for (int j = 0; j < K; ++j) want.push_back(lg[(size_t) j].second);
            std::vector<int> ws = want, gs = got;
            std::sort(ws.begin(), ws.end()); std::sort(gs.begin(), gs.end());
            if (ws == gs) { ++ok; continue; }
            // the K-th and K+1-th within 8-bit rounding of each other: a near-tie, not a fault
            const double gap = (lg[(size_t) K].first - lg[(size_t) K - 1].first) / (scale > 0 ? scale : 1);
            if (gap < 2e-2) ++near; else { ++bad; std::fprintf(stderr, "%s: slot %d candidates differ (gap %.3g)\n", what, s, gap); }
        }
        std::printf("%s: candidates as the head's top %d in %d of %d places (%d near-ties)\n", what, K, ok, S1, near);
    };
    const int32_t anchor = 77;
    std::vector<float> rows((size_t) B * H);
    for (int c = 0; c < B; ++c) {
        const int t = c == 0 ? anchor : d.mask_id;
        std::memcpy(rows.data() + (size_t) c * H, store["tok_embd"].vals.data() + (size_t) t * H, (size_t) H * 4);
    }
    std::vector<float> hb((size_t) B * H);
    e->dfl_debug(rows.data(), N, hb.data(), nullptr);       // (the same block as the guess's, its hidden state)
    tr(hb.data(), hb.size() * 4);
    std::vector<int32_t> toks(S1), cand((size_t) S1 * K);
    std::vector<float> sure(S1), q((size_t) S1 * K), unary((size_t) S1 * K), proj((size_t) S1 * RANK), qh;
    if (tg(e, anchor, N, nullptr, toks.data(), sure.data(), cand.data(), q.data()) || e->dfl_last(unary.data(), proj.data())) {
        std::fprintf(stderr, "dfl_guess: %s\n", e->error().c_str()); return 1;
    }
    cands_ok(cand.data(), hb, nullptr, "full head");
    int walk_same = 0, walks = 0;
    const char * te = std::getenv("TIERLM_DFL_TEMP");       // (the engine draws at this much of the temperature: src/dflash.h)
    const float temp = te && std::atof(te) > 0 ? (float) std::atof(te) : 0.4f;
    auto check_walk = [&](const float * u) {
        const std::vector<int32_t> w = walk(pred, succ, RANK, K, cand.data(), unary.data(), proj.data(), S1, anchor, u ? temp : 0.0f, u, qh);
        bool same = w == toks;
        for (size_t i = 0; i < q.size(); ++i) same = same && std::fabs(q[i] - qh[i]) <= 1e-6f * std::max(1.0f, std::fabs(qh[i]));
        ++walks; walk_same += same;
        if (!same) ++bad;
    };
    check_walk(nullptr);
    std::uniform_real_distribution<float> ud(0.0f, 1.0f);
    for (int rep = 0; rep < 8; ++rep) {
        std::vector<float> u(S1);
        for (float & x : u) x = ud(rng);
        if (tg(e, anchor, N, u.data(), toks.data(), sure.data(), cand.data(), q.data()) || e->dfl_last(unary.data(), proj.data())) {
            std::fprintf(stderr, "dfl_guess: %s\n", e->error().c_str()); return 1;
        }
        check_walk(u.data());
    }
    std::printf("walk on the card: same tokens and probabilities as DflashSelector::walk's sums in %d of %d walks (1 greedy, 8 sampled)\n", walk_same, walks);

    // the embedding rows from the host (Drafter::embd unset): the same guess
    {
        Model m3 = m;
        m3.dfl.embd = Mat{};
        Engine * e3 = Engine::create(m3, o, why);
        if (!e3) { std::fprintf(stderr, "dfl_test: no engine: %s\n", why.c_str()); return 1; }
        std::vector<int32_t> t1(S1), t3(S1), c1((size_t) S1 * K), c3((size_t) S1 * K);
        std::vector<float> q1((size_t) S1 * K), q3((size_t) S1 * K), r2((size_t) 2 * H);
        std::memcpy(r2.data(), store["tok_embd"].vals.data() + (size_t) anchor * H, (size_t) H * 4);
        std::memcpy(r2.data() + H, store["tok_embd"].vals.data() + (size_t) d.mask_id * H, (size_t) H * 4);
        e3->dfl_context(taps.data(), N, 0);
        tg(e, anchor, N, nullptr, t1.data(), nullptr, c1.data(), q1.data());
        if (tg(e3, anchor, N, nullptr, t3.data(), nullptr, c3.data(), q3.data(), r2.data())) { std::fprintf(stderr, "dfl_guess: %s\n", e3->error().c_str()); return 1; }
        const bool same = t1 == t3 && c1 == c3 && std::memcmp(q1.data(), q3.data(), q1.size() * 4) == 0;
        if (!same) ++bad;
        std::printf("embedding rows from the host: the same guess as from the table on the card: %s\n", same ? "yes" : "NO");
        delete e3;
    }
    // the shortlist: the head's rows of the lowest 3/4 of its capacity plus a few others
    {
        Model m2 = m;
        m2.dfl.draft_vocab = 64;
        Engine * e2 = Engine::create(m2, o, why);
        if (!e2) { std::fprintf(stderr, "dfl_test: no engine: %s\n", why.c_str()); return 1; }
        std::vector<int32_t> ids;
        for (int i = 0; i < 48; ++i) ids.push_back(i);
        for (int i = 0; i < 10; ++i) ids.push_back(300 + 7 * i);
        std::vector<char> allowed((size_t) V, 0);
        for (int32_t t : ids) allowed[(size_t) t] = 1;
        e2->short_add(ids.data(), (int) ids.size());
        e2->dfl_context(taps.data(), N, 0);
        if (tg(e2, anchor, N, nullptr, toks.data(), sure.data(), cand.data(), q.data())) { std::fprintf(stderr, "dfl_guess: %s\n", e2->error().c_str()); return 1; }
        int outside = 0;
        for (int32_t t : cand) outside += !allowed[(size_t) t];
        if (outside) { ++bad; std::fprintf(stderr, "shortlist: %d candidates outside it\n", outside); }
        cands_ok(cand.data(), hb, &allowed, "shortlist head");
        delete e2;
    }

    // 3. widths: the context a row a guess (folded into each guess's graph) against all at once
    {
        Engine * a = Engine::create(m, o, why), * b = Engine::create(m, o, why);
        const int N2 = 30;           // (past the window of 32 with the block: the ring wraps)
        const std::vector<float> t2 = randn((size_t) (N2 + 8) * NT * H, 1.0f);
        std::vector<int32_t> ta(S1), tb(S1), ca((size_t) S1 * K), cb((size_t) S1 * K);
        std::vector<float> qa((size_t) S1 * K), qb((size_t) S1 * K);
        int same = 0, total = 0;
        a->dfl_context(t2.data(), N2, 0);
        b->dfl_context(t2.data(), 5, 0);
        for (int p = 5; p < N2; ++p) {           // b: a row, then a guess that writes it
            tg(b, anchor, p, nullptr, tb.data(), nullptr, cb.data(), qb.data());
            b->dfl_context(t2.data() + (size_t) p * NT * H, 1, p);
        }
        for (int extra = 0; extra < 6; ++extra) {
            const int p = N2 + extra;
            const int32_t an = (int32_t) (anchor + 13 * extra);
            if (extra > 0) { a->dfl_context(t2.data() + (size_t) (p - 1) * NT * H, 1, p - 1); b->dfl_context(t2.data() + (size_t) (p - 1) * NT * H, 1, p - 1); }
            if (tg(a, an, p, nullptr, ta.data(), nullptr, ca.data(), qa.data()) || tg(b, an, p, nullptr, tb.data(), nullptr, cb.data(), qb.data())) {
                std::fprintf(stderr, "dfl_guess: %s %s\n", a->error().c_str(), b->error().c_str()); return 1;
            }
            ++total;
            same += ta == tb && ca == cb && std::memcmp(qa.data(), qb.data(), qa.size() * 4) == 0;
        }
        // and a forget: the context back to 25 rows, rewritten, guesses as before
        a->dfl_forget(25); b->dfl_forget(25);
        a->dfl_context(t2.data() + (size_t) 25 * NT * H, N2 - 25, 25);
        for (int p = 25; p < N2; ++p) b->dfl_context(t2.data() + (size_t) p * NT * H, 1, p);
        tg(a, anchor, N2, nullptr, ta.data(), nullptr, ca.data(), qa.data());
        tg(b, anchor, N2, nullptr, tb.data(), nullptr, cb.data(), qb.data());
        ++total;
        same += ta == tb && ca == cb && std::memcmp(qa.data(), qb.data(), qa.size() * 4) == 0;
        if (same != total) ++bad;
        std::printf("widths: the context folded a row a guess vs. in one go: %d of %d guesses bit-identical\n", same, total);
        delete a; delete b;
    }
    delete e;
    if (trace) std::fclose(trace);
    std::printf(bad ? "dfl_test: FAIL\n" : "dfl_test: ok\n");
    return bad ? 1 : 0;
}
