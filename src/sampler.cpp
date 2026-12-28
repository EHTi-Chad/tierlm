// The host sampler (see sampler.h for the exact rules). Moved from tools/server.cpp; the accept step mirrors
// src/speculate.cpp's Speculator::step part 3.
#include "sampler.h"

#include <algorithm>
#include <cmath>
#if defined(__SSE2__) || (defined(_M_X64) && !defined(_M_ARM64EC))
#include <xmmintrin.h>
#endif

namespace tierlm {

// Penalties for tokens already used, then temperature with top-k, top-p (nucleus) and min-p filtering. All three
// penalties look at the last repeat_last_n tokens, as llama.cpp and LM Studio do: the repetition penalty divides a
// used token's logit (multiplies a negative one), then the presence penalty is taken off once and the frequency
// penalty once per use (Qwen recommends presence 1.5 for its instruct mode, to stop it repeating itself).
// temperature <= 0 means always take the most likely token (after the penalty).
// Only the top-k candidates matter, so one pass over the vocabulary keeps the best ones in a small heap, without
// copying the logits or computing every probability (gpt-oss has 201,088 tokens: that pass is most of the cost).
// The tokens sampling could pick, best first, with their weights (not normalised; greedy: the one best token), and
// how many of them top-p keeps (n). sample() draws from them; distribution() gives them as probabilities.
std::vector<std::pair<float, int32_t>> sampling_candidates(const float* lg, size_t nv, const Sampling& s, const std::vector<int32_t>& recent,
                                                           size_t& n, double& cum) {
    // Tokens used in the last repeat_last_n positions, with their penalised logits (each token once).
    std::vector<std::pair<int32_t, float>> pen;
    const bool rep = s.repeat_penalty > 0.0f && s.repeat_penalty != 1.0f;
    if (rep || s.presence_penalty != 0.0f || s.frequency_penalty != 0.0f) {
        const size_t n = std::min<size_t>(recent.size(), (size_t)std::max(0, s.repeat_last_n));
        std::vector<std::pair<int32_t, int>> used;                 // each token once, with how often it was used
        for (size_t i = recent.size() - n; i < recent.size(); ++i) {
            const int32_t t = recent[i];
            if (t < 0 || (size_t)t >= nv) continue;
            auto it = std::find_if(used.begin(), used.end(), [t](auto& q) { return q.first == t; });
            if (it != used.end()) ++it->second; else used.push_back({t, 1});
        }
        for (const auto& [t, cnt] : used) {
            float v = lg[t];
            if (rep) v = v > 0 ? v / s.repeat_penalty : v * s.repeat_penalty;
            v -= s.presence_penalty + s.frequency_penalty * (float)cnt;
            pen.push_back({t, v});
        }
    }
    const bool greedy = s.temperature <= 0.0f;
    const size_t keep = greedy ? 1 : std::min<size_t>(s.top_k > 0 ? (size_t)s.top_k : 1024, nv);
    // The best keep + |pen| tokens by their logits before the penalty: after it, the best `keep` are among these plus
    // the penalised ones (a token outside them is beaten by at least `keep` tokens the penalty didn't touch).
    using C = std::pair<float, int32_t>;
    auto better = [](const C& a, const C& b) { return a.first > b.first || (a.first == b.first && a.second < b.second); };
    const size_t want = std::min(nv, keep + pen.size());
    std::vector<C> h;
    h.reserve(want + pen.size());
    auto one = [&](size_t i) {                         // h is a heap with its worst candidate first
        const float v = lg[i];
        if (h.size() < want) { h.push_back({v, (int32_t)i}); std::push_heap(h.begin(), h.end(), better); }
        else if (v > h.front().first) { std::pop_heap(h.begin(), h.end(), better); h.back() = {v, (int32_t)i}; std::push_heap(h.begin(), h.end(), better); }
    };
    // Once h is full, eight tokens at a time. h's worst logit can only rise, so only tokens beating it now can enter
    // the heap: on x86 one packed compare picks them and only those go through one(), in token order (one() checks
    // again as the cutoff rises), giving the same heap as one at a time. Elsewhere: the group's best against h's worst.
    size_t i = 0;
    for (; i < nv && h.size() < want; ++i) one(i);
    for (; i + 8 <= nv; i += 8) {
#if defined(__SSE2__) || (defined(_M_X64) && !defined(_M_ARM64EC))
        const __m128 cut = _mm_set1_ps(h.front().first);
        const __m128 lo = _mm_cmpgt_ps(_mm_loadu_ps(lg + i), cut);
        const __m128 hi = _mm_cmpgt_ps(_mm_loadu_ps(lg + i + 4), cut);
        unsigned hits = (unsigned)_mm_movemask_ps(lo) | ((unsigned)_mm_movemask_ps(hi) << 4);
        if (!hits || std::isnan(lg[i])) continue;     // as in the scalar scan, a leading NaN skips the group
        for (int k = 0; hits; ++k, hits >>= 1) if (hits & 1) one(i + k);
#else
        float m = lg[i];
        for (int k = 1; k < 8; ++k) m = lg[i + k] > m ? lg[i + k] : m;
        if (!(m > h.front().first)) continue;
        for (int k = 0; k < 8; ++k) one(i + k);
#endif
    }
    for (; i < nv; ++i) one(i);
    for (const auto& [t, v] : pen) {
        auto it = std::find_if(h.begin(), h.end(), [t = t](const C& c) { return c.second == t; });
        if (it != h.end()) it->first = v; else h.push_back({v, t});
    }
    std::sort(h.begin(), h.end(), better);            // best first; equal logits: the lower token id, like max_element
    if (greedy) { n = 1; cum = 1.0; return {{1.0f, h[0].second}}; }
    if (h.size() > keep) h.resize(keep);
    const float mx = h[0].first;
    std::vector<std::pair<float, int32_t>> p(h.size());
    for (size_t i = 0; i < h.size(); ++i) p[i] = {std::exp((h[i].first - mx) / s.temperature), h[i].second};
    // min-p: drop tokens less than min_p times as likely as the best one (p[0].first is 1 after scaling).
    if (s.min_p > 0.0f) while (p.size() > 1 && p.back().first < s.min_p * p[0].first) p.pop_back();
    double total = 0;
    for (auto& x : p) total += x.first;
    cum = 0;
    n = 0;
    while (n < p.size() && cum < s.top_p * total) cum += p[n++].first;
    if (n == 0) n = 1, cum = p[0].first;
    return p;
}

int32_t sample(const float* lg, size_t nv, const Sampling& s, const std::vector<int32_t>& recent, std::mt19937& rng) {
    size_t n = 0;
    double cum = 0;
    const std::vector<std::pair<float, int32_t>> p = sampling_candidates(lg, nv, s, recent, n, cum);
    if (s.temperature <= 0.0f) return p[0].second;
    std::uniform_real_distribution<double> u(0.0, cum);
    double r = u(rng);
    for (size_t i = 0; i < n; ++i) { r -= p[i].first; if (r <= 0) return p[i].second; }
    return p[n - 1].second;
}

std::vector<std::pair<int32_t, float>> distribution(const float* lg, size_t nv, const Sampling& s, const std::vector<int32_t>& recent) {
    size_t n = 0;
    double cum = 0;
    const std::vector<std::pair<float, int32_t>> p = sampling_candidates(lg, nv, s, recent, n, cum);
    std::vector<std::pair<int32_t, float>> out(n);
    for (size_t i = 0; i < n; ++i) out[i] = {p[i].second, (float)(p[i].first / cum)};
    return out;
}

// A token drawn from (token, weight) pairs (weights needn't add up to 1). Same as Speculator::draw.
int32_t draw_weighted(const Weights& w, std::mt19937& rng) {
    double total = 0.0;
    for (const auto& e : w) total += e.second;
    std::uniform_real_distribution<double> u(0.0, total);
    double r = u(rng);
    for (const auto& e : w) { r -= e.second; if (r <= 0.0) return e.first; }
    return w.back().first;
}

float prob_of(const Weights& w, int32_t t) {
    for (const auto& e : w) if (e.first == t) return e.second;
    return 0.0f;
}

// The model's own pick for each row; a guess is kept while the pick equals it.
AcceptOut accept_by_match(const float* rows, size_t stride, const std::vector<int32_t>& guesses, const PickFn& pick,
                          const StopFn& stop) {
    AcceptOut o;
    const int k = (int)guesses.size();
    for (int i = 0; i <= k; ++i) {
        const int32_t t = pick(rows + (size_t)i * stride, o.accepted);
        o.produced.push_back(t);
        if (i < k && t == guesses[i] && !stop(t)) { o.accepted.push_back(t); continue; }
        break;
    }
    return o;
}

// Speculative sampling: guess d kept with probability min(1, p(d) / q(d)); after a miss, the token comes from what p
// has over q.
AcceptOut accept_by_ratio(const float* rows, size_t stride, int32_t x, const std::vector<int32_t>& guesses,
                          const std::vector<Weights>& qs, const DistFn& dist, std::mt19937& rng, const StopFn& stop) {
    AcceptOut o;
    const int k = (int)guesses.size();
    for (int i = 0; i <= k; ++i) {
        const float* row = rows + (size_t)i * stride;
        std::vector<int32_t> ctx(1, x);
        ctx.insert(ctx.end(), o.accepted.begin(), o.accepted.end());
        const Weights p = dist(row, ctx);
        if (i == k) { o.produced.push_back(draw_weighted(p, rng)); break; }
        const int32_t d = guesses[i];
        const float pd = prob_of(p, d), qd = prob_of(qs[i], d);
        std::uniform_real_distribution<float> u(0.0f, 1.0f);
        if (qd > 0.0f && u(rng) * qd < pd) {
            o.produced.push_back(d);
            if (stop(d)) break;
            o.accepted.push_back(d);
            continue;
        }
        Weights r;
        for (const auto& [t, pt] : p) {
            const float v = pt - prob_of(qs[i], t);
            if (v > 0.0f) r.push_back({t, v});
        }
        o.produced.push_back(draw_weighted(r.empty() ? p : r, rng));
        break;
    }
    return o;
}

} // namespace tierlm
