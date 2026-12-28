#pragma once
// The host sampler: how tierlm picks the next token from a row of logits, and how a check keeps or drops guessed
// tokens (speculative decoding). Moved unchanged from tools/server.cpp (sampler) and src/speculate.cpp (the accept
// step, as a free-standing copy) so a GPU sampler has one reference to match token for token.
//
// Exact rules, in order. "logit" is the float the model wrote; all arithmetic is IEEE float unless marked double.
//
// 1. Penalties (only if repeat_penalty is not 1 and > 0, or presence or frequency penalty is not 0).
//    `recent` is the caller's list of recent tokens (the server passes newest first, already cut to repeat_last_n and
//    without end/control tokens). The last min(|recent|, max(0, repeat_last_n)) entries are read; ids outside
//    [0, nv) are skipped. For each distinct token t among them, with cnt = how often it appears there:
//        v = logit[t]
//        if repeat_penalty applies: v = v > 0 ? v / repeat_penalty : v * repeat_penalty
//        v -= presence_penalty + frequency_penalty * (float)cnt        (one float expression, as written)
//    The row itself is not changed; the penalised values replace the logits of those tokens below.
//
// 2. Candidate set. keep = 1 if temperature <= 0, else min(top_k > 0 ? top_k : 1024, nv). Total order on tokens:
//    higher logit first, equal logits: lower id first. Result: the `keep` best tokens by this order over the
//    penalised row. (Computed without touching every probability: the want = min(nv, keep + |pen|) best tokens by
//    the unpenalised logits are found with a heap, the penalised values are written over / appended, the lot is
//    sorted by the order above and cut to keep. That equals the full sort exactly: a token outside the heap is
//    beaten, or tied with a lower id, by at least `keep` unpenalised tokens. The 8-wide skip in the scan only skips
//    groups whose best is <= the heap's worst, which the heap would not take one by one either.) NaN logits: order
//    unspecified, as before.
//
// 3. Greedy (temperature <= 0): the first candidate, probability 1. No random number is drawn.
//
// 4. Weights: w_i = expf((l_i - l_0) / temperature) for the kept candidates in order (l_0 the best, so w_0 = 1).
//    Not normalised.
//
// 5. min-p (if min_p > 0): while more than one candidate is left and the last one's w < min_p * w_0, drop the last.
//
// 6. top-p: total = sum of w_i in order (double). n = smallest count with cum >= top_p * total, where cum is the
//    running double sum of w_0..w_{n-1} (top_p is float, promoted); all of them if that never happens; at least 1
//    (then cum = w_0).
//
// 7. Draw: u = std::uniform_real_distribution<double>(0, cum)(rng) on std::mt19937; r = u; for i < n: r -= w_i
//    (double), return token i at the first r <= 0; else token n-1. With libstdc++ (GCC, Linux) u is
//    cum * c + 0 with c = (a + b * 2^32) / 2^64 in double, a and b two successive mt19937 outputs (a first), and
//    c = nextafter(1, 0) if it rounds to 1. MSVC's library computes it its own way: the same seed may give a
//    different u on Windows than on Linux. A GPU sampler must reproduce the platform's formula (or a new RNG gets
//    its own setting, with this one as the fallback, rule 6).
//
// distribution() returns (token, w_i / cum as float) for i < n (greedy: the one token, 1.0): the p(.) speculative
// sampling uses.
//
// Seeding (server): one std::mt19937 per engine, seeded with (uint32_t)seed when a seed is set (load and each reply
// with a seed), std::random_device otherwise; draws run on in the same generator across tokens and checks.
//
// Speculative acceptance (the check after k guesses d_0..d_{k-1} following token x; rows 0..k of logits):
//  - accept_by_match (temperature 0, or sampling without the draft's probabilities): for row i = 0..k,
//    t = pick(row_i, accepted); produce t; if i < k and t == d_i and !stop(t): accept it and go on; else stop.
//    pick is the server's sample() (with its penalty context), so it draws from rng when temperature > 0.
//  - accept_by_ratio (speculative sampling): for row i = 0..k, p = dist(row_i, [x] + accepted).
//    i == k: produce draw_weighted(p), done. Else u = uniform_real_distribution<float>(0, 1)(rng) (libstdc++: one
//    mt19937 output / 2^32 in float), keep d_i when q(d_i) > 0 and u * q(d_i) < p(d_i) (float); a kept d_i that is a
//    stop token ends the check after being produced. Not kept: produce draw_weighted(max(0, p - q) over p's tokens,
//    in p's order; p itself if that is empty), done. q(t) and p(t) are 0 for tokens not listed.
//  - draw_weighted(w): total = double sum of w; u = uniform_real_distribution<double>(0, total)(rng); subtract in
//    order, first r <= 0 wins, else the last.
// The caller keeps x and the accepted guesses (Model::accept(1 + accepted)); the last produced token is the next x.
#include <cstddef>
#include <cstdint>
#include <functional>
#include <random>
#include <utility>
#include <vector>

namespace tierlm {

// Sampling settings, as in LM Studio / llama.cpp.
struct Sampling {
    float temperature = 0.7f, top_p = 0.9f, min_p = 0.05f, repeat_penalty = 1.1f;
    float presence_penalty = 0.0f, frequency_penalty = 0.0f;   // OpenAI's: subtracted from a used token's logit
    int top_k = 40, repeat_last_n = 64;
};

// Steps 1-6: the tokens sampling could pick, best first, with their weights (greedy: {1, best}), n = how many of them
// top-p keeps, cum = the sum of those n weights.
std::vector<std::pair<float, int32_t>> sampling_candidates(const float* lg, size_t nv, const Sampling& s,
                                                           const std::vector<int32_t>& recent, size_t& n, double& cum);
// Steps 1-7: one token.
int32_t sample(const float* lg, size_t nv, const Sampling& s, const std::vector<int32_t>& recent, std::mt19937& rng);
// The probabilities sample() picks with: (token, probability) for each token it could pick.
std::vector<std::pair<int32_t, float>> distribution(const float* lg, size_t nv, const Sampling& s, const std::vector<int32_t>& recent);

// ---- speculative acceptance (reference copy of Speculator::step's part 3) ----
using Weights = std::vector<std::pair<int32_t, float>>;
int32_t draw_weighted(const Weights& w, std::mt19937& rng);
float prob_of(const Weights& w, int32_t t);

struct AcceptOut {
    std::vector<int32_t> produced;   // the accepted guesses, then the model's own next token (unless a stop ended it)
    std::vector<int32_t> accepted;   // guesses kept (to stay in the cache with x)
};
// rows: k + 1 rows of logits, `stride` floats apart (k = guesses.size()).
using PickFn = std::function<int32_t(const float* row, const std::vector<int32_t>& accepted)>;
using DistFn = std::function<Weights(const float* row, const std::vector<int32_t>& context)>;
using StopFn = std::function<bool(int32_t)>;
AcceptOut accept_by_match(const float* rows, size_t stride, const std::vector<int32_t>& guesses, const PickFn& pick,
                          const StopFn& stop);
// qs[i]: the draft's probabilities guess i was drawn from (guesses without a draw: {{d_i, 1}}).
AcceptOut accept_by_ratio(const float* rows, size_t stride, int32_t x, const std::vector<int32_t>& guesses,
                          const std::vector<Weights>& qs, const DistFn& dist, std::mt19937& rng, const StopFn& stop);

} // namespace tierlm
