// Card sampling end to end (tests/build_emu_tierlm.sh builds it): replies written through tierlm's Speculator and Model
// with TIERLM_ENGINE=2 on the host emulator, each one twice from the same seed: picked on the "card" (set_card_sampling)
// and picked on the host from the logits, as tools/server.cpp sets both up. The tokens must be the same and the
// generator must end in the same state. A third writing of every reply switches between card and host at random checks.
//   sample_e2e MODEL.gguf none|lookup|mtp|dflash REPLIES TOKENS [seed] [set]      (dflash: TIERLM_DFLASH=folder; it runs
//   with prompt lookup 6 beside it, as the chat page). set: any (default), a (temperature 0.7, top_k 40, top_p 0.9,
//   min_p 0.05, repeat penalty 1.1) or b (temperature 1, top_k 20, top_p 0.95, no min_p, no penalty), no thinking limit; c (with lookup):
//   nearly greedy, guesses mostly right, so many are kept and the state moves on by several tokens a check
// Guesses: none; prompt lookup's (certain guesses); the MTP block's, drawn; a DFlash drafter's, drawn from its
// candidates. Every reply has its own settings (the chat page's: temperature 1 / 0.7 / 0, top_k 20 / 40, top_p 0.95 /
// 0.9, min_p 0 / 0.05, repeat penalty 1 / 1.1, presence, frequency), some a thinking limit, whose closing token the
// host forces, and tokens that end the reply. Timed choices (adaptive widths, lookup's pauses) are left out: they would
// make two runs guess differently.
#include "speculate.h"
#include "sampler.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <string>

using namespace tierlm;

namespace {

struct Setup { Sampling s; int budget = 0; uint32_t seed = 0; std::vector<int32_t> prompt; };
struct Result { std::vector<int32_t> out; std::mt19937 rng; SpecStats st; bool ended = false; int forced = 0; };

constexpr int32_t kOpen = 7, kClose = 9, kLine = 5;           // (the "thinking" marks and a line's end, by residue below)
const std::vector<int32_t>* g_conv = nullptr;                  // (the reply being written: what prompt lookup searches)
std::vector<int32_t> g_script;                               // (set c) the reply without guesses
size_t g_prompt = 0;
bool g_plain = false;                                        // (writing it)
int g_mod = 48;                                              // (one token in this many ends a reply, one more is a control token)
bool is_end(int32_t t) { return t % g_mod == 1; }
bool is_skip(int32_t t) { return is_end(t) || t % g_mod == 2; }

// how: 0 host, 1 card, 2 switching
Result write(Model& m, Speculator& sp, const Setup& u, int how, int max_tokens, int V) {
    Result r;
    r.rng.seed(u.seed);
    std::mt19937 coin(u.seed ^ 0x5bd1e995u);
    m.reset();
    sp.set_state(Speculator::State());
    sp.reset_stats();
    std::vector<int32_t> cached = u.prompt;
    g_conv = &cached;
    bool in_think = u.budget > 0;
    int think_n = 0;
    bool think_nl = false, force_close = false;
    std::vector<float> unended;
    auto due_after = [&](const std::vector<int32_t>& ahead, bool every) {
        if (u.budget <= 0) return false;
        bool inth = in_think, nl = think_nl;
        int n = think_n;
        auto due = [&] { return inth && n >= u.budget && (nl || n >= u.budget + 3); };
        for (int32_t t : ahead) {
            if (t == kOpen) inth = true; else if (t == kClose) inth = false;
            else if (inth) { ++n; nl = t % 16 == kLine; }
            if (every && due()) return true;
        }
        return due();
    };
    auto unend = [&](const float* row) -> const float* {
        if (!force_close) return row;
        ++r.forced;
        unended.assign((size_t)V, -INFINITY);
        unended[kClose] = 0.0f;
        return unended.data();
    };
    auto recent_with = [&](const std::vector<int32_t>& extra) {
        std::vector<int32_t> rc;
        for (size_t j = extra.size(); j > 0 && (int)rc.size() < u.s.repeat_last_n; --j) if (!is_skip(extra[j - 1])) rc.push_back(extra[j - 1]);
        for (size_t j = cached.size(); j > 0 && (int)rc.size() < u.s.repeat_last_n; --j) if (!is_skip(cached[j - 1])) rc.push_back(cached[j - 1]);
        return rc;
    };
    int32_t cur = -1;
    auto pick = [&](const float* row, const std::vector<int32_t>& acc) {
        std::vector<int32_t> extra;
        if (cur >= 0) extra.push_back(cur);
        extra.insert(extra.end(), acc.begin(), acc.end());
        force_close = due_after(extra, false);
        return sample(unend(row), (size_t)V, u.s, recent_with(extra), r.rng);
    };
    sp.clear_sampling();
    if (u.s.temperature > 0.0f)
        sp.set_sampling([&](const float* row, const std::vector<int32_t>& ctx) {
            force_close = due_after(ctx, false);
            return distribution(unend(row), (size_t)V, u.s, recent_with(ctx));
        }, &r.rng);
    if (how > 0)
        sp.set_card_sampling([&](int32_t x0, const std::vector<int32_t>& guesses, Speculator::CardRules& cr) {
            if (how == 2 && coin() % 3 == 0) return false;
            std::vector<int32_t> toks(1, x0);
            toks.insert(toks.end(), guesses.begin(), guesses.end());
            if (due_after(toks, true)) return false;
            cr.s = u.s;
            cr.recent = recent_with({});
            for (int32_t t : toks) cr.skip.push_back(is_skip(t));
            return true;
        }, &r.rng);
    const std::vector<float> lg = sp.prompt(u.prompt, 1);
    int32_t x = pick(lg.data(), {});
    auto add = [&](int32_t t) {
        r.out.push_back(t);
        if (t == kOpen) in_think = u.budget > 0; else if (t == kClose) in_think = false;
        else if (in_think) { ++think_n; think_nl = t % 16 == kLine; }
    };
    while ((int)r.out.size() < max_tokens) {
        if (is_end(x)) { r.ended = true; break; }
        cur = x;
        const std::vector<int32_t> prod = sp.step(x, 1, pick, is_end);
        cur = -1;
        cached.push_back(x);
        cached.insert(cached.end(), prod.begin(), prod.end() - 1);
        add(x);
        for (size_t j = 0; j + 1 < prod.size(); ++j) add(prod[j]);
        x = prod.back();
    }
    r.out.push_back(x);
    r.st = sp.stats();
    sp.clear_sampling();
    return r;
}

}

int main(int argc, char** argv) {
    if (argc < 5) { std::fprintf(stderr, "sample_e2e MODEL.gguf none|lookup|mtp|dflash REPLIES TOKENS [seed]\n"); return 2; }
    const std::string src = argv[2];
    const int replies = std::atoi(argv[3]), n_tok = std::atoi(argv[4]);
    std::mt19937 g(argc > 5 ? (uint32_t)std::atoi(argv[5]) : 1u);
    LoadOptions o;
    o.max_ctx = 512; o.mtp = src == "mtp" || src == "dflash"; o.dflash = src == "dflash";
    auto m = Model::load(argv[1], o);
    const int V = m->hparams().n_vocab;
    const std::string set = argc > 6 ? argv[6] : "any";
    if (set == "any") g_mod = 24;                         // (replies that end by a token, their guesses too)
    if ((src == "mtp") != m->has_mtp() || (src == "dflash") != m->has_dflash()) { std::printf("sample_e2e: the model has no such guesser\n"); return 2; }
    Speculator sp(*m, src == "none" ? 0 : src == "lookup" ? 6 : 4);
    if (src == "dflash") sp.set_lookup(6);
    if (src == "lookup") {                                // (lookup's own guesses, without its timed pauses)
        sp.set_lookup(6, 1);
        sp.set_draft_source([&](int pos, int32_t x, int n) {
            std::vector<int32_t> c = *g_conv;
            c.push_back(x);
            std::vector<int32_t> d;
            if (!g_script.empty()) {                      // (set c: what the reply says without guesses, one in 5 wrong)
                for (size_t j = c.size() - g_prompt; j < g_script.size() && (int)d.size() < n; ++j) d.push_back(j % 5 == 4 ? 10 : g_script[j]);
                return d;
            }
            if (g_plain) return d;
            d = sp.lookup_guesses(c, n);
            // (a random model seldom repeats itself: then what followed some earlier place, certain guesses all the same)
            for (size_t j = (size_t)(pos * 7 + x) % c.size(); d.empty() || ((int)d.size() < n && j < c.size()); ++j) d.push_back(c[j % c.size()]);
            return d;
        });
    }
    long checks[3] = {}, carded[3] = {}, drafted[3] = {}, accepted[3] = {};
    int bad = 0, ended = 0, budgets = 0, looked = 0, forced = 0;
    for (int i = 0; i < replies; ++i) {
        Setup u;
        const float temps[] = {1.0f, 0.7f, 1.0f, 0.7f, 0.0f}, reps[] = {1.0f, 1.1f}, tps[] = {0.95f, 0.9f}, mps[] = {0.0f, 0.05f};
        u.s.temperature = temps[g() % 5]; u.s.top_k = g() % 2 ? 20 : 40; u.s.top_p = tps[g() % 2]; u.s.min_p = mps[g() % 2];
        u.s.repeat_penalty = reps[g() % 2]; u.s.presence_penalty = g() % 4 ? 0.0f : 1.5f; u.s.frequency_penalty = g() % 4 ? 0.0f : 0.5f;
        u.s.repeat_last_n = 64;
        if (g() % 6 == 0) { u.s.top_k = 0; u.s.top_p = 1.0f; u.s.min_p = 0.0f; }       // (long lists: every token)
        if (g() % 3 == 0) { u.budget = 2 + (int)(g() % 4); }
        if (set != "any") {
            u.budget = 0;
            u.s = Sampling();
            u.s.repeat_last_n = 64;
            if (set == "a") { u.s.temperature = 0.7f; u.s.top_k = 40; u.s.top_p = 0.9f; u.s.min_p = 0.05f; u.s.repeat_penalty = 1.1f; }
            else if (set == "c") { u.s.temperature = 0.03f; u.s.top_k = 40; u.s.top_p = 0.9f; u.s.min_p = 0.05f; u.s.repeat_penalty = 1.1f; }
            else { u.s.temperature = 1.0f; u.s.top_k = 20; u.s.top_p = 0.95f; u.s.min_p = 0.0f; u.s.repeat_penalty = 1.0f; }
        }
        u.seed = g();
        const int np = 8 + (int)(g() % 12), period = 3 + (int)(g() % 4);
        for (int k = 0; k < np; ++k) u.prompt.push_back(k < period ? 10 + (int32_t)(g() % 30) : u.prompt[(size_t)(k - period)]);
        Result r[3];
        g_prompt = u.prompt.size();
        g_script.clear();
        if (set == "c") { g_plain = true; g_script = write(*m, sp, u, 0, n_tok, V).out; g_plain = false; }
        for (int how = 0; how < 3; ++how) {
            r[how] = write(*m, sp, u, how, n_tok, V);
            checks[how] += r[how].st.steps; carded[how] += r[how].st.carded; drafted[how] += r[how].st.drafted; accepted[how] += r[how].st.accepted;
        }
        ended += r[0].ended; budgets += u.budget > 0; forced += r[0].forced; looked += r[1].st.looked;
        for (int how = 1; how < 3; ++how)
            if (r[how].out != r[0].out || !(r[how].rng == r[0].rng)) {
                ++bad;
                size_t d = 0;
                while (d < r[0].out.size() && d < r[how].out.size() && r[0].out[d] == r[how].out[d]) ++d;
                std::printf("  reply %d (T %.1f k %d p %.2f m %.2f r %.1f, limit %d) %s: differs from the host's at token %zu of %zu%s\n", i, u.s.temperature, u.s.top_k,
                            u.s.top_p, u.s.min_p, u.s.repeat_penalty, u.budget, how == 1 ? "card" : "switching", d, r[0].out.size(), r[how].rng == r[0].rng ? "" : ", generator too");
            }
    }
    // (without a thinking limit every check of the second writing must have been the card's)
    const bool ok = bad == 0 && carded[0] == 0 && carded[1] > 0 && (budgets > 0 || carded[1] == checks[1]) && carded[2] > 0 && carded[2] < checks[2] &&
                    (src == "none" || drafted[1] > 0) && (set != "c" || accepted[1] > 0) && (forced == 0 || carded[1] < checks[1]);
    std::printf("sample_e2e %s, settings %s: %d replies (%d ended by a token, %d with a thinking limit, its closing token forced in %d rows); host %ld checks (%ld of %ld guesses kept); "
                "card %ld checks, %ld on the card (%d guesses from lookup); switching %ld checks, %ld on the card; tokens and generators identical in %d of %d -> %s\n",
                src.c_str(), set.c_str(), replies, ended, budgets, forced, checks[0], accepted[0], drafted[0], checks[1], carded[1], looked, checks[2], carded[2],
                2 * replies - bad, 2 * replies, ok ? "ok" : "FAIL");
    return ok ? 0 : 1;
}
