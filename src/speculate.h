#pragma once
// Speculative decoding with a model's own MTP draft block (multi-token prediction), and prompt lookup.
//
// Each step: the small draft block guesses the next few tokens; the model then checks all of them in ONE pass,
// reading its weights once for several tokens instead of once per token. Guesses the model agrees with are free
// tokens; at the first disagreement the model's own choice is taken and the rest are undone (Model::accept).
// Every token that comes out is the one the model itself picks at that position, so with temperature 0 the reply
// is the same as without speculation (up to floating-point rounding), and with sampling it follows the same
// distribution.
//
// Prompt lookup: when the last few tokens also appear earlier in the conversation (a file being edited, code being
// quoted, a name being repeated), the tokens that followed them there are a good guess for what comes next. Those
// guesses are checked the same way, so they too only change how fast the reply comes, never what it says. It needs
// no draft block, so it works for every model; with a draft block, lookup guesses are used when there is a match
// and the draft block's otherwise. Lookup times its own checks and pauses while they are slower than plain steps.
#include "model.h"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <functional>
#include <random>
#include <vector>

namespace tierlm {

struct SpecStats {
    int steps = 0;         // checks run
    int drafted = 0;       // tokens guessed by the draft block
    int accepted = 0;      // guesses the model agreed with
    int looked = 0;        // of the guesses, those from prompt lookup
    int look_ok = 0;       // prompt-lookup guesses the model agreed with
    int carded = 0;        // of the checks, those picked and accepted on the card (no logits came back)
    double guess_s = 0, check_s = 0, catch_s = 0;   // time guessing, checking, and bringing the draft block up to date
};

class Speculator {
public:
    // n_draft: most tokens to guess per step. p_min: stop guessing once the draft block is less sure than this.
    explicit Speculator(Model& m, int n_draft = 3, float p_min = 0.0f);
    ~Speculator();
    Speculator(const Speculator&) = delete;
    Speculator& operator=(const Speculator&) = delete;

    // Like Model::eval for a whole conversation: toks is the full token list, of which the first m.n_past() are
    // already in the model's cache (the caller truncates the cache to the part that still matches). Evaluates the
    // rest, keeping the hidden states the draft block needs, and brings the draft block up to date.
    // Returns the prediction after the last token. `routing` (MoE models) receives the experts the router picked
    // for every token evaluated, as Model::eval gives them.
    std::vector<float> prompt(const std::vector<int32_t>& toks, int n_threads, std::vector<int32_t>* routing = nullptr);

    // One step after token x, which was just chosen and is not yet in the cache. sample(row, accepted) picks the
    // model's token from a row of logits, given the tokens accepted so far in this step (after x). stop(t) is true
    // for a token that ends the reply. Returns the tokens that follow x: the accepted guesses plus one more. Like x,
    // the last one is not yet in the cache. `routing` (MoE models) receives the experts picked for the tokens that
    // were kept (x and the accepted guesses), n_kept x n_layer x n_expert_used ids.
    using Sampler = std::function<int32_t(const float* logits, const std::vector<int32_t>& accepted)>;
    std::vector<int32_t> step(int32_t x, int n_threads, const Sampler& sample, const std::function<bool(int32_t)>& stop,
                              std::vector<int32_t>* routing = nullptr);

    // Sampling (temperature > 0): dist(row, context) gives the sampler's probabilities for a row of logits (the
    // tokens it could pick, after penalties, temperature and top-k/top-p/min-p), where context is the tokens chosen
    // since x (x first). With it, the draft block's guesses are drawn from its own probabilities q and a guess d is
    // kept with probability min(1, p(d)/q(d)); after one isn't, the token is drawn from what p has left over q
    // (speculative sampling): the reply follows exactly the model's own distribution, and far more guesses are kept
    // than by checking the model's own draw against the draft block's single best guess. Unset: guesses are the
    // draft block's best, kept when the model's own pick (sample) agrees.
    using Dist = std::function<std::vector<std::pair<int32_t, float>>(const float* logits, const std::vector<int32_t>& context)>;
    void set_sampling(Dist dist, std::mt19937* rng) { dist_ = std::move(dist); rng_ = rng; }
    void clear_sampling() { dist_ = nullptr; rng_ = nullptr; card_ = nullptr; card_rng_ = nullptr; }
    // (TIERLM_ENGINE=2) accept greedy checks on the card: only for a caller whose pick is the plain best token (no
    // penalties, bans or budgets). TIERLM_Q4X_ACCEPT=1 lets tierlm-logits turn it on; =0 turns this and card sampling off.
    void set_device_accept(bool on) { dev_accept_ = on; }
    // (TIERLM_ENGINE=2) Card sampling: checks picked and accepted on the card with the reply's own settings, the same
    // tokens from the same generator as sample / dist above give, and no row of logits comes back (with an MTP draft
    // block, its rows neither). Asked before each check, for x and the guesses it will check: rules() writes the
    // settings, the recent tokens before x (newest first, without the ones never penalised) and which of x and the
    // guesses are never penalised, and says true; or false when this check has to be picked on the host (banned tokens, a
    // forced token), which then happens through sample / dist: a reply can switch from check to check. rng: the generator
    // sample draws from. Unset (or clear_sampling()): the host picks, as before.
    struct CardRules { Sampling s; std::vector<int32_t> recent; std::vector<uint8_t> skip; };
    using CardRulesFn = std::function<bool(int32_t x, const std::vector<int32_t>& guesses, CardRules& out)>;
    void set_card_sampling(CardRulesFn rules, std::mt19937* rng) { card_ = std::move(rules); card_rng_ = rng; }

    // How many guesses per check, decided each time (draft block only): the draft block says how sure it is of each
    // guess, and a guess is worth checking only while the chance that it and all those before it are kept, times the
    // tokens per second the reply is making, beats what one more token costs the check. Checks come in two sizes, so
    // their graph is seldom laid out anew: n_draft guesses, or many (`most`, or what the model's working memory
    // takes: Model::check_width) when every one of the many pays. Both sides of "pays" are measured as replies go:
    // how often guesses of a given sureness are kept, and what a check costs per token. So where a token of a check
    // costs little (a model all in VRAM) sure stretches are guessed many at a time, and where it costs a lot (experts
    // read from RAM) the count stays as set. Off (the default): always n_draft guesses. tierlm-server turns it on
    // for draft blocks (up to 8; TIERLM_DRAFT_ADAPT=0 turns it off).
    void set_adaptive(bool on, int most = 8) { adapt_ = on; adapt_most_ = std::max(1, most); }
    // Width by measured cost (on since 0.9.13, Chad's choice; this or TIERLM_DRAFT_COST=0 turns it off): each check's
    // guesses are cut to the count k that gives the most expected tokens per millisecond, E(k) / (guessing + check of
    // k + 1), where a check's time for each width is measured as replies go (widths not seen yet: a line through
    // those that were) and each guess's chance of being kept is its sureness as kept lately (guesses of like
    // sureness, given all before them were kept). Guesses all come at once here (DFlash, the engine's chained MTP),
    // so the cut costs nothing; an MTP block with sampling makes them one at a time, each decided before it is made and
    // again before it is drawn (cost_more; off unless TIERLM_DRAFT_COST_MTP=1); on ggml's graphs the plain adaptive rule applies there. Greedy output never changes with it: only
    // which guesses are checked.
    void set_cost_mode(bool on) { if (cost_forced() < 0) cost_mode_ = on; }   // (the environment wins)
    static int cost_forced();       // TIERLM_DRAFT_COST: 0 off, 1 on, -1 not set
    bool cost_mode() const { return cost_mode_; }
    bool adaptive() const { return adapt_; }
    int adaptive_most() const { return adapt_most_; }

    // Guessing with the model itself, cut down to the experts in VRAM (Model::set_hot_only), for models with experts
    // split between VRAM and RAM and no draft block: each guess is a step on the GPU alone, and the whole model then
    // checks them all in one pass, reading its RAM experts once for several tokens. Not for models whose running
    // memory can't be rewound step by step (hybrid, Mamba): self_draft_ok() says whether it can be used.
    void set_self_draft(bool on) { self_ = on; }
    bool self_draft() const { return self_; }
    bool self_draft_ok() const;
    // Testing: guesses come from this function instead of the draft block (pos = position of x).
    using DraftSource = std::function<std::vector<int32_t>(int pos, int32_t x, int n)>;
    void set_draft_source(DraftSource f) { draft_src_ = std::move(f); }

    // Prompt lookup: guess up to n tokens (0 = off) from an earlier place in the conversation where the last
    // `min_match` or more tokens also appear.
    void set_lookup(int n, int min_match = 3) { lookup_max_ = std::max(0, n); lookup_min_ = std::max(1, min_match); look_len_ = lookup_max_; }
    int lookup() const { return lookup_max_; }
    // The guesses prompt lookup makes after context `ctx` (exposed for testing).
    std::vector<int32_t> lookup_guesses(const std::vector<int32_t>& ctx, int n) const;

    // The draft block's view of the conversation, saved and restored with the model's (Model::Snapshot).
    struct State { std::vector<float> h_last; int h_pos = -1, mtp_valid = 0; };
    State state() const { return {h_last_, h_pos_, mtp_valid_}; }
    void set_state(const State& s) { h_last_ = s.h_last; h_pos_ = s.h_pos; mtp_valid_ = s.mtp_valid; dfl_next_ = -1; dfl_pend_.clear(); mtp_pend_drop(); }
    // Remember the hidden state at the model's checkpoint (Model::checkpoint), so a prompt that goes back there
    // can carry on the draft block without recomputing from the start.
    void mark() {
        while (!marks_.empty() && marks_.back().h_pos >= h_pos_) marks_.pop_back();
        marks_.push_back(state());
        if (marks_.size() > 64) marks_.erase(marks_.begin() + 1);   // (far more than the model keeps checkpoints)
    }

    const SpecStats& stats() const { return st_; }
    // The model's conversation was cut back to n tokens and carried on without this speculator (several
    // connections: conversation 0 written in shared steps): what the draft block holds from n on is someone else's.
    void forget_after(int n) {
        mtp_valid_ = std::min(mtp_valid_, std::max(0, n));
        if (mtp_pend_pos_ + (int)mtp_pend_tok_.size() > n) mtp_pend_drop();
        if (m_.has_dflash()) { m_.dflash_forget(n); if (dfl_next_ > n) { dfl_next_ = -1; dfl_pend_.clear(); } }
        if (h_pos_ >= n) { h_pos_ = -1; h_last_.clear(); }
    }
    void reset_stats() { st_ = SpecStats(); }

private:
    Model& m_;
    int n_draft_;
    float p_min_;
    int32_t draw(const std::vector<std::pair<int32_t, float>>& w);
    static float prob_of(const std::vector<std::pair<int32_t, float>>& w, int32_t t);
    Dist dist_;
    bool dev_accept_ = false;
    CardRulesFn card_;
    std::mt19937* card_rng_ = nullptr;
    std::mt19937* rng_ = nullptr;
    std::vector<float> h_last_;   // the model's final hidden state at position h_pos_
    int h_pos_ = -1;
    int mtp_valid_ = 0;           // the draft block's cache is right for positions [0, mtp_valid_)
    // (0.9.13) The MTP draft block resting, as a DFlash drafter does (a round of 8 checks with its guesses slower than
    // plain steps: mtp_rest_ plain steps, twice as long after each further lost round). Its entries for the positions
    // written meanwhile wait (tokens from mtp_pend_pos_, and the hidden state before each) and are made in one go
    // before it guesses again: a draft block step a token for nothing would cost much of what resting saves.
    int mtp_rest_ = 0, mtp_rest_len_ = 32, mtp_round_n_ = 0, mtp_pend_pos_ = 0;
    double mtp_round_s_ = 0, mtp_round_tok_ = 0, mtp_plain_s_ = 0;
    bool mtp_resting_ = false;
    std::vector<int32_t> mtp_pend_tok_;
    std::vector<float> mtp_pend_h_;
    void mtp_pend_drop() { mtp_pend_tok_.clear(); mtp_pend_h_.clear(); }
    void mtp_flush(int n_threads);
    int dfl_next_ = -1;           // a DFlash drafter: its context holds the conversation up to here (-1: out of step)
    // (0.9.11) Its context updates not made yet: the layers' rows from dfl_pend_pos_ on, made in one go before its next
    // guesses. While it rests (dfl_rest_ steps without guesses, after a round of 8 checks with them that was slower
    // than plain steps), they gather here, so it guesses again knowing everything since.
    std::vector<float> dfl_pend_;
    int dfl_pend_pos_ = 0, dfl_rest_ = 0, dfl_rest_len_ = 32, dfl_round_n_ = 0;
    double dfl_round_s_ = 0, dfl_round_tok_ = 0;
    double dfl_plain_s_ = 0;      // a plain step, timed while it rests (not the first step of a rest: a check of another size is laid out again then)
    bool dfl_resting_ = false;
    void dfl_flush(int n_threads);
    std::vector<State> marks_;    // the states at the model's checkpoints (mark), in order of position
    SpecStats st_;
    DraftSource draft_src_;
    bool self_ = false;
    int lookup_max_ = 0, lookup_min_ = 3;
    int look_len_ = 0;            // guesses to make next time: shrinks after misses, grows back after hits
    std::vector<int32_t> hist_;   // the tokens in the model's cache, for prompt lookup
    // Prompt lookup pays for itself only when its checks give more tokens per second than plain steps: a guessed
    // token costs real time to check (on MoE models it reads its own experts), and a miss gets nothing for it. So
    // it times both and pauses when guessing is losing, trying again later (twice as late each time it loses, and
    // later still by how much it lost).
    double t_plain_ = 0;          // seconds per step without guesses (running average)
    double look_s_ = 0;           // this round of lookup checks: seconds, tokens produced, checks
    int look_tok_ = 0, look_n_ = 0;
    int pause_ = 0, pause_len_ = 16;   // steps left without lookup; how long the next pause is
    // set_adaptive: running averages (per model: they carry over from reply to reply)
    bool adapt_ = false;
    int adapt_most_ = 8;
    bool last_many_ = false;           // the last check was of the many-guesses size
    double ad_tok_ = 0, ad_ms_ = 0;    // tokens made and time spent, lately (their ratio: the reply's speed)
    double ad_w_ = 0, ad_t_ = 0, ad_ww_ = 0, ad_wt_ = 0, ad_n_ = 0;   // checks' widths and times: a line through them gives the cost per token
    double ad_guess_ms_ = 1.0;         // one guess, and its share of the catching up
    double ad_pred_ = 0, ad_kept_ = 0; // of the guesses that were put to the test: the sureness they came with, and how many were kept
    // set_cost_mode: a check's time by width (running averages, per model) and how often guesses of each sureness
    // (20 bands) were kept when tested
    bool cost_mode_ = true;
    double cw_ms_[17] = {}, cw_n_[17] = {};
    int cw_seen_[17] = {};                 // (checks of each width so far: the first two set it up on the card)
    double cs_w_ = 0, cs_t_ = 0, cs_ww_ = 0, cs_wt_ = 0, cs_n_ = 0;   // all widths: a line through them
    double cal_test_[20] = {}, cal_kept_[20] = {};
    double cg_ms_ = 0; int cg_n_ = 0;   // guessing's time a check (when guessed)
    double mg_ms_ = 0, mc_ms_ = 0; long mg_n_ = 0, mg_seen_ = 0, mc_n_ = 0;   // an MTP block: one guess's time, and bringing it up to date after a check
    long cost_hist_[17] = {}; long cost_checks_ = 0;
    double cost_check_ms(int w) const;
    double cost_keep_p(float sure) const;
    int cost_pick(const std::vector<float>& conf, double guess_ms) const;
    bool cost_more(int have, int most, double e, double chain, double p, double guess_ms, double next_ms = 0.0, double each_ms = 0.0) const;
    std::FILE* trace_ = nullptr;       // TIERLM_SPEC_TRACE
    std::vector<float> trace_q_;       // this check's guesses: how sure the draft block was of each
};

}
