#include "gap_clock.h"
#include "prompt_times.h"
#include "par_for.h"
#include "speculate.h"
#include "sampler.h"
#include "vec_scan.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <chrono>
#include <stdexcept>

namespace tierlm {

Speculator::Speculator(Model& m, int n_draft, float p_min) : m_(m), n_draft_(std::max(0, n_draft)), p_min_(p_min) {
    // TIERLM_SPEC_TRACE=file (developers): a line per check (appended; every speculator of the process writes there)
    if (const char* e = std::getenv("TIERLM_SPEC_TRACE"); e && *e) trace_ = std::fopen(e, "a");
    if (const int f = cost_forced(); f >= 0) cost_mode_ = f == 1;
}

int Speculator::cost_forced() {
    const char* e = std::getenv("TIERLM_DRAFT_COST");
    return !e || !*e ? -1 : e[0] != '0' ? 1 : 0;
}

// (set_cost_mode) a check of width w: its measured time once seen twice, else the line through every check timed
// (else 0: nothing known yet, so no cut is made)
double Speculator::cost_check_ms(int w) const {
    if (w >= 1 && w <= 16 && cw_n_[w] >= 2.0) return cw_ms_[w];
    if (cs_n_ < 4) return 0.0;
    const double n = cs_n_, mw = cs_w_ / n, mt = cs_t_ / n, var = cs_ww_ / n - mw * mw, cov = cs_wt_ / n - mw * mt;
    const double b = var > 0.25 ? std::max(0.0, cov / var) : mt / (mw + 4.0), a = std::max(0.0, mt - b * mw);
    return a + b * w;
}
// a guess of this sureness, its chance of being kept given those before it were: as such guesses were kept lately
// (two guesses' worth of the sureness itself to start)
double Speculator::cost_keep_p(float sure) const {
    const int b = std::min(19, std::max(0, (int)(sure * 20.0f)));
    return (cal_kept_[b] + 2.0 * sure) / (cal_test_[b] + 2.0);
}
// the count of guesses (0..conf.size()) with the most expected tokens per millisecond
int Speculator::cost_pick(const std::vector<float>& conf, double guess_ms) const {
    const int n = (int)conf.size();
    if (n == 0 || cost_check_ms(1) <= 0.0) return n;
    int best = 0;
    double rate = 1.0 / (guess_ms + cost_check_ms(1)), e = 1.0, chain = 1.0;
    for (int i = 0; i < n; ++i) {
        chain *= cost_keep_p(conf[(size_t)i]);
        e += chain;
        const double t = guess_ms + cost_check_ms(i + 2);
        if (t > 0.0 && e / t > rate) { rate = e / t; best = i + 1; }
    }
    return best;
}
// Sampling: is one more guess worth checking, after `have` guesses (e: the words expected so far, chain: the chance they
// are all kept)? p: a guess's chance at the next place, known before it is drawn; the places after it are taken to be as
// sure. Nothing here may depend on the guess itself: a rule that looks at the drawn guess and then leaves it out makes
// the word at that place come from the model's draw only when an unlikely word was guessed, and the reply leans to the
// likelier words (Dec 22: cost_pick did, with sampling). Decided before the draw, the words' chances are the model's.
// whole: the reply's own words per ms lately (0: not known). Then a place is worth it when the words it adds come faster than that: the most words
// per ms over the reply, where the best rate of each check by itself stops sure stretches too early and unsure ones too late.
// next_ms, each_ms: guesses made one at a time (an MTP block): what the next one still costs to make, and each after it.
bool Speculator::cost_more(int have, int most, double e, double chain, double p, double guess_ms, double next_ms, double each_ms, double whole) const {
    const double now = guess_ms + cost_check_ms(have + 1);
    if (cost_check_ms(1) <= 0.0 || now <= 0.0) return true;
    const double rate = e / now, e0 = e;
    for (int n = have + 1; n <= most; ++n) {
        chain *= p; e += chain;
        const double t = guess_ms + next_ms + each_ms * (n - have - 1) + cost_check_ms(n + 1);
        if (whole > 0.0 ? e - e0 > whole * (t - now) : t > 0.0 && e / t > rate) return true;
    }
    return false;
}
Speculator::~Speculator() { if (trace_) std::fclose(trace_); }

std::vector<float> Speculator::prompt(const std::vector<int32_t>& toks, int n_threads, std::vector<int32_t>* routing) {
    if (routing) routing->clear();
    const int E = m_.hparams().hidden_width(), end = (int)toks.size();
    if (end == 0) return {};
    const int n0 = m_.n_past();                       // tokens [0, n0) are in the cache and unchanged
    if (m_.has_mtp() && n0 > 0 && h_pos_ != n0 - 1)
        for (const State& ck : marks_)
            if (ck.h_pos == n0 - 1 && !ck.h_last.empty()) { h_last_ = ck.h_last; h_pos_ = ck.h_pos; break; }   // the model went back to a checkpoint: so do we
    // The draft block's entry at position p needs token p and the model's hidden state at p - 1. Entries before
    // c are still right. To redo the rest we need the hidden state at c - 1: kept from last time, or recomputed.
    const int c = std::min(mtp_valid_, n0);
    // (Without a draft block nothing needs the hidden states: the cache is reused as it is.)
    const int s_req = !m_.has_mtp() ? n0 : c == 0 ? 0 : (h_pos_ == c - 1 ? c : c - 1);
    if (n0 > s_req) m_.truncate(s_req);               // (hybrid models start over from 0 instead)
    int s = m_.n_past();
    if (s >= end) { m_.truncate(end - 1); s = m_.n_past(); }   // always evaluate at least one token

    // Each batch of the prompt, then the draft block's entries it makes possible: position p needs the model's
    // hidden state at p - 1, so after the batch [off, off + k) the draft block can do every position up to off + k
    // (its token is known). Positions [c, end) need (re)doing; the hidden state for c - 1 is in the first batch
    // (s <= c - 1) or kept (h_pos_). One batch's hidden states at a time: holding the whole prompt's until it was
    // read (as before 0.9.6) was the model's hidden width a token (Flash-Next's: all its streams), gigabytes for a
    // long prompt, copied again each time the vector grew.
    // A DFlash drafter: what it holds from s on is being redone; its context gets the last `window` tokens' taps.
    const bool dfl = m_.has_dflash();
    const int dwin = dfl ? m_.dflash_config()->window : 0, TW = dfl ? m_.dflash_tap_width() : 0;
    if (dfl) m_.dflash_forget(s);
    std::vector<float> lg, hrows;
    std::vector<float> h_prev;                        // the last batch's last hidden state (for a position held back, see below)
    int h_prev_pos = -1;
    int pm = c;                                       // the draft block's next position
    std::vector<int32_t> part;
    struct Expect { Model& m; ~Expect() { m.expect_tokens(0); } } expect{m_};
    m_.expect_tokens(end);
    for (int off = s; off < end; ) {
        const int k = std::min(m_.batch_at(off), end - off);       // (fewer at a time far into a long context)
        const bool need_taps = dfl && off + k > end - dwin;
        // (the hidden states only for a draft block that reads them: without one the step can be the new engine's)
        Model::EvalOut r = m_.eval_ex(toks.data() + off, k, n_threads, 1, (!dfl && m_.has_mtp()) || need_taps, 1, routing ? &part : nullptr);
        if (need_taps && r.taps.size() == (size_t)k * TW) {
            const int from = std::max(off, end - dwin);
            m_.dflash_context(r.taps.data() + (size_t)(from - off) * TW, off + k - from, from, n_threads);
        }
        if (routing) {
            prompt_times::Scope pt(prompt_times::PICKS);
            if (host_fast() && off == s) routing->reserve(part.size() / (size_t)k * (size_t)(end - s));
            routing->insert(routing->end(), part.begin(), part.end());
        }
        lg = std::move(r.logits);
        if (m_.has_mtp()) {
            // (the position after the batch only when its token isn't an image's word: the draft block places an
            // image's words where the model put them, which it hasn't yet. Until 0.9.10 a batch ending just before
            // an image stopped the reply: "MTP: an image's words the model hasn't read". It's done after the next batch.)
            int upto = std::min(end, off + k + 1);
            if (upto == off + k + 1 && Model::is_image_id(toks[off + k])) upto = off + k;
            for (int p0 = std::max(pm, c), kk = 0; p0 < upto; p0 += kk) {
                kk = std::min(m_.batch_at(p0), upto - p0);
                hrows.assign((size_t)kk * E, 0.0f);
                for (int i = 0; i < kk; ++i) {
                    const int q = p0 + i - 1;         // the hidden state paired with token p0 + i
                    const float* src = q < 0 ? nullptr : q >= off ? r.hidden.data() + (size_t)(q - off) * E
                                                         : q == h_prev_pos ? h_prev.data()
                                                         : q < s && q == h_pos_ ? h_last_.data() : nullptr;
                    if (q >= 0 && !src) throw std::runtime_error("speculative decoding: missing hidden state");
                    if (src) std::copy(src, src + E, hrows.begin() + (size_t)i * E);
                }
                m_.mtp_eval(toks.data() + p0, hrows.data(), kk, p0, n_threads, nullptr, Model::MtpOut::Nothing);
            }
            pm = std::max(pm, upto);
        }
        if (m_.has_mtp()) { h_prev.assign(r.hidden.end() - E, r.hidden.end()); h_prev_pos = off + k - 1; }
        off += k;
        if (off >= end && r.hidden.size() >= (size_t)E) h_last_.assign(r.hidden.end() - E, r.hidden.end());
    }
    h_pos_ = end - 1;
    mtp_valid_ = end;
    dfl_next_ = dfl ? end : -1;
    // (each reply starts guessing, its rests after a losing round at 32 steps)
    dfl_rest_len_ = 32;
    dfl_pend_.clear(); dfl_rest_ = 0; dfl_round_n_ = 0; dfl_round_s_ = dfl_round_tok_ = 0; dfl_resting_ = false;
    mtp_pend_drop(); mtp_rest_ = 0; mtp_round_n_ = 0; mtp_round_s_ = mtp_round_tok_ = 0; mtp_resting_ = false; mtp_rest_len_ = 32;
    hist_ = toks;
    look_len_ = lookup_max_;                          // each reply starts with full-length guesses
    look_s_ = 0; look_tok_ = look_n_ = pause_ = 0; pause_len_ = 16;   // and lookup on (t_plain_ stays: same model)
    return lg;
}

// The most recent earlier place where the last `len` tokens of ctx appear (len from longest to lookup_min_), and the
// tokens that followed there.
std::vector<int32_t> Speculator::lookup_guesses(const std::vector<int32_t>& ctx, int n) const {
    std::vector<int32_t> out;
    const int N = (int)ctx.size();
    if (n <= 0 || N < lookup_min_ + 1) return out;
    const int longest = std::min(lookup_min_ + 3, N - 1);
    // The longest stretch that ends as the conversation does and stands earlier in it too, the last such one: one pass from the end
    // (a pass a length before: the whole conversation four times over when nothing matched).
    int best = 0, at = -1;                                         // its length, and where what follows it starts
    const int32_t last = ctx[N - 1];
    for (int e = N - 2; e >= lookup_min_ - 1 && best < longest; --e) {
        if (ctx[e] != last || Model::is_image_id(ctx[e + 1])) continue;   // (never an image's words)
        int l = 1;
        const int most = std::min(longest, e + 1);
        while (l < most && ctx[e - l] == ctx[N - 1 - l]) ++l;
        if (l >= lookup_min_ && l > best) { best = l; at = e + 1; }
    }
    for (int j = at; at >= 0 && j < N && (int)out.size() < n && !Model::is_image_id(ctx[j]); ++j) out.push_back(ctx[j]);
    return out;
}

// A token drawn from (token, weight) pairs (weights needn't add up to 1).
// (src/sampler.h's draw_weighted / prob_of)
int32_t Speculator::draw(const std::vector<std::pair<int32_t, float>>& w) { return draw_weighted(w, *rng_); }

float Speculator::prob_of(const std::vector<std::pair<int32_t, float>>& w, int32_t t) { return tierlm::prob_of(w, t); }

bool Speculator::self_draft_ok() const {
    return (m_.has_split_experts() || m_.hparams().looped()) && m_.draft_ok();
}

// Guessing with the model itself: what's cut. Experts split between VRAM and RAM: only the VRAM ones (set_hot_only).
// A looped model: one pass of its loop instead of all (set_loop_draft). Both when both apply.
// TIERLM_LOOP_DRAFT=n (tests): n passes; TIERLM_LOOP_DRAFT_HOT=0: a looped model's guesses with all its experts.
static void self_cut(Model& m, bool on) {
    static const int passes = [] { const char* e = std::getenv("TIERLM_LOOP_DRAFT"); return e ? std::max(1, std::atoi(e)) : 1; }();
    static const bool loop_hot = [] { const char* e = std::getenv("TIERLM_LOOP_DRAFT_HOT"); return !e || std::atoi(e) != 0; }();
    const bool looped = m.hparams().looped();
    m.set_hot_only(on && m.has_split_experts() && (!looped || loop_hot));
    m.set_loop_draft(on && looped ? passes : 0);
}

void Speculator::dfl_flush(int n_threads) {
    const int TW = m_.dflash_tap_width();
    if (dfl_pend_.empty() || TW <= 0) return;
    m_.dflash_context(dfl_pend_.data(), (int)(dfl_pend_.size() / TW), dfl_pend_pos_, n_threads);
    dfl_pend_.clear();
}

std::vector<int32_t> Speculator::step(int32_t x, int n_threads, const Sampler& sample, const std::function<bool(int32_t)>& stop,
                                      std::vector<int32_t>* routing) {
    gap_round();
    const int P = m_.n_past(), E = m_.hparams().hidden_width(), V = m_.hparams().n_vocab;
    const int room = m_.max_ctx() - P - 1;            // positions left after x
    // (adaptive: see set_adaptive; a guess needs room in the check the model's working memory holds)
    const bool adapt = adapt_ && (m_.has_mtp() || m_.has_dflash()) && !draft_src_ && n_draft_ > 0;
    // Two sizes of check, the set number of guesses or many: a check of another size than the last has to be laid
    // out again, which costs as much as one or two tokens (measured: 3 to 13 ms), so the size changes only when it
    // clearly pays. (Deciding every count freely was measured too: the size changed at more than half the checks, and
    // that took back what the longer guesses gained.) Until a few checks have been timed: the set number.
    // (a DFlash drafter: no more than its block guesses)
    const int most = m_.has_dflash() ? std::min(adapt_most_, m_.dflash_config()->block - 1) : adapt_most_;
    const int n_many = std::max(n_draft_, std::min(most, m_.check_width() - 1));   // (never fewer than were set)
    const int n_few = n_draft_;
    const bool cost = cost_mode_ && (m_.has_mtp() || m_.has_dflash()) && !draft_src_ && n_draft_ > 0;
    bool guessed = false;                             // (set_cost_mode: this check's guessing is timed)
    bool mtp_ahead = false;                           // (the guess rule decides an MTP block's guesses, with sampling)
    // (cost mode: a DFlash block's guesses all come at once, so all of them are offered to the cut; an MTP block's
    //  count is the adaptive rule's, the cut then applies to the engine's chained guesses)
    const int n_max = std::max(0, std::min((adapt && ad_n_ >= 8) || (cost && m_.has_dflash()) ? n_many : n_draft_, room));
    // What one more token must bring in to be worth its place in the check: the reply's speed times the token's cost.
    double theta = 0.5;
    if (adapt && ad_ms_ > 0 && ad_n_ >= 8) {
        const double n = ad_n_, mw = ad_w_ / n, mt = ad_t_ / n, var = ad_ww_ / n - mw * mw, cov = ad_wt_ / n - mw * mt;
        double per = var > 0.3 ? cov / var : mt / (mw + 4.0);          // ms per token of a check (few widths seen: a guess at it)
        per = std::min(std::max(per, mt / (mw + 12.0)), mt / (mw + 0.5));
        theta = std::min(0.9, std::max(0.2, ad_tok_ / ad_ms_ * (per + ad_guess_ms_)));
        static const double fixed = [] { const char* e = std::getenv("TIERLM_DRAFT_THETA"); return e ? std::atof(e) : -1.0; }();   // (tests)
        if (fixed >= 0) theta = fixed;
    }
    // (how much of its sureness the draft block earns: of the guesses tested lately, kept over expected. Above 1 too:
    // Flash-Next's draft block on code is surer of less than it gets right)
    const double trust = ad_pred_ > 4.0 ? std::min(1.3, std::max(0.5, ad_kept_ / ad_pred_)) : 0.95;
    // (the last check had many guesses: this one keeps that size unless its guesses are far from paying)
    const double bar = adapt && last_many_ ? theta * 0.6 : theta;
    std::vector<float> conf;                          // how sure the draft block was of each guess made
    double chance = 1.0;                              // that every guess so far is kept
    const auto t0 = std::chrono::steady_clock::now();

    // (adaptive, timed: the many when, together, the guesses past the few are expected to bring in more than
    // their place in the check costs, else the few. Each one on its own having to pay was too strict: a stretch
    // of sure guesses ending in a less sure one was cut to the few, and on Qwen3.8 Flash-Next a load could stay
    // with the few all along, 99.5 tok/s where the many made 126.)
    // Sampling: each place past the few is decided by itself, before its guess is drawn, and nothing is cut afterwards. cut_to_few weighs the sureness of
    // later places, which depends on the words drawn: leaving out a drawn guess for that makes the reply lean to words the drafter goes on surely after, and
    // to ending (its end tokens were never cut). Found Dec 28; in every version before with an MTP block and sampling. TIERLM_SPEC_CUT_OLD=1: as before (tests)
    static const bool cut_old = [] { const char* e = std::getenv("TIERLM_SPEC_CUT_OLD"); return e && *e && *e != '0'; }();
    const bool by_place = dist_ && !cut_old;
    const double floor_ = by_place ? bar : bar * 0.5;   // (what a place past the few must be expected to bring in)
    auto cut_to_few = [&](std::vector<int32_t>& drafts, std::vector<float>& conf, std::vector<std::vector<std::pair<int32_t, float>>>& qs,
                          int n_many, int n_few, int n_max, bool adapt, double trust, double bar, const std::function<bool(int32_t)>& stop) {
        if (!by_place && adapt && ad_n_ >= 8 && n_max == n_many && (int)drafts.size() > n_few &&
            !(std::find_if(drafts.begin(), drafts.end(), stop) != drafts.end())) {
            double c = 1.0, extra = 0.0;
            for (size_t i = 0; i < conf.size(); ++i) { c *= trust * conf[i]; if ((int)i >= n_few) extra += std::min(1.0, c); }
            if ((int)drafts.size() < n_many || extra < bar * (n_many - n_few)) {
                drafts.resize(n_few); conf.resize(n_few);
                if (dist_) qs.resize(n_few);
            }
        }
    };
    static const int dev_env = [] { const char* e = std::getenv("TIERLM_Q4X_ACCEPT"); return e ? std::atoi(e) : -1; }();
    const bool dev_able = dev_env != 0 && (card_ || dev_accept_) && m_.engine_check_able();
    const bool card_on = dev_able && card_;
    // ---- 1. guess ----
    trace_q_.clear();
    std::vector<int32_t> drafts;
    std::vector<std::vector<std::pair<int32_t, float>>> qs;   // sampling: the probabilities each guess was drawn from
    if (hist_.size() != (size_t)P) hist_.clear();     // out of step with the cache (it was changed elsewhere): no lookup
    // Prompt lookup's guesses for after x (none if the conversation has no match).
    std::vector<int32_t> look;
    const int n_look = std::max(0, std::min(std::min(look_len_, lookup_max_), room));
    const bool paused = pause_ > 0;
    if (paused) --pause_;
    // TIERLM_SPEC_PARTS=1 (developers): every 64 checks, what the guessing part of a check is spent on
    static const bool parts = std::getenv("TIERLM_SPEC_PARTS") != nullptr;
    double part_look = 0, part_draft = 0;
    if (!draft_src_ && n_look > 0 && !hist_.empty() && !paused) {
        const auto lt = std::chrono::steady_clock::now();
        hist_.push_back(x);
        look = lookup_guesses(hist_, n_look);
        hist_.pop_back();
        if (parts) part_look = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - lt).count();
        for (size_t i = 0; i < look.size(); ++i)
            if (stop(look[i])) { look.resize(i + 1); break; }
    }
    const bool self_used = self_ && !draft_src_ && !m_.has_mtp() && !m_.has_dflash() && self_draft_ok();
    // A DFlash drafter: a whole block of guesses from one step of its own, of which the set number are checked, or
    // (adaptive, as with a draft block) the many when they pay: see below. Not adaptive: as many as fit in the check.
    const int n_dfl = !m_.has_dflash() ? 0 : adapt ? n_max
                    : std::max(0, std::min(m_.dflash_config()->block - 1, std::min(room, m_.check_width() - 1)));
    if (draft_src_) {
        drafts = draft_src_(P, x, n_max);
        if ((int)drafts.size() > n_max) drafts.resize(n_max);
    } else if (m_.has_dflash()) {
        if (dfl_rest_ > 0) --dfl_rest_;                // (resting: a plain step)
        else if (n_dfl > 0 && dfl_next_ == P) {
            const auto dt0 = std::chrono::steady_clock::now();
            dfl_flush(n_threads);
            gap_tick("lookup and choices");
            Model::DflashGuess gs = m_.dflash_guess(x, P, n_threads, dist_ != nullptr, rng_);
            gap_tick("GUESS");
            guessed = true;
            if (parts) part_draft += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - dt0).count();
            const bool ahead = cost && dist_ && gs.q.size() >= gs.toks.size();   // (sampling: each place decided before its guess is looked at)
            // TIERLM_DRAFT_COST_WHOLE=1: by the whole reply's speed. Off: 15 sampled replies each way showed about 1%, within luck (5080-2026-12-28-replies)
            static const bool by_whole = [] { const char* v = std::getenv("TIERLM_DRAFT_COST_WHOLE"); return v && *v && v[0] != '0'; }();
            const double whole = by_whole && adapt && ad_n_ >= 8 && ad_ms_ > 0 ? ad_tok_ / ad_ms_ : 0.0;   // (earlier checks only)
            double c_e = 1.0, c_chain = 1.0;
            for (int i = 0; i < (int)gs.toks.size() && i < n_dfl; ++i) {
                float sure = gs.sure[i];
                if (ahead) {                                 // the place's best chance, whichever word was drawn
                    if (!gs.best) {
                        sure = 0.0f;
                        for (const auto& c : gs.q[i]) sure = std::max(sure, c.second);
                    }
                    const double p = cost_keep_p(sure);
                    if (!cost_more(i, std::min((int)gs.toks.size(), n_dfl), c_e, c_chain, p, cg_n_ > 0 ? cg_ms_ : 0.0, 0.0, 0.0, whole)) break;
                    c_chain *= p; c_e += c_chain;
                }
                if (!cost && by_place && !gs.best && gs.q.size() >= gs.toks.size()) {   // (the place's best chance, whichever word was drawn)
                    sure = 0.0f;
                    for (const auto& c : gs.q[i]) sure = std::max(sure, c.second);
                }
                if (!cost && p_min_ > 0.0f && sure < p_min_) break;
                if (!cost && adapt && i >= n_few && chance * trust * sure < floor_) break;   // (hopeless, as with a draft block)
                drafts.push_back(gs.toks[i]);
                conf.push_back(sure);
                chance *= trust * sure;
                if (trace_) trace_q_.push_back(sure);
                if (dist_) qs.push_back(gs.q[i]);
                if (stop(gs.toks[i])) break;
            }
            if (ahead) {}
            else if (cost) {                                 // (greedy: the count with the most tokens per ms)
                const int kk = cost_pick(conf, cg_n_ > 0 ? cg_ms_ : 0.0);
                drafts.resize((size_t)kk); conf.resize((size_t)kk);
                if (dist_) qs.resize((size_t)kk);
                if (trace_) trace_q_.resize((size_t)kk);
            } else cut_to_few(drafts, conf, qs, n_many, n_few, n_max, adapt, trust, bar, stop);
        }
    } else if (m_.has_mtp() && !self_used && mtp_rest_ > 0) {
        --mtp_rest_;                                  // (resting: a plain step)
    } else if (((m_.has_mtp() && h_pos_ == P - 1) || self_used) && n_max > 0) {
        if (m_.has_mtp() && !self_used && !mtp_pend_tok_.empty()) mtp_flush(n_threads);   // (its entries from the rest first)
        int32_t tok = x;
        std::vector<float> h = h_last_, hn;
        if (self_used) self_cut(m_, true);                // (first: the mark copies only what the cut model writes)
        const bool marked = self_used && m_.draft_mark();
        if (self_used && !marked) self_cut(m_, false);
        const int lim = self_used && !marked ? 0 : n_max;
        // (adaptive: the first guess past the few is worth making only if the many could still pay. Each guess past the few
        // can bring in at most chance x trust, so with that below the bar the many can't, and the guesses would be cut
        // back to the few below anyway: stop before making them. Until 0.9.10 the next guess was made and then found
        // hopeless, one draft-block step a check for nothing (Qwen4 on an RTX 5090: 0.55 ms of a 10 ms check).
        // TIERLM_DRAFT_EARLY_STOP=0: as before.)
        static const bool early_stop = !(std::getenv("TIERLM_DRAFT_EARLY_STOP") && !std::strcmp(std::getenv("TIERLM_DRAFT_EARLY_STOP"), "0"));
        // (TIERLM_ENGINE=2: the greedy guesses made in one graph on the card, then taken here one by one with the same
        // stops: a stop depends only on the guesses before it, so the same guesses are kept; the rest are dropped)
        std::vector<int32_t> ch_tok;
        std::vector<float> ch_p;
        const bool chained = !self_used && !dist_ && lim > 1 && m_.engine_mtp_chain(tok, h.data(), P, lim, ch_tok, ch_p);
        guessed = lim > 0;
        // The guess rule with an MTP block and sampling (Dec 24; greedy guesses come in one graph and are cut by cost_pick
        // below). Its guesses are made one at a time, so it is asked twice a place, both times before the place's guess is
        // drawn: is another guess worth making (taken to be as sure as the last), and, its chances known, worth checking?
        // Off until it is tested: TIERLM_DRAFT_COST_MTP=1 turns it on (with it off, sampling keeps the adaptive rule, as before).
        // (On by default for Nemotron 3.5 Super, whose experts in RAM make every word of a check dear: 5090-2026-12-26-nemotron-guesses; =0: off.)
        static const int mtp_rule = [] { const char* e = std::getenv("TIERLM_DRAFT_COST_MTP"); return e && *e ? (*e != '0' ? 1 : 0) : -1; }();
        const bool mtp_rule_on = mtp_rule < 0 ? m_.hparams().mamba : mtp_rule == 1;
        mtp_ahead = mtp_rule_on && cost && dist_ && card_on && !self_used;
        const double mk_ms = mg_n_ > 0 ? mg_ms_ : 0.0, fix_ms = mc_n_ > 0 ? mc_ms_ : 0.0;
        double a_e = 1.0, a_chain = 1.0, a_p = 0.0;
        // Sampling without penalties: the set number of guesses drawn on the card in one graph, then (adaptive) the rest in another,
        // so a chain that stops early costs no more than before. The same numbers as one at a time: two of the generator's outputs a guess.
        std::vector<int32_t> dr_tok;
        std::vector<std::vector<std::pair<int32_t, float>>> dr_q;
        int dr_from = 0;
        bool dr_on = dist_ && card_on && !self_used && !mtp_ahead && rng_;
        for (int i = 0; i < lim; ++i) {
            if (mtp_ahead) { if (i > 0 && !cost_more(i, lim, a_e, a_chain, a_p, fix_ms + mk_ms * i, mk_ms, mk_ms)) break; }
            else if (!(cost && chained) && early_stop && adapt && ad_n_ >= 8 && n_max == n_many && n_many > n_few && i == n_few && chance * trust < bar) break;
            // (greedy guesses from the draft block: only its best token and how sure it is come back, see MtpOut)
            const bool pick_only = !self_used && !dist_;
            Model::MtpPick pk;
            const auto dt0 = std::chrono::steady_clock::now();
            if (chained) { pk.tok = ch_tok[(size_t)i]; pk.p = ch_p[(size_t)i]; }
            // (card sampling: the block's distribution is worked out on the card, its row of logits stays there)
            std::vector<std::pair<int32_t, float>> card_q;
            bool q_done = false, drawn = false;
            if (dr_on && i >= dr_from + (int)dr_tok.size()) {
                const int kk = i == 0 && adapt && lim > n_few ? n_few : lim - i;
                CardRules cr;
                dr_on = card_(x, drafts, cr);
                if (dr_on) {
                    Model::CardCheck cc;
                    cc.s = cr.s; cc.rng = card_rng_;
                    std::mt19937 g = *rng_;
                    std::vector<uint32_t> raw((size_t)kk * 2);
                    for (uint32_t& u : raw) u = (uint32_t)g();
                    dr_on = m_.engine_mtp_chain_dist(tok, h.data(), P + i, kk, cc, raw.data(), hn, dr_tok, dr_q);
                    dr_from = i;
                    // (tests) TIERLM_Q4X_DRAWN_CHECK=2: the same guesses one at a time after it, their lists compared
                    static const bool lists = std::getenv("TIERLM_Q4X_DRAWN_CHECK") && std::getenv("TIERLM_Q4X_DRAWN_CHECK")[0] == '2';
                    if (lists && dr_on) {
                        static long n = 0, other = 0; static double worst = 0, sum = 0;
                        std::vector<float> h1 = h, h2;
                        int32_t t = tok;
                        for (int j = 0; j < kk; ++j) {
                            std::vector<std::pair<int32_t, float>> q1;
                            if (!m_.engine_mtp_dist(t, h1.data(), P + i + j, cc, h2, q1)) break;
                            double off = 0;
                            for (const auto& e : q1) off = std::max(off, (double)std::fabs(e.second - prob_of(dr_q[(size_t)j], e.first)));
                            ++n; other += q1.size() != dr_q[(size_t)j].size(); worst = std::max(worst, off); sum += off;
                            t = dr_tok[(size_t)j]; h1.swap(h2);
                            if (n % 32 == 0) std::fprintf(stderr, "drawn guesses' lists: %ld, %ld of another length, chances off by %.6f at most, %.6f on average\n", n, other, worst, sum / n);
                        }
                    }
                }
                if (!dr_on) dr_tok.clear();
            }
            if (dr_on) { card_q = std::move(dr_q[(size_t)(i - dr_from)]); q_done = drawn = true; }
            else if (dist_ && card_on && !self_used) {
                CardRules cr;
                if (card_(x, drafts, cr)) {
                    Model::CardCheck cc;
                    cc.s = cr.s;
                    auto add = [&](int32_t t, size_t c) { if ((int)cc.recent.size() < cr.s.repeat_last_n && !cr.skip[c]) cc.recent.push_back(t); };
                    for (size_t j = drafts.size(); j > 0; --j) add(drafts[j - 1], j);
                    add(x, 0);
                    for (int32_t t : cr.recent) if ((int)cc.recent.size() < cr.s.repeat_last_n) cc.recent.push_back(t);
                    cc.rng = card_rng_;
                    q_done = m_.engine_mtp_dist(tok, h.data(), P + i, cc, hn, card_q);
                }
            }
            std::vector<float> lg = chained || q_done ? std::vector<float>()
                                  : self_used ? m_.eval_ex(&tok, 1, n_threads, 1, false, 1).logits
                                              : m_.mtp_eval(&tok, h.data(), 1, P + i, n_threads, &hn,
                                                            pick_only ? Model::MtpOut::Pick : Model::MtpOut::Logits, &pk);
            if (parts) part_draft += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - dt0).count();
            if (mtp_ahead && mg_seen_++ >= 2) {               // (the first two set the block up on the card)
                const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - dt0).count();
                mg_ms_ = mg_n_ == 0 ? ms : 0.98 * mg_ms_ + 0.02 * std::min(ms, 3.0 * mg_ms_); ++mg_n_;
            }
            int32_t d;
            float sure = 1.0f;                        // the draft block's probability for its best token
            if (pick_only) {
                d = pk.tok;
                sure = pk.p;
                if (!(cost && chained) && p_min_ > 0.0f && sure < p_min_) break;
                if (!(cost && chained) && adapt && i >= n_few && chance * trust * sure < bar * 0.5) break;   // (hopeless: see below)
            } else if (dist_) {                              // sampling: draw the guess from the draft block's probabilities
                std::vector<int32_t> ctx(1, x);
                ctx.insert(ctx.end(), drafts.begin(), drafts.end());
                std::vector<std::pair<int32_t, float>> q = q_done ? std::move(card_q) : dist_(lg.data(), ctx);
                if (q.empty()) break;
                float qmax = 0.0f;
                for (const auto& e : q) qmax = std::max(qmax, e.second);
                if (p_min_ > 0.0f && qmax < p_min_) break;
                sure = qmax;
                if (mtp_ahead) {
                    a_p = cost_keep_p(sure);
                    if (!cost_more(i, lim, a_e, a_chain, a_p, fix_ms + mk_ms * (i + 1), 0.0, mk_ms)) break;
                    a_chain *= a_p; a_e += a_chain;
                } else if (adapt && i >= n_few && chance * trust * sure < floor_) break;   // (hopeless: see below)
                if (drawn) {
                    d = dr_tok[(size_t)(i - dr_from)];
                    // (tests) TIERLM_Q4X_DRAWN_CHECK=1: the host draws it too, from the same list with the same numbers
                    static const bool twice = std::getenv("TIERLM_Q4X_DRAWN_CHECK") != nullptr;
                    if (twice) {
                        static long n = 0, bad = 0;
                        std::mt19937 g = *rng_;
                        ++n; bad += draw_weighted(q, g) != d;
                        if (n % 32 == 0) std::fprintf(stderr, "drawn guesses: %ld, %ld not as the host draws them\n", n, bad);
                    }
                    rng_->discard(2);
                } else d = draw(q);
                qs.push_back(std::move(q));
            } else {
                d = (int32_t)vec_argmax(lg.data(), lg.size());   // (as std::max_element, several times faster)
                if (p_min_ > 0.0f || trace_ || adapt) {   // how sure is the draft block? (softmax probability of d)
                    const float top = lg[d];
                    double sum = 0.0;                 // (tokens e^-20 below the best add nothing that matters)
                    for (float v : lg) if (v > top - 20.0f) sum += std::exp((double)(v - top));
                    sure = (float)(1.0 / sum);
                    if (sure < p_min_) break;
                    if (adapt && i >= n_few && chance * trust * sure < bar * 0.5) break;   // (hopeless: see below)
                }
            }
            if (trace_) trace_q_.push_back(dist_ ? prob_of(qs.back(), d) : sure);
            conf.push_back(sure);
            chance *= trust * sure;
            drafts.push_back(d);
            if (stop(d)) break;
            tok = d;
            if (!chained && (!drawn || i + 1 == dr_from + (int)dr_tok.size())) h.swap(hn);
        }
        if (marked) { m_.draft_rewind(); self_cut(m_, false); }      // back to x's place (the check writes it all again)
        if (cost && chained) {
            const int kk = cost_pick(conf, cg_n_ > 0 ? cg_ms_ : 0.0);
            drafts.resize((size_t)kk); conf.resize((size_t)kk);
            if (dist_) qs.resize((size_t)kk);
            if (trace_) trace_q_.resize((size_t)kk);
        } else if (!mtp_ahead) cut_to_few(drafts, conf, qs, n_many, n_few, n_max, adapt, trust, bar, stop);
    }
    // With the draft block's guesses, lookup only extends them: when lookup's guess starts with all of the draft
    // block's, two independent guessers agree and the longer guess is worth checking; when they differ, the draft block (usually the better
    // guesser) is trusted. Without a draft block, lookup's guesses are the only ones.
    int from_lookup = 0;
    if (!look.empty()) {
        const bool agree = drafts.empty() ? (!m_.has_mtp() && !self_used) || (!self_used && h_pos_ != P - 1) || n_max == 0
                                          : look.size() > drafts.size() && std::equal(drafts.begin(), drafts.end(), look.begin());
        if (agree) { drafts = look; from_lookup = (int)look.size(); }
    }
    // TIERLM_SPEC_OFF=1 (tests): the guesses are made and none is checked, so everything else stays as with guessing
    static const bool spec_off = [] { const char* e = std::getenv("TIERLM_SPEC_OFF"); return e && *e && *e != '0'; }();
    if (spec_off) { drafts.clear(); conf.clear(); qs.clear(); trace_q_.clear(); from_lookup = 0; }
    const int k = (int)drafts.size();
    if (adapt) last_many_ = k >= n_many && n_many > n_few;
    // (lookup's guesses, and any without a draw: certain, as far as the guesser goes)
    if (dist_) while ((int)qs.size() < k) qs.push_back({{drafts[qs.size()], 1.0f}});
    using sclk = std::chrono::steady_clock;
    const auto t1 = sclk::now();
    const EvalStats st0 = m_.stats();                 // (the trace: the check's parts)

    // ---- 2. check all guesses in one pass ----
    std::vector<int32_t> batch(1, x);
    batch.insert(batch.end(), drafts.begin(), drafts.end());
    // (hidden states, and DFlash's taps with them, only when MTP or DFlash read them: a plain step is the engine's)
    const bool want_h = m_.has_mtp() || m_.has_dflash();
    // (TIERLM_ENGINE=2: the check picked and accepted on the card when the caller's settings allow it, set_card_sampling
    // / set_device_accept; only the kept tokens come back. k = 0, no guesses: the reply word's own pick, the same way)
    bool dev = false;
    if (dev_able) {
        CardRules cr;
        cr.s = Sampling();
        cr.s.temperature = 0.0f; cr.s.repeat_penalty = 1.0f;
        dev = card_on ? card_(x, drafts, cr) : dev_accept_ && !dist_;
        if (dev) {
            Model::CardCheck cc;
            cc.s = cr.s; cc.ratio = (bool)dist_; cc.recent = std::move(cr.recent);
            cc.flags.resize((size_t)k + 1);
            for (int i = 0; i <= k; ++i) cc.flags[(size_t)i] = ((size_t)i < cr.skip.size() && cr.skip[(size_t)i] ? 1 : 0) | (i > 0 && stop(drafts[(size_t)i - 1]) ? 2 : 0);
            cc.q = &qs; cc.rng = card_rng_;
            m_.engine_check_arm(std::move(cc));
        }
    }
    // (TIERLM_ENGINE=2, the drafter on the engine, its update due right after this check: the check's taps stay on the
    // card and go into the drafter's context from there, without their trip to the host and back; the same rows)
    const bool dfl_card = m_.has_dflash() && dfl_next_ == P && dfl_rest_ == 0 && dfl_pend_.empty() && m_.engine_dflash_keep_taps();
    gap_tick("choosing guesses, rules");
    Model::EvalOut out = m_.eval_ex(batch.data(), k + 1, n_threads, k + 1, want_h, k > 0 ? k + 1 : 1, routing);

    gap_tick("step done");
    // ---- 3. keep the guesses the model agrees with, plus the model's own next token ----
    // (src/sampler.h's accept step, the one reference a device accept step matches: speculative sampling when the
    // draft's probabilities are known (dist_), else the model's own pick against each guess)
    AcceptOut kept_out;
    std::vector<int32_t> dev_prod;
    int dev_keep = 0;
    if (dev && m_.engine_check_take(dev_prod, dev_keep)) {
        kept_out.produced = std::move(dev_prod);
        kept_out.accepted.assign(drafts.begin(), drafts.begin() + dev_keep);
        ++st_.carded;
    } else kept_out = dist_ ? accept_by_ratio(out.logits.data(), (size_t)V, x, drafts, qs, dist_, *rng_, stop)
                            : accept_by_match(out.logits.data(), (size_t)V, drafts, sample, stop);
    // TIERLM_SPEC_DIST=file (developers; sampling, picked on the host: TIERLM_Q4X_CARD_SAMPLING=0): a line per tested
    // guess: place, which guess, guesses, kept, the guess, then the drafter's token:chance list, |, and the model's
    static std::FILE* const dist_log = [] { const char* e = std::getenv("TIERLM_SPEC_DIST"); return e && *e ? std::fopen(e, "a") : nullptr; }();
    if (dist_log && dist_ && out.logits.size() >= (size_t)(k + 1) * V) {
        const int kept = (int)kept_out.accepted.size();
        for (int i = 0; i < k && i <= kept; ++i) {
            std::vector<int32_t> ctx(1, x);
            ctx.insert(ctx.end(), drafts.begin(), drafts.begin() + i);
            std::fprintf(dist_log, "%d %d %d %d %d", P, i, k, kept, drafts[(size_t)i]);
            for (const auto& e : qs[(size_t)i]) std::fprintf(dist_log, " %d:%.5g", e.first, e.second);
            std::fprintf(dist_log, " |");
            for (const auto& e : dist_(out.logits.data() + (size_t)i * V, ctx)) std::fprintf(dist_log, " %d:%.5g", e.first, e.second);
            std::fprintf(dist_log, "\n");
        }
        std::fflush(dist_log);
    }
    // TIERLM_SPEC_ROWS=file (developers; as TIERLM_SPEC_DIST): a line per word that came out, replacements and plain steps too: its place, guesses in the
    // check, its row, the word before it, the word, then the model's token:chance list it should follow (rebuild/referee/rows.py)
    static std::FILE* const row_log = [] { const char* e = std::getenv("TIERLM_SPEC_ROWS"); return e && *e ? std::fopen(e, "a") : nullptr; }();
    if (row_log && dist_ && out.logits.size() >= (size_t)(k + 1) * V) {
        for (int i = 0; i < (int)kept_out.produced.size() && i <= k; ++i) {
            std::vector<int32_t> ctx(1, x);
            ctx.insert(ctx.end(), drafts.begin(), drafts.begin() + i);
            std::fprintf(row_log, "%d %d %d %d %d", P + i, k, i, ctx.back(), kept_out.produced[(size_t)i]);
            for (const auto& e : dist_(out.logits.data() + (size_t)i * V, ctx)) std::fprintf(row_log, " %d:%.6g", e.first, e.second);
            std::fprintf(row_log, "\n");
        }
        std::fflush(row_log);
    }
    const std::vector<int32_t>& produced = kept_out.produced;
    const std::vector<int32_t>& accepted = kept_out.accepted;
    const int m = (int)accepted.size();
    m_.accept(1 + m);                                 // x and the m accepted guesses stay; the rest are undone
    if (routing && !routing->empty()) routing->resize(routing->size() / (size_t)(k + 1) * (size_t)(1 + m));

    gap_tick("accept");
    const auto t2 = sclk::now();
    const EvalStats st1 = m_.stats();
    if (parts) {
        static double a_look = 0, a_draft = 0, a_guess = 0, a_check = 0, a_sample = 0, a_hist = 0; static int a_n = 0;
        static size_t a_ctx = 0;
        a_look += part_look; a_draft += part_draft; a_guess += std::chrono::duration<double, std::milli>(t1 - t0).count();
        a_check += std::chrono::duration<double, std::milli>(t2 - t1).count(); a_ctx += hist_.size(); a_n++;
        (void)a_sample; (void)a_hist;
        if (a_n == 64) {
            std::fprintf(stderr, "spec parts, 64 checks: guessing %.2f ms = draft block %.2f + prompt lookup %.3f (over %zu tokens) + the rest %.2f; checking %.2f\n",
                         a_guess / 64, a_draft / 64, a_look / 64, a_ctx / 64, (a_guess - a_draft - a_look) / 64, a_check / 64);
            a_look = a_draft = a_guess = a_check = 0; a_n = 0; a_ctx = 0;
        }
    }
    // ---- 4. bring the draft block up to date with what was kept ----
    if (m_.has_dflash()) {
        const int TW = m_.dflash_tap_width();
        const bool on_card = dfl_card && dfl_next_ == P && out.taps.empty() && m_.engine_dflash_take(m + 1, P);
        if (dfl_card && !on_card) m_.engine_dflash_take(0, P);   // (not taken: the flag goes)
        if (on_card) dfl_next_ = P + m + 1;
        else if (dfl_next_ == P && out.taps.size() >= (size_t)(m + 1) * TW) {
            if (dfl_pend_.empty()) dfl_pend_pos_ = P;
            dfl_pend_.insert(dfl_pend_.end(), out.taps.begin(), out.taps.begin() + (size_t)(m + 1) * TW);
            const size_t cap = (size_t)m_.dflash_config()->window * TW;      // (only the last window can be seen)
            if (dfl_pend_.size() > cap) {
                const size_t drop = dfl_pend_.size() - cap;
                dfl_pend_.erase(dfl_pend_.begin(), dfl_pend_.begin() + drop);
                dfl_pend_pos_ += (int)(drop / TW);
            }
            if (dfl_rest_ == 0) dfl_flush(n_threads);   // (guessing next: as before, the update now)
            dfl_next_ = P + m + 1;
        } else { dfl_next_ = -1; dfl_pend_.clear(); }   // (out of step: no guesses until the next prompt)
    }
    gap_tick("drafter context");
    bool mtp_now = true;
    if (m_.has_mtp()) {
        std::vector<float> hrows((size_t)(m + 1) * E);
        if (h_pos_ == P - 1) std::copy(h_last_.begin(), h_last_.end(), hrows.begin());
        std::copy(out.hidden.begin(), out.hidden.begin() + (size_t)m * E, hrows.begin() + E);
        if (mtp_rest_ > 0 && (mtp_pend_tok_.empty() ? mtp_valid_ == P : mtp_pend_pos_ + (int)mtp_pend_tok_.size() == P)) {
            // resting: the entries wait (see mtp_rest_)
            if (mtp_pend_tok_.empty()) mtp_pend_pos_ = P;
            mtp_pend_tok_.insert(mtp_pend_tok_.end(), batch.begin(), batch.begin() + (m + 1));
            mtp_pend_h_.insert(mtp_pend_h_.end(), hrows.begin(), hrows.end());
            mtp_now = false;
        } else {
            if (!mtp_pend_tok_.empty()) mtp_flush(n_threads);
            m_.mtp_eval(batch.data(), hrows.data(), m + 1, P, n_threads, nullptr, Model::MtpOut::Nothing);
        }
    }
    if (out.hidden.size() >= (size_t)(m + 1) * E) h_last_.assign(out.hidden.begin() + (size_t)m * E, out.hidden.begin() + (size_t)(m + 1) * E);
    h_pos_ = P + m;
    if (mtp_now) mtp_valid_ = P + m + 1;
    const auto t3 = sclk::now();
    st_.guess_s += std::chrono::duration<double>(t1 - t0).count();
    st_.check_s += std::chrono::duration<double>(t2 - t1).count();
    st_.catch_s += std::chrono::duration<double>(t3 - t2).count();
    st_.steps++; st_.drafted += k; st_.accepted += m;
    if (cost) {                                       // (set_cost_mode) what this check tells: its width's time, the guessing's time, the keeps
        const double cms = std::chrono::duration<double, std::milli>(t2 - t1).count(), gms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        const int w = std::min(16, k + 1);
        const double keep = 0.95, keepl = 0.99;
        // A width's first two checks also set it up on the card (its graph is captured: several ms), so they aren't timed. Until
        // Dec 22 the first one was, and with 0.95 of the weight it stayed: 5 wide 11.4 ms, 6 10.3, 8 13.9, against 7.9 for 7, and
        // those widths were hardly ever picked again. Then a plain average at first, and a hiccup counts as 1.5 times the usual.
        static const bool raw = std::getenv("TIERLM_DRAFT_COST_RAW") != nullptr;   // (as before)
        if (raw || cw_seen_[w]++ >= 2) {
            const double c = raw || cw_n_[w] < 3.0 ? cms : std::min(cms, 1.5 * cw_ms_[w]), a = raw ? 1.0 - keep : std::max(1.0 - keep, 1.0 / (cw_n_[w] + 1.0));
            cw_ms_[w] = cw_n_[w] < 1.0 ? c : (1.0 - a) * cw_ms_[w] + a * c; cw_n_[w] += 1.0;
            cs_n_ = cs_n_ * keepl + 1; cs_w_ = cs_w_ * keepl + w; cs_t_ = cs_t_ * keepl + c; cs_ww_ = cs_ww_ * keepl + (double)w * w; cs_wt_ = cs_wt_ * keepl + w * c;
        }
        if (mtp_ahead) { const double ct = std::chrono::duration<double, std::milli>(t3 - t2).count();   // (the block brought up to date: part of every check)
            mc_ms_ = mc_n_ == 0 ? ct : keep * mc_ms_ + (1.0 - keep) * std::min(ct, 3.0 * mc_ms_); ++mc_n_; }
        if (guessed) { cg_ms_ = cg_n_ == 0 ? gms : keep * cg_ms_ + (1.0 - keep) * gms; ++cg_n_; }
        if (from_lookup == 0)
            for (int i = 0; i < (int)conf.size() && i < k && i <= m; ++i) {
                const int b = std::min(19, std::max(0, (int)(conf[(size_t)i] * 20.0f)));
                cal_test_[b] = cal_test_[b] * 0.999 + 1.0; cal_kept_[b] = cal_kept_[b] * 0.999 + (i < m ? 1.0 : 0.0);
            }
        ++cost_hist_[w]; ++cost_checks_;
        static const bool log = std::getenv("TIERLM_DRAFT_COST_LOG") != nullptr;   // (developers) every 256 checks
        if (log && cost_checks_ % 256 == 0) {
            std::fprintf(stderr, "draft cost: guessing %.3f ms (one MTP guess %.3f, its catching up %.3f); check ms by width:", cg_ms_, mg_ms_, mc_ms_);
            for (int i = 1; i <= 16; ++i) if (cw_n_[i] > 0) std::fprintf(stderr, " %d:%.2f", i, cw_ms_[i]);
            std::fprintf(stderr, "; widths picked:");
            for (int i = 1; i <= 16; ++i) if (cost_hist_[i]) std::fprintf(stderr, " %d:%ld", i, cost_hist_[i]);
            std::fprintf(stderr, "\n");
            for (long& h : cost_hist_) h = 0;
        }
    }
    if (adapt_) {                                     // what this check tells (recent checks count most)
        const double ms = std::chrono::duration<double, std::milli>(t3 - t0).count(), check_ms = std::chrono::duration<double, std::milli>(t2 - t1).count();
        const double keep = 0.97, keepw = 0.99;
        ad_tok_ = ad_tok_ * keep + (m + 1); ad_ms_ = ad_ms_ * keep + ms;
        const double w = k + 1;
        ad_n_ = ad_n_ * keepw + 1; ad_w_ = ad_w_ * keepw + w; ad_t_ = ad_t_ * keepw + check_ms; ad_ww_ = ad_ww_ * keepw + w * w; ad_wt_ = ad_wt_ * keepw + w * check_ms;
        if (k > 0 && !m_.has_dflash()) {             // (a DFlash step makes them all at once: a guess more costs only its place in the check)
            const double each = (std::chrono::duration<double, std::milli>(t1 - t0).count() + std::chrono::duration<double, std::milli>(t3 - t2).count()) / k;
            ad_guess_ms_ = 0.9 * ad_guess_ms_ + 0.1 * each;
        }
        if (from_lookup == 0) {                       // the draft block's guesses that were tested: the kept ones, and the first that wasn't
            ad_pred_ *= 0.995; ad_kept_ *= 0.995;
            for (int i = 0; i < (int)conf.size() && i < k && i <= m; ++i) { ad_pred_ += conf[i]; ad_kept_ += i < m ? 1.0 : 0.0; }
        }
    }
    if (trace_) {                                     // TIERLM_SPEC_TRACE: place, guesses, kept, from lookup, ms guessing / checking / catching up, the check's parts, then how sure each guess was
        std::fprintf(trace_, "%d %d %d %d %.2f %.2f %.2f %.2f %.2f %.2f %.2f %.2f", P, k, m, from_lookup,
                     std::chrono::duration<double, std::milli>(t1 - t0).count(), std::chrono::duration<double, std::milli>(t2 - t1).count(),
                     std::chrono::duration<double, std::milli>(t3 - t2).count(), st1.build_ms - st0.build_ms, st1.alloc_ms - st0.alloc_ms,
                     st1.input_ms - st0.input_ms, st1.compute_ms - st0.compute_ms, st1.output_ms - st0.output_ms);
        for (size_t i = 0; i < trace_q_.size() && (int)i < k; ++i) std::fprintf(trace_, " %.4f", trace_q_[i]);
        std::fprintf(trace_, "\n");
        std::fflush(trace_);
    }
    if (from_lookup > 0) {
        st_.looked += k; st_.look_ok += m;
        // A match that led nowhere costs a wider check for nothing: guess just one token after a miss (cheap to
        // check), the number that were right plus one after a partial hit, and twice as many after a full one.
        look_len_ = m == k ? std::min(lookup_max_, std::max(1, k) * 2) : std::max(1, m + 1);
    }
    // ---- 5. is lookup paying for itself? ----
    const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (k == 0) t_plain_ = t_plain_ > 0 ? 0.9 * t_plain_ + 0.1 * dt : dt;
    else if (from_lookup > 0) {
        look_s_ += dt; look_tok_ += m + 1; look_n_++;
        // A round of 4 checks: their tokens/s against plain steps'. Where a check with guesses costs several plain
        // steps (Inkling 2 Mini on an RTX 5090: 65 ms against 13, its step being thousands of small GPU steps that
        // only a plain step replays in one go), a round losing by 3 times or more is called after 2 checks, and a
        // lost round's pause is as many times longer as it lost by (up to 8): over a 500-token program that was 24
        // lost checks, now about 6.
        const double lost_by = t_plain_ > 0 && look_tok_ > 0 ? (look_s_ / look_tok_) / t_plain_ : 0.0;   // (1: the same speed)
        if (t_plain_ > 0 && (look_n_ >= 4 || (look_n_ >= 2 && lost_by >= 3.0))) {
            if (lost_by > 1.0) {
                pause_ = pause_len_ * std::clamp((int)lost_by, 1, 8);
                pause_len_ = std::min(pause_len_ * 2, 1024);
            } else pause_len_ = 16;
            look_s_ = 0; look_tok_ = look_n_ = 0;
        }
    }
    // A DFlash drafter, adaptive: a round of 8 checks with its guesses, against plain steps. Slower: it rests (plain
    // steps, its context still kept up to date) for 32 steps, twice as long after each further lost round (up to 512);
    // the first round, plain steps not yet timed, it rests 8 steps to time them. On an RTX 5090 with Qwen4 it lost
    // to plain steps on an essay (186.5 to 190.7 tok/s against 216), and won on code (282 to 352). (Rounds of 16, and
    // rests that stayed long into the next reply: 188.4 and 199.4 on the essay, code after it down to 244.5.)
    if (adapt && m_.has_dflash()) {
        // TIERLM_DFL_ROUND: checks a round, once plain steps are timed (32 worked out better from recorded guesses, but wasn't shown to be in 15 replies: 5080-2026-12-28-replies)
        static const int round = [] { const char* v = std::getenv("TIERLM_DFL_ROUND"); return v && std::atoi(v) > 0 ? std::atoi(v) : 8; }();
        const bool none_kept = k == 0 && guessed && round != 8;   // (its guesses were made, then all left out: not a plain step)
        if (k == 0 && !none_kept && dfl_resting_) dfl_plain_s_ = dfl_plain_s_ > 0 ? 0.8 * dfl_plain_s_ + 0.2 * dt : dt;
        if (k == 0 && !none_kept) dfl_resting_ = true;              // (from the second plain step on)
        if ((k > 0 || none_kept) && from_lookup == 0) {
            dfl_resting_ = false;
            dfl_round_s_ += dt; dfl_round_tok_ += m + 1;
            if (++dfl_round_n_ >= (dfl_plain_s_ <= 0 ? 8 : round)) {
                const double per = dfl_round_s_ / dfl_round_tok_;
                if (dfl_plain_s_ <= 0) dfl_rest_ = 8;
                else if (per > dfl_plain_s_) {
                    dfl_rest_ = dfl_rest_len_;
                    dfl_rest_len_ = std::min(dfl_rest_len_ * 2, 512);
                } else dfl_rest_len_ = 32;
                if (std::getenv("TIERLM_PROFILE")) std::fprintf(stderr, "profile: DFlash round: %.2f ms a token with its guesses, %.2f plain: %s\n", per * 1e3, dfl_plain_s_ * 1e3,
                                            dfl_rest_ > 0 ? (dfl_plain_s_ > 0 ? "rests" : "rests to time plain steps") : "keeps guessing");
                dfl_round_n_ = 0; dfl_round_s_ = dfl_round_tok_ = 0;
            }
        }
    }
    // (0.9.13) The MTP draft block, adaptive: the same rounds and rests (see mtp_rest_). NemoChonk on an RTX 5090, half
    // its experts' work on the CPU: guessing gained nothing (48.3 tok/s with 2 guesses, 48.7 without), and lost with 3
    // (41.6), since each guessed token is that much more work for the CPU's experts. Idea from a tierlm user with an
    // RTX 4060. TIERLM_MTP_REST=0: never rests (as before).
    static const bool mtp_rest_on = !(std::getenv("TIERLM_MTP_REST") && !std::strcmp(std::getenv("TIERLM_MTP_REST"), "0"));
    if (adapt && mtp_rest_on && m_.has_mtp() && !m_.has_dflash() && !draft_src_) {
        // (a check whose guesses the rule all left out paid for making them: it counts as a check with guesses, not a plain step)
        const bool none_kept = k == 0 && mtp_ahead;
        if (k == 0 && !none_kept && mtp_resting_) mtp_plain_s_ = mtp_plain_s_ > 0 ? 0.8 * mtp_plain_s_ + 0.2 * dt : dt;
        if (k == 0 && !none_kept) mtp_resting_ = true;
        if ((k > 0 || none_kept) && from_lookup == 0) {
            mtp_resting_ = false;
            mtp_round_s_ += dt; mtp_round_tok_ += m + 1;
            if (++mtp_round_n_ >= 8) {
                const double per = mtp_round_s_ / mtp_round_tok_;
                if (mtp_plain_s_ <= 0) mtp_rest_ = 8;
                else if (per > mtp_plain_s_) {
                    mtp_rest_ = mtp_rest_len_;
                    mtp_rest_len_ = std::min(mtp_rest_len_ * 2, 512);
                } else mtp_rest_len_ = 32;
                if (std::getenv("TIERLM_PROFILE")) std::fprintf(stderr, "profile: MTP round: %.2f ms a token with its guesses, %.2f plain: %s\n", per * 1e3, mtp_plain_s_ * 1e3,
                                            mtp_rest_ > 0 ? (mtp_plain_s_ > 0 ? "rests" : "rests to time plain steps") : "keeps guessing");
                mtp_round_n_ = 0; mtp_round_s_ = mtp_round_tok_ = 0;
            }
        }
    }
    if (!hist_.empty() || P == 0) { hist_.push_back(x); hist_.insert(hist_.end(), accepted.begin(), accepted.end()); }
    // The next guess starts now: the card makes it while the caller hands these words out and looks for the next lookup match
    if (m_.has_dflash() && !draft_src_ && n_draft_ > 0 && dfl_rest_ == 0 && dfl_next_ == P + m + 1 && dfl_pend_.empty() && !produced.empty() && (int)produced.size() == m + 1 &&
        m_.max_ctx() - (P + m + 1) - 1 > 0 && std::none_of(produced.begin(), produced.end(), stop))
        gap_tick("counting"),
        m_.engine_dflash_ahead(produced.back(), P + m + 1, dist_ != nullptr, rng_);
    return produced;
}

// The draft block's entries for the positions written while it rested, in one go
void Speculator::mtp_flush(int n_threads) {
    if (mtp_pend_tok_.empty()) return;
    const int n = (int)mtp_pend_tok_.size();
    if (mtp_valid_ == mtp_pend_pos_)
        m_.mtp_eval(mtp_pend_tok_.data(), mtp_pend_h_.data(), n, mtp_pend_pos_, n_threads, nullptr, Model::MtpOut::Nothing);
    if (mtp_valid_ == mtp_pend_pos_) mtp_valid_ = mtp_pend_pos_ + n;
    mtp_pend_drop();
}

}
