// The DFlash 2 drafter's runtime (see dflash.h): what the server and the guesser ask of it; the drafter itself runs on the engine.
#include "tmem.h"
#include "bf16_q8.h"
#include "card_mem.h"
#include "model.h"
#include "backends.h"
#include "prompt_times.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

namespace tierlm {

const DflashConfig* Model::dflash_config() const { return dfl_ ? &dfl_->cf : nullptr; }
const std::string& Model::dflash_path() const { static const std::string none; return dfl_ ? dfl_->dir : none; }
int Model::dflash_tap_width() const { return dfl_ ? (int)dfl_->cf.taps.size() * hp_.n_embd : 0; }

void Model::dflash_forget(int from) {
    if (!dfl_) return;
    prompt_times::Scope pt(prompt_times::DRAFTER);
    engine_dflash_forget(from);                  // (TIERLM_ENGINE=2: the engine's ring too)
}

void Model::dflash_context(const float* taps, int n_tok, int pos0, int n_threads) {
    (void)n_threads;
    if (!dfl_ || n_tok <= 0) return;
    prompt_times::Scope pt(prompt_times::DRAFTER);
    if (!engine_dflash_context(taps, n_tok, pos0)) throw std::runtime_error("DFlash: the engine can't run this drafter");
}

// TIERLM_Q4X_GUESS_LOG (tests): each DFlash guess, where it ran, its tokens and how sure each was, to compare runs
static void dflash_log(const char* where, int pos, const Model::DflashGuess& g) {
    static const bool on = std::getenv("TIERLM_Q4X_GUESS_LOG") != nullptr;
    if (!on) return;
    std::fprintf(stderr, "dflash guesses (%s) at %d:", where, pos);
    for (size_t i = 0; i < g.toks.size(); ++i) std::fprintf(stderr, " %d/%.9g", g.toks[i], i < g.sure.size() ? g.sure[i] : 0.0f);
    std::fprintf(stderr, "\n");
}

Model::DflashGuess Model::dflash_guess(int32_t anchor, int pos, int n_threads, bool sample, std::mt19937* rng) {
    (void)n_threads;
    DflashGuess out;
    if (!dfl_) return out;
    if (!engine_dflash_guess(anchor, pos, sample, rng, out)) throw std::runtime_error("DFlash: the engine can't run this drafter");
    dflash_log("engine", pos, out);
    return out;
}

}
