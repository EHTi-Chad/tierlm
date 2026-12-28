// tierlm engine contracts: the drafting hook (guessing ahead, checked by the model in one window).
//
// Four kinds of drafter, one interface:
//   - a family's MTP block (Family::drafter(): its weights are in the model file, its cache in the context pool)
//   - a separate drafter model reading the target's taps (DFlash 2: StepIo::taps)
//   - prompt lookup (host only: matches earlier tokens)
//   - self-drafting (the model itself with StepArgs::hot_only or loop_passes): no Drafter object, the speculator
//     runs the family's own decode window in that mode
// The speculator (app-facing layer, today's speculate.cpp) owns the policy: how many to guess, when to stop, sampling.
//
// Two ways to hand guesses over:
//   - host: guess() returns ids; the core writes them into StepIo::tokens. Fine for prompt lookup (host-only anyway).
//   - device: guess_into() enqueues the drafter's kernels, which write the guesses straight into StepIo::tokens[1..]
//     and StepArgs::n_guess, reading the anchor from StepIo::tokens[0] (put there by the previous accept step). The
//     loop on the card is then draft -> window -> accept (Sampler::keep_on_device) -> Family::accept_on_device, and only
//     the KeepReport (core.h) comes back. This is what the decode budget assumes (rebuild/kernels/QWEN4_DECODE_BUDGET.md:
//     about 0.10 ms a check for the accept step, 16 bytes back). The MTP block and DFlash 2 are expected to do this.
//
// Owner: compartment 6.
#pragma once
#include <cstdint>
#include <vector>

#include "backend.h"
#include "core.h"
#include "sampler.h"
#include "status.h"

namespace tlm {

struct DraftOut {
    std::vector<int32_t> ids;               // the guesses, in order
    std::vector<float> sure;                // the drafter's probability of each (for the adaptive guess count)
    // with sampling: each guess's candidates and their probabilities q (speculative sampling keeps d with min(1, p/q))
    std::vector<std::vector<std::pair<int32_t, float>>> q;
};

class Drafter {
public:
    virtual ~Drafter() = default;
    virtual int max_guess() const = 0;
    // The target model wrote taps for rows [pos0, pos0 + n) of conversation seq (StepIo::taps, device): take them in.
    // Called after every target step whose taps were asked for; drafters without taps ignore it.
    virtual Status observe(int seq, int64_t pos0, int n, StreamH s) { (void)seq; (void)pos0; (void)n; (void)s; return Status::good(); }
    // Guess up to max_n tokens after `anchor`, the token chosen at position pos (not yet in the target's cache).
    // rng: null = best guesses; else guesses drawn from the drafter's probabilities on the engine's one generator
    // (sampler.h Mt19937State, advanced in place), as the speculator draws them today.
    virtual Status guess(int seq, int32_t anchor, int64_t pos, int max_n, Mt19937State* rng, DraftOut& out) = 0;
    // Device drafting: up to max_n guesses after StepIo::tokens[0] at position StepArgs::pos0, written into
    // StepIo::tokens[1 .. n], StepIo::draft_p (and draft_q when the check samples, drawing on the sampler's device generator), n into
    // StepArgs::n_guess. Enqueued on s, reads every per-step number from device memory: capturable per max_n.
    virtual bool on_device() const { return false; }
    virtual Status guess_into(const StepIo& io, int max_n, StreamH s) {
        (void)io; (void)max_n; (void)s;
        return Status::no(Code::NotSupported, "host drafter");
    }
    // After a check: kept guesses are n_keep (device: read from StepIo::keep by the drafter's own kernels; host: after
    // the report). Positions from `from` on are no longer the conversation's.
    virtual void forget(int seq, int64_t from) = 0;
};

// A smaller vocabulary for drafting (Architecture 2: derived from the tokenizer at load, never saved as a side file,
// rule 1). The drafter scores only these tokens; to_full maps a draft id back to the model's id. Built by the core at
// load when a drafter asks for it; null when the drafter uses the whole vocabulary.
struct DraftVocab {
    int n = 0;                              // tokens in the draft vocabulary
    const int32_t* to_full = nullptr;       // device [n]
    const int32_t* from_full = nullptr;     // device [n_vocab]: draft id, or -1 (not in it)
};

} // namespace tlm
