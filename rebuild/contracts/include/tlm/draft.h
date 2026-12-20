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
// Owner: compartment 6.
#pragma once
#include <cstdint>
#include <vector>

#include "backend.h"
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
    virtual Status guess(int seq, int32_t anchor, int64_t pos, int max_n, bool sample, uint64_t seed, DraftOut& out) = 0;
    // Positions from `from` on are no longer the conversation's.
    virtual void forget(int seq, int64_t from) = 0;
};

} // namespace tlm
