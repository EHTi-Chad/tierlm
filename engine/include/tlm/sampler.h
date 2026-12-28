// tierlm engine contracts: choosing the next token on the card, so only the choice (and, for speculative sampling, the
// kept candidates) comes back instead of a whole row of logits (1 MB a row at a 248K vocabulary).
//
// The reference is the host sampler in src/sampler.h / src/sampler.cpp (tierlm::Sampling, sample, distribution,
// accept_by_match, accept_by_ratio). That header states the exact arithmetic; this one does not repeat it. A device
// sampler must give the same token as the host one for the same row, settings and generator state, token for token
// (the referee checks it with temperature 0 and with a fixed seed). Anything it can't do exactly it refuses
// (Code::NotSupported) and the host sampler runs instead (rule 6).
//
// The rules, in the order the host applies them (src/sampler.h steps 1-7):
//   0. banned tokens (PickInput::banned) count as -inf. Today the server writes -inf into a copy of the row for end
//      tokens a reply must not end on yet; the device does the same without the copy. The thinking-budget "force the
//      closing token" row is a host-only case: such a row is picked on the host.
//   1. penalties on the recent tokens (repeat, presence, frequency; each distinct token once, with its count)
//   2. candidate set: keep = 1 when temperature <= 0, else min(top_k > 0 ? top_k : 1024, vocab). top_k 0 (or less)
//      means 1024, not "off". Order: higher logit first; equal logits: lower token id first.
//   3. temperature <= 0: the first candidate, probability 1, no random number used
//   4. weights w_i = expf((l_i - l_0) / temperature), not normalised
//   5. min-p, from the end of the list (before top-p)
//   6. top-p over the weights left (double running sum)
//   7. the draw: one uniform double in [0, cum) from the generator, subtracted in order
//
// Owner: compartment 1 (contract), kernels in 3, used by the app-facing layer and the speculator (6).
#pragma once
#include <cstdint>

#include "backend.h"
#include "core.h"
#include "status.h"

namespace tlm {

// The settings, field for field the host's tierlm::Sampling (same names, same defaults, same meaning).
struct PickRules {
    float temperature = 0.7f;               // <= 0: the most likely token (after penalties)
    float top_p = 0.9f;                     // 1: every candidate
    float min_p = 0.05f;                    // 0: off
    float repeat_penalty = 1.1f;            // 1 (or <= 0): off
    float presence_penalty = 0.0f, frequency_penalty = 0.0f;
    int top_k = 40;                         // <= 0: 1024 candidates
    int repeat_last_n = 64;                 // recent tokens the penalties read
};

// The candidate set's most entries. The host keeps min(top_k or 1024, vocab); a request with top_k > kMaxKeep is
// refused (NotSupported) and picked on the host. kMaxKeep is in core.h (DraftCand uses it too).
static_assert(kMaxKeep == 1024, "the host's top_k 0 rule keeps 1024 candidates");

// Per-call device inputs besides the logits.
struct PickInput {
    // Recent tokens for the penalties, as the server builds them: newest first, end and control tokens left out,
    // at most repeat_last_n. Device [rows][recent_stride]; recent_stride 0: the same list for every row.
    const int32_t* recent = nullptr;
    int n_recent = 0;
    int recent_stride = 0;
    const int32_t* banned = nullptr;        // device [n_banned]: tokens treated as -inf (rule 0)
    int n_banned = 0;
    // For the accept step only. end: tokens that end a reply (the server's is_end; a kept guess that is one ends the
    // check). skip: tokens never put into the recent list (end and control tokens), when the step adds the anchor
    // and kept guesses in front of `recent` for the next row's penalties, as the server's recent_with() does.
    const int32_t* end = nullptr;
    int n_end = 0;
    const int32_t* skip = nullptr;
    int n_skip = 0;
};

struct Picked {
    int32_t token = -1;
    float p = 0.0f;                         // (float)(w_i / cum) over the top-p set, as distribution(); greedy: 1
};

struct Kept {                               // distribution()'s list for one row: the top-p set, best first
    int n = 0;
    int32_t id[kMaxKeep];
    float p[kMaxKeep];
};

// The generator. The host has one std::mt19937 per engine, seeded with (uint32_t)seed at load and at each reply that
// sets a seed (std::random_device otherwise), and its draws run on across tokens and checks. The device keeps the
// same generator state in its own device memory (a fixed address, so captured graphs read it), advanced by exactly
// the 32-bit outputs the host would take: with libstdc++ two per double draw (rule 7, draw_weighted), one per float
// draw (accept_by_ratio's u). Moving between host and device sampling mid-reply copies the state across.
struct Mt19937State {
    uint32_t word[624];                     // std::mt19937's state words, in the order operator<< writes them
    uint32_t next = 624;                    // index of the next word to temper (624: regenerate first)
};

// How a uniform double is made from the generator's outputs. std::uniform_real_distribution is library-defined:
// libstdc++ (GCC, Linux) and MSVC's library give different numbers for the same seed (src/sampler.h step 7).
enum class DrawFormula : uint8_t {
    Platform,       // the default: what the host build's own library does (libstdc++ on Linux, MSVC on Windows), so the
                    // device matches the shipped host sampler on that platform
    Libstdcxx,      // libstdc++'s formula on every platform: a new setting (Windows replies would change), off by default
};

class Sampler {
public:
    virtual ~Sampler() = default;

    virtual Status set_formula(DrawFormula f) { return f == DrawFormula::Platform ? Status::good() : Status::no(Code::NotSupported, "formula"); }
    // (uint32_t)seed into the device generator, as std::mt19937(seed): at load and at each reply with a seed.
    virtual Status seed(StreamH s, uint32_t seed) = 0;
    // Copy the generator state between the host's std::mt19937 and the device (after the stream syncs, for _to_host).
    virtual Status rng_from_host(StreamH s, const Mt19937State& st) = 0;
    virtual Status rng_to_host(StreamH s, Mt19937State& st) = 0;

    // rows of device logits [vocab_stride, rows] (StepIo::logits), each picked as the host's sample() would, in row
    // order on the one generator. out: host [rows]. kept: host [rows] or null (distribution() per row). Enqueued on
    // s; out and kept are valid after the backend syncs s (one small copy).
    virtual Status pick(StreamH s, const float* logits, int rows, int vocab, int vocab_stride, const PickRules& r,
                        const PickInput& in, Picked* out, Kept* kept) = 0;

    // The accept step of a check, on the card: src/sampler.h's accept_by_match / accept_by_ratio, exactly.
    // Rows 0 .. n_guess of StepIo::logits; the guesses are StepIo::tokens[1 .. n_guess], the anchor x is tokens[0].
    //  - accept_by_match when temperature <= 0 or StepIo::draft_q is null: row i's pick (rules 0-7, with x and the
    //    guesses kept so far in front of the recent list) is produced; it keeps going while it equals guess i and is
    //    not an end token.
    //  - accept_by_ratio otherwise: p = distribution(row i, recent with x and the kept guesses), q = draft_q[i]
    //    (a token not listed has q 0). One uniform float is drawn only when q(d_i) > 0 (the host's && short-circuit);
    //    d_i kept when u * q(d_i) < p(d_i). On a miss: draw from max(0, p - q) over p's tokens in p's order (p if
    //    empty); after the last guess: draw from p. Draws as draw_weighted (one double).
    // Writes StepIo::keep (n_keep, n_out, stop, serial, the produced tokens), StepIo::tokens[0] = the last produced
    // token (the next anchor) and StepArgs::pos0 += n_keep + 1 (x and the kept guesses are now in the cache). Reads
    // n_guess from StepArgs: capturable per width. The host reads only keep_host after the stream's event.
    virtual Status keep_on_device(StreamH s, const StepIo& io, int width, const PickRules& r, const PickInput& in) {
        (void)s; (void)io; (void)width; (void)r; (void)in;
        return Status::no(Code::NotSupported, "host accept");
    }
};

} // namespace tlm
