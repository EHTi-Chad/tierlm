// tierlm engine contracts: choosing the next token on the card, so only the choice (and, for speculative sampling, a
// few candidates) comes back instead of a whole row of logits (1 MB a row at a 248K vocabulary; today the token engine
// copies every row to the host and tools/server.cpp samples there).
//
// Same rules as today's server sampler (tools/server.cpp ~396-500): penalties on recent tokens, then temperature
// <= 0 greedy, else top-k, top-p, min-p, then a draw. The GPU version must give the same token as the host version for
// the same logits and seed (the referee checks it with temperature 0, and with a fixed seed for the draw).
//
// Owner: compartment 1 (contract), kernels in 3, used by the app-facing layer and the speculator (6).
#pragma once
#include <cstdint>

#include "backend.h"
#include "core.h"
#include "status.h"

namespace tlm {

struct SamplerParams {
    float temperature = 0.7f;               // <= 0: the most likely token
    int top_k = 40;                         // <= 0: off
    float top_p = 0.9f;                     // 1: off
    float min_p = 0.05f;                    // 0: off
    float repeat_penalty = 1.1f;            // 1: off
    float presence_penalty = 0.0f, frequency_penalty = 0.0f;
    int penalty_last_n = 64;                // recent tokens the penalties look at
    uint64_t seed = 0;
    const float* logit_bias = nullptr;      // device [vocab] or null
};

struct Draw {
    int32_t token = -1;
    float p = 0.0f;                         // its probability after the filters (speculative sampling needs it)
};

constexpr int kMaxCandidates = 64;
struct Candidates {                         // what the filters kept, best first: speculative sampling's p(.)
    int n = 0;
    int32_t id[kMaxCandidates];
    float p[kMaxCandidates];
};

class Sampler {
public:
    virtual ~Sampler() = default;
    // rows of device logits [vocab_stride, rows] (StepIo::logits). history: device [rows][history_len] recent tokens
    // per row (for the penalties; may be null when they are off). out: host [rows]. cand: host [rows] or null.
    // Enqueued on s; out and cand are valid after the backend syncs s (one small copy).
    virtual Status draw(StreamH s, const float* logits, int rows, int vocab, int vocab_stride, const SamplerParams& p,
                        const int32_t* history, int history_len, Draw* out, Candidates* cand) = 0;

    // The accept step of a check, on the card: for rows 0 .. n_guess of StepIo::logits pick the model's token (greedy,
    // or the seeded draw; with sampling, speculative acceptance against StepIo::draft_q), compare with the guesses in
    // StepIo::tokens[1 ..], count the kept ones, and write: StepIo::keep (the KeepReport: n_keep, the emitted tokens),
    // StepIo::tokens[0] = the last emitted token (the next anchor) and StepArgs::pos0 += n_out. Reads n_guess and seed
    // from StepArgs: capturable per width. The host reads only keep_host after the stream's event.
    virtual Status keep_on_device(StreamH s, const StepIo& io, int width, const SamplerParams& p, const int32_t* history,
                                  int history_len) {
        (void)s; (void)io; (void)width; (void)p; (void)history; (void)history_len;
        return Status::no(Code::NotSupported, "host accept");
    }
};

} // namespace tlm
