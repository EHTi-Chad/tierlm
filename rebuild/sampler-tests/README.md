# Sampler tests (line f, S7)

What moved: `Sampling`, the candidate filter, `sample()` and `distribution()` from tools/server.cpp into
src/sampler.{h,cpp} (namespace `tierlm`; the server calls them unchanged through its `using namespace tierlm`).
The filter's internal name is now `sampling_candidates` (it was a file-local `candidates`). Speculative acceptance
(src/speculate.cpp, Speculator::step part 3, plus `draw`/`prob_of`) is copied as free functions `accept_by_match`,
`accept_by_ratio`, `draw_weighted`, `prob_of`; src/speculate.cpp is not line f's file and still has its own copy.

| File | What |
|---|---|
| sampler_equiv.cpp | old vs new on synthetic logits: 15 vocab sizes (1 to 151,936), ties, -inf masks, one-hot rows, all-negative rows; temperature/top-k/top-p/min-p/penalties/repeat_last_n grids; 16 seeded draws a case; both accept modes. Tokens, distribution bits and mt19937 state must match. |
| old_server_sampler.cpp, old_speculate_accept.cpp | verbatim copies of the old code (c9dff09) |
| textdiff.sh | the moved function bodies are textually identical to the old ones, apart from the rename and comments |
| build.sh | builds and runs the two above at -O3 -DNDEBUG and -O0 |
| make_tiny_chat_model.py, seeded_chat.py | tiny llama GGUF with a byte vocabulary; 108 seeded chats (3 prompts x 6 settings x 3 seeds, prompt lookup off and on) through tierlm-server on the CPU |
| CMAKE_CHANGES.md | the one-line CMake addition for the integrator |

Results (Dec 19, GCC 13.3, Linux): build.sh 4000 cases: 80,198 checks, 0 failed, at both optimisation levels
(60,176 seeded draws, 3,481 match-accept and 2,769 ratio-accept checks). Mutating the tie order or the
probability rounding is caught (2,844 and 189 failures); `<` vs `<=` on exact float equality is not reachable by
random data, which is what textdiff.sh is for. tierlm-server built before (c9dff09) and after against the pinned
ggml fork (16cc67d8) in a scratch copy: the 108 replies (4,836 tokens) are byte-identical.

Not checked here: MSVC (std::uniform_real_distribution is library-defined; a move within one compiler cannot
change it, but Windows and Linux already differ for the same seed); a GPU build.

## Differences from the contract draft (rebuild/contracts/include/tlm/sampler.h, line a's)

- `SamplerParams::top_k <= 0` says "off"; today it means 1,024 candidates at most.
- `Candidates` holds 64; today's filter can keep up to 1,024 (top_k 0 or > 64). `Draw::p` and `Candidates::p` must be
  w_i / cum over the top-p set (distribution()), not a softmax over the vocabulary.
- `seed` per call: today one mt19937 runs on across tokens and checks, seeded once per reply ((uint32_t)seed).
  A per-call seed cannot reproduce today's sequence; the contract needs an RNG state (or counter) that persists.
- The draw uses libstdc++/MSVC `uniform_real_distribution` (two 32-bit outputs per double on libstdc++): the GPU
  sampler has to copy the formula per platform, or a new RNG becomes a setting with today's as fallback (rule 6).
- `history`: today the server builds it newest first and leaves out end/control tokens before the penalties; the
  contract should say who filters.
- `logit_bias`: today's equivalents are the server's bans (-inf on end tokens when the reply must go on; a forced
  thinking-close token), applied to a copy of the row before sampling.
- No accept step in the contract yet (review fix 2): accept_by_match / accept_by_ratio here are its reference,
  including the RNG order (one float draw per tested guess only when q(d) > 0, one double draw for the final token).
