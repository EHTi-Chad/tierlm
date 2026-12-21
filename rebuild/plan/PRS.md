# Contributor PRs on the rebuild line (w9-prs)

Tom Heiber opened four PRs on github.com/EHTi-Chad/tierlm against the old line (main / 0.9.12-dev). Chad: use them with
the new engine build, not the old one. This branch (w9-prs, from local `rebuild` 3e7a812) takes what fits the new line.
Nothing is pushed; the PRs stay open on GitHub.

| PR | Commit | Result on w9-prs |
|---|---|---|
| #1 parallel decode graph, skip unused picks | 18b1eb0 skip collecting batched expert picks | cherry-picked as is (4b35e0c, Tom's authorship) |
| | 3f0fd43 reuse the placed graph across parallel replies | skipped (see below) |
| #2 CPU candidate filtering, incremental text | a98eb62 incremental text in tierlm-run | cherry-picked as is (ac79f96, Tom's authorship) |
| | 14be63f SIMD candidate filter | ported to src/sampler.cpp (16661d8, Tom's authorship) |
| #3 MTP cache-only catch-up | 9677991 (ggml graph change) | idea implemented in the new engine (qwen4exp); ggml change not ported |
| #4 overlapped live expert transfers, Gemma mailbox | (not fetched; read through the GitHub API) | nothing taken; ideas and a plan below |


## PR #1: "Reuse the decode graph across parallel replies and skip unused expert picks"

- **18b1eb0 taken** (cherry-picked, 4b35e0c): tools/server.cpp only collects batched expert picks when some reply
  asked for them. Server-side, engine-neutral.
- **3f0fd43 skipped.** It changes the ggml graph path (Model::build's per-group `get_rows`, Model::step's ReuseKey
  gets the ordered conversation ids, tools/logits.cpp's parallel test). On rebuild src/model.cpp is split into
  src/model/*.cpp, so `git cherry-pick 3f0fd43` stops with a conflict (model.cpp deleted here, model.h conflict).
  It is old-line work only (ggml's placed graph); the new engine has its own captured-graph registry and runs one
  conversation per engine today. Chad's rule: contributor work goes with the new engine, not the old one. The idea
  for later (parallel replies on the new engine): key a captured one-token-per-reply graph on the ordered slot list,
  so a decode round with the same replies in the same order replays it.

## PR #2: "Speed up CPU candidate filtering and incremental text output"

- **a98eb62 taken** (cherry-picked, ac79f96): tierlm-run appends the newly decoded bytes once per token.
- **14be63f ported** (16661d8, author Tom Heiber): the sampler moved from tools/server.cpp to src/sampler.cpp on
  rebuild, so the change went there by hand: once the heap is full, one SSE2 compare per eight logits against the
  heap's worst picks the tokens that beat it, only those go through the heap update, in token order (the cutoff only
  rises, so any token skipped could not have entered). A leading NaN still skips its group as the scalar scan does.
  Non-x86 builds keep the scalar scan. Also used by the engine emulator tests (they link src/sampler.cpp).
- Proof (GCC 13.3, Linux x86-64, SSE2 path compiled in):
  - rebuild/sampler-tests/build.sh 4000: 80,198 checks, 0 failed at -O3 -DNDEBUG and at -O0 (old vs new sampler:
    tokens, distribution bits, mt19937 state).
  - engine/kernels/tests/sampler_check.sh emu: 241,963 checks, 0 failed (device sampler emulation against
    src/sampler.*).
  - Tom's validation idea, as rebuild/prs/sampler_simd_equiv.cpp (new): adversarial rows (NaN after the heap's first
    fill including a NaN at the head of groups, +inf, -inf, signed zeros only, heavy ties, unaligned row starts, vocab
    9 to 248,320) against the verbatim old scalar sampler: 180,000 checks (distribution bits + 8 seeded draws with
    generator state per case), 0 failed at -O3 and -O0. Mutation check: removing the NaN guard gives 5,346 failures.
    Build: `g++ -std=c++17 -O3 -Isrc rebuild/prs/sampler_simd_equiv.cpp src/sampler.cpp rebuild/sampler-tests/old_server_sampler.cpp`.
  - rebuild/sampler-tests/textdiff.sh now reports "sampler bodies differ" (it checks the moved body is textually the
    old one); expected, the SIMD block is the only difference.
- Not checked: MSVC (`_M_X64` branch) and an ARM build; speed was not measured here (Tom measured 47.5 to 33.2 us per
  row at 248,320 tokens on a Ryzen 9 7900).

## PR #3: "Skip unused attention and feed-forward work when filling the MTP cache"

- **Idea taken into the new engine; ggml change (9677991) not ported** (old line).
- What the qwen4exp engine did before: the MTP catch-up (after a check: the kept tokens' rows into the MTP block's
  context memory, folded into the next chain's graph) already skipped the MTP mixer and head, but still ran the whole
  MTP layer: query product, attention over the cache, the router and the experts.
- Now (engine/families/qwen4exp/q4x_engine.cu): `layer(..., kv_only)` stops after the key/value rows are written. In
  kv_only mode the attention-in products drop wq (keys, values and the QSA indexer products stay), k_attn_prep is
  launched with no query heads (n_head = 0: block b is key head b), and attention, the feed-forward mixer, router and
  experts are skipped. Only the MTP catch-up uses it (an attention layer; DeltaNet layers never). Setting
  `TIERLM_Q4X_MTP_KV_ONLY=0` restores the whole layer (rule 6 fallback). An emulator-only test hook
  `Q4X_MTP_KV_HASH=1` prints a hash of the MTP cache's K and V cells after every chain.
- Side effects to know: the catch-up no longer posts MTP-layer windows to the RAM-experts worker and no longer adds to
  the MTP layer's expert counts (both only ever served numbers nobody read).
- Proof (host emulator, tierlm-logits built by tests/build_emu_tierlm.sh, TIERLM_ENGINE=2, tiny_mtp.gguf from
  `make_tiny.py --mtp`, prompt `5 17 42 99 3 250 7 1 12 88`, 24 tokens greedy), each run with KV_ONLY=1 and =0:
  | Run | Output == plain greedy | Fallbacks to ggml | MTP cache hash after each of 23 chains |
  |---|---|---|---|
  | TIERLM_DRAFT_N=3 | yes / yes | 0 / 0 | identical |
  | TIERLM_DRAFT_N=4 TIERLM_DRAFT_ADAPT=0 TIERLM_Q4X_ACCEPT=1 | yes / yes | 0 / 0 | identical |
  | TIERLM_DRAFT_N=3 TIERLM_Q4X_MTP_FOLD=0 (catch-up as its own graph) | yes / yes | 0 / 0 | identical |
  The hashes cover the MTP block's K and V cells 0..pos0+k-1 (first chain: the prompt's 10-cell catch-up, then
  1-cell catch-ups; the tiny model's random MTP block never gets a guess accepted, so wider check catch-ups were not
  exercised). The short path is really taken: TIERLM_GRAPH_HASH=1 shows the draft+catchup graph at 106 launches with
  KV_ONLY=1 against 115 with =0. Script: rebuild/prs/mtp_kv_only_check.sh.
  qwen4exp `make test` (emulator parity of the whole family, which goes through layer()): emu_test all ok, EXIT 0.
- Not checked: the speed on a card (no GPU here). Expected saving per check: the MTP layer's query product, attention
  and its 8 picked experts + shared expert for the kept tokens; the catch-up is a small part of a check, so the reply
  speed gain is small (Tom's ggml numbers: catch-up -83%, reply about +0.25%).

## PR #4: "Overlap CUDA live expert transfers and reuse Gemma mailbox results"

Nothing taken: it is ggml-side (src/model.cpp's live moves on ggml buffers, src/moe_worker.h, a Gemma CPU op that
needs Tom's ggml fork PR EHTi-Chad/ggml#1). Read through the GitHub API; not fetched.

On rebuild, live expert moves are still made by src/model/live.cpp on ggml's stream; the new engine follows through
Model::engine_ramx_sync, which calls `ggml_backend_synchronize` and then the engine's `set_slot_of` per moved layer.
The RAM-experts CPU worker is engine/cpu (mailbox.cuh's k_mbx_post / k_mbx_combine). Ideas that apply:

1. **Two copy queues with events guarding slots** (PR: idle prompt-slot VRAM as scratch for the outgoing expert, an
   upload queue and a download queue, an event per scratch half; the RAM slot and the scratch are reused only after
   their event; both queues drained before the next step). New engine: moves should run on their own copy streams,
   not the compute stream, with one event per (VRAM slot, RAM slot) pair; the step that next reads a moved layer waits
   on that layer's event only (cudaStreamWaitEvent / hipStreamWaitEvent) instead of a whole-device synchronize.
   Outgoing VRAM rows go device-to-device into a scratch buffer first so the slot can be refilled at once, then
   download from scratch while the next upload runs. slot_of is updated in the same stream order (a tiny H2D copy
   after the upload's event), so a step never sees a half-moved slot.
2. **Demand ranking across layers with hysteresis** (PR: trades ranked over all layers by in_score - 1.3 x
   out_score, only gains above 3 qualify, under the byte budget). live.cpp today picks per layer, up to 2 trades,
   with score_in > 1.3 x score_out + 0.5. A global ranked list spends the per-step byte budget on the best trades in
   the model, not the first layers'. Keep margin and floor as settings (TIERLM_LIVE_MARGIN, TIERLM_LIVE_FLOOR).
3. **Mailbox worker robustness** (PR: the worker checks every id is in range and n_tok matches, zeroes the output
   and fails the step otherwise; on a timeout it waits until the CPU job is really done before graph storage is freed).
   Worth checking in engine/cpu/worker.h: the same id/n checks, and that the host never frees or reuses a mailbox
   while the worker may still write into it after k_mbx_combine's timeout.
4. **Skip the post when every pick is on the card** (PR's TIERLM_MAILBOX_HOT): the new engine already does this
   (k_mbx_post posts nothing for a window with no RAM pick).
5. Gemma-specific: a compact one-token GeGLU CPU kernel for Gemma 4's experts (Q5_K/Q6_K gate/up, Q8_0 down) and the
   per-expert scale kept on the card. For the gemma4 family when it gets experts in RAM: engine/cpu needs a GeGLU
   expert kernel next to its SwiGLU one; tierlm's own code, no ggml op.

Short plan (when the core's live moves move off ggml; owner: the core/placement line):
- step 1: engine-side move queue (two copy streams, events per slot, D2D scratch), slot_of updated in stream order;
  test on the emulator with TIERLM_Q4X_RAMX_TEST-style forced moves (output bit-identical to no moves, exact experts).
- step 2: cross-layer ranking with margin/floor, behind a setting, old per-layer order as fallback; measure moves and
  reply speed on Chad's 5090 with experts in RAM (Y4/Y6 style runs).
- step 3: worker checks (ids, n, no free before the worker is done), plus GeGLU in engine/cpu for gemma4.

## Build check

- Main CMake project, CPU build (Release, own build dir build-rb in the worktree, ggml sources copied from the main
  checkout into the empty submodule folder, not committed): tierlm-server, tierlm-run, tierlm-logits built with all
  changes, no errors.
- qwen4exp `make check-host` (host side against CUDA 12.8 headers with clang 18): ok.
- qwen4exp `make test`: all ok (widths 2-16 57/57 bit-identical, experts-in-RAM 4 layouts 66/66 bit-identical).
- Not run: check-cuda / check-hip (device code unchanged; only launch arguments on the host side changed), the full
  e2e_tierlm.sh (needs the default build's ggml path comparisons and takes hours on this 2-core box; the MTP part of it
  was run as above).
