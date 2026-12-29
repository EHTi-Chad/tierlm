# tierlm: status

**As of Dec 28, 2026, 11:15 PM (Toronto), commit `4367735` on `rebuild`.** Written when the notes were trimmed; the next `/handoff` replaces it.

## Released
- **0.9.15 is "Latest"** (Dec 28; NVIDIA RTX 20 to 50; code of `9914e0be`). 19 model
  families on our own engine, no ggml, NVFP4 on RTX 50. Flint is not supported (Chad's call).
- **`v0.9.15-amd-review`**, pre-release, RX 9070 family. It compiles and its page opens; **it has run on no AMD card.**
  A newer zip with the RX 5000/6000 fix (`...amd-review2...`) is in `dist`, not published.
- 0.9.12 stays up for AMD, Intel and PCs without a card.
- In no zip yet: the Dec 28 evening reply work, and the whole-number prompt kernel (off, `TIERLM_Q4X_PREFILL_I8=1`).

## The goal, and where we are
Qwen4-35B-A3B NVFP4, 256K, f16, RTX 5090.

| | Goal (Basalt) | Ours | Floor |
|---|---|---|---|
| Prompts, tok/s | 28,000 (Basalt: 28,929 at 8,239 tokens; 20,813 at about 50,000) | 13,600 to 14,600 at 65,300 (Claude, full build of `2045efc`) | 20,000: not met |
| Replies, code, tok/s | 675 | His chat page, 0.9.13: 462 to 563, one reply each. Claude: 547 (12 replies) | 560 in his test: not met |
| ms a check | 6.5 | 8.76 | |

Nothing since `2045efc` has been timed on the 5090, so nothing newer counts toward either floor.

## Current task
**Prompts as fast as Basalt, split over several agents:** `rebuild/plan/prefill-teams.md` has the split, the stage times and
what Basalt does differently. Start with its part 1 (streams as BF16). On the 5080 PC; no word from Chad needed.

## Next, in this order
1. `TIERLM_Q4X_PREFILL_I8=1` with other models (right first, then speed); on by default if it holds.
2. Qwen4's replies: `rebuild/plan/basalt-agents.md`, results so far in `5080-2026-12-28-replies`.
3. Pictures read at once (now 16 tokens at a time): start at `pf_refuse` and `!image` in `engine_step`.
4. NemoChonk's prompt-reader memory lent to experts, so its prompts from the SSD can be read at once.

## Waiting on Chad
- **The 5090's card:** his floor test of a current build; timing what is switched off for it (`TIERLM_Q4X_GROUP=1`,
  `TIERLM_DRAFT_COST_WHOLE=1`, `TIERLM_DFL_ROUND=32`); prompts at once for gpt-oss and Gemma 4 (their files are there).
- **AMD:** publish the review2 zip? Then the RX 9070 XT user's report: their log first (`rebuild/plan/amd-test-0.9.15.md`).
- **Muse Glimmer 1.5 30B is the next model to add**, for the build after 0.9.15; not now. Which PC, and when: his word.
  What is known of it and the order of work: `rebuild/plan/muse-glimmer.md`.
- DeepSeek V4's prompt reader on by default? Prompts about 4 times as fast, replies 2 to 15% slower.
- Should the automatic setting let VRAM experts follow when a model spills to the SSD? About twice as fast in two models.
- The floor test: is five prompts the minimum, and do replies with thinking on count?
- Tom Heiber's four pull requests are for the old engine: close with thanks, or ask for them on the new one?

## Known faults
- GLM-4.7-Flash gives one wrong answer to a 343-token question (0.9.14 and 0.9.15).
- Prompts are read 16 tokens at a time, so slowly, by gpt-oss, Gemma 4 and anything with pictures.
- On an 8 GB card at f16, chats past about 70,000 tokens read new text 16 at a time.
- Flash-Next: read at once, prompts drift further from the word-by-word answer; no exact answer exists for it.
- Windows Defender blocked a test zip on the 3070 laptop (a machine-learning guess); not yet reported to Microsoft.
- Found by review, not fixed: `k_ple_late` counts ticks, not time; `ar_ldm4t` lacks `"memory"`; 0.97^4096 wipes the learned
  scores; `lend_full_` stays set.

## Exact next step
On the 5080 PC: read `rebuild/plan/prefill-teams.md`, then start its part 1. One job on the card at a time.

Last session transcript: `.claude/transcripts/2026-12-28_15-54_4c567e99.txt` (5080 PC only; archive, search it, don't read it)
