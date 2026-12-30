# tierlm: status

**As of Dec 29, 2026, 11:23 PM (Toronto), on `rebuild`.** Written by `/handoff` on the 5080 PC; work goes on on the 5090 PC.

## Released
- **0.9.16 is "Latest"** (Dec 29; NVIDIA RTX 20 to 50; code of `abac34d`, tag on `949c462`). On by default: four faster
  prompt paths for Qwen4 on RTX 50, and experts in RAM page-locked by parts. Its checks: `5080-2026-12-28-teams/check-all`.
  Published at Chad's word before the before-a-release list in `PROCESS.md` was run: only Qwen4 NVFP4 ran from its zip.
- 0.9.15 (Dec 28): 19 model families on our own engine, no ggml, NVFP4 on RTX 50. Flint is not supported (Chad's call).
- **`v0.9.15-amd-review`**, pre-release, RX 9070 family. It compiles and its page opens; **it has run on no AMD card.**
  A newer zip with the RX 5000/6000 fix (`...amd-review2...`) is in `dist`, not published.
- 0.9.12 stays up for AMD, Intel and PCs without a card.

## The goal, and where we are
Qwen4-35B-A3B NVFP4, 256K, f16, RTX 5090.

| | Goal (Basalt) | Ours | Floor |
|---|---|---|---|
| Prompts, tok/s | 28,000 (Basalt: 28,929 at 8,239 tokens; 20,813 at about 50,000) | **His chat page, 0.9.16: 18,262 and 18,572 at 64,850.** Before: 13,600 to 14,600 at 65,300 (Claude, `2045efc`) | 20,000: not met |
| Replies, code, tok/s | 675 | His chat page, 0.9.16: 480.3, 525.9 and 621.3 (753.9 counting to 2,000: not counted). 0.9.13: 462 to 563 | 560 in his test: not met |
| ms a check | 6.5 | 8.76 | |

His 0.9.16 test: `rebuild/results/5090-2026-12-29-chad-0.9.16`. On the 5080 the Dec 29 work reads prompts about a quarter faster
on the whole card and about twice as fast with the card held to 8 GB (`check-all`).

## Current task
**All work is on the 5090 PC now (Chad, Dec 29); the 5080 PC is stopped and commits nothing.** His card is handed over for the night.
**Qwen4's replies, toward the 560 floor:** the changes are built and proven on the 5080 (same text), every switch off; no speed for the
5090 is known. `rebuild/plan/replies-prep.md`, "The night on the 5090", with `rebuild/referee/replies-night.sh`. Prompts are parked at 18,262 tok/s.

## Next, in this order
1. The reply switches timed on the 5090 (`replies-prep.md`).
2. The expert map, empty when everything is in VRAM (Chad): written, off, no model has run with it. Test it: `rebuild/plan/expert-map.md`.
3. Experts sent ahead: fixed and tested on the 5080, on for Qwen4 NVFP4 on `rebuild`. Chad's test of a build, then a release.
4. Several pieces through a layer at once (`prefill-teams.md`, "B"): fewer bytes over the bus on small cards.
5. The new prompt paths and the exact kernel for other models; then pictures read at once (`pf_refuse`, `!image` in `engine_step`).

## Waiting on Chad
- **0.9.16:** the rest of his test on his PCs (an ordinary model; NemoChonk ran right); what he finds decides the next fix.
- **The 5090's card:** handed over for the night of Dec 29. Later there: timing what is switched off for it (`TIERLM_Q4X_GROUP=1`,
  `TIERLM_DRAFT_COST_WHOLE=1`, `TIERLM_DFL_ROUND=32`); prompts at once for gpt-oss and Gemma 4 (their files are there).
- **AMD:** publish the review2 zip? Then the RX 9070 XT user's report: their log first (`rebuild/plan/amd-test-0.9.15.md`).
- **Muse Glimmer 1.5 30B is the next model to add**; not now. Which PC, and when: his word. `rebuild/plan/muse-glimmer.md`.
- DeepSeek V4's prompt reader on by default? Prompts about 4 times as fast, replies 2 to 15% slower.
- Should the automatic setting let VRAM experts follow when a model spills to the SSD? About twice as fast in two models.
- The floor test: is five prompts the minimum, and do replies with thinking on count?
- Tom Heiber's four pull requests are for the old engine: close with thanks, or ask for them on the new one?

## Known faults
- The expert map is empty and its number wrong when the whole model is in VRAM (0.9.8.3 to 0.9.16): item 2 above.
- GLM-4.7-Flash gives one wrong answer to a 343-token question (0.9.14 and 0.9.15).
- Prompts are read 16 tokens at a time, so slowly, by gpt-oss, Gemma 4 and anything with pictures.
- On an 8 GB card at f16, chats past about 70,000 tokens read new text 16 at a time.
- Qwen4 NVFP4 with 2 connections does not load with the card held to 8 GB ("their memories not laid out evenly").
- Qwen4 in the server with the card held to 8 GB leaves the 5080 PC almost no free RAM in long prompts (least seen: 8 MB).
- Flash-Next: read at once, prompts drift further from the word-by-word answer; no exact answer exists for it.
- Windows Defender blocked a test zip on the 3070 laptop (a machine-learning guess); not yet reported to Microsoft.
- Found by review, not fixed: `k_ple_late` counts ticks, not time; `ar_ldm4t` lacks `"memory"`; 0.97^4096 wipes the learned
  scores; `lend_full_` stays set; `pf_idx16` writes into `act16p` with no overlap check (misses for Qwen4-35B).

## Exact next step
On the 5090 PC: `git status`, `git pull --ff-only`, build `build-gate-cu12.9` (`tierlm-server`), close nothing of Chad's unasked, then
`bash rebuild/referee/replies-night.sh check`, step by step as in `replies-prep.md`. After it, the expert map's test.

Last session transcript: `.claude/transcripts/2026-12-29_15-19_6cd1f6d1.txt` (5080 PC only; archive, search it, don't read it)
