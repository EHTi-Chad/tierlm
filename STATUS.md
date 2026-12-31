# tierlm: status

**As of Dec 30, 2026, afternoon (Toronto), on `rebuild`.** On the 5090 PC. Pushed; `main` is level.

## Released
- **0.9.17 is "Latest"** (Dec 30; NVIDIA RTX 20 to 50; code of `4e67a338`, tag on `2f7baa18`). On by default for Qwen4 on RTX 50:
  the six reply switches (`ATTN_ONE` only on cards of a 5090's size) and the expert map. Published at Chad's word before the RTX 5080 ran them.
- 0.9.16 (Dec 29; code of `abac34d`, tag on `949c462`). On by default: four faster
  prompt paths for Qwen4 on RTX 50, and experts in RAM page-locked by parts.
- 0.9.15 (Dec 28): 19 model families on our own engine, no ggml, NVFP4 on RTX 50. Flint is not supported (Chad's call).
- **`v0.9.15-amd-review`**, pre-release, RX 9070 family. A user's RX 9070 XT runs Qwen4 with it (`amd-2026-12-30-rx9070xt-user`):
  88.2 tok/s writing (54.9 in 0.9.12), but a 512-token prompt at 177 (1,075 in 0.9.12). A newer zip with the RX 5000/6000 fix
  (`...amd-review2...`) is in `dist` on the 5080 PC, not published.
- 0.9.12 stays up for AMD, Intel and PCs without a card.

## The goal, and where we are
Qwen4-35B-A3B NVFP4, 256K, f16, RTX 5090.

| | Goal (Basalt) | Chad's chat page, 0.9.16 | Claude in the chat page, Dec 30, the six switches on | Floor |
|---|---|---|---|---|
| Prompts, tok/s | 28,000 | 18,262 and 18,572 | the same with and without | 20,000: not met |
| Replies, code, tok/s | 675 | 480.3, 525.9, 621.3 | **683.8**, ten replies (579.1 off) | 560: met in Claude's run; Chad's own three replies: 637.4, 607.2, 689.5 |
| ms a check | 6.5 | about 8.5 | 7.22 (8.17 off) | |

Five code prompts, two starts a side, every reply finished: `rebuild/results/5090-2026-12-30-chat-page`.

## Current task
**0.9.17 is published.** Chad's five checks in place of the full list passed on the 5090 (`5090-2026-12-30-five-checks`,
`5090-2026-12-30-zip-0917`, `5090-2026-12-30-default-on`). Open: the check on the RTX 5080 (Next, 1) and the load fix on his laptop.
tierlm.com is on 0.9.17 (`C:\dev\tierlm-site` on the 5090 PC; he uploads).

## Next, in this order
1. **The same defaults on the RTX 5080:** text and speed, on the 5080 PC, with the published zip. Only the 5090 has run them, and they are out.
2. **Less VRAM left for other programs (Chad): 300 MB on small cards.** First give lent experts back when another program takes card
   memory during a reply: nothing does that now. Then `TIERLM_APPS_MB`'s default. The laptop decides.
3. **The page shows all the VRAM in use (Chad), written, not yet seen with a model:** weights, lent experts, context memory in use, working memory
   and drafter, other programs, free; in the box, the bar, the copied line and the table (`Model::vram_now`, `vramOf` in the page). To do on a
   card: load Qwen4 whole and held to 8 GB, and compare the total with Task Manager's figure for tierlm. Several cards: as before.
4. Qwen4's context memory in RAM when the card is truly too small; until then a clear message at once, not after the load.
5. Then a release with these and experts sent ahead; after it the experts, the n-gram step and the guess (the stage table).

## Waiting on Chad
- **Update his preview?** It has the build before the defaults, with the same switches set in its start file: the same speed, only its label says 0.9.13-dev.
- **The 5090's card:** lent on Dec 29 and 30, for short tests. Ask again, say how long it takes, and keep to it.
- **AMD:** publish the review2 zip? The RX 9070 XT user: is the text right, and their log, to find why prompts are slow (`rebuild/plan/amd-test-0.9.15.md`).
- **Muse Glimmer 1.5 30B is the next model to add**; when: his word. `rebuild/plan/muse-glimmer.md`.
- DeepSeek V4's prompt reader on by default? Prompts about 4 times as fast, replies 2 to 15% slower.
- Should the automatic setting let VRAM experts follow when a model spills to the SSD? About twice as fast in two models.
- The floor test: is five prompts the minimum, and do replies with thinking on count?
- Tom Heiber's four pull requests are for the old engine: close with thanks, or ask for them on the new one?

## Known faults
- **0.9.16: on a small card a 16-bit load after an 8-bit one is refused ("DeltaNet memories not on the card").** Fixed in 0.9.17.
- 0.9.8.3 to 0.9.16: the expert map is empty when the whole model is in VRAM. Fixed in 0.9.17 for Qwen4 on RTX 50; other models and cards as before.
- GLM-4.7-Flash gives one wrong answer to a 343-token question (0.9.14 and 0.9.15).
- Prompts are read 16 tokens at a time by gpt-oss, Gemma 4 and anything with pictures; on 8 GB at f16 past about 70,000 too.
- Qwen4 NVFP4 with 2 connections does not load with the card held to 8 GB.
- Qwen4 with the card held to 8 GB leaves the 5080 PC almost no free RAM in long prompts (least seen: 8 MB).
- Flash-Next: read at once, prompts drift further from the word-by-word answer; no exact answer exists for it.
- Windows Defender blocked a test zip on the 3070 laptop; not yet reported to Microsoft.
- Found by review, not fixed: `k_ple_late` counts ticks, not time; `ar_ldm4t` lacks `"memory"`; 0.97^4096 wipes the learned
  scores; `lend_full_` stays set; `pf_idx16` writes into `act16p` with no overlap check.

## Exact next step
Write the give-back of lent experts (next, 2) behind a switch, off: `lend_trim` in `src/model_lend.cpp`, called between steps when the
card's free memory falls under the margin. It needs no answer from Chad; its test on the 5090's card does.

Last session transcript: `.claude/transcripts/2026-12-29_23-26_54c7d683.txt` (archive, search it, don't read it)
