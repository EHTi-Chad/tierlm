# tierlm: status

**As of Dec 30, 2026, evening (Toronto), on `rebuild`.** Written on the 5090 PC; the work moves to the 5080 PC.

## Released
- **0.9.17 is "Latest"** (Dec 30; NVIDIA RTX 20 to 50; code of `4e67a338`, tag on `2f7baa18`). For Qwen4 on RTX 50 five faster reply
  steps and the expert map are on by default, a sixth (`ATTN_ONE`) only on cards of a 5090's size. tierlm.com is on 0.9.17.
- **`v0.9.15-amd-review`**, pre-release, RX 9070 family: the first runs on an AMD card, by a user
  (`amd-2026-12-30-rx9070xt-user`). Writing is faster than 0.9.12, short prompts are much slower.
- A newer AMD zip with the RX 5000/6000 fix (`...amd-review2...`) is in `dist` on the 5080 PC, not published.
- 0.9.12 stays up for AMD, Intel and PCs without a card.

## The goal, and where we are
Qwen4-35B-A3B NVFP4, 256K, f16, RTX 5090.

| | Goal (Basalt) | Chad's own chats | Claude in the chat page, ten replies | Floor |
|---|---|---|---|---|
| Replies, code, tok/s | 675 | 637.4, 607.2, 689.5 | 683.8 | 560: met; his five-prompt test has three |
| Prompts, tok/s | 28,000 | 18,262 and 18,572 (0.9.16) | not run | 20,000: not met |
| ms a check | 6.5 | about 7.2 | 7.22 | |

Runs: `5090-2026-12-30-chat-page`.

## Current task
**0.9.17's new Qwen4 defaults on the RTX 5080.** People can download them, and only a 5090 has run them.
The steps: `rebuild/plan/5080-check-0.9.17.md`.

## Next, in this order
1. That check, with the published zip.
2. **The page's full VRAM figures with a model loaded** (same plan, part 2). Chad's rule: show all of it. Written and built, seen only
   with made-up numbers. Several cards: the old figures.
3. **300 MB left for other programs on small cards (Chad).** First give lent experts back when another program takes card memory
   during a reply, behind a switch, off: `lend_trim` in `src/model_lend.cpp`. Then `TIERLM_APPS_MB`'s default. The laptop decides.
4. Slow short prompts on AMD: the cause is not known. The user's log first; what AMD leaves out: `rebuild/plan/amd-test-0.9.15.md`.
5. Qwen4's context memory in RAM when the card is truly too small; until then a clear message at once, not after the load.

## Waiting on Chad
- **The 5090's card: not now, he is using it.** Ask again, say how long it takes, and keep to it.
- **His AMD user:** is the text right; the `logs` folder; Swift IQ3_XXS at 128K f16; one long prompt; start choice 1 or 2.
- **His laptop:** Qwen4 in 8-bit, then in 16-bit, with 0.9.17: is the "DeltaNet memories" error gone?
- Update his preview? It has an older build with the same switches set; only its label says 0.9.13-dev.
- Publish the review2 AMD zip?
- Muse Glimmer 1.5 30B is the next model to add; when: his word (`rebuild/plan/muse-glimmer.md`).
- DeepSeek V4's prompt reader on by default? Prompts much faster, replies a little slower.
- Should VRAM experts follow by default when a model spills to the SSD?
- The floor test: is five prompts the minimum, and do replies with thinking on count?
- Tom Heiber's four pull requests are for the old engine: close with thanks, or ask for them on the new one?

## Known faults
- The expert map is empty when the whole model is in VRAM, for all but Qwen4 on RTX 50.
- Two chats at once: the first round's text can change from run to run, with the new switches off too.
- Not looked at again this session (unverified): GLM-4.7-Flash gives one wrong answer to a 343-token question; gpt-oss, Gemma 4 and
  pictures read prompts 16 tokens at a time; Qwen4 NVFP4 with 2 connections does not load held to 8 GB; held to 8 GB it leaves
  the 5080 PC almost no free RAM in long prompts; Windows Defender blocked a test zip on the laptop.
- Found by review, not fixed (unverified): `k_ple_late` counts ticks, not time; `ar_ldm4t` lacks `"memory"`; 0.97^4096 wipes the
  learned scores; `lend_full_` stays set; `pf_idx16` writes into `act16p` with no overlap check.

## Exact next step
On the 5080 PC: `git pull --ff-only`, then part 1 of `rebuild/plan/5080-check-0.9.17.md`: the published zip, Qwen4 NVFP4, new switches on
against off, text and time a check, on the whole card and held to 8 GB. Then part 2. That PC's card may be used.

Last session transcript: `.claude/transcripts/2026-12-29_23-26_54c7d683.txt` (archive, search it, don't read it)
