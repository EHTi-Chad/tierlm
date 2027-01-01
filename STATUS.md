# tierlm: status

**As of Dec 31, 2026, 03:15 PM (Toronto), on `rebuild`.** Written on the 5080 PC. Pushed up to `45b76c6`; what came after is not.

## Released
- **0.9.17 is "Latest"** (Dec 30; NVIDIA RTX 20 to 50). Checked on the 5090, the 5080 and Chad's 3070 laptop.
- **`v0.9.17-amd-test5`**, pre-release (Dec 31), RX 9070 family: for the AMD user, no result yet. It replaces tests 1 to 4.
- **`v0.9.17-room-test1`**, pre-release (Dec 31), RTX 20 to 50: for Chad's laptop, no result yet.
- 0.9.12 stays up for AMD, Intel and PCs without a card.
- **In no release or test zip yet:** context memory that can't fit the card is refused before the load, with what does fit; and
  changing the length of a loaded model that keeps part of its context in RAM works again (`5080-2026-12-31-context-on-card`);
  the page shows a VRAM limit, and a live length change stays under it (`5080-2026-12-31-vram-limit-bars`).

## The goal, and where we are
Qwen4-35B-A3B NVFP4, 256K, f16, RTX 5090.

| | Goal (Basalt) | Chad's own chats | Claude in the chat page, ten replies | Floor |
|---|---|---|---|---|
| Replies, code, tok/s | 675 | 637.4, 607.2, 689.5 | 683.8 | 560: met; his five-prompt test has three |
| Prompts, tok/s | 28,000 | 18,262 and 18,572 (0.9.16) | not run | 20,000: not met |
| ms a check | 6.5 | about 7.2 | 7.22 | |

## Current task
**Room for other programs on small cards.** Written, off: `TIERLM_LEND_GIVE=1` gives lent experts back when another program takes
card memory during a reply. On the 5080 it helps a lot (`5080-2026-12-31-give-back`). An 8 GB card can't be imitated here: the
laptop decides, with `room-test1` (choice 1 as released; 2 with it and `TIERLM_APPS_MB=300`).

## Next, in this order
1. Read the laptop's results. If good: both defaults (Chad's decision), and the load note's name changed with them.
2. AMD: read the user's results. `test5` is `test4` with the mixers in two launches (`TIERLM_Q4X_HC_ST=1`,
   `5080-2026-12-31-amd-mixers`). No big piece is missing for AMD's replies (`5080-2026-12-31-amd-experts`).
3. The memory totals with several cards, on AMD and without a card: never seen there. (A VRAM limit now shows; one card only.)
4. Prompts on the 5090: 18,262 against the floor of 20,000.
5. Long chats of dense models: a second attention kernel is in, off (`TIERLM_Q4X_ATTN_WIDE=1` or `2`; `5080-2026-12-31-long-chat-attention`).
   `1` passed an independent test (same text, faster in long chats); `2` is faster still but slows some short chats. Next: the 5090 and other
   cards, then Chad's word on the default. Nothing for Qwen4.

## Waiting on Chad
- **His laptop, `room-test1`:** four copied lines (1 quiet, 1 busy, 2 quiet, 2 busy) and both logs.
- **The AMD user, `test5` (`test4` results count too):** choice 1, then 2: each reply's copied line, one long prompt, the `logs` folder.
- **The next release:** when, and with what? The fixes above wait for it.
- **The 5090's card: not now, he is using it.** Ask again, say how long it takes, and keep to it.
- Update his preview on the 5090? It is an older build.
- Muse Glimmer 1.5 30B is the next model to add; when: his word (`rebuild/plan/muse-glimmer.md`).
- DeepSeek V4's prompt reader on by default? VRAM experts following by default when a model spills to the SSD?
- The floor test: is five prompts the minimum, and do replies with thinking on count?
- Tom Heiber's four pull requests (`rebuild/plan/PRS.md`): close with thanks, or ask for them on the new engine?
- **The 4060 Ti 8 GB (0.9.16, `4060ti-2026-12-31-0.9.16`):** the same on 0.9.17 or `room-test1` with its log, to see whether VRAM goes unused.

## Known faults
- **Short prompts are slow on AMD (138 and 177 tok/s, 0.9.15).** Likely cause, not proven: experts copied from ordinary RAM;
  changed since `amd-test1`.
- The 5090 with 8-bit context memory was slow in one very long chat, not in a short one; cause not known (`5090-2026-12-30-chad-0.9.17-q8`).
- `TIERLM_Q4X_PICKS=0` also stops VRAM experts following the reply: don't tell a user to set it.
- 0.9.17: changing the length of a loaded model with part of its context in RAM can stop its replies until it's loaded again (fixed on `rebuild`).
- The expert map is empty when the whole model is in VRAM, for all but Qwen4 on RTX 50.
- `TIERLM_RAMX_SHARE=auto` (off) once measured the RAM link at 3 GB/s and turned itself off.
- Unverified: two chats at once can change the first round's text; GLM-4.7-Flash gives one wrong answer to a 343-token question;
  gpt-oss, Gemma 4 and pictures read prompts 16 tokens at a time; Qwen4 NVFP4 with 2 connections doesn't load held to 8 GB.
- Found by review, unverified: `k_ple_late` counts ticks, not time; `ar_ldm4t` lacks `"memory"`; 0.97^4096 wipes the learned
  scores; `pf_idx16` writes into `act16p` with no overlap check.

## Exact next step
If Chad has sent results, read their `logs` first: the laptop's for `another program needs card memory`, the AMD user's for
page-locked RAM and whether the new pieces passed their check and ran. If not: Next 3 without the
other PCs: read `cards_now` and `vram_now` (`src/model/state.cpp`) and the page's `vramOf` for two cards, AMD and no card, then run the
no-card case on the 5080 PC (`force_cpu`) and compare the page's totals with the system's.

Last session transcript: `.claude/transcripts/2026-12-31_15-03_b49ba541.txt` (archive, search it, don't read it)
