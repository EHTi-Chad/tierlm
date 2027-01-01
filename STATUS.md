# tierlm: status

**As of Jan 1, 2027, 00:45 AM (Toronto), on `rebuild`.** Written on the 5090 PC.

## Released
- **0.9.17 is "Latest"** (Dec 30; NVIDIA RTX 20 to 50). Checked on the 5090, the 5080 and Chad's 3070 laptop.
- **`v0.9.17-amd-test5`**, pre-release, RX 9070 family: for the AMD user, no result yet.
- **`v0.9.17-room-test1`**, pre-release, RTX 20 to 50: for Chad's laptop, no result yet.
- 0.9.12 stays up for AMD, Intel and PCs without a card.
- **In no release or test zip yet:** context memory that can't fit the card is refused before the load, and a live length change
  works with part of the context in RAM (`5080-2026-12-31-context-on-card`); the page shows a VRAM limit, and a live length
  change stays under it (`5080-2026-12-31-vram-limit-bars`); the second attention kernel, off.

## The goal, and where we are
Qwen4-35B-A3B NVFP4, 256K, f16, RTX 5090.

| | Goal (Basalt) | Chad's own chats | Claude in the chat page, ten replies | Floor |
|---|---|---|---|---|
| Replies, code, tok/s | 675 | 637.4, 607.2, 689.5 | 683.8 | 560: met; his five-prompt test has three |
| Prompts, tok/s | 28,000 | 18,262 and 18,572 (0.9.16) | not run | 20,000: not met |
| ms a check | 6.5 | about 7.2 | 7.22 | |

## Current task
**Prompts on the 5090:** 18,262 tok/s against the floor of 20,000 (Qwen4 NVFP4, 256K, f16).
Just finished: the second attention kernel timed on the 5090 (`5090-2027-01-01-long-chat-attention`). Long chats of a dense model
are faster with the same text; Qwen4 is no slower. Still off: Chad decides (below).

## Next, in this order
1. The laptop's `room-test1` results. If good: `TIERLM_LEND_GIVE=1` and `TIERLM_APPS_MB=300` by default (Chad's decision), and the
   load note's name changed with them (`5080-2026-12-31-give-back`).
2. The AMD user's `test5` results: `test4` with the mixers in two launches (`5080-2026-12-31-amd-mixers`, `-amd-experts`).
3. If Chad says yes to the attention kernel: `scripts\check-cards.bat nvidia` and `amd` first (not run since its last two fixes), then on by default.
4. On the 5090, 8-bit against 16-bit context memory on the same long prompt: it was slow in one very long chat, not in a short one
   (`5090-2026-12-30-chad-0.9.17-q8`).
5. The memory totals with several cards, on AMD and without a card: never seen there.

## Waiting on Chad
- **His laptop, `room-test1`:** four copied lines (1 quiet, 1 busy, 2 quiet, 2 busy) and both logs.
- **The AMD user, `test5`:** choice 1, then 2: each reply's copied line, one long prompt, the `logs` folder.
- **The next release:** when, and with what? The fixes above wait for it.
- **The second attention kernel (`TIERLM_Q4X_ATTN_WIDE=1`) on by default?** Claude advises yes, after the compile check.
- Update his preview on the 5090? It is an older build.
- Muse Glimmer 1.5 30B is the next model to add; when: his word (`rebuild/plan/muse-glimmer.md`).
- DeepSeek V4's prompt reader on by default? VRAM experts following by default when a model spills to the SSD?
- The floor test: is five prompts the minimum, and do replies with thinking on count?
- Tom Heiber's four pull requests (`rebuild/plan/PRS.md`): close with thanks, or ask for them on the new engine?
- The 4060 Ti 8 GB user: the same on 0.9.17 or `room-test1`, with the log (`4060ti-2026-12-31-0.9.16`).

## Known faults
- **Short prompts are slow on AMD (138 and 177 tok/s, 0.9.15).** Likely cause, not proven: experts copied from ordinary RAM.
- `TIERLM_Q4X_PICKS=0` also stops VRAM experts following the reply: don't tell a user to set it.
- 0.9.17: a live length change with part of the context in RAM can stop replies until the model is loaded again (fixed on `rebuild`).
- The expert map is empty when the whole model is in VRAM, for all but Qwen4 on RTX 50.
- Unverified: two chats at once can change the first round's text; GLM-4.7-Flash answers one 343-token question wrongly;
  Qwen4 NVFP4 with 2 connections doesn't load held to 8 GB.
- Found by review, unverified: `k_ple_late` counts ticks, not time; `ar_ldm4t` lacks `"memory"`; 0.97^4096 wipes the learned
  scores; `pf_idx16` writes into `act16p` with no overlap check.

## Exact next step
On the 5090 PC: find where a long prompt's time goes, before any change. Read the prompt parts of `rebuild/LESSONS.md`, the newest prompt timings
in `rebuild/results/`, and how Basalt reads prompts. Ask Chad before the card's first use that day, and say how long. Leave his preview alone.

Last session transcript: `.claude/transcripts/2027-01-01_00-11_87def20e.txt` (archive, search it, don't read it)
