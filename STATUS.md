# tierlm: status

**As of Dec 31, 2026, 10:54 AM (Toronto), on `rebuild`.** Written on the 5080 PC. Pushed up to `0acc094`; AMD's experts measured, the give-back of lent experts and the laptop's test zip after it are not.

## Released
- **0.9.17 is "Latest"** (Dec 30; NVIDIA RTX 20 to 50; code of `4e67a338`). For Qwen4 on RTX 50 five faster reply steps and the
  expert map are on by default, a sixth (`ATTN_ONE`) only on cards of a 5090's size. Checked on the 5090 and now on the 5080.
- **`v0.9.17-amd-test4`**, pre-release (Dec 30), RX 9070 family: published for the AMD user, no result yet; `test3`'s page points to it. `v0.9.15-amd-review` before it: one user has run it (`amd-2026-12-30-rx9070xt-user`).
- 0.9.12 stays up for AMD, Intel and PCs without a card.

## The goal, and where we are
Qwen4-35B-A3B NVFP4, 256K, f16, RTX 5090.

| | Goal (Basalt) | Chad's own chats | Claude in the chat page, ten replies | Floor |
|---|---|---|---|---|
| Replies, code, tok/s | 675 | 637.4, 607.2, 689.5 | 683.8 | 560: met; his five-prompt test has three |
| Prompts, tok/s | 28,000 | 18,262 and 18,572 (0.9.16) | not run | 20,000: not met |
| ms a check | 6.5 | about 7.2 | 7.22 | |

## Current task
**AMD: test zip 4 is published and waits for the user's results.** `v0.9.17-amd-test4` (code of `3036d7a`; it replaces `test1` to `test3`).
Start choice 1 has the faster steps and three new prompt pieces, all off by default, RX 7000 and 9000: the streamed products (`TIERLM_Q4X_PREFILL_STREAM=1`), new in `test4` those products
in pieces (`TIERLM_Q4X_PREFILL_STREAM_CUT=1`), and the attention on the matrix units (`TIERLM_Q4X_PREFILL_ATT_ST=1`). 3 is the same without those three, 2 is as before, 4 without the matrix units.
With AMD's choices on the 5080: the attention reads 11,255 tokens 33% faster (`5080-2026-12-30-amd-attention`), the pieces add 3 to 5% at every length (`5080-2026-12-30-amd-pieces`).
Both round differently, about as much as NVIDIA's own reader. Nothing of it has run on an AMD card.

## Next, in this order
1. **More of the fast paths for AMD (Chad: performance work goes to ROCm too).** Done since `test4`, off, in no zip yet: the mixers in two launches (`TIERLM_Q4X_HC_ST=1`), a check 4 to 5% shorter with AMD's choices
   on the 5080 (`5080-2026-12-31-amd-mixers`). The experts' part is measured (`5080-2026-12-31-amd-experts`): in normal use the card waits 0.3 to 4 ms a check for the processor, sharing and the matrix units gain nothing there,
   and a check takes about as long as with NVIDIA's choices. So for replies: the user's results first. The faster router: no gain, left off.
2. **300 MB left for other programs on small cards (Chad).** Written, off: `TIERLM_LEND_GIVE=1` gives lent experts back when another program takes card memory during a reply. On the 5080 such a reply ran at 218 to 234 tok/s with it,
   127 to 139 without (`5080-2026-12-31-give-back`). **Its test zip is ready, on this PC only:** `dist\tierlm-0.9.17-room-test1-windows-nvidia.zip` (code of `1fdeac5`, RTX 20 to 50), choice 1 as released, 2 with it and `TIERLM_APPS_MB=300`.
   Left: the laptop's four replies (an 8 GB card can't be imitated here); then both defaults, Chad's decision. With a new default the load's note (`+app` key in `load.cpp`) needs a new name, or old notes keep 512.
3. The memory totals with several cards, on AMD and without a card: written, never seen there. With a VRAM limit the page should say so.
4. Qwen4's context memory in RAM when the card is truly too small; until then a clear message at once, not after the load.
5. Prompts on the 5090: 18,262 against the floor of 20,000.

## Waiting on Chad
- **Push `rebuild`?** Everything after `0acc094` is only on the 5080 PC. **A `test5` zip with the mixers,** or wait for the user's `test4` results first?
- **The AMD user:** `v0.9.17-amd-test4`, choice 1 then 2, with the copied line of each reply, one long prompt and the `logs` folder.
- **The 5090's card: not now, he is using it.** Ask again, say how long it takes, and keep to it.
- **His laptop: the room test** (item 2): four copied lines, 1 quiet, 1 busy, 2 quiet, 2 busy, and both logs. Before that: 0.9.17 at 128K: 8-bit 64.9 tok/s, 16-bit 60.2, and the "DeltaNet memories" error is gone in a normal load (`3070-2026-12-30-chad-0.9.17`). "Find the fastest settings" in 16-bit, where 0.9.16 failed, isn't tried there.
- Update his preview? It has an older build with the same switches set; only its label says 0.9.13-dev.
- Muse Glimmer 1.5 30B is the next model to add; when: his word (`rebuild/plan/muse-glimmer.md`).
- DeepSeek V4's prompt reader on by default? Should VRAM experts follow by default when a model spills to the SSD?
- The floor test: is five prompts the minimum, and do replies with thinking on count?
- Tom Heiber's four pull requests are for the old engine: close with thanks, or ask for them on the new one?

## Known faults
- **Short prompts are slow on AMD (138 and 177 tok/s).** Likely cause, not proven: 0.9.15 copied experts from ordinary RAM (on the 5080 that alone takes 381 tokens from 833 to 335 tok/s). From `amd-test1` on this is changed.
- Chad's 5090 with 0.9.17, 256K, **8-bit** context memory: a 50,880-token prompt at 10,711 tok/s, a 48,245-token reply at 449.7. Both under what 16-bit gave; why is not known. The 6 GB of VRAM free there is normal: every expert is on the card.
- With AMD's new attention the first prompt after a load (57 tokens) read at 156 tok/s against 235, twice; not looked into.
- `TIERLM_Q4X_PICKS=0` also stops VRAM experts following the reply: don't tell a user to set it.
- The expert map is empty when the whole model is in VRAM, for all but Qwen4 on RTX 50.
- Two chats at once: the first round's text can change from run to run, with the new switches off too.
- Not looked at again (unverified): GLM-4.7-Flash gives one wrong answer to a 343-token question; gpt-oss, Gemma 4 and pictures read
  prompts 16 tokens at a time; Qwen4 NVFP4 with 2 connections does not load held to 8 GB; Defender blocked a test zip on the laptop.
- Found by review, not fixed (unverified): `k_ple_late` counts ticks, not time; `ar_ldm4t` lacks `"memory"`; 0.97^4096 wipes the
  learned scores; `lend_full_` stays set; `pf_idx16` writes into `act16p` with no overlap check.

## Exact next step
When the AMD user's results come: read the `logs` folder first (was the RAM page-locked, did the new pieces pass their check at load and say they ran). The same
for the laptop's room test (item 2): its two logs. The whole program compiles for RTX 20 to 50 as of `1fdeac5`.

Last session transcript: `.claude/transcripts/2026-12-30_19-44_2e6bf37d.txt` (archive, search it, don't read it)
