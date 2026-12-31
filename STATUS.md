# tierlm: status

**As of Dec 30, 2026, 10:52 PM (Toronto), on `rebuild`.** Written on the 5080 PC. Pushed up to `c82455e`; AMD's prompt attention after it is not.

## Released
- **0.9.17 is "Latest"** (Dec 30; NVIDIA RTX 20 to 50; code of `4e67a338`). For Qwen4 on RTX 50 five faster reply steps and the
  expert map are on by default, a sixth (`ATTN_ONE`) only on cards of a 5090's size. Checked on the 5090 and now on the 5080.
- **`v0.9.15-amd-review`**, pre-release, RX 9070 family: one user has run it (`amd-2026-12-30-rx9070xt-user`).
- 0.9.12 stays up for AMD, Intel and PCs without a card.

## The goal, and where we are
Qwen4-35B-A3B NVFP4, 256K, f16, RTX 5090.

| | Goal (Basalt) | Chad's own chats | Claude in the chat page, ten replies | Floor |
|---|---|---|---|---|
| Replies, code, tok/s | 675 | 637.4, 607.2, 689.5 | 683.8 | 560: met; his five-prompt test has three |
| Prompts, tok/s | 28,000 | 18,262 and 18,572 (0.9.16) | not run | 20,000: not met |
| ms a check | 6.5 | about 7.2 | 7.22 | |

## Current task
**AMD: a new test zip is made, and waits for the user's results.** On the 5080 PC: `dist\tierlm-0.9.17-amd-test3-windows-rx9070.zip` (it replaces `amd-test1` and `test2`).
Start choice 1 has the faster steps and both new prompt pieces: the streamed products (`TIERLM_Q4X_PREFILL_STREAM=1`) and the attention on the matrix units
(`TIERLM_Q4X_PREFILL_ATT_ST=1`); RX 7000 and 9000, both off by default. 3 is the same without those two, 2 is as before, 4 without the matrix units.
With AMD's choices on the 5080 the attention alone reads 2,893 tokens 19% faster and 11,255 tokens 33% faster (2,514 to 3,334 tok/s); short prompts the same.
Greedy text changes by rounding, about as much as with NVIDIA's own attention (`5080-2026-12-30-amd-attention`). Nothing of it has run on an AMD card.

## Next, in this order
1. **More of the fast paths for AMD (Chad: performance work goes to ROCm too).** The short-prompt cut (`gemm_cut`) next, then `HC_READ`. The faster router was tried
   with AMD's choices: no gain, left off.
2. **300 MB left for other programs on small cards (Chad).** First give lent experts back when another program takes card memory
   during a reply, behind a switch, off: `lend_trim` in `src/model_lend.cpp`. Then `TIERLM_APPS_MB`'s default. The laptop decides.
3. The memory totals with several cards, on AMD and without a card: written, never seen there. With a VRAM limit the page should say so.
4. Qwen4's context memory in RAM when the card is truly too small; until then a clear message at once, not after the load.
5. Prompts on the 5090: 18,262 against the floor of 20,000.

## Waiting on Chad
- **Push `rebuild`?** Everything after `c82455e` is only on the 5080 PC.
- **The AMD user:** the `amd-test3` zip, choice 1 then 2, with the copied line of each reply, one long prompt and the `logs` folder.
- **The 5090's card: not now, he is using it.** Ask again, say how long it takes, and keep to it.
- **His laptop:** Qwen4 in 8-bit, then in 16-bit, with 0.9.17: is the "DeltaNet memories" error gone?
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
When the AMD user's results come: read the `logs` folder first (was the RAM page-locked, did both new pieces pass their check at load). Until then: `gemm_cut` for AMD,
behind a switch, off. Before the next NVIDIA release: `scripts\check-cards.bat nvidia` (not run since the AMD attention went in).

Last session transcript: `.claude/transcripts/2026-12-30_19-44_2e6bf37d.txt` (archive, search it, don't read it)
