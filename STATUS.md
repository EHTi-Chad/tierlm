# tierlm: status

**As of Dec 30, 2026, 9:40 PM (Toronto), on `rebuild`.** Written on the 5080 PC. Pushed up to `97cceee`; the AMD prompt kernel after it is not.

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
**AMD: the second test zip is made, and waits for the user's results.** On the 5080 PC:
`dist\tierlm-0.9.17-amd-test1-windows-rx9070.zip`. Start choice 1 has the faster steps, 2 is as before. They give the same text with
AMD's choices on the 5080; nothing of it has run on an AMD card (`5080-2026-12-30-amd-steps`).
**AMD's streamed prompt products are written, off** (`TIERLM_Q4X_PREFILL_STREAM=1`; not in that zip): the same text, prompts 5 to 12% faster with AMD's
choices on the 5080 (`5080-2026-12-30-amd-stream`). RX 7000 and 9000 only.
The check of 0.9.17 on the 5080 is finished: the same text, never slower, the page's VRAM figures right (`5080-2026-12-30-check-0917`).

## Next, in this order
1. **More of the fast paths for AMD (Chad: performance work goes to ROCm too).** The wide attention reader next (`attn_r.cuh`, `attn_u.cuh`), then the
   short-prompt cut (`gemm_cut`), then `HC_READ`.
2. **300 MB left for other programs on small cards (Chad).** First give lent experts back when another program takes card memory
   during a reply, behind a switch, off: `lend_trim` in `src/model_lend.cpp`. Then `TIERLM_APPS_MB`'s default. The laptop decides.
3. The memory totals with several cards, on AMD and without a card: written, never seen there. With a VRAM limit the page should say so.
4. Qwen4's context memory in RAM when the card is truly too small; until then a clear message at once, not after the load.
5. Prompts on the 5090: 18,262 against the floor of 20,000.

## Waiting on Chad
- **Push the AMD prompt kernel to `rebuild`?** And a second zip for the AMD user with it, or wait for his results of the first?
- **The AMD user:** the new zip, choice 1 then 2, with the copied line of each reply, one long prompt and the `logs` folder.
- **The 5090's card: not now, he is using it.** Ask again, say how long it takes, and keep to it.
- **His laptop:** Qwen4 in 8-bit, then in 16-bit, with 0.9.17: is the "DeltaNet memories" error gone?
- Update his preview? It has an older build with the same switches set; only its label says 0.9.13-dev.
- Muse Glimmer 1.5 30B is the next model to add; when: his word (`rebuild/plan/muse-glimmer.md`).
- DeepSeek V4's prompt reader on by default? Should VRAM experts follow by default when a model spills to the SSD?
- The floor test: is five prompts the minimum, and do replies with thinking on count?
- Tom Heiber's four pull requests are for the old engine: close with thanks, or ask for them on the new one?

## Known faults
- **Short prompts are slow on AMD (138 and 177 tok/s); the cause is not known.**
- `TIERLM_Q4X_PICKS=0` also stops VRAM experts following the reply: don't tell a user to set it.
- The expert map is empty when the whole model is in VRAM, for all but Qwen4 on RTX 50.
- Two chats at once: the first round's text can change from run to run, with the new switches off too.
- Not looked at again (unverified): GLM-4.7-Flash gives one wrong answer to a 343-token question; gpt-oss, Gemma 4 and pictures read
  prompts 16 tokens at a time; Qwen4 NVFP4 with 2 connections does not load held to 8 GB; Defender blocked a test zip on the laptop.
- Found by review, not fixed (unverified): `k_ple_late` counts ticks, not time; `ar_ldm4t` lacks `"memory"`; 0.97^4096 wipes the
  learned scores; `lend_full_` stays set; `pf_idx16` writes into `act16p` with no overlap check.

## Exact next step
Read `engine/kernels/attn_r.cuh` and `attn_u.cuh` beside the attention AMD runs now, and write their AMD version behind a switch, off. Test it as
`5080-2026-12-30-amd-stream` did: bits against the plain kernel, `TIERLM_Q4X_TEST_AMD=1`, a warm-up run before any text is compared.

Last session transcript: `.claude/transcripts/2026-12-30_19-44_2e6bf37d.txt` (archive, search it, don't read it)
