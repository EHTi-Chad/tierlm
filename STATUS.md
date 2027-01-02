# tierlm: status

**As of Jan 2, 2027, 11:15 AM (Toronto), on `rebuild`.** Written on the 5080 PC. Chad wants to test Muse on the 5090 PC.

## Released
- **0.9.17 is "Latest"** (Dec 30; NVIDIA RTX 20 to 50). 0.9.12 stays up for AMD, Intel and PCs without a card.
- Pre-releases: `v0.9.17-amd-test6` (RX 9070 family; run by nobody yet; **see Known faults before passing it on**), `v0.9.17-room-test1` (Chad's laptop; no result yet).
- On `rebuild`, in no release yet: context memory that can't fit the card is refused before the load; the page shows a VRAM limit;
  the second attention kernel (NVIDIA); Nemotron files too big for VRAM and RAM read through the RAM pool; on built-in graphics the free RAM decides what goes to the SSD.

## The goal, and where we are
Qwen4-35B-A3B NVFP4, 256K, f16, RTX 5090.

| | Goal (Basalt) | Chad's own chats | Claude's tests | Floor |
|---|---|---|---|---|
| Replies, code, tok/s | 675 | 637.4, 607.2, 689.5 | 683.8 (chat page) | 560: met; his five-prompt test has three |
| Prompts, tok/s | 28,000 | 18,262 and 18,572 (0.9.16) | 18,422, then 19,514 (API) | 20,000: not met |

## Current task
**Muse Glimmer 1.5 30B (`muse-glimmer`) runs on our engine, on by default (`TIERLM_MUSE=0`: off).** Written and run on the 5080 PC (`rebuild/results/5080-2027-01-02-muse-glimmer`):
against a plain reference of our own the same first word at 100% of 96 and 99.4% of 320 positions; chats from VRAM (57 to 59 tok/s on an RTX 5080, no drafter), RAM (11) and SSD (6);
prompts 876 tok/s; one tool call. 128K, f16, thinking at its lowest. Its layer is Gemma 3's path with differences (`hp.muse`); its chat format is `tools/muse.h`.
Thinking: it has no "off"; the panel's off is strength 8, and low, medium, high, xhigh are 8, 32, 256, 512.
**Never run on the 5090.** The file isn't there: `Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS.gguf` (12.6 GB) from `ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF`.

**Test 7 for the RX 9070 user** is built and zipped on the 5080 PC, not published (`rebuild/results/5080-2027-01-02-amd-test7`; `dist\tierlm-0.9.17-amd-test7-windows-rx9070.zip`, 273 MB). No RX 9070 has run it.

## Next, in this order
1. **Muse on the 5090, at Chad's word:** download the file to `G:\Models`, rebuild his preview (`C:\dev\referee\update-preview.bat`, ask first), his own chats.
2. **Muse, the rest** (`rebuild/plan/muse-glimmer.md`): the exact answer past the 2,048-token window (being computed on the 5080 PC); prompts faster (876 tok/s is slow: small weight types are unpacked piece by piece);
   guessing with its GGUF drafter (a new kind of DFlash); pictures; AMD run; several connections.
3. **Test 7** published, at Chad's word. Then a log line saying which router and which Q8_0 kernel ran.
4. A hidden code missed in two of three places of a 65,000-token prompt (5090), then the prompt floor (`5090-2027-01-01-prompts`).
5. The laptop's `room-test1` results. If good: `TIERLM_LEND_GIVE=1` and `TIERLM_APPS_MB=300` by default (Chad's decision).

## Waiting on Chad
- **Muse Glimmer:** his own test on the 5090. Keep it on by default? Its default thinking strength: the panel's (medium, 32) or the model's own (xhigh, 512)?
- **Publish test 7?** It is built, tried on a built-in Radeon and zipped. Until then, advice: don't pass test 6 on. Then the RX 9070 user's copied lines and `logs` folder.
- NVFP4 loaded and wrote right text on the built-in Radeon; SCOPE says RTX 50 only. Leave it so?
- **His laptop, `room-test1`:** four copied lines (1 quiet, 1 busy, 2 quiet, 2 busy) and both logs.
- The next release: when, and with what? Update his preview on the 5090?
- DeepSeek V4's prompt reader on by default? VRAM experts following by default when a model spills to the SSD?
- The floor test: is five prompts the minimum, and do replies with thinking on count?
- Tom Heiber's four pull requests (`rebuild/plan/PRS.md`): close with thanks, or ask for them on the new engine?
- The 4060 Ti 8 GB user: the same on 0.9.17 or `room-test1`, with the log.

## Known faults
- **AMD, test 6: after a first long prompt, later ones are probably read 16 tokens at a time** (the driver keeps freed memory; each step measured, the whole not seen). A cure is in test 7, not run yet.
- **AMD: a check took about 69 ms at 256K q8_0 on an RX 9070 XT with test 5** (Keyhole: 10 to 12). Likely cause, memory past Windows' limit, cured in test 6; unproven.
- With an SSD folder chosen, a model that spills to the SSD is copied there again for every new split. Fixed for Nemotron only, not yet run.
- `TIERLM_Q4X_PICKS=0` also stops VRAM experts following the reply: don't tell a user to set it.
- 0.9.17: a live length change with part of the context in RAM can stop replies until the model is loaded again (fixed on `rebuild`).
- Unverified: two chats at once can change the first round's text; GLM-4.7-Flash answers one 343-token question wrongly;
  Qwen4 NVFP4 with 2 connections doesn't load held to 8 GB.

## Exact next step
On the 5090 PC: `git status`, `git pull --ff-only`, then with Chad's OK download the Muse file (12.6 GB) to `G:\Models\ISTA-DASLab\Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF\`,
run `C:\dev\referee\update-preview.bat` (ask before restarting his preview), and load it at 128K f16 for his chats.
On the 5080 PC: compare the engine with the recomputed exact answer for the 2,400-token text (`C:\dev\referee\muse`, `exact-2400.bin`, `p2400.lens`, `e2400.step`), then the drafter.

Last session transcript: `.claude/transcripts/2027-01-01_23-51_fd51f54d.txt` (archive, search it, don't read it)
