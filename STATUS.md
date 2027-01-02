# tierlm: status

**As of Jan 2, 2027, 9:00 AM (Toronto), on `rebuild`.** Written on the 5090 PC for the 5080 PC. Chad is using the 5090 PC: nothing runs there.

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
**Finish test 7 for the RX 9070 user, on the 5080 PC.** The aim is AMD at 300 tok/s and more, as Keyhole; on paper our list ends at 180 to 280 (`5090-2027-01-02-amd-speed-hunt`, ranked).
The memory cure (`TIERLM_AMD_CACHE_MB`), the start file and the tester's readme are written. **Not compiled, not run.**

## Next, in this order
1. **Test 7** built, tried on the built-in Radeon and zipped (`rebuild/plan/amd-speed.md`, "Order of work"). Publishing needs Chad's word.
2. The items of the list a built-in Radeon can prove: unread map writes, lane exchanges, single reads, late n-gram rows.
3. **Muse Glimmer 1.5 30B**, a new family: nothing written yet (`rebuild/plan/muse-glimmer.md`).
4. A hidden code missed in two of three places of a 65,000-token prompt (5090), then the prompt floor (`5090-2027-01-01-prompts`).
5. The laptop's `room-test1` results. If good: `TIERLM_LEND_GIVE=1` and `TIERLM_APPS_MB=300` by default (Chad's decision).

## Waiting on Chad
- **Publish test 7** once it is built and tried. Until then, advice: don't pass test 6 on. Then the RX 9070 user's copied lines and `logs` folder.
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
On the 5080 PC: `C:\dev\referee\amd-igpu-build.bat`, then one Qwen4 chat (a short prompt and two long ones) on the built-in Radeon, once with each of choice 1's and 2's switches from `scripts/start-amd-test.bat`.
Read the text; the log must say `card: AMD's driver keeps at most 64 MB`. Then `scripts\check-cards.bat amd` and `scripts\package-preview-amd.bat 0.9.17-amd-test7`. Look through the zip and tell Chad. Publish nothing without his word.

Last session transcript: `.claude/transcripts/2027-01-01_23-51_fd51f54d.txt` (archive, search it, don't read it)
