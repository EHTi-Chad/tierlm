# tierlm: status

**As of Jan 2, 2027, 10:00 AM (Toronto), on `rebuild`.** Written on the 5080 PC. Chad is using the 5090 PC: nothing runs there.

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
**Test 7 for the RX 9070 user is built and zipped, not published.** The aim is AMD at 300 tok/s and more, as Keyhole; on paper our list ends at 180 to 280 (`5090-2027-01-02-amd-speed-hunt`, ranked).
On the 5080 PC's built-in Radeon Qwen4 UD-Q4_K_M at 128K f16 wrote right text with choice 1's and choice 2's switches (a short prompt and two long ones each), and the log names the 64 MB limit.
The cure's effect can't show there: a built-in Radeon reads every long prompt 16 tokens at a time. **No RX 9070 has run it.** `rebuild/results/5080-2027-01-02-amd-test7`.
The zip: `dist\tierlm-0.9.17-amd-test7-windows-rx9070.zip` on the 5080 PC (273 MB).

## Next, in this order
1. **Test 7** published, at Chad's word.
2. A log line saying which router and which Q8_0 kernel ran (today only the log's file name tells the choice). Then the items of the list a built-in Radeon can prove: unread map writes, lane exchanges, single reads, late n-gram rows.
3. **Muse Glimmer 1.5 30B**, a new family: nothing written yet (`rebuild/plan/muse-glimmer.md`).
4. A hidden code missed in two of three places of a 65,000-token prompt (5090), then the prompt floor (`5090-2027-01-01-prompts`).
5. The laptop's `room-test1` results. If good: `TIERLM_LEND_GIVE=1` and `TIERLM_APPS_MB=300` by default (Chad's decision).

## Waiting on Chad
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
On the 5080 PC, at Chad's word only: publish `dist\tierlm-0.9.17-amd-test7-windows-rx9070.zip` as the pre-release `v0.9.17-amd-test7` (as test 6 was), and push `rebuild`.
Without his word: item 2 of "Next" (a log line for the router and the Q8_0 kernel in `q4x_engine.cu`, run on the built-in Radeon with `C:\dev\referee\amd-igpu-build.bat`); a zip built after it would be a new test 7.

Last session transcript: `.claude/transcripts/2027-01-01_23-51_fd51f54d.txt` (archive, search it, don't read it)
