# tierlm: status

**As of Jan 1, 2027, 10:00 PM (Toronto), on `rebuild`.** Written on the 5080 PC.

## Released
- **0.9.17 is "Latest"** (Dec 30; NVIDIA RTX 20 to 50). 0.9.12 stays up for AMD, Intel and PCs without a card.
- Pre-releases: `v0.9.17-amd-test5` (RX 9070 family), `v0.9.17-room-test1` (Chad's laptop; no result yet).
- On `rebuild`, in no release yet: context memory that can't fit the card is refused before the load; the page shows a VRAM limit;
  the second attention kernel (NVIDIA); Nemotron files too big for VRAM and RAM read through the RAM pool; the AMD work below, all switched off.

## The goal, and where we are
Qwen4-35B-A3B NVFP4, 256K, f16, RTX 5090.

| | Goal (Basalt) | Chad's own chats | Claude's tests | Floor |
|---|---|---|---|---|
| Replies, code, tok/s | 675 | 637.4, 607.2, 689.5 | 683.8 (chat page) | 560: met; his five-prompt test has three |
| Prompts, tok/s | 28,000 | 18,262 and 18,572 (0.9.16) | 18,422, then 19,514 (API) | 20,000: not met |

## Current task
**AMD as fast as Keyhole.** One pass of ours and of Keyhole's is about the same work, and AMD's choices run as fast at 256K q8_0 as at 128K f16 on the 5080,
so the Radeon's slow check is not in the plan: the likely causes are what a launch costs through ROCm, the card's memory over its edge, or the wait for the
processor's experts. A test 6 start file measures all of it and tries cures, switched off everywhere else. Plan: `rebuild/plan/amd-speed.md`; numbers: `rebuild/results/5080-2027-01-01-amd-pass`.

## Next, in this order
1. **The test 6 zip**, then the tester's log, then the cure it points to (`amd-speed.md`, "Order of work").
2. **Muse Glimmer 1.5 30B**, a new family: nothing written yet (`rebuild/plan/muse-glimmer.md`).
3. A hidden code missed in two of three places of a 65,000-token prompt (5090), then the prompt floor (`5090-2027-01-01-prompts`).
4. The laptop's `room-test1` results. If good: `TIERLM_LEND_GIVE=1` and `TIERLM_APPS_MB=300` by default (Chad's decision).
5. On the 5090, 8-bit against 16-bit context memory on the same long prompt (`5090-2026-12-30-chad-0.9.17-q8`).

## Waiting on Chad
- **Test 6:** his word to publish the zip once it is built, and to pass it to the 9070 tester.
- **The AMD user, test 5:** the `logs` folder if he still has it, and whether the text reads right.
- **His laptop, `room-test1`:** four copied lines (1 quiet, 1 busy, 2 quiet, 2 busy) and both logs.
- The next release: when, and with what? Update his preview on the 5090?
- DeepSeek V4's prompt reader on by default? VRAM experts following by default when a model spills to the SSD?
- The floor test: is five prompts the minimum, and do replies with thinking on count?
- Tom Heiber's four pull requests (`rebuild/plan/PRS.md`): close with thanks, or ask for them on the new engine?
- The 4060 Ti 8 GB user: the same on 0.9.17 or `room-test1`, with the log.

## Known faults
- **AMD: a check takes about 69 ms at 256K q8_0 on an RX 9070 XT** (Keyhole: 10 to 12), and short prompts read at 138 to 177 tok/s. Cause not known.
- With an SSD folder chosen, a model that spills to the SSD is copied there again for every new split. Fixed for Nemotron only, not yet run.
- `TIERLM_Q4X_PICKS=0` also stops VRAM experts following the reply: don't tell a user to set it.
- 0.9.17: a live length change with part of the context in RAM can stop replies until the model is loaded again (fixed on `rebuild`).
- Three Qwen4 chats at once in 8-bit: the new attention kernel alone was slower (5080); whole replies not timed.
- Unverified: two chats at once can change the first round's text; GLM-4.7-Flash answers one 343-token question wrongly;
  Qwen4 NVFP4 with 2 connections doesn't load held to 8 GB.

## Exact next step
On the 5080 PC: run `scripts\check-cards.bat amd`, then `nvidia`. The last change (`TIERLM_Q4X_SHARED_SPLIT`) was compiled for RTX 50 only and run there with AMD's choices; the AMD
compile of it was stopped half way. If both pass: `scripts\package-preview-amd.bat 0.9.17-amd-test6`, unpack the zip in a new folder, check that it starts and that nothing
private is in it, and tell Chad it is ready. Don't publish it without his word.

Last session transcript: `.claude/transcripts/2027-01-01_21-09_aff801d9.txt` (archive, search it, don't read it)
