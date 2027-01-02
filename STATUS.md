# tierlm: status

**As of Jan 1, 2027, 11:00 PM (Toronto), on `rebuild`.** Written on the 5080 PC.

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
**AMD as fast as Keyhole.** There is no AMD tester and no `test5` log: the work goes by AMD's own driver code (ROCm is open; `C:\dev\rocm-read`) and the 5080 making AMD's choices.
Found there, run on no Radeon: on Windows the driver's free memory is the card less what tierlm itself holds, so a load filled the card past Windows' budget and part of the model ran from
RAM over the bus (the likely main cause of the 69 ms); a recorded list is built anew at every replay; our kick made the runtime wait; copies stopped the card. Cured on AMD by default, each
with a switch (`aa0ddad`). Numbers and the source lines: `rebuild/results/5080-2027-01-01-amd-rocm-read`; plan: `rebuild/plan/amd-speed.md`.
The test 6 zip is built (`dist\tierlm-0.9.17-amd-test6-windows-rx9070.zip`), starts, and holds nothing private. Not published.

## Next, in this order
1. **A real AMD device here** (Chad's decision): the 5080 PC's built-in Radeon is in ROCm's list (gfx1036) but switched off in Windows, with a 2024 driver. Switched on with a current driver,
   the driver path could be measured on this PC. Until a Radeon has run the cures, nothing on AMD counts as fast.
2. Fewer launches a check on AMD still (`amd-speed.md`, "Order of work" 3), then the share of expert work from VRAM.
3. **Muse Glimmer 1.5 30B**, a new family: nothing written yet (`rebuild/plan/muse-glimmer.md`).
4. A hidden code missed in two of three places of a 65,000-token prompt (5090), then the prompt floor (`5090-2027-01-01-prompts`).
5. The laptop's `room-test1` results. If good: `TIERLM_LEND_GIVE=1` and `TIERLM_APPS_MB=300` by default (Chad's decision).
6. On the 5090, 8-bit against 16-bit context memory on the same long prompt (`5090-2026-12-30-chad-0.9.17-q8`).

## Waiting on Chad
- **Test 6:** his word to publish the zip, and whether to switch on the 5080 PC's built-in Radeon with a current AMD driver, to measure there.
- **His laptop, `room-test1`:** four copied lines (1 quiet, 1 busy, 2 quiet, 2 busy) and both logs.
- The next release: when, and with what? Update his preview on the 5090?
- DeepSeek V4's prompt reader on by default? VRAM experts following by default when a model spills to the SSD?
- The floor test: is five prompts the minimum, and do replies with thinking on count?
- Tom Heiber's four pull requests (`rebuild/plan/PRS.md`): close with thanks, or ask for them on the new engine?
- The 4060 Ti 8 GB user: the same on 0.9.17 or `room-test1`, with the log.

## Known faults
- **AMD: a check took about 69 ms at 256K q8_0 on an RX 9070 XT with test 5** (Keyhole: 10 to 12), and short prompts read at 138 to 177 tok/s. Likely cause found and cured in the code; run on no Radeon.
- With an SSD folder chosen, a model that spills to the SSD is copied there again for every new split. Fixed for Nemotron only, not yet run.
- `TIERLM_Q4X_PICKS=0` also stops VRAM experts following the reply: don't tell a user to set it.
- 0.9.17: a live length change with part of the context in RAM can stop replies until the model is loaded again (fixed on `rebuild`).
- Three Qwen4 chats at once in 8-bit: the new attention kernel alone was slower (5080); whole replies not timed.
- Unverified: two chats at once can change the first round's text; GLM-4.7-Flash answers one 343-token question wrongly;
  Qwen4 NVFP4 with 2 connections doesn't load held to 8 GB.

## Exact next step
Ask Chad the two questions under "Waiting on Chad" (test 6). With his yes for the built-in Radeon: switch it on, install AMD's current driver, run `hipInfo`, and if it shows the device, add gfx1036 to a
test build and run `TIERLM_Q4X_PROBE=1` with a small model. Without it: "Order of work" 3 in `amd-speed.md`.

Last session transcript: `.claude/transcripts/2027-01-01_21-09_aff801d9.txt` (archive, search it, don't read it)
