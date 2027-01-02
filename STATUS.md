# tierlm: status

**As of Jan 2, 2027, 12:05 AM (Toronto), on `rebuild`.** Written on the 5080 PC. **The work moves to the 5090 PC** (Chad: he is not using it).

## Released
- **0.9.17 is "Latest"** (Dec 30; NVIDIA RTX 20 to 50). 0.9.12 stays up for AMD, Intel and PCs without a card.
- Pre-releases: `v0.9.17-amd-test6` (RX 9070 family, Jan 1; replaces test 5; run by nobody yet), `v0.9.17-room-test1` (Chad's laptop; no result yet).
- On `rebuild`, in no release yet: context memory that can't fit the card is refused before the load; the page shows a VRAM limit;
  the second attention kernel (NVIDIA); Nemotron files too big for VRAM and RAM read through the RAM pool; the AMD work below, all switched off.

## The goal, and where we are
Qwen4-35B-A3B NVFP4, 256K, f16, RTX 5090.

| | Goal (Basalt) | Chad's own chats | Claude's tests | Floor |
|---|---|---|---|---|
| Replies, code, tok/s | 675 | 637.4, 607.2, 689.5 | 683.8 (chat page) | 560: met; his five-prompt test has three |
| Prompts, tok/s | 28,000 | 18,262 and 18,572 (0.9.16) | 18,422, then 19,514 (API) | 20,000: not met |

## Current task
**AMD as fast as Keyhole.** No AMD tester and no `test5` log. The 5080 PC's built-in Radeon (gfx1036) is switched on and runs our AMD build: right text from Qwen4 (VRAM, RAM and the drive) and six
other families, the first AMD runs by us. Measured there: a launch costs AMD's driver 0.9 us, so launch counts are not the trouble; the driver's free memory does not see other programs, and Windows'
figure does count ROCm's memory. So the likely cause of the RX 9070 XT's 69 ms is the card filled past Windows' budget: cured by default on AMD, with small cures for copies and the kick.
**No card of its own has run it: no speed on an RX 9070 is known.** `rebuild/results/5080-2027-01-01-amd-rocm-read`; plan: `rebuild/plan/amd-speed.md`.
Test 6 is published as a pre-release; Chad passes the link to the RX 9070 user when he is back.

## Next, in this order
1. **On the 5090 PC: every model on `G:\Models` on its processor's built-in Radeon** (Chad, Jan 2). See "Exact next step".
2. **Test 6's result from an RX 9070**, when it comes. Then by what it says (`amd-speed.md`).
3. **Muse Glimmer 1.5 30B**, a new family: nothing written yet (`rebuild/plan/muse-glimmer.md`).
4. A hidden code missed in two of three places of a 65,000-token prompt (5090), then the prompt floor (`5090-2027-01-01-prompts`).
5. The laptop's `room-test1` results. If good: `TIERLM_LEND_GIVE=1` and `TIERLM_APPS_MB=300` by default (Chad's decision).
6. On the 5090, 8-bit against 16-bit context memory on the same long prompt (`5090-2026-12-30-chad-0.9.17-q8`).

## Waiting on Chad
- **Test 6:** the RX 9070 user's copied lines, Task Manager numbers and `logs` folder, once Chad has passed him the link.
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
On the 5090 PC (Chad said it is free; its card still needs his word the first time each day, and his preview is not restarted without it):
1. `git pull --ff-only`. Which built-in Radeon is there: `Get-PnpDevice -Class Display`. If it is switched off, `Enable-PnpDevice` from an elevated PowerShell (Windows asks Chad on screen).
2. ROCm is needed there to build and run: is `C:\rocm-sdk` present? If not, `scripts\install-rocm.bat` is a download: ask Chad first, with its size. Then `hipInfo` must list the Radeon and its `gfx` name.
3. Build the AMD app for that name: the 5080's `C:\dev\referee\amd-igpu-build.bat` is not on GitHub; it is `check-cards.bat`'s `:amdconf` with that one name in `TIERLM_Q4X_HIP_ARCHS`,
   `AMDGPU_TARGETS`, `GPU_TARGETS` and `CMAKE_HIP_ARCHITECTURES`, folder `build-amd-igpu`, target `tierlm-server`. `rebuild\referee\amd-probe\build.bat <gfx name>` first: it is quick and says the driver works.
4. Every model on `G:\Models`, one at a time, small to large: `rebuild/referee/ab.py` with that program (ROCm's `bin` in the PATH, an `AB_WORK` of its own), 128K f16 or the most the Radeon holds (say which),
   `--temp 0 --prompts sum,long`. `every-model.py` is too long for a built-in Radeon as it is (800-token replies, 30,000-token prompts). Its memory is the PC's RAM: watch the RAM, one model at a time.
   Record per family in a `5090-2027-01-02-amd-igpu` folder; `MODELS.md`'s "Tested, AMD" only for a family whose own test ran.
On the 5080 PC the built-in Radeon is left switched on; a run of this PC's models on it at 128K was stopped at its first model, nothing lost.

Last session transcript: `.claude/transcripts/2027-01-01_21-09_aff801d9.txt` (archive, search it, don't read it)
