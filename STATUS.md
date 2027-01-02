# tierlm: status

**As of Jan 1, 2027, 9:30 PM (Toronto), on `rebuild`.** Written on the 5090 PC; the work goes on at the 5080 PC.

## Released
- **0.9.17 is "Latest"** (Dec 30; NVIDIA RTX 20 to 50). 0.9.12 stays up for AMD, Intel and PCs without a card.
- Pre-releases: `v0.9.17-amd-test5` (RX 9070 family; first result below), `v0.9.17-room-test1` (Chad's laptop; no result yet).
- On `rebuild`, in no release yet: context memory that can't fit the card is refused before the load; the page shows a VRAM limit;
  the second attention kernel (NVIDIA); Nemotron files too big for VRAM and RAM read through the RAM pool.

## The goal, and where we are
Qwen4-35B-A3B NVFP4, 256K, f16, RTX 5090.

| | Goal (Basalt) | Chad's own chats | Claude's tests | Floor |
|---|---|---|---|---|
| Replies, code, tok/s | 675 | 637.4, 607.2, 689.5 | 683.8 (chat page) | 560: met; his five-prompt test has three |
| Prompts, tok/s | 28,000 | 18,262 and 18,572 (0.9.16) | 18,422, then 19,514 (API) | 20,000: not met |

## Current task
**AMD as fast as Keyhole**, on the 5080 PC. On the same RX 9070 XT PC with the same file, Keyhole wrote 330 to 373 tok/s and ours 47.5, with about as many
guesses kept: our check takes six to seven times as long. Plan, and where to read: `rebuild/plan/amd-speed.md`.

## Next, in this order
1. **Muse Glimmer 1.5 30B**, a new family: Chad's file is `Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS.gguf` (12.6 GB, ISTA-DASLab). Nothing written yet: `rebuild/plan/muse-glimmer.md`.
2. **A hidden code missed in two of three places** of a 65,000-token prompt (5090): an unclear question or a fault, not settled.
   Then the prompt floor: a fix is written, off, never run (`TIERLM_Q4X_HOST_FAST=1`). `5090-2027-01-01-prompts`.
3. The laptop's `room-test1` results. If good: `TIERLM_LEND_GIVE=1` and `TIERLM_APPS_MB=300` by default (Chad's decision).
4. On the 5090, 8-bit against 16-bit context memory on the same long prompt (`5090-2026-12-30-chad-0.9.17-q8`).

## Waiting on Chad
- **The AMD user:** which start choice, the `logs` folder, does the text read right, the same at 128K f16.
- **His laptop, `room-test1`:** four copied lines (1 quiet, 1 busy, 2 quiet, 2 busy) and both logs.
- The next release: when, and with what? Update his preview on the 5090?
- DeepSeek V4's prompt reader on by default? VRAM experts following by default when a model spills to the SSD?
- The floor test: is five prompts the minimum, and do replies with thinking on count?
- Tom Heiber's four pull requests (`rebuild/plan/PRS.md`): close with thanks, or ask for them on the new engine?
- The 4060 Ti 8 GB user: the same on 0.9.17 or `room-test1`, with the log.

## Known faults
- **AMD: short prompts read at 138 to 177 tok/s.** Likely cause, not proven: experts copied from ordinary RAM.
- With an SSD folder chosen, a model that spills to the SSD is copied there again for every new split. Fixed for Nemotron only, not yet run.
- `TIERLM_Q4X_PICKS=0` also stops VRAM experts following the reply: don't tell a user to set it.
- 0.9.17: a live length change with part of the context in RAM can stop replies until the model is loaded again (fixed on `rebuild`).
- Three Qwen4 chats at once in 8-bit: the new attention kernel alone was slower (5080); whole replies not timed.
- Unverified: two chats at once can change the first round's text; GLM-4.7-Flash answers one 343-token question wrongly;
  Qwen4 NVFP4 with 2 connections doesn't load held to 8 GB.

## Exact next step
On the 5080 PC: pull `rebuild`, read `rebuild/plan/amd-speed.md`, and get Keyhole's source into a folder outside the repo, to read only. Follow one check of Qwen4 through its
code and ours (the AMD choices), step by step, and list the launches, waits and copies of each. That list says what to write first. The tester's log, when it comes, goes before it.

Last session transcript: `.claude/transcripts/2027-01-01_00-11_87def20e.txt` (archive, search it, don't read it)
