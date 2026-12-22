# tierlm new engine: status

**As of Dec 22, 2026, 3:25 PM (Toronto), commit `fbffb23a` on `rebuild`.** Rewritten by `/handoff`. Rules, paths and lessons: `CLAUDE.md`. Plan and
process: `HANDOFF.md`. Each model's state: `rebuild/MODELS.md`.

## State

- Rechecked after a `/clear`, no code changed and the graphics card not used: the tree is clean, no build or test is running, and the IQ1 to IQ3
  speeds, accuracy and compile results below match their logs. Everything else here is carried over, unverified in that session.
- Branch `rebuild`, last commit before this file's own `fbffb23a` (Qwen4's IQ1 to IQ3 files). `build-gate-cu12.9` has it; the zips and
  `build-preview-portable` are older. Nothing since `aebc5764` is pushed.
- Last build Chad tested: `6b9e84b` (Dec 21 evening). His own preview still has that day's build; its server
  wasn't running at 3:22 PM Dec 22 (its window is still open, nothing answers on port 8041). Why it stopped isn't known; no crash is logged.
- On GitHub: pre-release `v0.9.13-preview1`, the RTX 50 zip built from `11ef0182` (Qwen4 only). The latest release is 0.9.12.
- **Built, not sent:** `dist\tierlm-0.9.13-preview2-windows-rtx50.zip` (630 MB, sha256 172424260bc04fc2...), Qwen4 and NemoChonk, for the
  5080 PC. In it Qwen4's IQ1 to IQ3 files still run on the old engine. The zip is on the 5090 PC; Chad is at the 5080 PC.
- The AMD tester zip (`dist\tierlm-0.9.13-preview1-windows-rx9070.zip`) was made this morning, before NemoChonk. It was sent to nobody
  and isn't on the GitHub page.

| What Chad asked for | Where it stands |
|---|---|
| The speed floor | **Not met in his test** (below). Through the API it is passed; he hasn't tested that build |
| NVIDIA and AMD | The engine compiles for every card in scope. The whole AMD app compiles for the RX 9070 family |
| GGUF and NVFP4 files | Two families reply on the new engine |
| No ggml | **Not met** |

| Part (where it lives: `HANDOFF.md`, section 1) | State |
|---|---|
| Referee | Works |
| Loading and placement | Works, on ggml's buffers |
| Our own file reader and tensor table | Written, not used by the app yet |
| Experts in RAM, and VRAM experts following the reply | In the app, on the new engine |
| RAM pool | In the app, NemoChonk only |
| Guessing | DFlash and MTP on the engine for Qwen4 |
| Prompt reading | Written for Qwen4, off |
| App: server, page, settings | Works |

**Done since `aebc5764` (Dec 22, 11:34 AM)**
- NemoChonk on the new engine, with experts across VRAM, RAM and SSD (`ee272b3c`), and the RAM pool for models bigger than VRAM and RAM
  together (`abaa2a98`). Preview 2 built.
- Chad's scope written down, `rebuild/MODELS.md` made from the loading code (`8d7280cd`, `b8f5451d`).
- Qwen4 rechecked after NemoChonk's changes, its first regular GGUF result, and `scripts\check-cards.bat` (`0fec07f4`).
- Qwen4's IQ1 to IQ3 files on the new engine, on the card and with experts in RAM (`fbffb23a`).
- These notes split into rules, state and process. Hooks save each session's transcript and start a new one with this file (`939d106f`, `3084c106`).

## Numbers

RTX 5090, 16-bit context memory, sampling on (temperature 1, top-k 20, top-p .95, min-p .05), unless a row says otherwise.

**Confirmed by Chad** (his chat page, Dec 21, 8:37 to 8:52 PM, Qwen4 NVFP4 with DFlash 2, 256K). These count for the floor.

| Reply | Tokens | tok/s | Words a check | ms a check |
|---|---|---|---|---|
| C++ `human` class | 9,820 | 494.4 | 4.6 | 9.3 |
| Voxel castle, second version, on a 22K chat | 10,920 | 453.1 | 4.4 | 9.7 |
| Voxel castle, first try | 15,252 | 440.9 | 4.1 | 9.3 |
| C++ `Nico` class | 10,374 | 423.0 | 3.8 | 9.0 |
| C++ `Nico` class, another run | 17,791 | 352.8 | 3.2 | 9.1 |
| Animated voxel castle | 22,126 | 297.9 | 2.6 | 8.7 |
| **Average of the six** | | **410** | | |
| Essay (not part of the floor) | 2,253 | 220.9 | 1.3 | 5.9 |

**Claude's measurements, Dec 22, not confirmed by Chad** (API, nothing drawn, so his chat page reads lower)

| Model and setup | Code, every run in order | Average | Essay |
|---|---|---|---|
| Qwen4 NVFP4, 256K, all on the card, DFlash 4 to 7, cost rule on, 2,048 tokens | 490 578 420 557 515 527 493 588 412 | **509** | 286 |
| The same, card limited to 15.3 GB, 64K, experts in RAM | 310 272 341 295 252 334 358 | **309** | 177 |
| NVFP4 all on the card again, after the IQ change, same settings | 425 519 441 544 495 558 | **497** | 263 |
| Qwen4 UD-IQ3_XXS, all on the card, 256K, same settings (old engine: 360, essay 196) | 426 442 360 533 482 531 | **462** | 256 |
| The same, card limited to 15.3 GB, 64K, experts in RAM | 344 371 300 388 403 432 | **373** | 215 |
| Qwen4 IQ3_S (ISTA-DASLab), all on the card, 256K (old engine: 338, essay 200) | 463 547 440 559 564 532 | **517** | 266 |
| The same, card limited to 15.3 GB, 64K, experts in RAM | 304 362 275 343 343 442 | **345** | 208 |
| NemoChonk UD-Q8_K_XL (58 GB), 64K, no guessing, 900 tokens | 103 103 101 105 | 102 with the essay | 97 |
| NemoChonk, the 5080 PC imitated (15.3 GB card, 23 GB RAM free, SSD), 64K, preview 2, 400 tokens | 45 54 44 | 46.5 with the essay | 44 |
| The same at 32K, RAM pool, learned experts (old engine: 42 50 46, essay 39, average 44) | 59 45 49 | 49 with the essay | 43 |

- Accuracy, perplexity new against old: Qwen4 NVFP4 2.808 / 2.818, Unsloth's UD-Q4_K_XL 2.824 / 2.819, UD-IQ3_XXS
  2.833 / 2.819, IQ3_S 2.866 / 2.874 (4,916 tokens); NemoChonk 3.080 / 3.080 (4,654 tokens). With experts in RAM the same to within 0.015.
- Both IQ files at temperature 0: the same text with guessing on and off, 3 prompts of 200 tokens each, all on the card.
- Qwen4: about 7.3 ms a check at 3.9 guesses; the chat page adds 0.8 to 0.9 ms (it draws 165 times a second). Words kept a check move
  the speed most: 78% of guesses are kept, and the text decides most of that.
- NemoChonk: about 10 ms a word on the full 5090; 19 to 23 imitating the 5080 PC, 8 to 11 of them waiting for the drive.
- Everything else: `rebuild/results/5090-2026-12-22`, `-nemochonk`, `-qwen4b` and `-qwen4-iq`, and the Dec 21 folders.

## In progress

- Finishing Qwen4: the IQ files are done, its spill to the SSD is left (the exact next step), then Flash-Next. Nothing is half-written: the tree is clean.
- NemoChonk waits for preview 2 to reach the 5080 PC.

## Next, in this order

1. Finish Qwen4 on the new engine (`HANDOFF.md`, phase 3): SSD spill, then Flash-Next. Needs only his go for the card.
2. With Chad's OK: push, and put preview 2 on the GitHub pre-release page for the 5080 PC.
3. **His test on the 5080:** NemoChonk UD-Q8_K_XL in `C:\tierlm\models\unsloth\NemoChonk-Nano-95B-A7B-Preview-GGUF`, 64K, 16-bit, guessing
   off, "Keep the busiest experts in VRAM" and "Let the VRAM experts follow the conversation" on. Wanted back: each reply's tok/s and
   the lines with `engine:`, `RAM pool:` and `error`. Preview 1 is in `C:\terilm-913-preview` there (his spelling).
4. His chat-page test of a current build, for the speed floor.

## Tried and failed

Nothing in the new engine failed this session. **The old engine is a dead end (Chad, Dec 22): leave it.** So that it isn't taken for a
new-engine bug: with DFlash and experts in RAM the old engine stops on "illegal memory access" (the Dec 21 server too). The standing list is in
`CLAUDE.md`, "Learned the hard way".

## Not tested

- **NemoChonk on the real 5080**, in the chat page, with long prompts, images, or a context past 5,000 tokens (its sparse attention is
  checked to 4,654). Its smaller files (IQ1 to Q4): their kernels compile, none has run.
- **Qwen4** in his chat page, and past 5,000 tokens, since NemoChonk went in. Its UD-Q8_K_XL and UD-IQ4_XS, Flash-Next, its MTP guessing
  on its own, and any spill of its experts to the SSD: no saved result on the new engine. UD-Q4_K_XL's speed: not timed. IQ1_S experts
  (no file here has them), and guessing on against off with experts in RAM: not checked.
- Free card memory: Qwen4 NVFP4 at 256K had 2.7 GB free where it had 7.2 before. Once there are learned experts for a file, its context
  memory is all taken at load and no longer grows (`!live` in `src/model/load.cpp`): read from the code, not tested apart, not fixed.
- **AMD and the RTX 20, 30 and 40:** compiled, nothing has run. No card but the 5090 has run any of the new engine.
- The Linux half of `DirectFile` (`mapped_file_posix.cpp`): not compiled. The CPU emulator tests (`make test`) need Linux: not run here.
- A drive read that stalls: a step waits up to 8 seconds, then fails with a message. Windows' own 2-second limit on the graphics driver
  was never hit in our tests.
- `rebuild/referee/nemochonk/acc.sh`: tidied from a working script, not run since. (`nc.py` was used today and works.)
- `/handoff` typed as a command: a session loads its commands when it starts, so the first run was done by hand from its file. The hooks
  fired in a real Claude Code session started from a script, not yet in the desktop app.
- The full `gate.bat` on any Dec 22 build. Speeds in Chad's chat page for anything after Dec 21.

## Open questions for Chad

- Push, and preview 2 on the GitHub pre-release page?
- The cost rule (`TIERLM_DRAFT_COST=1`, on in the zips): on by default?
- When does his own preview get the new build?
- Is "every 3rd frame" in "Screen drawing in a reply" smooth enough?
- The floor test's five-prompt minimum: right?

## Exact next step

Qwen4's spill to the SSD on the new engine. The `hp.nemochonk` checks for `cold_all` (line 2084) and `follow_file` (line 2897) in
`src/model/load.cpp` keep Qwen4 out of the RAM pool (`src/ram_pool.h`, used from `src/model_engine.cpp`). Let Qwen4 in, behind a switch, then
test with its UD-Q8_K_XL (62 GB, in `G:\Models\unsloth\Qwen4-35B-A3B`), the 5080 PC imitated as for NemoChonk (`rebuild/referee/nemochonk`: `ballast.py`,
`nc.py`): accuracy with `rebuild/referee/qwen4-acc.sh`, then speed. Its shared expert and DFlash guessing are what NemoChonk's pool never had to
handle. Then Flash-Next (78 to 120 GB). A new session needs his go before it uses the card.
The script that timed the IQ files (`speed.sh`, around `nc.py`) is not in the repo: its text is in `.claude/transcripts/2026-12-22_14-34_459b1dd7.txt`,
at 14:53:51.

Last session transcript: `.claude/transcripts/2026-12-22_15-21_12b88468.txt` (archive, do not read in full; search it only when STATUS.md lacks something)
