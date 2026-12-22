# tierlm new engine: status

**As of Dec 22, 2026, 4:15 PM (Toronto), commit `2d5ceee9` on `rebuild`.** Rewritten by `/handoff`. Rules, paths and lessons: `CLAUDE.md`. Plan and
process: `HANDOFF.md`. Each model's state: `rebuild/MODELS.md`.

## State

- Branch `rebuild`, last commit before this file's own `2d5ceee9` (Qwen4 across VRAM, RAM and SSD). `build-gate-cu12.9` has it; the zips
  and `build-preview-portable` are older. Chad asked on Dec 22 for a push to GitHub right after this handoff: `git status -sb` shows whether
  it went. The push doesn't publish preview 2.
- Last build Chad tested: `6b9e84b` (Dec 21 evening). His own preview still has that day's build; its server
  wasn't running at 3:22 PM Dec 22, and nothing was on port 8041 after 4 PM either. Why it stopped isn't known; no crash is logged.
- On GitHub: pre-release `v0.9.13-preview1`, the RTX 50 zip built from `11ef0182` (Qwen4 only). The latest release is 0.9.12.
- **Built, not sent:** `dist\tierlm-0.9.13-preview2-windows-rtx50.zip` (630 MB, sha256 172424260bc04fc2...), Qwen4 and NemoChonk, for the
  5080 PC. In it Qwen4's IQ1 to IQ3 files still run on the old engine, and Qwen4 has no SSD spill of its own. The zip is on the 5090 PC; Chad is at the 5080 PC.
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
| RAM pool | In the app, NemoChonk and Qwen4 |
| Guessing | DFlash and MTP on the engine for Qwen4 |
| Prompt reading | Written for Qwen4, off |
| App: server, page, settings | Works |

**Done since `aebc5764` (Dec 22, 11:34 AM)**
- NemoChonk on the new engine, with experts across VRAM, RAM and SSD (`ee272b3c`), and the RAM pool for models bigger than VRAM and RAM
  together (`abaa2a98`). Preview 2 built.
- Chad's scope written down, `rebuild/MODELS.md` made from the loading code (`8d7280cd`, `b8f5451d`).
- Qwen4 rechecked after NemoChonk's changes, its first regular GGUF result, and `scripts\check-cards.bat` (`0fec07f4`).
- Qwen4's IQ1 to IQ3 files on the new engine, on the card and with experts in RAM (`fbffb23a`).
- Qwen4 bigger than VRAM and RAM together, with DFlash (`2d5ceee9`). Chad's new wording of two scope rules is in `CLAUDE.md`.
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
| Qwen4 UD-Q8_K_XL (62 GB), the 5080 PC imitated (15.3 GB card, 23.9 GB RAM free, SSD), 64K, learned experts, 1,024 tokens | 131 167 115 133 | **136** | 90 |
| The same, no guessing | 109 122 95 111 | **109** | 97 |
| NVFP4 all on the card once more, after the SSD change, 256K | 572 608 | 590 (two runs) | 269 |
| NemoChonk UD-Q8_K_XL (58 GB), 64K, no guessing, 900 tokens | 103 103 101 105 | 102 with the essay | 97 |
| NemoChonk, the 5080 PC imitated (15.3 GB card, 23 GB RAM free, SSD), 64K, preview 2, 400 tokens | 45 54 44 | 46.5 with the essay | 44 |
| The same at 32K, RAM pool, learned experts (old engine: 42 50 46, essay 39, average 44) | 59 45 49 | 49 with the essay | 43 |
| That again after the SSD change for Qwen4 | 57 48 44 | 48 with the essay | 44 |

- Accuracy, perplexity new against old: Qwen4 NVFP4 2.808 / 2.818, Unsloth's UD-Q4_K_XL 2.824 / 2.819, UD-IQ3_XXS
  2.833 / 2.819, IQ3_S 2.866 / 2.874, UD-Q8_K_XL 2.826 / 2.832 and 2.820 with experts from the SSD (4,916 tokens); NemoChonk 3.080 / 3.080 (4,654 tokens). With experts in RAM the same to within 0.015.
- UD-Q8_K_XL with experts in RAM and on the SSD, held in place, temperature 0: the same 300 tokens with DFlash and without, one prompt.
  With experts moving, as in the app, the texts differ (rounding on the card and the processor; inferred).
- Both IQ files at temperature 0: the same text with guessing on and off, 3 prompts of 200 tokens each, all on the card.
- Qwen4: about 7.3 ms a check at 3.9 guesses; the chat page adds 0.8 to 0.9 ms (it draws 165 times a second). Words kept a check move
  the speed most: 78% of guesses are kept, and the text decides most of that.
- NemoChonk: about 10 ms a word on the full 5090; 19 to 23 imitating the 5080 PC, 8 to 11 of them waiting for the drive.
- Everything else: `rebuild/results/5090-2026-12-22`, `-nemochonk`, `-qwen4b`, `-qwen4-iq` and `-qwen4-ssd`, and the Dec 21 folders.

## In progress

- Finishing Qwen4: the IQ files and the spill to the SSD are done; Flash-Next is left (the exact next step). Nothing is half-written: the tree is clean.
- NemoChonk waits for preview 2 to reach the 5080 PC.

## Next, in this order

1. Finish Qwen4 on the new engine (`HANDOFF.md`, phase 3): Flash-Next. Needs only his go for the card.
2. With Chad's OK: put preview 2, or a newer one with Qwen4's SSD spill, on the GitHub pre-release page for the 5080 PC.
3. **His test on the 5080:** NemoChonk UD-Q8_K_XL in `C:\tierlm\models\unsloth\NemoChonk-Nano-95B-A7B-Preview-GGUF`, 64K, 16-bit, guessing
   off, "Keep the busiest experts in VRAM" and "Let the VRAM experts follow the conversation" on. Wanted back: each reply's tok/s and
   the lines with `engine:`, `RAM pool:` and `error`. Preview 1 is in `C:\terilm-913-preview` there (his spelling).
4. His chat-page test of a current build, for the speed floor.

## Tried and failed

- Qwen4 through the pool, first try: any prompt past 16 tokens failed ("the n-gram history is out of step"). Fixed. The accuracy test
  goes word by word and missed it: always send a chat prompt too.
- A small RAM pool (12.6 GB): 30 to 48 tok/s with DFlash, 45 to 65 without. Not a fair pair, not followed up.
- **The old engine is a dead end (Chad, Dec 22): leave it.** So that it isn't taken for a new-engine bug: with DFlash and experts in RAM it
  stops on "illegal memory access" (the Dec 21 server too). The standing list is in `CLAUDE.md`, "Learned the hard way".

## Not tested

- **NemoChonk on the real 5080**, in the chat page, with long prompts, images, or a context past 5,000 tokens (its sparse attention is
  checked to 4,654). Its smaller files (IQ1 to Q4): their kernels compile, none has run.
- **Qwen4** in his chat page, and past 5,000 tokens, since NemoChonk went in. Its UD-IQ4_XS, Flash-Next, and its MTP guessing
  on its own: no saved result on the new engine. UD-Q4_K_XL's speed: not timed. IQ1_S experts
  (no file here has them), and the RAM pool with Qwen4's NVFP4 or IQ files: not checked.
- **Qwen4's SSD spill** on the real 5080, in the chat page, with long prompts (read 16 tokens at a time, so slow by arithmetic; not timed),
  images, far less free RAM, or an old-engine speed to compare with. New to the model it gave 94 and 129 on code, 103 on the essay.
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

- Preview 2 on the GitHub pre-release page, or a new zip with Qwen4's SSD spill first?
- The cost rule (`TIERLM_DRAFT_COST=1`, on in the zips): on by default?
- When does his own preview get the new build?
- Is "every 3rd frame" in "Screen drawing in a reply" smooth enough?
- The floor test's five-prompt minimum: right?

## Exact next step

Qwen3.8 Flash-Next on the new engine (the same `qwen4exp` code as Qwen4; files in `G:\Models\unsloth\Qwen3.8-Flash-Next`: UD-IQ3_XXS 84 GB, Q4_K_M 119 GB).
Nothing of it has run there yet. First see whether `engine_make` in `src/model_engine.cpp` takes it (the log says `engine: replies run` or
why not). Then accuracy against the old engine with `rebuild/referee/qwen4-acc.sh` (`new16`, `old16`, and `pool` for the SSD), a chat prompt
past 16 tokens, and speed with `rebuild/referee/qwen4-speed.sh` (add its file to the list there). Q4_K_M is bigger than
this PC's VRAM and RAM together. A new session needs Chad's go before it uses the card.

Last session transcript: `.claude/transcripts/2026-12-22_15-25_2c50c967.txt` (archive, do not read in full; search it only when STATUS.md lacks something)
