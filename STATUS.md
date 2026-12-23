# tierlm new engine: status

**As of Dec 22, 2026, 8:03 PM (Toronto), commit `dfbaf452` on `rebuild`.** Rewritten by `/handoff`. Rules, paths and lessons: `CLAUDE.md`. Plan and
process: `HANDOFF.md`. Each model's state: `rebuild/MODELS.md`.

## State

- Branch `rebuild`, last commit before this file's own `dfbaf452` (Flash-Next). Chad asked for a push at 8 PM: `git status -sb` shows whether it went.
  `build-gate-cu12.9` has the code; the zips and `build-preview-portable` are older.
- Last build Chad tested: `61e0f985` (Dec 22, 8:12 to 8:33 PM). His preview has `975991bd` since 9:55 PM, not tested by him (`61e0f985` beside it).
- On GitHub: pre-release `v0.9.13-preview1`, the RTX 50 zip built from `11ef0182` (Qwen4 only). The latest release is 0.9.12.
- **Built, not sent:** `dist\tierlm-0.9.13-preview2-windows-rtx50.zip` (630 MB, sha256 172424260bc04fc2...), Qwen4 and NemoChonk, for the
  5080 PC. In it Qwen4's IQ1 to IQ3 files still run on the old engine, and Qwen4 has no SSD spill of its own. The zip is on the 5090 PC.
- The AMD tester zip (`dist\tierlm-0.9.13-preview1-windows-rx9070.zip`) is from Dec 22 morning, before NemoChonk. Sent to nobody.

| What Chad asked for | Where it stands |
|---|---|
| The speed floor | **Not met in his test** (below). Through the API it is passed; he hasn't tested that build |
| NVIDIA and AMD | The engine compiles for every card in scope. The whole AMD app compiles for the RX 9070 family |
| GGUF and NVFP4 files | Two families reply on the new engine; Flash-Next runs there, not yet proven right |
| No ggml, and every model better than on the old engine (only a number to beat, then deleted) | **Not met** |
| ALL settings in the panel on the new engine, every KV cache option included (Dec 22) | **Not met:** only `f16` so far, one card, one connection, no CPU only. To do, not started (`HANDOFF.md`, phase 3) |

| Part (where it lives: `HANDOFF.md`, section 1) | State |
|---|---|
| Referee | Works |
| Loading and placement | Works, on ggml's buffers |
| Our own file reader and tensor table | Written, not used by the app yet |
| Experts in RAM, and VRAM experts following the reply | In the app, on the new engine |
| RAM pool | In the app, NemoChonk, Qwen4 and Flash-Next |
| Guessing | DFlash and MTP on the engine for Qwen4 |
| Prompt reading | Written for Qwen4, off |
| App: server, page, settings | Works |

**Done on Dec 22**
- NemoChonk and Qwen4 on the new engine across VRAM, RAM and SSD (`ee272b3c`, `abaa2a98`, `2d5ceee9`), Qwen4's IQ1 to IQ3 files (`fbffb23a`).
- Flash-Next, both files, runs on the new engine; Q4_K_M from VRAM, RAM and SSD (`dfbaf452`).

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
| Dec 22 evening, `61e0f985`, two short replies in long chats (not part of the floor): after 68,689 tokens, 2 guesses, cost rule off, 1,228 new tokens read at 389 tok/s / after 35,087 tokens, 4 guesses, cost rule on, 1,108 read at 694 | 483 / 381 | 234.2 / 282.3 | 2.0 / 2.6 | 8.5 / 9.2 (worked out) |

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
- Flash-Next, perplexity old / new, no speed measured: UD-IQ3_XXS on five fresh passages 4.973 / 5.252, 9 of 10 stretches the same, one 5.00 /
  8.11. One long text (4,916 tokens): 4.790 / 8.507 with the whole card, 4.816 / 5.008 limited to 22 GB; first 2,048 at 26 GB 5.17 / 9.55, at 18 GB
  7.18 / 6.52. Q4_K_M, 3,000 tokens: 5.796 / 7.436. All runs: `rebuild/results/5090-2026-12-22-flash-next`.
- UD-Q8_K_XL with experts in RAM and on the SSD, held in place, temperature 0: the same 300 tokens with DFlash and without, one prompt.
  With experts moving, as in the app, the texts differ (rounding on the card and the processor; inferred).
- Both IQ files at temperature 0: the same text with guessing on and off, 3 prompts of 200 tokens each, all on the card.
- Qwen4: about 7.3 ms a check at 3.9 guesses; the chat page adds 0.8 to 0.9 ms (it draws 165 times a second). Words kept a check move
  the speed most: 78% of guesses are kept, and the text decides most of that.
- NemoChonk: about 10 ms a word on the full 5090; 19 to 23 imitating the 5080 PC, 8 to 11 of them waiting for the drive.
- Everything else: `rebuild/results/5090-2026-12-22`, `-nemochonk`, `-qwen4b`, `-qwen4-iq` and `-qwen4-ssd`, and the Dec 21 folders.

## In progress

- Flash-Next: it runs, every card compiles; its accuracy after about 500 words isn't settled (the exact next step). Nothing is half-written.
- Stopped at Chad's word: he is using the 5090 PC. **Ask before using the card again.**
- NemoChonk waits for preview 2 to reach the 5080 PC.

## Next, in this order

1. Flash-Next right on the new engine, then faster than the old one (`HANDOFF.md`, phase 3). Needs his go for the card.
2. With Chad's OK: put preview 2, or a newer one with Qwen4's SSD spill, on the GitHub pre-release page for the 5080 PC.
3. **His test on the 5080:** NemoChonk UD-Q8_K_XL in `C:\tierlm\models\unsloth\NemoChonk-Nano-95B-A7B-Preview-GGUF`, 64K, 16-bit, guessing
   off, "Keep the busiest experts in VRAM" and "Let the VRAM experts follow the conversation" on. Wanted back: each reply's tok/s and
   the lines with `engine:`, `RAM pool:` and `error`. Preview 1 is in `C:\terilm-913-preview` there (his spelling).
4. His chat-page test of a current build, for the speed floor.

## Tried and failed

- Flash-Next's worse stretches: not the 8-bit inputs, not one wrong expert, not a sudden bad write to the DeltaNet memory, not the optional fast
  paths. Each was my explanation for a while, and a test ruled it out. A single long text also misled me.
- **The old engine is a dead end (Chad, Dec 22): leave it.** So that it isn't taken for a new-engine bug: with DFlash and experts in RAM it
  stops on "illegal memory access" (the Dec 21 server too). The standing list is in `CLAUDE.md`, "Learned the hard way".

## Not tested

- **NemoChonk on the real 5080**, in the chat page, with long prompts, images, or a context past 5,000 tokens (its sparse attention is
  checked to 4,654). Its smaller files (IQ1 to Q4): their kernels compile, none has run.
- **Flash-Next:** speed, a chat reply read by a person, a prompt past 16 tokens (its windows through the pool), its MTP file, images, more than
  4,916 tokens, the 5080 PC imitated, and an old-engine speed to beat. The `fn3`, `fn4` and `big` settings of `qwen4-speed.sh`: never run.
- **Qwen4 and NemoChonk since the Flash-Next change:** not rerun. The change is for matrices kept as floats, which I expect their files don't
  use there once `bf16_q8` is on: unverified.
- **Qwen4** in his chat page, and past 5,000 tokens, since NemoChonk went in. Its UD-IQ4_XS and its MTP guessing on its own: no saved result
  on the new engine. UD-Q4_K_XL's speed: not timed. IQ1_S experts, and the RAM pool with its NVFP4 or IQ files: not checked.
- **Qwen4's SSD spill** on the real 5080, in the chat page, with long prompts (read 16 tokens at a time, so slow by arithmetic; not timed),
  images, far less free RAM, or an old-engine speed to compare with. New to the model it gave 94 and 129 on code, 103 on the essay.
- Free card memory: Qwen4 NVFP4 at 256K had 2.7 GB free where it had 7.2 before. Once there are learned experts for a file, its context
  memory is all taken at load and no longer grows (`!live` in `src/model/load.cpp`): read from the code, not tested apart, not fixed.
- **AMD and the RTX 20, 30 and 40:** compiled, nothing has run. No card but the 5090 has run any of the new engine.
- The Linux half of `DirectFile` (`mapped_file_posix.cpp`): not compiled. The CPU emulator tests (`make test`) need Linux: not run here.
- A drive read that stalls: a step waits up to 8 seconds, then fails with a message. Windows' own 2-second limit on the graphics driver
  was never hit in our tests.
- `rebuild/referee/nemochonk/acc.sh`: tidied from a working script, not run since. (`nc.py` was used today and works.)
- The full `gate.bat` on any Dec 22 build. Speeds in Chad's chat page for anything after Dec 21.

## Open questions for Chad

- Preview 2 on the GitHub pre-release page, or a new zip with Qwen4's SSD spill first?
- The cost rule (`TIERLM_DRAFT_COST=1`, on in the zips): on by default?
- `CLAUDE.md` still says the old engine catches what the new one can't do while a family moves. Models not moved yet run only there. Keep that line?
- When does his own preview get the new build?
- Is "every 3rd frame" in "Screen drawing in a reply" smooth enough?
- The floor test's five-prompt minimum: right?

## Exact next step

Settle Flash-Next's accuracy (`G:\Models\unsloth\Qwen3.8-Flash-Next`). Without the card: write 8 or more fresh test texts of about 1,000 words
(code, prose, chat), since one text has misled us. With Chad's go for the card: run both engines over them with `TIERLM_STEP_RESET=1024` at two or
three `TIERLM_VRAM_MB` limits, UD-IQ3_XXS first. If the new engine still loses more stretches, start from the one known spot (`text.txt`, words 480 to
700, whole card) and compare DeltaNet memories with `TIERLM_SAVE_AT`; layers 18, 21 and 24 come out 0.5 to 0.7% large. Also find why Q4_K_M scores
worse than the 3-bit file on both engines: something they share may be wrong. Then a chat prompt past 16 tokens, and speed against the old engine's.

Last session transcript: `.claude/transcripts/2026-12-22_16-16_b0c4238b.txt` (archive, do not read in full; search it only when STATUS.md lacks something)
