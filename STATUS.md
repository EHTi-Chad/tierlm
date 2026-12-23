# tierlm new engine: status

**As of Dec 23, 2026, 12:30 PM (Toronto), commit `6e242bf4` on `rebuild`** plus a commit of notes and packaging scripts. Rules, paths and lessons: `CLAUDE.md`. Plan and
process: `HANDOFF.md`. Each model's state: `rebuild/MODELS.md`.

## State

- Branch `rebuild`, pushed up to `6e242bf4` (Gemma 4), with `third_party/ggml` at `25027816` (its branch `tierlm`, pushed). Not pushed: the commit after it (preview 4's packaging scripts, this file). `build-gate-cu12.9` has all of it.
- Last build Chad tested: `71e3a34f` (Dec 22, 11:40 to 11:52 PM). His preview runs `840fc5f2`'s build since Dec 23, 10:29 AM (all of that day's work but Gemma 4). Older servers are beside it (`4c5b9ef4`, `71e3a34f`, `975991bd`, `61e0f985`, Dec 21's). Its start file has the guess rule on.
- On GitHub, all pre-releases, the latest release is 0.9.12: **preview 4** (`v0.9.13-preview4`, engine code of `6e242bf4`): one zip for RTX 20 to 50 (sha256 59e58e51...) and one for the RX 9070 family (61de00eb...), for testers with a 4060 Ti and a 9070 XT. Preview 3: the same code, RTX 50 only. Preview 1: Qwen4 only.
- Preview 2 was never sent; preview 3 and 4 replace it. The zips and their unpacked test copies: `dist`, `C:\dev\referee\preview3-test` and `preview4-test`.

| What Chad asked for | Where it stands |
|---|---|
| The speed floor | **Not met in his test**: 370 on Dec 22 with thinking on, 410 on Dec 21 (below). Through the API usually passed; on his own web page prompt 454 on average |
| NVIDIA and AMD | The engine compiles for every card in scope. The whole AMD app compiles for the RX 9070 family |
| GGUF and NVFP4 files | Seven families reply on the new engine: Qwen4, NemoChonk, Flash-Next (no speed yet), Qwen3.6, Qwen3.8, gpt-oss, Gemma 4 |
| No ggml, and every model better than on the old engine (only a number to beat, then deleted) | **Not met** |
| ALL settings in the panel on the new engine, every KV cache option included (Dec 22) | **Not met.** KV cache types: done. Several cards, several connections, CPU only: old engine. 3 of 41 checked |

| Part (where it lives: `HANDOFF.md`, section 1) | State |
|---|---|
| Referee | Works |
| Loading and placement | Works, on ggml's buffers |
| Our own file reader and tensor table | Written, not used by the app yet |
| Experts in RAM, and VRAM experts following the reply | In the app, on the new engine |
| RAM pool | In the app, NemoChonk, Qwen4, Flash-Next, Qwen3.6 and gpt-oss |
| Guessing | DFlash and MTP on the engine for Qwen4, MTP for NemoChonk and Qwen3.8 (its block on the card) |
| Prompt reading | Qwen4: up to 256 new tokens and pictures on the engine; longer ones on ggml (our reader is written, off) |
| App: server, page, settings | Works |

**Done on Dec 22 and 23**
- Flash-Next, both files, on the new engine (`dfbaf452`); every KV cache type (`d9a2e9b4`); right word positions after pictures, pictures and short prompts read by the engine (`975991bd`); the guess rule's timings (`71e3a34f`); a load or "Find the fastest settings" keeps the thinking setting (`92278166`). Dec 23: the crash with NemoChonk's long prompts (`4c5b9ef4`, `5090-2026-12-23-lend-crash`); its MTP block (`945fbfc8`); Qwen3.6 and Qwen3.8, spills included (`ce89d36b`, `971f7f74`); gpt-oss 20b and 120b (`840fc5f2`). Gemma 4 26B and E4B (`6e242bf4`, `5090-2026-12-23-gemma4`).

## Numbers

RTX 5090, 16-bit context memory, sampling on (temperature 1, top-k 20, top-p .95, min-p .05), unless a row says otherwise.

**Confirmed by Chad** (his chat page, Qwen4 NVFP4 with DFlash 2, 256K; the first six Dec 21, 8:37 to 8:52 PM). Thinking: its share of the reply's text.

| Reply | Tokens | tok/s | Words a check | ms a check |
|---|---|---|---|---|
| C++ `human` class, no thinking | 9,820 | 494.4 | 4.6 | 9.3 |
| Voxel castle, second version, on a 22K chat, 12% thinking | 10,920 | 453.1 | 4.4 | 9.7 |
| Voxel castle, first try, no thinking | 15,252 | 440.9 | 4.1 | 9.3 |
| C++ `Nico` class, no thinking | 10,374 | 423.0 | 3.8 | 9.0 |
| C++ `Nico` class, another run, 58% thinking | 17,791 | 352.8 | 3.2 | 9.1 |
| Animated voxel castle, 60% thinking | 22,126 | 297.9 | 2.6 | 8.7 |
| **Average of the six** (the four with little or no thinking: 453) | | **410** | | |
| **Dec 22, 11:40 PM, `71e3a34f`, thinking Low:** `human`, 15% thinking | 9,983 | 407.9 | 3.8 | 9.4 |
| `Nico`, 20% / castle, 62% (**average of the three: 370**) (`-chat-thinking`) | 4,450 / 12,191 | 397.6 / 304.3 | 3.6 / 2.4 | 9.0 / 8.0 |
| Essay (not part of the floor) | 2,253 | 220.9 | 1.3 | 5.9 |
| Dec 22 evening, `61e0f985`, with thinking and tools (not a floor test): web page job, 2 guesses, rule off, largest replies / all of it | 21,768, 29,536 / 57,991 | 366.5, 344.2 / 337 | 3.3, 3.3 | 9.0, 9.6 |
| The same evening: voxel job, 4 guesses, rule on, largest reply / all of it | 15,673 / 25,868 | 306.6 / 289 | 2.6 | 8.5 |

**Claude's measurements, Dec 22 and 23, not confirmed by Chad** (API, nothing drawn, so his chat page reads lower)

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
| **128K, 16-bit (his rule since Dec 23), `5090-2026-12-23-128k`:** NemoChonk, 2 guesses / none | 117 129 124 115 / 97 97 102 97 | **121** / 98 | 97 / 92 |
| Qwen3.6-35B-A3B Q4_K_M, all on the card / 15.3 GB and RAM | 273 276 276 276 / 173 194 179 197 | **275** / 186 | 276 / 192 |
| Qwen3.8-27B Q6_K, 3 guesses, all on the card / 15.3 GB and RAM (no guessing: 59 / 6) | 169 148 165 150 / 17 18 | **158** / 18 | 113 / 12 |
| gpt-oss-20b, all on the card / 120b, card and RAM / 120b, the 5080 PC imitated, SSD | 274 (x4) / 71 88 83 91 / 15 13 14 | **274 / 83 / 14** | 274 / 90 / 17 |
| NemoChonk, 256K, whole card and RAM, 2 guesses, "Find the fastest settings" in real use, Dec 23 | 96 | 87 with text | text 80 |
| Gemma 4 26B UD-Q4_K_M, all on the card / 15.3 GB and RAM (old engine: 178 at 64K, 183 to 193 at 4K) | 215 215 216 215 / 175 202 186 191 | **215 / 188** | 217 / 189 |
| Gemma 4 E4B Q4_K_M, all on the card (old engine: 210 to 250 at 4K); the 113 is a new build's first reply ever | 113 231 231 231 | **231** without the first | 231 |
| NemoChonk, the 5080 PC imitated (15.3 GB, 23.3 GB RAM free, SSD), no guessing, 250 tokens, from preview 3's zip | 36 39 | 37 with the essay | 37 |

- Accuracy, perplexity new against old: Qwen4 NVFP4 2.808 / 2.818, Unsloth's UD-Q4_K_XL 2.824 / 2.819, UD-IQ3_XXS 2.833 / 2.819, IQ3_S 2.866 / 2.874, UD-Q8_K_XL 2.826 / 2.832 and 2.820 with experts from the SSD (4,916 tokens); NemoChonk 3.080 / 3.080 (4,654 tokens). With experts in RAM the same to within 0.015.
- Flash-Next UD-IQ3_XXS, perplexity on 12 new texts of 1,024 tokens, new engine: 2.560 whole card, 2.569 limited to 22 GB, no worse stretch. On one other text it goes wrong at times, as the old engine did; Q4_K_M there, 3,000 tokens, old / new: 5.796 / 7.436 (`-flash-next`).
- KV cache types, Qwen4 UD-IQ3_XXS, perplexity: f32 2.670, f16 2.679, q8_0 2.676, q5_0 2.682, q4_0 2.680; bytes exact (`-kv`).
- Qwen4 NVFP4, 6,000 tokens of code through the API: 513 409 513 500; 20,000 tokens: 423, no slowdown with length. In a 69K chat a tool step 0.06 s (0.26 before), a screenshot 1.2 s (2.5 to 3.2 in his chats) (`-long-chat`).
- Chad's web page prompt, 20 s, six runs each: rule fixed 409 420 483 427 496 488 (454), before 431 438 456 418 421 406 (428) (`-guess-rule`).
- Qwen4: about 7.3 ms a check at 3.9 guesses; the chat page adds 0.1 to 0.4 ms. The words kept a check move the speed most.
- Everything else: `rebuild/results/5090-2026-12-22`, `-chat-thinking`, `-nemochonk`, `-qwen4b`, `-qwen4-iq` and `-qwen4-ssd`, and the Dec 21 folders.

## In progress

- Nothing half done. Gemma 4 is finished but for what "Not tested" lists.
- **Chad's test tonight:** his preview has the new build (restarted Dec 23, 10:29 AM, not tried with a model there yet).
- NemoChonk's MTP block isn't finished: its own experts in RAM or on the SSD still go to ggml. Qwen3.8 on a card too small for its attention and context memory: ggml.
- The settings check has 38 of 41 cases to go. The guess rule's gain is promising, not proven. He lent the card on Dec 23 until he is back; the next session asks before using it.

## Next, in this order

0. The testers' results from preview 4 (5080, 4060 Ti, 9070 XT): a crash or wrong text there comes first. Then the next family in `rebuild/MODELS.md` (Gemma 3): Chad's order since Dec 23. Every model at 128K, 16-bit: Qwen4's spills and Flash-Next have no number there yet. gpt-oss with guesses: the old engine published 100 tok/s for 120b with 6.
1. The speed floor in his chat page: first the same prompts with thinking off. Then the time a check: 9.0 to 9.7 ms at 3.2 to 4.6 words in his code replies, 8.2 to 8.4 at 3.9 in mine. Not explained.
2. NemoChonk's MTP block when its experts don't fit on the card; why guessing gains nothing at 256K with the automatic batch (64 against 66). All settings on the new engine, then every use of the old engine cut (`HANDOFF.md`, phase 3).
3. Flash-Next: a chat reply, speed, then faster than the old engine's saved numbers.
4. Preview 4's notes on GitHub, once testers' numbers are in.
5. **His test on the 5080:** NemoChonk UD-Q8_K_XL in `C:\tierlm\models\unsloth\NemoChonk-Nano-95B-A7B-Preview-GGUF`, 128K or 64K, 16-bit, guessing off, "Keep the busiest experts in VRAM" and "Let the VRAM experts follow the conversation" on. Wanted back: each reply's tok/s and the lines with `engine:`, `RAM pool:` and `error`. With preview 3 or 4: the same engine code.

## Tried and failed

- Dec 23: judging a model by ggml's prompt reader alone (gpt-oss: it was the less exact of the two); copying a dense model's RAM layers to the card each word (5 to 6 tok/s by arithmetic, 8 on the processor, so not built); 4-bit and 5-bit context memory with gpt-oss (bad text on any engine). Gemma 4: joining the norms into the launch before gained nothing until they were spread over 1,024 threads; E4B's wide down matrix in pieces, more blocks a core: no gain; the tensor cores for its Q8_0 matrices: 0.6 ms a step slower.
- Why his chats were slow, wrong guesses of mine, each tested: chat length, 3D pages on the same card, the chat page itself, browser and screen size, build, settings, text written before, and on Dec 22 "Find the fastest settings" picking 1 guess (the guess rule ignores it). Real: pictures and steps of 22+ tokens on the old engine (fixed), mostly thinking text (1.7 to 2.1 words a check).
- Flash-Next's worse stretches: not the 8-bit inputs, one expert or a bad write to the DeltaNet memory; mostly one odd text.

## Not tested

- **NemoChonk on the real 5080**, in the chat page, with long prompts, images, or a context past 5,000 tokens (its sparse attention is checked to 4,654). Its smaller files (IQ1 to Q4): their kernels compile, none has run.
- **Flash-Next:** speed, a chat reply read by a person, prompts, its MTP file, pictures, any KV type but f16, more than 4,916 tokens, the 5080 PC imitated.
- **Settings:** 38 of the 41 cases. **KV types:** f32 and q5_0 where experts spill, any but f16 in his chat page or a long chat, NemoChonk's q5_0 and f32.
- **NemoChonk since Dec 22 evening:** a reply read by a person; its MTP block in the chat page, with pictures, or with a KV type but f16.
- **Pictures:** real screenshots, more than 3 a chat, his chat page. The drafter's own positions after a picture still follow the cells. Flash-Next, and any split without the RAM pool, still read them on the old engine.
- **Qwen4:** its accuracy past 5,000 tokens. Its UD-IQ4_XS and its MTP guessing on its own: no saved result on the new engine. UD-Q4_K_XL's speed: not timed. IQ1_S experts, and the RAM pool with its NVFP4 or IQ files: not checked.
- **Qwen4's SSD spill** on the real 5080, in the chat page, with long prompts (read 16 tokens at a time, so slow by arithmetic; not timed), images, far less free RAM, or an old-engine speed to compare with. New to the model it gave 94 and 129 on code, 103 on the essay.
- Free card memory: Qwen4 NVFP4 at 256K had 2.7 GB free where it had 7.2 before. Once there are learned experts for a file, its context memory is all taken at load and no longer grows (`!live` in `src/model/load.cpp`): read from the code, not tested apart, not fixed.
- **AMD and the RTX 20, 30 and 40:** compiled, nothing has run. Preview 4's AMD zip was only started here (page opens, no AMD card). NVFP4 on a card before the RTX 50: nothing in the program stops it, only the instructions say no.
- **Gemma 4:** E2B and 31B (never run), its chat page, long prompts and chats past 1,400 tokens, guessing (prompt lookup), a KV type but f16 where experts spill, SSD speed; low RAM was imitated, with the file maybe still in Windows' memory.
- The Linux half of `DirectFile` (`mapped_file_posix.cpp`): not compiled. The CPU emulator tests (`make test`) need Linux: not run here.
- A drive read that stalls: a step waits 8 seconds, then fails. Windows' own 2-second limit on the graphics driver was never hit in our tests.
- `rebuild/referee/nemochonk/acc.sh`: tidied from a working script, not run since. (`nc.py` was used today and works.)
- gpt-oss, Qwen3.6 and 3.8: the chat page, pictures, long chats and prompts, other files, SSD speed (but 120b's), more than one start for any speed; gpt-oss with guesses. 120b's text was read, not worked out exactly.
- The loader bug with little RAM (gpt-oss, fixed in `840fc5f2`) in the old engine and the released 0.9.12: the code is shared, not confirmed there. The new preview build with a model loaded from its page.
- The full `gate.bat` on any Dec 22 build. His chat page with thinking off on any build after Dec 21's. The thinking fix with the plain Load button (with "Find the fastest settings" it works). The crash fix on AMD, and with DFlash: compiled only.
- `settings-check.py`'s thinking case: `/api/load` saves a thinking choice sent with it but uses the one saved before (read from the code), so that case may test the wrong setting.

## Open questions for Chad

- The 5080 test ("Next", 5) was planned at 64K; his rule since Dec 23 says 128K. Which one there?
- The cost rule (`TIERLM_DRAFT_COST=1`, on in the zips): on by default?
- `CLAUDE.md` still says the old engine catches what the new one can't do while a family moves. Models not moved yet run only there. Keep that line?
- Processor only, with no graphics card: an older plan left it out, "all settings" puts it back. Wanted?
- Is "every 3rd frame" in "Screen drawing in a reply" smooth enough?
- The floor test: is a five-prompt minimum right, and does it count replies with thinking on?

## Exact next step

If testers' results are in, start with those: any `error` line, wrong text or missing `engine:` line. If not, Gemma 3 (`gemma3`; `gemma-3-12b-it` is in `G:\Models\unsloth\Gemma-3-12b-it`): most of Gemma 4's recipe (`engine/families/gemma4/g4_recipe.inc`) should fit it, without experts and per-layer inputs. Check the differences in `docs/ARCHITECTURE.md`, "Gemma 3 and Gemma 4", write an exact calculation like `gemma4_ref.py`, then follow Gemma 4's path: `gemma4-acc.sh` (card, RAM, low RAM, KV types), `gemma4-prof.sh`, `nc.py` at 128K, `check-cards.bat` for both. Ask Chad before using the card in a new session. If he has tested: read his newest chats (`C:\dev\tierlm-preview\chats\*\chat.json`, `meta` of each reply).

Last session transcript: `.claude/transcripts/2026-12-23_10-33_5833c62e.txt` (archive, do not read in full; search it only when STATUS.md lacks something)
