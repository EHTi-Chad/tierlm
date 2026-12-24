# tierlm new engine: status

**As of Dec 24, 2026, 4:40 PM (Toronto), this commit on `rebuild`; the 5080 PC is the development PC (Chad, Dec 24).** Rules and paths: `CLAUDE.md`. Lessons: `rebuild/LESSONS.md`. Plan and
process: `HANDOFF.md`. Each model's state: `rebuild/MODELS.md`.

## State

- **Chad, Dec 24: "No more GGML at all ever again in the entire app"; keep going until it is all gone. Done that day (5080 PC, one start each, not tried by him, in no zip): model files are read by our own reader everywhere, and no prompt of the seven moved families goes to ggml** (`TIERLM_OWN_PROMPTS=0`: as before). Qwen4, Qwen3.6 and 3.8 (NemoChonk without a RAM pool) read up to 2,048 tokens at once, Qwen4 past that too; the rest 16 at a time, slower. ggml is still linked: loading, memory, making pictures' words, the cases our engine refuses, and every model not moved. `rebuild/results/5080-2026-12-24-no-ggml`.
- **0.9.13 step 1 is built and works on the 5080 PC (Dec 24):** the release script, sm_75 to 120, 932 MB zip in `dist` there (`0.9.13dev`, for testing only). Text right, speed as with the preview's switches, none set. The guess rule is on by default; "Find the fastest settings" times it on and off.
- Branch `rebuild`, the only one worked on, pushed Dec 24 with this commit. At `eb0e6bcc`: Qwen4's text on RTX 30 cards fixed, all seven families' RTX 30 code read right on the 5090. `third_party/ggml` at `25027816`. **The new engine is always on (Dec 24, Chad asked): no Engine setting on the page, "Legacy" in saved settings ignored, the older token engine (`tlm-engine.cu`) never called; `TIERLM_ENGINE=0` (developers) is the only off switch. ggml still writes what the engine can't (`docs/NEW_ENGINE.md`). In no zip yet: preview 6's page still shows "Legacy", its start file runs the new engine anyway.** `build-gate-cu12.9` is a quick build of the newest prompt reader: make the full one before testing other files. Compiles for every card in scope (`check-cards.bat` nvidia and amd, Dec 23, night).
- Last build Chad tested: **preview 4 on his real 5080** (Dec 23, below), 0.9.12 there to compare. On the 5090: `71e3a34f` (Dec 22, 11:40 PM); his preview there runs `9721d995`'s code since Dec 23, 9:05 PM, **NemoChonk's prompt reader on** (`TIERLM_NC_PREFILL=1` in its start file), Qwen4's off; tried by him with a short prompt only, no long one yet. Before it `c77cd690`'s code, where he ran NemoChonk (below). Its start file has the guess rule on. The old one is beside it, `tierlm-server-c77cd690.exe`.
- On GitHub: 0.9.12 is the latest release; **preview 6** is the only preview up (`v0.9.13-preview6`, pre-release at `d46caebc`, Chad asked, Dec 24; RTX 20 to 50, sha256 a6f43e46...); he had 1, 3, 4 and 5 deleted, tags too (identical zips in `dist`). He downloads it to try on the RTX 3070 laptop: it has the fix for preview 5's nonsense text with Qwen4 there (`3070-2026-12-23-preview5`); our prompt readers off, one line in its start file turns them on. Preview 4's commit was `6e242bf4`, preview 5's `0c74f6a5`. The only AMD zip (RX 9070 family) is preview 4's, in `dist`.

| What Chad asked for | Where it stands |
|---|---|
| The speed floor | **Not met in his test**: 370 on Dec 22 with thinking on, 410 on Dec 21 (below). Through the API usually passed; on his own web page prompt 454 on average |
| NVIDIA and AMD | Compiles for every card in scope. Has run on the RTX 5090 and, since Dec 23, Chad's RTX 5080. The whole AMD app compiles for the RX 9070 family |
| GGUF and NVFP4 files | Seven families reply on the new engine: Qwen4, NemoChonk, Flash-Next (no speed yet), Qwen3.6, Qwen3.8, gpt-oss, Gemma 4 |
| **No ggml anywhere, and faster than ggml at loading, prefill and decoding** (Dec 23; Dec 24: "at all ever again in the entire app") | **Not met.** Files and the moved families' prompts: off ggml. Loading, memory, pictures, several connections or cards, and the unmoved models still use it. The zips contain it |
| ALL settings in the panel on the new engine, every KV cache option included (Dec 22) | **Not met.** KV cache types: done. Several cards, several connections, CPU only: old engine. 3 of 41 checked |

| Part (where it lives: `HANDOFF.md`, section 1) | State |
|---|---|
| Loading and placement | Works, on ggml's buffers |
| Our own file reader; the card's memory | The reader: in the app, 17 files the same as ggml's to the last value. The memory code (`engine/core/backend_gpu.cu`): written, its test passes on the 5080, **nothing uses it yet**; the tensor table neither |
| Experts in RAM, and VRAM experts following the reply | In the app, on the new engine |
| RAM pool | In the app, NemoChonk, Qwen4, Flash-Next, Qwen3.6 and gpt-oss |
| Guessing | DFlash and MTP on the engine for Qwen4, MTP for NemoChonk and Qwen3.8 (its block on the card) |
| Prompt reading | All on the engine by default in the seven families. At once: Qwen4, Qwen3.6, Qwen3.8, and NemoChonk's. **16 at a time (slow): gpt-oss, Gemma 4, pictures, and any model with a RAM pool: NemoChonk on the 5080, and Qwen4 UD-Q4_K_M there with DFlash on** |
| App: server, page, settings; the referee | Work |

**Done on Dec 22 and 23**
- Flash-Next, both files, on the new engine (`dfbaf452`); every KV cache type (`d9a2e9b4`); right word positions after pictures, pictures and short prompts read by the engine (`975991bd`); the guess rule's timings (`71e3a34f`); a load or "Find the fastest settings" keeps the thinking setting (`92278166`). Dec 23: the crash with NemoChonk's long prompts (`4c5b9ef4`, `5090-2026-12-23-lend-crash`); its MTP block (`945fbfc8`); Qwen3.6 and Qwen3.8, spills included (`ce89d36b`, `971f7f74`); gpt-oss 20b and 120b (`840fc5f2`). Gemma 4 26B and E4B (`6e242bf4`, `5090-2026-12-23-gemma4`). The prompt reader (`4d337668`, `d10d7ed2`, `5090-2026-12-23-prefill`). The port is one line in the start files, or `start-tierlm-preview.bat 1234` (in the repo; preview 4's zips still have 8041 fixed).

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
| **Dec 23, 9:28 PM, this build, q8_0** (the rows above: f16), DFlash 4 to 7, lookup 6: C++ `human`, 20 properties; our AMD compile at low priority beside it; one reply, so not the floor test | 6,512 | **465.1** (fastest moment 984.6) | 4.7 | 10.0 |
| Essay (not part of the floor) / Dec 23, this build, q8_0, whales, the compile perhaps beside it | 2,253 / 3,685 | 220.9 / 216.7 | 1.3 / 1.5 | 5.9 / - |
| Dec 22 evening, `61e0f985`, with thinking and tools (not a floor test): web page job, 2 guesses, rule off, largest replies / all of it | 21,768, 29,536 / 57,991 | 366.5, 344.2 / 337 | 3.3, 3.3 | 9.0, 9.6 |
| The same evening: voxel job, 4 guesses, rule on, largest reply / all of it | 15,673 / 25,868 | 306.6 / 289 | 2.6 | 8.5 |

**Confirmed by Chad, NemoChonk UD-Q8_K_XL**, his preview on the 5090, Dec 23 (`c77cd690`'s code, ggml reading prompts), 256K, **q8_0**, "Find the fastest settings": experts following, no guessing 77.0 (chosen), 2 guesses 79.3, fixed busiest 65, neither 57; in real use code 84.1, text 80.0, both 82.0; start of a chat 100.1. A chat reply of 3,626 tokens: 68.2, slower from about 1,800 tokens on, not explained. **Evening, the build with our prompt reader on:** a C++ class, 4,825 tokens after a 45-token prompt (too short for the reader), prompt lookup 4: **102.4** (fastest moment 202.8), 1.2 words a check, 94% of the expert work in VRAM, 31.4 of 32.6 GB used (`nvidia-smi`); our AMD compile ran at low priority beside it.

**Confirmed by Chad on his RTX 5080** (Ryzen 7 9800X3D, 31 GB RAM), 128K, **q8_0** context memory, experts in VRAM and RAM, the same C++ `human` prompt (`5080-2026-12-23-preview4`):

| Build and file | Tokens | tok/s | Words a check | Fastest moment |
|---|---|---|---|---|
| Preview 4, UD-Q4_K_M, DFlash 3 guesses, thinking Low / an essay | 12,666 / 4,188 | **177.8** / 127.3 | 3.2 / 1.6 | 428.4 / 218.3 |
| 0.9.12 (ggml), the same, 3 guesses / prompt lookup only | 9,994 / 13,864 | 129.6 / 119.3 | 3.6 / 4.0 | 265.1 / 274.4 |
| Preview 4, NVIDIA's NVFP4 file, 4 guesses, thinking off | 11,922 | **225.3** | 4.4 | 537.8 |

**Claude's measurements, Dec 22 and 23, not confirmed by Chad** (API, nothing drawn, so his chat page reads lower)

| Model and setup | Code, every run in order | Average | Essay |
|---|---|---|---|
| Qwen4 NVFP4, 256K, all on the card, DFlash 4 to 7, cost rule on, 2,048 tokens | 490 578 420 557 515 527 493 588 412 | **509** | 286 |
| The same, card limited to 15.3 GB, 64K, experts in RAM | 310 272 341 295 252 334 358 | **309** | 177 |
| Qwen4 UD-IQ3_XXS, all on the card, 256K, same settings (old engine: 360, essay 196) | 426 442 360 533 482 531 | **462** | 256 |
| The same, card limited to 15.3 GB, 64K, experts in RAM | 344 371 300 388 403 432 | **373** | 215 |
| Qwen4 IQ3_S (ISTA-DASLab; all on the card at 256K: 517), card limited to 15.3 GB, 64K, experts in RAM | 304 362 275 343 343 442 | **345** | 208 |
| Qwen4 UD-Q8_K_XL (62 GB), the 5080 PC imitated (15.3 GB card, 23.9 GB RAM free, SSD), 64K, learned experts, 1,024 tokens | 131 167 115 133 | **136** | 90 |
| The same, no guessing | 109 122 95 111 | **109** | 97 |
| **128K, 16-bit (his rule since Dec 23), `5090-2026-12-23-128k`:** NemoChonk, 2 guesses / none | 117 129 124 115 / 97 97 102 97 | **121** / 98 | 97 / 92 |
| Qwen3.6-35B-A3B Q4_K_M, all on the card / 15.3 GB and RAM | 273 276 276 276 / 173 194 179 197 | **275** / 186 | 276 / 192 |
| Qwen3.8-27B Q6_K, 3 guesses, all on the card / 15.3 GB and RAM (no guessing: 59 / 6) | 169 148 165 150 / 17 18 | **158** / 18 | 113 / 12 |
| gpt-oss-20b, all on the card / 120b, card and RAM / 120b, the 5080 PC imitated, SSD | 274 (x4) / 71 88 83 91 / 15 13 14 | **274 / 83 / 14** | 274 / 90 / 17 |
| NemoChonk, 256K, whole card and RAM, 2 guesses, "Find the fastest settings" in real use, Dec 23 | 96 | 87 with text | text 80 |
| Gemma 4 26B UD-Q4_K_M, all on the card / 15.3 GB and RAM (old engine: 178 at 64K, 183 to 193 at 4K) | 215 215 216 215 / 175 202 186 191 | **215 / 188** | 217 / 189 |
| Gemma 4 E4B Q4_K_M, all on the card (old engine: 210 to 250 at 4K); the 113 is a new build's first reply ever | 113 231 231 231 | **231** without the first | 231 |
| NemoChonk, the 5080 PC imitated (15.3 GB, 23.3 GB RAM free, SSD), no guessing, 250 tokens, from preview 3's zip | 36 39 | 37 with the essay | 37 |

- **The real 5080 PC, 128K, f16, no switch set, experts in VRAM and RAM, 800 tokens, thinking off (`5080-2026-12-24-step1`; Claude's, not Chad's):** Qwen4 UD-Q4_K_M, DFlash 4: code 166 156 225 219, average **192**, essay 116 119 (the four switches off: 172 / 104). NVIDIA's NVFP4 file, one start: code 185 245, essay 129 (off: 177 195 / 116). Qwen3.8-9B-Distill Q8_0, all on the card, 3 guesses, "in real use": code 148, text 106.
- **Prefill, the real 5080, 128K, f16, no guessing, one start each, reads 2 and 3, all answers right (`5080-2026-12-24-no-ggml`); prompts of about 350 / 1,130 / 2,270 / 9,330 tokens, ours against ggml at its best step (2,048 or 4,096):** Qwen4 UD-Q4_K_M, RAM: 1880 1920 / 3174 3219 / 2811 2792 / 3384 3439 against 380 397 / 1125 1046 / 1706 1722 / 2127 2139; 28,570 tokens 3226 3247. Qwen3.6 Q6_K, RAM: 781 838 / 1520 1606 / 1924 1759 / 2112 2280 against 326 329 / 916 940 / 1558 1530 / 1990 1961. **Qwen3.8-9B, on the card, is slower than ggml:** 3334 3284 / 5658 5674 / 5750 5775 / 6174 6173 (older setting) against 4713 4929 / 7238 7164 / 7819 7735 / 7987 7980. Ours alone: Qwen4 NVFP4 1539 1725 / - / 4176 4437 / 3827 4036; UD-Q4_K_M with q8_0 847 885 / - / 2024 2113 / 2192 2380. **With guessing on, one read each:** 9B with MTP 1,127 tokens 3197, 3,447 tokens 3268; Qwen4 UD-Q4_K_M with DFlash (RAM pool, 16 at a time) 189 tokens 231, 1,138 451, 3,458 670: slower than ggml without guessing. NemoChonk (pool, SSD) 336 tokens 117, 2,082 243. Exactness, 14 lengths, Qwen4: ours 0.0289, ggml 0.0305.
- **The MTP guess rule, 5080, 128K, f16 (`5080-2026-12-24-guess-rule`):** Qwen3.8-9B, off / on: Python 149 / 174, C++ 150 / 167, essay 112 / 118, the words' chances unchanged. NemoChonk UD-Q8_K_XL, 300 tokens, one start each: no guessing 14.2 / 29.8 / 19.5, rule off 5.9 / 8.2 / 9.9, rule on 4.1 / 6.2 / 8.0.
- **Prefill, 5090, Qwen4 NVFP4, 128K, 2,000 tokens, warmed up:** ggml 10,219 11,327 11,504 11,524; ours 10,426 10,438 10,384 10,418 (that morning 2,825 to 2,826; `5090-2026-12-23-prefill`). **Afternoon, new attention and mixer norm, in turns, three starts (`-prefill-2`):** ours 11,783 11,795 11,798 11,793 / 11,619 11,667 11,819 11,797 / 11,712 11,799 11,863 11,836; ggml 9,089 10,500 10,622 10,570 / 9,506 11,274 11,353 11,356 / 9,436 11,320 11,318 11,506. One start each: 1,000 tokens 8,998 8,986 9,020 9,057 against 8,548 10,290 10,701 10,867; 500 tokens 5,555 6,548 6,578 6,641 against 5,804 8,684 8,467 8,745; 2,000 with 8-bit context memory 10,219 10,298 10,273 10,283 against 9,660 11,264 11,485 11,513. Over 24 lengths, difference from word-by-word reading: ours 0.014 (8-bit 0.015), ggml 0.036.
- **Prefill, 5090, NemoChonk UD-Q8_K_XL, VRAM and RAM, 128K, f16, full build, one start each (`5090-2026-12-23-nemochonk-prefill`):** ours 500 tokens 765 1128 1122 1126 1130, 1,000 1692 1689 1691 1679 1686, 2,000 2444 2442 2416 2409 2411; ggml 241 346 355 356 353 / 1316 1368 1400 1407 1395 / 2227 2213 2234 2239 2240. Against word by word: ours 0.0019 (8-bit 0.0022; 2,060 to 4,590 tokens 0.0007), ggml 0.0194. **Chat API, 256K, q8_0, no guessing, 300-token replies, after prompts of 67 / 2,191 / 5,623 / 49 tokens:** ours 93.9 94.2 98.5 99.8 tok/s, ggml's reader 73.6 76.9 76.1 97.0; the two long prompts read in 0.93 and 2.18 s against 1.94 and 3.20. Card 31.6 of 32.6 GB used in both; ours no longer empties it for a prompt. **Prefill, 5090 limited to 15.3 GB, Qwen4 NVFP4, 128K, f16, experts in RAM, quick build, one start each (`5090-2026-12-23-prefill-ram`):** ours 500 tokens 764 1320 2572 2620 2606, 1,000 3996 4034 4055 4051 4051, 2,000 6078 6169 6190 6153 6196; ggml 1392 1215 1824 1853 1847 / 3107 3127 3188 3197 3191 / 4854 4891 4946 4929 4916. Over 24 lengths 0.0138, as all on the card. NemoChonk after the shared change: 0.0019, as before.
- The full build of `d10d7ed2`, one start, 1,024 tokens: Qwen4 NVFP4 at 128K, DFlash 4: 480 507 411, essay 257. Gemma 4 E4B, 600 tokens: 234 235. Qwen4 NVFP4, 6,000 tokens of code through the API: 513 409 513 500; 20,000 tokens: 423, no slowdown with length. In a 69K chat a tool step 0.06 s (0.26 before), a screenshot 1.2 s (2.5 to 3.2 in his chats) (`-long-chat`). Qwen4: about 7.3 ms a check at 3.9 guesses; the chat page adds 0.1 to 0.4 ms. The words kept a check move the speed most.
- Accuracy, perplexity new against old: Qwen4 NVFP4 2.808 / 2.818, Unsloth's UD-Q4_K_XL 2.824 / 2.819, UD-IQ3_XXS 2.833 / 2.819, IQ3_S 2.866 / 2.874, UD-Q8_K_XL 2.826 / 2.832 and 2.820 with experts from the SSD (4,916 tokens); NemoChonk 3.080 / 3.080 (4,654 tokens). With experts in RAM the same to within 0.015. Flash-Next UD-IQ3_XXS, perplexity on 12 new texts of 1,024 tokens, new engine: 2.560 whole card, 2.569 limited to 22 GB, no worse stretch. On one other text it goes wrong at times, as the old engine did; Q4_K_M there, 3,000 tokens, old / new: 5.796 / 7.436 (`-flash-next`). KV cache types, Qwen4 UD-IQ3_XXS, perplexity: f32 2.670, f16 2.679, q8_0 2.676, q5_0 2.682, q4_0 2.680; bytes exact (`-kv`).
- Everything else, older runs of the same models included: `rebuild/results/5090-2026-12-22`, `-chat-thinking`, `-nemochonk`, `-qwen4b`, `-qwen4-iq` and `-qwen4-ssd`, and the Dec 21 folders.

## In progress

- **The guess rule for MTP models with normal sampling:** tested, **stays off** (`TIERLM_DRAFT_COST_MTP=1`: on): faster with Qwen3.8-9B, slower with NemoChonk from the SSD, where no guessing is fastest. It could be on for models all on the card: not done.
- **The fast prompt reader refuses any model with a RAM pool. The next fix:** Qwen4 UD-Q4_K_M with DFlash on the 5080 gets a pool ("RAM is too small to hold them all", though all 6,887 experts then fit in it), NemoChonk too. The reader gets each RAM expert's place from `o.ram_expert` (`src/model_engine.cpp`, `fixed`); a pool's experts move, so they must be fetched (`RamPool::acquire`) and copied into the pinned ring before the next ones are fetched.
- **The readers, left:** gpt-oss, Gemma 4 and pictures at once; the 9B's feed-forward products (182 of 305 ms at 2,048 tokens, `k_gemm_q8`), behind ggml from 350 tokens on; 8-bit context memory (a quarter to a half slower on the 5080); feed-forward parts in RAM; IQ experts. Stage times: `TIERLM_Q4X_PREFILL_PROF=2`.
- Chad is retesting the 5080 at 256K, 16-bit, and the NVFP4 file a second time (learned experts). No results yet. A 4060 Ti and a 9070 XT tester have preview 4: nothing back yet.
- NemoChonk's MTP block isn't finished: its own experts in RAM or on the SSD still go to ggml. Qwen3.8 on a card too small for its attention and context memory: ggml. The settings check has 38 of 41 cases to go. The guess rule's gain is promising, not proven. He freed the card on Dec 23, 8 PM; the next session asks before using it.

## Next, in this order

0. **ggml out of the whole app (Chad, Dec 24, above everything but a tester's crash or wrong text):** the RAM pool in the prompt reader; then our memory layer in the loader (`LoadState::sec_devices` to `sec_homes` in `src/model/load.cpp`), the seven families loading without ggml, a build option without it; then the unmoved models, embeddings and pictures (`rebuild/MODELS.md`; few of their files are on this PC, downloads need his OK); then it is unlinked. **0.9.13 for NVIDIA** (`HANDOFF.md`, "Now first"): step 1 done but for the AMD compile check, steps 2 to 6 wait behind this unless he says otherwise.
1. The speed floor in his chat page: first the same prompts with thinking off. Then the time a check: 9.0 to 9.7 ms at 3.2 to 4.6 words in his code replies, 8.2 to 8.4 at 3.9 in mine. Not explained.
2. NemoChonk's MTP block when its experts don't fit on the card; why guessing gains nothing at 256K with the automatic batch (64 against 66). All settings on the new engine, then every use of the old engine cut (`HANDOFF.md`, phase 3).
3. Flash-Next: a chat reply, speed, then faster than the old engine's saved numbers.
4. The 5080 had about 2 GB of VRAM free with the NVFP4 file: read from the code, kept for ggml's long-prompt memory (`need_of` in `src/model/load.cpp`); its log's `VRAM:` lines would confirm it. Goes to experts once prompts are ours.
5. **His test on the 5080:** NemoChonk UD-Q8_K_XL in `C:\tierlm\models\unsloth\NemoChonk-Nano-95B-A7B-Preview-GGUF`, 128K or 64K, 16-bit, guessing off, "Keep the busiest experts in VRAM" and "Let the VRAM experts follow the conversation" on. Wanted back: each reply's tok/s and the lines with `engine:`, `RAM pool:` and `error`. With preview 3 or 4: the same engine code.

## Tried and failed

- **Dec 24:** comparing with ggml at its automatic step (256 tokens on the 5080 PC) made ours look 5 to 8 times faster; at its best step it is 1.6 to 5 for Qwen4 (corrected). An exactness run "with ggml" had been read by our own engine. The first sparse-attention prompt reader gave wrong answers: the indexer's queries were never worked out.
- **Prefill, each measured (`5090-2026-12-23-prefill`):** the mixers in pieces of 512 to 2,048 columns, their inject rows apart (no gain); DeltaNet's scan with more, smaller blocks (39 ms against 27) or more threads; spacing its rows by bank; `attn_t.cuh`'s attention (52 ms against 20). My guesses at the slow part were wrong four times: the kernel-by-kernel timer found it. Dec 23 evening: 8-bit context memory to free room for NemoChonk's experts: about 1 GB at 256K, little for a 58 GB model. The first cut of its reader still kept 7.2 GB free: a second ggml step was reserved. Dec 23: judging a model by ggml's prompt reader alone (gpt-oss: it was the less exact of the two); copying a dense model's RAM layers to the card each word (5 to 6 tok/s by arithmetic, 8 on the processor, so not built); 4-bit and 5-bit context memory with gpt-oss (bad text on any engine). Gemma 4: joining the norms into the launch before gained nothing until they were spread over 1,024 threads; E4B's wide down matrix in pieces, more blocks a core: no gain; the tensor cores for its Q8_0 matrices: 0.6 ms a step slower.
- Why his chats were slow, wrong guesses of mine, each tested: chat length, 3D pages on the same card, the chat page itself, browser and screen size, build, settings, text written before, and on Dec 22 "Find the fastest settings" picking 1 guess (the guess rule ignores it). Real: pictures and steps of 22+ tokens on the old engine (fixed), mostly thinking text (1.7 to 2.1 words a check). Flash-Next's worse stretches: not the 8-bit inputs, one expert or a bad write to the DeltaNet memory; mostly one odd text.

## Not tested

- **Dec 24, 0.9.13 step 1:** `check-cards.bat amd`: no ROCm on the 5080 PC, so `d682f102` and everything after it, the new prompt and memory code included, has never been compiled for AMD. The build on the 5090 PC, by Chad, or in the chat page; the page's button and its new texts in a browser (the test used the same request). The other five families with no switch set. **The guess rule:** its gain on the 5080 is nil with Qwen4 UD-Q4_K_M (147.7 on, 148.1 off, "Find the fastest settings").
- **Dec 24, no ggml:** the new prompt paths in Chad's chat page; a reply's speed and long chats with them; pictures; gpt-oss, Gemma 4 and Flash-Next (no files on this PC); Qwen3.5-9B; Qwen3.6 with q8_0; a second start for any speed; the reader's Linux test scripts after today's edits. One Qwen4 load failed once with error 500, never since: not explained.
- **NemoChonk on the real 5080**, in the chat page, with long prompts, images, or a context past 5,000 tokens (its sparse attention is checked to 4,654). Its smaller files (IQ1 to Q4): their kernels compile, none has run.
- **Flash-Next:** speed, a chat reply read by a person, prompts, its MTP file, pictures, any KV type but f16, more than 4,916 tokens, the 5080 PC imitated.
- **Settings:** 38 of the 41 cases. **KV types:** f32 and q5_0 where experts spill, any but f16 in his chat page or a long chat, NemoChonk's q5_0 and f32. **NemoChonk since Dec 22 evening:** a reply read by a person; its MTP block in the chat page, with pictures, or with a KV type but f16.
- **Pictures:** real screenshots, more than 3 a chat, his chat page. The drafter's own positions after a picture still follow the cells. Flash-Next, and any split without the RAM pool, still read them on the old engine. **Gemma 4:** E2B and 31B (never run), its chat page, long prompts and chats past 1,400 tokens, guessing (prompt lookup), a KV type but f16 where experts spill, SSD speed; low RAM was imitated, with the file maybe still in Windows' memory.
- **Qwen4:** its accuracy past 5,000 tokens. Its UD-IQ4_XS and its MTP guessing on its own: no saved result on the new engine. UD-Q4_K_XL's speed: not timed. IQ1_S experts, and the RAM pool with its NVFP4 or IQ files: not checked. **Qwen4's SSD spill** on the real 5080, in the chat page, with long prompts (read 16 tokens at a time, so slow by arithmetic; not timed), images, far less free RAM, or an old-engine speed to compare with. New to the model it gave 94 and 129 on code, 103 on the essay.
- Free card memory: Qwen4 NVFP4 at 256K had 2.7 GB free where it had 7.2 before. Once there are learned experts for a file, its context memory is all taken at load and no longer grows (`!live` in `src/model/load.cpp`): read from the code, not tested apart, not fixed.
- **AMD and the RTX 20 and 40:** compiled, nothing has run. **RTX 30, Chad's 3070 laptop:** Qwen3.6-35B-A3B MXFP4_MOE right, 49.6 tok/s (preview 5, 64K, q8_0, MTP; `3070-2026-12-23-preview5`); Qwen4 UD-IQ3_XXS right, 30.6 tok/s (preview 6, 128K, q8_0, DFlash) (preview 5 here on the 5090, limited to 7.7 GB: three short chats read right, `5090-2026-12-23-prefill-ram`). Preview 4's AMD zip was only started here (page opens, no AMD card). NVFP4 on a card before the RTX 50: nothing in the program stops it, only the instructions say no.
- **NemoChonk's prompt reader:** a long prompt in Chad's chat page (the panel's VRAM figure leaves out lent experts, about 4 GB); a second start for any speed; guessing (MTP) with it; pictures; prompts past 5,623 tokens; a long chat going on; KV types but f16 and q8_0; its other files; small cards; whether his mid-reply slowdown goes away; the settings page's new texts in a browser.
- **Qwen4's prompt reader:** with experts in RAM: a reply's speed with less room for them, a real 16 or 8 GB card, 8-bit context memory, NemoChonk's speed after the shared change. Everywhere: a long chat with it on, any file but NVFP4 and UD-Q4_K_XL (one short chat, read by Claude), any KV type but f16 and q8_0, `attn_r.cuh` with 128-wide heads, the drafter's inputs from it, small cards' memory for it. It has only been compiled for AMD, and its kernels need int8 tiles (sm_80) or sm_90 for the fast paths. Emulator tests: one grid changed, not run.
- The Linux half of `DirectFile` (`mapped_file_posix.cpp`): not compiled. The CPU emulator tests (`make test`) need Linux: not run here. A drive read that stalls: a step waits 8 seconds, then fails. Windows' own 2-second limit on the graphics driver was never hit in our tests. `rebuild/referee/nemochonk/acc.sh`: tidied from a working script, not run since. (`nc.py` was used today and works.) `settings-check.py`'s thinking case: `/api/load` saves a thinking choice sent with it but uses the one saved before (read from the code), so that case may test the wrong setting.
- gpt-oss, Qwen3.6 and 3.8: the chat page, pictures, long chats and prompts, other files, SSD speed (but 120b's), more than one start for any speed; gpt-oss with guesses. 120b's text was read, not worked out exactly. The loader bug with little RAM (gpt-oss, fixed in `840fc5f2`) in the old engine and the released 0.9.12: the code is shared, not confirmed there. The new preview build with a model loaded from its page. The full `gate.bat` on any Dec 22 build. His chat page with thinking off on any build after Dec 21's. The thinking fix with the plain Load button (with "Find the fastest settings" it works). The crash fix on AMD, and with DFlash: compiled only.

## Open questions for Chad

- ROCm 10 on the 5080 PC (`scripts\install-rocm.bat`), for the AMD compile check: install it there, or run that check on the 5090 PC?
- A 4-bit mode for NVFP4 experts in prefill, as ggml and Basalt have: he said yes if the answers hold. Which loss is acceptable, once measured?
- `CLAUDE.md` still says the old engine catches what the new one can't do while a family moves. Models not moved yet run only there. Keep that line?
- Processor only, with no graphics card: an older plan left it out, "all settings" puts it back. Wanted?
- The floor test: is a five-prompt minimum right, and does it count replies with thinking on?

## Exact next step

**Make the fast prompt reader work with a RAM pool, on the 5080 PC** (its card may be used, Chad, Dec 24). See "In progress": `o.ram_expert` in `src/model_engine.cpp` (about line 255) is set only when the experts never move; `nc_pf_send` and `ram_expert` in `engine/families/nemochonk/nc_prefill.inc` (293, 338) copy from it; `prompt_room_mb_` and `own_prompts_` in `src/model/load.cpp` (3610 to 3618) and `whole` in `src/model_engine.cpp` (`engine_step`) leave out `pool_`. Test with `rebuild/referee/prompts.py`: Qwen4 UD-Q4_K_M with `dflash=true speculative=true`, then NemoChonk; time ggml with `batch=4096`, never its automatic step. Then the memory layer: `engine/core/backend_gpu.cu` behind the loader, first the mapped memory (`lend_*`, `kv_grow_`). Build: `C:\dev\referee\build-only.bat tierlm-server`, then copy the program into `C:\dev\referee\full` as `tierlm-server-own.exe`. After each engine change `scripts\check-cards.bat nvidia`. Parked behind this: 0.9.13 steps 2 to 6 (`old-card-test.bat 75` and `89` first), and what Chad finds with NemoChonk's reader in his 5090 preview (its log: `engine: long prompts:`, `VRAM lent:`). Asking before using the 5090 stays.

Last session transcript: `.claude/transcripts/2026-12-24_14-05_518e28d5.txt` (on the 5080 PC; archive, do not read in full; search it only when STATUS.md lacks something)
