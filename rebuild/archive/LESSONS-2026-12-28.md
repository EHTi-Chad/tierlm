# Learned the hard way

Moved from `CLAUDE.md` on Dec 23, 2026, when it no longer fit there. New lessons go here.

**Experts in RAM and on the SSD** (NemoChonk, the 5080 PC imitated; the old engine averaged 44 tok/s, the RAM pool 49)
- Every layer's RAM experts left to Windows' file cache: 15 to 51 tok/s, and the PC left with 0.8 GB of RAM.
- The busiest experts locked in RAM (`ssd_keep`): 38 to 43. What was used last matters more than what is used most.
- VRAM following the reply without writing the outgoing expert to RAM: 30 to 42; it then came back from the drive.
- Smarter rules than last-used, on recorded picks: no better (6.1 to 10.7 drive reads a word against 6.3). More room is what
  helps: 1,000 more experts in RAM, 4.0.
- Reading an expert in small pieces: 256 KB 3.7 ms, 1 MB 2.2, a part at once 1.9.

**Guessing**
- NemoChonk's MTP with 2 guesses: no gain on ggml's graph (33 and 44 tok/s), 23% on the new engine at 128K.
- Drawing DFlash's guesses with the reply's top-p and min-p: about 3% more words a check at best (worked out), not the cause of
  slow replies.
- Dropping a guess by that guess's own chance changes the output with sampling. Decide before it is drawn (`TIERLM_DRAFT_COST`, on by default since Dec 24; `=0`: off).
  The older adaptive rule still leans that way from the 5th guess on: not measured, not fixed.
- The guess rule acts with DFlash, and with an MTP block only on greedy replies: with sampling, on and off run the same code there (Dec 24, not a bug in the timing).
- Greedy texts compare word for word only with the same experts on the card: hold them and give each start the same learned experts (`ab.py --hold`).
- With experts moving, a greedy text doesn't even repeat itself: the number of guesses is decided from measured times. `TIERLM_DRAFT_COST=0`, `TIERLM_DRAFT_ADAPT=0`, lookup 0 and fixed moves
  (`TIERLM_LIVE_MB=8`, `TIERLM_LIVE_SHARE=1000`, `TIERLM_LEND_VRAM=0`) take the clock out; then two builds or switches compare word for word, and at the same text a 1% gain shows in two starts.
- A test "with a RAM pool" counts only if its log has a `RAM pool:` line.

**Slower on the 5090, off:** L1 prefetch, split-K tensor cores (`TC_SPLIT`), the first tensor-core experts (`TC_EXPERTS`), the first
fused mixer (`HC_FUSED`), `HC_DOWN`, staged Q8_0 loads for the step.

**The chat page:** the speed graph isn't what costs time, the screen refresh is. Turning off the browser's graphics acceleration
was slower.

**Kernels and memory**
- A new family goes into Qwen4's engine as a recipe (`Model::nc`, `plain`, `gpo`), not as an engine of its own: RAM, SSD, KV types and the check on the card come with it.
- The card's shared memory isn't zeroed; the emulator's is. Test with poisoned shared memory. Bound every wait.
- `asm` that loads memory needs `volatile` and `"memory"`: without them the compiler may move the load up past a wait. Right on the RTX 50, nonsense on Chad's RTX 3070.
- An older card's code runs on the 5090: a build with that card's code only (`rebuild/referee/old-card-test.bat`), started with `TIERLM_Q4X_TEST_CC=8`. Compiling isn't enough: do this before a preview.
- A kernel that calls into the driver's code (`cp.async.bulk`) makes the driver set aside 3 GB on the 5090.
  `TIERLM_Q4X_MEM_LOG=1` shows it.
- ggml's recorded graphs keep the scratch addresses they were made with: free that memory and they must go too. A crash seen only "on the old engine"
  can still hit new-engine replies while a drafter runs on ggml: find the cause, don't file it away.
- `cudaMemset` runs on the legacy stream and raced uploads on ours: sync at allocation. Past 48 KB of shared memory, set the attribute.
- ggml pads a tensor whose rows aren't a multiple of 512 wide; code that compares sizes exactly skipped NemoChonk's experts.

**Testing**
- Engines disagree? Neither is the reference: work the model out exactly (`*_ref.py`). Same input for both, or the difference means nothing.
- Prompts up to 256 tokens go to the new engine: to compare it with ggml's reader, set `TIERLM_Q4X_SHORT=0`, or it is compared with itself.
- A test script that reads a fixed folder scores the last model's data: look whether the numbers are new.
- Test the case where RAM is too small too: only there gpt-oss's bias tables went missing. And don't edit sources while `check-cards` runs.
- Compare engines from the same learned experts, in the same order, with replies of the same length: 200-word runs misled us on Dec 22.
- The accuracy test reads word by word: it can't see a broken prompt or broken guessing. Send a chat prompt past 16 tokens too.
- One long text can't judge a fragile model: Flash-Next tips into a worse stretch after about 500 words on both engines, depending on the
  VRAM split. Run several splits (`TIERLM_VRAM_MB`) of both engines, and fresh passages (`TIERLM_STEP_RESET=1024`).
- The word-by-word test and text chats can't see a picture bug: positions after pictures were wrong until Dec 22. Test a chat with pictures whose
  right answers are known (`long-chat.py`, `PICS=quads`). His chats keep every reply's speed: read them all, not the last line he pastes.
- A timing learned at run time must leave out the first runs: they include setting the card up. And one start of the server isn't a sample: speeds
  differ from start to start, so compare in turns, several starts, the same reply length.
- Guessing on against off: hold the experts in place (`TIERLM_LIVE_PER_LAYER=0`, `TIERLM_LEND_VRAM=0`) and check the log that guesses were
  made in one run and none in the other. DFlash ignores `TIERLM_DRAFT_N=0`; `TIERLM_SPEC_OFF=1` turns it off in tierlm-logits.
- Compare replies with the same thinking setting. Thinking text runs at 221 to 261 tok/s, so a reply that is mostly thinking looks like a slow
  build. Check the saved chat for `<think>`, and look at the preview's settings before he tests.
- A crash that won't come back: copy his exact state first (learned experts and `.vram` file, automatic batch, the same button), then try shortcuts.
- Greedy or API-only speeds misled us twice. Card memory at 0 MB free makes every number wrong.
- `/api/load` saves the settings it is given over the user's own: tests use a settings file of their own.
- Start the preview with `explorer.exe C:\dev\tierlm-preview\start-tierlm-preview.bat`. Started straight from Claude's shell, its window opens but
  the server doesn't run: `NoDefaultCurrentDirectoryInExePath` is set there.
- An exe that is running can be renamed but not overwritten. MSVC lacks `_cvtsh_ss`. After a merge, look for conflict markers.

**Prefill and kernels, Dec 23**
- Time kernel by kernel before rewriting one: a stage's timer had the n-gram step in it, and four guesses at the slow part were wrong.
- A time the same to the millisecond as before means the new kernel didn't run. `cudaFuncSetAttribute` can refuse: print its error.
- A kernel can have 99 KB of shared memory on the 5090, whatever the SM has.
- A launch with a few rows keeps a few blocks busy: one row of 2,048 numbers took 12 ms of a prompt. Cut K into pieces and add them up.
- Shared-memory traffic can be a kernel's whole time: give a thread several rows, so what they share is loaded once.
- Synchronous reads from the card one row at a time cost 15 us each; the card can look its own rows up.
- A `thread_local` buffer used inside a helper thread's lambda is that thread's own, and empty.
- Hand a product's result to the next product in registers where the tile layouts match (`attn_r.cuh`): 19.9 to 4.1 ms. A block that fills an SM waits on its own loads;
  several small ones hide each other's waits (the mixers' norm, 13.8 to 7.6 ms).
- One prompt length can't judge a reader's speed: ours beat ggml's at 2,000 tokens and lost at 500 and 1,000.
- One position can't judge a reader's accuracy: 24 lengths in one load (`TIERLM_PROMPT_LENS`, `rebuild/referee/prefill/lens.sh`).
- A script started from Claude's shell needs its full path: `NoDefaultCurrentDirectoryInExePath` is set (clear it before starting the preview's .bat, or its server isn't found). A build that "took 0 seconds" didn't run.
- Memory kept "for our reader" can still be ggml's: `TIERLM_RESERVE_LOG=1` names each step that asks for it (4.5 GB of 7.2 was a second fallback step).
- Match a note by its whole key and a number after it (`note_is`), when saving too: a key that starts a longer one read it as 0 and deleted it, and loads ran twice.
- Give the test tool a note file (`TIERLM_VRAM_NOTE`) and time every length in one load: a run went from two loads of 49 s to one.
- clang compiles a file's AMD cards one after another, `--offload-jobs` or not; nvcc's `--threads` does work side by side. For AMD: separate targets (`tlm_q4x_check`).
- `git commit --author` alone fails here: the committer needs `GIT_COMMITTER_NAME` and `GIT_COMMITTER_EMAIL`. Check `git log` after a commit.
- A stage that costs the same at 250 tokens as at 1,000 has too few blocks for the card: cut K into pieces. And look which kernel a short prompt really gets: the fast one had a lower limit.
- 24 prompt lengths can't tell a mean KL of 0.014 from 0.017: use 50 (`LENS=`, the reference has every position).
- Time ggml at its best prompt step (`batch=2048` and `4096`), not the automatic one: on the 5080 PC that is 256 tokens, five times slower. And check the log for who really read the prompt: under 256 tokens a step our engine takes it (`TIERLM_Q4X_SHORT=0`: not).
- Two engines never give byte-identical chances: if they do, the same one ran twice.
- Test a prompt reader with guessing on too: a drafter changes the memory plan, and with it which reader runs.
- Copy experts to the card through small pinned buffers (4 of 16 MB) that stay in the processor's cache, not a whole batch at a time: 14 to about 22 GB/s on the 5080 PC.
- One model at a time on the 5080 PC (31 GB of RAM): two filled it and locked it up. A script that waits for another must watch its process, not a line in its output: an old copy of the line matched.
- Two starts of the server learn different experts for the card: copy one folder of learned experts for every start before comparing speeds.
- A faster prompt reader can make replies slower: its memory and its experts push the reply's out. Time an 800-token reply after a long prompt too (`rebuild/referee/long-reply.py`).
- `tierlm-logits` makes a RAM pool only with `TIERLM_HOT=live`; without it the test runs another path. Look for `RAM pool:` in its log.
- Before cutting time, split it: `TIERLM_Q4X_GAPS=1` showed 0.5 of 0.65 idle ms was one table read, which reading the code hadn't. Count how often a new path really runs (the early guess ran 0 times at first, and the speed didn't show it).
- A kernel that waits for the host must give up before 2 seconds (Windows resets the card), and only inside a captured graph: launched one by one, the queue can fill before the host gets to write.
- Pinned RAM the driver has registered can be read by a kernel directly (`card_reads`): a table of 1.1 GB stays in RAM when only a few rows a step are needed.
- Memory that goes can take a setting with it: ggml's reserved room also set how many guesses a check may have (`check_width`). Same text, 90 tok/s instead of 126, until it was set apart. Compare the guesses a check, not only the text.
- A path that never runs says nothing: the one-job guesses were refused for a model whose word table sits in RAM. Print once, at load, which path a model gets.
- A check that prints every 256 cases proves nothing in a short run: print small counts too.

**Processor kernels, Dec 25**
- Judge two engines' products by each one's error against the exact answer, never by their difference: 53 "wrong" ones were ggml's rounding, ours was nearer.
- MSVC keeps an array of vectors in memory (half the speed): give each sum its own named variable. It doesn't join byte-by-byte loads either: use a `memcpy` load.
- An unknown `TLM_CPU_LEVEL` name silently means plain code (`avx2-vnni`, not `avx2vnni`): use the numbers 0 to 4.
- `pdep`/`pext` are very slow on Zen 1 and 2: only at the levels with VNNI or AVX-512.
- A new engine needs the fork's own habits too: search ggml's code for `tierlm` (a negative expert number means zeros; ours stopped the server). And look at a new check's numbers: the first one for it tested nothing.
- One thread first, then eight: with eight, a small product mostly times how the work is split and the threads are woken.
- `tierlm-vision` runs on the processor unless `TIERLM_DEVICE` says otherwise: a "card" reference equal to our own to the last bit was our own.

**The card and pictures, Dec 25**
- Compare replies of the same length: 400 tokens after a long prompt read 20 tok/s, 800 read 28, same program (the start costs the same).
- An attention kernel waited for keys and values read from all over, not for its arithmetic: laid out in tiles per head and fetched ahead, 344 to 199 ms. Moving its scores into registers gave 6%.
- A new `.cu` file that includes `kcommon.cuh` gets a second `k_quant_a8`: rename it there. Changing `engine/gpu.h` recompiles the engine (3 minutes): put a small name in the new file instead.
- Over 48 KB of shared memory a block must be asked for (`cudaFuncSetAttribute`), else "invalid argument".
- AMD's ways can be run on an NVIDIA card behind a macro: it checks the logic, not the compile.
- Count before cutting: `TIERLM_GGML_CALLS=1` lists every call into ggml in a load and a reply. A search of the source also lists calls that never run.
- Look for kernels that already fit before writing new ones: an embedding model is the picture transformer with one axis of positions. It took three small additions.

**Several connections, Dec 25**
- A kernel chosen on one card with one model isn't the winner everywhere: the tensor cores won with Qwen4 on the 5090 and lost 14% with a dense 9B on the 5080, and 5 to 9% a word with dense models on the 5090 too (Dec 27). Time both for each kind of model.
- `block_count` counts a draft block too: take off `nextn_predict_layers`. The exact-answer program forgot it twice (Nemotron, Qwen3.8-27B) and a right engine scored 0.10. When both kernels are off by the same, suspect the test.
- The stage timer's sum the same, the step still longer: look around the step. Fresh 1 MB buffers every step cost 0.7 to 0.9 ms (Windows hands out new pages); keep them.
- A stage that shouldn't be there ("experts" in a dense model) means the placement changed: compare the logs' `loaded` lines before the kernels.
- Short prompts with experts in RAM: the experts fetched are the cost, not the tokens. Read all the waiting prompts in one pass, never one by one.
- Native 4-bit products need `--generate-code=arch=compute_120a,code=sm_120a`: `-arch=sm_120a` quietly compiles for sm_120.
- A kernel twice as fast on its own can change little: the 4-bit inputs' preparation and the experts copied from RAM took most of the stage. Time the whole prompt before believing the kernel's own test.
- Too little RAM is tested with `TIERLM_TEST_PC_RAM_MB=total,free`; `TIERLM_TEST_RAM_FREE_MB` changes only the warning. Try a plan without loading: `TIERLM_PLACEMENT_RECORD`, then `placement_replay` with other numbers in the file.
- A 0 that means "not known" must never also be a result: a RAM budget of 0 turned the SSD tier off exactly when it was needed.
- Working memory used only for prompts can hold layers for replies in between: copying them back takes hundredths of a second, and without it a prompt reader costs replies more than it gives.
- Kept-free memory: use what the engine really took once it is known. An estimate added on top cost a dense model whole layers.
- Two builds are compared only when their `loaded` lines agree: Qwen4 looked 40% slower because its n-gram table had gone to RAM, on both builds.
- Weights that fit in RAM can still be too much: watch Windows' free memory during a load (it fell to 0.04 GB). And check that a fix's test really takes the new path: replay the recorded load with the old rule.
- Memory lent out in whole pieces must be a whole number of them: room for 7.6 parts held 7, and the wasted 0.6 cost a dense model a layer on the card (10 to 20% of a reply).
- Two different tests that agree to the last digit ran the same thing: `TIERLM_PROMPT_LENS` is ignored with `--step`. And a change to the attention's first kernel goes in both copies, `k_attn_prep` and the prompt reader's `k_pf_attn_prep`.
- An exact answer that takes minutes is saved once (`plain_ref`, `EXACT=file`): every later check takes seconds.
- A load that worked may not have fitted: Windows gives memory from its shared part when the card is full, without an error. An engine that "took" far less than it asked for is the sign; don't size the next load by it.
- What goes to RAM is chosen by the bytes a word reads, not by size: a feed-forward part is read whole, a context memory only as far as the chat has filled it (Gemma 3 27B: 13.7 tok/s against 4.5). But a prompt reads each cell many times: copy it to the card in slices first (907 tok/s against 306).
- No file of a new model at hand: rewrite one of its nearest relative in its layout (`to_qwen3next.cpp`). It must answer as the relative does, so the reference is tested too.
- To force the SSD with a RAM pool, set both `TIERLM_TEST_PC_RAM_MB` and `TIERLM_RAM_POOL_MB`: with one of them every expert was still in RAM. Read the `RAM pool:` line.
- No relative at hand either: random numbers in the model's shape (`make_deepseek.cpp`) test the arithmetic in minutes. Judge them against the exact answer with rounded inputs (`Q8IN=1`), not against 0: random experts tie, and rounding alone gave 0.025.
- **No `static const __m512i` (or any constant worked out by a constructor) in a file compiled for one processor level.** Visual C++ works it out while the program loads, before anything asks what the processor can do. Preview 8 has that fault: it should stop at once, without a word, on every PC without AVX-512. Plain arrays, or one table filled in `cpu.cpp`. `rebuild/referee/cpu_start_check.py` finds it, and the packaging scripts run it.
- An older card's build started without `TIERLM_Q4X_TEST_CC` writes nonsense (`chat.py` drops `TIERLM_` settings unless `KEEP` names them): two wrong answers of five, none with it set. `TIERLM_VRAM_MB` works in `tierlm-logits` only, not in the server.
- **A change to a kernel every family uses is timed on a model that is all on the card, old and new in turns** (`OLMoE`, 800 tokens greedy: runs within 0.3%). Where experts move, the same file gives 84 or 99 tok/s, and a 4% loss hid in that. Code for one family goes in the kernel's own build (`template <bool>`), not behind an `if`.
- Does a test on random numbers notice a mistake? Break the exact answer one part at a time and see the distance grow: V4's router bias was too small to show.
- A RAM pool needs 512 places, so a small test file needs `TIERLM_RAM_POOL_MB` of 512 experts or more, with `TIERLM_HOT=live` and `TIERLM_COLD_MAPPED=N`.
- A shared expert may be wider than a routed one. Prompts right and word by word wrong at the first token: look at what only the step does.
- A comparison's switch may do nothing when everything fits: look for the line it prints before believing two equal numbers.
- A made-up file has one weight type; a real one mixes them (V4 Flash: IQ2_S, IQ3_XXS, IQ3_S and MXFP4 experts). A family's own type check must be the shared one (`ex_type_ok` for experts), or the first real file is refused. And give a test's answer room: 40 tokens cut a right one off.
- A prompt of random words from a short list uses few experts: V4 read such lists at 72 to 141 tok/s and real text at 14 to 18. Time prompts on real text.
- A new path that is refused falls back quietly, and its times look like small gains: make the test look for the new path's own line in the log and stop without it. A made-up file that fits the card has no layers whole on the SSD: the real one had 3, and they alone kept the reader off.
- `start /wait` on a .bat leaves its window open and never returns: call the .bat with `cmd /c`.
- A small distance from the exact answer can hide a whole extra layer (Nemotron Super's draft block run as the 89th: 0.0053, and 0.0038 without). Check the log's layer count against the file and the reference.
- "Same text" from a guess test counts only with guesses made and thrown away: read its `drafted` and `accepted`. `TIERLM_DRAFT_SCRIPT` takes the ids with commas, not a file.
- A draft block's cost is also the VRAM it takes from the model's experts: compare guessing with a load that leaves the block out, not only with guessing switched off. `/api/spec` changes the number of guesses without a new load.
- A model that runs layers several times needs no loop in the engine: hand it every visit as a layer, the weights shared, the memories each pass's own (SenseNova-Loop: right on the first run). Memory lent to such layers is shared too (`dn_lend`).
- The same model can come in two file layouts under the same file name (Inkling 2: Unsloth's of November and the later one). Test the file on each PC, not only the model.
- An exact answer belongs to one list of ids: name the pair in the result, or a right model reads as wrong (Gemma 4 26B: 0.38, with the right pair 0.02).
- A script that waits for a process by name must not have that name in its own launch line: it waits for itself.
- Git Bash's `sed -i` takes the Windows line endings out of a .bat: check with `file` afterwards. A start file gives the program's full path (`%~dp0`): some consoles don't look in the current folder.
- A run with a setting proves that setting only when the log shows it was used (`TLM_CPU_LEVEL=avx2` with experts following: the processor worker had nothing to do).
- A tensor's steps come from `tmem::shape`, never by hand: with the last two set equal, a 4-part tensor's size was a third of the real one (the F16 picture file, `3070-2026-12-27-picture-crash`). A read past the end works most times, so tests passed.
- A crash address in a log: link the same objects again with `/map`; the low 16 bits don't move, and only the few instructions there that touch memory can be it.
- Memory used only for prompts isn't kept for good on a small card: an address range, memory behind it while a prompt is read, experts in it between (8 GB, f16: a refused load became 12 times as fast a prompt, replies unchanged). Try each reader at 128K f16 on the smallest card before it is switched on: q4_0 hid that.
- A build that ends "cannot open file ...exe" leaves the old program, and a test after it proves nothing: stop at a failed build, and never build while a test still runs.
- Judge prompts from the SSD with real text: numbered lines pick few experts and read ten times as fast (NemoChonk: 117 to 243 tok/s against 10 to 20).
- A test that turns guessing on for a model without a drafter times something the page doesn't do by default: run it without guesses too.
- A stage timer inside a graph can make its own delay: a check's launch went from 0.07 to 1.85 ms and the n-gram step grew with it. Check a surprising stage with the light timer (`TIERLM_Q4X_GAPS=1`) before working on it.
- Two ways that write different texts keep different numbers of words a check: compare the ms at equal words (`equal.py` in `5080-2026-12-27-check-time`), not the average tok/s (17% there, mostly luck). And a "same text" test needs the old way against itself first.
- A gain measured with the clock out of it (wide checks, held VRAM) proves the text and the direction, not the size: 8 to 14% there was about nothing at normal settings on 16 GB. Give Chad the normal-settings number, or none yet.
- Before saying a newer build fixes a tester's problem, run their settings with the build they may already have.
- An index that means "nowhere" must stop the reply, never count as zeros: a lost expert wrote broken code for five days with no error (0.9.13).
- Judge code replies with a compiler, complete ones, after the page's own order of use ("Find the fastest settings", a chat, a long prompt, a chat) and with a RAM pool: short single replies after a plain load showed nothing.
- No test on the PC while Chad loads a model there, and no build on the drive a test reads from.
- A bigger piece reads faster in the bare timing (8,170 tok/s against 6,840) but takes more lent experts, so in a chat 4,096 was as fast to read and the reply began 20% faster: choose such sizes in `mix.sh`, not in the timing tool.
- A wait condition that greps a word must not find it in the script's own printed source: two queued jobs started early and spoiled a page run (Dec 27). One queue, one job at a time.
- A window larger than the screen is cut to it by Windows: 4K drawing can't be tested on a 1080p screen.
- Windows promises RAM and page file together, and the card's memory counts too. A refused request for pinned RAM stays counted until the program ends, so a retry fails as well: ask for the room first (an ordinary reservation makes the page file grow; it shrinks back about 20 s after it is free), and never pin what can't be promised.
- When a prompt reader is switched on for a file type, run one file of every family that has that type: Qwen4's IQ3 files were right, Flash-Next's never replied, and the error was thrown away at load.
- A rule that shares the card's memory is timed with every file kind on the small card, not only the one it was made for: the first 8 GB rule gave UD-IQ3_XXS half as much again and took 30% from two others.
- Stopping a background test doesn't stop the server it started: look for it under every name the program was copied to, or it answers the next test.
- **One wrong answer, or one slow greedy reply, is one sample (Dec 28).** Before blaming a build: 60 questions of the same kind to both (`days.py` in `rebuild/results/5080-2026-12-28-release-0915`), the suspect switch off, the exact answer; for speed with guessing, 12 sampled replies a build.

**Replies, Dec 28** (`5080-2026-12-28-replies`)
- A small matrix left in floats can cost more than a large 8-bit one: read one number at a time, each read waits for the last. Read 16 bytes at a time and share the input between rows.
- With sampling, whether a guess is checked may depend only on what is known before its word is drawn. Cutting guesses back afterwards, by anything the drawn words changed, makes replies lean.
- To test sampling, log the model's own chances beside each word that comes out (`TIERLM_SPEC_ROWS`, `rows.py`): it needs no second run. Counts from two loads differ by themselves: other experts in VRAM, other rounding.
- One sampled reply differs from the next by about 5%: 15 replies each way can't show a gain of 1 to 2%. Use the same greedy text for kernels, recorded guesses for guess rules.
- A new path that shows "the same text, no gain" may never have run: give it a counter and read it before believing the times.
- A prompt kernel waits for its loads more than for its products: time it once without loads and once without products. Working copies can be laid out as the blocks fetch them, whole tiles in one piece.
