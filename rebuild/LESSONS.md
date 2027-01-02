# Learned the hard way

Read before kernel, memory, guessing or test work. One or two lines a lesson, under its topic. Before adding one, look whether
it is here already in other words. The full list up to Dec 28, 2026, with every number, is in `rebuild/archive/`.

## Before believing a number
- **A new path that never ran proves nothing.** Give it a counter or a log line and read that before the times. A result the
  same as before to the millisecond, or two tests that agree to the last digit, means the same code ran twice. A path that is
  refused falls back quietly and looks like a small gain.
- **One start, one reply, one prompt is one sample.** Speeds differ from start to start (84 or 99 tok/s from one file); sampled
  replies differ by about 5%. For kernels: the same greedy text, old and new in turns. For guessing: 12 sampled replies a
  build, or recorded guesses. Run the old way against itself first.
- **Compare like with like:** the same learned experts (copy one folder for every start), reply length, thinking setting, and
  matching `loaded` lines in both logs. Free card memory above 0. Nothing else on the card or the PC.
- When two ways write different texts, compare ms at equal words a check, not average tok/s.
- A gain measured with the clock taken out (fixed moves, wide checks) proves direction, not size. Give Chad the
  normal-settings number, or none yet.
- Greedy and API-only speeds read higher than his chat page. Thinking text runs at about half speed: check for `<think>`.
- One wrong answer is one sample: 60 questions to both builds before blaming one (`days.py`).
- A stage timer inside a graph can cause its own delay: check a surprise with the light timer (`TIERLM_Q4X_GAPS=1`). A timing
  learned at run time must leave out the first runs.
- Before saying a newer build fixes a tester's problem, run their settings on the build they have.

## Proving it right
- **Judge against the exact answer** (`*_ref.py`, `plain_ref`), by each side's own error, never by the difference between two
  engines. Name the pair of files the answer belongs to. Save a slow exact answer once (`EXACT=file`).
- The reference can be wrong too: `block_count` includes a draft block (take off `nextn_predict_layers`); check the log's
  layer count against the file. When two kernels are off by the same amount, suspect the test.
- One position or one prompt length can't judge a reader: 50 lengths in one load (`TIERLM_PROMPT_LENS`), real text.
- The word-by-word test can't see a broken prompt, broken guessing or a picture bug. Also run: a chat prompt past 16 tokens,
  pictures with known answers (`long-chat.py`, `PICS=quads`), complete code replies through a compiler, after the page's own
  order of use ("Find the fastest settings", a chat, a long prompt, a chat) and with a RAM pool.
- Made-up files: break the exact answer one part at a time to see that the test notices. A real file mixes weight types where
  a made-up one has one. Look at made-up f16 numbers: bytes the wrong way round gave NaN, which hides or fakes a difference. Random word lists and numbered lines pick few experts and read ten times too fast.
- No file of a new model: rewrite its nearest relative in its layout (`to_qwen3next.cpp`), or random numbers in its shape
  (`make_deepseek.cpp`), judged against the exact answer with rounded inputs (`Q8IN=1`).
- A fragile model (Flash-Next) needs several VRAM splits and fresh passages, not one long text.
- A crash that won't come back: copy Chad's exact state first (learned experts, `.vram` file, the same button).
- When a reader is switched on for a file type, run one file of every family that has that type. A rule that shares the card's
  memory is timed with every file kind on the small card.

## Testing RAM, SSD and small cards
- A "RAM pool" test counts only if its log has a `RAM pool:` line. To force the SSD set both `TIERLM_TEST_PC_RAM_MB=total,free`
  and `TIERLM_RAM_POOL_MB`; `tierlm-logits` makes a pool only with `TIERLM_HOT=live`; a pool needs 512 places.
- `TIERLM_VRAM_MB` works in `tierlm-logits` only. Try a plan without loading: `TIERLM_PLACEMENT_RECORD`, then `placement_replay`.
- On Windows a program is told its own share of the card's free memory: it sees another program's need only when the card is really full. A
  smaller card can't be imitated for that with a VRAM limit.
- Try each reader at 128K, f16, on the smallest card before switching it on: q4_0 hid a refused load.
- A faster prompt reader can make replies slower (its memory pushes experts out): time an 800-token reply after a long prompt
  (`long-reply.py`), and choose piece sizes in a chat (`mix.sh`), not in the bare timing.
- An older card's code is tested with a build for that card only (`old-card-test.bat`) started with `TIERLM_Q4X_TEST_CC`;
  without it the build writes nonsense. Compiling isn't enough.
- AMD's choices can be run on an NVIDIA card (`TIERLM_Q4X_TEST_AMD`): it checks the logic, not the compiler or the card.

## Experts in RAM and on the SSD
- What was used last matters more than what is used most. Smarter rules were no better; more room is what helps.
- Plan by the RAM that is free, not by what the PC has. Leaving RAM experts to Windows' file cache is slow and starves the PC. Write an outgoing VRAM expert to RAM, or it comes
  back from the drive. Read an expert in one piece.
- Copy experts to the card through small pinned buffers that stay in the processor's cache (14 to about 22 GB/s).
- What goes to RAM is chosen by the bytes a word reads, not by size. A prompt reads each cell many times: copy to the card in slices.
- Memory used only for prompts is lent to experts or layers between prompts, in a whole number of pieces.
- Kept-free memory: use what the engine really took, not an estimate on top.
- Windows promises RAM and page file together, the card's memory included. A refused pinned request stays counted: ask for
  the room first. When the card is full Windows hands out shared memory without an error: an engine that "took" far less than
  it asked for is the sign.
- A number one load notes for the next needs every setting it depends on in its name: q8_0's made the f16 load after it fail, which
  no test from a clean folder could show. Run settings one after another in one folder too.
- A 0 that means "not known" must never also be a result. An index that means "nowhere" must stop the reply, never count as zeros.

## Guessing
- With sampling, whether a guess is checked may depend only on what is known before its word is drawn. Anything decided
  afterwards makes replies lean.
- "Same text" from a guess test counts only with guesses made and thrown away: read `drafted` and `accepted`.
- Greedy texts repeat only with the experts held and the clock out: `TIERLM_DRAFT_COST=0`, `TIERLM_DRAFT_ADAPT=0`, lookup 0,
  `TIERLM_LIVE_MB=8`, `TIERLM_LIVE_SHARE=1000`, `TIERLM_LEND_VRAM=0`.
- Guessing off: `TIERLM_SPEC_OFF=1` in `tierlm-logits` (DFlash ignores `TIERLM_DRAFT_N=0`). `/api/spec` changes the count without a load.
- A draft block also costs the VRAM it takes from the model's experts: compare with a load that leaves the block out.
- To test sampling, log the model's own chances beside each word (`TIERLM_SPEC_ROWS`, `rows.py`).
- Don't time guessing on a model that has no drafter: the page doesn't do that by default.

## Kernels on the card
- A new family goes into Qwen4's engine as a recipe, not as an engine of its own: RAM, SSD, KV types and the check come with
  it. A model that runs layers several times needs no loop: hand the engine each visit as a layer. Use kernels that already fit,
  after checking each one's largest width: one router took any and would have read half of Nemotron 3 Ultra's rows.
- **Time before rewriting,** kernel by kernel, and split the time first: guesses at the slow part were wrong four times. Time a
  prompt kernel once without its loads and once without its products: it usually waits for loads.
- A kernel twice as fast alone can change little: time the whole prompt. The steps are captured graphs: how many parts are launched can't follow the chat's length, and too many cost short chats.
- A winner on one card with one model isn't the winner everywhere (the tensor cores won with Qwen4 on the 5090 and lost with
  dense models). Time both for each kind of model.
- A change to a kernel every family uses is timed on a model that is all on the card (OLMoE, greedy, old and new in turns).
  Code for one family goes in the kernel's own build (`template <bool>`), not behind an `if`: that cost 3 to 4%.
- Too few blocks for the card: cut K into pieces. Several small blocks hide each other's waits. Give a thread several rows
  so shared data loads once. Pass results in registers where tile layouts match. Lay data out in tiles and fetch ahead.
- A small float matrix read a number at a time can cost more than a large 8-bit one: read 16 bytes at a time.
- Shared memory isn't zeroed on the card (the emulator's is): test with it poisoned. Past 48 KB set the attribute, and print
  `cudaFuncSetAttribute`'s error.
- Bound every wait. A kernel that waits for the host gives up before 2 seconds (Windows resets the card), and only inside a
  captured graph.
- `asm` that loads memory needs `volatile` and `"memory"`: right on the RTX 50, nonsense on the RTX 3070 without them.
- `cp.async.bulk` makes the driver set aside 3 GB (`TIERLM_Q4X_MEM_LOG=1`). `cudaMemset` runs on the legacy stream: sync at allocation.
- Reading rows back from the card one at a time costs 15 us each: let the card look its own rows up. A kernel can read
  registered pinned RAM directly (`card_reads`).
- Ask CUDA about a pointer only from a thread that has used the card (`cudaSetDevice`): a web request's thread gets no answer.
- Fresh buffers every step cost 0.7 to 0.9 ms: keep them.
- Native 4-bit products need `--generate-code=arch=compute_120a,code=sm_120a`.
- **Slower on the 5090, off:** L1 prefetch, `TC_SPLIT`, `TC_EXPERTS`, `HC_FUSED`, `HC_DOWN`, staged Q8_0 loads, fetching an
  expert's rows ahead, bulk copies of single rows.
- Housekeeping: a new `.cu` that includes `kcommon.cuh` gets a second `k_quant_a8`; a change to `engine/gpu.h` recompiles the
  engine; the attention's first kernel exists twice (`k_attn_prep`, `k_pf_attn_prep`); clang compiles AMD cards one after another.
- AMD: a load runs in the background until its value is touched. Changing it at once (a half to a float) makes the thread wait there: keep it as loaded until it
  is needed, and look in the machine code for `s_wait_loadcnt` before the first product.
- AMD on Windows (ROCm's source in `C:\dev\rocm-read`; `5080-2027-01-01-amd-rocm-read`): the driver's free memory is the card less what this program holds, and
  memory past the card is given from RAM without an error. Go by Windows' budget (`process_vram_bytes`).
- AMD on Windows: a recorded list is built anew at every replay, launch by launch; asking a stream whether it is done makes the runtime wait for the card; a copy to
  or from page-locked memory of 1 KB and up stops the card twice; a copy from ordinary memory waits. Its source is open: read it before guessing.
- AMD on Windows, measured (`5090-2027-01-02-amd-speed-hunt`): freed memory stays with the driver and counts as ours (`GPU_RESOURCE_CACHE_SIZE=64` stops it); any-order launches are ignored in recorded lists; the host wakes 80 us late.
- `ab.py` turns self-guessing on, which the page leaves off: it slows gpt-oss, DeepSeek V4, Qwen3.6 and Inkling 2. Give it `speculative=false` for their speeds.

## Processor code
- **No `static const __m512i`, or any constant made by a constructor, in a file compiled for one processor level.** It runs
  while the program loads and stops it on PCs without AVX-512 (`cpu_start_check.py` finds it).
- MSVC keeps an array of vectors in memory: name each sum. Use a `memcpy` load. It lacks `_cvtsh_ss`.
- `TLM_CPU_LEVEL` takes the numbers 0 to 4; an unknown name silently means plain code. `pdep`/`pext` are slow on Zen 1 and 2.
- Time one thread first, then eight. A `thread_local` buffer inside a helper thread's lambda is that thread's own, and empty.

## Model files
- A tensor's steps come from `tmem::shape`, never by hand: a read past the end works most times.
- The same model can come in two layouts under one file name (Inkling 2): test the file on each PC.
- A family's type check must be the shared one (`ex_type_ok`). A shared expert may be wider than a routed one.
- Match a saved note by its whole key, not by how it starts.

## Windows, scripts and builds
- `NoDefaultCurrentDirectoryInExePath` is set in Claude's shell: give every script its full path, start the preview with
  `explorer.exe`, call a .bat with `cmd /c`, and give programs their full path in start files (`%~dp0`).
- A build that ends "cannot open file ...exe", or takes 0 seconds, left the old program. Stop at a failed build; never build
  while a test runs or on the drive a test reads from; don't edit sources while `check-cards` runs.
- `git commit --author` alone fails: set `GIT_COMMITTER_NAME` and `GIT_COMMITTER_EMAIL` (`commit.sh`), and check `git log`.
- Git Bash's `sed -i` takes the Windows line endings out of a .bat. After a merge, look for conflict markers.
- A script that waits must watch the process, not a line of output, and must not match its own name or printed source. One
  queue, one job at a time. Stopping a test doesn't stop the server it started.
- One model at a time on the 5080 PC, and no test there while Chad loads a model.
- `/api/load` saves the settings it is given over the user's own: tests use their own settings file. `chat.py` drops
  `TIERLM_` settings unless `KEEP` names them.
- The chat page: the screen refresh is what costs, not the speed graph. A window larger than the screen is cut to it, so 4K
  can't be tested on a 1080p screen.
