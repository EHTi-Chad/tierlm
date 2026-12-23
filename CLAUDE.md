# tierlm: notes for Claude Code

This is the fixed scope. Only I change it. (Chad, Dec 22 2026)

SCOPE
- Runs on NVIDIA (CUDA 12.9) and AMD (ROCm), as two builds from the same code.
- NVIDIA cards: RTX 20 series up to the current generation.
- AMD cards: RX 5000 series up to the current generation.
- The finished program has NO ggml and NO use of the old engine, including loading, prompt reading, images and fallbacks.
- All supported models (every model the old engine supported, moved to our own new code) must run on BOTH AMD and NVIDIA. GGUF format only, for now. The one exception is NVFP4: NVIDIA RTX 50 series only.
- Models bigger than the graphics card must run: VRAM first, then RAM, then SSD. This includes models too big for VRAM and RAM together. This is a core part of tierlm, not an extra, and it applies to every model family.
- When a model spills to RAM or SSD, don't refuse to run it and don't tell me to use a smaller file. Run it, and tell me what speed to expect.
- A model isn't finished moving to the new engine until its RAM and SSD spill works there too.

**The name (Chad, Dec 22):** the app is called tierlm because, as models grow larger, we split them, based on your performance
metrics and the model's composition, into the VRAM tier first, then the RAM tier, and finally the SSD tier. The order is the same for every
model; how each one is split differs, for performance.

tierlm runs large language models from GGUF files on a PC, across VRAM, RAM and SSD. This branch, `rebuild`, holds its new
engine: our own CUDA/HIP kernels. This file holds what stays true: rules, paths, build commands, lessons. Then read:

1. **`STATUS.md`**: where the work stands, the latest numbers, what isn't tested, the exact next step.
2. **`HANDOFF.md`**: the plan and its phases, how it all works, how speed is measured, who does what, gates, builds, git.
3. **`rebuild/MODELS.md`**: every model the old engine loads, where it stands on the new one, and what still uses ggml.

Every timing: `rebuild/results/`. Older design notes: `rebuild/plan/`; the files above win.

## Rules (Chad's; changing one is his decision)

Chad Jameson owns the project and decides. He is not a kernel programmer: plain words, one step at a time, numbers with their
settings.

**The work**
- Correct output before speed. A build that writes wrong text has no speed.
- NO MORE OLD (Chad, Dec 22 evening): the old engine isn't fixed and isn't run in tests; compare with its saved numbers and beat them.
  Every model and ALL settings move to the new engine, and every reference to the old one is cut, piece by piece as each moves.
- FASTER THAN GGML at everything (Chad, Dec 23): loading, reading prompts (prefill), writing replies (decoding). Each piece of ours is measured against ggml's
  speed before it replaces it, and ggml is used for nothing in the end.
- Speed floor: 464 tok/s on average (80% of Basalt's 580) writing code, Qwen4-35B-A3B NVFP4, 256K, f16, RTX 5090, in his own
  chat-page test. No floor for AMD, other models or other cards: correct, and as fast as we can.
- ALL models are tested at 128K context with 16-bit (f16) context memory (Chad, Dec 23): that is a model's real number, spills included.
  No real work gets done at 32K. A model whose own limit is smaller: at that limit, and say so. The floor test stays at 256K.
- Finish one model family before starting the next. Order (Chad, Dec 23): ggml out of the seven finished families first, then the rest of `rebuild/MODELS.md`.
- Every change compiles for both NVIDIA and AMD: run `scripts\check-cards.bat nvidia` and `amd` after each one.
- Work for small cards must not slow the 5090.
- Testing on AMD cards is parked until he says so.
- The 5080 PC gets the same 58 GB NemoChonk file (UD-Q8_K_XL), from VRAM, RAM and SSD. Not a smaller file.
- Model files as they come from Hugging Face. No Vulkan.
- Techniques from other engines may be learned from; their code is not copied.
- Be a trailblazer (Chad, Dec 23): where you see a better, faster way than the code you learn from, write that. Time it on the card against the plain way;
  the winner stays.
- Each new path gets a switch, so it can be turned off without a rebuild. While a family moves, the old engine still catches what
  the new one can't do.
- Say what is measured and what is an estimate, with the settings. His own test of a build decides.

**His PC, git and GitHub**
- `C:\tierlm` is the copy he uses. Never write there. All work happens under `C:\dev`.
- The graphics card: lent since Dec 22, until he says he's back at the 5090 PC. After that ask first, each day: it's the PC he
  works and plays on. Every new session waits for his go before its first use. Always ask before restarting the preview.
- Push, publish and release only when he says so. The repo is public: nothing private in it.
- Commits are authored `ehti-chad <chad@ehti.ca>`, plain messages, no session links.
- Main branch: `rebuild` on https://github.com/EHTi-Chad/tierlm. Leave `main` alone.

**Automatic** (`.claude/settings.json`, scripts in `.claude/hooks`): a new session or `/clear` starts with `STATUS.md` in the context.
When a session ends or is compacted, it is saved as text in `.claude/transcripts/`: private, never committed, for searching only.

**After each finished piece:** run `/handoff`. It brings `STATUS.md` and `rebuild/MODELS.md` up to date, commits, and tells him
whether it's a good time for a new session. Each fact lives in one file: a rule or lesson here, the plan or process in
`HANDOFF.md`, today's state in `STATUS.md`, a model's state in `rebuild/MODELS.md`. This file stays under 150 lines; if it won't
fit, the lessons move to `rebuild/LESSONS.md`. A rule is never cut.

## Where things are on the 5090 PC

| Path | What |
|---|---|
| `C:\dev\tierlm-rebuild` | this repo |
| `build-gate-cu12.9` in it | this PC's own build: RTX 50 only, tuned to its processor, so never zip it |
| `build-preview-portable` in it | the build the zips come from |
| `C:\dev\tierlm-preview` | his preview (port 8041), its settings and chats |
| `C:\dev\referee` | test scripts; `update-preview.bat` builds the server, copies it into the preview and restarts it (ask first) |
| `rebuild\referee\nemochonk`, `C:\dev\referee\nemochonk-data` | NemoChonk's test tools (README there) and recorded data |
| `rebuild\referee\gptoss_ref.py`, `gemma4_ref.py`, `vs_ref.py` | a whole model worked out exactly on the processor, to judge an engine by; data in `C:\dev\referee\*-data` |
| `rebuild\referee\qwen4-acc.sh`, `C:\dev\referee\qwen4-data` | Qwen4's accuracy against the old engine, and its data |
| `G:\Models` | models, `<publisher>\<model>\` |
| `C:\dev\gh-cli\bin\gh.exe` | GitHub CLI, signed in as him (he can have it signed out) |

## Build

- This PC: vcvars64 of VS 2022, CUDA 12.9 first in the PATH, then `cmake --build build-gate-cu12.9 --target tierlm-server`.
- A quick build for engine work, few weight types: `-DTIERLM_Q4X_DEV_TYPES=ON` (put it back OFF afterwards).
- Every card in scope, compile only, no graphics card used: `scripts\check-cards.bat nvidia`, then `amd`.
- A zip for another RTX 50 PC: `scripts\package-preview.bat VERSION`. It runs on any x86 processor, unlike this PC's own build.

## Learned the hard way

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
- Dropping a guess by that guess's own chance changes the output with sampling. Decide before it is drawn (`TIERLM_DRAFT_COST`).
  The older adaptive rule still leans that way from the 5th guess on: not measured, not fixed.

**Slower on the 5090, off:** L1 prefetch, split-K tensor cores (`TC_SPLIT`), the first tensor-core experts (`TC_EXPERTS`), the first
fused mixer (`HC_FUSED`), `HC_DOWN`, staged Q8_0 loads for the step.

**The chat page:** the speed graph isn't what costs time, the screen refresh is. Turning off the browser's graphics acceleration
was slower.

**Kernels and memory**
- A new family goes into Qwen4's engine as a recipe (`Model::nc`, `plain`, `gpo`), not as an engine of its own: RAM, SSD, KV types and the check on the card come with it.
- The card's shared memory isn't zeroed; the emulator's is. Test with poisoned shared memory. Bound every wait.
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
