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
3. **`rebuild/MODELS.md`**: every model, and where it stands on our engine.

Every timing: `rebuild/results/`. Older design notes: `rebuild/plan/`; the files above win.

## Rules (Chad's; changing one is his decision)

Chad Jameson owns the project and decides. He is not a kernel programmer: plain words, one step at a time, numbers with their
settings.

**The work**
- Correct output before speed. A build that writes wrong text has no speed.
- NO GGML (Chad, Dec 25): tierlm is a custom, standalone engine, all our own code from start to finish. A new model he brings gets its support
  written in our engine, loads and runs like any other, and nothing ever calls ggml. It was removed on Dec 25; it never comes back, not as a fallback, not in
  tests. Nothing is measured against it: our speed is compared with our own earlier numbers. ALL settings in the panel must work on it.
- Speed floor: 560 tok/s on average (Chad, Dec 27, night; before: 520, 464. Basalt did 675 on his card that day) writing code, Qwen4-35B-A3B NVFP4, 256K, f16, RTX 5090, in his own
  chat-page test. No floor for AMD, other models or other cards: correct, and as fast as we can.
- ALL models are tested at 128K context with 16-bit (f16) context memory (Chad, Dec 23): that is a model's real number, spills included.
  No real work gets done at 32K. A model whose own limit is smaller: at that limit, and say so. The floor test stays at 256K.
- Finish one model family before starting the next. **Strategy (Chad, Dec 25, evening):** move every model family the old engine supported to our engine, no ggml at all, **NVIDIA first**; AMD after. Models he brings come in between.
- Every change compiles for both NVIDIA and AMD: run `scripts\check-cards.bat nvidia` and `amd` after each one.
- Work for small cards must not slow the 5090.
- Testing on AMD cards is parked until he says so.
- The 5080 PC gets the same 58 GB NemoChonk file (UD-Q8_K_XL), from VRAM, RAM and SSD. Not a smaller file.
- Model files as they come from Hugging Face. No Vulkan.
- Techniques from other engines may be learned from; their code is not copied.
- Be a trailblazer (Chad, Dec 23): where you see a better, faster way than the code you learn from, write that. Time it on the card against the plain way;
  the winner stays. A new model too (Chad, Dec 25): "don't copy their way... Do the fast way now." ggml is no yardstick, for speed or for method:
  the fast way is written first, and timed against our own plain way.
- Each new path gets a switch, so it can be turned off without a rebuild.
- Say what is measured and what is an estimate, with the settings. His own test of a build decides.

**His PC, git and GitHub**
- `C:\tierlm` is the copy he uses. Never write there. All work happens under `C:\dev`.
- The 5090's graphics card: Chad is back at that PC since Dec 28 and works and plays on it. Ask first, each day: every session there waits for his go
  before its first use. Always ask before restarting the preview. **The 5080 PC is the development PC meanwhile, its card included (Chad, Dec 28), until he says otherwise.**
- Push, publish and release only when he says so. The repo is public: nothing private in it.
- Commits are authored `ehti-chad <chad@ehti.ca>`, plain messages, no session links.
- One branch only (Chad, Dec 24): `rebuild` on https://github.com/EHTi-Chad/tierlm. Unfinished work goes on it switched off, not on a branch of its own. `main` is what visitors see: since Dec 27 it is this branch (Chad), brought level with it by a merge at each release, never by a force push.

**Automatic** (`.claude/settings.json`, scripts in `.claude/hooks`): a new session or `/clear` starts with `STATUS.md` in the context.
When a session ends or is compacted, it is saved as text in `.claude/transcripts/`: private, never committed, for searching only.

**After each finished piece:** run `/handoff`. It brings `STATUS.md` and `rebuild/MODELS.md` up to date, commits, and tells him
whether it's a good time for a new session. Each fact lives in one file: a rule here, a lesson in `rebuild/LESSONS.md`, the plan or process in
`HANDOFF.md`, today's state in `STATUS.md`, a model's state in `rebuild/MODELS.md`. This file stays under 150 lines; if it won't
fit, the lessons move to `rebuild/LESSONS.md`. A rule is never cut.

## Where things are on the 5090 PC (Chad's own again since Dec 28)

| Path | What |
|---|---|
| `C:\dev\tierlm-rebuild` | this repo |
| `build-gate-cu12.9` in it | this PC's own build: RTX 50 only, tuned to its processor, so never zip it |
| `build-preview-portable` in it | the build the zips come from |
| `C:\dev\tierlm-preview` | his preview (port 8041), its settings and chats |
| `C:\dev\referee` | test scripts; `update-preview.bat` builds the server, copies it into the preview and restarts it (ask first) |
| `rebuild\referee\nemochonk`, `C:\dev\referee\nemochonk-data` | NemoChonk's test tools (README there) and recorded data |
| `rebuild\referee\gptoss_ref.py`, `gemma4_ref.py`, `vs_ref.py` | a whole model worked out exactly on the processor, to judge an engine by; data in `C:\dev\referee\*-data` |
| `rebuild\referee\qwen4-acc.sh`, `C:\dev\referee\qwen4-data` | Qwen4's accuracy test and its data |
| `G:\Models` | models, `<publisher>\<model>\` |
| `C:\dev\gh-cli\bin\gh.exe` | GitHub CLI, signed in as him (he can have it signed out) |

## Where things are on the 5080 PC (the development PC since Dec 28, Chad)

Starting there: `HANDOFF.md`, section 7. These paths are that PC's only. Its scripts are kept in `rebuild\referee\pc5080` (README there); its test models and exact answers are only there.

| Path | What |
|---|---|
| `C:\dev\tierlm-rebuild` | this repo; `C:\dev\CLAUDE.md` loads this file and `STATUS.md` for a session started in `C:\dev` |
| `build-release` in it | the release build, every NVIDIA card |
| `C:\dev\referee` | `quick.bat` builds the server only, into `full`; `build.bat VERSION` the zip; `commit.sh` commits as Chad; test output |
| `build-dev`, `C:\dev\referee\dev.bat TARGETS` | the quick build: RTX 50 only, few weight types; never zip it |
| `C:\dev\models` | small test models (Chad's OK before each download) |
| `C:\tierlm\models` | models: read only |

## Build

- This PC: vcvars64 of VS 2022, CUDA 12.9 first in the PATH, then `cmake --build build-gate-cu12.9 --target tierlm-server`.
- A quick build for engine work, few weight types: `-DTIERLM_Q4X_DEV_TYPES=ON` (put it back OFF afterwards).
- Every card in scope, compile only, no graphics card used: `scripts\check-cards.bat nvidia`, then `amd`.
- A zip for another RTX 50 PC: `scripts\package-preview.bat VERSION`. It runs on any x86 processor, unlike this PC's own build.

## Learned the hard way

In `rebuild/LESSONS.md`: read it before kernel, memory, guessing or test work. New lessons go there.
