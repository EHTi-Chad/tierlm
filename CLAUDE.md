# tierlm: notes for Claude Code

This is the fixed scope. Only I change it. (Chad, Dec 22 2026)

SCOPE
- Runs on NVIDIA (CUDA 12.9) and AMD (ROCm), as two builds from the same code.
- NVIDIA cards: RTX 20 series up to the current generation.
- AMD cards: RX 5000 series up to the current generation.
- NVFP4 models: NVIDIA RTX 50 series only.
- GGUF models: on both NVIDIA and AMD, every model the old engine supported, moved to our own new code.
- The finished program has NO ggml and NO use of the old engine, including loading, prompt reading, images and fallbacks.
- Models bigger than the graphics card must run, on both NVIDIA and AMD: VRAM first, then RAM, then SSD. This includes models too big for VRAM and RAM together. This is a core part of tierlm, not an extra, and it applies to every model family.
- When a model spills to RAM or SSD, don't refuse to run it and don't tell me to use a smaller file. Run it, and tell me what speed to expect.
- A model isn't finished moving to the new engine until its RAM and SSD spill works there too.

Where each model stands: `rebuild/MODELS.md` (kept up to date with every change).

tierlm runs large language models from GGUF files on a PC, across VRAM, RAM and SSD. This branch, `rebuild`, holds its new
engine: our own CUDA/HIP kernels. Replies of two families run on it; the rest still uses ggml. **Read `HANDOFF.md` too**: the
plan, what each part does, what was tried and failed, and what isn't tested. Timings: `rebuild/results/`. Older design notes:
`rebuild/plan/`; these files win.

## Rules (Chad's; changing one is his decision)

- `C:\tierlm` is the copy he uses. Never write there. All work happens under `C:\dev`.
- The graphics card: lent since Dec 22, until he says he's back at the 5090 PC. After that ask first, each day. Always ask before
  restarting the preview.
- Push, publish and release only when he says so. Commits are authored `ehti-chad <chad@ehti.ca>`, plain messages, no session links.
- Main branch: `rebuild` on https://github.com/EHTi-Chad/tierlm (public: nothing private in it). Leave `main` alone.
- Finish one model family before starting the next. Order so far: Qwen4 and NemoChonk, then the rest of `rebuild/MODELS.md`.
- Correct output before speed. Techniques from other engines may be learned from; their code is not copied.
- Model files as they come from Hugging Face. No Vulkan. Every change compiles for both NVIDIA and AMD. Work for small cards must
  not slow the 5090. Testing on AMD cards is parked until he says so.
- After each finished piece: update this file and `rebuild/MODELS.md`, commit, and tell him it's a good time for a new session.
- Speed floor: 464 tok/s on average writing code, Qwen4-35B-A3B NVFP4, 256K, f16, RTX 5090, in his own chat-page test.
- Say what is measured and what is an estimate, with the settings. His own test of a build decides. One step at a time, plain words.

## State, Dec 22 2026 (afternoon)

| Model, PC | Latest speed | Settings |
|---|---|---|
| Qwen4 NVFP4, 5090 | code 509 tok/s on average, essay 286 | API, 256K, DFlash 4 to 7, cost rule on |
| Qwen4 NVFP4, 5090 limited to 16 GB | code 309, essay 177 | API, 64K, experts in RAM |
| Qwen4 NVFP4, 5090, **Chad's chat page** | code 410, essay 221 (Dec 21 build): the floor isn't met yet by his test | 256K |
| **NemoChonk** UD-Q8_K_XL (58 GB), 5090 | 102 on average | API, 64K, no guessing |
| NemoChonk, the 5080 PC imitated (16 GB card, 32 GB RAM, SSD) | 44 to 54; old engine 39 to 50 | API, 64K / 32K, no guessing |

Qwen4 is right after NemoChonk's changes: perplexity 2.808 (old engine 2.818) with NVFP4, 2.824 (2.819) with Unsloth's UD-Q4_K_XL.
The engine compiles for every NVIDIA and AMD card in scope: `scripts\check-cards.bat nvidia` / `amd`, **run both after each change**.
NemoChonk is right on the new engine: perplexity 3.080 on both engines over 4,654 tokens. It has **not run on the real 5080**.

Ready, not sent: `dist\tierlm-0.9.13-preview2-windows-rtx50.zip` (630 MB, sha256 172424260bc04fc2...), the build for the 5080.
GitHub's pre-release page still has preview 1 (Qwen4 only). The commits since `aebc5764` aren't pushed.

## Next step

1. Finish Qwen4 (`rebuild/MODELS.md`), needs nobody: (a) its IQ1 to IQ3 files on the new engine: `Q4_TYPES` leaves those types out,
   the kernels have them for NemoChonk; (b) spill to the SSD: let Qwen4 use the RAM pool (`hp.nemochonk` checks for `cold_all` and
   `follow_file` in `src/model/load.cpp`); (c) Flash-Next, the same family, 78 to 120 GB; (d) prompts, images and loading off ggml.
2. With his OK, push, and put preview 2 on the GitHub pre-release page for the 5080 PC (he is there; the zip is on the 5090 PC).
3. His test on the 5080: NemoChonk UD-Q8_K_XL in `C:\tierlm\models\unsloth\NemoChonk-Nano-95B-A7B-Preview-GGUF`, 64K, 16-bit, guessing
   off, "Keep the busiest experts in VRAM" and "Let the VRAM experts follow the conversation" on. Wanted back: each reply's
   tok/s and the lines with `engine:`, `RAM pool:` and `error`. Preview 1 is in `C:\terilm-913-preview` there (his spelling).

## Where things are on the 5090 PC

| Path | What |
|---|---|
| `C:\dev\tierlm-rebuild` | this repo. `build-gate-cu12.9`: this PC's build; `build-preview-portable`: the zips' |
| `C:\dev\tierlm-preview` | his preview (port 8041), its settings and chats: still the Dec 21 build |
| `C:\dev\referee` | test scripts; `update-preview.bat` builds the server, copies it into the preview and restarts it (ask first) |
| `rebuild\referee\nemochonk`, `C:\dev\referee\nemochonk-data` | NemoChonk's test tools and recorded data |
| `G:\Models` | models, `<publisher>\<model>\` |
| `C:\dev\gh-cli\bin\gh.exe` | GitHub CLI, signed in as him (he can have it signed out) |

Build: vcvars64 of VS 2022, then `cmake --build build-gate-cu12.9 --target tierlm-server`. A quick build for engine work, few weight
types: `-DTIERLM_Q4X_DEV_TYPES=ON` (put it back OFF afterwards). A zip for another RTX 50 PC: `scripts\package-preview.bat VERSION`.
