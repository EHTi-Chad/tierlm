# tierlm: notes for Claude Code

tierlm runs large language models from GGUF files on a PC, across VRAM, RAM and SSD. This branch, `rebuild`, holds its new
engine: our own CUDA/HIP kernels, no ggml in the reply path. **Read `HANDOFF.md` too**: the plan, what each part does, what was
tried and failed, and what isn't tested. Timings: `rebuild/results/`. Older design notes: `rebuild/plan/`; these two files win.

## Rules (Chad's; changing one is his decision)

- `C:\tierlm` is the copy he uses. Never write there. All work happens under `C:\dev`.
- Ask before using the graphics card or restarting the preview: it's the PC he works and plays on. A yes covers that day's work only.
- Push, publish and release only when he says so. Commits are authored `ehti-chad <chad@ehti.ca>`, plain messages, no session links.
- Main branch: `rebuild` on https://github.com/EHTi-Chad/tierlm (public: nothing private in it). Leave `main` alone.
- The goal: replace the old engine completely. NVIDIA and AMD fully on the new engine, every model, no ggml, no fallback.
- Correct output before speed. Techniques from other engines may be learned from; their code is not copied.
- Model files as they come from Hugging Face. CUDA and ROCm only, no Vulkan. Cards: RTX 20 to 50, RX 5000 to 9000. Every change
  compiles for both. Work for small cards must not slow the 5090.
- NVFP4 is for RTX 50 cards only. AMD uses only the regular GGUF models the old engine already runs. AMD testing is parked.
- Speed floor: 464 tok/s on average writing code, Qwen4-35B-A3B NVFP4, 256K, f16, RTX 5090, in his own chat-page test.
- Say what is measured and what is an estimate, with the settings. His own test of a build decides. One step at a time, plain words.

## State, Dec 22 2026 (13:30)

| Model, PC | Latest speed | Settings |
|---|---|---|
| Qwen4 NVFP4, 5090 | code 504 tok/s on average, essay 278 (morning build, not rerun since) | API, 256K, DFlash 4 to 7, cost rule on |
| Qwen4 NVFP4, 5090 limited to 16 GB | code 256, essay 148 (morning build) | API, 64K |
| Qwen4 NVFP4, 5090, **Chad's chat page** | code 410, essay 221 (Dec 21 build): the floor isn't met yet by his test | 256K |
| **NemoChonk** UD-Q8_K_XL (58 GB), 5090 | 102 on average | API, 64K, no guessing |
| NemoChonk, the 5080 PC imitated (16 GB card, 32 GB RAM, SSD) | 44 to 54; old engine 39 to 50 | API, 64K / 32K, no guessing |

NemoChonk is right on the new engine: perplexity 3.080 on both engines over 4,654 tokens. It has **not run on the real 5080**.

Ready, not sent: `dist\tierlm-0.9.13-preview2-windows-rtx50.zip` (630 MB, sha256 172424260bc04fc2...), the build for the 5080.
GitHub's pre-release page still has preview 1 (Qwen4 only). The commits since `aebc5764` aren't pushed.

## Next step

1. Ask Chad for the card. Rerun Qwen4 NVFP4 on the 5090 (speed and accuracy): kernels it shares with NemoChonk changed on
   Dec 22 after its last run. Then compile the changed engine for AMD and the older RTX cards (not done either).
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
