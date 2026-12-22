# tierlm: notes for Claude Code

**`HANDOFF.md` has the project rules, the plan, who does what and how a change gets from idea to release. Read it too.**

tierlm runs large language models from GGUF files on a PC, across VRAM, RAM and SSD. This branch (`rebuild`) holds its
new engine: tierlm's own CUDA/HIP kernels, no ggml in the reply path. Read this file first, then `rebuild/plan/`
(PLAN.md: rules and architecture; BASALT_METHODS.md: the techniques we followed; DFLASH_SPEED.md, STEP_SPEED.md and
WINDOW_SPEED.md: measurements) and `rebuild/results/` (timings from the RTX 5090). Where they disagree, this file is newer.

## Rules (Chad's; changing one is his decision)

- `C:\tierlm` is the copy he uses. Never write there. All work happens under `C:\dev`.
- Ask before using the graphics card or restarting the preview: it's the PC he works and plays on.
- The main branch is `rebuild` on https://github.com/EHTi-Chad/tierlm. The old `main` holds the released versions: leave it alone.
- Push only when he asks. Commits are authored `ehti-chad <chad@ehti.ca>`, plain messages, no Claude session links.
- NVFP4 is for RTX 50 cards only. AMD cards use only the regular GGUF models the old engine already runs (Chad, Dec 22).
- GGUF and NVFP4 files as they come from Hugging Face, no converted formats. CUDA and ROCm only, no Vulkan, no ggml in
  the new engine. Every new path gets a switch and leaves the old one as the fallback.
- Speed floor, NVIDIA only: 464 tok/s on average (80% of Basalt's 580) writing code with Qwen4-35B-A3B NVFP4 at 256K, f16 KV
  cache, on the RTX 5090. The goal is still as fast and as accurate as possible. Never trade correct output for speed.
- Every change builds for both NVIDIA (CUDA) and AMD (ROCm). Cards: RTX 20 to 50, RX 5000 to 9000 (Chad, Dec 22).
- Techniques from other engines are fine to learn from. Their code is not copied.
- Report speed from his real settings in the chat page, code and prose both. Greedy or API-only numbers misled us twice.
  He tests each build himself and that result counts.
- Say what is measured and what is an estimate. One step at a time when he has to do something.

## Where things are on the 5090 PC

| Path | What |
|---|---|
| `C:\dev\tierlm-rebuild` | this repo; build folder `build-gate-cu12.9` (Ninja, CUDA 12.9, VS 2022, 50-series only: sm_120) |
| `C:\dev\tierlm-preview` | the preview he runs (port 8041), its settings and chats; `start-tierlm-preview.bat` |
| `C:\dev\referee` | test scripts; `update-preview.bat` builds the server, copies it into the preview and restarts it |
| `G:\Models` | models, `<publisher>\<model>\`; the main one: `nvidia\Qwen4-35B-A3B-NVFP4` with its `DFlash2` drafter |

Build: vcvars64 of VS 2022, then `cmake --build build-gate-cu12.9 --target tierlm-server`. About a minute for C++ only;
5 to 20 minutes when `q4x_engine.cu` or a kernel changed. The repo's `origin` there may still be a bundle file: point it
at https://github.com/EHTi-Chad/tierlm and check out `rebuild`. Without a GPU: `make check-cuda`, `make check-host` and
`make test` in `engine/families/qwen4exp` (CPU emulation of the kernels; it can't show speed, launch order or races).

## State, Dec 21 2026 (evening)

Qwen4-35B-A3B NVFP4, 256K context, f16 KV cache, RTX 5090, in the chat page, sampling on:
six code replies averaged 410 tok/s (298 to 494), essay 221. That afternoon: 245 and 182. Basalt: about 580 on code.
Through the API, with no page drawing: 498 to 563 on code at 256K, 559 to 596 at 128K, about 245 on the essay.

Settings: batch 1024, DFlash 4 guesses adaptive to 7, temperature 1, top-k 20, top-p .95, min-p .05, repeat penalty 1.
Switches in the start file: `TIERLM_ENGINE=2`, `TIERLM_Q4X_HC_READ=1`, `_EXP2=1`, `_ROUTER2=1`, `_DENSE2=1`, `_Q8S=0`.

What made the difference:
1. Sampling and accepting guesses on the card (`TIERLM_Q4X_CARD_SAMPLING`, on). The log says "N of M checks picked on the
   graphics card" after each reply; no such line means the slow host path ran (banned end tokens, top-k over 1024).
2. Four kernels, 11.74 to 8.60 ms a check at 8 tokens (greedy, timing tool): the mixer as one launch (`q4x_hcread.cuh`),
   pipelined NVFP4 experts (`wexp_pipe.cuh`), early-loading router (`router.cuh` k_router_x), dense D2 (`wtc.cuh`).
3. Context memory that grows with the chat for a model that is all on the card (`kv_solo_` in `src/model/`). At 256K the
   model needs 33.7 GB of a 32.6 GB card; full, Windows moved the drafter to system RAM and a guess took 9.6 ms, not 1.4.
   When speed drops, check free card memory and "guessing" in the log first.

## Next, in this order

1. The chat page's drawing costs 0.8 to 0.9 ms a check on code on the same card (measured, `rebuild/results/5090-2026-12-21d`):
   it goes with how often the screen is drawn (165 Hz), not with the speed graph. Settings, "Screen drawing in a reply":
   every 3rd frame saves about 0.4 ms (some 5%); off until Chad has judged the smoothness. An animated page left open in
   the preview panel costs more on top (0.3 ms for a small 3D scene) and nothing while hidden: not paused yet. This alone
   doesn't clear the bar: tokens kept a check move the speed far more.
2. The single-token step, about 4.5 ms; it sets the speed of prose, where only 1.3 tokens a check are kept. Basalt's is
   about 2.6 to 3.2. Not yet tried: the DeltaNet layer as one persistent kernel, more launches overlapping. The four new
   kernels were never timed at one token (`C:\dev\referee\matrix.bat` with `matrix-runs.txt` does it).
3. Very long chats: tested to 80K tokens. By arithmetic the card fills near 150K; past that it may slow down or stop with
   an "out of room" message. Needs a graceful answer.
4. Find the fastest settings and the Benchmark page ban end tokens, so they pick on the host and read low, and the
   "no speculative decoding" row runs with DFlash guesses. The card side already takes up to 64 banned tokens.
5. No fallback to the old engine, on any card (Chad, Dec 22: the goal is to replace it completely). NVFP4 with experts in
   RAM runs on the new engine since Dec 22 (`rebuild/results/5090-2026-12-22`), split or whole layers. What still goes to
   ggml: reading prompts, a context memory other than f16, part of the attention or context memory off the card, more than
   one conversation at once, images, two cards. During a reply the VRAM experts don't follow the conversation yet.
6. AMD testing is parked (Chad, Dec 22); every change still compiles for it. The test package: `scripts/package-preview-amd.bat`.
7. The other models. NemoChonk (Mistral 5) is on the new engine since Dec 22 and comes before the list above until it is right
   on both his PCs. Then `engine/families/`: it has gemma4, gptoss and qwen35, not connected to
   the app yet. Other PCs need builds for their cards (20/30/40 series: sm_75, sm_86, sm_89).

## Learned the hard way

- Slower on the card, now off: L1 prefetch, split-K tensor cores (`TC_SPLIT`), the first tensor-core experts
  (`TC_EXPERTS`), the first fused mixer (`HC_FUSED`), `HC_DOWN`, staged Q8_0 loads for the step (the drafter keeps them).
- The card's shared memory isn't zeroed; the emulator's is. Test with poisoned shared memory.
- A kernel that calls into the driver's code (the bulk copy, `cp.async.bulk`) makes the driver set aside call stack for
  every thread the card can hold: 3 GB on the 5090, at its first graph. `TIERLM_Q4X_MEM_LOG=1` shows who takes memory.
- `cudaMemset` runs on the legacy stream and raced uploads on ours: sync at allocation.
- Shared memory past 48 KB needs the launch attribute set. Every wait on a counter or barrier must be bounded.
- MSVC lacks `_cvtsh_ss` and finds `type_info` ambiguous. An exe that is running can be renamed but not overwritten.
- After a merge, look for conflict markers before committing.
- `/api/load` saves the settings it is given over the user's own. Back up `tierlm-settings.json` first.
