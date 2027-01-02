# tierlm: how the work is done

How the engine is laid out, how speed is measured, who does what, how a change gets from idea to release, and the two PCs.
No rules (`CLAUDE.md`) and no status (`STATUS.md`) live here. This file changes rarely.

## 1. Where the code is

| Part | Where |
|---|---|
| The engine's frame (graphs, checks, sampling on the card, experts in RAM) and Qwen4's step | `engine/families/qwen4exp/`, `q4x_engine.cu` |
| Other families, as recipes inside that engine | `engine/families/` (nemochonk, sensenova, nemotron, ...) |
| Kernels shared by the families | `engine/kernels/` |
| Long prompts read at once | `record_prefill` in `q4x_engine.cu`; `gemm_*.cuh`, `attn_r.cuh`, `attn_u.cuh`, `gdn_tc.cuh`, `prefill_*.cuh` |
| Guessing (DFlash, MTP, prompt lookup) | `q4x_dflash.cuh`, `src/speculate.cpp` |
| Loading and placement (VRAM, RAM, SSD) | `src/model/`, `src/core/placement.*`, `src/tmem.*`, `src/engine_model.h` |
| Experts in RAM: processor worker and mailbox | `engine/cpu/`, `engine/kernels/mailbox.cuh` |
| RAM pool: experts that fit neither card nor RAM | `src/ram_pool.*`, `sec_pool` in `src/model/load.cpp` |
| VRAM experts following the reply; spare VRAM lent to experts | `src/model/live.cpp`, `src/model_lend.cpp` |
| Our file reader and tensor table | `engine/core/` |
| App: server, page, settings | `tools/server.cpp`, `web/` |
| Referee: accuracy and speed tests | `rebuild/referee/`, and `C:\dev\referee` on each PC |

**How a reply runs:** the drafter guesses up to 7 more words on the card; the step checks them together as one captured graph;
the sampler, also on the card, keeps or rejects them with the user's settings; only the kept words come back.

**How a model bigger than the PC runs:** the busiest experts in VRAM, the ones used last in the RAM pool, the rest read from the
model's file when picked. An expert leaving VRAM takes the pool place of the one going in. A model's n-gram table goes to the
drive before any expert does.

## 2. How speed is measured

**The floor test** is Chad's, in his chat page: the floor's model and settings (`CLAUDE.md`), its DFlash 2 drafter, sampling on,
thinking off; at least five code prompts, each in a new chat, each reply finished and 2,000 tokens or longer. The score is the
plain average. List every run, slow ones included.

**Every speed claim** gives: the build's commit, PC, context, KV type, sampling, guesses, reply length, free card memory;
*measured* or *estimated*; ms a check and words a check as well as tok/s; code and prose both. A comparison runs old and new
in turns, the same evening, several starts each: one start is one sample.

**What counts toward the floors:** a timing on the 5090, with a full build. The 5080 PC shows direction, not the number.

## 3. Who does what

One agent never both writes a change and declares it good.

| Role | Who | Does |
|---|---|---|
| Owner and final tester | Chad | Sets rules and order. Tests builds by hand. His result decides |
| Coordinator | The main session | Picks the next piece, writes the briefs, merges, keeps the notes true, talks to Chad. Never passes its own code |
| Builder | An agent per piece | Writes the change and its test. Reports what is unproven. Doesn't merge, push, or edit another builder's files |
| Independent tester | A fresh agent that hasn't seen the builder's reasoning | Rebuilds, reruns the tests, tries to break it. Reports; doesn't fix |
| Reviewer | A fresh agent, for risky changes | Reads the diff for races, unbounded waits, copied code and AMD damage |

- Two or three builders at once, on pieces that touch different files. Small fixes stay in the main session.
- **One job on a graphics card at a time.** Timings taken side by side are worthless. One agent at a time edits `q4x_engine.cu`.
- Builders may work in local worktrees; only `rebuild` is pushed. Commit work in progress: only saved work survives a restart.
- An agent's report is a claim. Check it against the files and the log before repeating it to Chad.
- **A builder's brief:** the goal and the number it should move; the files it owns; what to read first; the switch name and the
  log line that proves the new path ran; the tests it must pass; known traps; what to report, including what it couldn't test.

## 4. The life of a change

1. **Measure** where the time goes on the card. No optimising from a guess.
2. **Brief:** the goal, the expected saving with its reasoning, the tests.
3. **Build** it behind a switch that is off, with a log line or counter that shows it ran.
4. **Prove it right:** against the exact answer (`*_ref.py`, `plain_ref`), at many prompt lengths, with poisoned shared memory.
5. **Independent test.**
6. **Time it** on the card, old and new in turns, alone and with the other switches on.
7. **Keep it only if it helps.** Slower or no difference: leave it off and record the result.
8. **Compile** for the cards it can affect (`scripts\check-cards.bat nvidia`, `amd`).
9. **Record** in a dated folder under `rebuild/results/`, then `/handoff`.
10. **Chad tests.** Give him one file or one click, what to run, and the number to expect. On by default only after his test.

**Stop and tell Chad** when output is wrong, a test can't be run, the card is full, two tries at the same idea have failed, or
the next step can't be undone.

**Before a release:** every family in `rebuild/MODELS.md` loads and answers right from the zip's own program
(`rebuild/referee/every-model.py`); spill to RAM and to the SSD; pictures and a long chat (`long-chat.py`, `PICS=quads`);
"Find the fastest settings"; the older cards' code (`rebuild\referee\old-card-test.bat`); none slower than the release before.
A release build holds the code for every card in scope (NVIDIA: sm_75, 86, 89, 120; AMD: the 11 targets in `check-cards.bat`).
AMD is tested only when it has run on a real AMD card: compiling is not testing. Keep contributors' authorship in git.
Before a push: check authors, secrets, session links and stray binaries.

## 5. The two PCs

One PC at a time commits. Before leaving one: `/handoff`, then a push at Chad's word. Only what is on GitHub moves: models,
exact answers, builds, zips, `C:\dev\referee` and `.claude/transcripts` stay on their PC. Arriving: `git status`, then
`git pull --ff-only`; uncommitted changes or a refused pull: stop and tell Chad. If the pull brought a new `STATUS.md`, read it again.

**The 5080 PC (development): a real 16 GB card and 31 GB of RAM, so models spill.** Not for the floor test or for speeds to
compare with the 5090's. No AMD card of its own, but ROCm 10 is in `C:\rocm-sdk`, so AMD builds work, and the processor's built-in Radeon
(gfx1036, switched on in Windows) runs them: `build-amd-igpu` (`C:\dev\referee\amd-igpu-build.bat`) and `rebuild\referee\amd-probe`. It shows whether AMD code
is right and what AMD's driver costs, never a card's speed. One job at a time on it too.

| Path | What |
|---|---|
| `C:\dev\tierlm-rebuild` | this repo. `build-release`: the full build, every NVIDIA card (`rebuild\referee\pc5080\rel.bat`) |
| `build-dev`, `C:\dev\referee\dev.bat TARGETS` | the quick build: RTX 50 only, few weight types. Never zip it |
| `C:\dev\referee` | `quick.bat` (server only), `build.bat VERSION` (the zip), `commit.sh` (commits as Chad), test output |
| `rebuild\referee\pc5080` | that PC's scripts (README there) |
| `C:\dev\referee\basalt-src` | Basalt's source, to learn from |
| `C:\dev\models` | small test models; each download needs Chad's OK, with its size |
| `C:\tierlm\models` | his models: read only |

One model at a time there (two locked it up). Chad may have a model loaded in `C:\tierlm`: ask, don't stop it. Check the room
on C: before a build. A quick look before any long test: one short chat with Llama 3.2 3B, read.

**The 5090 PC (Chad's own): a 32 GB card, the floor test, the big models.**

| Path | What |
|---|---|
| `C:\dev\tierlm-rebuild` | this repo. `build-gate-cu12.9`: this PC's own build, RTX 50 only, tuned to its processor, never zip it. `build-preview-portable`: what zips come from |
| `C:\dev\tierlm-preview` | his preview (port 8041), its settings and chats |
| `C:\dev\referee` | test scripts and exact answers; `update-preview.bat` rebuilds and restarts the preview (ask first) |
| `G:\Models` | models, `<publisher>\<model>\` |
| `C:\dev\gh-cli\bin\gh.exe` | GitHub CLI, signed in as him |

**Build:** vcvars64 of VS 2022, CUDA 12.9 first in the PATH, then `cmake --build <folder> --target tierlm-server`. The quick
build's flag is `-DTIERLM_Q4X_DEV_TYPES=ON` (put it back OFF). A zip for release: `scripts\package-windows.bat VERSION`; a
preview zip: `scripts\package-preview.bat`; AMD: `scripts\package-preview-amd.bat`, and `docs/BUILD.md` for the rest.
