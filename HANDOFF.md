# tierlm new engine: how the project is run

The plan, how the engine works, how speed is measured, who does what, how a change gets from idea to release, the builds and git.
Plan and process only. Rules, paths, build commands and lessons: `CLAUDE.md` (read it first). Where the work stands today, the
numbers and the next step: `STATUS.md`. Each model's state, and what still uses ggml: `rebuild/MODELS.md`.

---

## 1. What the project is made of

| Part | Where |
|---|---|
| Referee: accuracy and speed gates | `rebuild/referee/`, `C:\dev\referee` |
| Loading and placement (VRAM, RAM, SSD) | `src/model/`, `src/core/placement.*`; `rebuild/contracts/GGML_DEPENDENCIES.md` lists each ggml call to replace |
| Our own file reader and tensor table | `engine/core/` |
| Kernels, shared by the families | `engine/kernels/` |
| Qwen4 step, and the engine's frame (graphs, checks, sampling on the card, experts in RAM) | `engine/families/qwen4exp/` |
| NemoChonk step | `engine/families/nemochonk/`: `nc_kernels.cuh`, `nc_recipe.inc`, prompts `nc_prefill.cuh`, `nc_prefill.inc` (included in `q4x_engine.cu`); `engine_nc_model` in `src/model_engine.cpp` |
| Experts in RAM: CPU worker and mailbox | `engine/cpu/`, `engine/kernels/mailbox.cuh` |
| RAM pool: experts that fit neither card nor RAM | `src/ram_pool.*`, `sec_pool` in `src/model/load.cpp` |
| VRAM experts following the reply, spare VRAM lent to experts | `src/model/live.cpp`, `src/model_lend.cpp` (`TIERLM_Q4X_PICKS=0`: off) |
| Guessing (DFlash, MTP, prompt lookup) | `q4x_dflash.cuh`, `src/speculate.cpp` |
| Long prompts read at once (Qwen4, off by default) | `record_prefill` in `q4x_engine.cu`; `gemm_q8.cuh`, `gemm_fp4.cuh`, `attn_r.cuh`, `prefill_*.cuh`; `TIERLM_Q4X_PREFILL=1` |
| Other families | `engine/families/` gemma4, gptoss, qwen35 |
| App: server, page, settings | `tools/server.cpp`, `web/` |

**How a reply runs:** the drafter guesses up to 7 more words on the card; the step checks them together as one captured graph;
the sampler, also on the card, keeps or rejects them with the user's settings; only the kept words come back.

**NemoChonk on a small PC:** the busiest experts in VRAM, about 6,700 more in the RAM pool (the ones used last), the rest read from
the model's file when picked. An expert leaving VRAM takes the pool place of the one going in. The pool takes the RAM that is
free less 3 GB or an eighth (or "RAM to keep free"). With the pool, prompts are read at once too since Dec 24 when it holds 90% of the experts outside
VRAM (NemoChonk's replies from the SSD got slower, so not there): `RamPool::fetch` copies a batch's experts from the pool or the drive into pinned memory on a helper thread
(`pf_fetch_send` in `engine/families/nemochonk/nc_prefill.inc`). `TIERLM_POOL_PREFILL=0`: always 16 tokens at a time, `=1`: always at once.
Switches: `TIERLM_COLD_ALL=0` (the old layout), `TIERLM_RAM_POOL_MB`. Qwen4 uses the same pool (`TIERLM_Q4X_POOL=0`: off), and starts it as soon
as its experts don't fit the RAM free at load; its n-gram table goes to the drive before any expert.

---

## 2. The plan

A phase ends when its gate passes, not when its code is written. The order between families is a rule (`CLAUDE.md`); which step
is next is in `STATUS.md`.

### NemoChonk on both of Chad's PCs
1. A preview with it on the 5080 PC, and his test there.
2. Fix what the 5080 shows. Its SSD's speed decides much; ours reads 2 GB/s.
3. Faster steps: the router and latent input, the stream reads and the shared expert are mostly launch latency (last table of
   `rebuild/results/5090-2026-12-22-nemochonk`).
4. Its MTP block on the engine.
5. Long prompts with the pool are limited by the drive. A first load runs twice.

**Gate:** right text on the real 5080 and at least the old engine's speed there, by his test.

### Phase 1: Qwen4 clears the floor
1. His chat-page test of a current build.
2. The single-token step (about 4 to 4.5 ms).
3. Very long chats: tested to 80K, by arithmetic full near 150K; needs a graceful answer.
4. The Benchmark and Find-fastest pages ban end tokens, so they pick on the host and read low; the "no speculative decoding" row
   runs with guesses on.

**Gate:** the speed floor, in his own test.

### Phase 2: AMD runs it
When testing resumes: remake the tester package from the current code (`scripts\package-preview-amd.bat`). The tester has an RX 9070
XT, a 7800X3D and 32 GB of RAM; the model is Unsloth's Qwen4 UD-IQ4_XS (32 GB; the engine has its types). **The old speed to beat:
54.9 tok/s**, 0.9.12 with that file on such a PC. `BUILD.txt` names the last commit that touched `engine/`, notes included: leave
`*.md` out there.

**Gate:** correct replies on a real AMD card, and a comparison with the old engine on the same card, file and settings.

### Phase 3: ggml out of the finished families
**Next, before any other model moves (Chad, Dec 23):** Qwen4, NemoChonk, Flash-Next, Qwen3.6, Qwen3.8, gpt-oss and Gemma 4 load, read and reply with no ggml at all,
in a zip that holds no ggml file. It runs only those families until the others have moved (phase 4).

What still goes to ggml for these two is in `rebuild/MODELS.md`. In order: Qwen4's 1- to 3-bit files, the RAM pool for Qwen4's
experts too (it was built for NemoChonk), Flash-Next, then prompts, images, and loading and memory through our own core.

**ALL SETTINGS in the panel work on the new engine** (Chad, Dec 22), for every model family, on both builds. None may send a model to the
old engine. The Engine choice itself is gone (Dec 24). The panel's settings are what `loadBody` and `samplingBody` in `web/index.html` send. Go through them one by one: each needs a
reply on the new engine (the speed line says `engine new`) and right text.
- Known to fall back, read from `engine_make` in `src/model_engine.cpp`: more than one card; more than one
  connection (seen on Dec 22); CPU only (an older plan left it out; "all settings" puts it back); anything that puts the context memory or the attention off the
  card (the split by layers, context split).
- Works through the host, not the card: `top_k` above 1,024.
- `rebuild/referee/settings-check.py` runs 41 settings, one load each; three done on Dec 22 (2 connections: old engine).
- The rest (batch, threads, cores, flash attention, experts used, VRAM limit, RAM to keep free, guessing and lookup, penalties, seed...): some are
  used in every test, but no one has checked them all. **Not checked** until a list with a result for each exists.

**The KV cache options:** done on Dec 22 for Qwen4, Flash-Next and NemoChonk (`rebuild/results/5090-2026-12-22-kv`); each later family needs them too.

**Gate:** every model of both families loads, reads and replies with no ggml call, on both builds, also when it spills to RAM and
to the SSD.

### Phase 4: the other models
gemma4, gpt-oss and qwen35 first, then the rest of `rebuild/MODELS.md`, **embedding models and image reading included**. A family
moves only when it is at least as accurate and as fast as on the old engine.

**Test PCs:** the 5090 PC, the 5080 PC, and the RTX 3070 laptop (8 GB, a Ryzen 9 5900HX and 32 GB of RAM), where nearly every
model spills. The laptop needs a build with its card's code (sm_86): previews 5 and 6 have it. NemoChonk isn't tested there: no room for the file.

**Gate, for each family:** every box of its row in `rebuild/MODELS.md` ticked, both spill columns included.

### Now first: 0.9.13 for NVIDIA (Chad, Dec 24: "NVIDIA first")
The new engine for the seven finished families, ggml for the rest, as the normal NVIDIA download. **0.9.12 stays up for AMD** and everyone else until the new engine has run
right on a real AMD card. Phases 3 to 5 go on after it. He says when it's published. In order:
1. **The program must be fast without the preview's start file.** **Done Dec 24 on the 5080 PC, but for `check-cards.bat amd`** (`5080-2026-12-24-step1`): `scripts\package-windows.bat` builds the new engine, and
   `TIERLM_Q4X_HC_READ`, `EXP2`, `ROUTER2` and `DENSE2` are on by default on NVIDIA (`=0`: off; off on AMD: never run there). The same text and speed with no
   switch set as with the preview's; the README's and `GETTING_STARTED.md`'s download parts are written. The zip: sm_75, 86, 89, 120, no Vulkan (his rule), so Intel, older NVIDIA cards (the Tesla V100, GTX) and the "lite" zip stay on 0.9.12: say so on the page.
   **Guessing picks what's best for each card, model and text by itself (Chad, Dec 24):** the guess rule, `TIERLM_DRAFT_COST`, is on by default (`=0`: off, `=1`: on, either way
   not timed), so no start file sets it. "Find the fastest settings" times it on and off (on, off, off, on), on code and on text, and saves the faster one (a tie, within 2%: on) for that model on that PC
   as `draft_cost` in the model's settings; the page sends it back with each load (`docs/API.md`).
2. **RTX 20 and 40 code on the 5090:** `rebuild\referee\old-card-test.bat 75` and `89`, each finished family, every reply read (as for RTX 30, `3070-2026-12-23-preview5`).
3. **Settings:** `rebuild/referee/settings-check.py`, 40 cases, on Qwen4 UD-IQ3_XXS; wrong text or a failed load is a stop. "2 connections" and "processor only" go to ggml: expected.
4. **Long chats and pictures** in the chat page, each finished family (`long-chat.py`, `PICS=quads`).
5. Speed against 0.9.12's saved numbers for each family; none slower.
6. A release candidate zip, tried by Chad on the 5090, the 5080 and the 3070 laptop. His test decides.

**On the 5080 PC (Chad, Dec 24: he uses the 5090 PC himself all day, so the work goes on there):** a new session, in a clone at `C:\dev\tierlm-rebuild` (branch `rebuild`, with the submodule). Never touch
`C:\tierlm`: it's the copy he uses, but its models may be read (`C:\tierlm\models`). First check what's there: Git, Visual Studio 2022 with C++, CUDA 12.9, Python, room on the disk; ask before installing.
There first: step 1's build and text, 2, 3, and spills to RAM and SSD (16 GB card, 31 GB of RAM). Not there: anything all on a 32 GB card, the floor test, speeds to compare with the 5090's. The test
data in `C:\dev\referee` and the 5090's build folders aren't in the repo. Paths in the scripts (`G:\Models`, `C:\dev\referee`) are the 5090 PC's. One PC at a time commits; pull before starting.

### Phase 5: ggml gone, then the next release
Remove ggml from the build, package both builds, update the docs, and Chad releases. **Each build must hold the code for every card
in scope** (NVIDIA: sm_75, 86, 89, 120; AMD: the 11 targets in `scripts\check-cards.bat`). The preview zips aren't: each is for one card family.

---

## 3. How speed is measured

**The floor test.** Chad runs it in the chat page, with the floor's model and settings (`CLAUDE.md`), its DFlash 2 drafter and
sampling on; at least five code prompts (a proposal, not confirmed by him), each in a new chat, 2,000 tokens or longer and
finished. The score is the plain average of the specs lines. **List every run, slow ones included.**

For every speed claim: the build's commit, context, KV type, sampling, guesses, reply length and free card memory; *measured* or
*estimated*; the previous build on the same prompts the same evening, repeated (runs vary by 10% or more); ms a check and words a
check; code and prose.

---

## 4. Who does what

One agent never both writes a change and declares it good.

| Role | Who | Does | Never |
|---|---|---|---|
| **Owner and final tester** | Chad | Sets rules and order. Tests each build by hand. His result decides | |
| **Coordinator** | The main Claude Code session | Picks the next piece, writes the briefs, merges, keeps the documents true, talks to Chad | Passes its own code without the tester |
| **Builder** | An agent per piece, in its own git worktree | Writes the change and its tests. Reports what is unproven | Merges, pushes, or edits another builder's files |
| **Referee** | Scripts, not opinions: `rebuild/referee/`, `make` checks | Accuracy first, then speed, against the last good build | Gives a speed figure to a build with wrong output |
| **Independent tester** | A fresh agent that has not seen the builder's reasoning | Clean checkout. Rebuilds, reruns the gates, tries to break it: long chats, stops, odd settings, a full card | Fixes what it finds. It reports |
| **Reviewer** | A fresh agent, for risky changes | Reads the diff for races, unbounded waits, broken fallbacks, copied code and AMD damage | |

**Running agents well**
- Two or three builders at once, on pieces that touch different files. More costs usage and creates merge conflicts.
- **One job on the graphics card at a time**, and only while Chad has lent it. Timings taken side by side are worthless.
- Use agents for separate pieces of real size. Do small fixes in the main session.
- Commit work in progress. A restart ended agents mid-task on Dec 21, and only saved work survived.
- An agent's report is a claim. Check it against the files before repeating it to Chad.

**What a builder's brief contains:** the goal and the number it should move; the files it owns and those it must not touch;
what to read first; the switch name; the gates it must pass; the known traps; and what to report, including what it
could not test.

---

## 5. The life of a change

1. **Measure.** Find where the time goes on the card. No optimising from a guess.
2. **Brief.** Write the goal, the expected saving with its reasoning, and the gates.
3. **Build** in a worktree branched from `rebuild`, behind a switch that is off.
4. **Prove it correct** without the card: `make test`, `make check-cuda`, `make check-host` and `make check-hip` in
   `engine/families/qwen4exp`. Compare with a double-precision reference. Poison shared memory. A token's numbers must not
   depend on how many tokens are checked together.
5. **Independent test**, from a clean checkout.
6. **Time it on the card**, at one token and at eight, alone and together with the other switches.
   `rebuild/referee/pick-fastest.ps1` tests at eight only. `C:\dev\referee\matrix.bat` runs any list in `matrix-runs.txt`.
7. **Keep it only if it helps.** Slower, or no difference: leave it off and write down the result. Do not delete the lesson.
8. **Merge.** Check for conflict markers. Rerun the gates on the merged tree: pieces that pass alone can fail together.
9. **Both builds:** CUDA and ROCm from the same commit.
10. **Chad tests** in the preview or on the 5080 PC. Give him one file or one click, what to run, and the number you expect.
11. **Record** in `rebuild/results/` and run `/handoff`. Turn the switch on by default only after his test.

**Stop and tell Chad** when output is wrong, a gate cannot be run, the card is full, two tries at the same idea
have failed, or the next step cannot be undone.

### The gates

| Gate | NVIDIA | AMD |
|---|---|---|
| Compiles | `make check-cuda`, `make check-host`, then `scripts\check-cards.bat nvidia` (the real VS 2022 + CUDA 12.9 build) | `make check-hip`, then `scripts\check-cards.bat amd` (a real ROCm build) |
| Correct | `make test`; the referee's `gate.bat` | the referee's `gate.sh` with `BACKEND=rocm`, on a tester's card |
| Reads real GGUF files | one GGUF quant, output read by a person | one GGUF quant, output read by a person |
| Reads real NVFP4 files | **RTX 50 only:** one NVFP4 file, output read by a person | none: not on AMD |
| Spills to RAM and to the SSD | a model bigger than the card, and one bigger than VRAM and RAM together | the same |
| Speed | section 3; the floor applies to its model | recorded, no floor |
| No ggml | see below | the same |
| Final | Chad's test | an AMD tester's run |

**No-ggml check.** Two parts: nothing under `engine/` includes a ggml header, and for each family, a log line shows which engine
read the prompt and wrote the reply. The final form is a build that links without ggml. `rebuild/referee/fences/fences.py` checks
three other boundaries (model names, OS calls, CUDA/HIP names in shared code). It reports many hits, so it is a count to bring
down, not a pass.

---

## 6. Git, builds and releases

- The old `main` holds the released versions (ggml engine). GitHub's default branch changes to `rebuild` only when Chad says so. His
  condition: a working build for both NVIDIA and AMD that is faster than the current release.
- Keep contributors' authorship: three commits are Tom Heiber's.
- Before a push he has asked for: check authors, secrets, session links and stray binaries.
- Tag the build he accepts. `STATUS.md` names the last one.
- **NVIDIA:** `TIERLM_Q4X_ENGINE=ON` (off by default). Preview zips: `scripts\package-preview.bat`. A release: `package-windows.bat` with
  `CMAKE_CUDA_ARCHITECTURES="75;86;89;120"`.
- **AMD:** ROCm 10 in `C:\rocm-sdk`, with the RX 9070 family's kernel package only (`scripts\install-rocm.bat` gets the others).
  `docs/BUILD.md` has the rest.
- Build both from the same commit, and never report one as tested because the other was.
