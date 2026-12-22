# tierlm new engine: project handoff

Written Dec 21, brought up to date Dec 22, 2026 (13:30). Read `CLAUDE.md` first (rules in short, latest speeds, the next step,
paths), then this. Chad Jameson owns the project and decides. He is not a kernel programmer: plain words, one step at a time,
numbers with their settings.

**The scope is fixed: the top of `CLAUDE.md`, in Chad's words. Each model's state: `rebuild/MODELS.md`.** When it's done, `rebuild` becomes
GitHub's default branch, on the condition in section 9.

---

## 1. The rules and where they stand

| # | Rule | Status, Dec 22 |
|---|---|---|
| 1 | **Speed floor, NVIDIA:** 464 tok/s on average (80% of Basalt's 580) writing code, Qwen4-35B-A3B NVFP4, 256K, f16 KV, RTX 5090, in Chad's chat-page test | **Not met in his test:** 410 on the Dec 21 build. Through the API 504 on Dec 22; he hasn't tested that build |
| 2 | **Runs on NVIDIA and AMD**, two builds every time | NVIDIA runs. AMD: the whole Windows program built on Dec 22 morning; **never run on a card**. The engine with NemoChonk compiles for all of them since the afternoon |
| 3 | **GGUF and NVFP4 files** as they come from Hugging Face | Qwen4 (`qwen4exp`) and NemoChonk run on the new engine. NVFP4 on RTX 50 cards only |
| 4 | **No ggml**, no fallback to the old engine, on any card | **Not met.** See section 4, phase 3 |

There is no speed floor for AMD, other models or other cards: correct, and as fast as we can.

**Standing rules** beyond `CLAUDE.md`'s
- Each new path gets a switch, so it can be turned off without a rebuild. While a family moves, the old engine still
  catches what the new one can't do; the finished program has neither it nor any fallback.
- Cards: RTX 20, 30, 40 and 50 (CUDA 12.9); RX 5000, 6000, 7000 and 9000 (latest ROCm).
- AMD cards use only the regular GGUF models the old engine already runs; the RTX 20, 30 and 40 get those too.

**Chad's decisions on Dec 22, in order:** no fallback, replace the old engine; the card range above; `rebuild` becomes the default
branch on section 9's condition; NVFP4 only for the RTX 50; AMD testing parked and its zip taken off the GitHub page;
NemoChonk next, on his 5090 and 5080, **the 5080 with the same 58 GB UD-Q8_K_XL**, from VRAM, RAM and SSD (not a smaller file).

**Still his to decide:** whether "every 3rd frame" in "Screen drawing in a reply" is smooth enough; the floor test's five-prompt
minimum; the cost rule (`TIERLM_DRAFT_COST=1`, on in the zips, off by default); when his own preview gets the new build.

---

## 2. What the project is made of

| Part | Where | State |
|---|---|---|
| Referee: accuracy and speed gates | `rebuild/referee/`, `C:\dev\referee` | Works. The full `gate.bat` hasn't run on any Dec 22 build |
| Loading and placement | `src/model/`, `src/core/placement.*` | Works, on ggml's buffers. `rebuild/contracts/GGML_DEPENDENCIES.md` lists each call to replace |
| Kernels | `engine/kernels/` | Shared by the families |
| Qwen4 step, and the engine's frame (graphs, checks, sampling on the card, experts in RAM) | `engine/families/qwen4exp/` | In the app |
| NemoChonk step | `engine/families/nemochonk/`: `nc_kernels.cuh`, `nc_recipe.inc` (included in `q4x_engine.cu`); `engine_nc_model` in `src/model_engine.cpp` | In the app since Dec 22 |
| Experts in RAM: CPU worker and mailbox | `engine/cpu/`, `engine/kernels/mailbox.cuh` | In the app |
| RAM pool: experts that fit neither card nor RAM | `src/ram_pool.*`, `sec_pool` in `src/model/load.cpp` | In the app, NemoChonk only |
| VRAM experts following the reply, spare VRAM lent to experts | `src/model/live.cpp`, `src/model_lend.cpp` | On the new engine since Dec 22 when some experts are in RAM (`TIERLM_Q4X_PICKS=0`: off) |
| Guessing (DFlash, MTP, prompt lookup) | `q4x_dflash.cuh`, `src/speculate.cpp` | Qwen4: DFlash and MTP on the engine. NemoChonk: its MTP block runs on ggml's graph |
| Prompt reading | `TIERLM_Q4X_PREFILL=1` (Qwen4) | Written, off: ggml reads prompts. NemoChonk with the RAM pool reads them on the engine, 16 tokens at a time |
| Other families | `engine/families/` gemma4, gptoss, qwen35 | Written, not connected to the app |
| App: server, page, settings | `tools/server.cpp`, `web/` | Works |

**How a reply runs:** the drafter guesses up to 7 more words on the card; the step checks them together as one captured graph;
the sampler, also on the card, keeps or rejects them with the user's settings; only the kept words come back.

**NemoChonk on a small PC:** the busiest experts in VRAM, about 6,700 more in the RAM pool (the ones used last), the rest read from
the model's file when picked. An expert leaving VRAM takes the pool place of the one going in. The pool takes the RAM that is
free less 3 GB or an eighth (or "RAM to keep free"). Switches: `TIERLM_COLD_ALL=0` (the old layout), `TIERLM_RAM_POOL_MB`.

---

## 3. Speeds and accuracy

`CLAUDE.md` has the latest. Every run: `rebuild/results/5090-2026-12-21*`, `5090-2026-12-22` (Qwen4) and `5090-2026-12-22-nemochonk`.

- Qwen4: about 7.3 ms a check at 3.9 guesses through the API; the chat page adds 0.8 to 0.9 ms (it draws 165 times a second).
  Words kept a check move the speed most: 78% of guesses are kept, and the text decides most of that.
- NemoChonk: about 10 ms a word on the full 5090; 19 to 23 on the imitated 5080 PC, 8 to 11 of them waiting for the drive (2 GB/s here).

---

## 4. The plan

A phase ends when its gate passes, not when its code is written.

### Now: NemoChonk on both of Chad's PCs
1. Qwen4 checked again and all cards compiled: done Dec 22. Preview 2 to the 5080 and his test: `CLAUDE.md`, "Next step".
2. Fix what the 5080 shows. Its SSD's speed decides much; ours reads 2 GB/s.
3. Faster steps: the router and latent input, the stream reads and the shared expert are mostly launch latency (results, last table).
4. Its MTP block on the engine. On ggml's graph it gained nothing (section 5).
5. Long prompts with the pool are slow by arithmetic (16 tokens at a time) and untimed. A first load runs twice.

**Gate:** right text on the real 5080 and at least the old engine's speed there, by his test.

### Phase 1: Qwen4 clears the floor
1. His chat-page test of a Dec 22 build. 2. The single-token step (about 4 to 4.5 ms). 3. Very long chats: tested to 80K, by
arithmetic full near 150K; needs a graceful answer. 4. The Benchmark and Find-fastest pages ban end tokens, so they pick on
the host and read low; the "no speculative decoding" row runs with guesses on.

**Gate:** rule 1 in his own test.

### Phase 2: AMD runs it (parked)
A tester package for an RX 9070 XT exists (`dist\tierlm-0.9.13-preview1-windows-rx9070.zip`, `scripts\package-preview-amd.bat`), not sent
to anyone and off the GitHub page. When it resumes: remake it from the current code; the tester's model is Unsloth's Qwen4
UD-IQ4_XS (32 GB; the engine has its types, never run); the tester has a 7800X3D and 32 GB of RAM. `BUILD.txt` names the last commit
that touched `engine/`, notes included: leave `*.md` out there. 0.9.12 wrote 54.9 tok/s with that file on such a PC.

**Gate:** correct replies on a real AMD card, and a comparison with the old engine on the same card, file and settings.

### Phase 3: ggml out of the Qwen4 and NemoChonk paths
What still goes to ggml: prompts (all but the RAM pool's), context memory other than f16, attention or context memory off the
card, several conversations at once, images, two cards, NemoChonk's MTP block. Qwen4's IQ3, IQ2 and IQ1 experts are refused by
`Q4_TYPES`; the kernels can read them (`NC_TYPES` has them for NemoChonk, never run). Then loading and memory through our own core.

Qwen4's experts need the RAM pool as well: it is NemoChonk's only today.

**Gate:** both models load, read and reply with no ggml call, on both builds, also when they spill to RAM and to the SSD.

### Phase 4: the other models
gemma4, gpt-oss and qwen35 (written, not connected), then the rest of `rebuild/MODELS.md`, embedding models and image reading
included, one family at a time. A family moves only when it is at least as accurate
and as fast as on the old engine, and isn't finished until it spills to RAM and to the SSD on the new one. The one NVIDIA build must hold the code for every card
(sm_75, 86, 89, 120), and the one AMD build likewise: today's zips are for single card families.

### Phase 5: ggml gone, then release
Remove ggml from the build, package both builds, update the docs, and Chad releases.

---

## 5. Tried, and why not to try it again

**Experts in RAM and on the SSD** (NemoChonk, the 5080 PC imitated; the old engine averaged 44 tok/s, the RAM pool 49)
- Every layer's RAM experts left to Windows' file cache: 15 to 51 tok/s, and the PC left with 0.8 GB of RAM.
- The busiest experts locked in RAM (`ssd_keep`): 38 to 43. What was used last matters more than what is used most.
- VRAM following the reply without writing the outgoing expert to RAM: 30 to 42; it then came back from the drive.
- Smarter rules than last-used, on recorded picks: no better (6.1 to 10.7 drive reads a word against 6.3). More room is what
  helps: 1,000 more experts in RAM, 4.0.
- Reading an expert in small pieces: 256 KB 3.7 ms, 1 MB 2.2, a part at once 1.9.

**Guessing**
- NemoChonk's MTP with 2 guesses on ggml's graph: 44 to 49% kept, 33 and 44 tok/s, no gain. On the old engine none either.
- Drawing DFlash's guesses with the reply's top-p and min-p: about 3% more words a check at best (worked out), not the cause of slow replies.
- Dropping a guess by that guess's own chance changes the output with sampling. Decide before it is drawn (`TIERLM_DRAFT_COST`). The
  older adaptive rule still leans that way from the 5th guess on: not measured, not fixed.

**Kernels, slower on the 5090, off:** L1 prefetch, split-K tensor cores (`TC_SPLIT`), the first tensor-core experts (`TC_EXPERTS`), the
first fused mixer (`HC_FUSED`), `HC_DOWN`, staged Q8_0 loads for the step.

**The chat page:** the speed graph isn't what costs time, the screen refresh is; turning off the browser's graphics acceleration was slower.

**Learned the hard way**
- The card's shared memory isn't zeroed; the emulator's is. Test with poisoned shared memory. Bound every wait.
- A kernel that calls into the driver's code (`cp.async.bulk`) makes the driver set aside 3 GB on the 5090. `TIERLM_Q4X_MEM_LOG=1` shows it.
- `cudaMemset` runs on the legacy stream and raced uploads on ours: sync at allocation. Past 48 KB of shared memory, set the attribute.
- ggml pads a tensor whose rows aren't a multiple of 512 wide; code that compares sizes exactly skipped NemoChonk's experts.
- `/api/load` saves the settings it is given over the user's own: tests use a settings file of their own.
- An exe that is running can be renamed but not overwritten. MSVC lacks `_cvtsh_ss`. After a merge, look for conflict markers.
- Compare engines from the same learned experts, in the same order, with replies of the same length: 200-word runs misled us on Dec 22.
- Greedy or API-only speeds misled us twice. Card memory at 0 MB free makes every number wrong.

---

## 6. Not tested

- **NemoChonk on the real 5080**, in the chat page, with long prompts, images, or a context past 5,000 tokens (its sparse attention
  is checked to 4,654). Its smaller files (IQ1 to Q4): their kernels compile, none has run.
- **Qwen4** in his chat page, and past 5,000 tokens, since NemoChonk went in. Through the API it was rerun: right, and no slower
  (results `5090-2026-12-22-qwen4b`). Its UD-Q8_K_XL, Flash-Next, and any spill to the SSD: not run on the new engine.
- **AMD and the RTX 20, 30 and 40**: everything compiles (`scripts\check-cards.bat`), nothing has run. No card but the 5090 has run
  any of the new engine.
- The Linux half of `DirectFile` (`mapped_file_posix.cpp`): not compiled. The CPU emulator tests (`make test`): need Linux, not run here.
- A drive read that stalls: a step waits up to 8 seconds, then fails with a message. Windows' own 2-second limit on the graphics
  driver was never hit in our tests.
- `rebuild/referee/nemochonk/nc.py` and `acc.sh`: tidied from working scripts, not run since.
- The full `gate.bat` on any Dec 22 build. Speeds in Chad's chat page for anything after Dec 21.

---

## 7. Who does what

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

## 8. The life of a change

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
10. **Chad tests** in the preview or on the 5080. Give him one file or one click, what to run, and the number you expect.
11. **Record** in `rebuild/results/` and update `CLAUDE.md`. Turn the switch on by default only after his test.

**Stop and tell Chad** when output is wrong, a gate cannot be run, the card is full, two tries at the same idea
have failed, or the next step cannot be undone.

### The gates

| Gate | NVIDIA | AMD |
|---|---|---|
| Compiles | `make check-cuda`, `make check-host`, then the real VS 2022 + CUDA 12.9 build | `make check-hip` (gfx1100, 1101, 1102, 1200, 1201), then a real ROCm build |
| Correct | `make test`; the referee's `gate.bat` | the referee's `gate.sh` with `BACKEND=rocm`, on a tester's card |
| Reads real files | one GGUF quant and, on the RTX 50, one NVFP4 file, output read by a person | one GGUF quant, output read by a person |
| Speed | section 5; the bar applies | recorded, no bar |
| No ggml | see below | the same |
| Final | Chad's test | an AMD tester's run |

**No-ggml check.** Two parts: nothing under `engine/` includes a ggml header (true today), and for each family, a
log line shows which engine read the prompt and wrote the reply. The final form is a build that links without ggml.
`rebuild/referee/fences/fences.py` checks three other boundaries (model names, OS calls, CUDA/HIP names in shared code).
It reports many hits today, so it is a count to bring down, not a pass.

---

### How speed is measured

**The floor test (rule 1).** Chad runs it in the chat page: Qwen4-35B-A3B NVFP4 with its DFlash 2 drafter, RTX 5090, 256K, f16,
sampling on; at least five code prompts (a proposal: confirm it with him), each in a new chat, 2,000 tokens or longer and
finished. The score is the plain average of the specs lines. **List every run, slow ones included.**

For every speed claim: the build's commit, context, KV type, sampling, guesses, reply length and free card memory; *measured* or
*estimated*; the previous build on the same prompts the same evening, repeated (runs vary by 10% or more); ms a check and words a
check; code and prose. Never greedy only, never the API only.

---

## 9. Git, builds and releases

- **`rebuild` is the main branch.** The old `main` holds the released versions (0.9.12, ggml engine): leave it alone, and don't change
  GitHub's default branch until Chad says so. His condition: a working build for both NVIDIA and AMD that is faster than the
  current release. The order he gave: the goal at the top, then the switch.
- Author every commit `ehti-chad <chad@ehti.ca>`, in plain words. Keep contributors' authorship: three commits are Tom Heiber's.
- Before a push he has asked for: check authors, secrets, session links and stray binaries. The repo is public.
- Tag the build he accepts. The last one he tested is 6b9e84b (Dec 21).
- **NVIDIA:** VS 2022, CUDA 12.9, `TIERLM_Q4X_ENGINE=ON`. `build-gate-cu12.9` is 50-series only and tuned to this PC's processor: zips come from
  `scripts\package-preview.bat`. A release needs `CMAKE_CUDA_ARCHITECTURES="75;86;89;120"`, by `package-windows.bat`.
- **AMD:** ROCm 10 in `C:\rocm-sdk`, with the RX 9070 family's kernel package only (`scripts\install-rocm.bat` gets the others).
  `docs/BUILD.md` has the rest. Build both from the same commit, and never report one as tested because the other was.
- **GitHub now:** pre-release `v0.9.13-preview1` with the RTX 50 zip built from 11ef0182. 0.9.12 is still the latest release.
