# tierlm new engine: project handoff

For Claude Code, from the chat that built this engine. Written Dec 21, 2026. The code is on GitHub:
https://github.com/EHTi-Chad/tierlm, branch **`rebuild`**, which is the project's main branch now.
Read `CLAUDE.md` first (paths, settings, lessons), then this. Older files under `rebuild/plan/` still explain the design,
but some of their targets are out of date: the rules below win.

**The goal (Chad, Dec 22):** NVIDIA and AMD both running fully on the new engine, every model, no ggml. Then `rebuild`
becomes GitHub's default branch, on the condition in section 9.

Chad Jameson owns the project and decides. He is not a kernel programmer: give him plain words, one step at a time, and
numbers with their settings.

---

## 1. The rules

| # | Rule | How it is checked | Status tonight |
|---|---|---|---|
| 1 | **Speed bar, NVIDIA only:** at least 80% of Basalt's 580 tok/s, so **464 tok/s on average**, writing code, at 256K context with a 16-bit KV cache. Only for Qwen4-35B-A3B NVFP4 on Chad's RTX 5090 | Section 5 | **Not met yet.** Six code replies averaged 410 (298 to 494) |
| 2 | **Runs on NVIDIA and AMD.** Two separate builds every time: CUDA and ROCm | Both builds pass their gates for every change | NVIDIA runs. **AMD: the whole program builds since Dec 22 (RX 9070 family) and a tester package is ready, but the new step has never run on an AMD card** |
| 3 | **Runs GGUF files and NVFP4 models** as they come from Hugging Face. No converted or tierlm-only model files | Load and read back both kinds | Both load. The new engine covers only the Qwen4 family (`qwen4exp`) |
| 4 | **No ggml.** The finished engine contains none | Source and link check, section 6 | **Not met yet.** Replies on Qwen4 use no ggml kernels. Prompt reading, loading, every other model and the fallback still do |

Rule 1 is a floor, not the goal. The goal Chad set on Dec 20 stands: as fast as possible and as accurate as possible.
There is no speed bar for AMD, other models or other cards. They must be correct, and as fast as we can make them.

**Standing rules**

- **NVFP4 files are for RTX 50 cards only. AMD cards use only the regular GGUF models the old engine already runs**, never
  NVFP4 (Chad, Dec 22). The RTX 20, 30 and 40 get those GGUF files too.
- Correct output comes before speed. A build that writes wrong text has no speed.
- Other engines' ideas are fine to study. Their code is never copied.
- `C:\tierlm` is Chad's working copy. Never write there. Work under `C:\dev`.
- Ask before using his graphics card or restarting the preview. Push, publish and release only when he says so.
- Each new path gets a switch, so it can be turned off without a rebuild. During the change-over the old engine is the
  fallback; it goes away family by family as rule 4 is met.
- Cards in scope: NVIDIA RTX 20, 30, 40 and 50 (CUDA 12.9); AMD RX 5000, 6000, 7000 and
  9000 (latest ROCm; widened by Chad, Dec 22, from the 7000 and 9000). No Vulkan. The engine file compiles for all of them
  (gfx1010 to gfx1201); no AMD card has run it, and AMD's own ROCm support for the RX 5000 is uncertain.

---

## 2. Where the speed stands

Chad's own replies in the chat page, Dec 21, 8:37 to 8:52 PM, 256K, 16-bit KV cache, sampling on:

| Reply | Tokens | tok/s | Tokens a check | ms a check |
|---|---|---|---|---|
| C++ `human` class | 9,820 | 494.4 | 4.6 | 9.3 |
| Voxel castle, second version, on a 22K chat | 10,920 | 453.1 | 4.4 | 9.7 |
| Voxel castle, first try | 15,252 | 440.9 | 4.1 | 9.3 |
| C++ `Nico` class | 10,374 | 423.0 | 3.8 | 9.0 |
| C++ `Nico` class, another run | 17,791 | 352.8 | 3.2 | 9.1 |
| Animated voxel castle | 22,126 | 297.9 | 2.6 | 8.7 |
| **Average of the six** | | **410** (379 weighted by tokens) | | |
| Essay (not part of the bar) | 2,253 | 220.9 | 1.3 | 5.9 |

Two things set the speed: **milliseconds per check** and **tokens kept per check**.

- The same engine through the API, with no page drawing, takes about 8 ms a check. The chat page adds about 1.3.
  Removing that would put these six at about 478 on average, by arithmetic, which clears the bar.
- The slow replies are the ones where fewer guesses were kept, not the ones where the card was slower.

---

## 3. What the project is made of

| # | Compartment | Where | State |
|---|---|---|---|
| 0 | Referee: accuracy and speed gates | `rebuild/referee/`, `C:\dev\referee` | Works. The full `gate.bat` has not been run on tonight's build |
| 1 | Core and contracts | `engine/core/`, `engine/include/tlm/`, `rebuild/contracts/` | GGUF reader and tensor table are our own. Not used for the app's loading yet |
| 2 | Loading and placement (VRAM, RAM, SSD) | `src/model/`, `src/core/placement.*` | Works on ggml buffers. `rebuild/contracts/GGML_DEPENDENCIES.md` lists each call to replace |
| 3 | Kernels | `engine/kernels/` | Portable tier (P), tensor-core tier (T/TC), and tonight's fast NVIDIA kernels |
| 4 | Qwen4 reply step | `engine/families/qwen4exp/` | Runs in the app. The part that reached 494 |
| 5 | Prompt reading | same folder, `TIERLM_Q4X_PREFILL=1` | Written, off. Refuses prompts past the sparse-attention budget, so ggml reads prompts today |
| 6 | Guessing (DFlash, MTP, prompt lookup) | `q4x_dflash.cuh`, `src/speculate.cpp` | DFlash and MTP run on the engine |
| 7 | Experts in RAM | `engine/cpu/`, `engine/kernels/mailbox.cuh` | Works for plain GGUF quants and, since Dec 22, for NVFP4: experts split or whole layers in RAM. Not run on a real 16 GB card yet |
| 8 | AMD | same source built as HIP, `engine/kernels/AMD_STATUS.md` | The whole Windows program builds for the RX 9070 family, packaged by `scripts/package-preview-amd.bat`. Never run on a card. The ROCm release zip does not carry the new step yet |
| 9 | Other model families | `engine/families/` gemma4, gptoss, qwen35 | Written, not connected to the app. NemoChonk (`nemochonk/`): in the app since Dec 22, inside the qwen4exp engine |
| 10 | App: server, web page, settings | `tools/server.cpp`, `web/` | Works |

**How a reply runs:** the server hands the step a token. The drafter guesses up to 7 more on the card. The step checks all
of them at once as one captured graph. The sampler, also on the card, keeps or rejects them with the user's settings. Only
the kept tokens come back.

**Tonight's fast kernels are partly NVIDIA-only.** The pipelined experts, the early weight loading and the overlapping
launches use hardware AMD does not have. AMD runs the portable and WMMA kernels instead. Any change to shared code
has to keep that path working.

---

## 4. The plan

**NemoChonk on the NVIDIA cards comes first, and AMD testing waits** (Chad, Dec 22): "lets not test on amd yet". It must
run on his RTX 5090 and RTX 5080 (16 GB, 32 GB of RAM) from the same UD-Q8_K_XL file (58 GB), across VRAM, RAM and SSD as
the old engine does. The rest follow in this order. A phase ends when its gate passes, not when its code is written.

### Phase 1: Qwen4 NVFP4 clears the bar
1. Find the chat page's 1.3 ms a check. Test the same prompt with the browser visible, then minimized. If drawing is the
   cause, draw the speed graph and experts map less often. Text and scrolling must stay as smooth as they are: Chad likes them.
2. Speed up the single-token step (about 4.5 ms). It sets prose speed, and code too whenever guesses run dry.
   Start by timing tonight's four kernels at one token. Nobody has.
3. Look at why some code replies keep only 2.6 to 3.2 tokens a check, and whether the guess-width rule can do better.
4. Very long chats: a graceful answer when the card fills (estimated near 150K tokens; tested to 80K).
5. Let the Benchmark and Find-fastest pages use the card's sampling, and fix the "no speculative decoding" row, which
   runs with guesses on.

**Gate:** rule 1 passes in Chad's own test.

### Phase 2: AMD runs it (parked, Dec 22; its code still has to compile)
1. **Tester package: made Dec 22, not sent, off the GitHub page.** `dist\tierlm-0.9.13-preview1-windows-rx9070.zip`, for a tester with
   an RX 9070 XT, from the same code as the NVIDIA preview (11ef0182). They double-click `START-AMD-TEST.bat` and send back
   whether the replies read correctly, the specs line and the log. Chad sends it. The model is Unsloth's UD-IQ4_XS GGUF
   (32 GB; the tester has 32 GB of RAM and a 7800X3D). No card has run that file on the new engine yet: check it on the
   5090, limited to 16 GB, first.
2. **Fix what the report shows**, wrong text first. The start file's choice 2 turns the card's matrix units off
   (`TIERLM_Q4X_TC=0`) and choice 3 runs the old engine: which of them writes correctly says where to look.
3. **Compare the speed with the old engine**: the same card, file and settings, choice 1 against choice 3. The default
   branch waits for this (section 9). 0.9.12 wrote 54.9 tok/s with UD-IQ4_XS on an RX 9070 XT, 7800X3D and 31 GB of RAM
   (128K, MTP guessing). Its 55.9 was with an IQ3_XXS file, which the new engine doesn't read yet.
4. **The IQ3, IQ2 and IQ1 files.** The old engine runs them on AMD; the new step refuses their expert types today and the whole
   model goes to the old engine (Unsloth's UD-IQ3_XXS and others). They matter most on 16 GB cards.
5. **The other AMD cards**: RX 7000 next, then 6000 and 5000, each with a package of its own and a tester.
6. **The new step in the ROCm release zip.**

Every preview from here on is made for both, from one commit: `package-preview.bat` and `package-preview-amd.bat`.

**Gate:** correct replies on a real AMD card, from the packaged build.

### Phase 3: ggml out of the Qwen4 path
Finish our own prompt reading, including long prompts (ggml's reads about 6,000 to 7,500 tok/s here; don't ship slower).
Then loading and memory through our own core, then images.

**Gate:** Qwen4 loads, reads and replies with no ggml call, on both builds.

### Phase 4: cards the model does not fit
NVFP4 with some experts in RAM runs on the new engine since Dec 22, tried on a 5090 limited to 16 GB. Test on the
RTX 5080 (16 GB). The RTX 3070 laptop (8 GB) gets a 4-bit GGUF instead. Each needs a build for its card.

### Phase 5: the other models
NemoChonk (Mistral 5) runs on the new engine since Dec 22 (`engine/families/nemochonk`), then gemma4, gpt-oss and qwen35, then the rest of the README's list. A family moves only
when it is at least as accurate and as fast as on the old engine.

### Phase 6: ggml gone, then release
Remove ggml from the build when the last family has moved. Package both builds, update the docs, and Chad releases.

**Every change must compile for AMD**, whichever phase it belongs to.

---

## 5. How speed is measured

We were wrong about speed more than once by measuring the wrong thing. These rules come from that.

**The bar test (rule 1).** Chad runs it, in the chat page:
- Qwen4-35B-A3B NVFP4 from NVIDIA with its DFlash 2 drafter, on the RTX 5090, 256K context, f16 KV cache, sampling on.
- At least five code prompts, each in a new chat, each reply 2,000 tokens or longer and finished.
- The score is the plain average of the tok/s in each reply's specs line. **List every run, slow ones included.**

The five-prompt minimum is a proposal: 580 was one prompt, and one lucky prompt should not pass or fail us. Confirm it with Chad.

**For every speed claim**
- Give the build's commit, context, KV type, sampling, guesses, reply length and free card memory.
- Say *measured* or *estimated*. A number from the emulator is neither: it has no speed.
- Compare with the previous build, same prompts, same evening. Repeat runs: they vary by 10% or more, because the text differs.
- Report ms a check **and** tokens a check. tok/s alone hides which one moved.
- Report code and prose. Never greedy only, and never the API only.
- Check free card memory first. At 0 MB free every number is wrong.

---

## 6. Who does what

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

## 7. The life of a change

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
10. **Chad tests** in the preview. Give him one file or one click, what to run, and the number you expect.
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

## 8. The two builds

**NVIDIA (CUDA 12.9).** On the 5090 PC: Visual Studio 2022, build folder `C:\dev\tierlm-rebuild\build-gate-cu12.9`,
50-series only. A release needs every card in scope: `CMAKE_CUDA_ARCHITECTURES="75;86;89;120"`.
`TIERLM_Q4X_ENGINE` must be ON; it is OFF by default.

**AMD (ROCm).** `docs/BUILD.md`, "AMD (ROCm) with the new Qwen4 step". On Windows `scripts\build-rocm-engine.bat`, on
Linux the CMake lines there. A tester's Windows zip: `scripts\package-preview-amd.bat VERSION`, with ROCm 10 in
`C:\rocm-sdk` (this PC has the RX 9070 family's kernel package only; `scripts\install-rocm.bat` gets the others). The start
file leaves the four NVIDIA switches off. `AMD_STATUS.md` was written on Dec 20, so check its open items against the code: the
card-size fix it asks for looks done.

Build both from the same commit, name them for it, and never report one as tested because the other was.

**Releases.** `scripts\package-windows.bat` in `C:\dev\tierlm`, output in `C:\dev\tierlm\dist`, or the "Windows test
build" workflow on GitHub. Chad publishes. Before a release: both builds pass, an upgrade keeps users' settings, the
fallback works, and the README and docs match what the program does.

---

## 9. Git

- **`rebuild` on https://github.com/EHTi-Chad/tierlm is the project's main branch now** (Chad, Dec 21). Start from it,
  branch worktrees from it, and merge back into it. The old `main` branch holds the released versions people download
  (0.9.12, ggml engine). Leave it alone, and don't change GitHub's default branch, until Chad says so. He plans to make
  `rebuild` the default once there is a working build for both NVIDIA and AMD that is faster than the current release (Dec 22).
  The order he gave: the goal at the top of this file, then the switch, on that condition.
- Author every commit `ehti-chad <chad@ehti.ca>`, in plain words.
  Keep contributors' authorship: three commits are Tom Heiber's. No Claude session links.
- Small commits that build. One worktree per builder, removed after the merge.
- Before a push Chad has asked for: check authors, secrets, session links and stray binaries.
- The repo is public. Nothing private goes in it.
- Tag the build Chad accepts, so there is always a known good one to go back to. Tonight's is 6b9e84b.

---

## 10. First session (done Dec 21 and 22)

1. Read `CLAUDE.md` and this file. Tell Chad in a few lines what you understood, and ask about anything that conflicts.
2. Fix the folder's git: `origin` in `C:\dev\tierlm-rebuild` points at a bundle file and HEAD is detached. Point it at
   GitHub, fetch, and check out `rebuild`. Keep the local `CLAUDE.md` and `HANDOFF.md` if they are newer. `git status` shows
   `src/model/load.cpp` as changed; that is line endings only.
3. Confirm the build works and that `make check-hip` or its Windows equivalent can run on this PC. The `make` checks
   were run on Linux, so they may need WSL or Git Bash and clang. Say what is missing.
4. Ask Chad for the card, then do phase 1, item 1. It is short, and it is the most likely way over the bar.
