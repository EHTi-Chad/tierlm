# The referee (rebuild compartment 0)

Everything the rebuild changes is judged here: accuracy first, then speed, on the yardsticks of PLAN.md, against
the current path (the baseline), with nobody at the PC. A candidate that changes the output gets no speed figures.

## What Chad does

1. **Once:** make the folder `C:\dev\referee` and put two files in it: `gate.bat` (this folder's) and
   `tierlm-rebuild.bundle` (the rebuild branch as one file, made with `make-bundle.sh`; an agent can drop both there).
2. **Once:** open `gate.bat` in Notepad and set the two model lines, `MODEL_NVFP4` and `MODEL_Q4KXL`, to the exact
   files in `G:\Models`. (If you leave `FILL_IN`, it searches `G:\Models` and uses the file only if exactly one
   matches.) The build uses CUDA 12.8; if only 12.9 is installed, set `CUDA_VER=12.9`.
3. **Double-click `gate.bat`** and walk away. Close other GPU programs first (tierlm, ComfyUI, games): the
   results note it if the GPU was busy.
4. **Read** `C:\dev\referee\results\latest\gate-results.md`. The first line is the verdict.

To run it at a set time with no window waiting at the end:
`schtasks /create /tn tierlm-gate /tr "C:\dev\referee\gate.bat nopause" /sc once /st 02:00`

## What it needs

- Visual Studio 2022 with C++ (CUDA 12 refuses Visual Studio 2026; the script finds 2022 itself)
- The CUDA toolkit in `CUDA_VER`: 12.8 by default (PLAN: builds use CUDA 12.8); set 12.9 to build as the releases until now did
- Git, and Python 3.10 or newer (it uses `C:\dev\tierlm-oracle`, the tests' environment, if it's there; the gate
  itself needs only the standard library; the kernel parity fixtures need `numpy` and `gguf`; the family tests
  need what they always needed: `torch`, `transformers`, `tokenizers`, `PIL` for some)
- The two models (below), free RAM of at least a model's size for the CPU reference (about 22 GB), and an idle RTX 5090

| File | Yardsticks | Setting |
|---|---|---|
| Qwen4-35B-A3B NVFP4 from NVIDIA (`G:\Models\nvidia\...`) | Y1, Y2 | `MODEL_NVFP4` |
| Qwen4-35B-A3B UD-Q4_K_XL from Unsloth (`G:\Models\unsloth\...`; a split model: the `-00001-of-` file) | Y3, Y4 | `MODEL_Q4KXL` |

A draft (MTP) or DFlash file beside a model is used for guessing the same way tierlm-server finds it.

## How long it takes (estimates: none of this has run on the PC yet)

| Part | First run | Later runs |
|---|---|---|
| Build (CUDA, RTX 50 only) | 15-30 min | 1-5 min |
| Accuracy reference: GPU twice + CPU once, per setup (3 setups) | 30-45 min | kept, 0 |
| Per candidate (baseline included): accuracy + Y1-Y4 speed, 3 reps | 35-50 min | same |
| Family tests (`FAMILIES=1`) and kernel parity (`PARITY=1`) | 15-30 min | same |

Baseline plus two candidates, first run: about 3 hours. `QUICK=1`: one rep, short replies, no 256K run, about 40
minutes (for checking the setup, not for decisions).

## What comes back

`C:\dev\referee\results\<date_time>\` (and `results\latest\` holds a copy of the two results files):

- `gate-results.md`: the verdict; the yardstick table (per yardstick and candidate: accuracy, prompt tok/s, reply
  tok/s, ms/word, % of Basalt, change against the baseline, the Basalt target, tierlm-run at 256K); the accuracy
  table; every rep; machine, driver, CUDA, build commit; fences; family tests; kernel parity.
- `gate-results.json`: the same, for programs.
- `gate-log.txt` (every command with its last lines of output), `gate-progress.txt`, `work\` (the prompt ids).
- `results\gate-bat-<date_time>.log`: the build. `results\parity-<date_time>\`: kernel parity output.

Basalt's Y1 figure (580 tok/s) was measured with Basalt's own NVFP4 pack; tierlm's Y1 runs NVIDIA's NVFP4 GGUF
(PLAN, Chad's decisions), so Y1's "% of Basalt" compares engines on different files of the same model.

Verdicts: **ACCEPT** (accurate and never slower than the baseline beyond noise); **REJECT** (accuracy fails, or
slower on a yardstick); per yardstick the Basalt target: **PASS** (Y1 reply over 500 tok/s; elsewhere 75% of
Basalt), **BELOW** (50-75%), **STOP** (under 50%: stop and rethink, PLAN rule 5). Today's baseline will show STOP on
Y1: that is the starting point, not a fault of the gate.

## Linux: gate.sh (the RTX 2070 Super desktop, the AMD tester)

`gate.sh` is gate.bat for Linux: the same gate (gate/gate.py), the same results files, for the yardsticks the other PCs
run. `BACKEND` picks the build: `cuda` (CUDA 12.8 in `/usr/local/cuda-12.8`, 12.9 if 12.8 is missing; `CUDA_ARCHS=75`
for the RTX 2070 Super) or `rocm` (`ROCM_PATH`, default `/opt/rocm`; the card's gfx name from `rocminfo`, or
`HIP_ARCHS`). The main build is the top-level CMake with `-DTIERLM_CUDA=ON`, or `-DGGML_HIP=ON` with ROCm's clang.

| Yardstick | Setup | Model (`gate.sh` setting) | Context | Also |
|---|---|---|---|---|
| Y5 | RTX 5080 | UD-Q4_K_XL (`MODEL_Q4KXL`) | 128K | guessing |
| Y6 | RTX 3070 laptop | Q4_K_M (`MODEL_Q4KM`) | 32K | experts in RAM (`TIERLM_SPLIT=experts`), the server's lookup for that (`SPEC_ENV_SPLIT`) |
| Y7 | RTX 2070 Super desktop (`BACKEND=cuda`: the default yardstick) | as Y6 | 32K | as Y6 |
| Y8 | AMD tester, 16 GB (`BACKEND=rocm`: the default) | Q4_K_M | 128K | 8-bit context memory (`TIERLM_KV_TYPE=q8_0`); goal 60 tok/s reply (`GOAL_Y8_REPLY`) |

Once: put `gate.sh` and the bundle in `~/referee`, set `MODEL_Q4KM` (or leave `FILL_IN` and put the model under
`~/Models`), then `bash ~/referee/gate.sh` (`QUICK=1 bash ~/referee/gate.sh` for the short setup check). Every setting
can be given in the environment instead of editing the file. Results: `~/referee/results/latest/gate-results.md`.
There is no Basalt figure for Y5-Y8: their "Basalt target" column shows the Y8 goal only. **Not run anywhere yet** (no
Linux GPU here): the ROCm build of the whole tree, `rocm-smi` parsing, and hipcc for kernels_gpu are untested.

## Getting the code onto the PC

Nothing is pushed. `make-bundle.sh` (run in the cloud repo) writes `tierlm-rebuild.bundle` (about 7 MB, the
branch's whole history). On the PC, `gate.bat`:
- clones it into `C:\dev\tierlm-rebuild` the first time, and later fetches it and checks out the bundle's
  `rebuild` (detached). It stops, changing nothing, if that folder has uncommitted changes.
- takes `third_party\ggml` from `C:\dev\tierlm`'s own copy (no download when that has the commit), else from GitHub.
- builds in `C:\dev\tierlm-rebuild\build-gate-cu<CUDA_VER>` (one folder per toolkit, so switching never mixes).
`C:\tierlm` is never touched: gate.bat makes SRC, REFEREE_HOME and CANDIDATES_FILE absolute (/ to \, `..` resolved,
trailing \ dropped) and refuses C:\tierlm or anything inside it; gate.py checks its output folders the same way.
Not covered: a SUBST drive or junction pointing there.

The gate's own scripts run from the checkout (`C:\dev\tierlm-rebuild\rebuild\referee\gate\`), so a new bundle
brings a new referee. Only `gate.bat` itself is the copy in `C:\dev\referee` (it holds your settings): if this
folder's `gate.bat` changes, copy your settings into the new one.

## Candidates

`C:\dev\referee\candidates.txt` (made from this folder's `candidates.txt` on the first run), one per line:

```
name | VAR=value VAR2=value | note
```

The variables are set for every tierlm run of that candidate; the baseline (no variables) is always measured
first. One session measures them all, interleaved: every rep measures every candidate, so heat and drift hit them
alike.

## Settings you may change (environment variables, or lines in gate.bat)

| Setting | Default | What |
|---|---|---|
| `REPS` / `REPLY_TOKENS` / `N_ACC` | 3 / 1024 / 256 | reps per figure; reply length timed; reply tokens checked for accuracy |
| `REGRESS_TOL_PCT` | 2 | a candidate is "slower" only beyond this or the reps' spread, whichever is larger |
| `SPEC_ENV` | `TIERLM_DRAFT_N=2 TIERLM_DRAFT_ADAPT=8 TIERLM_LOOKUP=6 TIERLM_LOOKUP_MIN=3` | guessing settings for Y1/Y3 (the server's defaults for a MoE model, lookup match 3 as the server) |
| `CTX` (`CTX_NVFP4`, `CTX_Q4KXL`, `CTX_Q4KXL_16G`) | 262144 | context every GPU run of Y1-Y4 reserves (`TIERLM_CTX`); 0 = sized to the run, as before |
| `LAYERS` / `LAYER_STEPS` | 1 / 64 | check L and the decode steps it traces |
| `STRUCTURE` | 1 | checks P and G |
| `SAMPLED` `SAMPLE_TEMP` `SAMPLE_TOPK` `SAMPLE_TOPP` `SAMPLE_SEED` | 1 / 1.0 / 20 / 0.95 / 1 | the seeded sampled Y1 (Basalt's defaults for this model) |
| `OVERLAP` / `OVERLAP_TOKENS` | 1 / `REPLY_TOKENS` | expert overlap over the baseline's greedy Y1 reply |
| `ACC_LAYER_REL` `ACC_LAYER_COS` | 0.03 / 0.999 | check L tolerances (TRACE_FORMAT.md) |
| `RUN_256K` | 0 | also time `tierlm-run -c 262144` (a cross-check; the timed runs reserve 256K themselves now) |
| `SPEC_ENV_SPLIT` | `TIERLM_LOOKUP=4` | added for Y4 (the server's lookup when experts are split) |
| `THREADS` | (tierlm's default) | `TIERLM_THREADS` for every run |
| `CPU_REFERENCE` / `TRACE` | 1 / 1 | the CPU reference; the per-layer trace |
| `ACC_TIE_EPS` `ACC_MEAN_DLP` `ACC_MAX_DLP` `ACC_KL_MAX` `ACC_TRACE_RMS_REL` | 0.25 / 0.02 / 0.5 / 0.005 / 0.05 | accuracy tolerances (below) |
| `BASALT_Y1_PROMPT` `BASALT_Y1_REPLY` `BASALT_Y2_REPLY` | 12000 / 580 / 313 | Basalt's figures from PLAN.md |
| `QUICK` | 0 | 1: one rep, 256-token replies, 64 checked tokens, no 256K run. (Until Dec 19 gate.bat's own REPS / REPLY_TOKENS / N_ACC / RUN_256K lines overrode this, so a "quick" run took nearly as long as a full one; gate.bat now clears them when QUICK=1.) |
| `MODEL_Q4KM`, `GOAL_Y8_REPLY`, `CTX_Q4KXL_128K`, `CTX_Q4KM_RAM`, `CTX_Q4KM_128K_Q8KV` | -, 60, 131072, 32768, 131072 | gate.sh's yardsticks (Linux, above) |
| `PROMPT_FILE` | `prompts\prompt-1800.txt` | the prompt-speed text (a frozen copy of the start of docs/ARCHITECTURE.md, roughly 1,800 tokens (the results give the count), the size Basalt's 12,872 tok/s was measured at) |

## How it measures

**The prompt.** Y1's words (`prompts\y1.txt`, PLAN.md's prompt exactly) go through Qwen4's chat template as
tierlm-server builds it (`tierlm-chat-check qwen4-prompt`, effort "high", the server's default), and become token ids
with tierlm's own tokenizer: split at the control tokens read from the GGUF, the text between them tokenized by
`tierlm-tok-test` (it prints what it got for each case; see "What the tools can't do yet").

**Speed.** Every timed run reserves the yardstick's context (`TIERLM_CTX`, 256K for Y1-Y4; the results show what the
model reported) and sets `TIERLM_TIMING=1`: tierlm-logits then prints its own steady-clock `time: prompt/reply ...`
lines, which the gate uses. With a build that lacks them it falls back to line arrival times, as follows (the results
say which, "timer"). `tierlm-logits` with `TIERLM_SHOW_PLACEMENT=1` prints a line once the model is loaded and placed; that is
the start mark, so loading never counts. A guessing reply (`--gen-spec`) ends at its "steps ... accepted" line; a
plain reply (`--gen`) and a prompt (`--gen 1`) end when the process exits. Each figure is a long run minus a short
run (reply: 1024 minus 32 tokens; prompt: all ids minus the first 256), so the prompt, the first steps' graph capture
and freeing the model drop out; the median of the reps is reported with their spread. Greedy throughout (no seed
needed), fixed reply length (an end-of-reply token doesn't stop it), one untimed warm-up run per setup. The self-test
recovers the stand-in's true speeds within a few percent despite load times that vary by 0.2 s.

**Guessing figures** (Y1, Y3, Y4): tokens a check (1 + accepted / steps) and ms a check (warm checks: long run minus
short run, divided by their difference in checks). Beside greedy Y1, a **seeded sampled Y1** at Basalt's defaults for
this model (temperature 1.0, top-k 20, top-p 0.95; `TIERLM_SAMPLE_*`, same guessing settings): reported, not judged
(greedy may flatter acceptance). Basalt's 580 was a 16K-token reply; ours is `REPLY_TOKENS` (1,024) long.

**Expert overlap** (`gate\overlap.py`): the baseline's greedy Y1 reply read with `TIERLM_SHOW_ROUTING`; per layer, the
share of experts a token shares with the next, and the distinct experts a window of 2, 4, 8 tokens reads.

**Accuracy** (`gate\accuracy.py`). Captured once from the baseline and kept in `C:\dev\referee\reference\<setup>`:
the first 256 greedy reply tokens; the Y1 prompt plus that reply fed one token at a time with the top 8 log-probs at
every position (`TIERLM_STEP_TOP`); the same ids read in one call (the prompt path's full last logits); and a
per-layer trace (`TIERLM_TRACE`, ggml's graph). The baseline is captured twice; the difference is its run-to-run
floor, shown in the results. A candidate passes when:

| Check | Passes when |
|---|---|
| reply ids | identical, or first different where the reference's top two were within 0.25 nats (a near tie) |
| every position | same top token unless a near tie; the reference top token's log-prob within 0.02 nats on average, 0.5 at worst |
| prompt path | KL(reference ‖ candidate) ≤ 0.005 nats, same top token |
| trace | each traced result's RMS within 5% |
| guessing | the timed replies' ids equal the candidate's own plain greedy reply (same tie rule): guessing must not change text |
| check L (`gate\layers.py`) | on decode steps (`--step`, Y1 prompt + 64 reply tokens) the token engine's per-layer vectors (`TIERLM_ENGINE_TRACE`) match ggml's (`TIERLM_TRACE`, kept with the reference) at the same position: whole vectors within 3% (max difference / max value) and cosine 0.999 where the build writes them, else the trace lines' RMS and first numbers; final logits KL <= 0.005. The first layer out of tolerance is named. Format: TRACE_FORMAT.md |
| checks P, G (`gate\structure.py`) | placement lines and every `home` line incl. per-tensor ones (`TIERLM_SHOW_HOMES`, exact bytes), and the graphs recorded (`TIERLM_GRAPH_HASH`), equal the baseline's; any line not in CHECK_LINES.md's format is "bad format"; judged only for a candidate declaring `expect: P G` in candidates.txt |

"Never less accurate" (PLAN rule 6) is judged against a **CPU reference**: the same ids on the CPU with a 32-bit
context memory. A candidate further from it than the baseline (by more than 25% + 0.002 nats, or KL + 0.0002) fails
even if it is close to the GPU reference; one that differs from the GPU reference but is no further from the CPU's
than the baseline passes (a more precise kernel shouldn't fail for being different). The CPU reference comes from
today's build (ggml's CPU path); PLAN drops CPU-only mode from the new engine, so it is captured once and kept: don't
delete `reference\*-cpu`. The tolerances are first guesses: after the first run, check them against the baseline's
floor (they should be at least 3 times it).

## What the tools can do now, and what is still missing

tools/logits.cpp (compartment 0's since wave 2) has, all off unless set: `TIERLM_CTX=N`, `TIERLM_TIMING=1`,
`TIERLM_TEXT_SPECIAL=1` + `TIERLM_IDS_ONLY=1` (the Y1 ids with Qwen4's control tokens, without loading the weights; the
gate checks them against its own split-at-control-tokens method), `TIERLM_LOOKUP_MIN`, `TIERLM_SAMPLE_TOPP`,
`TIERLM_SAMPLE_SPEC`, `TIERLM_STEP_MARK`, `TIERLM_SHOW_HOMES`. No CMake change needed.

The check lines are defined in engine/include/tlm/CHECK_LINES.md (P, G, L) and read by `gate/check_lines.py` only.
Still missing on the ggml path, because tools/logits.cpp cannot reach them (the trace callback, graphs and placed
tensors are private to `Model`). NEEDS_FROM_SRC.md gives the exact calls; `producers/ggml_check_lines.h` prints them
(tested here on a CPU ggml: CHECK LINES PASS):
1. **Whole traced vectors** (`TIERLM_TRACE_DIR` / `TIERLM_TRACE_POS`) and ` pos P`: until src/ calls the header,
   check L compares the trace lines only ("summary only"). Both producers spell the final norm `final--1`; the referee
   reads it as `final`.
2. **Graph lines** (`TIERLM_GRAPH_HASH`): G reports "no hook"; a candidate declaring G fails until they exist.
3. **Per-tensor homes** for P (`home tensor` / `home experts`): needs a `Model` accessor for the placed tensors.
4. **The current release** (`C:\tierlm`) ships no tierlm-logits: the baseline is the rebuild branch's default path.

Not done, on purpose (REVIEW_WAVE2 R8): the seeded sampled Y1 still uses logits.cpp's own sampler (top-k then top-p),
not src/sampler. Switching changes the baseline's sampled figures, so it waits until the first full baseline exists.

## Kernel parity

`parity\`: design in `parity\DESIGN.md`. Fixtures come from engine/kernels/tests/gen_fixtures.py (line c's, the one
generator: every reference finite; the referee's own copy, with 768 non-finite IQ1_M values, is gone). Runs on any machine:
```
python3 -I ../../engine/kernels/tests/gen_fixtures.py fixtures && g++ -std=c++17 -O2 -I../../engine parity/parity_cpu.cpp -o parity_cpu && ./parity_cpu fixtures
```
(or `cmake -S parity -B build-parity && cmake --build build-parity && ctest --test-dir build-parity`). Dec 19 (rebuild at
d1ed5db): **29 formats pass, 0 fail, 0 missing** (parity/MISSING_TYPES.md). With `PARITY=1`, gate.bat and gate.sh run
three tests on the same fixtures: the referee's `parity_cpu` and `parity_gpu`, and line c's `kernels_gpu`
(engine/kernels/tests/kernels_gpu.cu: window product, activation quantizer, tile MMA on the card; gate.bat builds it with
`cmake -S engine\kernels -DTLM_KERNELS_CUDA=ON`, gate.sh with `make gpu-test` or hipcc). Outputs: `parity-cpu.txt`,
`parity-gpu.txt`, `kernels-gpu.txt` in `results\parity-<date_time>\`, summarised in the results.

## Fences

`fences\fences.py` (no arguments: this repository; `--strict` fails on any hit, for when the new engine is meant to
be clean). For the target layout:

```
engine/core/ repack/          shared: no model names, no OS calls, no CUDA/HIP names
engine/kernels/backend/       the only place naming CUDA or HIP (today engine/gpu.h)
engine/kernels/p/ t/ b/       kernels: CUDA/HIP common subset only (__global__, threadIdx are fine; cudaXxx/hipXxx not)
engine/families/<family>/     may name its model
src/platform/                 the only place with OS calls (no engine/platform/: PLAN)
tools/                        the apps: reported, not fenced
```

Today (Dec 19, rebuild at d1ed5db), in src/ and engine/, counting code (comments apart):

| Fence | Hits in code | Files | Most | In comments | In tools/ |
|---|---|---|---|---|---|
| 1. shared code never names a model | 166 | 15 | src/model/load.cpp 94, src/tokenizer.cpp 36 | 387 | 304 |
| 2. only the platform folder uses OS calls | 116 (+16 temporary: engine/core/os_map.cpp) | 17 | src/mapped_file.cpp 41, src/backends.cpp 29, src/ssd_keep.cpp 13 | 0 | 67 |
| 3. only backend headers name CUDA or HIP | 110 | 15 | engine/kernels/tests/kernels_gpu.cu 32, src/model/load.cpp 21, src/backends.cpp 20 | 128 | 33 |

Temporary exceptions to fence 2, until line j moves them to src/platform/: engine/core/os_map.* and engine/cpu's thread
code. Their hits are counted apart, printed as a WARNING each run (and in the results), and never fail `--strict`.

engine/quant.h's 7 are its host/device macros (`__CUDACC__`, `__HIP__`, `__CUDA_ARCH__`...): the seed already crosses
fence 3; those macros belong in the backend header.

## Model families

`families\families.py list` prints the table; `run --bin BUILD` runs every tiny test on the build's GPU (the gate does
when `FAMILIES=1`). Each test's whole output goes to `families-logs\<test>.log` beside the results;
`run --bin BUILD --only tiny_qwen35 --show --env TIERLM_VERBOSE=1` runs one test and prints it as it goes. The first
GPU run's triage: families\GPU_TRIAGE.md. Every family in PLAN rule 4 has a tiny load-and-match test today:

| Families | Test | Reference |
|---|---|---|
| llama, qwen2, qwen3, qwen3moe, olmoe, gpt-oss, flint | tiny_models.py | NumPy from each definition |
| qwen35, qwen35moe, qwen3next | tiny_qwen35.py | NumPy version of Hugging Face's |
| qwen4exp (+ MTP block, DFlash drafter) | tiny_flashnext.py, tiny_flashnext_mtp.py, tiny_dflash.py | Hugging Face |
| deepseek2 / deepseek4 | tiny_deepseek.py / tiny_deepseek4.py | Hugging Face / NumPy |
| gemma3, gemma4 | tiny_gemma3.py, tiny_gemma4.py | Hugging Face |
| inkling2, inkling2_loop | tiny_inkling2.py | Hugging Face |
| sensenova_loop, nemotron_h_moe, nemochonk | tiny_sensenova.py, tiny_nemotron.py, tiny_nemochonk.py | NumPy |
| bert, nomic-bert | tiny_encoders.py | tokenizers / NumPy |
| mmproj (vision) | tiny_vision.py, tiny_flashnext_vision.py | Hugging Face |

Each runs an "exact" pass on the CPU and a "normal" pass on the default device (CUDA0 on an NVIDIA build, ROCm0 on
an AMD one), so the same command is the CUDA check today and the ROCm check on the AMD tester's PC. Missing, for
every family:
- **Quantized weights.** The tiny models are F32 (Inkling 2 has some BF16), so none of the Q4_K/Q8_0/NVFP4/MXFP4
  kernel paths is exercised. Needed: a variant per family with weights stored in the formats real files use and
  the reference reading gguf-py's decoding of them, at widths that are multiples of 256 (the K-quant block).
- **The engine's own path.** At their widths (48 to 64) the tiny models may never reach tierlm's token engine, and
  nothing reports whether a step fell back to ggml's graph. Needed: a stderr line per step kind saying which path
  ran, and the family check failing when an engine family falls back.
- **ROCm runs** (nothing has been run on an AMD card through this), and **a GPU leg for tiny_dflash.py**, which
  forces the CPU.

## What was verified here, and what wasn't

Ran here (Linux, no GPU): the whole gate against stand-in tools (`selftest\selftest.py`: reference captured and
reused, Y5/Y7/Y8 with their contexts and settings, the P/G/L lines in CHECK_LINES.md's format and the contract v2 ones
refused, the contract helpers' P lines compiled and read, an inaccurate candidate rejected with no speed, a slower one called slower, a faster one accepted, a more
precise one passed through the CPU reference, true speeds recovered); the kernel parity CPU test (above); the fences
on this tree; the bundle made, cloned, fetched and checked out the way gate.bat does.

**Not verified** (no Windows, no GPU, no CUDA here): gate.bat itself (cmd syntax, vswhere, vcvars64, the build, the new
path tidying); tools/logits.cpp's new switches (syntax-checked with g++ only, not built or run); check L's tolerances
on real traces; that
the real tools print what the stand-ins print in the same order (`working memory on the GPU:` before the reply,
`steps ...` before the ids); load and run times; whether the tolerances suit the real run-to-run noise; the CPU
reference's time and memory on a 35B model; `parity_gpu.cu` (never compiled); the family tests on the GPU; the
Unsloth file being taken for Qwen4's chat template (the results say if it isn't).

## Files

```
gate.bat                  the launcher on Windows, the 5090 (settings at the top)
gate.sh                   the launcher on Linux, the RTX 2070 Super desktop and the AMD tester (BACKEND=cuda|rocm)
gate-quick.bat            gate.bat with QUICK=1
candidates.txt            example candidates
make-bundle.sh            the rebuild branch as one file, for the PC
TRACE_FORMAT.md           how the referee runs checks L, P, G (formats: engine/include/tlm/CHECK_LINES.md)
NEEDS_FROM_SRC.md         the calls src/ must make for G, L and per-tensor P on the ggml path
producers/                ggml_check_lines.h (G hash and lines, L lines and whole vectors for the ggml path) and its test
gate/                     gate.py (the run), accuracy.py, layers.py (check L), structure.py (P, G), check_lines.py (the one
                          reader of P/G/L lines), overlap.py, measure.py, tools.py, report.py, machine.py, gguf_meta.py
prompts/                  y1.txt (Y1's prompt), prompt-1800.txt (the prompt-speed text)
parity/                   DESIGN.md, MISSING_TYPES.md (the one list: empty), CMakeLists.txt, ref_decoders.py (Q1_0, Q2_0),
                          parity_common.h, parity_cpu.cpp, parity_gpu.cu
fences/fences.py          the three fences
families/families.py      family coverage and the tiny tests on the GPU
selftest/                 selftest.py and the stand-in tools (they print CHECK_LINES.md's formats)
```
