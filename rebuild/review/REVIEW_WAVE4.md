# Review of waves 3-5 (rebuild 26dcd53..59d8171)

Independent reviewer, Dec 20. Scope: the 77 commits merged after REVIEW_WAVE2 (168 files, +18,171 / -716 lines): the
Qwen4 family port (line h), the GPU sampler (k), the CPU worker (l), the window kernels (m), w5-gpufix, w5-ramx
(experts in RAM), w5-prefill, w5-rocm, the referee changes, and CMakeLists.txt (TIERLM_Q4X_ENGINE, CUDA and HIP).

Everything below was run on this box (2 cores shared with other agents, no GPU, no CUDA or ROCm toolkit, GCC 13.3,
clang 18) unless marked "not verified". Scratch output is in /tmp/w6r (not kept).

## 1. Verdicts

| Piece | Verdict | One-line reason |
|---|---|---|
| Default build (TIERLM_ENGINE unset, TIERLM_Q4X_ENGINE off) | **accept** | 2,305 tierlm-logits calls through the 12 tiny tests: stdout, exit codes and stderr identical to the wave-2 build once both use the same ggml objects (section 2.2). Every new hook is inert with the switches off (section 3). |
| Line h: qwen4exp port, TIERLM_ENGINE=2 binding (src/model_engine.cpp, engine.inc, step.cpp, mtp.cpp, model_dflash.cpp hooks) | **accept with fixes** | All its emulator tests pass here (emu_test, forced per-point parity, dfl-test, e2e through tierlm). Fixes: the device accept can be forced on in the server by an environment variable (R1); the engine paths skip the device lock and share process-wide globals (R3). |
| Line h: chained MTP guesses, draft vocabulary, DFlash 2 on the card | **accept** | Guessed output equals plain output in every e2e mode; shortlist picks map back to ids on the card; checks always use the full head; 23/23 device walks equal the host walk. One small edge case (R6). |
| Line k: GPU sampler + accept step (sampler.cuh), R10 in speculate.cpp | **accept with fixes** | 241,963 emulated checks, 0 failed. `__builtin_fma` in a code path the MSVC host pass sees is likely to break the Windows Q4X build (R2). |
| Line l: CPU worker, 11 types, q4_0/q5_0 context memory (engine/cpu) | **accept with fixes** | Makefile build: parity PASS (341 checks, 5 levels), worker test PASS. The CMake/ctest build (Release, -O3) fails 45 parity checks: the test's weight generator, not the kernels (R4). |
| Line m: Qwen4 window kernels (engine/kernels) | **accept** | make test: 29/29 formats, 29/29 window products, kernels_emu 129/129. Not run on a GPU here. |
| w5-gpufix (families on the GPU, GDN patch) | **accept** | Harness fixes work: tinyrun.py's logits_of, print_logits' non-zero exit on empty output. The ggml patch is a document only (needs Chad's OK). |
| w5-ramx (mailbox.cuh, expert_home.*, per-pick worker answers) | **accept, not wired** | mailbox_emu 43/43. HIP coherent mapped memory is a written requirement with no code behind it yet (R5). |
| w5-prefill (gemm.cuh, prefill_*.cuh) | **accept, not wired** | gemm_emu 41/41. Not reachable from tierlm yet. |
| w5-rocm (HIP build of tlm_qwen4exp) | **accept** | CMake HIP flags are right (wave32, denormals kept, no fast-math); the CU count is now read on HIP (q4x_engine.cu:1143). Not verified with a real ROCm toolchain. |
| Line g: tlm_engine target, N0 hook, contracts v3 | **accept with fixes** | Contracts check passes; engine/core tests ALL PASSED; ctest 10/11 (R4). tlm_engine does not build engine/cpu/worker.cpp or engine/core/expert_home.cpp (fine while off; add them before anything uses them). |
| Referee (Q4X build with fallback, candidates, families harness, check L sharing) | **accept** | Selftest PASS (53 checks) on a quiet box; under load 2 timing windows failed (section 2.1). gate.bat falls back to a build without Q4X and says so. |
| CMakeLists.txt (TIERLM_Q4X_ENGINE, cudart fix, HIP side) | **accept, unverified on Windows** | Off by default, adds nothing then. The runtime fix matches ggml-cuda's choice (shared cudart unless GGML_STATIC). See section 6 for what may still fail. |

## 2. Evidence: everything run on the merged tree (59d8171)

### 2.1 Test runs

| Check | Command | Result |
|---|---|---|
| Contracts | `bash engine/include/check.sh` | 11 headers ok, mailbox.h / relay.h as C ok, contract smoke ok |
| Kernels | `make -C engine/kernels test PY=<venv>` | parity_types 29/29, wgemv_emu 29/29, kernels_emu **129 pass, 0 fail** (QUICK=1 under load: 85/85) |
| Device sampler | `tests/sampler_check.sh emu` | **241,963 checks, 0 failed** (55,984 seeded draws, 3,217 match-accept steps, 2,552 ratio-accept steps, 103 host fallbacks) |
| Mailbox | `make -f tests/mailbox_test.mk test` | **43 passed, 0 failed** (full and QUICK=1) |
| Prefill GEMM | `make -f tests/gemm.mk test` | **41 passed, 0 failed** (QUICK=1: 34/34) |
| engine/cpu (Makefile, -O2) | `make -C engine/cpu test` | parity **PASS** (341 ok lines, scalar to avx512-vnni), **WORKER PASS**, 0 warnings |
| engine/core | `engine/core/tests/run_tests.sh` (TLM_GGML_DIR set) | **ALL PASSED**: 82/82 vs gguf-py, 81/81 vs ggml, api 77/77, 38 corrupt cases, sweep clean |
| tlm_engine via CMake + ctest | wrapper project, Release | 10/11 pass; **tlm_cpu_parity FAILS** (45 checks NaN, R4) |
| qwen4exp family | `make test LOGITS=<CPU tierlm-logits>` | numpy model vs tierlm's ggml path ok at 1-30 tokens; emu_test all ok: widths 2-16 vs one token **57/57 bit-identical**, standalone vs family 66/66, device accept vs src/sampler.cpp 30/30; forced per-point parity within its limits (logits worst 2.0e-7) |
| DFlash drafter | `make dfl-test` | F32 / BF16 / Q8_0 ok; 8-bit reference: ring 2.9e-4, block 3.4-4.2e-4; device walk = host walk 9/9 each; shortlist candidates = head's top 8 |
| End to end (emulator tierlm) | `build_emu_tierlm.sh` + `e2e_tierlm.sh` (a copy writing its own stderr file) | see 2.3 |
| Families | the 12 tiny tests directly + `families.py run --only` the other 4 | **15 PASS, tiny_inkling2 FAIL** (its "earlier-q" variants, 8.5e-2 vs limit 6e-2: the same failure, same numbers, as on 5bc8ae0 in REVIEW_WAVE2) |
| Referee selftest | `python3 rebuild/referee/selftest/selftest.py` | **SELFTEST PASS** (53 ok, 5 min 55 s) on a quiet box. A first run while the box was saturated by other agents failed 2 timing windows only (the stand-in's Y1 baseline measured 309.8 tok/s, window 330-420; ms per check likewise): the stand-in sleeps, so load stretches it. |
| Fences | `fences.py` | models 194 code hits (19 files), OS 116 (17 files, plus os_map.cpp 16 under its exception), CUDA/HIP names 302 (26 files; q4x_engine.cu 148). Information only. |
| Default build + TIERLM_ENGINE=2 | tiny qwen4exp model, prompt and `--gen-spec` with TIERLM_Q4X_ACCEPT=1 | stdout identical to TIERLM_ENGINE unset |

### 2.2 Byte identity of the default build

Wrapper around tierlm-logits recording each call's stdout, exit code, TIERLM_* environment and stderr; the current
test scripts (they changed: logits_of, 16-wide test shapes) run once against each binary.

| Set | Calls | stdout | exit / env / stderr |
|---|---|---|---|
| 59d8171 default CPU build vs /tmp/rb-build (wave 2 merge), 12 tests, ggml held fixed (below) | 2,305 = 2,305 | **0 differ** (4.7 MB) | exit codes and environments identical; stderr identical after removing temp paths and timings, except the guess count of 2 adaptive-guessing calls (below) |

At first tiny_deepseek4 (36 of 36 calls) and tiny_sensenova (124 of 140) differed in the last digits (worst 1.9e-5
and 3.6e-4 relative). Cause found: **not tierlm's code**. The ggml sources are identical, but GGML_NATIVE compiles
ggml-cpu with -march=native, and this container's CPU no longer resolves to the same instruction set as on Dec 19
(libggml-cpu.a: 20,078 zmm instructions today, 20,552 in /tmp/rb-build and /tmp/pre-build). Linking today's tierlm
objects against /tmp/rb-build's ggml libraries gives **0 differences** on both tests (176 calls). /tmp/pre-build
(5bc8ae0) equals /tmp/rb-build on them too. Lesson for future reviews: compare with ggml held fixed, or build with
GGML_NATIVE=OFF.

With ggml held fixed (today's tierlm objects linked against /tmp/rb-build's ggml libraries), per test: tiny_models
270, tiny_qwen35 360, tiny_nemotron 70, tiny_nemochonk 62 (these four equal even with today's ggml), tiny_deepseek4 36,
tiny_sensenova 140, tiny_flashnext 264, tiny_flashnext_mtp 103, tiny_deepseek 336, tiny_gemma3 84, tiny_gemma4 140:
**0 stdout differences**. tiny_inkling2 440: 0 stdout differences (its "earlier-q" FAIL is the same on both builds, as on 5bc8ae0). The only stderr differences are in tiny_flashnext_mtp calls 19 and 42 (TIERLM_DRAFT_ADAPT=1):
"drafted 57" vs "drafted 72". The adaptive guess count follows measured timings: the old binary itself gave 72 on one
run and 57 on the next (rb vs a second rb run), so this is load, not code.

### 2.3 End to end through tierlm on the emulator (TIERLM_ENGINE=2)

tests/build_emu_tierlm.sh linked tierlm-logits with the qwen4exp step on the host emulator (from this tree's default
build). e2e_tierlm.sh on make_tiny.py's model, its MTP variant, and two random DFlash 2 drafters (windows 64 and 16):
**23 of 23 modes "guessed == plain, 0 fallbacks", "e2e: all ok"** (90 minutes on this box). Covered: scripted guesses
wrong at depths 2-6 with 3, 8 and 15 guesses; prompt lookup; MTP on the engine, on ggml's graph (TIERLM_Q4X_MTP=0), one
at a time (TIERLM_Q4X_CHAIN=0) and chained; accept on the card (TIERLM_Q4X_ACCEPT=1) with 16-20 guesses kept; draft
vocabulary 160 rows (44 of 44 in-shortlist guesses picked the full head's token); DFlash on the engine with its walk
checked against the host (23/23 walks, both windows), with accept on the card, with the draft vocabulary, and on its
ggml graphs. Against today's ggml path: 24/24 tokens on the plain tiny model; on the MTP variant they part at token 2,
where ggml's top two logits are 0.6% of the scale apart (8-bit rounding of product inputs differs; line h reported the
same). Limits: the random drafters and MTP block never get a guess kept (accepted 0), so DFlash/MTP acceptance on the
card is exercised only with rejections; the scripted runs exercise kept guesses.

### 2.4 Q4X built, TIERLM_ENGINE unset

build_emu_tierlm.sh's binary is this tree with TIERLM_Q4X_ENGINE defined (plus the emulator switch, which only acts
when TIERLM_ENGINE=2). With TIERLM_ENGINE unset, tiny_flashnext (264 calls) and tiny_flashnext_mtp (103 calls, incl.
guessing with MTP, lookup and scripted drafts) against the default build: **0 stdout, exit-code or stderr
differences**. On a real CUDA build this path also fetches the old token engine as before (read, not run: no GPU here).

## 3. Default-off safety: every hook read

With TIERLM_Q4X_ENGINE off (the default), these compile to the old behaviour:
- step.cpp:390 `tlm_on_ && (n_tok == 1 || (n_tok <= 16 && engine_takes_windows()))`: engine_takes_windows() returns
  false without TIERLM_Q4X_ENGINE (model_engine.cpp:453).
- Model::accept: the new block runs only if `tlm_pending_n_ > 0`, which only engine_window sets.
- mtp_eval: engine_mtp returns false at once (`tlm_mtp_` null). dflash_context / dflash_guess / dflash_forget: the
  `tlm_dfl_*` pointers are null. engine_check_able() is false, so the Speculator never arms a device check.
  engine_mtp_chain returns false when `tlm_mtpk_` is null, so `chained` stays false and the old draft loop runs.
- speculate.cpp: R10's accept_by_match / accept_by_ratio replace the inline loop (line k showed 1,369 calls
  identical; the 2,305 calls above include tiny_flashnext_mtp's guessing runs).
- engine_free: two extra prints, only with TIERLM_Q4X_DRAFT_VOCAB_CHECK / TIERLM_Q4X_DFLASH_CHECK set.
- engine_make: one new line, printed only when TIERLM_ENGINE=2 in a build without the step.
- tools/logits.cpp: the only intended change: no logits now exits 1 with a message (was exit 0, empty output).
- TIERLM_NEW_ENGINE off: the N0 block in step.cpp is not compiled.

With TIERLM_Q4X_ENGINE built and TIERLM_ENGINE unset: `v2` is false in engine_make, so the old token engine's entry
points are fetched exactly as before and none of tlm_window_ / tlm_check_ / tlm_mtp_ / tlm_mtpk_ / tlm_dfl_* /
tlm_short_* is set; every hook above stays inert. engine_step's extra branches test `engine_v2()` or `tlm_window_`
first. Checked by running (2.4).

One pre-existing oddity seen on the way (not this wave's): on a machine with no GPU, engine_make says "more than one
GPU" (`gpus_.size() != 1`).

## 4. Correctness risks

| Risk | Finding |
|---|---|
| Device accept only valid for plain greedy | **Not safe today.** speculate.cpp:351-352: `TIERLM_Q4X_ACCEPT=1` turns it on for every Speculator caller, and nothing calls set_device_accept (grep: no callers). tierlm-server's pick (server.cpp:3796) applies penalties, banned end tokens (`unend`), the thinking budget (`budget_force`, a side effect the device path skips) and, at temperature > 0 with TIERLM_SPEC_SAMPLING=0 or ignore_eos, a random draw with `dist_` unset. With the variable set, the server would silently produce greedy tokens instead. Default (unset) is safe. R1. |
| Draft vocabulary | Correct by construction and by test. Shortlist logits are products over gathered head rows; k_pick_short / k_dfl_top return ids through `sh_ids` on the card; checks use the full head (`m.head`), so guesses never change greedy output. e2e with TIERLM_Q4X_DRAFT_VOCAB=160 and its _CHECK counter: equal. Edge: a shortlist shorter than the drafter's sel_k pads candidates with id 0 at -inf (k_dfl_top), and the size is not clamped (R6). The shortlist's probability is over the shortlist only: it feeds the adaptive guess count, not acceptance. |
| DFlash 2 on device vs host walk | dfl-test 9/9 walks per weight type and e2e 23/23 walks identical in tokens and probabilities (CUDA arithmetic path in emulation). On HIP the walk uses float exp (README): expect occasional differences from the host walk there; output is still checked, so only guesses change. Sampled DFlash on the engine draws its uniforms up front (S per guess) from the same generator: a valid sampler, but not the same token stream as TIERLM_ENGINE unset. |
| Tier T off by default | Yes: `tier_t_min = 99` unless TIERLM_Q4X_TIER_T is set (q4x_engine.cu:251). With it on, line h measured 20/57 identical (logits within 1.8e-2), so it must stay off until T and P sum in the same order. |
| Determinism (combine orders) | Holds in emulation: P-tier windows 2-16 are bit-identical to one token at a time (57/57 here); QSA selection is ordered by prefix counts, not atomics; the mailbox combine is width-independent (mailbox_emu). |
| HIP CU count | Fixed: read for CUDA and HIP alike (q4x_engine.cu:1143). engine/kernels/AMD_STATUS.md:51 and INTEGRATION_NOTES still say it is never read. |
| HIP denormals | Kept: `-fno-gpu-flush-denormals-to-zero -fno-fast-math` on tlm_qwen4exp (CMakeLists.txt:138) and in check-rocm. CUDA side: no --use_fast_math. |
| HIP coherent mapped memory (mailbox) | **Missing in code.** gpu.h maps cudaHostAllocMapped to hipHostMallocMapped only, and no Backend implements MemKind::Mapped yet. Without hipHostMallocCoherent the worker may never see the card's posts. Latent until the mailbox is wired (R5). |
| Thread safety (server, two models) | engine_mtp, engine_mtp_chain, engine_dflash_context and engine_dflash_guess run before mtp_eval's / dflash_*'s device_mutex lock; q4x_want_hidden, q4x_mtp, q4x_dfl, q4x_hidden_out, q4x_taps_out and q4x_dfl_rows are file-scope globals in model_engine.cpp. Two loaded qwen4exp models on TIERLM_ENGINE=2 can race. R3. |
| Check report bounds | engine_window: `prod(16)`, report n_out <= n <= 16: fine. End-token list > 32: falls back to the host accept: fine. |

## 5. Rules

- **No ggml in engine/: clean.** No `#include` of ggml anywhere under engine/. "ggml" appears only in comments and in
  engine/core's oracle test (ggml_ref_stubs.c, TLM_GGML_DIR). src/model_engine.cpp still feeds the new step from the
  ggml loader's tensors through `ggml_tlm_model` (expected until the ggml-free loader exists).
- **OS calls only in src/platform: not yet.** Exceptions in scope: engine/core/os_map.cpp (16 hits, the known S9
  exception; line j's move is still held back). Standard-library calls in engine/: std::getenv (engine/cpu/cpu.cpp:78
  TLM_CPU_LEVEL; q4x_engine.cu:251 TIERLM_Q4X_TIER_T, :1462 TIERLM_TRACE_DIR/POS; family.cpp:242 TIERLM_GRAPH_HASH),
  std::filesystem::create_directories + fopen for trace dumps (q4x_engine.cu:1467-1485), std::thread in the worker.
  Not OS APIs, but settings and file writes in the engine should move behind the platform layer when S9 lands.
- **Fence 3 (only backend headers name CUDA/HIP): broken by design today.** q4x_engine.cu calls the CUDA runtime 148
  times (cudaGraph*, cudaStream*, ...) and relies on gpu.h's macros to rename them for HIP. Either the plan accepts
  "family host code may use the CUDA API spelled through gpu.h" or this moves behind tlm::Backend. fences.py's
  allowed folder engine/kernels/backend/ does not exist.
- **No copied Basalt code: clean.** Script (/tmp/w6r/cmp/ids2.py) over all 155 added/changed files in scope vs 2,459
  Basalt sources (incl. serve/web; no UI work is in scope): identifiers of 12+ characters with `_` or camel case,
  7-word comment runs, long numeric constants. 488 shared identifiers: GGUF/HF key names (ffn_gate_exps,
  num_attention_heads, predecessor_codebook ...), std/CUDA/x86 names, and a few generic ones (score_stride,
  scratch_bytes, kv_row_bytes, device_alias). 10 shared comment runs: CUDA launch signatures in gpu.h comments, test
  boilerplate, one torch RMS-norm line, and **one near-identical comment**: q4x.h:103 `const uint16_t * pred =
  nullptr, * succ = nullptr; // the selector's codebooks, ...` vs Basalt dflash2.hpp:226 (same declaration shape and
  phrase). The names come from tierlm's own src/dflash.h (0.9.11) and the drafter file's tensor names, so I judge it
  coincidence; reword the comment anyway. Constants: splitmix64 (public), GELU 0.044715, float-rounding magic.
  Still not renamed from REVIEW_WAVE2: `attn_scratch_floats` (engine/cpu/cpu.h:230).
- **No copied ggml code in engine/: clean.** Same script over the 58 changed engine source files vs ggml's src
  (minus the fork's own tlm-engine.cu): 0 comment runs, 6 generic constants. The port of tlm-engine.cu is tierlm's
  own code, as decided.

## 6. Windows / MSVC readiness (next 5090 run)

What has been through MSVC + nvcc 12.9: q4x_engine.cu as of 122a04b compiled (the failure was at link, LNK2005).
Everything since (+3,700 lines: sampler.cuh, q4x_dflash.cuh, the MTP chain, the check, the trace dumps) has not.

| # | Item | Risk |
|---|---|---|
| W1 | engine/kernels/sampler.cuh:188 `return __builtin_fma(a, b, c);` sits in the `#else` branch used when TLM_DEVICE_PASS is not defined, i.e. nvcc's host pass. nvcc documents only a few `__builtin_*` hints for all host compilers (assume, assume_aligned, expect, unreachable; ggml-cuda uses only `__builtin_assume`); `__builtin_fma` is a GCC/clang builtin, and with MSVC as host compiler the front end is likely to reject it ("identifier is undefined"), even inside a `__device__` function. Never compiled with MSVC so far (line k's sampler_gpu.cu was not in a PC run). q4x_engine.cu includes sampler.cuh, so the Q4X build would fail and gate.bat would fall back to a build without it (all q4x candidates then run the old engine). Fix: `return fma(a, b, c);`. | **likely** |
| W2 | LNK2005 fix (CUDA_RUNTIME_LIBRARY Shared on tlm_qwen4exp). Matches ggml-cuda's `CUDA::cudart` when GGML_STATIC is off. ggml-cuda itself still has CMake's default runtime property, as before (that linked fine). If LNK2005 or LNK4098 comes back, set `CMAKE_CUDA_RUNTIME_LIBRARY Shared` before add_subdirectory(third_party/ggml) so every CUDA target agrees. | medium |
| W3 | family.cpp is compiled into tlm_qwen4exp and references tlm::add_family (engine/core/registry.cpp), which is only built with TIERLM_NEW_ENGINE. Nothing references family.cpp's symbols, so the linker never pulls the object and the link is fine today. If anything starts calling make_qwen4exp, add registry.cpp to the target. | low |
| W4 | Release (TIERLM_PORTABLE, GGML_BACKEND_DL) + Q4X: tlm_qwen4exp links into tierlm_core, so every program imports cudart64_12.dll at start (not delay-loaded), where today only the optional ggml-cuda DLL does. A CPU/Vulkan machine without that DLL would fail to start. Not for the next run (dev build); decide before release zips carry the step. | later |
| W5 | Searched the new code for GCC-only constructs: `__attribute__`/`__builtin_amdgcn_*` only in HIP device branches; `__builtin_unreachable` only in the test emulator (kemu.h, TLM_EMU_FAST); no VLAs (all fixed-size arrays use constants), no designated initializers, no `<bits/...>`, no unistd.h outside os_map.cpp (not in the default build), no 64-bit `long` assumptions. std::filesystem needs C++17, which the target sets. Kernels are in namespace tlm (no clash with the fork's static kernels). | ok |
| W6 | engine/cpu needs C++20 (std::atomic wait/notify); only in TIERLM_NEW_ENGINE builds (off in the gate). MSVC /arch:AVX512 is used for the AVX-512 files. Never compiled with MSVC. | not in the gate |

## 7. Required fixes, ranked

| # | Owner | Fix |
|---|---|---|
| R1 | h (+ tools grant) | Device accept must be impossible where the pick isn't plain greedy. Make TIERLM_Q4X_ACCEPT a setting tierlm-logits reads and passes with `set_device_accept(true)` for `--gen-spec` only; the Speculator should not read the variable itself. The server never enables it until its pick (penalties, bans, budgets) is on the card. |
| R2 | k | sampler.cuh:188: `__builtin_fma` -> `fma` (W1). Then `make check-host` and a real nvcc build. Without it the next Q4X build on Windows probably falls back. |
| R3 | h | Take device_mutex in engine_mtp, engine_mtp_chain, engine_dflash_context and engine_dflash_guess (or call them after the lock), and move the q4x_* globals of model_engine.cpp into Q4xBox / the Model. |
| R4 | l (g for ctest) | tlm_cpu_parity fails under CMake Release: 45 checks with NaN (Q4_K/Q5_K/Q6_K gemv and expert tests). The library is fine (parity passes with the library at -O3 and the test at -O2, and with clang -O3); the test's own generated weights contain raw random half scales in some blocks when parity.cpp is built by GCC 13 at -O3 (-fno-unswitch-loops or -fno-inline-functions makes it pass; ASan/UBSan clean). Find the undefined behaviour or GCC bug in random_row's path, or build the test at -O2. ctest is red until then. |
| R5 | g / compartment 1 + w5-rocm | HIP mapped memory: a gpu.h helper (or Backend::alloc(Mapped)) that adds hipHostMallocCoherent on HIP, before the mailbox is wired on AMD. |
| R6 | h | Clamp TIERLM_Q4X_DRAFT_VOCAB to at least the drafter's sel_k (and a sane minimum, e.g. 1,024) so k_dfl_top never pads with id 0. |
| R7 | integrator | Docs that are now wrong: INTEGRATION_NOTES still lists w3-h as held back and has no section for line h's merges (MTP chain, device accept, draft vocabulary, DFlash 2) or their candidates; the w5-rocm "CU count never read" note and AMD_STATUS.md:51 are fixed; engine/families/qwen4exp/README.md says "DFlash 2 on the engine: not done" and "Windows can't be reached from tierlm yet" above a section saying both are done (and dates that section Dec 21). |
| R8 | h / referee | Test-harness nits: e2e_tierlm.sh writes /tmp/e2e.err (shared; two agents' runs collided here); mailbox_test.mk breaks when B= is given (the value reaches the engine/cpu sub-make, which then has no rule for build/libtlm_cpu.a). |
| R9 | carried | From REVIEW_WAVE2, still open: R8 (logits.cpp's own sampler for the sampled Y1), R9 (560 vs 570 budget figure), the os_map move (S9), the `attn_scratch_floats` rename. |

## 8. Readiness for the next PC run

**Ready, with one probable build fault to fix first (R2).** The default build is byte-identical in behaviour, the
gate falls back cleanly if the Q4X build fails, and the new step passes every emulated test available here.

- Before cutting the bundle: R2 (one line). Without it, expect "The build with the new Qwen4 step failed" in the gate
  log and every q4x candidate measuring the old engine. R1 does not affect the run (tierlm-logits only) but should be
  in before anyone sets TIERLM_Q4X_ACCEPT on a server.
- What the run should confirm on the card: (1) the gate-bat log shows the Q4X build succeeded and the speed logs show
  "replies run the ggml-free qwen4exp step"; (2) q4x vs baseline plain reply (318.8 tok/s); (3) checks on the engine:
  ms per check for 2-16 tokens (the fix order's step 1); (4) q4x-mtp-accept and q4x-dflash-accept tokens per check;
  (5) any "went to ggml" lines (fallbacks).
- Likely to look wrong but expected: tier T is off, so checks run the P-tier kernels (slower than they will be);
  experts in RAM still refuse the engine (Y3/Y4 run ggml's graph); prefill kernels are not wired (prompt speed
  unchanged); 2 spill-heavy kernels on sm_120 (line m's list).
- Not verified anywhere yet: nvcc with MSVC on any code after 122a04b; any HIP build with a real ROCm; graphs, PDL and
  the side stream on a real card for the MTP chain and DFlash graphs.

## 9. What in the plan is now wrong

- PLAN rule 5 still says 75% of Basalt; the decisions raised it to 85% (Dec 19, 23:43). Say it once.
- PLAN rule 2 and decisions say CUDA 12.8; the builds use 12.9 ("for now"). Pick one sentence.
- The yardstick table's "tierlm now" column is a day old: Y1 is 255.7 tok/s reply and 10,315 tok/s prompt, Y2 318.0
  (102% of Basalt's published 313), Y3 199.9, Y4 94.1 (INTEGRATION_NOTES, run 2026-12-19_234613). The decision line
  "Today: 60% on a plain GGUF (189 vs 313)" is superseded: plain NVFP4 is at Basalt's number; the whole Y1 gap is
  guessing.
- "Fences: only the kernel library's backend headers name CUDA or HIP": the Qwen4 family's host code names the CUDA
  runtime directly (section 5). Decide whether that is allowed.
- "Only line a edits CMakeLists.txt, src/model.cpp and src/model.h": several lines have since edited CMakeLists.txt
  and src/ (h, g, rocm, integrator). Ownership for the next wave should be restated.
- Architecture point 1 lists a context-memory pool, captured-graph registry and expert tiers in the core: none is
  built yet; TIERLM_ENGINE=2 still runs on the ggml loader's placement. Worth stating, since "ggml removed" depends on
  the ggml-free loader (N6), which no line owns now.
