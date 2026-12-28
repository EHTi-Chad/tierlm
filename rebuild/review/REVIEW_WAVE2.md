# Review of wave 2 (rebuild at b49ebce)

Independent reviewer, Dec 19. Everything below was run on this box (2 cores, no GPU, GCC 13.3) unless marked
"not verified". Scratch output is in /tmp/rv (not kept).

## 1. Verdicts

| Line | Work | Verdict | One-line reason |
|---|---|---|---|
| a | contracts v2, S0 + S1 split of src/model.cpp / model.h | **accept with fixes** | The split is proven: 2,305 tierlm-logits calls are byte-identical to 5bc8ae0. Contracts v2 missed the follow-ups from lines b, d and f (sampler rules, host expert scale, P/G line formats). |
| b | referee fixes, tools/logits.cpp switches | **accept with fixes** | Selftest passes. The new switches work in the merged build. Open: the referee's IQ1_M fixture holds infinities, fences.py still allows engine/platform/, P/G formats disagree with the contracts, and gate.bat skips line c's GPU test. |
| c | 11 new types in quant.h, gpu.h, window GEMV | **accept** | 29/29 formats pass, both as decoding and as the 1-16-column window product. Own code. Not verified on a GPU. |
| d | engine/cpu kernels | **accept** | 246/246 checks pass. No OS calls, no ggml. It includes the contracts through a `../../rebuild/...` path, and covers 18 of the 29 types. |
| e | engine/core GGUF reader, tools/gguf_diff | **accept with fixes (required)** | **Does not compile on the merged tree** (contract renamed `GgufModel` → `GgufIndex`; the rename was not applied). With the one-word rename, run_tests.sh passes everything. |
| f | src/sampler.* moved out of tools/server.cpp | **accept** | 80,198 equivalence checks pass at -O3 and -O0. The function bodies are textually identical to 5bc8ae0. |

## 2. Evidence: everything run on the merged tree

| Check | Command | Result |
|---|---|---|
| Contracts | `bash rebuild/contracts/check.sh` | 11 headers ok, mailbox.h/relay.h as C ok, smoke ok |
| Referee selftest | `python3 rebuild/referee/selftest/selftest.py` | **SELFTEST PASS**, 41 ok, 5 min 32 s |
| Parity CPU (referee) | `gen_fixtures.py` (referee's, gguf-py 0.19 env) + `g++ -I engine rebuild/referee/parity/parity_cpu.cpp` | **29 formats pass, 0 fail, 0 missing**. Also 29/29 on line c's fixtures. |
| engine/kernels | `make test B=/tmp/rv/kbuild PY=<gguf env>` | parity_types 29/29 PASS; wgemv_emu 29/29 PASS ("same" for every width, scale ok) |
| engine/cpu | `make B=/tmp/rv/cpubuild .../tlm_cpu_parity && tlm_cpu_parity` | 246 ok, **PARITY PASS** (scalar … avx512-vnni), 0 compiler warnings |
| engine/core | `engine/core/tests/run_tests.sh` (TLM_GGML_DIR set) | **FAILS TO BUILD**: `engine/core/gguf.h:74: expected class-name` (the `GgufModel` base is gone). In a scratch copy with `s/GgufModel/GgufIndex/` in gguf.h, gguf.cpp and tests/api_test.cpp: **ALL PASSED** (86/86 vs gguf-py, 85/85 vs ggml, api 77/77, 38 corrupt cases, sweep clean) |
| Sampler | `rebuild/sampler-tests/build.sh` | 80,198 checks, 0 failed (both -O levels). "sampler bodies: identical text". I also checked that old_server_sampler.cpp equals `git show 5bc8ae0:tools/server.cpp` (71 normalised lines identical). |
| Fences | `fences.py` | runs: models 164 hits, OS 132 hits (engine/core/os_map.cpp 16), GPU names 110 hits; information only (S9 is not done) |
| Families | `families.py list` | all 23 families mapped to tiny tests |
| Other gate targets | `make tierlm-chat-check tierlm-tok-test tierlm-devices` in /tmp/rb-build | build |

### The real proof: tiny models through merged vs pre-split tierlm-logits

I built origin/engine 5bc8ae0 from `git archive` in /tmp/pre-build, using the same fork copy and the same CMake options
(CPU, Release, GGML_NATIVE). Each test went through a wrapper that records every tierlm-logits call (stdout, exit
code, TIERLM_* environment, stderr), once against the old binary and once against the merged one.

| Set | Tests | Calls | stdout | exit codes / env | stderr |
|---|---|---|---|---|---|
| numpy-only (line a's six) | tiny_models, tiny_qwen35, tiny_deepseek4, tiny_sensenova, tiny_nemotron, tiny_nemochonk | 938 = 938 | **0 differ** (1.07 MB) | identical | identical apart from temp paths |
| torch-based (not run by line a: this box has torch 2.16 in /tmp/w2e-venv) | tiny_flashnext, tiny_flashnext_mtp, tiny_deepseek, tiny_gemma3, tiny_gemma4, tiny_inkling2 | 1,367 = 1,367 | **0 differ** (3.65 MB) | identical | identical apart from temp paths |

All tests PASS on both builds except tiny_inkling2. It fails its "earlier-q" variants (typical difference 8.5e-02,
limit 6e-02) **on 5bc8ae0 as well**, with the same output, so it is not a wave 2 regression. It is probably this
environment's transformers 5.27; I did not investigate. Those 20 tests cover qwen4exp (CPU graph, MTP), deepseek2,
gemma3/4 and inkling2 on top of line a's 14 families.
Not covered here: the token engine (tlm-engine.cu, CUDA only), tiny_encoders / tiny_vision / tiny_dflash (they need
other binaries), and any GPU or MSVC build.

## 3. Wave 1 fixes (REVIEW_WAVE1 section 8): done?

| # | Fix | State | Evidence |
|---|---|---|---|
| 1 | Contracts v2: RAM layers, CPU attention, no CPU-only | done | cpu.h `LayerHome`, `CpuLayers`, `CpuWork`; relay.h; INTERFACES.md point 10 |
| 2 | Device drafting + on-device accept | done (contract) | sampler.h `keep_on_device`, core.h `StepIo`/`KeepReport` |
| 3 | TIERLM_CTX + timing in logits.cpp; Y1-Y4 at 256K | done | logits.cpp switches; gate.py:168 `CTX` 262144. Ran here: `context: 4096 tokens`, `time:` lines |
| 4 | Check L for real | referee side and contract hook done; **producers missing** | no `TIERLM_TRACE_DIR`, `final` or graph-hash code in src/ or the fork. L will be summary-only on the PC |
| 5 | Tokens a check, overlap, seeded sampled Y1 | done | gate/overlap.py, gate.py:172-175. The sampled Y1 uses logits.cpp's own test sampler, not src/sampler (see fix R8) |
| 6 | P/G redefined, hooks | half done | both sides defined, but **in different formats** (R3); no producer prints `graph` lines yet |
| 7 | One platform folder | half done | PLAN says src/platform/, but fences.py:28 still allows `engine/platform/` |
| 8 | One missing-types list; Q1_0/Q2_0 fixtures | done, list now stale | ref_decoders.py works (29/29); MISSING_TYPES.md:4 still says "18 pass, 11 missing" |
| 9 | Renames; sm_75 comment | done in contracts, **not applied in engine/core** | backend.h:35-37 correct; `GgufModel` still at engine/core/gguf.h:74, gguf.cpp:550 |
| 10 | gate.bat path normalisation | done | selftest: "9 spellings inside caught, 6 others allowed" |
| 11 | One Y1 budget figure (C) | **not done** | rebuild/kernels/QWEN4_DECODE_BUDGET.md:192 says 560, :223 says 570 (no wave 2 line owned it) |
| 12 | Linux gate.sh | not started (later, as planned) | |

## 4. Cross-line mismatches after the merge

| # | Mismatch | Where | Owner |
|---|---|---|---|
| X1 | `GgufModel` vs `GgufIndex`: engine/core does not compile | engine/core/gguf.h:1,17,74; gguf.cpp:550; tests/api_test.cpp:1,19,138 vs contracts gguf.h:27 | e (or the integrator: one sed) |
| X2 | Contract sampler.h vs src/sampler.h: `top_k <= 0: off` (sampler.h:21), but the real rule is 1024. The order is wrong: the contract says top-k, top-p, min-p (line 5); the code runs min-p before top-p (src/sampler.cpp:76-82). `kMaxCandidates = 64` (line 36) can hold fewer than the 1024 the host may keep. `seed` per call (line 27) cannot reproduce the server: one mt19937 runs on across tokens and checks. `logit_bias` exists in the contract but not on the host. Tie order (lower id first) and libstdc++-vs-MSVC RNG are not mentioned. | rebuild/contracts/include/tlm/sampler.h | a |
| X3 | `ExpertPart::scale` is device-only; the CPU worker (engine/cpu `ExpertMat::scale`) needs a host copy | contracts core.h:108 vs engine/cpu/cpu.h `ExpertMat` | a |
| X4 | Check P per-tensor line: contract `placement_line` prints `place NAME home=… dev=… file_type=… type=… layout=… bytes=… pinned=…` (tensor.h:103-108). Referee expects `home tensor NAME HOME device D pinned … layout … type … bytes …` plus `home experts NAME FIRST-LAST HOME` lines (TRACE_FORMAT.md:91). `parse_homes` keeps only `home ` lines (gate/tools.py:262), so the contract's lines would be **silently ignored**. | tensor.h vs TRACE_FORMAT.md §2, tools.py | a + b (pick one; I suggest the referee's, plus `file_type`) |
| X5 | Check G line: contract `graph <kind> <width> <16 hex>` (core.h:213-216) vs referee `graph: KIND tokens N nodes M hash H` (TRACE_FORMAT.md:99, tools.py:254 regex). Also the contract hashes addresses as (allocation, offset), while the referee says never addresses: that is fine only if allocation numbering is deterministic. Say so. | core.h vs TRACE_FORMAT.md §3 | a + b |
| X6 | Trace: the contract (family.h:43-49) names points `tr:<name>-<layer>` and does not list `final`. TRACE_FORMAT.md needs `final` and the line `trace NAME … pos P`. Compatible otherwise: the core-side sink prints. | family.h vs TRACE_FORMAT.md §1 | a |
| X7 | Selftest can't catch X4/X5: fake_tierlm.py prints the referee's formats, not the contract's | selftest/fake_tierlm.py | b |
| X8 | Two type tables: line e's `in_quant_h` column is stale, false for all 11 types line c added (gguf_types.cpp:25-45). Ids, block sizes and bytes agree everywhere: 36 ids in e, 29 weight types in quant.h `type_info`, Q2_0 = 42 in both, Q8_1 = 32/36 bytes in e (not in quant.h: activations only). | engine/core/gguf_types.cpp | e (derive the column from `tlm::type_info`) |
| X9 | Two fixture generators: the referee's still writes non-finite IQ1_M references (**768 of 32,768 values infinite or NaN**, max 1.06e6); parity_cpu skips those rows' dot checks. Line c's generator: 0 non-finite. gate.bat:155 calls the referee's. | rebuild/referee/parity/gen_fixtures.py vs engine/kernels/tests/gen_fixtures.py:60 | b (call line c's from gate.bat and parity/CMakeLists, delete the copy) |
| X10 | engine/ reaches into rebuild/: `#include "../../rebuild/contracts/include/tlm/mailbox.h"` (engine/cpu/cpu.cpp:5, tests/parity.cpp:15); engine/core/CMakeLists.txt:18 | engine/cpu, engine/core | a (move contracts to engine/include/tlm), then d, e |
| X11 | `kWinMax = 16` (engine/kernels/wgemv.cuh:26) duplicates `kWidestWindow = 16` (core.h:27); `WgemvArgs` is not `MatView` | engine/kernels | c (glue in wave 3) |
| X12 | Mailbox layout and `Act` enum: **agree** (engine/cpu parity drives a Mailbox laid out by contracts mailbox.h; `cpu::Act` = `CpuExpertRecipe::Act`). engine/cpu has no relay.h worker yet (RAM layers, RAM attention box): wave 3. | | — |

All the contract headers and engine headers compile together in one translation unit once X1 is fixed (checked: core.h,
cpu.h, gguf.h, engine/cpu/cpu.h, engine/core/gguf.h, quant.h). One library target is feasible.

## 5. Rules

- **No ggml in new engine code: clean.** No `#include` of ggml anywhere in engine/, contracts or src/sampler.*. ggml
  is used only as a test oracle: engine/core/CMakeLists.txt:39-52 (`gguf_diff_ggml`, only with TLM_GGML_DIR),
  tests/ggml_ref_stubs.c, and the `#ifdef TLM_GGUF_DIFF_GGML` half of tools/gguf_diff.cpp. That is acceptable. Keep
  it out of any shipped target.
- **OS calls only in src/platform/: not yet** (S9). New ones: engine/core/os_map.cpp (16 hits, Windows half never
  compiled). engine/cpu has no thread pinning or OS calls (cpuid/xgetbv intrinsics only), so that INTEGRATION_NOTES
  item is moot for now.
- **No copied Basalt code: clean.** Script /tmp/rv/cmp/ids.py compared identifiers of 10+ characters and 7-word
  comment runs. engine/, src/sampler.* and the contracts against 2,436 Basalt sources: **0 shared comment runs**.
  256 shared identifiers: almost all are CUDA/HIP runtime, x86 intrinsics, Win32 and std names. Project-like overlaps:
  `attn_scratch_floats` (engine/cpu/cpu.h vs Basalt gemma4 attn.cu: different signature and meaning), `quantize_act`,
  `decode_row`, `make_experts`, `SamplerParams` + `penalty_last_n` + `history_len`. The last three come from the
  contracts' sampler.h, whose `draw(logits, …, history, history_len, params)` resembles Basalt's `sample_tokens` (also
  llama.cpp's vocabulary). Low risk, but rule 8 says no identifier-for-identifier structure: rename the sampler three
  when fixing X2 (a), and `attn_scratch_floats` (d).
- **No copied ggml code in engine/: clean.** Same script against third_party/ggml/src: 0 shared comment runs, and no
  ggml-specific identifiers. The new decoders (quant.h:286-350) are per-element random-access functions, structurally
  unlike ggml's row loops. Signs use a parity function (`sign7`), not ggml's `ksigns` table. The IQ code books
  (engine/kernels/iq_grids.h) are generated from gguf-py's numbers (MIT) into tierlm's own 2/3-bit packing by
  tools/gen_iq_grids.py. That is format data, not code, and I accept it. The Q1_0/Q2_0 references come from the format
  definitions.

## 6. Required fixes, ranked

| # | Owner | Fix |
|---|---|---|
| R1 | e / integrator | X1: `GgufModel` → `GgufIndex` in engine/core (3 files). Then run run_tests.sh. Blocks every engine/core use. |
| R2 | a | X2: rewrite contracts sampler.h from src/sampler.h. Rules in the real order; top_k 0 = 1024; candidates sized to the keep count (or a stated cap with a host fallback); a sampler-owned RNG state that runs on (seed at load/reply), not a per-call seed; drop or define `logit_bias`; tie order; and a note that an RNG matching libstdc++ is a new setting. |
| R3 | a + b | X4/X5/X6: one format each for P per-tensor lines, G lines and trace names (incl. `final`); update fake_tierlm.py so the selftest checks the contract's format (X7). |
| R4 | a | X3: host `scale` in `ExpertPart` (or `CpuExpertRecipe`). X10: move contracts to engine/include/tlm and fix d's and e's include paths. |
| R5 | b | X9: gate.bat and parity/CMakeLists use engine/kernels/tests/gen_fixtures.py; remove the referee's copy. Add line c's first GPU job to gate.bat's PARITY block: `cmake -S engine\kernels -DTLM_KERNELS_CUDA=ON` → `kernels_gpu.exe <fixtures>`. Today the gate never runs it. |
| R6 | b | fences.py:28 and README:199: drop `engine/platform/`. MISSING_TYPES.md: now 29/29, 0 missing. |
| R7 | e | X8: `in_quant_h` from `tlm::type_info` (one table). Move os_map.* to src/platform/ with S9. |
| R8 | b (tools grant) | logits.cpp's seeded sampled run uses its own sampler (top-k → top-p, no min-p or penalties: logits.cpp:194-240). Switch it to `tierlm::distribution`/`sample` so the referee measures the shipped sampler. Do it after the first baseline, or the baseline changes. |
| R9 | C (kernels docs) | Wave 1 fix 11: one Y1 budget figure (560 vs 570). |
| R10 | f | src/speculate.cpp still has its own accept loop: switch it to `accept_by_match`/`accept_by_ratio`, behind the same T check. |

## 7. Readiness for the first PC run

**Ready for the setup run (QUICK=1), with known gaps.** The bundle builds and clones (`make-bundle.sh /tmp/rv/test.bundle`:
6.9 MB, rebuild at b49ebce, verified, clone checks out). Every target gate.bat builds (tierlm-logits, -run,
-chat-check, -tok-test, -devices) builds on Linux from the merged tree. logits.cpp's switches work (TIERLM_CTX,
TIERLM_TIMING, TIERLM_SHOW_HOMES checked on a tiny model).

What Chad does, in order:
1. An agent runs `sh rebuild/referee/make-bundle.sh` (writes /mnt/user-data/outputs/tierlm-rebuild.bundle) and sends
   Chad that file and rebuild/referee/gate.bat. The bundle should be cut after R1 at least.
2. Chad makes `C:\dev\referee` and puts both files in it.
3. In gate.bat (Notepad), set `MODEL_NVFP4` and `MODEL_Q4KXL` to the exact files under G:\Models. For the Unsloth
   split model, use the `-00001-of-` part. Set `QUICK=1`. Check `CUDA_VER` (12.8 must be installed; else 12.9).
4. Check that `C:\dev\tierlm-oracle` has gguf and numpy (parity) and the torch stack (families). Check that
   C:\dev\tierlm has the ggml submodule at 16cc67d8, so nothing is downloaded.
5. Close GPU programs (tierlm, ComfyUI, games), then double-click gate.bat. About 40 minutes.
6. Send back `results\latest\gate-results.md`, `gate-log.txt`, `results\gate-bat-*.log` and `results\parity-*\`.
7. If the setup run is clean: QUICK=0 for the full baseline, about 3 hours unattended.

What could fail or look wrong:
- **The MSVC + CUDA 12.8 build of the split src/model/*.cpp has never been compiled** (GCC only), and neither has
  the release code with CUDA 12.8 (releases used 12.9). A build failure stops the gate at `build_fail`. This is the
  most likely real failure; the gate-bat log says where.
- Expected, not faults: Y1 shows STOP (185 vs 500 tok/s). Check L is "summary only" (no whole-vector or `final`
  producer). Check G is "no hook". P compares only `home …` lines (fine for baseline against itself).
- parity_gpu.cu compiles for the first time; a failure there is logged but does not stop the gate. kernels_gpu.cu is
  not run at all until R5.
- engine/core, engine/cpu and engine/kernels are not in the main build, so R1 does not block the gate. It blocks the
  bundle being a clean tree.

## 8. Proposed wave 3

PC-free first. Files never overlap; each line keeps its own small CMake until line g wires them in.

| Line | Compartment | Work | Files (owned) | Checked here by |
|---|---|---|---|---|
| g | 1 | R1, R2, R3 (contract side), R4. Then **one ggml-free library target `tlm_engine`** (engine/core + engine/cpu + engine/kernels host code, contracts in engine/include/tlm) built from the main CMakeLists behind `TIERLM_NEW_ENGINE` (default OFF). Then N0's host pieces: `TensorTable` adapter over today's placed tensors, family registry, `Model::step` asks `make_family` first with fallback. | rebuild/contracts → engine/include/tlm/*, CMakeLists.txt, engine/CMakeLists.txt, engine/core/registry.*, engine/core/tensor_table.*, src/model/step.cpp (hook only) | check.sh; the six+six tiny tests byte-identical with the setting off |
| h | 4 | **N1: port tlm-engine.cu to engine/families/qwen4exp/** (width 1 first, then windows 2-16) on `wdot.cuh`/`wgemv.cuh`, bound from src/model_engine.cpp behind `TIERLM_ENGINE=2`, old engine as fallback. Implements `trace_points` (incl. `final`) and the contract's P/G lines. | engine/families/qwen4exp/*, src/model_engine.cpp | compile checks (clang + ptxas 12.8, hip shim, like line c's `check-cuda`/`check-hip`); host-emulated per-layer parity against a numpy step of tests/tiny_flashnext's model |
| i | 0 | R3 (referee side), R5, R6, R8 after the baseline, Linux gate.sh (fix 12); producers of `TIERLM_TRACE_DIR` whole vectors and `graph:` lines **in the ggml path only** (tools/logits.cpp plus a trace callback in src/model/build.cpp only after line j's S2 is in, or ask g) | rebuild/referee/*, tools/logits.cpp | selftest with contract-format stand-ins |
| j | 2 | S2 (load_once into sections, one commit each), then S3 (placement as a pure function with recorded inputs); R7; S9 platform folder for os_map and mapped_file | src/model/load*.cpp, load.inc, src/core/placement.*, src/platform/*, src/mapped_file.*, engine/core/os_map.* (move), engine/core/gguf_types.* | T byte-identical (tiny tests), P lines identical |
| k | 6 | **N3: GPU sampler + accept step** in engine/kernels/sampler.cuh, host-emulated (`TLM_HOST_EMU`) against src/sampler.* token for token (reuse sampler_equiv's cases); R10 | engine/kernels/sampler*, engine/kernels/tests/sampler_*, src/speculate.cpp | sampler_equiv-style parity, host emulation |
| l | 7 | N4's CPU worker: mailbox worker loop and relay.h boxes (RAM layers, RAM attention) over engine/cpu kernels; the 11 new types in the CPU row products (rule 6: today ggml-cpu reads them); q4_0/q5_0 context memory | engine/cpu/* | engine/cpu parity extended; a fake-GPU poster thread |
| m | 3 | Window GEMV variants N1 needs (router, fused norms, rope, decode attention f16/q8_0, DeltaNet step) in host emulation; X11 glue (`MatView` → `WgemvArgs`) | engine/kernels/* except sampler* | make test, check-cuda, check-hip |

Order: g's R1-R4 first (a day), then everything in parallel. h depends on g's library target and on m's kernels; until
they land it builds against engine/kernels as it is now.
**Needs the 5090** (after the baseline): kernels_gpu and parity_gpu on sm_120, then h's port as the first candidate
in candidates.txt.
