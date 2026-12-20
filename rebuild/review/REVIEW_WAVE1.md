# Wave 1 review (independent)

Reviewer: not an author of any of this. Branch `rebuild` at 1c7cef5. Read against PLAN.md including "Decisions from
Chad". No GPU or CUDA toolkit here; the ggml fork was read from the read-only clone at /tmp/ggml-ro (16cc67d8, the
commit the submodule pins; `third_party/ggml` is empty in this checkout).

## Verdicts

| Deliverable | Verdict | One line |
|---|---|---|
| A, rebuild/referee/ (1c7cef5) | **Accept with fixes** | Solid, safe, self-tested gate; but Y1 is not timed at 256K, the per-layer check can't see the new engine as written, and the guessing-path figures C says matter aren't reported. |
| B, rebuild/contracts/ (54ead75) | **Accept with fixes** | MAP and split plan are accurate and usable; the contracts predate Chad's CPU decisions and have no device-side draft/accept path and no trace hook. |
| C, rebuild/kernels/ (9e60768) | **Accept** (small fixes) | Numbers check out against the code, the fork and Basalt's docs; the "why it circled" diagnosis is right and is the most useful finding of the wave. |

## 1. What I ran here

| Run | Result |
|---|---|
| `python3 referee/selftest/selftest.py` | **PASS**, all 16 checks (4 min 30 s). |
| `parity/gen_fixtures.py` + `parity_cpu` (gguf 0.19 in a venv) | **PARITY PASS**: 18 formats bit-exact, dot error ≤ 4.2e-8; 9 MISSING (IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, TQ1_0, TQ2_0). Q1_0 left out ("gguf-py can't decode it"); Q2_0 not listed at all. |
| `referee/fences/fences.py` | exit 0; counts 165 / 94 / 71 in code, matching the README. `--strict` exits 1 (expected today). |
| `referee/families/families.py list` | All 23 entries of PLAN rule 4 mapped to existing `tests/tiny_*.py` (checked: every file exists). |
| `contracts/check.sh` | **PASS** with g++, and with `CXX=clang++`. |
| `kernels/budget.py` | Runs, exit 0; its tables agree with QWEN4_DECODE_BUDGET.md, apart from one 10 tok/s difference (fix C1). |

## 2. Claims checked against the code

| Claim | Verdict | Evidence |
|---|---|---|
| B: tlm-engine.cu is 1,700 lines, CUDA+HIP, ggml ties are `common.cuh` + `vecdotq.cuh` | **True, slightly understated** | `wc -l` = 1700; includes at lines 13-15. Also uses `ggml_type` / `GGML_TYPE_*`, `ggml_type_size/name/blck_size` (1132, 1250, 1318), `ggml_cuda_set_device` (1526, 1642), `block_q8_1`, `GGML_USE_HIP` and ggml's HIP name mapping. All small; the porting plan (wdot.cuh + gpu.h) covers them. |
| B: MAP line ranges | **True** (spot-checked 19 boundaries in src/model.cpp, all on the stated function edges) | e.g. 735 `Model::load_once`, 3830 `pin_cpu_layers`, 6380 `ink_layers`, 7537 `Model::eval`, 8729 `adapt_hot`. Small issue: S0's `dsv4.cpp` (6338-6376) starts with the MTP block's comment (6338-6343). |
| B: tlm-engine line table | **True** | 74-121 type table (`TLM_QT` at 82-93), 1134 `struct Engine`, 1649-1656 capture/replay, `ggml_tlm_step` takes one token and copies logits to the host. |
| C: engine does only plain one-token steps | **True** | src/model_engine.cpp:201 refuses `n_tok != 1`, `snapshots > 1`, `want_hidden`, `n_logits > 1`. |
| C: 3.06-3.19 ms a word | **True, on Q4, not NVFP4** | fork commit 3b90cbb8 message: "3.23-3.33 vs 3.06-3.19 ms a word, Q4". |
| C: PLAN's 176 tok/s / 5.45 ms predates the engine | **True** | ENGINE_PLAN commit e3914d9 at 13:16; the engine's first commit 5f46c62f at 13:52 the same day. |
| C: bytes a token (3,272 MB NVFP4) | **Checked by hand** | e.g. GDN in 2,048×12,352×30×1.0625 B = 806 MB; head 2,048×248,320×1.0625 = 540 MB; experts gate/up 8×2,048×1,024×40×0.5625 = 377 MB. Total routed expert weights 32.2 B, consistent with 35B-A3B. |
| C: Basalt figures (KLD 0.107 / 0.072, 0.0713 / 0.0708; 313 / 529 / 1,080; "over 7 tokens a window") | **True** | Basalt docs/precision/qwen4-35b-a3b.md:112-114; docs/models/qwen4-35b-a3b.md:193, 207-211. |
| C: checks cost +1 ms graph and +2-3 ms logits | **True (as recorded)** | docs/ENGINE_PLAN.md:24. |
| C: RAM experts use ggml-cpu | **True** | src/model.cpp:221-222 (`ggml_backend_cpu_type_traits`, `..._vec_swiglu_f32` by proc address). |
| A: tierlm-logits prints/accepts what the gate assumes | **True** | tools/logits.cpp: `--gen`/`--gen-spec` (45), `TIERLM_SHOW_PLACEMENT` lines (117-122), `steps %d, drafted %d, accepted %d[, lookup]` (198, 242), `TIERLM_STEP_TOP` with `--step` (339); context = prompt + reply + 16 (74, 81); no timing print. Targets exist (CMakeLists.txt:85-92). |
| A: "nothing reports whether a step fell back to ggml" | **False** | model_engine.cpp prints `engine: replies run tierlm's token engine` (194), `engine: not used for this model (...)` (64) and `engine: a step went to ggml's graph (<why>)` once per reason (207). The family check can use these today. |
| A: "the trace exists only on ggml's graph" | **False** | the fork has `TIERLM_ENGINE_TRACE` (tlm-engine.cu:1145, 1220, 1529) printing the same `trace NAME [..] sum S rms R | last: ...` format. Both traces print only sum, RMS and 4 numbers, so neither allows a per-element error check (fix A3). |
| B PLAN_NOTES 6: grow/lend need CUDA VMM, one card | **True** | model.cpp:1978-1993, 7674 (`ggml_backend_cuda_vmm_*` proc addresses). |
| B PLAN_NOTES 7: DeepSeek V4 graph rebuilt each step | **True** | model.cpp:8239-8241 (`!hp.dsv4` in `cacheable`). |
| B check P: `TIERLM_LOAD_TRACE` output byte-identical | **Can't work** | model.cpp:2893-2895 prints seconds; times differ every run. |
| B backend.h:33: "sm_75 has m16n8k8 FP16 only" | **Wrong** | Turing also has int8 `mma.sync.m8n8k16` (C's KERNEL_LIST finding 1 is the correct one). |

## 3. Consistency between the three

**B's interfaces against C's budget**

| C needs | In B's contracts? |
|---|---|
| Multi-token check windows inside the engine | Yes: `Family::record_decode(w)`, `kMaxWindow = 16`, per-step values in device `StepArgs`. |
| Token pick on the GPU | Partly: `Sampler::draw` reads device logits, but returns host `Draw`s. No on-device accept (compare guesses, count kept, write next inputs) that C budgets at 0.10 ms with "16 bytes back". |
| DFlash 2 drafter hook | Partly: taps (`StepIo::taps`, `want_taps`) yes; `Drafter::guess` returns host `std::vector` ids, so every check pays draft→host→device. Needs a device-resident variant writing straight into `StepIo` tokens. |
| Grouped experts in a window | Yes in principle: `ExpertLayer::slot_of` on the device; grouping is inside K11. |
| Draft vocabulary | Not modelled: no place for a load-time derived table (Architecture 2 lists it). Must be built at load, never saved as a side file (rule 1). |
| Per-layer trace for check L | Missing: no trace/debug-tap hook in `Family`. |

**A's referee against what C says matters**: plain step ms = Y2 ms/word (reported). Tokens a check and ms a check are
not reported, only "guesses kept %" (report.py:42-45, 180-183), though `steps` and `accepted` are parsed. Expert overlap
between neighbouring tokens (C's measurement #2) has no script. Y1 is measured greedy for 1,024 tokens; C notes
Basalt's 580 used Basalt's own sampling defaults over a 16K-token reply (ENGINE_PLAN table), so greedy may flatter
tierlm's acceptance.

**B's split checks against A's referee**

| B check | Implemented by A? |
|---|---|
| T tokens | Yes (256 tokens; B says 512: agree one number). Tiny models on CPU: via families.py. |
| V speed | Y2, Y3 yes; Y6 no (no laptop runner). |
| P placement | No (and B's definition can't work: above). |
| G graph hash | No (no hook in the code either). |
| B builds | Only the 5090's sm_120 build; no all-arch, no ROCm, no Linux build. |
| L per-layer + KL | No: trace forces `TIERLM_ENGINE=0` (accuracy.py:90), compares RMS magnitudes only (accuracy.py:220-234), on the prompt path the decode engine never runs. The KL part exists (prompt last logits, ggml path) and the near-tie token rule exists. |

## 4. Rules

| Rule | Status |
|---|---|
| No ggml in the new engine | Respected in all three designs. Contract headers contain no ggml or vendor names outside backend.h (grep). |
| Every family covered | Yes: FAMILY_BLOCKS covers all 20 archs + bert, nomic-bert, mmproj; families.py maps each to a test. |
| Formats "as they come" (rule 1) | **At risk**: 9-11 types missing from engine/quant.h while README's tested files include UD-IQ3_XXS (DeepSeek V4 Flash, Flash-Next). The three lists disagree: A 9, B 9, C 11 (adds Q1_0, Q2_0: ggml types 41, 42, ggml.h:433-434). |
| sm_75-sm_120, RDNA3/4, CUDA 12.8 | Designed for (B check B, C's sm_120a note). Nothing compiles anything for AMD yet; the referee has no ROCm runner. |
| CPU features kept (Chad, Dec 19) | **B not updated**: INTERFACES "What the contracts leave out" drops whole layers on the CPU; `CacheView::in_vram=false` streams context memory over the link, while today's `TIERLM_KV_RAM=1` does attention on the CPU (model.cpp:1821, 2248). CPU-only mode is still in B's build check (fine for the ggml releases, not for the new engine). |
| Multi-GPU later | Contracts are one card (`Core::gpu()`) but `TensorDesc::device` keeps the door open. OK. |
| Accuracy first | A enforces it. OK. |

## 5. Copying from Basalt

**No copied code or prose found.** An 8-word-sequence comparison of every rebuild/ file against Basalt's source and
docs gives 132 shared sequences, all boilerplate (`#include` lists, `for (int i = 0; i < 32; ++i)`, the standard q8
`amax / 127` quantize, `"blk." + std::to_string(il) + "." + suffix`). None in any .md file.
Identifier overlap: B's headers reuse Basalt type names `WeightRef`, `GgufModel`, `SamplerParams`, `kMaxWindow`,
`ExpertLayer`, `StepArgs`, `DeviceInfo`, and a sampler signature with `history, history_len`. Contents differ (B's
`WeightRef` mirrors tierlm's `ggml_tlm_mat`; Basalt's holds plane sizes and provenance; B's `SamplerParams` follows
tierlm's server sampler). Not copying, but rule 8 names identifier structure: renaming the four most distinctive
(`WeightRef`, `GgufModel`, `kMaxWindow`, `ExpertLayer`) costs nothing now and nothing later (fix B5).

## 6. gate.bat on Chad's PC

Safe to run when the PC is free. No `del`, `rd`, `rmdir`, `format` or registry writes; the Python scripts delete only
their own temp file (tools.py:144). Writes: `C:\dev\referee\*`, `C:\dev\tierlm-rebuild\*` (clone, detached checkout,
build folders, one local `git config` for the submodule URL), `%TEMP%\referee-vs.txt`. Reads `C:\dev\tierlm` (a local
clone of ggml's objects, hard links at most; git never edits objects). Network: one `git fetch` from
github.com/EHTi-Chad/ggml only when the pinned commit is missing locally (stated in README). Refuses a dirty checkout.
Every failure jumps to a labelled STOP line with the log path.
Minor: the `C:\tierlm` guard (line 68) matches only that exact string (`C:\tierlm\`, `C:/tierlm` or a subfolder pass);
cmd syntax, vswhere and vcvars have never run (A says so).

## 7. The gaps the agents raised

| Gap | Confirmed? | Before wave 2? |
|---|---|---|
| IQ1/IQ2/IQ3/TQ (and Q1_0/Q2_0) missing from quant.h | Confirmed (parity run). | Not blocking for qwen4exp on NVFP4/Q4_K_XL; required before any family leaves ggml for files that carry them. Unify the list now. |
| engine/platform vs src/platform fence | Confirmed: PLAN says src/platform/ only; fences.py allows both (fences.py "allowed in"). | **Yes**: one folder, decided by B with A, before S9 and N0. |
| tierlm-logits lacks context size and timing | Confirmed (logits.cpp:74, 81; no clock). | **Yes, before the first PC run**: Y1 at 256K is what made the model not fit (ENGINE_PLAN "Why" 1); timing Y1 at a 2-4K context hides it. |
| Stale Y2 baseline | Confirmed (dates above). | Re-measure on the first PC run; no code change. |
| FP4 vs int8 decode activations | Resolved by C with Basalt's measurement: 8-bit activations for decode (KLD 0.0713 vs 0.0708 at 16-bit; W4A4 0.107). | No. |
| CPU expert kernels | Confirmed (model.cpp:221). | Can start now, PC-free (this box has AVX2 and AVX-512). |
| GPU virtual memory on AMD / multi-GPU | Confirmed for CUDA-only today; AMD unknown. | Not blocking; needs the AMD tester. Contract fallback (reserve all) is right. |
| Graph per width for DeepSeek V4 / Inkling 2 | Confirmed for DeepSeek V4 (model.cpp:8239); Inkling's kernel count not checked. | No: `Family::capturable()` covers it until N8. |

## 8. Required fixes, ranked

| # | Owner | Fix | Why |
|---|---|---|---|
| 1 | B | Contracts v2 for Chad's Dec 19 decisions: whole layers in RAM and CPU attention over RAM context memory (own CPU kernels, a worker contract like the mailbox); drop CPU-only from the new engine. | Chad's decisions; today's contracts exclude two kept features. |
| 2 | B | Device-side drafting path: `Drafter` may write guesses into `StepIo` tokens on the device; an on-device accept step (compare, count, next inputs) with only the kept tokens coming back. | C's 500 tok/s budget assumes it (0.10 ms a check); host round trips per check undo part of the gain. |
| 3 | A (+tools grant) | `TIERLM_CTX=N` and steady-clock timing lines in tools/logits.cpp; time Y1-Y4 at their yardstick context (256K / 128K). | Y1's headline must include the 256K memory cost. tools/logits.cpp is not in SPLIT_PLAN's ownership table: give it to compartment 0. |
| 4 | A + B | Check L for real: per-layer comparison on decode steps using `TIERLM_ENGINE_TRACE` vs `TIERLM_TRACE` at the same position, extended to dump whole vectors (max relative error), plus a `Family` trace hook in the contracts. | Without it no Track N step can pass the accuracy gate except by tokens alone. |
| 5 | A | Report tokens a check (1 + accepted/steps) and ms a check for every guessing run; add an expert-overlap script over Y1's reply; add a seeded sampled Y1 at Basalt's default settings beside the greedy one. | These are C's deciding numbers; comparing to Basalt's 580 needs like settings. |
| 6 | B + A | Redefine check P (placement report and per-tensor homes, not LOAD_TRACE seconds) and add a G hook; A implements both. | P as written can never pass; S2/S3 depend on P, S0/S5/S6/S8 on G. |
| 7 | B, A | Platform folder: one place (PLAN says src/platform/), fences.py to match. | Fence and S9 must agree before code moves. |
| 8 | A, B, C | One list of missing weight types (11, incl. Q1_0 and Q2_0); parity fixtures for Q1_0/Q2_0 from our own reference decoders, since gguf-py 0.19 lacks them. | Rule 1; three documents disagree. |
| 9 | B | Rename `WeightRef`, `GgufModel`, `kMaxWindow`, `ExpertLayer`; fix backend.h's sm_75 comment (int8 MMA exists). | Rule 8 hygiene; correctness of the tier table. |
| 10 | A | gate.bat: normalise SRC/REFEREE_HOME (trailing `\`, `/`, subfolders of C:\tierlm) before the guard. | Belt and braces for Chad's running copy. |
| 11 | C | Section 6 table says 560 tok/s at 3.40 ms with the draft vocabulary, the check budget below it says 570: make them one figure. Note that ENGINE_PLAN's "Basalt 382 (2.6 ms)" is a prose reply with guessing, not a plain step, so 313 (3.19 ms) stays the plain reference. | Avoids someone gating on the wrong Basalt number. |
| 12 | A | Referee runner for the other PCs (Linux `gate.sh` for the 2070 Super and the AMD tester; Y5-Y8). | Rule 5's "75% elsewhere" and Y8 have no referee yet. Later, not blocking. |

## 9. Decisions for Chad (short)

1. **The DFlash 2 drafter file is safetensors.** C's numbers say 500 tok/s on Y1 needs DFlash 2 (MTP tops out at about
   420-470). tierlm already reads that drafter as published on Hugging Face. OK for the new engine to keep a small
   reader for the drafter only? (Your "safetensors reader later, if ever" was about NVFP4 models.)
2. **When ggml goes, Vulkan users (Intel Arc, pre-RTX 20 NVIDIA, older AMD) and ROCm RDNA2 (RX 6000) lose tierlm**
   (B, PLAN_NOTES 4). Accept the drop, or keep a ggml "compatibility" release? Not needed until the end, but it
   changes whether the ggml path must stay maintained.

## 10. Proposed wave 2

No PC needed for anything in the first block. Files never overlap between parallel lines.

**Start now, in parallel (PC-free):**

| Line | Compartment | Work | Files | Checked here by |
|---|---|---|---|---|
| a | 1 (B) | Fixes 1, 2, 4 (hook), 6, 7, 9: contracts v2. Then S0, then S1 (serial, one owner). | rebuild/contracts/*, then src/model.cpp → src/model/*, src/model.h, CMakeLists.txt | check.sh; Linux CPU build in a scratch copy with the fork; tiny-model tests on the CPU (T) |
| b | 0 (A) | Fixes 3, 4 (referee side), 5, 6, 8, 10; tools/logits.cpp options. | rebuild/referee/*, tools/logits.cpp | selftest with updated stand-ins |
| c | 3 | engine/: the 11 missing types in quant.h + wdot (own code from the format definitions), gpu.h wrappers (shuffles, PDL, async copies, MMA), P-tier window GEMV (1-16 columns) in host emulation; compile-check with the CUDA 12.8 nvcc wheel (`nvidia-cuda-nvcc-cu12==12.8.*`) if the proxy allows it. | engine/quant.h, engine/wdot.cuh, engine/gpu.h, engine/kernels/* | parity_cpu (all types), host-emulated window parity |
| d | 7 | CPU expert kernels (AVX2/AVX-512, runtime dispatch) against quant.h; CPU attention over f16/q8 context memory. | engine/cpu/* | parity against quant.h on this box (AVX-512 present) |
| e | 2 | S10: ggml-free GGUF reader + `gguf_diff` tool. | engine/core/gguf.*, tools/gguf_diff.cpp | diff against gguf-py on the tiny models' files |
| f | 6 | S7: host sampler out of tools/server.cpp into src/sampler.* (the reference for the GPU sampler). | tools/server.cpp (sampler section), src/sampler.* | seeded T on tiny models |

**After line a's contracts v2 (still PC-free):** compartment 4 ports tlm-engine.cu off ggml into
engine/families/qwen4exp/ (width 1 first, then windows), bound from src/model_engine.cpp behind a setting, old engine as
fallback. It must not edit src/model.h while S0/S1 run. S5, S6, S9 follow S1 as SPLIT_PLAN says.

**Needs Chad's 5090 PC (when he frees it), in this order:**
1. Copy gate.bat and the bundle to C:\dev\referee; `QUICK=1` run to prove the setup (about 40 min).
2. Full baseline run: re-measures Y2 with today's engine on NVFP4 at 256K (the stale baseline), Y1-Y4, the CPU
   reference, families and parity on the GPU (about 3 h, unattended).
3. The cheap measurements C asks for first: expert overlap on Y1's reply, tierlm's DFlash 2 acceptance on Y1,
   `tierlm-inspect` on the UD-Q4_K_XL file, kbench.
4. First compile and run of parity_gpu.cu and of line c's kernels on sm_120; then compartment 4's port as a candidate.

**Needs other PCs (later):** 3070 laptop and 2070 Super (Y6, Y7: experts in RAM, line d's kernels), the AMD tester
(Y8, HIP build, VMM on ROCm).
