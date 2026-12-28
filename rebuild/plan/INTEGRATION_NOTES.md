# Integration notes (integrator's to-do when merging wave 2)

## Line f (w2-f, c908699): sampler moved to src/sampler.*
- Add src/sampler.cpp to tierlm_core (see rebuild/sampler-tests/CMAKE_CHANGES.md) or tierlm-server won't link.
- Follow-ups: src/speculate.cpp still has its own accept code (switch to accept_by_match / accept_by_ratio); tools/logits.cpp keeps a test-only sampler.
- Contract mismatches for line a to fix in contracts: top_k 0 means 1024 today (not "off"); 64 candidates too few; the RNG runs on across tokens, so a per-call seed can't reproduce it; add the accept step.
- The random draw is library-defined: the same seed gives different tokens on MSVC vs libstdc++ (pre-existing).

## Line c (w2-c, 0971977): 11 new weight types, gpu.h wrappers, window GEMV
- Replace the referee's fixture generator with engine/kernels/tests/gen_fixtures.py (adds Q1_0/Q2_0, fixes non-finite IQ1_M scales).
- First GPU job on the 5090: engine/kernels/tests/kernels_gpu.cu (`make gpu-test`) to check MMA lane layouts at run time.
- Open: K-quant scale unpack per half, 48-byte activation block, GPU virtual memory and graph-node updates in gpu.h; small register spills (4-16 B) in a few GEMV kernels.
- gpu.h refuses wave64 HIP builds; RDNA3/4 must build wave32 (the HIP default on gfx11/gfx12).
- Compile checks were done with clang-18 + CUDA 12.8 ptxas and with nvcc 13.0; a real nvcc 12.8 build still has to happen on Chad's PC.

## Line d (w2-d, 8c2c0da..899d370): CPU kernels in engine/cpu/
- Parity passes at all five dispatch levels (246 checks). Speed numbers from this box are not trustworthy (overloaded, ~1 core): re-benchmark on Chad's PCs (9950X3D, 9800X3D, 5900HX laptop, i9-9900K).
- Open: grouped multi-token layout or CPU repack for 4-token passes; slow scalar Q6_K/IQ4_XS/NVFP4; no SSE4/AVX1 level; multi-token attention slow; the 11 new formats from line c to add; q4_0/q5_0 context memory; MLA attention.
- Thread pinning to move into src/platform/.
- Contracts (line a): ExpertPart::scale is device-side; the CPU worker needs a host copy.

## Line e (w2-e, b886c59): ggml-free GGUF reader in engine/core/, tools/gguf_diff.cpp
- 76 files / 86 comparisons vs gguf-py: 0 differences; 85/85 identical vs ggml's reader; corruption sweep clean under ASan+UBSan.
- Move engine/core/os_map.* into src/platform/; its Windows half has never been compiled.
- Apply line a's rename of GgufModel when merging.
- Stricter than ggml: refuses tensors running past end of file and inconsistent split sets (could reject a broken file ggml accepted; surface a clear message in the app).
- Caps: 16M items per array, 1M keys, 4M tensors; u64 above INT64_MAX refused.
- tiny_dflash.py writes no GGUF; tiny_deepseek4_hf.py fails in transformers (check).

## Line b (w2-b, 82c9474..c4e9b1f): referee fixes, tools/logits.cpp switches
- Fixed a wave-1 bug: the gate called tierlm-logits without the model argument (would have failed on the first PC run).
- logits.cpp only syntax-checked; build it in the merged tree (CPU build with the fork copy) before any PC run.
- Check L needs producers to write whole vectors (TIERLM_TRACE_DIR / TIERLM_TRACE_POS) and a final trace; check G needs graph-hash lines: give both to line a / compartment 4 (see rebuild/referee/TRACE_FORMAT.md).
- On the first PC run, set check L tolerances to at least 3x the baseline's worst.
- Q2_0 type id 42 is the fork's number (gguf-py lacks it): confirm against a published file before the engine accepts it.
- gate.bat does not catch a SUBST drive or junction pointing at C:\tierlm (acceptable; documented).

## Found on Chad's PC (first MSVC build, Dec 19)
- MSVC has a global ::type_info, so `using namespace tlm;` + `type_info(t)` is ambiguous (C2872). Parity files now call tlm::type_info. After waves 3l/3m merge: rename tlm::type_info to tlm::qtype_info everywhere (engine/quant.h, engine/cpu, engine/kernels, engine/include/tlm/tensor.h) so engine code builds on MSVC.
- The main CUDA 12.9 build of the split tree (src/model/*) succeeded on Windows.

## Line l (w3-l, ..65ec15a): CPU worker + 11 new types in engine/cpu
- Parity 326/326 at all five levels; fake-GPU worker test passes (ASan+UBSan).
- Rule 6 unproven for the new IQ types vs ggml-cpu: measure on Chad's PCs.
- 4-token passes only ~1.4x one token: grouped/repack layout needs a numerics decision (32-number input scale blocks integer accumulation across units).
- Contract gaps for compartment 1: HostCache lacks ring size/kind (AttnJob carries them); who clears `failed` (begin() does for now); CpuLayers::run needs a family-owned Barrier; rings must be >= window + max_tok - 1 rows.

## Line m (w3-m, b9cf340..85952fb): Qwen4 window kernels in engine/kernels
- 129/129 host-emulated parity; widths 1-16 bit-identical; compile-checked sm_75/86/89/120 and gfx1100-1102/1200/1201.
- Spills 4-20 B in ~30 kernels; worst experts gate/up Q6_K/Q3_K on sm_120 (44 B): measure on the 5090 before deciding on __launch_bounds__.
- Not done: PLE, head partials, drafter kernels, T-tier attention, one-launch commit for all layers, router folded into the mixer.
- Call order for line h: engine/kernels/README.md, "Qwen4 step".

## Line k (w3-k, 76ff468..89983dd): GPU sampler + on-device accept; speculate.cpp uses sampler.*
- 241,963 host-emulated checks match src/sampler.* bit for bit (tokens, distributions, generator state); vocab 248,320 covered.
- R10 done: speculate.cpp accept via accept_by_match/accept_by_ratio; 1,369 tiny-test calls + 108 server chats identical.
- Windows: MSVC's expf and std::uniform_real differ from glibc/libstdc++: the GPU sampler matches Linux hosts; on Windows either refuse the GPU sampler or use the engine's own expf/draw on the host too (decide before the GPU sampler is on by default).
- tlm::Sampler class adapter not written (needs the backend stream type). NaN-logit rows may order differently on the GPU. HIP builds must keep float32 denormals.

## Held back from the PC bundle (merge after the NVFP4 baseline run)
- w3-j (loader split S2/S3/S9, byte-identical on Linux): its Windows src/platform halves have never been compiled.
- w3-h (Qwen4 port to engine/families/qwen4exp): width 1 verified; windows of 2+ tokens regressed after switching to line m's kernels (suspects: T vs P tier arithmetic, commits inside window graphs, k_exp_down(_t) y store for columns > 0). Needs line m's follow-ups: a shared-expert slot of a different weight type, the PLE block, a one-launch GDN commit, and an answer on whether T and P tiers are bit-identical.

## Overnight referee run, 5090, Dec 19-20 (bundle f437ed4, CUDA 12.9), results 2026-12-19_234613
| Yardstick | Prompt tok/s | Reply tok/s | Notes |
|---|---|---|---|
| Y1 NVFP4, guessing (MTP + lookup), 256K f16 | 10,315 (86% of 12,000) | 255.7 (44% of 580) | 2.43 tokens/check, 9.76 ms/check; sampled 240.9 |
| Y2 NVFP4, guessing off | 10,315 | 318.0 (102% of Basalt's published 313) | 3.14 ms/word; tierlm-run 256K plain 301.1 |
| Y3 UD-Q4_K_XL, guessing | 10,499 | 199.9 | 2.50 tokens/check, 12.2 ms/check; plain 194.7 (engine not used: experts not all on the card) |
| Y4 Q4_K_XL at 16 GB, guessing | 17,768 (noisy) | 94.1 | 2.39 tokens/check, 23.6 ms/check; plain 89.7 |
- The token engine's plain step on NVFP4 already matches Basalt's published plain decode. The whole Y1 gap is guessing: a check costs 9.76 ms for 2.43 tokens = 4.0 ms/token, slower than plain (3.14), so guessing currently LOSES speed. Fix order: (1) checks of 2-16 tokens inside the engine (line h's windows, fix the regression), (2) DFlash 2 drafter on the engine with a draft vocabulary, (3) grouped experts per check (overlap: neighbours share ~3 of 8 experts). Budget: at 3.14 ms plain, Y1 > 500 needs ~0.77 acceptance per guess on 7-token DFlash blocks with checks costing <= ~6 ms (Agent C's model).
- Y3/Y4 on Q4_K_XL run ggml's graph (engine refuses when experts aren't all on the card): the engine needs the RAM-expert path (line l's worker) to help those.
- Parity on the real 5090: CPU 29/29, GPU 29/29, kernels_gpu (MMA lane layouts, window GEMV) PASS.
- Check L: final-logit KL 2.3e-7, but summary first-values differ (layout) with rms up to 0.15%: layout floor raised to 1% rms.
- Families on the GPU (first time they've run on a GPU): deepseek4 and nemotron pass; most others FAIL. Seen so far: tierlm-logits returned no logits in some modes (tests crash on a 0-length array), qwen3next "normal" 0.75 relative diff (whole prompt and save/restore paths), tiny qwen4exp crashes in ggml-cuda gated_delta_net.cu:238 ("width not a multiple of 256" path). Need triage: are these pre-existing GPU bugs in today's ggml path with tiny shapes, or harness issues? Compare against the 0.9.12 release on the same tests.

## w5-gpufix (5e84c3b): family-test GPU bugs
- docs/ggml-patches/0001-gdn-supports-op.patch: CUDA GATED_DELTA_NET only for head sizes 16/32/64/128 (else CPU, no abort). Needs Chad's OK to go into the EHTi-Chad/ggml fork (and a new pin); not compiled with nvcc yet.
- Tiny flashnext/nemochonk widened to head size 16 so the CUDA kernel gets tested.
- Real finding: tierlm's single-conversation and --parallel paths break an exact tie in the QSA indexer differently. Low impact, but should be one rule.
- qwen35 GPU "normal"-mode bug not pinned: next PC run with `families.py --only tiny_qwen35 --env TIERLM_FAM_DIAG=1 TIERLM_TIMING=1` (gdn_diag.py); empty CPU-device outputs: exit_probe.py.

## w5-ramx (c0fa0ab): experts in RAM, GPU side (engine/kernels/mailbox.cuh, engine/core/expert_home.*)
- mailbox_emu 43/43 in host emulation with the real CPU worker; split == all-on-card bit for bit on exact weights; 2.8e-7 relative on random weights; deterministic across widths.
- Wiring into the Qwen4 family: engine/kernels/MAILBOX_INTEGRATION.md (one commit, for the family's owner, after DFlash 2).
- engine/cpu changed: per-pick answers + rows_same; AVX-512 multi-token groups lose the 512-bit gain for width-independence: measure on the 9950X3D.
- experts.cuh: 2-line change would avoid one extra shared-expert read for RAM picks.
- Contracts: ExpertPart::scale is in slot order (core.h says by expert id); HIP needs coherent mapped memory for the mailbox.

## w5-rocm (86c071a): AMD build of the new engine
- GGML_HIP=ON + TIERLM_Q4X_ENGINE builds tlm_qwen4exp as HIP for gfx1100/1101/1102/1200/1201 (wave32, denormals kept, no fast-math). CPU builds unchanged.
- All 199 kernels compile for all five targets with Ubuntu's hipcc 5.7 + clang-18 (latest ROCm unreachable here); VGPR max 152; int8 WMMA per arch; no RDNA4-only features used.
- Bug fixed in engine/gpu.h: the wave-size #error fired on HIP host passes; now device passes only.
- gate.sh: Q4X=ON for AMD with fallback; Y8 baseline + TIERLM_ENGINE=2. scripts/build-rocm-engine.bat, docs/BUILD.md AMD section, engine/kernels/AMD_STATUS.md.
- For the qwen4exp owner: on HIP the CU count is never read (sms stays 8): fix before measuring AMD speed. Release zips don't include the new engine yet.

## Run 2026-12-20_064707 (bundle 122a04b), partial findings
- All candidates' greedy outputs identical to the reference; but every candidate inherited the baseline's check L finding (summary layout) and was refused speed: fixed (findings shared with the baseline no longer block candidates).
- MTP candidates declared identical placement but MTP places its block: expectation removed.
- Baseline repeat: plain 318.8 tok/s, Y1 255.2 (2.32 tokens/check, 9.55 ms/check), prompt 10,759.
- Open: check L notes for the q4x candidates said "token engine", not "ggml-free qwen4exp step": confirm TIERLM_ENGINE=2 actually reaches the new step on the PC (log line in the next run's speed logs).

## w5-prefill (6b30da5..f317bc3): prompt-reading kernels (engine/kernels/gemm.cuh, prefill_moe/attn/gdn.cuh)
- 41/41 host-emulated checks (products within 2.5e-7 of double; attention/DeltaNet match 16-token decode within 3.4e-7); compile-checked sm_75/86/89/120, gfx1100-1201.
- 8-bit activations on every tier (FP4xFP4 off: Basalt's own KLD numbers are worse with it).
- Model: Y1 prompt ~70-85 ms on the 5090 (21K-26K tok/s) vs 150 ms at Basalt's 12K. To be measured once wired into the Qwen4 family's prefill (not yet).
- Open: QSA sparse attention for prompts > 2,048 cells; tensor-core attention needs an f16 tile in gpu.h; fuse SwiGLU + down (~4.5 ms); BN 128 spills up to 124 B on sm_120.

## w6-web (7cd3d09): phase 9 first pass, web/index.html
- Main-thread CPU while streaming roughly halved (500 tok/s: 130 -> 69 ms per second; p95 per frame 46 -> 20 ms). Expert map 9.7 -> 2.3 ms per draw and now at screen rate (was ~13 fps: the visible notchiness). Code blocks appended in pieces; meters once per frame; speed-graph dots cached; no forced layouts. Look and features unchanged; Secret Fit untouched.
- Next: one event per write in tools/server.cpp (JSON token events are now the main cost), eased scroll, eased speed number. True frame rates still to measure on Chad's PC (rebuild/web/SMOOTHNESS.md has the side-by-side check).

## w6-qwen35 (157b0b1): qwen35 / qwen35moe / qwen3next family on the engine (engine/families/qwen35/, files only)
- Windows 1-16 bit-identical to one at a time (47/47 per model), family == standalone (58/58), logits within 2.6e-7 of the reference with state forced; end-to-end emulator build within 2e-6, guessing on == off.
- Not wired: q35_hook.patch (applies cleanly) and CMAKE_CHANGES.md; integrate after the Qwen4 step has run on a GPU.
- KERNELS_NEEDED.md: 11 library gaps (shared embedding/step-args kernels, dense SwiGLU epilogue, mixed-type shared expert, qwen3next ssm_ba launches, M-RoPE for images).
- The engine must refuse CPU-repacked ggml weights (gave NaN in emulation); the hook now does. MTP draft step still on ggml.

## 2026-12-20 afternoon merges
- w6-loader, w7-gemma4, w7-gptoss (e30878e), w7-app (6eadb13), w7-kgaps merged into rebuild.
- Family Makefiles (gemma4, qwen35, gptoss) now build src/platform/file_map_posix.cpp and add -I src. Their emulator tests compile and got into the MoE stage before a 400 s timeout on a loaded box (load ~10); rerun when quiet.
- rebuild/web/engine_setting.patch applied to src/ (c0c8320). CPU server rebuild timed out under load; not yet confirmed. CUDA half untested.
- w7-kgaps: 14 T-tier kernels re-allocated on sm_120; NVFP4 window product went 0 -> 8 B spill. Measure Y1 before and after on the 5090; revert __launch_bounds__ there if it costs speed.
- Preview stays on the code that ran this morning (bundle 2cd824f), not these merges.

## w3-h merged (experts in RAM, prompt read at once, MTP catch-up fold)
- New candidates: q4x-ramx, q4x-ramx-off, q4x-prefill. None run on a GPU yet; CMake tlm_q4x_cpu never configured.
- Agent noticed ggml's path is far off the numpy reference (0.79) on --q8x tiny experts without .scale tensors. Look into it on the legacy path.
