# Finder D: reading prompts on AMD (Jan 2, 2027)
Nothing was run. Ours = C:/dev/tierlm-rebuild (q4x = engine/families/qwen4exp), KH = C:/dev/keyhole-read, CLR = C:/dev/rocm-read/projects/clr (newer than our SDK 10.0.0, so lines and behaviour may differ).
"5080-emu" = measured by earlier sessions on an RTX 5080 making AMD's choices. "RX" = the RX 9070 XT user's PC. "iGPU" = tonight's gfx1036 logs.

**In one line:** our counts give a 512-token prompt about 0.35 to 0.65 s on the RX. It took 3.1 s, so about 2.5 s is not explained by the work itself. First question for the log: was it read at once, or 16 tokens at a time?

## Which reader runs (Qwen4, experts split between VRAM and RAM)
| | Plain defaults on AMD | Test 6, choices 1 to 4 |
|---|---|---|
| 1 to 16 tokens; 17 to 64 when the reader's memory is lent out | reply step, 16 tokens a window (`src/model_engine.cpp:1876`, `engine.inc:36`) | the same |
| 65 and more | whole-piece reader, plain products `k_gemm` by dot products (q4x_engine.cu:3105-3117), attention `k_pf_attn` | `k_gemm` on the matrix units (experts), `k_gemm_st` (dense, from 192 tokens unless Q8_0), pieces of K, `k_attn_st` |
| past QSA's budget | sparse attention 16 tokens at a time | a whole piece (`pf_u_can`, :3774) |
| DeltaNet | plain scan by threads; `GDN2` and `GDN_TC` are NVIDIA only | the same |
| experts in RAM | copied once the picks are known; sent ahead only for NVFP4 and only from 2,048 tokens (q4x_prefill_ahead.inc:22-36) | the same |

If a RAM pool is used and holds under 90%, without lending: 16 at a time (`src/model/load.cpp:2962`; iGPU: oss120, super, v4).

## One 512-token prompt on the RX, worked out (UD-IQ4_XS, about 5,370 experts in RAM at 1.77 MB = 9.5 GB)
| Piece | Time | Basis |
|---|---|---|
| Experts over the link, if nearly all are picked | 190 ms at 50 GB/s, 380 at 25 | 5080-emu: 376 tokens moved 10.5 GB, "experts" 201 of 271 ms; the same stage is 215 ms at 1,344 tokens, 281 at 4,096: nearly flat |
| Mixers, DeltaNet, attention, router, shared expert | about 70 to 100 ms on the 5080; RX unknown | 5080-2026-12-30-amd-pieces/raw/stages.txt line 11 |
| Lent experts given back first, 1.0 GB in 2 MB pieces | not known (D5) | |
| Experts moved after the prompt | up to 250 ms, only if VRAM served under 62% of the picks (`src/model/live.cpp`, burst) | inside the timed span |
The quick check's text is one 60-token passage repeated (`tools/server.cpp:4465, 4729`), so it picks fewer experts than real text: the link's row is a ceiling for it.

## Findings, most time first

**D1. The RX's 138 to 177 tok/s looks like the 16-at-a-time reader, or ordinary-RAM copies; not like the whole-piece reader.** HIGH VALUE, NOT PROVEN.
- Where: falls back silently but for one log line: no room for the reader's memory (`src/model_lend.cpp:127-175`), none at load (`load.cpp:2299`), or a RAM pool (`load.cpp:2963`).
- Evidence: 5080, Qwen4 UD-Q4_K_M, 16 at a time: 189 tokens at 231 tok/s, 1,138 at 451, with a RAM pool and DFlash (5080-2026-12-24-no-ggml, last section). Whole-piece, 5080-emu: 381 tokens at 764 to 876; with 0.9.15's ordinary-RAM copies 335.
  RX: 177 at 128K f16 and 166 at 256K q8_0: nearly equal, while a check went from 27 to 69 ms. Worked out: 512 / 16 = 32 windows; 3.08 s / 32 = 96 ms a window.
- Size: if so, 3.1 s becomes about 0.35 to 0.65 s (800 to 1,450 tok/s), by the table above.
- Against it: 16 at a time is not always slow (889 tok/s at 9,330 tokens, same README, other set-up). A card filled past Windows' budget also gives 60 to 220 tok/s (note in load.cpp, `room_others`), and the blind free figure should make the room check pass, not fail. Both can be true.
- Change: none yet. Put the reader used and its piece size on the `chat: ... read at` line and the benchmark's line. Risk: none.
- Proof: RX log: `a prompt is read 16 tokens at a time`, `prompts are read 16 tokens`, `long prompts are read N tokens at once`; then `TIERLM_Q4X_PREFILL_PROF=1` and `TIERLM_LEND_LOG=1`.

**D2. Every expert in RAM that a single token picked is copied whole to the card; Keyhole lets the processor do those.** All cards, all split models, prompts of 65 to about 2,000 tokens; defaults and test 6.
- Ours: q4x_prefill_ram.inc `pf_experts_ram`. The sharing is written but off and "never run yet": `TIERLM_Q4X_PREFILL_CPU=n` (:12-20). KH docs/architecture.md, "A prompt": up to 511 positions the card does VRAM's experts only;
  from 512 it copies only those that 32 or more positions picked, balanced against the processor.
- Size (worked out, guessed rates): 512 tokens x 8 picks / 256 experts = 16 tokens an average expert, fewer for RAM's. Copy 1.77 MB at 25 GB/s = 71 us. If both sides work at once and end together, roughly half the copy time: 100 to 190 ms of 380. At 100 tokens more.
- Risk: the processor rounds differently from the card (as in replies now). With D2 on, sending ahead is off (ahead.inc:80).
- Proof: needs no Radeon: `TIERLM_Q4X_PREFILL_CPU=8, 16, 32` with `TIERLM_Q4X_PREFILL_BUS` set, 100/381/1,349 tokens, text and KL as in `cut-kl.sh`. The iGPU shows only that it runs right (RAM is its VRAM). Speed: RX.

**D3. Test 6's own cure may slow the experts' copies in prompts.** RX and every AMD card with page-locked RAM, on by default in the AMD build since `TIERLM_AMD_COPY_KB` (engine/core/backend_gpu.cu:43-62).
- Why: copies under 1 MB now go in the compute list, larger ones to the second engine (CLR palresource.cpp:1603-1626). One part of an IQ4_XS expert is 0.59 MB, two neighbours 1.18 MB, so a prompt's copies keep changing engine.
  At each change `wait(gpu, true)` stops the runtime's thread until the last copy to that memory ends (palresource.cpp:1629-1630, 1755-1763): all experts go to one allocation.
- Size (worked out, model guessed): 60% of a layer's 112 RAM experts picked, runs of random length: about 13 changes a part, 39 a layer, 1,560 a prompt. At 0.05 to 0.11 ms (the iGPU probe's row D: 8 copies cost 0.9 ms more) = **80 to 170 ms a piece**. If nearly all are picked: far fewer changes.
- Also unknown: whether the compute list's copy reaches the link's speed for 0.6 MB. Could go either way.
- Does not explain test 5's 166: test 5 had the driver's 1 KB limit.
- Change: limit at 256 KB (replies' copies are "a few KB to some hundreds", same comment), or send a layer's parts in one size class. Try `TIERLM_AMD_COPY_KB=256` and `0`. Risk to text: none.
- Proof: a probe on the iGPU: 100 pinned copies of 0.59 MB, 1.18 MB, and the two mixed, at limits 1, 256, 1024. Shows the stops; the speeds need an RX.

**D4. Moving an expert into VRAM has a fixed cost of about 0.6 ms on AMD, whatever its size.** All AMD, split models; after prompts and in every reply (finder C's ground too). MEASURED on iGPU, cause read only.
- Measured: 23 "moved into VRAM" lines tonight fit 0.55 to 0.66 ms an expert plus 0.10 ms a MB (least squares, two weightings): nvfp4 0.89 ms for 3.4 MB, q8-xl 1.29 for 6.4, inkling2 1.44 for 10.2. Our note for an RTX 5090: a burst moves about 750 experts in 250 ms, 0.33 ms each (live.cpp).
- Likely cause: each move writes 4 to 6 numbers of 4 bytes from a plain `std::vector` (live.cpp, `map_stage_`) through `tmem::write_async` (src/tmem.cpp:336), which skips `r_copy_staged` (q4x_engine.cu:150). On AMD such a copy waits for the card
  (CLR hip_memory.cpp:776; probe row E: 0.34 ms with work queued, about 0.03 idle). On the iGPU the experts going back to ordinary RAM wait too; on the RX that RAM is probably page-locked, so its fixed cost may be smaller.
- Size: moves get 8% of a check's time. At 27 ms that is 2.2 ms: about 2 experts a check instead of about 6. May be part of why VRAM serves 90% here and 94 to 95% in Keyhole. Not sized in tok/s. After a prompt: about 270 experts in the 250 ms instead of about 750.
- Change: keep `map_stage_` in page-locked memory, or write each layer's map once at the end as `lend_maps` does. Switch: a new one. Risk: low; the maps must arrive before the next step.
- Proof: **on the iGPU**: same chat, before and after, the "moved into VRAM, ms" line.

**D5. Every prompt over 64 tokens takes the memory of a 2,048-token piece, given back 2 MB at a time, each piece waited for.** All AMD with lending (Qwen4, Qwen3.6 split); NVIDIA pays the size too.
- Where: smallest step is `kPfBase` 2,048 (q4x_engine.cu:2910, 3066). iGPU: 1,028 to 1,090 MB, of which 384 MB are copy buffers (nc_prefill.inc:54). A 512-token piece needed 0.65 GB in an older build (5090-2026-12-23-prefill-ram).
  `lend_trim` unmaps piece by piece (model_lend.cpp:77-96, backend_gpu.cu:292-305). In CLR each unmap syncs all streams, waits for both engines and for the page change (hip_vm.cpp:561-660, paldevice.cpp:2668-2725).
- Size: about 500 unmaps before the prompt (worked out); the time of one is **not known**: 0.1 ms would be 50 ms, 1 ms half a second. After it, 48 experts a step are lent again (`TIERLM_LEND_STEP`), about 42 maps a check for a dozen checks: the reply's first checks pay as well.
- Change: steps of 512 and 1,024; unmap neighbours in one call (hipMemUnmap takes a range of several maps); map lent room 16 MB at a time. Risk: low (which copies exist, not the maths), but a wrong map table gives wrong text: poison test.
- Proof: iGPU: a 30-line probe timing 500 unmaps and maps of 2 MB, and the same as one range. Then `TIERLM_LEND_LOG=1` with a 100-token prompt.

**D6. In a release, AMD gets none of the four faster prompt paths.** All RX 7000 and 9000; defaults only.
- `PREFILL_TC`, `STREAM`, `STREAM_CUT`, `ATT_ST` need asking (q4x_engine.cu:3111, 4716, 4738). 5080-emu, all four together against none: 381 tokens 764 to 855-859 (+12%), 2,893 1,882 to about 2,880 (+53%), 11,255 1,991 to about 3,450 (+73%).
- Short prompts gain little. KH found RDNA4's shaders faster in 32-bit floats than its units for most products (docs/architecture.md; negative-results.md: IQ4_XS's experts on an RX 9070 XT's units: "no gain", 778 and 750 tok/s for 774 and 767).
  So the units may not be our fastest way for experts: time `TC=0` with the other three on.
- Change: on by default after one good RX log. The load already checks tiles and attention. Proof: RX only.

**D7. Experts' tiles are half empty in short prompts and multiplied anyway.** All cards without the NVFP4 path; prompts under about 1,000 tokens.
- `k_gemm` with BN=32 multiplies both 16-column halves whatever `nt` is (gemm.cuh, loop over `NJ`; `nt` guards only loads and stores). At 512 tokens an average expert has 16 tokens, at 300 nine.
- Size: up to half the experts' multiplications, 0.5 T of 1.0 T at 512 tokens (worked out). At a guessed 5 to 10 T a second 50 to 100 ms; less if the kernel waits for the weights, which is likely.
- Change: skip a 16-column half that starts at or past `nt`. Same bits. Proof: iGPU can show the plain path's gain; the units' path needs an RX.

**D8. Gemma 4, gpt-oss and DeepSeek V4 (by default) are read 16 tokens at a time.** All cards.
- Measured, iGPU, about 3,000 tokens: Gemma 4 26B 7 tok/s and gpt-oss 20b 9 to 10, against Qwen3.6 35B 34, Moonlight 19 and Gemma 3 12B 12 at once. Different models: a hint of 3 to 5 times, not a measurement of the reader.
  On a 5090 the same change gave Flash-Next 12 to 15 times (176 and 192 to 2,231 and 2,796; 5090-2026-12-28-all-models).
- What it takes. Gemma 4: layers of different shapes, shared keys (`kv_src`), per-layer rows and its experts in the Gemma 3 reader (`g4_pf_refuse`, g4_recipe.inc:261-272): the largest job. gpt-oss: refused outright (q4x_engine.cu:3702), one stream, plain
  attention with a sliding window, which the Gemma 3 path already has: smaller. V4: written, `TIERLM_D4_PREFILL=1`; 1,394 tokens 93 to 20 s on the 5090, replies 2 to 15% slower: Chad's decision is already on the list.

**D9. The quick check times one cold prompt; Keyhole's 1,761 is after a warm-up.** Not a loss, but it makes the gap look larger.
- `measure_prompt(512)` runs once, before the benchmark's own warm-up (tools/server.cpp, /api/bench). On a 5090 held to 15.3 GB the first 500-token read was 764 tok/s, the second 1,320, the third 2,572 (5090-2026-12-23-prefill-ram).
- Change: read twice, show both. Proof: any card.

## Looked at and found fine
- **The matrix-unit test is right for gfx1200 and gfx1201, as far as reading goes.** `k_tile_check` multiplies 16x32 by 16x32 twice and compares all 256 sums (q4x_kernels.cuh:43-65, q4x_engine.cu:876-909). gpu.h's gfx12 layout (lanes 16 to 31 hold the second 8 of K; row = i + 8 x lane/16)
  is the same in the loads, the result map and the f16 version. It fails safe and says so. It says "none" if the device code is built for another name than `__gfx1200__`/`__gfx1201__` (gpu.h:410: a generic gfx12 target has no units), if the layout is wrong,
  or under `TEST_AMD=2`. A wave of 64 stops the load instead. It reads "none" on gfx1036 rightly.
- IQ4_XS experts are taken by the whole-piece reader. Dense products, router and attention are all whole-piece with HC mixers.
- The wait for the picks is once a layer: 40 x about 0.04 ms = under 2 ms.
- Waits between the copy stream and the main one stop the runtime's worker thread on Windows (CLR commandqueue.cpp:303-320), not the card: 2 to 4 a layer, about 10 ms a prompt (worked out at 0.05 ms).
- The staging threads (4 threads, 8 buffers of 16 MB) send 16 MB copies: no engine changes there.

## Not settled
- Which reader the RX used; whether its RAM was page-locked, in parts, or staged; its real RAM-to-card speed through ROCm (the page's "Link test" line would say). One log settles all three.
- The time of one hipMemMap and hipMemUnmap on Windows; the speed of a 0.6 MB copy in the compute list; any kernel's speed on gfx1201.
- What the first launch of each prompt kernel costs in ROCm (part of any first prompt).
- Whether the n-gram rows from the SSD held up a cold prompt on the RX (little for the repeated benchmark text, more for real text).
