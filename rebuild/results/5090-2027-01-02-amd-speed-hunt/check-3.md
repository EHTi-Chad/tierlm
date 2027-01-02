# Check 3: experts, prompts, guessing (independent; no find-*.md was read)

Labels: **measured** (by whom/where), **worked out**, **guess**. "RX" = RX 9070 XT. Nothing here was measured on an RX. mF.txt was read up to Inkling 2 (off, on); mD.txt was still empty when I stopped, so C2's split and D2 have no new measurement.

## C2/D4/E2 Cost of moving an expert; maps no kernel reads: **partly**. Cost and "no reader" true; cause likely, not shown; gain overstated
- Refit, my own (23 replies of igpu/*/amd-1.log, "moved into VRAM"): ms = **0.55 x experts + 0.104 x MB** (MB both ways), R2 0.99. With every reply weighted alike: 0.75 + 0.101 (short replies cost more). Claim's 0.57 + 0.105 stands.
- NVIDIA beside it (past results, RTX 5080, about 3.7 MB a move): 3,310 moves in 758 ms, 3,329 in 752 = **0.23 ms a move, everything in it**. So AMD's fixed part is at least 0.3 ms too much. The 0.104 a MB is the PC's RAM copied to itself: not a figure for an RX's link.
- "Mostly the map writes": live.cpp:254-297 queues 6 writes of 4 bytes a move from `map_stage_` (a std::vector, ordinary memory) through tmem::write_async -> backend_gpu.cu `copy` -> plain cudaMemcpyAsync. The page-locked ring (TIERLM_AMD_STAGE) is only in q4x_engine.cu:150-186, **so tmem's copies never get that cure**. 6 x 0.03 to 0.09 ms = 0.2 to 0.55 (worked out). The rest may be the 6 part copies (read_async goes to ordinary RAM on this PC too) and the staging memcpy. mD's 4-byte line decides.
- Readers of `map_hot_g`, `hot_bias_g`, `hot_mask_g`, all of engine/, src/, tools/: made in placement.cpp:377-380 and load.cpp:2395-2412, filled load.cpp:3001-3003, handed on load.cpp:3225-3248, written live.cpp:263-297 and model_lend.cpp:46-48, and **one null test, state.cpp:458** (has_split_experts). The engine reads `map_hot/map_cold/hot_mask` (RAM copies: model_engine.cpp:608-615 and five like it) and its own `slot_of` (router.cuh:110, mailbox). No kernel, no tool, no save/restore. README.md:156 only names them.
- If the writes go: nothing breaks. If the tensors go: has_split_experts turns false, and with it self-guessing. Drop writes, keep tensors. No ordering is lost: engine_ramx_sync waits on the queue itself (model_engine.cpp:2791).
- **Size.** Moves are held to 8% of a step (live.cpp:83), so cheaper moves mean MORE moves, not a shorter check. At 27 ms: 2.2 ms buys about 2.7 moves now (0.8 ms each on an RX, guess) and about 7 after. What more moves are worth: live.cpp:64-68's own measurement (RTX 3070 laptop) found 4 MB a step **as fast as** 8 MB. Mine: **0 to 0.7 ms a check** (low confidence); more at the goal, where 8% of 11 ms buys one move. Risk to text: none.
- Cheapest proof: switch the 6 writes off, built-in Radeon, q4-xl, 250 tokens, twice each: ms a move from the log line (expect 0.92 -> 0.5 or less).

## C3 Lending writes the maps whole: **true in kind, size plausible**
- model_lend.cpp:43-48: 3 waited writes of 1 KB a touched layer (tmem::write = copy + sync). Worked out for 1.49 GB of reader memory, 1.9 MB experts, 48 a step: lend_trim 40 layers x 3 = 120, then about 17 steps x about 30 layers x 3 = 1,530; 1,650 x 30 to 50 us = **50 to 80 ms**, spread over the first 17 or so checks (3 to 5 ms each). Only after prompts that took the reader's memory. Same cure as C2, no risk. Add C5's share: 17 x 30 waits = 15 to 25 ms more.

## C5 set_slot_of waits once per changed layer: **true, small**
- q4x_engine.cu:5362-5374 ends in r_sync; called per layer from model_engine.cpp:2801. 2 to 3 changed layers a check x 30 to 50 us = **0.06 to 0.15 ms**; about 1 ms a check while lending refills. One wait after the loop is safe: the sources (`r.slot_of`, sc_slot, exp_host, ram_host) outlive it.

## C6 1.1 GB free costs 0.3 ms: **can't be told; don't act on it**
- Measured against it (5080-2027-01-01-amd-rocm-read): 512 MB 24.39 23.27 / 17.50 17.20; 1.1 GB 24.48 24.42 / 16.15 17.56 ms: no difference beyond noise. Worked out: 0.6 GB = about 350 experts = about 1 point of hits = about 10 picks a check = 0.1 to 0.3 ms. The margin guards against the likeliest cause of 69 ms.

## D1 138 to 177 tok/s is the 16-at-a-time reader or ordinary RAM: **likely; the first is far the better fit**
- Measured, 5080, same model family: **16 at a time reads 381 tokens at 145-146 (f16), 162-164 (q4_0); 1,349 at 173-214** (5080-2026-12-27-iq3-prompts; that card was held to 7,150 MB, UD-IQ3_XXS, so more in RAM than an RX has). The RX's 138, 166, 177 sit exactly there. Ordinary RAM copied 0.9.15's way: 335 (5080-2026-12-30-amd-attention), twice too fast.
- test5 already had locking by parts and staged buffers and still read 166 (test5 README): against the RAM explanation.
- Should-be time: 7.3 GB copied for 512 tokens (measured, NVFP4, 5080) = 0.17 s at 42 GB/s, 0.36 s at 20, plus 0.07 to 0.2 s of card work = **0.3 to 0.6 s** against 2.9 to 3.7. Saving 2.3 to 3 s a short prompt: **the largest item in my section**. Memory past the edge remains a rival cause.
- Proof: the RX's log, free: "a prompt is read 16 tokens at a time" / "isn't read at once" (model_lend.cpp:176, model_engine.cpp:531).

## D2 Rare experts copied whole; PREFILL_CPU saves 100-190 of 380 ms: **first half true; saving overstated**
- q4x_prefill_ram.inc:19 default 0, "never run yet"; nc_pf_plan (nc_prefill.inc:671-682) takes any expert with one pick. 256 tokens already copy 57% of what is in RAM (5080 ram-experts README).
- Both ways read the same bytes from RAM. With page-locked RAM: 7.3 GB at 42 GB/s = 174 ms; RAM's own limit 60 to 65 GB/s = 112 to 121 ms: **at most about 55 ms**, less with 6 threads. Only where experts are NOT page-locked (20 GB/s, 363 ms) is 100+ thinkable. That README judged it "not a first step".
- Traps: BUS is assumed 14 GB/s, so a PCIe 5 card hands the processor too much; it turns PREFILL_AHEAD off (q4x_prefill_ahead.inc:80). Text changes by rounding: needs the 50-length check.

## D6 Releases give AMD none of the faster prompt paths: **true for the four switches** (+12%, +73% are right, on a 5080)
- env_on is false under TLM_HIP, TC/STREAM/STREAM_CUT/ATT_ST need asking (q4x_engine.cu:733-744, 3111, 4716-4746). 764 -> 855-859 = +12%; 1,991 -> 3,444-3,452 = +73%. Not "none": locking by parts and staging are on by default (nc_prefill.inc:255-261). Turning them on waits for an RX's text check. 0 ms for test 6 choice 1, which sets them.

## D7 Half-empty tiles multiplied in full: **true in code, near worthless with spill**
- gemm.cuh: inputs are zeroed past `nt` and only stores test `cc < nt`; the product runs all BN columns. 512 tokens: 4,096 picks over about 180 experts = 23 a 32-wide tile on average, skewed, so under half full. But the card's arithmetic (37 ms at 1,024 tokens, 5080) hides under the copy. **0 to 10 ms with spill, 5 to 20 all in VRAM** (guess).

## D8 Gemma 4, gpt-oss, V4 read 16 at a time: **true**, with one exception
- g4_recipe.inc:263, q4x_engine.cu:3702, d4_prefill.inc:5-9. Dense Gemma 3 and plain Gemma do use the reader. V4 at once: 1,394 tokens 93 -> 20 s, 2,415 134 -> 35 s, replies 2 to 15% slower (5090-2026-12-26-deepseek4-prompts). All cards, not AMD's fault. On the built-in Radeon it does not show (7 to 10 tok/s against 12 for Gemma 3): no proof there.

## D9 Quick check cold, Keyhole's warm: **half true**
- Ours is cold: server.cpp:5427 reads 512 before its warm-up, after model->reset(). I found no warm-up read in Keyhole's app/bench.mjs, and its 1,761 is from 300 at a time: not shown. Cold or not explains at most a part: our 5080 reads cold at 800+.

## F1 card_reads false on AMD: **true in code; the saving is not shown, and the chain can cost more**
- q4x_engine.cu:6040-6045; mtp_words -> "MTP guesses go one at a time" (9 of the igpu logs). A global opening would also change kv_host and cache_ok (4672, model_engine.cpp:221): word table only is right.
- mF (the table on the card instead, so the chain runs): SenseNova guessing + catching up 60 ms a check one by one, **81 chained**; per guess checked 63 against 100. Qwen3.8-27B 366 against 265 ms, but 3.3 against 2.4 guesses a check: 111 against 108 each. The chain always makes the full count, one by one can stop. tok/s 1.1/1.5 against 1.4/1.4, 0.8 against 0.9: noise. A fair test of the claim? No: kernels there take 100 ms, waits 0.1.
- On a fast card: 5080 gained 1.6 to 1.9 ms a check (8 to 9%) on Qwen3.8-9B. RX: **1 to 2.5 ms a check, MTP models only; 0 for Qwen4 with DFlash** (but see "missed" 2).

## F2 Self-guessing runs the whole model: **true, and wider than claimed**
- gpt-oss calls k_router without hot (gpo_recipe.inc:66-73); V4 is excluded (`!m.d4`, q4x_engine.cu:1442). The HOT build exists only in k_router_x, and router2_on() is false on AMD, so plain k_router runs (1453 against 1475): **every family on that recipe on AMD, GLM-4.7 and Qwen3-Next too, not only Qwen3.6**. Gemma 4 and NemoChonk never had it on any card. Inkling 2 has it.
- Kept guesses prove it: Qwen3.6 125 of 127, V4 143 of 144, gpt-oss-120b 200 of 200.
- mF, measured: **Qwen3.6 off 3.8 and 3.9 tok/s, on 3.0 (96 of 96 kept): guessing off is 28% faster.** **Inkling 2 off 2.4, on 1.4 (90 of 124 kept)**: even where the guess IS cut down it loses. Worked out from the igpu logs (a guess = a plain word): gpt-oss-120b about 1.4x, V4 about 1.3x faster without.
- NVIDIA agrees: with the fix no guessing still won in all three models (5080-2026-12-27-zip-and-guesses). Who is hit: only those who switch it on; the page leaves it off. Turn it off rather than mend it. `TIERLM_Q4X_ROUTER2=1` mends AMD's. Risk: none.

## F3 Copied text capped at 4, rarely used beside DFlash: **true, value unknown**
- server.cpp lookup_len: split MoE -> 4, others 6 or 8. speculate.cpp:526-528: used only if longer than the drafter's guesses and starting with all of them, so at 4 only when 3 or fewer were drafted. igpu Qwen4: 0 to 30 looked-up guesses a reply. Only replies that copy text gain. Same on NVIDIA.

## F4 MTP may keep more than DFlash 2; never compared: **first half supported, "never" false**
- Keyhole docs/negative-results.md:987-996, same file, one run each: its head 4.15 words a pass on code against DFlash 2's 3.21, prose 2.13 against 1.65.
- Ours once: "MTP block, not DFlash" **113.6** tok/s against 205.6 and 159.9 as usual (5080-2026-12-26-settings; single short runs, "not how fast it is"). So our MTP path is slow, whatever it keeps. Keyhole's three head steps cost 1.42 ms. Worth up to +25% words a check IF our steps cost about that; not before the big items. Proof: 5080, TIERLM_SPEC_TRACE, both, greedy, 800 tokens: words a check.

## Missed by the claims
1. **C1 and D1 may be one fault, and test 6 may make it worse.** prompt_mem_step asks `room()` again after lend_trim (model_lend.cpp:155-165). If ROCm keeps the unmapped pieces, Windows' figure doesn't drop, `r < need` holds, each smaller size trims more lent experts, and the prompt ends up 16 at a time with the experts gone as well. TIERLM_FREE_WINDOWS (test 6) is what makes room() go by that figure. A hint: igpu q4-xl, 02:02:16, "read 2048 tokens at once, not 4096 (the card has no room for more now)" with 2.5 GB free at load. Guess until memvmm's "mapped / unmapped" lines are in. Cure: try the commit, or count what was just unmapped.
2. **A2 depends on F1.** DFL_BESIDE takes its rows through mtp_words (model_engine.cpp:1784); with the word table in RAM on AMD that is null and bs_ready refuses (q4x_engine.cu:2615). A2 gains nothing there until card_reads is opened.
