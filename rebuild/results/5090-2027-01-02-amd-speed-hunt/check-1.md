# Check 1: KERNELS (B1 to B7, C4). Independent; no find-*.md and no asm/ read. Nothing ran on a card.

**How:** compiled single kernels for gfx1201 with the app's own flags (`-O3 -mno-wavefrontsize64 ...`, build-check-amd-app/build.ninja:431) to `check-asm/*.s`, `an.py` lists loads (L), waits (W), shuffles (P) per loop.
**Everything in ms is worked out, not measured.** Latencies are my assumptions, and the sizes scale with them: VRAM 0.25-0.35 us, L2 0.1-0.15, L0 hit 0.04-0.05, a ds_bpermute round 0.02-0.03. Nobody has measured these on a 9070 XT.

**The file** (keyhole docs/quants.md:45-54, qwen4-35b.md:41-66): UD-IQ4_XS: gate/up IQ4_XS, down Q4_K, attn_qkv_gate Q5_K, mixers' up and output Q6_K, router F32, indexer BF16; the rest stays Q8_0:
mixers' down+inject (81), ssm_beta_alpha and ssm_out (30 each), attention q/k/v/o (10), shared expert (40 layers). Width 2048, 4 streams, rank 256, 256 experts, 8 picks, head size 256, indexer 4 x 128, blocks of 4, top 512 blocks.
(F32 for the router: inferred from the 8-bit file's type counts and quants.md's list of differences; not read from a header of this file.)
**The window:** 3 guesses, up to 7, so 4 to 8 tokens; the column groups run 1, 1, 2, 4 wide, so 5 tokens cost as much as 8 (kcommon.cuh TLM_WGROUPS).

## B1  Q8_0 products on k_wq8_tc: TRUE. 1.5 to 3.4 ms a check (best guess 2.2). Confidence: cause high, size medium
- Runs by default AND in choice 1: tc_on() is on unless TC=0 and returns tiles_ok on HIP (q4x_engine.cu:816-822), k_wq8_tc2 is compiled out (:944), so :959-960 takes every Q8_0 product except the drafter's (:799-808, k_wgemv_q8s).
- gpu.h:326-334: on AMD the "async" copy is a plain 16-byte load and store. Assembly (A.s, the loop inside BB12_86): `load_b128; s_wait_loadcnt 0; ds_store; branch`. One load in flight a lane, 2 full rounds + a short third per chunk of 4,352 bytes,
  then a barrier, then 2 more waits for the tokens' codes. The 7 chunks asked for "ahead" are fetched one after another, so the ring buys nothing.
- Enough warps to hide it? NO. Grid cap 2 x sms = 64 blocks (wtc.cuh:56-60; sms is 32, see B7) = 256 warps x 512 B = at most 128 KB in flight, and only during part of a chunk. 640 GB/s x 0.3 us needs about 190 KB all the time.
- Longest block's chunks a check: mixers 80 x 16 + 8, ba 30 x 8, ssm_out 30 x 32, attention in 10 x 72, out 10 x 32, shared 40 x 8 and 40 x 4 = about 4,000. At 0.85-1.3 us a chunk: 3.4-5.2 ms.
  Plain k_wgemv_epi<Q8_0>: 877 MB = 1.4 ms at 640 GB/s, about 1.85 with real rates and the small launches' latency. B.s: both rows' weights and the first column's input (10 loads) go out before the first wait, 512 warps x 68 B x 32 lanes = 1.1 MB in flight.
- Switch: `TIERLM_Q4X_TC=0` is real and safe. tc_on() is used only for products, experts on tiles (need their own switch) and NVIDIA's ATTN_ONE. Same maths, another order of sums: text may differ in the last bits, same accuracy class.
  The plain kernel already wrote right text on an AMD card (the built-in Radeon has no tiles, so it ran there tonight). k_wq8_tc has no such proof.
- Against: if a chunk is 0.5 us (good caching) the gain is near 0.3-0.5 ms. The 5080 in AMD mode could never show this: it has real async copies.
- Proof: RX 9070 only: choice 4 (PROF=32) with and without TC=0, compare "DeltaNet in", mixers, attention out. Can't be shown on the built-in Radeon.

## B2  Router one load at a time: TRUE. 1.0 to 3.0 ms (best guess 1.6 at 4 tokens, 2.8 at 5-8). Confidence medium
- Runs: ROUTER2 is off on HIP unless asked (q4x_engine.cu:734-748); start-amd-test.bat leaves it off in a comment. So k_router<T_F32>, dim3(sms) = 32 blocks = 128 warps for 257 rows (:1476): the longest warp does 3 rows.
- PARTLY as worded: the WEIGHTS are fine (32 loads, then one wait: C.s BB12_10-74). It is the INPUT h that is read one at a time: 529 single `load_b32; s_wait_loadcnt 0` pairs, each behind its own branch (`if (t < nv)`, router.cuh:62).
- 3 rows x 2 steps x 32 x columns: 768 waits at 4 tokens, 1,536 at 5-8. At 0.05 us (L0 hits, every warp reads the same h): 38 / 77 us a layer, x 40 = 1.5 / 3.1 ms. More warps don't hide it: the launch ends with its slowest warp.
- k_router_x: 129 blocks x 8 warps, all at once; 16 weight loads together; h still serial but only 8 a column: 32-64 waits, about 2-3 us a layer.
- Switch: `TIERLM_Q4X_ROUTER2=1` selects it on HIP (:748, :1453-1457: the HOT build in split layers, which is what this file gets). router_x_ok holds: 2048/256 = 8 numbers a thread, 256 experts. No NVIDIA-only builtins (pdl calls are empty on AMD);
  same fence + counter scheme as k_router. Right text on AMD is likely: DeepSeek V4 always uses k_router_x (:1447-1452) and its run on the built-in Radeon read well tonight (v4/amd-1-sum.txt).
- Risk: logits summed in another order, a tie can pick another expert; same class as NVIDIA's default. Proof: built-in Radeon: same prompt, temp 0, PROF=32, ROUTER2 0 / 1: router stage and text. Speed on the RX 9070 by the same pair.

## B3  Shuffles are ds_bpermute + wait: TRUE. 0.3 to 0.9 ms. Confidence: cause high, size low
- P.s: tlm_warp_sum = 5 x (ds_bpermute, s_wait_dscnt) + index maths, 51 instructions; permlanex16/permlane16 = 29 and no wait. The compiler does not swap them by itself.
- Serial shuffles on the longest path: k_hc_norm 82 x 81, k_hc_mix<Q6_K> 110-190 x 81 (its columns are shuffled one by one, D.s BB12_63-126), router 100-170 x 40, attention 320 x 10, experts about 50 x 40: 25-35 thousand x 20-25 ns.
  Discount: launches limited by memory don't gain (attn_qkv_gate, big products). The mixer's second half is limited by this, not by memory: most of the gain is there.
- After TC=0 the count grows a little (k_wq8_tc uses none). No switch exists: gpu.h:192-206 must change. Same operations, same order, so the same bits IF all lanes are active; permlane reads stale values from inactive lanes where bpermute gives 0.
  gfx10 has both instructions too; wave64 builds need care. Proof: probe kernel on the built-in Radeon (1,000 warp sums each way), bits compared.

## B4  Indexer's scores: TRUE, only with long used context. At 128K used 1.5 to 3.5 ms (I get more than claimed). Confidence medium
- k_qsa_score (attn.cuh:207-251): 64 blocks x 8 warps = 512 warps for 32,768 finished blocks: 64 rounds a warp. D.s: 4 key loads each with its own wait, then PER TOKEN: a load of pos + wait, and for 4 heads 4 LDS reads with a wait each + 5 shuffles.
  About 0.4 + 0.65-0.85 x tokens us a round: 3-4 us at 4 tokens x 64 x 10 layers = 1.9-2.5 ms; k_qsa_select adds about 0.15. The bytes are nothing: 84 MB, 0.13 ms.
- Zero until 2,051 tokens are used (`nb > top`, :213-214), 0.2-0.4 ms at 16K. **It explains none of the tester's 27 or 69 ms** (benchmark prompts are short). Twice the blocks (B7) halves it. No switch.
- Proof: built-in Radeon, PROF on, prompt of 16K and 64K: attention stage against a short prompt.

## B5  Mixer norm and attention values one at a time: TRUE. 0.3 to 0.4 ms. Confidence medium
- k_hc_norm: 8 reads for the square sum, then the same 8 again, a wait each (hc.cuh, k_hc_norm; D.s BB3_5, BB3_15): 16 x 0.1-0.15 us x 81 = 0.13-0.19 ms.
- k_attn<256,f16>: one value row, one wait (W.s BB6_84), 65 rows a part at 2,050 cells x 0.25 us x 10 = 0.16-0.2 ms; less in short chats.
- **`TIERLM_Q4X_GROUP` does not cure it on AMD:** bit 2 isn't even on in choice 1 (the .bat sets 1), and its "together" path compiles to the same load + wait, 32 times (BB6_118 on; also in k_attn_w). Cause: branch + half-to-float at once (LESSONS.md:110). Needs code: keep the raw halves, convert after the last load.

## B6  HC_ST, HC_FUSED, GDN_MID do nothing for UD-IQ4_XS: TRUE. Confidence high. No ms of its own
- mixer2 wants mx.up Q8_0 (q4x_engine.cu:1063), fuse wants it too (:1126), GDN_MID wants every in-product Q8_0 (:1275-1276); here up is Q6_K and qkv_gate Q5_K.
- Silent: the only "not used" line is for missing tiles or shape (:4729-4737); a type that doesn't fit falls through without a word. Sign in a tester's log: the line "the mixers in two launches ... run" is missing.
- So for this file choice 1 runs three-launch mixers (794 launches, not 713) and choice 3 differs from 1 only by SHARED_SPLIT and the lighter wait, not 444 launches. At 0.9 us a launch: 0.07 ms.

## B7  Half the compute units reported: TRUE in the source, size not its own. Confidence high (not read off a 9070 XT)
- paldevice.cpp:297-299 halves when enableWgpMode_; palsettings.cpp:146-174 sets it for Navi48 from GPU_ENABLE_WGP_MODE, default true (flags.hpp:152); hip_device.cpp:755 passes it on; q4x_engine.cu:4705 uses it. Kernels are built in WGP mode (A.s `.amdhsa_workgroup_processor_mode 1`), so 32 is a count of pairs, by design.
- Matters where the grid is the limit: k_wq8_tc (chunks 4,000 -> about 2,000: 1.5-2.5 ms, THE SAME ms as B1), k_router (B2), k_qsa_score (B4). Does not matter for the plain products (1.1 MB in flight already). Don't add it to B1 or B2.
- Right fix: double the number where grids are sized, not the environment switch (it also changes queue and limit maths). Same bits for products; safe for k_router (its counter uses gridDim).

## C4  volatile reads one after another: TRUE, but dropping `volatile` alone does NOT cure it. 0.1 to 0.2 ms. Confidence high / medium
- E.s BB12_30-44: for each of 8 picks: `where`+`wsel`, wait, then the value, wait. I compiled it without volatile (M.s): the value's own wait goes, but the next pick's wait for `where` (`s_wait_loadcnt 1`) also waits for the value before it, as loads complete in order. Still one after another.
- Cure: read all 8 `where`/`wsel` first, then start all 8 values, then add. TIERLM_MBX_READ=1 (default) is meant to do this and doesn't on AMD.
- Size: RAM picks about 0.9 a token, slowest token about 2: 1-2 extra trips x 1-1.5 us x 30 layers = 0.03-0.08 ms, plus 8 serial VRAM reads 1-1.5 us x 35 = 0.05, twice that past 4 tokens.
- Risk: volatile also gives system scope. Without it keep a fence after the wait in every thread, or keep volatile-strength reads that don't wait. A stale read writes wrong text. Proof: built-in Radeon, GAPS=1 (block 0's "reading and adding" time), text compared.

## Sum, without double counting
4-token window, short chat, experts split: B1 2.2 + B2 1.6 + B3 0.5 + B5 0.35 + C4 0.1 = **about 4.5-5 ms a check (range 2.8-8)**; B7 is inside B1/B2; B4 only in long chats. Switches alone (TC=0, ROUTER2=1): about 3.8 ms, no build needed.
From about 27 ms that gives about 22: real, but the kernels alone don't explain 27 and don't reach 11. Cheapest first step: one RX 9070 run each of choice 1, +TC=0, +ROUTER2=1, +both.

## Not claimed, seen on the way
- `PLAN_FAST=1` in the .bat does nothing on AMD: it needs router2_on() (q4x_engine.cu:1458), and the "not used" line (:1444) covers only split layers. ROUTER2=1 turns both on.
- All AMD-mode timings on the 5080 hide B1, B3, C4: that card has async copies, fast shuffles and its own compiler. They can't be used to clear these.
- k_wgemv_q8s (the drafter) is mostly fine: 9 weight loads together (Q.s); its token columns are one wait each.
