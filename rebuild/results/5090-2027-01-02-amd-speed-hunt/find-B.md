# Finder B: the reply kernels on an RX 9070 XT (gfx1201)

Read, reasoned and compiled only (single kernel files, device code, to `asm/*.s`; `asm/c.sh` has the flags of the real build). **Nothing ran; no time below is measured on an RX 9070.**
**Measured** = by whom is said. **Seen** = in AMD's machine code. **Worked out** = arithmetic with its basis. **Guess** = guess.

Basis for the arithmetic: a check of 4 tokens (W = 4), 40 layers (30 DeltaNet, 10 attention), shapes from the headers of our own Qwen4 files (read tonight): mixers' down 260 x 8,192, `ssm_out` 2,048 x 4,096, router 256 x 2,048 in F32.
A thread that waits for each load pays **30 to 100 ns a load** from data near the card's caches (measured by Keyhole, RX 7900 GRE, `results/archive/writing-history.md:675`). A weight that comes from the card's memory costs more: 0.2 to 0.5 us (guess).
One lane exchange through `ds_bpermute` about 25 ns (guess). UD-IQ4_XS's types are from Keyhole's header table (`results/files.md:62`): that file is not on this PC.

**The pattern behind B1, B2, B4, B5, B6:** NVIDIA overlaps loads written one after another; AMD's compiler puts a load that stands behind a condition (`t < nv ? load : 0`) in a branch of its own and waits for it before the next.
Code we wrote to "issue the loads together" therefore loads **one number at a time** on AMD. `asm/serial.py` counts them: `k_router` 578 of 594 loads, `k_router_x` 178 of 194, `k_wgemv_epi` 2 to 3 of 100 (good).

## B1. Every Q8_0 product runs on the slow first tensor-core kernel: about 1 to 4.5 ms a check
- **Where:** `k_wq8_tc` (`wtc.cuh:79`), chosen at `q4x_engine.cu:959-960`, because `tc_on()` is true on AMD whenever the matrix units work (`:816-823`).
- **Seen** (`asm/k1.s`, `_ZN3tlm8k_wq8_tc`): the ring that NVIDIA fills with `cp.async` in the background is, on AMD, `global_load_b128` / `s_wait_loadcnt 0` / `ds_store_b128`, one 16-byte load a thread at a time. The 7 chunks "ahead" are 21 waits in a row.
- **Worked out:** 43.5 KB of shared memory a block, so 64 blocks fit the card, each with at most 2 KB asked for: 128 KB in flight. 600 GB/s then needs every load back within 0.22 us.
  Waits in a row a check: mixers' down 81 x 48, `ssm_out` 30 x 96, attention in 10 x 216, out 10 x 96, shared expert 40 x 36, beta/alpha 30 x 24 = **about 12,000**, for 877 MB (1.46 ms at 600 GB/s).
  At 0.2 / 0.3 / 0.5 us a wait: 2.4 / 3.6 / 6.0 ms, so **1.0 / 2.2 / 4.6 ms lost**. The plain kernel has about 3,100 waits, with some 9 times the bytes in flight.
- **Against it on other cards (measured, ours):** the same kernel made a plain step 7.29 ms for the plain one's 5.90 on the 5090 (`q4x_engine.cu:809-810`); NVIDIA moved on to `k_wq8_tc2`, which AMD's build leaves out. NVIDIA's dense models take the plain kernel (`:827-831`); on AMD that rule is never reached (`:821` returns first).
  Keyhole: matrix units on short runs 700 us for 118 to 126, "about 6 times slower" (`docs/negative-results.md:1937`, RDNA3).
- **Why our tests missed it:** the 5080 "making AMD's choices" runs this kernel with real `cp.async`; the built-in Radeon has no matrix units and runs the plain one.
- **Who:** RX 7000 and 9000, every family with Q8_0 (or BF16 read as Q8_0) products except Gemma 4, spill or not, replies; test 6's choices 1 to 5 and the defaults.
- **Change:** none needed to try: **`TIERLM_Q4X_TC=0`**. Then plain as AMD's default. Later: a kernel with 8 loads a thread asked for before the first is used (Keyhole's shape `1x2a8`, `step_shapes.rs`).
- **Text:** another order of sums, so rounding differs; the plain kernel is the one that wrote right text on the built-in Radeon.
- **Proof:** RX 9070 only: choice 4 (stage times) with and without `TIERLM_Q4X_TC=0`; "mixers", "DeltaNet out", "attention in/out", "shared expert" must fall.
- **Could be wrong if** loads come back in under 0.15 us: then the memory's speed is the limit and little is won.

## B2. The router loads one number at a time, three rows a thread group in turn: about 0.9 to 3 ms a check
- **Where:** `router.cuh` `router_cols_f` / `router_row_f` (`if (t < nv)`), `k_router`; grid `dim3(sms)` at `q4x_engine.cu:1476`. NVIDIA runs `k_router_x` (ROUTER2); `env_on` is false on AMD (`:733-737`).
- **Seen** (`asm/k3.s`, `k5.s`): 512 `global_load_b32`, each followed by `s_wait_loadcnt 0`.
- **Worked out:** a row is 64 numbers a lane x W tokens = 256 waits at W = 4 (512 at 8). 257 rows on 32 blocks x 4 warps (B7) = 3 rows one after another: about 780 waits a layer. At 30 to 100 ns: 23 to 78 us a layer, **0.9 to 3.1 ms a check** (W = 8: double).
  `k_router_x`: some 50 waits, one pass. For scale: the whole router took 0.36 to 0.52 ms for 40 layers at 8 words on the 5080 with ROUTER2 (measured, `5080-2026-12-29-replies-engine`).
- **Who:** all AMD, every model with a float router (all Qwen4 files read here; most MoE families), replies and 16-at-a-time prompts; all of test 6's choices and the defaults. `start-amd-test.bat` says ROUTER2 "stays NVIDIA's own"; the code lets AMD ask for it (`:748`). The 5080 "making AMD's choices" has ROUTER2 on, so our tests missed this too.
- **Change:** **`TIERLM_Q4X_ROUTER2=1`** now. Then load without the condition (rows of 2,048 need none), which helps `k_router_x` too.
- **Text:** logits summed in another order (rounding). `k_router_x` has never run on AMD; it uses a counter between blocks as `k_router` does.
- **Proof: on the built-in Radeon, tonight's build:** Qwen4, `TIERLM_Q4X_PROF=32`, with and without `TIERLM_Q4X_ROUTER2=1`, router stage and text.

## B3. Every exchange between lanes goes through shared memory: about 0.3 to 0.6 ms a check, all models
- **Where:** `gpu.h` `tlm_shfl_xor` -> HIP's `__shfl_xor`. **Seen** (`asm/shf.s`): a 32-lane sum is 5 x (`ds_bpermute_b32`, `s_wait_dscnt 0`, add) plus compares; with `v_permlane16/x16` it is 5 register moves and no wait. I compiled both.
- **Worked out** (longest chain of waiting exchanges a launch x launches x 25 ns): mixers' norm 82 x 81, mixers' up 65 x 81, experts about 110 x 40, router 50 x 40, DeltaNet 64 x 30, attention 360 x 10, products 30 x 60: about 24,000 = 0.6 ms. The 25 ns is a guess; at 12 ns it is 0.3.
- **Who:** all AMD from RX 5000 on (permlane16 is in gfx10), all families, replies and prompts, defaults and test 6.
- **Change:** `tlm_shfl_xor` with constant distances 16, 8, 4, 2, 1 as permlane on gfx10+ (`asm/shf.cu` shows it); a build switch. **Text: the same bits** (the same additions).
- **Proof: on the built-in Radeon:** the same greedy text, and ms a check before and after.

## B4. Long chats: the attention indexer's scores, about 0.2 ms a check at 16K tokens, 1.5 at 128K
- **Where:** `attn.cuh` `k_qsa_score`. **Seen:** the key's 4 numbers are 4 loads, each waited for (`if j < per`); then tokens x heads one after another, each a 5-step exchange: 80 in a row a key at W = 4.
- **Worked out:** 2.1 to 2.4 us a key; `2 * sms` = 64 blocks x 8 warps share tokens / 4 keys. 16K: 18 us a layer; 128K: 145 us, x 10 layers. Keyhole: 31 us a layer at 100,000 tokens, after its own rewrite from 49 (measured, `results/writing.md:1042`).
- **Who:** all AMD, Qwen4 and Flash-Next past 2,048 tokens. **Not in a short benchmark.**
- **Change:** B3, loads without the condition, the sums of all tokens and heads taken together, 4 times the blocks. **Text:** the same bits. **Proof:** built-in Radeon, a long prompt then a reply, attention stage.

## B5. The mixers' norm and the attention read one number or one cell at a time: about 0.3 to 0.5 ms together
- `hc.cuh` `k_hc_norm` (seen: 1 load, 1 wait, 8 times, then 8 times load and a 9-step exchange): about 4 us x 81 launches = 0.32 ms, about 1 us if read at once. The cure exists (`k_norm_wide`) but is for one-stream models and **left out of AMD's build** (`#if !defined(TLM_HIP)`, `q4x_engine.cu:1088`), so AMD's dense models miss it too.
- `attn.cuh` `k_attn`: 65 value cells a part, one wait each, and 256 blocks at W = 4 where 192 fit (18.7 KB each, two rounds): 22 to 33 us x 10 layers, perhaps 0.1 to 0.25 ms to win. `TIERLM_Q4X_GROUP=2` ("values together") stands behind the same condition and does **not** help on AMD. `TIERLM_Q4X_ATTN_WIDE=1` halves the shared memory (9.4 KB) and can be asked for.
- **Text:** ATTN_WIDE: the same bits by its own notes. **Proof:** built-in Radeon.

## B6. What test 6 switches on for the mixers and DeltaNet does not run on UD-IQ4_XS
- `HC_ST` and `HC_FUSED` need the mixers' **up** matrix in Q8_0 (`q4x_engine.cu` `mixer2`, `fuse`); UD-IQ4_XS has it in **Q6_K**. `GDN_MID` needs every input matrix in Q8_0 (`same_t`); `attn_qkv_gate` is **Q5_K** there. Nothing in the log says so: only the line "the mixers in two launches on the matrix units run" is missing.
- So the tester's file takes three launches a mixer in choice 1, and choice 3 does not reach 444 launches. Our 5080 timings of both were made with UD-Q4_K_M, whose matrices are Q8_0. On the 5080 `HC_ST` was worth about 1 ms (measured, `5080-2027-01-01-amd-pass`).
- Where it does run (UD-Q4_K_M, Q4_K_XL, IQ3_XXS): `k_hc_dn_st` launches 8 x 9 = 72 blocks of 56.6 KB and 64 fit, so 8 blocks (the 4 inject rows) cost a second round, 81 times: some 2 to 3 us each, 0.16 to 0.25 ms. Put the inject rows into the 64 blocks.
- **Change:** say it in the log; a build of `k_hc_up_st` for Q6_K. **Proof:** the tester's log (the missing line).

## B7. On Windows AMD's driver counts pairs: `sms` is 32 on an RX 9070 XT, not 64
- **Read:** `rocclr/device/pal/palsettings.cpp:174` (Navi48 falls through to it) sets WGP mode from `GPU_ENABLE_WGP_MODE`, `true` by default (`utils/flags.hpp:152`; the name is in the installed `amdhip64_7.dll`); `paldevice.cpp:297` then halves the count; `hip_device.cpp:755` hands it out. `AMD_STATUS.md:56` takes 64 for granted.
- Every grid capped by `sms` is half what we meant: products `4 * sms` = 128 blocks = 512 warps where about 1,280 fit; the router 32 blocks (B2); the indexer 64 (B4); also the prompts' (finder D). **Saving beyond B2 and B4: not sized.**
- **Change:** on AMD `sms` x 2 (or ask for the physical count). **Proof:** `hipInfo` on the built-in Radeon (2 compute units) should say `multiProcessorCount: 1`. The source is newer than the installed SDK, so check it there.

## B8. Small, cheap
- In split layers Qwen4's experts' down still adds up every token into a dummy (`dp.y = r_ydummy`, no `no_combine`), then `k_mbx_combine` does it again; gpt-oss, Gemma 4, NemoChonk and Inkling set `no_combine = 1`. About 1 to 1.5 us x 40 = 0.05 ms (worked out). Same text. All cards.
- `k_mbx_combine`'s "eight reads at once" from the PC's RAM is serial on AMD (same condition, seen): about 1 us for each further RAM pick of a token (finder C).
- The build makes WGP-mode code, where every barrier also empties the nearest cache: 160 `global_inv` in `k3.s`, 23 with `-mcumode`. Gain unknown; one compiler flag, same bits.
- A release's **defaults** on AMD have none of choice 1's reply steps (`reply_switches()` returns first on AMD): GDN_ONE, TAPS_ONE, COMMIT_ASYNC, PICKS, HC_ST are off for a normal user.

**Together** B1 and B2 are 2 to 7.5 ms of the 27 ms a check at 128K, and both can be tried on an RX 9070 **without a new build**: `TIERLM_Q4X_TC=0` and `TIERLM_Q4X_ROUTER2=1`. They don't explain 69 ms at 256K, and alone they don't reach 11 ms.

## Looked at and found fine
- No scratch memory, no waterfall loops in any reply kernel compiled (router, experts, products, mixers, DeltaNet, attention, sampler, mailbox). At most 139 registers in the integer kernels; 233 in the F32 and BF16 products (6 warps a unit, small matrices).
- 8-bit dot products: `v_dot4` in every plain kernel. IQ4_XS's table: register byte selects, no memory. Q4_K, Q5_K, Q6_K, IQ4_XS weights load 12 to 16 bytes at a time, grouped.
- The VRAM experts' two kernels: by bytes in flight they should be held by the card's memory, not by waiting (worked out). Each expert is read once for all its tokens, as Keyhole does from 8 positions on.
- NVIDIA's EXP2, DENSE2, HC_READ rest on `cp.async` and on blocks waiting for blocks; Keyhole tried the latter on AMD: no gain, or lost (`negative-results.md:297-298`). Not worth porting as they are.

## Not settled
- The real wait for a load on an RX 9070: every saving in B1, B2, B4 and B5 scales with it. A 30-line probe (a chain of loads from 8 MB and from 1 GB) would settle it.
- Warps of 64 lanes: Keyhole measured 32 as 15 to 35% slower in its products (RDNA3, Muse Glimmer). We are built for 32 only. Large work, unknown gain.
- `k_smp_select`: 38 KB a block and 61 blocks a token, so about 4 rounds at W = 4; not sized. The drafter's kernels: finder F.
