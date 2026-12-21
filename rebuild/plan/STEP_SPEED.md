# Why the new engine's step is slow, what's fixed, what to run next

Branch w8-check, Dec 20. No GPU here: every number below is an estimate from bytes, launches and the code, until the
5090 table from TIERLM_Q4X_PROF replaces it. Model shape used: width 2048, 4 stream copies (mixer rank 256), 30 DeltaNet
+ 10 QSA layers, 256 experts top-8 (ff 512), one shared expert, vocab 248,320; NVIDIA's NVFP4 file with `bf16_q8` (the
BF16 matrices read as Q8_0, which the engine gets too: the loader swaps the tensors before the engine is made).

Floor: ~2.9 GB read a token, ~1.65 ms at 1.8 TB/s. ggml engine: 3.1 ms. Basalt: 2.6-3.2 ms. New engine: 6.5-8.5 ms.

## What the step is today (read end to end)

- Graph capture: yes, one graph per width for plain steps, undo windows, checks on the card (per setting), MTP chains,
  DFlash guesses. Not captured before this branch: `accept()` (the host accept's commit, 62 launches a check).
- Kernel tier for NVFP4 on sm_120: tier P everywhere (dp4a dense products, dp4a NVFP4 experts). Tier T is off unless
  TIERLM_Q4X_TIER_T is set. No Blackwell tier.
- Experts: grouped across the window already (each picked expert read once per window, engine/kernels experts.cuh).
- Attention: scans only up to the token's position (`L = pos + 1`), never the whole 256K cache. 32 fixed parts a token.
- Launches: ~13 a DeltaNet layer, ~15 a QSA layer, ~560 a plain step; one sync a step.
- Host copies a step: Step struct + 8 KB embedding row in; 1 MB of logits a token out (in the graph), then a 1 MB host
  memcpy into the caller's vector; the caller's vector was a fresh zeroed allocation (5 MB for a 5-token check).

## Suspects, ranked (estimated ms of a plain step unless noted)

| # | Suspect | Evidence | Estimate | Owner |
|---|---|---|---|---|
| 1 | Dense products at tier P (k_wgemv_epi Q8_0, dp4a): ~2.1 GB of Q8_0 a token. Q8_0 blocks are 34 bytes, so each lane reads its 32 codes as 16 two-byte loads (`ld32a2` in wdot.cuh) and the A8g activation (48 B) for every 32 weights from L1. At ~0.5-0.7 TB/s effective this is 3-4 ms alone | code; ENGINE_PLAN's old-path ratio | 2-3 ms over the floor | window-kernel agent (w8-window: int8 tensor cores) |
| 2 | Window cost grows per column: the P product loops over columns inside each lane (acc[16]), so dp4a and L1 activation reads grow linearly with W while the weights don't | code | most of a check's slope (15 ms at W=5) | window-kernel agent |
| 3 | Launch gaps: ~560 kernels, each a full drain; mixers are 3 launches (norm, split-K product, mix) x 81 | code | 0.6-1.0 ms | this line (BASALT_METHODS item 4) |
| 4 | NVFP4 experts on dp4a, 144 blocks at W=1 (under one wave on 170 SMs) | code | 0.2-0.4 ms | window-kernel agent |
| 5 | GDN layer as 4-5 launches (in-product with conv, k_gdn, conv commit, out-product) | code | 0.3-0.6 ms | this line (item 5) |
| 6 | Host side of a check (fixed here): fresh n x 248K zeroed vector, double copy; accept() uncaptured (62 launches + sync); idle replay of every DeltaNet memory inside every check graph (60 launches, ~126 MB) | code | 0.3-1.5 ms a check (Windows page faults on 5 MB) | fixed |
| 7 | Logits to the host on every plain step and check (1 MB a token), host argmax/sampler over 248K | code | 0.1-0.3 ms a token | fixed for greedy (device pick), see below |
| 8 | GDN commit inside the check graph (on the critical path) | code | 0.1-0.2 ms a check | this line (item 7) |
| 9 | Attention: 32 fixed parts, 64 blocks a row | code | <0.15 ms at Y1 | this line (item 9) |

Not suspects: attention over unused cells (it doesn't), per-token expert reads in windows (grouped), missing graph
capture of the step (captured), per-step allocations inside the engine (none).

## Fixed on this branch (each its own commit, emulator proof in the message)

1. `281c8d9` model_engine: TIERLM_Q4X_ENGINE builds compile again (three stale `engine_v2()` calls from the w3-h merge;
   **a CUDA build of the rebuild branch with the engine on stopped there**).
2. `d0d3c3b` no idle DeltaNet replay in standalone undo windows (n_keep is always 0 there).
3. `eaa2c7f` accept() captured once a width; the DeltaNet commits are one `k_gdn_commit_all` launch (was 2 a layer).
4. `65779b4` a window's logits straight into the reply vector; no fresh n x vocab buffer per check.
5. `09ac8bd` TIERLM_Q4X_PROF=N: per-stage GPU table (below).
6. (next commit) greedy picks made on the card for plain words too: a 1-wide check is a plain step plus the pick, only
   the token comes back; the lookup-only speculator gets the server's `engine_v2_accept` setting (it never did, so
   Chad's lookup run always used the host accept); the server turns the card's pick on only for plain greedy replies
   (temperature 0, no penalties, no banned ends), so the server's default repeat penalty 1.1 keeps the host path.

Proof for 2-5: emu_test all ok (standalone vs family 66/66 bit-identical, widths 57/57, accept on the card 30/30,
experts in RAM 66/66), family dumps byte-identical to the run before the changes, tierlm-logits on the emulator
(TIERLM_ENGINE=2) `--step` top-8 logprobs every token, prompt logits and `--gen-spec` (lookup, scripted guesses 3/8/15,
TIERLM_Q4X_ACCEPT=1) byte-identical / equal to plain greedy. check-host, check-cuda (sm_75/86/89/120), check-hip
(gfx1100-1201) pass. HIP host code of the profiler is not compile-checked here (no HIP host target exists).

## What Chad runs on the 5090 next

Build the branch (TIERLM_Q4X_ENGINE on), then in a Developer prompt:

```
set TIERLM_ENGINE=2
set TIERLM_Q4X_PROF=32
tierlm-logits G:\Models\nvidia\Qwen4-35B-A3B-NVFP4\nvidia-Qwen4-35B.NVFP4.gguf --gen 256 1 2 3 4 5 6 7 8 9 10 2> prof_plain.txt
```

then the same with guesses checked on the card (lookup or DFlash, as Y1 runs), which prints the per-width check tables:

```
set TIERLM_Q4X_ACCEPT=1
tierlm-logits G:\Models\nvidia\Qwen4-35B-A3B-NVFP4\nvidia-Qwen4-35B.NVFP4.gguf --gen-spec 512 1 2 3 4 5 6 7 8 9 10 2> prof_spec.txt
```

(the token ids are any prompt; `--gen`/`--gen-spec N` write N tokens greedily.) Each table: `[q4x prof] <kind>, <W>
tokens, <calls>: wall = host in + launch..sync + host out; GPU stages` then one line per stage with ms and %. Send both
files back. Also worth one line each: the same two runs with TIERLM_Q4X_TIER_T=1 (tier T products) to see what the
tensor-core products already buy, and with TIERLM_ENGINE_PDL=0 to see what PDL buys.

The event nodes cost a few us each and cut PDL overlap at stage boundaries, so stages sum to a little more than an
unprofiled step: compare the total with a run without TIERLM_Q4X_PROF.

## Next on this line (BASALT_METHODS items 4, 5, 6, 7, 9, 10)

- 4: the mixer as one kernel (norm + down/inject + up + gated mean + 8-bit rows; previous block's add folded).
- 5: the DeltaNet layer's middle as one kernel (in-products, convolution, recurrence, gated norm, out-product).
- 7: the DeltaNet commit out of the check graph, run beside the next draft; in place at W = 1 (done for the 1-wide check).
- 9: attention parts sized to the span; scoring skipped while the selection is the identity.
- 10: greedy pick fused into the head's products (argmax per row from the epilogue, no full-row select).
- 6: shared expert on a high-priority side stream: low value here (it already rides as the 9th slot of the expert
  kernels); QSA side branches only.

## Dec 21: first 5090 tables, and the launch-count work

Tier P plain step 5.90 ms: mixers 1.50 (81 x 3 launches), DeltaNet in/core/out 0.63/0.31/0.30, attention 0.24/0.20/0.10,
router+top-k 0.58, experts 1.11, shared expert 0.41, head 0.32, D2H 0.06. 8-token check 11.4 ms (mixers 2.7, router
2.0, experts 2.5). Most stages are 3-10x over their byte floor: the step is bound by launches and latency.

On this branch since (each with an off switch; host emulator proof in the commit):
- Token embedding read on the card from the ids (TIERLM_Q4X_EMBD_CARD=0: host rows).
- The commit after a check or accept() runs as its own graph on the side stream, the next main-model graph waits for
  it on the card, nothing waits on the host; engine_settle() before anything outside the engine touches the state.
  (TIERLM_Q4X_COMMIT_ALL0=1: the old in-graph per-layer commits.)
- The shared expert of another type (Q8_0 after bf16_q8, routed NVFP4) rides as the 9th slot of the routed experts'
  two launches (k_exp_*_mx / *_t_mx) instead of 4 launches of its own (TIERLM_Q4X_SHARED_MX=0: as before). Not
  bit-identical to the separate path (the gate's sigmoid applied after the down product instead of folded before its
  8-bit rounding): top-8 logprobs within 9e-3 on the tiny model, same tokens.
- The mixer as one persistent launch (k_hc_fused: norm, down/inject, mix as a queue of items with counters;
  TIERLM_Q4X_HC_FUSED=0: three launches). Bit-identical.
- The DeltaNet middle as one persistent launch (k_gdn_mid: in-product with convolution, recurrence and gated norm,
  convolution advance, out-product; TIERLM_Q4X_GDN_MID=0: 3-4 launches). Bit-identical.
- Decode graph of the tiny 8-layer model: 159 nodes -> 75. Estimated for Qwen4-35B-A3B: ~560 launches a step -> ~240.
- MTP on NVIDIA's NVFP4 file: bf16_q8 now also converts blk.N.nextn.{eh_proj,hc_head_down,hc_head_up}; and an MTP
  block the step can't read now stays on ggml's graph instead of turning the whole engine off.

Run on the 5090 (same commands as above); compare TIERLM_Q4X_HC_FUSED=0 / TIERLM_Q4X_GDN_MID=0 / TIERLM_Q4X_SHARED_MX=0
one at a time to see each one's share.
