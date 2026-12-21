# DFlash drafter on the new engine: the ~5 ms per check

Measured by Chad (Dec 20, RTX 5090, Qwen4-35B-A3B NVFP4 + DFlash 2, TIERLM_ENGINE=2): "per check: guessing 6.2 ms" with
the drafter on the engine, against 1.0-1.2 ms for the same drafter on ggml's graphs. About 5 ms is a fixed cost: it
doesn't depend on how many guesses are kept.

Branch w8-dfl. Nothing here has run on a GPU. The estimates are worked out from kernel structure, bytes and latency.

## Causes, biggest first

| # | Cause | Estimate before | After | Commit |
|---|---|---|---|---|
| 1 | `k_dfl_attn`: every ring key row and every value row was its own dependent L2 read. A block made 2 x 2048 of them at window 2048, with 4 warps per block, so the latency was barely hidden. 5 layers. | 1.5-2.5 ms | ~0.25 ms | 26b492d |
| 2 | `k_dfl_walk`: each candidate's dot product read rank (256) codebook numbers from VRAM, one after another, for each of 7-15 slots. | 0.15-0.3 ms | ~0.05 ms | 5a53b70 |
| 3 | `k_dfl_top`: one block per mask place over the whole 248K-word head (7-15 blocks on a 170-SM card). | ~0.15 ms | ~0.03 ms | 5a53b70 |
| 4 | Drafter matrices and head on tier P (dp4a). Tier T only starts at TIERLM_Q4X_TIER_T, which is off by default. | (to measure) | tier T at every width | f1f2acf |
| 6 | The check's taps went card -> host -> four host copies -> host -> card, every check; with DFlash the hidden states were copied out too, for nothing | 0.1-0.2 ms (host) | one copy on the card | b4c8d62 |
| 7 | ~100 kernel launches per guess: conv + norm fused, the attention writes its own 8-bit output (15 fewer) | ~0.05 ms | | 0e1998c |
| 5 | Two embedding-row reads per guess (`ggml_backend_tensor_get`, each waiting on ggml's stream), not needed when the table is on the card. | 0.02-0.1 ms | 0 | 200f0d9 |

Ruled out by reading the code:
- Graph capture: one graph per context width, captured once.
- Context: rows are folded in once. The drafter never reruns over its whole context.
- Full-vocab logits: none are copied to the host. Only ids, sureness and candidates come back, with one sync per guess.
- Codebooks: copied once at load.
- Allocations: none per check.

Fixes 1-3 change only where data is read from. The sums keep their order, so results are bit-identical.

Proof on the host emulator:
- dfl_test traces (tokens, sureness, candidates, probabilities, hidden states, ring) for F32, BF16 and Q8_0 weights, each with 4 size sets (window 300; vocabulary 5000 with K 16; window 200, vocabulary 3000, K 32): 12 of 12 byte-identical to the old build.
- tierlm-logits end to end on the tiny model with random drafters (windows 64 and 16): every guess and the reply are identical.

Fix 4 is not bit-identical; tier T is not, by design. Against the reference it gives the same error as tier P to 3 digits (ring 2.97e-4, block 4.20e-4). The results stay the same at every width. Switch: TIERLM_Q4X_DFL_TIER_T=0.

Still to pay per guess, estimated: drafter matrices ~0.15-0.2 ms; the head over 248K words, which depends on its type (Q8_0 ~540 MB = ~0.3 ms); about 105 kernel launches in one graph ~0.2-0.3 ms; attention ~0.25 ms. Expected total: about 1-1.5 ms per check.

## TIERLM_Q4X_DFLASH=0 (drafter on ggml, replies on the engine)

That combination does guess. On the emulator it made 92 guesses in 23 checks, with the drafter fed the engine's taps.
Chad's Copy specs line had no "speculative ..." part. That means the server had no speculator for that load:
`/info` returned speculative false. The likely reason is that the model's saved Speculative setting was off. For
example, a Find the fastest settings run may have measured guessing as slower while the drafter cost 5 ms.

Changes:
- The server now prints "speculative decoding: OFF for this load, so the DFlash drafter ... isn't used" when a drafter sits beside the model.
- The engine's load line says where the drafter runs.
- e2e fails if the ggml-drafter run makes no guesses.

Also fixed: the TIERLM_Q4X_ENGINE build didn't compile, because model_engine.cpp still called the removed `engine_v2()`.

Switches that go back to the old behaviour: TIERLM_Q4X_DFL_TIER_T=0 (tier P), TIERLM_Q4X_DFL_TAPS_HOST=1 (taps through
the host), TIERLM_Q4X_DFL_FUSE=0 (separate kernels). 6 and 7 are bit-identical (emulator: every guess and reply the
same as before; dfl_test traces byte-identical).

Draft vocabulary: with TIERLM_Q4X_DRAFT_VOCAB=N the head already scores only the shortlist rows, so only N x 7 logits are
written (~1 MB at N=32K). A fused top-K would save microseconds; the saving is the shortlist itself (~0.25 ms of head
reads). It stays a switch until tokens per check are measured on the real model.

Tensor cores: TIERLM_Q4X_TIER_T defaults to 99, so the main step runs tier P (dp4a). Only the drafter now defaults to
tier T (f1f2acf).

## Timing mode

`TIERLM_Q4X_DFL_PROF=1` runs the guess without its graph and records GPU events between its parts. Every 64 guesses it prints:
`taps in + context update (rows) + forward + selector + copy to host = GPU ms; the whole call ms`.
If the whole call is much longer than the GPU time, the cost is on the host side.

## On the 5090 (build C:\dev\tierlm from w8-dfl)

1. Y1 with speculative decoding on (check the model's Speculative setting), TIERLM_ENGINE=2. Read "per check: guessing X ms". The goal is about 1-1.5 ms (was 6.2).
2. The same run with `TIERLM_Q4X_DFL_PROF=1`: the line shows which part is left. This mode is slower because it runs without graphs, so read it for the split between parts, not the total.
3. `TIERLM_Q4X_DFL_TIER_T=0`: tier P drafter, for comparison of ms and tokens per check.
4. `TIERLM_Q4X_DFLASH_CHECK=1`: the walk on the card against the host's walk. The log should end with "N of N walks".
5. `TIERLM_Q4X_DRAFT_VOCAB=32768`: a shortlist head (the lowest ids plus the conversation's tokens). Compare tokens per check with step 1. It is off by default because acceptance can't be measured without the real model.

## Next, after the card's numbers (ideas taken from Basalt, our own code)

- Draft-vocabulary head with a fused top-K, so no logits go to memory. Cuts ~0.25 ms of head reads, but only if acceptance holds (step 5).
- The query heads of one KV head share each staged ring piece. This needs split-free sums to stay bit-identical, and parallelism drops to n_kv x n blocks, so I estimate a gain under 0.1 ms. Skipped for now.
- The context commit beside the target's head, on a second stream, from the taps on the card. That removes the taps' copy to the host and back. ~0.05 ms.
- Fewer launches: fuse each convolution with the following norm. This can stay bit-identical with the same thread mapping.

## Dec 21: after the 5090's first numbers

The 5090's TIERLM_Q4X_DFL_PROF=1 run (drafter on tier P, before b4c8d62) gave taps 0.03 + context 0.41 (1.9 rows) +
forward 2.85 + selector 1.12 = 4.4 ms. Mode 1 runs without graphs, so on Windows each of its ~70 launches adds the
driver's launch time to the part it falls in: the context's 0.41 ms is mostly launch gaps (its GPU work is ~22 MB of fc
plus small products). The main check's own head over the same vocabulary took 0.33 ms in that run, so the drafter's
head should be about the same.

Commits since:
- 4096b53 drafter tier T off by default: k_wgemv_epi_t made an illegal memory access on the 5090 with the drafter's
  products; TIERLM_Q4X_DFL_TIER_T=1 turns it on. Not found by reading the kernel. To locate it on the card:
  `compute-sanitizer --tool memcheck tierlm-logits ...` with TIERLM_Q4X_DFL_TIER_T=1.
- b4c8d62 taps on the card; 0e1998c 15 fewer launches (both bit-identical).
- 3ca05b5 the check's context rows written right after the check, without a sync, overlapping the host's work
  (bit-identical; TIERLM_Q4X_DFL_CTX_NOW=0 goes back). TIERLM_Q4X_DFL_PROF=2 times the real graph.
- 776afe1 split-ring attention (k_dfl_attn_part / _merge). Each block takes a ~63-row piece of one KV head's ring for
  all its query heads and columns. Before, every (query head, column) re-read the whole ring in ~32 serial pieces:
  ~150 us a layer at window 2048. Not bit-identical; against the double reference, the error matches the old kernel's
  to 3 digits. TIERLM_Q4X_DFL_ATTN=1 goes back.

Expected GPU time per guess now: products ~0.2 ms + head 0.33 + attention ~0.1 + selector rest ~0.05 + ~70 graph
nodes ~0.15 = about 0.8 ms. The head is the largest single part. TIERLM_Q4X_DRAFT_VOCAB=32768 would cut it to
~0.05 ms, if tokens per check hold.

To run on the 5090 (Y1 prompt, TIERLM_ENGINE=2, Speculative on):
1. `TIERLM_Q4X_DFL_PROF=2`: the line "64 guesses (graphs): X ms on the GPU; the whole call Y ms". The goal is about 1 ms.
2. The same with `TIERLM_Q4X_DFL_ATTN=1` to see the split attention's gain.
3. `TIERLM_Q4X_DRAFT_VOCAB=32768`: compare guessing ms and tokens per check with step 1.

## Dec 21, afternoon

Card (PROF=2/3, graphs): 1.42 ms a guess with split attention (old attention 2.20), 1.23 ms with the 32K draft
vocabulary, which acceptance kept (398/812 vs 396/826): now the default (e9878be). Later: 1.0-1.35 ms (forward
0.84-0.96, selector 0.17-0.20).

Since then:
- c6c109f the guess's results in one copy back (bit-identical).
- 1f169ef the split attention rotates q and the block's keys itself: 5 launches fewer a guess (bit-identical).
- 9d431df TIERLM_DFLASH_NVFP4=1: the layers' q/k/v/o/gate/up/down loaded as NVFP4 (about half the forward's weight
  bytes; changes the guesses: measure acceptance).
- 7b786d1 TIERLM_Q4X_DFL_TC=1: the drafter's Q8_0 products alone on the tensor-core kernels (k_wq8_tc2 / k_wq8_tc).
- TIERLM_Q4X_DFL_PROF=3: per-part GPU times with graphs (af36527).

Left in the forward (estimate): ~0.3 ms of Q8_0 weight reads, 13 kernels a layer x 5 (~0.3 ms of small-kernel latency),
attention ~0.1 ms. Next, by expected gain: NVFP4 and TC as measured; then one persistent kernel a drafter layer.
Drafter tier T (TIERLM_Q4X_DFL_TIER_T=1) crashed on the card before rebuild's allocation-zeroing fix (3b980be); retest
it before hunting a bug in k_wgemv_epi_t.

