# DeltaNet's second version and the exact whole-number products, in the engine; two faults of the BF16 path fixed

Dec 29, 2026, 7 to 10 AM, the 5080 PC (RTX 5080 16 GB, 31 GB RAM). Code of `2a8ae87` plus this part's changes to
`engine/families/qwen4exp/q4x_engine.cu` (not committed by this agent). A builder's run: Claude's measurements, not confirmed
by Chad and not yet by an independent tester. Nothing here ran on the 5090, on an older card or on an AMD card.

Qwen4-35B-A3B NVFP4, 128K, f16 context memory, no guessing, experts partly in RAM (their places the same for every start,
`note-nv-base.txt`), `tierlm-logits`, everywhere below unless a line says otherwise. One quick build (`dev.bat`, RTX 50 only),
copied to `C:\dev\referee\integ2\bin` and run from there. Everything is measured unless it says estimate. The card was shared
with one other agent through `C:\dev\referee\card.lock`; every run here held it.

## In short

| | Whole prompts, tok/s, off to on (4,096 / 16,384 / 65,536 tokens) | Distance from word by word, 118 lengths (off: 0.0109) |
|---|---|---|
| DeltaNet, second version (`TIERLM_Q4X_PREFILL_GDN2=1`) | 7,474 to 8,028 (+7.4%) / 7,225 to 7,742 (+7.2%) / not run | 0.0090: no loss shown |
| Exact whole-number products (`TIERLM_Q4X_PREFILL_I8=2`) | 7,448 to 7,823 (+5.0%) / 7,209 to 7,525 (+4.4%) / not run | 0.0103: no loss shown; and the same bits as the old plain kernel (below) |
| **All four prompt switches together** (`TIERLM_Q4X_PREFILL_BF16=1 TIERLM_Q4X_PREFILL_ATTN2=2 TIERLM_Q4X_PREFILL_GDN2=1 TIERLM_Q4X_PREFILL_I8=2`) | **7,492 to 9,173 (+22.4%) / 7,226 to 8,880 (+22.9%) / 6,890 to 8,373 (+21.5%)** | 0.0081: no loss shown |

Each figure: two starts off and two on, in the order off, on, on, off, three repeat reads a start (six reads a side).
This is the 5080 with 200 of a piece's 525 ms spent on experts that come from RAM. It is not a number for the floor: that is
timed on the 5090.

- The two faults of the BF16 path are fixed: card memory after three loads and unloads stays level (698, 698, 698 MiB; it was
  702, 708, 714), and the switch now says why whenever it is not used.
- All switches are OFF by default. With them off the output is the earlier agents' `l-off.txt`, byte for byte, at all 118 lengths.
- `TIERLM_Q4X_PREFILL_I8=3` gives the same bytes as `=0`: on Llama 3.2 3B Q8_0 (all 128,256 logits after a 3,000-token prompt,
  and the 100 likeliest words at 30 lengths) and on Qwen4 NVFP4 (118 lengths). So the engine feeds the new kernel right.
- In the real server with everything on: 8 of 8 continued chats right (two starts), their one-sentence summaries sound; two
  conversations at once 8 of 8. Replies after a prompt are not slower (below).
- `check-cards.bat nvidia`: ok (sm_75, 86, 89, 120). `check-cards.bat amd`: see "Compiles".

## What is in the engine

Only `engine/families/qwen4exp/q4x_engine.cu` changed. The two kernel files (`engine/kernels/prefill_gdn2.cuh`,
`engine/kernels/gemm_i8o.cuh`) are as their builders left them.

| Switch | What runs | Line at load (the proof it is on) | Line after each piece with `TIERLM_Q4X_PREFILL_PROF=1` or `2` |
|---|---|---|---|
| `TIERLM_Q4X_PREFILL_GDN2=1` | A DeltaNet layer of a prompt by `k_pf_gdn2_prep`, `k_pf_gdn2_scan<3, 32, bulk>`, `k_pf_gdn_conv_state` (after the scan), `k_pf_gdn2_norm` (`pf_gdn2_layer`). `=2`: the scan with 16-byte copies instead of bulk copies. `TIERLM_Q4X_GDN2_ROWS=64`: 64 value rows a scan block, to time it | `engine: DeltaNet in prompts: second version (chunks of 16, f16 packets, 32 value rows a block, bulk copies; the exact maximum every 2 chunks)` | `[prefill] DeltaNet, second version: 30 layers so far (30 segments; prep, scan with 32 rows a block and bulk copies, norm), 0 layers the old way` |
| `TIERLM_Q4X_PREFILL_I8=2` | Dense products with one piece of K and 192 tokens or more by `k_gi8o_x`, `k_gi8o_w<T>`, `k_gemm_i8o` (in `gemm_go`, before the `=1` block, the same two buffers). `=3`: the same, and Q8_0 rows that the streamed kernel would take are summed in its order (`Q8SUM`). `=1` is `gemm_i8` as before | `engine: prompts: dense products on tiles, each block's own scales (TIERLM_Q4X_PREFILL_I8=2; 52 MB on the card)` | `[prefill] dense products on tiles with their own scales so far: 250 with one scale a block, 0 with an offset too, 0 in the streamed Q8_0 kernel's order; 250 slices of rows`, and once for each product `[prefill] DeltaNet in: type Q8_0, 8192 rows of 2048 by 4096 tokens, on tiles with its own scales` |
| `TIERLM_Q4X_PREFILL_BF16=1` (fixed, not new) | as before | as before | as before |

When a switch is asked for and cannot be used, the load says so and the old path runs:
- `engine: DeltaNet in prompts: second version asked for, not used:` its values are 1 and 2; a card before RTX 30; no DeltaNet
  layers read by the Qwen4 prompt reader (NemoChonk, Nemotron, DeepSeek V4, Inkling 2 have readers of their own); heads that
  aren't 128 or taps that aren't 4; more than 4 value heads a key head; shared memory refused. A layer whose rows don't lie on
  16 bytes, or whose packets don't fit `cvp` and `ctlp`, runs the old way and says so once
  (`second version not used for layer N ..., the old kernels run:`); the counter line counts such layers.
- `engine: prompts: dense products on tiles with their own scales asked for, not used:` a card before RTX 30; shared memory
  refused; no dense matrix of a type they take; no room on the card.
- `engine: prompts: streams as BF16 asked for, not used:` now also when the streamed Q8_0 kernel is off, the up+gate kernel
  is off, the card is older than RTX 30, a kernel's shared memory is refused, the engine reads no prompts at once, or an
  earlier error of the load stands.
- In an AMD build and in the emulator: `engine: prompts: TIERLM_Q4X_PREFILL_BF16 (or _GDN2, _I8) asked for, not used: this
  build has no kernels for it (NVIDIA builds only)`. Compiled, not run.

Choices made here:
- **Bulk copies: yes** (`=1`). `TIERLM_Q4X_MEM_LOG=1` (a line added: `engine memory: N MB free, after a prompt read at once`):
  1,301 MB free after a prompt with the switch off, with bulk copies and with 16-byte copies alike. The driver set nothing
  aside for it here. Bulk is the faster: the scan 8.77 against 9.68 ms a piece; whole prompts 8,028 against 8,001 at 4,096
  tokens and 7,742 against 7,694 at 16,384 (the 16-byte side: one start).
- **32 value rows a scan block**, not `gdn2_rows`' 64 for this card: the scan 8.77 ms a piece against 9.99 with 64 (`prof-r64`).
- **The exact maximum every 2nd chunk** (`TLM_G2_FRESH` as delivered) and the fast silu: no loss showed, so the cautious
  settings (`TLM_G2_FRESH=1`, `-DTLM_G2_EXACT`) were not built.
- **Which types take the new products:** those `gemm_i8` takes, less the formats whose scale changes every 16 numbers (Q6_K,
  Q3_K: they stay on `k_gemm_u8`, as the kernel's README advises). Pieces of a row (`parts > 1`: short prompts, the mixers'
  down product), grouped expert products and prompts under 192 tokens stay on the old kernels, as with `=1`.
- **`=3` uses `Q8SUM` only where the streamed Q8_0 kernel would have run** (Q8_0 rows on 16 bytes, the kernel on). Elsewhere
  it is `=2`.
- The packets lie in `cvp` and the records in `ctlp`, as the DeltaNet README says; nothing new is allocated for `GDN2`.
  `I8=2` takes the same 52 MB as `=1` (with a type that has an offset it would take 176 / 144 of the inputs' part).

## A. The two faults of the BF16 path

1. **Memory not given back.** `~Impl` now frees `bf_wi`. `bf_setup`'s error path frees it too, and `bf_setup` no longer runs
   (and so no longer clears `err`) when an earlier error of the load stands: it says "not used: an error earlier in the load".
   Proof, the checker's `check-mixers/leak.py` (one server; load, a prompt, unload, three times; the whole card's used memory
   after each unload):

   | | before any load | after each unload |
   |---|---|---|
   | the checker's run, before the fix (`check-mixers/README.md`) | | 702, 708, 714 MiB |
   | `TIERLM_Q4X_PREFILL_BF16=1` (`leak-on.out`) | 690 | **698, 698, 698** |
   | all four switches (`leak-all.out`) | 688 | **696, 696, 696** |

   Three loads said "the streams as BF16" in each. `bf_setup`'s error path itself was not made to fail: read only.
2. **The silent switch.** `sil-upgate.out` (`TIERLM_Q4X_PREFILL_BF16=1 TIERLM_Q4X_HC_UPGATE=0`):
   `engine: prompts: streams as BF16 asked for, not used: it needs the mixers' up+gate kernel (TIERLM_Q4X_HC_UPGATE=0, or the card refused its shared memory)`.
   `sil-q8.out` (`... TIERLM_Q4X_PREFILL_Q8=0`): `... not used: it needs the streamed Q8_0 kernel (TIERLM_Q4X_PREFILL_Q8=0, or the card refused its shared memory)`.
   The other cases (a refused kernel, an older card, an AMD build, no prompts at once) are written and were not run.

## Right: against word by word (`l-*.txt`, `acc.sh`, `pair.py`)

The next word's chances after prompts of 118 lengths (230 to 6,899 tokens), each side's distance from word by word
(`C:\dev\referee\qsa\step.txt`). One load each.

| | mean | median | 90% | max | same first word | minus off (standard error) | nearer than off at |
|---|---|---|---|---|---|---|---|
| off (the same bytes as the earlier agents' `l-off.txt`) | 0.0109 | 0.0015 | 0.0339 | 0.219 | 112 of 118 | | |
| `GDN2=1` | 0.0090 | 0.0018 | 0.0305 | 0.087 | 113 | -0.0019 (0.0016) | 58 of 118 |
| `TIERLM_Q4X_GDN_TC=2` alone (exists already; the cheap comparison) | 0.0092 | 0.0015 | 0.0299 | 0.110 | 115 | -0.0017 (0.0019) | 60 |
| `I8=2` | 0.0103 | 0.0021 | 0.0303 | 0.197 | 116 | -0.0006 (0.0021) | 58 |
| `I8=3` | the same bytes as off | | | | 112 | 0 | |
| **all four** | **0.0081** | 0.0018 | 0.0254 | 0.114 | 115 | -0.0028 (0.0018) | 58 |
| `TIERLM_Q4X_PREFILL_Q8=0` (the old plain kernel for Q8_0; for the check below) | 0.0084 | 0.0028 | 0.0279 | 0.104 | 115 | -0.0025 (0.0019) | 60 |

No loss of accuracy shown for either switch or for all four together, and no gain either: every difference is inside two
standard errors. The medians are a little higher with each (0.0015 to 0.0018 or 0.0021), as the earlier agents saw with
their switches.

## Right: the whole-number products, bit for bit

Which products take the new kernel in Qwen4 NVFP4 (its 569 BF16 matrices are read as Q8_0 by the engine, so all are Q8_0,
one scale a block): DeltaNet in (8,192 rows of 2,048), DeltaNet gate, DeltaNet out, attention q, k, v and out, the shared
expert's gate, up and down. 250 products a 4,096-token piece. Not: the mixers (their own kernels and pieces of a row), the
n-gram rows, the indexer and the router (floats), the experts (NVFP4).

The kernel's claim is "the old kernels' bits": `k_gemm`'s and `k_gemm_u8`'s by default, `k_gemm_q8`'s with `Q8SUM`. The
engine's old kernel for Q8_0 is the streamed one (`k_gemm_q8`), whose two multiplications come in another order. So:

| Check | Result |
|---|---|
| Qwen4, off against `=3`, 118 lengths (`l-off.txt`, `l-i8o3.txt`) | **the same bytes** |
| Qwen4, off against `=2` | not the same bytes, and not expected to be (the other order of the sums). 0.0116 apart on average: see "Not explained" |
| Qwen4, `TIERLM_Q4X_PREFILL_Q8=0` against `TIERLM_Q4X_PREFILL_Q8=0` with `=2` (the old kernel is then `k_gemm`), 118 lengths (`l-q0.txt`, `l-q0i2.txt`) | **the same bytes**: `=2` is `k_gemm`'s sums to the last bit, in the engine |
| Llama 3.2 3B Q8_0 (`C:\dev\models`, 128K, f16), `=0` against `=3`: every logit after a 3,000-token prompt read as two pieces (128,256 numbers, printed to 6 digits), and the 100 likeliest words at 30 lengths from 193 to 3,006 (`ident.sh`) | **the same bytes**, both files |
| Llama, `=0` against `=2`, and against `=1` | not the same bytes (as expected) |
| Llama, `PREFILL_Q8=0` against `PREFILL_Q8=0` with `=2` | **the same bytes**, both files |
| OLMoE 1B-7B Q4_K_M (128K, f16), off against `=2`, the 100 likeliest words at 30 lengths: the tiles with a scale and an offset (Q4_K attention rows; 1,232 products) | **the same bytes** |

In Llama the new kernel takes attention q, k, v, out and the feed-forward gate, up and down: 196 products a 2,048-token piece
(`[prefill] ... 196 in the streamed Q8_0 kernel's order` with `=3`).

Llama against the exact answer (`C:\dev\referee\i8-families\w\exact-llama.bin`, the i8-families tester's; `kl.py` of that
folder; 30 lengths): off 0.00024, **`=2` 0.00024**, `=1` 0.00051. `=2` minus off +0.00000 (standard error 0.00005); `=1`
minus off +0.00027 (0.00011). So in the engine `=2` is as exact as the old kernels where `=1` is twice as far, as its builder said.

## Stage times of a 4,096-token piece (`prof-*.err`, `summ.py prof 2 ...`; `TIERLM_Q4X_PREFILL_PROF=2`, the timer slows the whole a little)

One start each; the repeat read of a 4,096-token prompt. ms for the piece, all 40 layers (30 DeltaNet, 10 attention).

| Stage, ms | off | `GDN2=1` | `GDN2=2` (16-byte copies) | `GDN_TC=2` | `I8=2` | `I8=3` | `I8=1` | all four |
|---|---|---|---|---|---|---|---|---|
| mix norm, down, z, up+gate | 88.5 | 92.4 | 89.1 | 88.0 | 88.5 | | | 67.0 |
| DeltaNet in (products) | 45.5 | 45.8 | 45.6 | 45.8 | 31.8 | 41.3 | 27.8 | 32.0 |
| gdn conv | 11.0 | 0.5 (the state alone) | 0.4 | 11.1 | 11.1 | 11.0 | 11.1 | 0.5 |
| gdn prep (with the unit norm when off) | 23.5 | 9.0 | 9.0 | 23.5 | 23.5 | 23.3 | 23.4 | 8.9 |
| gdn scan | 20.0 | 8.8 | 9.7 | 11.4 | 20.3 | 19.9 | 20.0 | 8.8 |
| gdn norm | 6.5 | 5.8 | 5.8 | 6.5 | 6.5 | 6.4 | 6.5 | 5.9 |
| **DeltaNet without its products** | **60.9** | **24.0** | 24.9 | 52.4 | 61.3 | 60.7 | 61.0 | **24.1** |
| products out (DeltaNet out, attention out) | 21.4 | 21.5 | 21.5 | 21.4 | 14.8 | 19.0 | 12.8 | 14.8 |
| attention q, k, v | 11.3 | 11.4 | 11.4 | 11.3 | 7.9 | 10.3 | 7.0 | 8.0 |
| shared expert (its three products and more) | 11.3 | 11.7 | 11.4 | 11.3 | 10.3 | 12.7 | 10.4 | 10.7 |
| attention in, choice, union, core, gate row | 40.7 | 41.2 | 40.8 | 41.1 | 40.6 | | | 24.5 |
| experts (from RAM) | 201.6 | 200.6 | 201.9 | 202.0 | 202.1 | | | 200.9 |
| **whole piece** | **525.5** | **495.4** | 491.4 | 517.2 | **501.2** | 518.1 | 500.5 | **428.4** |
| tok/s of that read, timer on | 7,375 | 7,786 | 7,817 | 7,492 | 7,683 | | | 8,895 |

- DeltaNet without its products: 60.9 to 24.0 ms. The kernels alone had said 59.5 to about 23 (`../deltanet/README.md`).
- The dense products that take the new kernel: 89.5 ms (in, out, q k v, shared) to 64.8 with `=2`, 58.0 with `=1`. So `=2`
  keeps about 78% of what `=1` gains, as its builder measured on the kernels alone (76 to 87% for Q8_0).
- `GDN_TC=2` alone takes the scan from 20.0 to 11.4 ms and nothing else.
- With `GDN2=1` the mixers read 4 ms slower in this one start (92.4 against 88.5) and not with `GDN2=2` or with all four:
  one start, not looked into.
- Blank cells: not read off (`summ.py` prints them).

## Whole prompts (`base.sh`; one load each, three repeat reads; tok/s)

| | off, start 1 | on, start 1 | on, start 2 | off, start 2 | off to on |
|---|---|---|---|---|---|
| `GDN2=1`, 4,096 tokens (`b-*`) | 7,486 7,500 7,482 | 8,003 8,024 8,034 | 8,053 8,018 8,036 | 7,457 7,441 7,478 | 7,474 to 8,028, **+7.4%** |
| `GDN2=1`, 16,384 | 7,232 7,220 7,223 | 7,738 7,730 7,746 | 7,754 7,742 7,739 | 7,234 7,227 7,213 | 7,225 to 7,742, **+7.2%** |
| `I8=2`, 4,096 (`c-*`) | 7,441 7,432 7,484 | 7,813 7,838 7,850 | 7,821 7,794 7,820 | 7,450 7,441 7,443 | 7,448 to 7,823, **+5.0%** |
| `I8=2`, 16,384 | 7,215 7,199 7,207 | 7,548 7,519 7,536 | 7,509 7,519 7,521 | 7,218 7,210 7,206 | 7,209 to 7,525, **+4.4%** |
| **all four**, 4,096 (`a-*`) | 7,468 7,498 7,500 | 9,170 9,148 9,197 | 9,162 9,163 9,200 | 7,488 7,489 7,511 | 7,492 to 9,173, **+22.4%** |
| **all four**, 16,384 | 7,233 7,217 7,221 | 8,888 8,887 8,872 | 8,889 8,879 8,868 | 7,230 7,226 7,226 | 7,226 to 8,880, **+22.9%** |
| **all four**, 65,536 | 6,894 6,894 6,895 | 8,375 8,380 8,356 | 8,376 8,380 8,373 | 6,889 6,885 6,882 | 6,890 to 8,373, **+21.5%** |

One start each, against the `b-*` off starts: `TIERLM_Q4X_GDN_TC=2` alone 7,531 7,529 7,576 and 7,334 7,318 7,317 (+1.0% and
+1.4%); `GDN2=2` 8,016 8,000 7,987 and 7,703 7,694 7,686 (+7.1% and +6.5%).

The 65,536-token text is the attention agent's `ids80k.txt` (the 40,976-token test text twice over), so its second half
repeats the first; its first 16,384 tokens are the other rows' text. The four parts add up: the earlier agents measured
+4.7 to 5.8% for the BF16 streams and +3.3 to 3.6% for `ATTN2=2`; with +7.3% and +4.7% here that is about +22% (an estimate), as measured.

**Llama 3.2 3B Q8_0, all on the card, 128K, f16** (`dense.sh`; order off, `=1`, `=2`, `=2`, `=1`, off; three repeat reads a start; the
model reads prompts 2,048 tokens at a time):

| tok/s | off | `=1` | `=2` | `=2` | `=1` | off | off to `=1` | off to `=2` |
|---|---|---|---|---|---|---|---|---|
| 2,048 tokens | 17,304 17,083 17,291 | 23,940 23,750 23,710 | 22,236 22,153 22,167 | 22,276 22,319 22,326 | 23,683 23,793 23,607 | 17,031 17,327 17,204 | 17,207 to 23,747, +38.0% | 17,207 to 22,246, **+29.3%** |
| 16,384 tokens | 11,979 11,971 11,983 | 14,806 14,806 14,803 | 14,127 14,108 14,150 | 14,164 14,157 14,122 | 14,799 14,839 14,800 | 11,957 11,977 11,978 | 11,974 to 14,809, +23.7% | 11,974 to 14,138, **+18.1%** |

So on a dense model `=2` keeps about three quarters of `=1`'s gain and none of its loss of accuracy.

## The real server, everything on (`srv.sh` with the checker's `check-mixers/chat.py`; `chat-*.out`)

`tierlm-server` of the same build, loaded as the checker loads it (128K, f16, DFlash 4, lookup 4, busiest experts in VRAM and
following, thinking off, greedy). Order: off, on, on, off. The server's log had the four load lines with the switches on.

**Continued chats** (four a start: a text of 3,500 to 6,000 tokens with a hidden code and its answer; a second text of 2,600 to
7,800 tokens with a second code in the same chat, both codes asked for; a 21-token question; a sentence about the second text):
on 4 of 4 and 4 of 4, off 4 of 4 and 4 of 4. The second prompts reused the first ones' memory (for example
`13772 tokens (7776 new, 5996 reused)`), so DeltaNet's memory and the convolution's state carried over from one prompt to the
next on the new path. The sentences about the second text were read: all four name what the text is about (speculative
decoding; the engine's changelog of VRAM and RAM work), on and off. The chats' prompts: 4,950 new tokens at 4,164 and 4,178
tok/s off, 4,600 and 4,681 on; 7,776 new tokens at 5,012 and 5,044 off, 5,800 and 5,807 on.

**Replies right after a prompt** (a new chat each, a prompt of about 1,000 tokens, code, 400 tokens; one warm-up reply, then 12):

| | tok/s, the 12 replies | mean | ms a check | words a check |
|---|---|---|---|---|
| off, start 1 | 222.0 263.4 244.0 225.2 252.2 268.8 219.7 271.7 230.9 240.8 259.1 289.1 | 248.9 | 15.36 | 3.83 |
| on, start 1 | 212.3 268.1 230.2 238.8 271.9 335.3 252.4 310.0 254.4 271.7 271.3 333.0 | 270.8 | 16.85 | 4.58 |
| on, start 2 | 231.1 284.5 249.1 258.0 291.6 338.5 256.8 316.0 265.5 256.5 284.7 364.7 | 283.1 | 16.57 | 4.71 |
| off, start 2 | 241.0 272.4 251.2 249.8 276.5 279.1 244.8 293.1 255.2 256.6 276.1 308.3 | 267.0 | 15.92 | 4.26 |

Off 258.0, on 277.0 tok/s: replies are not slower with the switches on. I do not claim they are faster: the two off starts
are 7% apart from each other, the texts differ, and with the switches on a check took more words (4.65 against 4.05) and
more time (16.7 against 15.6 ms). Whether a check of the same width costs the same was not measured. The experts' places were
the same in both (3,689 of 10,240 in VRAM); the card had 58 MB less free after the load with the switches on (2,363
against 2,421 MB: the products' tiles and the BF16 rows).

**Two conversations at once** (`conn-all.out`; texts of about 1,100 tokens, so both prompts are read in one pass: the log says
`several conversations' prompts are read in one pass`), everything on: 8 of 8 codes.

## Compiles

- `scripts\check-cards.bat nvidia`: `check-cards: NVIDIA ok (sm_75, 86, 89, 120)` (`check-cards.txt`). Run before the timings,
  with the code as it stands.
- `scripts\check-cards.bat amd`: `check-cards: AMD engine ok (gfx1010;gfx1012;gfx1030;gfx1031;gfx1032;gfx1034;gfx1100;gfx1101;gfx1102;gfx1200;gfx1201)` and
  `check-cards: AMD app ok (gfx1201)` (`check-cards.txt`). Run at the end, with the code as it stands.

Compiled only: nothing ran on an older NVIDIA card or on an AMD card.

## Not tested

- The 5090; RTX 20 to 40 (compiled; on RTX 30 and 40 both switches would run with 16-byte copies: never run); AMD and the
  emulator (the switches are compiled out and say so: not run).
- `GDN2` with any model but Qwen4 NVFP4. Qwen3.6, Flash-Next and Qwen3-Next use this DeltaNet reader and would take the
  switch: not run. Key heads other than 16, value heads other than 32, value heads that aren't grouped.
- `GDN2`'s refusals and its fall back to the old kernels for a layer (written, never entered: the counter said 0 layers the old way in every run).
- `I8=2` with weights that have an offset or two scales a block (Q4_K, Q5_K, Q4_1, Q5_1): one check only, added at the end (`ident2.sh`, `id2-*`):
  OLMoE 1B-7B Q4_K_M (128K, f16), the 100 likeliest words at 30 lengths, off against `=2`: **the same bytes**, with 1,232
  products on the scale-and-offset tiles (attention q, k, v, out where they are Q4_K; its Q6_K rows and its experts stay on the
  old kernels). `=1` differs from off there. No speed, no other model, no Q5_K, Q4_1 or Q5_1 (the kernel's own test covers them, not the engine).
- `I8=2` and `=3` with a RAM pool or the SSD, with pictures, in the release build (all weight types: compiled by `check-cards` only).
- Exactness past 6,899 tokens (speed only at 16,384 and 65,536); prompts past 65,536 tokens; a card held to 8 GB; q8_0 context memory.
- The chat page; thinking on; sampled replies; tool calls; more than two conversations; a chat past 14,000 tokens.
- Reply speed at equal words a check (see the server part).
- `bf_setup`'s error path and the BF16 refusals other than the two run.
- The cautious DeltaNet settings (`TLM_G2_FRESH=1`, `-DTLM_G2_EXACT`): not needed, not built.
- The quick build is not the release build: one card's code, few weight types.

## Not explained

- **Off and `=2` are 0.0116 apart on Qwen4** (the distance between the two outputs, 118 lengths), although `=2` differs from the
  old streamed kernel only in the order of two multiplications (about 1e-7 of a sum), and although `=2` is `k_gemm`'s bits
  exactly (the check above). The same size as the distance any other rounding makes here (BF16 streams, `=1`, `GDN2`: about
  0.010), and as the reader's own distance from word by word. My reading, not shown: the model's inputs are rounded to 8 bits
  and its experts are chosen, so the smallest difference flips some rounding or choice and grows to that size. With Llama the
  same change moves the answer by 0.0001 or less. It means that on this model the 118-length test cannot tell a 1e-7 change
  from a 1e-2 one: it shows "no worse than the other roundings", not "exact". The bit-for-bit checks are what show exactness.
- With `Q8=0` (the old plain kernel) Qwen4 reads 0.0084 from word by word against 0.0109 with the streamed kernel: inside
  two standard errors, the same remark.
- The mixers 4 ms slower in the one `GDN2=1` stage-time start.
- ms a check 7% higher with the switches on in the server, at 15% more words a check.

## Slips

- `pgrep` does not exist in this shell: a script that was to wait for the first queue started a second one beside it. Seen
  within the minute and stopped while it still waited for the card (it never held it). One job on the card at a time throughout.
- The first queue asked for the card once per run (one load); the other agent's turns were a quarter of an hour, so from
  7:41 a job of mine is several runs under one lock, about a quarter of an hour too. The 20 seconds after each job and the
  one-second wait were kept throughout.
- Two runs' small `.out` files (the scripts' summaries of `acc off` and `ident q0`) were overwritten by later runs with the same
  tag (`ident off`, `acc q0`). Their data files (`l-off.txt`, `id-q0.*`) have different names and are whole.

## Files

Scripts: `lock.sh NAME CMD...` (the card's lock), `q.sh NAME "JOB"...` and `runs.sh` (jobs one after another; a job is runs
joined by ` + `), `q4.sh`, `q5.sh` (the queues as they ran), `eb.sh TAG` (the quick build, copied to `bin`), `cc.sh nvidia|amd`,
`base.sh TAG [ENV=V...]` (`LENS`, `REPS`, `IDS`), `acc.sh TAG [ENV=V...]`, `pair.py`, `ident.sh`, `ident2.sh`, `dense.sh` (the dense
models), `srv.sh TAG leak|chat [ENV=V...]` (the checker's server tests), `summ.py prof PIECE TAG... | times TAG...`.
Logs: `q-*.log` (when each run ended), `*.out` (each run's summary), `*.err` (the programs' own logs), `l-*.txt` (the 118
lengths), `id-*.top.txt` and `id2-*.top.txt` (the dense models' 30 lengths), `check-cards.txt`. The six files of Llama's
128,256 logits (1 MB each) stayed in `C:\dev\referee\integ2` with the server logs and the build log.
