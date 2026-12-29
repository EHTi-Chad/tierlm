# The mixers on BF16 streams (part 1 of `rebuild/plan/prefill-teams.md`)

Dec 28 to 29, 2026, the 5080 PC (RTX 5080 16 GB, 31 GB RAM), code of `47c8897` plus this part's changes (not committed by this agent).
Qwen4-35B-A3B NVFP4, 128K, f16, no guessing, experts partly in RAM (their places the same for every start, `note-nv-base.txt`).
Quick build (`dev.bat`), copied to `C:\dev\referee\mixers\bin`. Everything here is measured unless it says estimate.

**The switch: `TIERLM_Q4X_PREFILL_BF16=1` turns it on. It is OFF by default.** The log lines that prove it ran:
`engine: prompts: the streams as BF16, the inject rows' products in the mixers' norm (TIERLM_Q4X_PREFILL_BF16; 5.3 MB on the card)` at load,
`engine: prompts: the mixers run on BF16 streams (4096 tokens, 1024 at a time)` at the first prompt, and with `TIERLM_Q4X_PREFILL_PROF=2`
`[prefill] 80 mixers so far on BF16 streams` after each piece. If it can't be used, the load says `streams as BF16 asked for, not used:` and why.

## What it is

A prompt's four hidden streams are kept as 16-bit numbers (BF16: the upper half of a float) instead of floats while the prompt is read.
- The mixer's norm kernel (`k_pf_hc16_norm`) moves half the memory. It also works out the four inject rows' products itself, so the
  down product has 256 rows (two full tiles) instead of 260.
- The up+gate kernel (`k_pf_hc_upgate<RUNS, true>`) fetches the streams' numbers with background copies into a buffer it has free anyway.
- The embedding, the settle step and the n-gram gate and convolution have BF16 versions. At a prompt's end the streams are made floats
  again in place, so the last mixer, the output head and the drafters see what they did before.

Files: `engine/kernels/prefill_hc16.cuh` (new), `engine/kernels/prefill_hc.cuh` (the up+gate kernel's BF16 variant; the old path's code
is unchanged), `engine/families/qwen4exp/q4x_pf16.cuh` (new: the n-gram kernels on BF16), `engine/families/qwen4exp/q4x_engine.cu`
(`bf_setup`, `bf_widen`, `pf_mixer16_part`, branches in `pf_mixer`, `pf_settle`, `pf_inputs`, the n-gram step), the standalone test
`engine/kernels/tests/hc16_gpu.cu` and `.bat`.

## 1. Before building: what holds the norm kernel back (`kernel-alone/run1.txt`, the same in runs 3 to 7)

The float norm kernel alone, made-up numbers in Qwen4's shape, ms for one mixer over 4,096 columns:

| | ms |
|---|---|
| as it is (with the previous block's output to add) | 0.401 to 0.406 |
| loads and stores only, no arithmetic | 0.408 |
| arithmetic and 8-bit stores, no loads | 0.162 |
| loads alone | 0.197 |
| nothing to add | 0.189 |

Without its arithmetic it is no faster: **memory traffic is what holds it back** (it moves 0.35 GB a mixer, about 880 GB/s).

## 2. The kernels alone, BF16 against floats (`kernel-alone/run7.txt`, the last; ms a mixer of 4,096 columns in slices of 1,024)

| Stage | floats | BF16 |
|---|---|---|
| norm (with the inject rows' products on the BF16 side) | 0.406 | 0.202 |
| down product | 0.245 (260 rows) | 0.173 (256 rows) |
| z | 0.029 | 0.030 |
| up + gate | 0.39 to 0.43 | 0.297 |
| a whole mixer, in turns | 0.987 0.991 0.989 | 0.724 0.723 0.723 |
| x 80 mixers = a piece | 79.0 | 57.8 |

Right against an exact (double) computation on 7 tokens with 96 KB of shared memory poisoned before each kernel: the streams' bits as
fma + round (0 others), 0 wrong block sums, codes within 0.500 steps, norm factor off 7e-8, inject parts off 3e-7, down product 1e-7,
output 8e-8. The float and BF16 mixers differ by 0.0025 of the output's size: that is the rounding of the streams to 16 bits.

Earlier runs, slower ways included:
- run1 to run3: norm with the inject products 0.272 to 0.274 (inject rows as floats, a division and `roundf` a number); whole mixer 0.82.
  run2 is a repeat of run1 by mistake (a failed compile left the old test program; `t.sh` now checks). run3's "streams not read" probe was wrong (a slow modulo).
- run4, run5: inject rows as BF16, one reciprocal, `__float2int_rn`: norm 0.202, whole mixer 0.746.
- run5, slice sizes (floats / BF16): 256 columns 1.214 / 1.020; 512: 1.029 / 0.835; 1,024: 0.98 / 0.746; 2,048: 1.033 / 0.737. 1,024 stays.
- up+gate with the streams read a number at a time: 0.362 to 0.364. With 35 KB more shared memory for them: refused by the card
  (about 99 KB a block is its limit). With background copies into a freed stage buffer: 0.297 to 0.301 (run6, run7).
- up+gate taken apart (BF16, run4 and run6): streams not read 0.280, no gates 0.322, output not written 0.282, no tile products 0.239,
  product alone 0.179, an empty block 0.049.

## 3. In the engine: stage times of a 4,096-token piece (`prof-off.err`, `prof-on.err`; `TIERLM_Q4X_PREFILL_PROF=2`, the timer slows the whole a little)

| Stage, ms | off | on |
|---|---|---|
| mix norm | 30.4 to 30.5 | 17.9 to 18.2 |
| mix down | 24.8 | 16.6 to 16.9 |
| mix z | 4.5 to 4.9 | 3.7 to 4.3 |
| mix up+gate | 29.9 | 25.8 to 26.1 |
| the four | about 90 | about 64.5 |
| whole piece (experts about 200 of it, from RAM) | 529 to 530 | 502 to 504 |

Up+gate gains less in the engine (4 ms) than alone (about 8): not explained.

## 4. Right in the engine (`l-off.txt`, `l-on.txt`, `acc.sh`, `pair.py`)

The next word's chances after prompts of 118 lengths (230 to 6,899 tokens), each side's distance from word by word (`C:\dev\referee\qsa\step.txt`):

| | mean | median | 90% | max | same first word as word by word |
|---|---|---|---|---|---|
| off | 0.0109 | 0.0015 | 0.0339 | 0.219 | 112 of 118 |
| on | 0.0087 | 0.0018 | 0.0295 | 0.078 | 115 of 118 |

On minus off: -0.0022 (standard error 0.0015); on is nearer at 55 of 118. No loss of accuracy shown; no gain shown either.

## 5. Whole prompts (`base.sh`; one load each, order off, on, on, off; the three repeat reads of each)

| tok/s | off, start 1 | on, start 1 | on, start 2 | off, start 2 |
|---|---|---|---|---|
| 4,096 tokens | 7,476 7,460 7,472 | 7,747 7,701 7,715 | 7,835 7,832 7,837 | 7,446 7,452 7,435 |
| 16,384 tokens | 7,219 7,218 7,219 | 7,538 7,543 7,532 | 7,544 7,530 7,540 | 7,203 7,194 7,202 |

About 4% (4,096: 7,457 to 7,778; 16,384: 7,209 to 7,538). The mixers lose 25 of their 90 ms, but on this card the experts from RAM are
200 of a piece's 530 ms, so the whole moves little. With every expert in VRAM (the 5090) the share would be larger: an estimate, not run.

**With `TIERLM_Q4X_PREFILL_I8=1` as well, one start each, speed only (`i8.err`, `i8bf.err`):** I8 alone 7,922 7,897 7,914 at 4,096 and
7,668 7,656 7,655 at 16,384; both switches 8,314 8,343 8,296 and 8,006 8,010 8,002. So the two add up: 7,457 to about 8,318 (+11.5%) and
7,209 to about 8,006 (+11%). The accuracy of the two together was not run.

## 6. The real server (`codes.py`)

`tierlm-server.exe` of the same build, 128K, f16, DFlash 4, lookup 4, busiest experts in VRAM and following, thinking off; one start each
(`base-and-codes.txt`). A code hidden in 12 texts of about 10,600 tokens and in 6 short ones, greedy; then two 500-token code replies, sampled.

| | codes found, long / short | the 12 long prompts, tok/s (in the order asked) | their mean | replies, tok/s |
|---|---|---|---|---|
| on | 12 of 12 / 6 of 6 | 3715 3900 5845 5948 6183 6367 6401 6482 6629 6936 7737 7965 | 6,176 | 208.3, 292.8 |
| off | 12 of 12 / 6 of 6 | 3664 3844 5643 5780 5970 6153 6169 6251 6386 6673 7367 7611 | 5,959 | 195.4, 304.9 |

The server's log had both proof lines with the switch on. Prompts 3.6% faster, every one of the 12. The replies are one sample each,
different texts: they show only that replies after a BF16 prompt are sound (the drafter reads the streams the prompt leaves), not a speed.

## Not tested

Any model but Qwen4 NVFP4 (the switch refuses other families and other stream shapes, and says so); the 5090; RTX 20 to 40 and AMD (the
BF16 kernels are compiled out on AMD and for the CPU emulator, where the switch does nothing); the release build; the chat page; pictures;
several connections; a KV type but f16; a RAM pool or the SSD; prompts past 16,384 tokens; exactness past 6,899 tokens; the accuracy
together with `TIERLM_Q4X_PREFILL_I8=1` (speed only); a mixer whose inject rows are a matrix of their own (code written for it, no such file run).

**Compiles for every card** with the working tree as it stood at 1:35 to 2:07 AM (the other teams' uncommitted files in it): `check-cards.bat nvidia`
ok (sm_75, 86, 89, 120), `check-cards.bat amd` ok (11 targets, and the whole app for gfx1201) (`check-cards.txt`). Compiled only.

## Left, in the order I would take it

1. The shared expert's sum made inside the norm kernel's read (Basalt's COMB), instead of written to memory and added: needs the expert team's
   output layout; about 2.5 ms a piece by arithmetic (estimate).
2. The mixers' down and up products on whole numbers (`gemm_i8.cuh` style). That kernel takes one piece only today, and the mixers' down
   product has too few blocks then: it needs a pieces option there (part 5's file, not edited here).
3. The block outputs (`pf_owed`: DeltaNet's, the attention's, the experts') as BF16 too: the norm kernel still reads them as floats, 8 KB a token.
4. Why up+gate gains half in the engine of what it gains alone.

## Scripts

`lock.sh NAME CMD...` (the card's lock), `t.sh TAG` (the standalone test), `eb.sh TAG` (the quick engine build, copied to `bin`),
`base.sh TAG [ENV=V...]`, `acc.sh TAG [ENV=V...]`, `pair.py`, `codes.py WORK EXE [ENV=V...]`.

A slip to know of: once a stopped job of mine left the lock behind (its owner line said `mixers`); I removed it by hand after checking
that no program of mine was on the card.
