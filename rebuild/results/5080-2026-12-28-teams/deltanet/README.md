# DeltaNet in the prompt reader, second version (part 2 of `rebuild/plan/prefill-teams.md`)

Dec 28 to 29, 2026, the 5080 PC (RTX 5080, 84 SMs, 64 MB L2). **Kernels alone, on made-up numbers of Qwen4-35B-A3B's shape**
(16 key heads, 32 value heads of 128, a token's row 12,288 floats, 4 convolution taps, 30 DeltaNet layers of 41 blocks: read from
the NVFP4 file's header with `gguf_keys.py`). **Nothing here ran in the engine or on a model**: the engine was another agent's to
edit. Times are ms for one layer and 4,096 tokens, best of 3 rounds of 20; in brackets x30, the model's DeltaNet layers, which is
what the engine's stage timer shows for a 4,096-token piece.

## The result

| DeltaNet without its two products, 4,096 tokens | one layer | x30 |
|---|---|---|
| today (conv, unit, prep, scan, norm; `stages.txt` of `5080-2026-12-28-prefill`: 61 ms) | 1.98 | 59.5 |
| today with `TIERLM_Q4X_GDN_TC=2` (exists, never tested for accuracy as far as the notes show) | 1.70 | 51.0 |
| **new (`prefill_gdn2.cuh`: prep, scan, norm), 32 value rows a block** (measured with the scan's exact maximum every 4th chunk; delivered with every 2nd, estimated 0.01 ms more: see "How it is known to be right") | **0.760** | **22.8** |

Measured, old and new in turns, three times, in two runs hours apart (`logs/new4.txt`, `logs/new5.txt`). Right against the plain recurrence worked out in double precision, in
ten cases from 1 to 4,096 tokens (below). What it would do to whole-prompt tok/s is an **estimate**: about 37 ms less of a
4,096-token piece's roughly 540 ms on this card (`stages.txt`), so 6 to 7%; more on the 5090, where experts don't come from RAM.

## Files

| File | What |
|---|---|
| `engine/kernels/prefill_gdn2.cuh` | the new kernels: `k_pf_gdn2_prep`, `k_pf_gdn2_scan<ST, RB, BULK>`, `k_pf_gdn2_norm`, `PfGdn2Args`, `gdn2_ok`, `gdn2_smem`, `gdn2_rows`, `gdn2_slice` |
| `engine/kernels/tests/gdn2_gpu.cu`, `gdn2_gpu.bat` | the test: right (part 1), then times (part 2). `gdn2_gpu.bat OUTDIR [tokens repeats seed]`; `build` as the 2nd word compiles only |
| here: `gdn_old_gpu.cu` | the first measurement: today's kernels, each alone, with and without memory traffic, and plain copies of the same bytes |
| here: `build.bat`, `card.sh`, `abl.sh`, `fresh.sh`, `sass.bat`, `archs.bat` + `archs_tu.cu`, `gguf_keys.py` | compile one test; run one job under the card lock; the timing-only variants; the instruction listing; the header compiled for sm_75, 86, 89, 120; a GGUF header's keys |
| here: `prefill_gdn2_v1_with_ablation_hooks.cuh.txt` | the first version of the header with its timing switches (`TLM_G2_ABL`), kept to repeat `abl1` and `abl2` |
| here: `logs/` | every run's output, named as below |

No file of anybody else's was changed; no old kernel's signature changed.

## What Basalt does otherwise, stage by stage

Read: `C:\dev\referee\basalt-src\src\src\kernels\cuda\gdn_prompt.cu` and its driver `...\models\qwen4exp\prefill\gdn.cpp`. Learned
from, not copied: our kernels below are built on `gdn_tc.cuh`'s layout and written from scratch.

| Stage | Ours until now | Basalt | Worth (this card, 4,096 tokens, 30 layers) | In the new version |
|---|---|---|---|---|
| Inputs | f32 rows, 49 KB a token | BF16 rows, half the bytes | conv and norm wait for memory, so about half of their 11 + 6 ms: estimate 6 to 8 ms | no: the rows come from the product before, another agent's (part 1 of the plan, streams as BF16) |
| Convolution + silu | a kernel of its own writing 32 KB a token (`cvp`); measured: as slow as a plain copy of the same bytes (0.36 against 0.33 ms), so all memory | no kernel: q and k's inside the prepare kernel, v's inside the scan | 11 ms, measured | **yes**: gone as a stage |
| Norm of q, k to length 1 | a kernel of its own (3 ms) | inside prepare | 3 ms, measured | **yes** |
| k.k and q.k (the chunk's small tables) | once per VALUE head (32), by threads, in f32 | once per KEY head (16), on the tensor cores | most of prep's 19 ms: it is arithmetic (0.57 of 0.64 ms without memory traffic) | **yes** (two f16 parts, so 2^-22 exact where Basalt's single BF16 gives 2^-8) |
| The small solve | by rows, shared memory | by columns, in registers | part of the same 19 ms | **yes** |
| Chunk | 32 tokens | 16 tokens | a 16-token chunk fits one tensor-core tile: no second tile, half the tables | **yes** |
| What the scan reads | 32 KB a token of f32 q, k, v, packed to f16 inside the scan | ready BF16 packets, 8 KB a key head and chunk | the scan was pure arithmetic (0.664 of 0.666 ms): the packing, not the loading | **yes** |
| Scan products | every operand in two f16 parts (three products a term) | one BF16 product a term | 20 to 11.4 ms, measured (`GDN_TC=2`) | **yes** for M k, M q and the update; the solve and q.k keep two parts |
| Scales | ours: f16 needs a power-of-two scale, taken from the warp's largest number, 5 shuffles, three times a chunk; measured 0.075 of 0.35 ms | none: BF16 has f32's range | 2 ms | **our own way**: the scales come from bounds known before the numbers are (see the header), an exact maximum every 4th chunk only |
| Getting a chunk into shared memory | (old scan: every thread copies and packs) | one producer warp, an mbarrier ring, no block barrier | 0.08 of 0.35 ms was copies and barrier, measured | **partly**: one bulk copy a packet (sm_90+; 16-byte copies elsewhere), a ring of 2 to 4 stages; one barrier a chunk stays |
| Stripes | 64 value rows a block on this card, 32 on the 5090 | 8 to 64 by a cost model (530 ns a chunk alone on an SM, 912 for two blocks) | - | 32 rows measured faster than 64 here (0.283 against 0.326 ms) |
| Slices for the L2 cache | whole segment | slices sized to 30% of L2 | **nothing on this card, measured** (slices of 1,152: slower) | `gdn2_slice` exists, default: whole segment |
| o | f32, 16 KB a token | BF16 | the norm waits for memory (0.19 of which 0.10 arithmetic): estimate 2 ms | no (o's reader, the norm, is ours, so possible later) |
| Gated norm | block per (head, token), 128 threads | block per token, a warp per head | small | **yes**: a warp per (token, head), no shared memory, bit for bit the old result; 6.0 to 5.6 ms |
| silu | exact `expf` | fast exp | 0.07 of 0.42 ms in the scan, measured | **yes** (`ex2.approx`, 1e-6 relative; `-DTLM_G2_EXACT` for the exact one) |

Where we are now against Basalt's own cost model (an estimate from its constants, not a run of Basalt): its 530 to 912 ns a
16-token chunk and block means 0.14 to 0.23 ms a layer for the scan; ours 0.283 ms measured (0.240 with one block an SM). The scan is still the largest piece, and it is arithmetic.

## Every run, in order (logs in `logs/`)

| Log | What ran | Result |
|---|---|---|
| `old1.txt` (`gdn_old_gpu.cu`) | today's kernels, each alone; then with every token reading the same row (no memory traffic); plain copies of the same bytes | conv 0.362 [10.9] (0.224 without traffic; a plain copy of its bytes: 0.334, so it waits for memory); conv state 0.006; unit 0.102 [3.1] (0.056); prep 0.638 [19.1] (0.574: arithmetic); scan by threads 1.426; **scan today 0.666 [20.0] (0.664: all arithmetic)**; scan with f16 alone (`GDN_TC=2`) 0.379 [11.4]; with 32 rows a block 0.886 and 0.594 (slower here); norm 0.201 [6.0] (0.141; copy 0.165). The engine's stage times (11, 24 with unit, 20, 6) are reproduced |
| `new1.txt` | first version of the new kernels (scales from the warp's maximum, exact silu, v's rows staged) | all right in the 10 cases. prep 0.337 (0.195), scan 0.42, norm 0.186 (0.103). Layer: old 1.99 [59.8], new 0.946 [28.4]. 2, 3, 4 stages the same; slices of 1,152: 0.943, of 512: 1.025 (slower) |
| `new2.txt` | + fast silu, block size as a template | all right, the same errors. scan 0.348 (32 rows), 0.359 (64). Layer 0.875 to 0.88 [26.3]. With 16 or 8 of the 32 heads (one block an SM, as on a card with more SMs than blocks): old 0.439, old f16 alone 0.295, new 0.289 |
| `gdn2.sass` (in `C:\dev\referee\deltanet`, `sass.bat`) | the scan's instructions | 1,088, about 710 in the chunk loop: 116 FMUL, 55 FMNMX, 30 HMMA, 28 LDSM, 26 MOVM, 15 SHFL |
| `abl1.txt` (timing only, wrong results on purpose; `abl.sh`) | the scan with one part taken out each; full grid / one block an SM | as it was 0.348 / 0.290; no scales 0.273 / 0.208; no convolution 0.318 / 0.263; no ring, barrier, copies 0.265 / 0.207; single products in the solve 0.337 / 0.275; no M k, M q products 0.335 / 0.277; all of these out 0.140 / 0.084. So: scales and the per-chunk hand-off are the two large pieces, the tensor-core chains are small |
| `abl2.txt` | the same: no copies after the first two 0.286 / 0.233; no barrier 0.338 / 0.283; both 0.275 / 0.222; both and no scales 0.225 / 0.152 | the copies (every thread issuing 16-byte copies), not the barrier, cost the 0.06 |
| `new3.txt` | second version: scales from bounds, one bulk copy a packet, prep's front rewritten (a thread holds 16 numbers of one token), v's rows read straight from the card's memory | **WRONG** in every case past 1 token: my slip, the solve's column overwritten by its absolute values (for the new bound). Times of this wrong build: prep 0.294, scan 0.393 (32 rows; 0.250 without traffic): **reading v straight from memory holds the warps up**, slower than staging |
| `new4.txt` | the slip fixed; v's rows back through the ring (16-byte copies), packet and record by bulk copy | **all right in the 10 cases.** prep 0.290 [8.7] (0.214), scan 0.283 [8.5] with 32 rows, 0.326 with 64, 0.301 with 16-byte copies only; norm 0.187 [5.6]. **Layer: old 1.98 [59.5], old f16 alone 1.70 [51.0], new 0.760 [22.8]** (32 rows, 3 stages), 0.765 (2 stages), 0.807 (64 rows), 0.812 (slices of 1,152), 0.822 (16-byte copies only). One block an SM: old 0.439, old f16 alone 0.296, new 0.240 |
| `fresh1.txt` | the exact maximum taken every 1, 2, 8 chunks instead of 4 (`fresh.sh`) | did not run: the card was held by other agents for the 40 minutes the script waits |
| `new5.txt` (`final.sh`: `fresh.sh 1 2 8`, then the whole test; it waited 2.5 hours for the card) | the exact maximum of the memory every 1, 2, 8 chunks instead of 4; then the header with 4 again, after its last tidying | every 1 or 2 chunks: all right, o 1.55e-4, memory 2.90e-4 at 4,096 tokens (as the first version); **every 8: WRONG** (o 0.59: the bound runs away); their times were not printed (the script's filter cut them off). With 4: all right, the same numbers as `new4`: layer old 1.98 [59.5], new 0.760 [22.8] |
| `new6.txt` | the header as delivered (every 2nd chunk): the whole test again, for its times | **did not run**: the card was held by other agents for the 25 minutes the script waited (and for 2.5 hours before `new5`) |
| `archs.bat` (no card) | the header and one use of each kernel compiled for sm_75, 86, 89, 120 | all four compile, no warning from the header |

## How it is known to be right

`gdn2_gpu.cu`, part 1. The reference: the recurrence token by token in double precision on the processor, from the same raw rows
(convolution, silu, norm, gates, memory, output), then the gated norm and its 8-bit blocks. Cases: 1, 5, 16, 17 tokens; 37 + 91
(two segments, the convolution's state carried); 250; 250 in slices of 128; 600 + 424 in slices of 256; 4,096; 4,096 in slices of
1,024; memory made up or zero at the start. Before every kernel launch a kernel fills every block's shared memory with rubbish.
Compared: o, o over the last tenth of the tokens (does the error grow?), the 8-bit norm output (what the next product reads), the
memory afterwards; and the new norm kernel byte for byte against the old one.

At 4,096 tokens (distance = sqrt(sum of squared differences / sum of squares); `new4.txt`):

| Path | o | o, last tenth | 8-bit norm output | memory afterwards |
|---|---|---|---|---|
| old, by threads | 2.46e-7 | 3.04e-7 | 0.00811 | 1.64e-7 |
| old, tensor cores, two parts (today) | 3.96e-7 | 4.40e-7 | 0.00811 | 3.24e-7 |
| old, tensor cores, f16 alone (`GDN_TC=2`) | 1.18e-4 | 1.17e-4 | 0.00811 | 2.93e-4 |
| new, first version (`new2.txt`) | 1.55e-4 | | 0.00811 | 2.90e-4 |
| new, exact maximum every 4th chunk (what the times were measured with) | 2.56e-4 | 2.73e-4 | 0.00812 | 6.26e-4 |
| **new, as delivered (every 2nd chunk; `new5.txt`)** | 1.55e-4 | 1.54e-4 | 0.00811 | 2.90e-4 |

What goes on to the next product is the 8-bit column: its own rounding (0.008) is 30 times the new path's error, and it is the
same to three digits on every path. The error doesn't grow along the prompt (last tenth: the same). The new norm kernel: 0 blocks
differ from the old one's in every case. How often the scan takes the memory's largest number exactly (between: a bound) decides the rest: every chunk or every 2nd,
o is 1.55e-4 from exact, as in the first version; every 4th, 2.56e-4 (the table's last row, and what every time above was
measured with); every 8th, wrong: the bound grows about a thousandfold a chunk and runs away. **Delivered: every 2nd**
(`TLM_G2_FRESH`, a compile-time number in the header), for the margin; **its time was
not measured** (the run for it never got the card): an estimate from `abl1` is 0.01 ms a layer more than the 0.760 measured with
every 4th, so about 23.1 ms for the 30 layers instead of 22.8.
**Whether 1.6e-4 before the norm is harmless on real text is NOT shown here**: that is `acc.sh`
in the engine (118 lengths against word by word), the integrator's first step.

## Integration notes (for whoever edits `q4x_engine.cu`; not done, by the brief)

Switch: `TIERLM_Q4X_PREFILL_GDN2=1` turns it on (off by default until `acc.sh` has passed in the engine). Sub-values worth
having while it is timed: `=2` the same with 16-byte copies instead of bulk copies (see the 3 GB note below).

1. **Include** `kernels/prefill_gdn2.cuh` after `gdn_tc.cuh` in `q4x_engine.cu`. It defines `TLM_HAS_GDN2` where `gdn_tc.cuh`
   defines `TLM_HAS_GDN_TC` (NVIDIA; the kernels have bodies on sm_80+). AMD and RTX 20 keep today's path.
2. **At init**, beside the `TIERLM_Q4X_GDN_TC` lines (about line 4047): read the switch into `pf_gdn2`; pick
   `rb = gdn2_rows(Hv, sms)`; raise the dynamic shared memory of the scan instance used, as `opt(...)` does for gdn_tc:
   `opt((const void *) k_pf_gdn2_scan<3, RB, BULK>, gdn2_smem(RB, 3))` (38 KB for 32 rows, 40 KB for 64). If it fails: `pf_gdn2 = 0`.
   Needs the card at sm_80 or later (`__CUDA_ARCH__ >= 800` builds: the RTX 30, 40, 50 objects) and `m.ssm_conv == 4`.
   Log line: `engine: DeltaNet in prompts: second version (chunks of 16, f16 packets, %d value rows a block)`.
3. **In `record_prefill`'s DeltaNet branch** (about lines 3514 to 3532), when `pf_gdn2`: instead of `pf_conv(li, ps)`,
   `k_pf_gdn_unit`, the loop's `k_pf_gdn_prep` and `pf_gdn_scan(s)`, and `k_pf_gdn_norm`:

   ```
   for (const PfSegAt & g : pfs) {
       const SegLayer on(*this, li, g.seq);
       PfGdn2Args a{};
       a.state = L.ssm_state; a.raw = projp + (size_t) g.c0 * ps; a.raw_stride = ps;
       a.conv_w = L.conv_w; a.conv_state = L.conv_state;
       a.ba = bap + (size_t) g.c0 * 2 * Hv; a.ba_stride = 2 * Hv; a.dt = L.dt; a.A = L.a;
       a.qk = (uint8_t *) cvp; a.ctl = (uint8_t *) ctlp;              // scratch, see 4
       a.o = op + (size_t) g.c0 * S * Hv; a.o_stride = S * Hv;
       a.Hk = Hk; a.Hv = Hv; a.grouped = a.ba_khead = m.v_grouped ? 1 : 0; a.write_state = 1;
       a.t0 = 0; a.n = g.n; a.eps = m.rms_eps;
       if (!gdn2_ok(a, S, m.ssm_conv)) -> today's path for this layer
       go("k_pf_gdn2_prep", k_pf_gdn2_prep, dim3(Hk, gdn2_chunks(g.n)), dim3(256), 0, a);            pf_fine("gdn prep");
       go("k_pf_gdn2_scan", k_pf_gdn2_scan<3, RB, BULK>, dim3(Hv, S / rb), dim3(4 * rb), gdn2_smem(rb, 3), a);   pf_fine("gdn scan");
       go("k_pf_gdn_conv_state", k_pf_gdn_conv_state, ...as in pf_conv today...);                    // AFTER the scan: both new kernels read the old state
   }
   go("k_pf_gdn2_norm", k_pf_gdn2_norm, dim3((n * Hv + 7) / 8), dim3(256), 0, (const float *) op, (int64_t) S * Hv,
      (const float *) (projp + CD), (int64_t) ps, L.ssm_norm, oqp, (int64_t) S * Hv / 32, m.dn_sigmoid_gate ? 1 : 0, m.rms_eps, Hv, n);
   pf_fine("gdn norm");
   ```
   The stage "gdn conv" disappears (its work is inside prep and scan). The old `PfGdnArgs ga` isn't needed on this path.
   `a.t0`/`a.n` can also name a slice of a segment (t0 a multiple of 16; `gdn2_slice`), with `raw`, `ba`, `o` still the segment's
   start: not needed on the 5080 (measured: no gain), untried on the 5090.
4. **Scratch memory, nothing new to allocate:** the packets need `gdn2_qk_bytes(Hk, n)` = Hk x 8,192 bytes per 16 tokens
   (8 KB a token for Qwen4-35B) and fit in `cvp` (32 KB a token), which this path no longer uses for the convolution; the records
   need `gdn2_ctl_bytes(Hv, n)` = Hv x 2,192 bytes per 16 tokens and fit in `ctlp` as it is allocated today (line 2593: Hv x 8,448
   bytes per 32 tokens). Segments each start at the buffers' beginning (they run one after the other). Both must be
   16-byte aligned; `gdn2_ok` checks.
5. **BULK or not.** `k_pf_gdn2_scan<3, RB, true>` fetches a packet with one `cp.async.bulk` (sm_90+; on older cards the same
   instance compiles to 16-byte copies). LESSONS.md: "cp.async.bulk makes the driver set aside 3 GB". If the process already runs
   a bulk kernel (`k_gemm_i8<true>`, `q4x_hcread`), nothing more is taken; if not, on a 16 GB card use `<3, RB, false>`:
   the whole layer 0.82 ms against 0.76 (x30: 24.6 against 22.8 ms), measured. Time both in the engine with `TIERLM_Q4X_MEM_LOG=1`.
6. **Rows a block:** `gdn2_rows(Hv, sms)` gives what gdn_tc's rule gives (64 on the 5080, 32 on the 5090); here 32 measured
   faster than 64 on the 5080 too (scan 0.283 against 0.326 ms), so pass 32 unless the engine's timer says otherwise.
7. **Proof in the engine, in this order:** `rebuild/results/5080-2026-12-28-prefill/acc.sh` and `pair.py` (118 lengths) with the
   switch off and on; `base.sh` at 4,096 and 16,384 tokens, off, on, on, off; `TIERLM_Q4X_PREFILL_PROF=2` for the stage lines
   (expect conv + prep + scan + norm about 61 -> 23 ms a 4,096-token piece if the kernels do in the engine what they do alone);
   a chat with a second prompt (the memory and the convolution's state carried over); then `scripts\check-cards.bat nvidia`
   and `amd` (the header is NVIDIA-only by its guard; compiled here for sm_75, 86, 89, 120 with `archs.bat`).
8. **A cheap check beside it:** `TIERLM_Q4X_GDN_TC=2` exists today, takes the scan from 20 to 11 ms with no new code, and has
   the same kind of rounding as the new scan. If `acc.sh` passes with it, that is a gain at once and a good sign for this path.

## Not tested

- **The delivered header's own time and its full test in one run**: right was shown by the every-2nd build (`fresh2.exe`, all 10
  cases) and, after the last tidying of the source, by the every-4th build (`new5`); the final file with every 2nd as its default
  was compiled (sm_75, 86, 89, 120) and not run: the card never came free again.
- **The engine**: the kernels have never been called from `record_prefill`; no model, no real numbers, no tok/s. Every time above
  is a kernel alone on random numbers of the model's shape (decays and gates drawn to look like a model's, not taken from one).
- Accuracy on real text (`acc.sh`, `pair.py`), a chat with several prompts in the engine, long prompts (the test stops at 4,096
  tokens a segment, 1,024 in two segments).
- The 5090 (170 SMs: the one-block-an-SM timing with 16 and 8 heads is an imitation on the 5080), RTX 30 and 40 (compiled only;
  there the scan uses 16-byte copies), RTX 20 and AMD (not for them: today's path stays).
- Shapes but Qwen4-35B's: Hk other than 16, Hv other than 32, ungrouped value heads (`grouped = 0` is written, never run),
  Hv / Hk of 1 or 4, Qwen3.6, Flash-Next, NemoChonk, Qwen3-Next (all use this DeltaNet reader).
- `gdn2_slice` on a card where it could help; 4 stages past timing; what bulk copies cost in card memory (the 3 GB of LESSONS.md).
- Real decays and gates: the scan's bounds are safe for any numbers by their derivation, but how far above the real numbers they
  sit depends on the model's gates; only made-up ones ran. `-DTLM_G2_FRESH=1` is the cautious setting.
- NaN or infinity in the inputs; a memory with numbers past 1e30 (the bound would overflow; the old scan's maximum wouldn't).

## What next

1. Integrate (notes above), `acc.sh` first. If `acc.sh` shows any loss: `TLM_G2_FRESH=1` first, then `-DTLM_G2_EXACT`.
2. The scan is still the largest piece (0.28 of 0.76 ms) and still arithmetic. From `abl1`/`abl2`: the last barrier a chunk
   (Basalt has none: its consumer warps wait on an mbarrier each); v's 152 small copies a chunk (a v packet written by prep, as
   q and k are, would make it one bulk copy, at the price of prep reading v: try it); splitting the 8-step accumulation chains.
3. Inputs as BF16 rows (part 1 of the plan) would halve what prep and norm read: prep waits for memory for a quarter of its
   time (0.29 against 0.21), norm for nearly half (0.19 against 0.10). o as f16 between scan and norm: the same idea, ours to do.
4. The DeltaNet input product (28 to 46 ms) and out product are now larger than everything here together: that is where
   DeltaNet's next milliseconds are.
