# Prompts: the experts that spill to RAM. RTX 5080 PC, Dec 29, 2026, 00:15 to 02:45

Claude's measurements (the "ram-experts" builder of the prefill teams), not confirmed by Chad. RTX 5080 16 GB (PCIe 5.0 x16), Ryzen 7 9800X3D, 31 GB RAM.
Qwen4-35B-A3B NVFP4, 128K, f16, no guessing, `tierlm-logits` of the quick build (`build-dev` as it was at 00:16, copied to `C:\dev\referee\ram-experts\bin`), one load a row,
the prompt `C:\dev\referee\qsa\ids.txt`. **No engine source was changed.** New files: `engine/kernels/tests/ramx_bus.cu`, `ramx_bus2.cu`, `ramx_bus.bat` (standalone tests of the bus).
Logs: `C:\dev\referee\ram-experts\*.err` (that PC only). Scripts here: `run.sh` (one load), `lock.sh` (the card lock), `q1.sh` to `q9.sh` (the runs in order; q2 to q4 were stopped part way and their rest moved to q5; from q5 on the lock is asked for every 5 ms, slower asking never got a turn between other queues from 00:52 to 02:06), `routing.py`.

## 1. Where the experts' time goes (measured)

**The model on this card:** 40 layers x 256 experts, 8 picks a token; an expert is about 1.70 MB (three 4-bit matrices). 11.4 GB of experts are in RAM (page-locked), about 167 of a layer's 256; about 89 a layer are in VRAM.

**A piece of 4,096 tokens (timer on, `TIERLM_Q4X_PREFILL_PROF=2`, run `prof2`, repeated in 5 more loads): 490 to 510 ms, of it "experts" 196 to 204, "expert plan" 11 to 15, "shared expert" 9.6.**
The copies start when the picks are known (in "expert plan") and run to the end of "experts": a window of about 218 ms, in which 9.21 to 9.66 GB cross the bus: **42 to 44 GB/s. The bus alone does 41.6 GB/s in pieces of that size (below). So the stage is the bus, working flat out; the card's own arithmetic hides inside it and the card waits the rest of the time.**

| Tokens in the piece | GB copied | "experts" ms | piece ms | experts' share |
|---|---|---|---|---|
| 256 | 6.49 | 104 to 110 | 174 to 178 | 60% |
| 512 | 7.26 | 123 to 128 | 196 to 206 | 62% |
| 1,024 | 8.18 | 149 to 150 | 244 to 247 | 61% |
| 2,048 | 8.86 | 174 to 175 | 340 | 51% |
| 3,072 | 9.10 | 182 to 183 | 411 to 421 | 44% |
| 4,096 | 9.21 | 197 to 200 | 493 to 505 | 40% |
| 8,192 (`TIERLM_Q4X_PREFILL_PIECE=8192`; 12.8 GB in RAM then) | 10.96 to 11.16 | 247 to 250 | 825 to 863 | 29% |

(run `lens`, two reads each; 8,192: `piece8k-prof`.) **The cost hardly depends on the length: a 256-token prompt already copies 57% of everything in RAM.**

- **How many experts a piece uses (run `routing`, `routing.py`, the first 16,384 tokens of the same text; read 16 at a time, so picks may differ a little from the at-once reader's):**
  a piece of 4,096 picks 232 of a layer's 256 experts (191 to 250), of 1,024: 203, of 256: 157. Only picked experts are copied (9.21 of 11.4 GB at 4,096).
- **Is an expert copied twice in a piece?** No (read from `nc_pf_plan`: one batch an expert; the bytes agree: 9.21 GB / 1.70 MB = 135 a layer).
- **Again in the next piece?** Yes, all of them: 95% of what a 4,096 piece picks the piece before picked too (5.0% new), and nothing stays on the card. A 16,384-token prompt moves 37.7 GB for 11.4 GB of experts.
- **Very uneven use:** in a 4,096 piece 42% of the picked experts have 32 tokens or fewer and carry 3.4% of the work; the busiest 128 carry 95%. The copy costs the same for each.
- **Does the card idle?** Yes. Same number of tokens, fewer experts picked (made-up prompts, runs `few-*`, `ctx*`): 3.41 GB copied: experts 87 to 92 ms; 6.79 GB: 145 to 149; 7.65 GB: 178 to 180; 9.21: 197; 9.6: 203.
  A straight line through them: about 54 ms + 17.8 ms a GB for the window (56 GB/s). The experts' own arithmetic, timed where the copy doesn't overlap it (the 8 GB runs, section 1b): 103 to 109 ms.
- **The copy queue's size is not the limit:** `TIERLM_Q4X_PREFILL_RING` 192, 384 (default), 768 MB: experts 198 ms each, 7,720 to 7,880 tok/s (runs `ringp*`). Two earlier runs at 1,152 and 96 MB read at 4,000 to 4,600 tok/s; not seen again at 192 and 768, other agents' builds ran then: not explained.

**Whole prompts, timer off (run `base`, three reads): 4,096 tokens 7,820 to 7,876 tok/s; 16,384 tokens 7,474 to 7,561.** Pieces of 8,192 (`piece8k`): 8,192 tokens 9,320; 16,384 tokens 9,180 to 9,244 (+22%): each expert crosses the bus once for 8,192 tokens, not twice.

## 1b. Smaller cards (made believe with `TIERLM_VRAM_MB`; the same NVFP4 file, 128K, f16, timer on unless said)

`TIERLM_HOT=live` is the app's own layout (VRAM experts following; the reader's 1.35 GB comes out of the experts lent to VRAM, so pieces stay 4,096). Without it `tierlm-logits` keeps that memory apart.

| Card | Experts in RAM | A 4,096 piece: GB copied, the copy's time, the piece | 4,096 tokens, tok/s | 1,024 tokens |
|---|---|---|---|---|
| 16 GB, live (`vram16-live`; again in `pool16`, which made no pool) | 11.9 GB, page-locked | 9.1 to 9.6 GB; "experts" 154 to 170 ms; 453 to 494 ms | 8,303 and 8,323; 16,384 tokens 7,919 | 8.6 GB, 147 of 240 ms: 2,811 tok/s |
| 16 GB, not live (`base`, timer off) | 11.4 GB, page-locked | 9.2 to 9.7 GB; 196 to 204; 490 to 510 | 7,820 to 7,876; 16,384: 7,474 to 7,561 | 8.2 GB, 150 of 245 ms |
| 12 GB, live (`vram12000-live`) | 15.1 GB, page-locked | 12.04 GB; 201 to 203 (52 GB/s: nearly all of a layer is picked, so neighbours go in one copy); 499 to 503 | 7,619 | 11.1 GB, 189 of 283 ms: 2,422 tok/s |
| 12 GB, not live (`vram12000`, `vram12000b` timer off) | 14.2 GB, page-locked | pieces of 1,024 (the memory rule): 9.9 to 10.4 GB **each**, 173 to 187 of 275 to 284 ms | 3,629 and 3,631; 16,384: 3,544 and 3,548 | |
| **8 GB, live (`vram8000-live`; `vram8000-live-pin` with `TIERLM_PIN_WEIGHTS=1`)** | **18.4 GB, NOT page-locked** ("pinning failed" when forced; without force it isn't tried: 8 GB of RAM must stay spare, `kPinRoom`) | **15.38 GB; the copy 724 to 810 ms (it shows under "expert plan": the calls block the engine's thread), "experts" then 103 to 109 ms; 1,107 to 1,201 ms** | **3,350 and 3,579** | **13.7 to 13.8 GB, 732 to 978 of 848 to 1,095 ms: 899 to 1,055 tok/s** |
| **16 GB, live, a RAM pool** (`pool16c`: `TIERLM_TEST_PC_RAM_MB=31000,14000 TIERLM_RAM_POOL_MB=12500`; all 6,124 RAM experts in a 13.1 GB pool) | 13.1 GB in the pool, **not page-locked** (copied through 4 small locked buffers by one helper thread) | **9.26 to 9.28 GB; "experts" 458 to 483 ms (20 GB/s); 752 to 776 ms** | **4,962 and 5,085** | 7.9 to 8.7 GB, 388 to 439 of 471 to 526 ms: 1,450 to 2,107 tok/s |
| 16 GB, live, a pool too small (`pool16b`: 9.4 GB pool, 5,296 of 6,124) | the rest from the drive | 9.30 GB; 1,020 ms (2,743 the first time); 1,312 | 3,022 | 487 of 577 ms: 1,407 |

- **On the 8 GB card the copy is two thirds of a long prompt and nine tenths of a 1,024-token one, because it runs at about 19 to 21 GB/s: the experts are in ordinary RAM, not page-locked** (the bus test: 19.4 GB/s from such RAM, 42 to 57 from locked RAM). Windows refused to lock 18.4 GB in one request on this 31 GB PC; 15.1 GB (the 12 GB card) it gave.
- **A RAM pool has the same fault on any card: 20 GB/s, so the copy is 60% of a piece.** The app makes a pool whenever RAM can't hold all the RAM experts beside what Windows needs (this PC's server did on Dec 28 at 256K: `C:/dev/referee/qsa/srv/server.log`, an 18.2 GB pool). Which of the app's own loads at 128K use a pool was not checked.
- **Those 8 GB runs also give the experts' own arithmetic, the copy being over before it starts: 103 to 109 ms a 4,096 piece** (37 ms a 1,024 piece). So on the 16 GB card the card waits about 90 ms of the 197.
- The 12 GB rows show the piece size matters as much as the card: with pieces of 1,024 each expert crosses the bus four times for 4,096 tokens.
- **Not measured: UD-Q4_K_M** (the quick build refuses it: "expert weights of a type the engine doesn't read"; the brief allowed only `build-dev`'s programs), UD-IQ3_XXS (not on this PC), a RAM pool on a made-believe 8 or 12 GB card.

## 2. The bus itself (`ramx_bus.exe`, `ramx_bus2.exe`: `bus1.txt`, `bus2.txt`, `bus2b.txt`; pinned RAM to the card)

| Test | GB/s |
|---|---|
| Bursts of 256 MB (the link's top; PCIe 5.0 x16) | 57.1 to 57.6 |
| 2 GB in pieces of 64 KB / 256 KB / 576 KB (one expert matrix) / 1 MB / 4 MB / 16 MB / 64 MB, from scattered places | 11.9 / 26.6 / 41.6 / 44.1 / 47.1 / 49.3 / 53.1 |
| 576 KB pieces while a memory-bound kernel runs / an arithmetic kernel | 25.4 to 26.0 / 40.1 |
| 8 MB and 64 MB pieces while a memory-bound kernel runs | 43.6 / 49.5 (the kernel: 1.94 to 1.98 ms) |
| The same while another thread launches small kernels all the time: 576 KB / 8 MB / 64 MB | 31.4 / 49.0 / 52.1 |
| Two copy queues at once, 576 KB | 39.3 together (no gain) |
| From RAM that isn't page-locked | 19.4 |
| The processor reading RAM, 1 / 8 threads; 8 threads beside a copy to the card | 47.5 / 52.7; 37.6 and the copy 26.5 (they share the RAM's 60 to 65 GB/s) |

Each `cudaMemcpyAsync` costs about 10 us of the host's time, 20 when the card is busy: small copies are limited by the calls, large ones by the link. **Large copies (8 MB and more) run at 44 to 52 GB/s beside the card's work and slow it by 2% (one large kernel) to a quarter (very small memory-bound kernels).**
`bus2.txt`'s three "small memory-bound launches" rows are spoiled: their time includes queueing my test's own launches. `bus2b.txt`'s last three rows replace them.

## 3. What Basalt does otherwise (read from `C:\dev\referee\basalt-src\src\src\models\qwen4exp\prefill`; nothing of it timed here; every gain an estimate)

| Basalt | Ours | Worth here (estimate) |
|---|---|---|
| **Chunks of 2,048 tokens and more: every expert outside VRAM, of every layer, is queued for the card in a fixed order at the chunk's start by a thread of its own, through a ring of 256 to 384 expert places. The copies never wait for a layer's picks, so the bus works through the mixers and attention too** (`stream.cpp` `start_stream`, `expert_stream.cpp` `walk`, `common.hpp` `ring_slots`). The threshold moves up on a slow bus (`stream_all_min_for_gbps`), which it times at start-up (`probe_h2d_gbps`) | Copies start after the layer's picks, into 3 buffers of 75 experts; the bus is idle during the other 300 ms of a piece and the card then waits 50 to 90 ms for it | **The largest on 12 and 16 GB: 50 to 90 ms of a 455 to 520 ms piece, +12 to 22% tok/s at 4,096 and 16,384** |
| No readback of the picks at all in such chunks: with every place known beforehand the grouping runs on the card (`expert_fp4.cpp`, `grouped.cpp`). (It found a readback a layer costs 32 ms on a Windows 5060 Ti and switched its "skip unpicked" off there) | A readback and a wait a layer ("expert plan" 11 to 15 ms a piece, and the host can queue nothing ahead) | 10 to 15 ms a piece once the places are fixed |
| Chunks below 2,048: picked experts only; **the next layer's router is run early on this layer's rows as a guess, and the experts it names are copied ahead** (`ahead.cpp`) | Nothing ahead | Short prompts (256 to 1,024 tokens: 60% of their time is the copy): perhaps a third of it; not worked out further |
| Chunks below 2,048: **experts with few tokens are worked out on the processor** (up to 60% of the streamed experts, fewest tokens first, `cpu_experts.cpp`), in parallel | Written, never run (`TIERLM_Q4X_PREFILL_CPU`) | Little at 4,096 here: the processor and the copy share the RAM's bandwidth (measured above), and our worker took about 50 us a (token, expert) in the routing run (worked out: 52 s for about 1M); experts of 4 tokens or fewer are 13% of a 4,096 piece's copies: 45 ms of bus for about 130 ms of processor. More at 256 tokens. Not a first step |
| **Experts not page-locked are copied into 32 page-locked buffers by helper threads, ahead of the launches, so the engine's thread never waits in a copy** (`staging.cpp`, `Stager`); drive reads by 16 threads | With a RAM pool: one helper thread and 4 small buffers (`pf_fetch_send`). **Without a pool and not page-locked (the 8 GB runs): plain `cudaMemcpyAsync` from ordinary RAM on the engine's own thread, 19 to 21 GB/s, blocking** (`nc_pf_send`) | **The largest on 8 GB: the copy 760 ms a piece to about 350 to 450 (several threads' `memcpy` reached 38 GB/s here; locked RAM 42 to 57)** |
| Experts cross as the file has them (4-bit stays 4-bit); whole experts, no rows left out | The same | none |
| The prompt's working memory is borrowed from the expert cache and given back while the reply starts, the experts the prompt used most first (`serve/prompt_read.cpp`, `order_loan_return`) | Lent memory given back before a prompt, refilled 48 experts a step by score (`model_lend.cpp`) | reply start after a prompt; not this stage |
| Nothing kept between chunks either: on a small card each chunk pays the whole copy again | The same | see "passes" below: ours to do better |

## 4. What to build (design for the next round), in this order

### C. Small cards first: the RAM experts page-locked in parts, the rest staged by several threads (`TIERLM_PIN_PARTS=1`, `TIERLM_Q4X_PREFILL_STAGE=n` threads)
Today the RAM weights are locked in one request or not at all (`src/model/load.cpp`, `pin_buft`, the `room` test with `kPinRoom` = 8 GB spare). On the 8 GB card that is "not at all", and the copy runs at 19 to 21 GB/s on the engine's own thread.
1. **Lock in parts** (`load.cpp`, where `alloc(pin_buft, on_cpu, ..)` is; `src/tmem.*` if a place per layer is needed): the split layers' expert tensors one layer after another, each its own page-locked place, until the spare RAM reaches the margin or Windows refuses one (lesson: ask for the room first; a refused request stays counted, so stop at the first refusal). The rest stay in ordinary RAM. `Q4xRamx` gets `locked` per layer; the engine learns it through `Options::ram_layer` (below).
   Log: `RAM: 12.3 of 18.4 GB of the experts in RAM page-locked (27 of 40 layers); the rest are copied through locked buffers`.
2. **Unlocked layers: staged, never copied from ordinary RAM by the engine's thread** (`nc_prefill.inc`: `nc_pf_send`'s fixed branch goes the way `pf_fetch_send` goes, with `TIERLM_Q4X_PREFILL_STAGE` helper threads (default 4) each filling its own 16 MB page-locked buffers in turn; `ram_pool.cpp`'s crew is the pattern). The pool's path gets the same threads.
   Log with the timer: `[prefill] x GB from page-locked RAM, y GB staged by n threads at z GB/s`.
- **Right:** the same bytes arrive, so `acc.sh`'s lines must be the same to the last digit off and on, at `TIERLM_VRAM_MB=8000 TIERLM_HOT=live` and on the whole card; a made-believe refusal after k layers (`TIERLM_TEST_PIN_FAIL_AT=k`) must leave a model that loads and reads the same.
- **Faster:** `run.sh vram8000-live` off, on, off, on, 1,024 and 4,096 tokens; replies after it (`long-reply.py`): locked RAM can't be paged out, so also a load with Chrome and 6 GB of other programs open, and the page's RAM figure.
- **Expected (estimate):** 8 GB card: the copy 724 to 810 ms a piece to 300 to 450; 4,096 tokens 3,350 to about 5,500 to 6,500 tok/s; 1,024 tokens 1,000 to about 2,000. Sure of the cause (measured twice, and the bus test agrees); the size depends on how much Windows lets us lock. With a RAM pool on a 16 GB card (measured 458 to 483 ms of copy a piece, 4,962 to 5,085 tok/s): to about 200 to 250 ms, about 6,500 to 7,000 tok/s. Nothing changes where everything is locked already.

### A. `TIERLM_Q4X_PREFILL_AHEAD=1`: a layer's RAM experts sent ahead of its picks, in a few large copies
From 2,048 tokens a piece on (`TIERLM_Q4X_PREFILL_AHEAD_MIN`), for layers whose RAM experts are page-locked and don't move (no RAM pool, no drive: those keep today's path).
A "layer place" on the card holds every RAM expert of one layer, in the order they lie in RAM (at most 256 x 1.70 MB = 435 MB; 285 MB on the 16 GB card; it takes the ring's 384 MB, which shrinks to 64 MB for the other cases).
As soon as layer L's experts are queued, layer L+1's RAM part is queued on the copy queue (`ncp_copy`): one `cudaMemcpyAsync` a matrix kind (about 95 MB each), waiting only for L's last expert kernel (an event). It then crosses during L+1's mixers, DeltaNet and attention (7 to 8 ms a layer at 4,096 tokens; 285 MB need 6 ms at 48 GB/s).
With `=2`: two places, so the copy also overlaps L's own experts (for 8 and 12 GB cards, whose layers are 380 to 435 MB, and for when the other teams have made the rest of a layer faster than the copy).
- `engine/families/qwen4exp/q4x.h`: `Options::ram_layer(user, layer, base[4], stride[4], &n_ram, &ram_index, &locked)`: where a layer's RAM part lies, or false.
- `src/model_engine.cpp` (beside `o.ram_expert`, the `fixed` case): fills it from `Q4xRamx::cpu` (`ExpertMat::base`, `es`) and `ram_index`.
- `engine/families/nemochonk/nc_prefill.inc`: the place (`pfa_mem`, `pfa_in[2]`, `pfa_free[2]`, `pfa_layer[2]`), `pf_ahead_send(li)`; in `nc_pf_plan`, when the place holds this layer, a RAM expert's index is its RAM index and its batches are marked `ahead` (cut only by `ncp_pairs`, no ring buffer).
- `engine/families/qwen4exp/q4x_prefill_ram.inc` `pf_experts_ram`: an `ahead` batch reads `pfa_at(q)`, waits for `pfa_in`, sends nothing; scales uploaded once a layer in RAM order; `pfa_free` recorded after the last batch.
- `q4x_engine.cu` (one agent at a time): three small places: `pf_list` (the place instead of the ring), `record_prefill` (`pf_ahead_send` for the first expert layer at the start, for the next after each `pf_experts_ram`), `pf_alloc`'s log line.
- **Log line that proves it ran:** at load `engine: long prompts: a layer's experts in RAM are sent to the card ahead of its picks (N MB, k places)`; with the timer `[prefill] x GB of experts sent ahead in n copies, y GB after the picks, waited z ms for them`.
- **Right:** the kernels, bytes and packed order are the same, so the top-100 lines of `acc.sh` must be the same to the last digit off and on at 40 lengths (2,060 to 6,950); with the place filled with 0xFF before each layer (`TIERLM_Q4X_PREFILL_AHEAD_POISON=1`); a pool or drive run must say it kept the old path; hidden codes in the server after "Find the fastest settings" and a chat.
- **Faster:** `run.sh` off, on, off, on at 2,048 / 4,096 / 16,384, three loads each, the "experts" line of the timer; with `TIERLM_HOT=live` on the whole card, at 12000 and (after C) 8000; an 800-token reply after a long prompt (`long-reply.py`): the memory is the same, so it should not move; `check-cards.bat nvidia` and `amd`.
- **Expected (estimate):** 16 and 12 GB: "experts" 155 to 200 ms a 4,096 piece to about 105 to 115 (its own arithmetic, measured), the piece 455 to 520 to about 400 to 430: **+12 to 22% tok/s**. It grows as the other teams shorten the rest of the piece: at 250 ms of other work the copy would be 45% of the piece without A.
  Sure of the direction (the stage is the bus; the bus idles 300 ms a piece; large copies keep 44 to 52 GB/s beside the card's work: all measured). Not sure of the last 10 to 20 ms (small memory-bound kernels slowed beside a copy in the bus test).
- Second step in the same files: with every expert's place known before the picks, the grouping can run on the card as it does when all experts are in VRAM (`k_moe_count`, `k_moe_fill`), without the readback: "expert plan" goes (11 to 17 ms).

### B. `TIERLM_Q4X_PREFILL_PASS=G`: several pieces go through a layer before the next layer (ours; Basalt doesn't)
The copy is paid per piece (9 to 15 GB each, whatever the card). Taking G pieces through layer L one after another, then through L+1, needs the layer's RAM experts on the card once for all G: the bus work per token divides by G, with the same kernels in the same order within a piece (attention and DeltaNet only need the earlier pieces at the same layer, which have run).
It costs only each waiting piece's streams and owed sum (about 167 MB a 4,096 piece; half with the mixer team's BF16 streams), where a piece twice as long costs 0.9 GB more and pushes 500 experts off the card.
- `q4x_engine.cu` `record_prefill`: its layer body becomes `pf_layer(li, piece)`, the per-piece buffers (`Xp`, `injfp`, `yp`/`pf_owed`, positions, picks, the drafter's taps and indexer keys) get a place per piece (pointers switched, nothing copied); `prefill()` takes up to G x N tokens; `pf_list`; with A's layer place holding the layer for the whole pass.
- `src/model_engine.cpp` (the piece loop at "a prompt read at once"), `src/model_lend.cpp` (`prompt_mem_step`: the memory for N and G).
- **Log:** `engine: long prompts: G pieces of N tokens go through a layer together (M MB more on the card)`; timer: GB copied a pass.
- **Right:** the same to the last digit as G=1 at 40 lengths; **faster:** 16,384 and 65,000 tokens, whole card, 12000 and 8000.
- **Expected (estimates from the measured bytes):** a 16,384-token prompt moves 11.9 GB instead of 37 (16 GB card), 18.4 instead of 61 (8 GB). With A and C in, it is what keeps the bus from being the limit once the rest of a piece is faster than about 300 ms (8 GB card: 15.4 GB a piece is 300 ms of bus at best). It touches `record_prefill` deeply, so after the mixer, DeltaNet and attention teams have merged.
- **Until then, on 16 GB:** pieces of 8,192 give the same saving today (+22% measured at 16,384 tokens, not live) but cost replies after a prompt (Dec 27: 21 against 17 ms a check). With A in, time 8,192 again.

### Not recommended now
The processor for few-token experts (table above); a second copy queue (no gain, measured); a larger ring (no gain, measured); other choices of what sits in VRAM for a prompt (a long piece uses nearly every expert, and the copy is per expert, not per token).

## 5. Not measured
Anything with the changes built (nothing was built: every gain in section 4 is an estimate from the measured parts); the 5090; a real 8 or 12 GB card (made believe with `TIERLM_VRAM_MB` on a PCIe 5.0 PC with 31 GB RAM: a real one has its own RAM and bus);
the server and chats; UD-Q4_K_M and IQ files (most 8 GB users' files); a RAM pool together with a small card; which of the app's real loads end in a pool or in unlocked RAM; a model that reaches the SSD; how much RAM Windows lets us lock in parts;
a slower bus (PCIe 3.0 or 4.0, or x8: the copy costs 2 to 4 times as much there, so all three matter more); other texts (one text; `routing` on its first 16,384 tokens, read 16 at a time); other families (NemoChonk, Qwen3.6, GLM use the same copy path); AMD.
One start for every number unless a range is given; the timer was on where stage times are quoted.
