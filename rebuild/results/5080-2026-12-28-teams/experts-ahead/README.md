# Experts in RAM sent to the card ahead of the picks (`TIERLM_Q4X_PREFILL_AHEAD=1`, off by default)

Dec 29, 2026. RTX 5080 16 GB, 31 GB RAM. Qwen4-35B-A3B NVFP4, 128K context, f16 context memory, `tierlm-logits`, quick build
("b2", kept in `C:\dev\referee\ahead\bin`). Every number here is measured unless it says estimate. Nothing is committed.
The work was stopped early for the day's full build: what is missing is listed under "Not done".

## What it does
Before: in a long prompt, a layer's picked experts that live in RAM are copied to the card after the layer's picks are known,
and the card waits for them (about 90 ms of a 425 ms piece of 4,096 tokens).

With the switch on, for pieces of 2,048 tokens and more: as soon as a layer's expert work is queued, the NEXT layer's experts in
page-locked RAM are queued to the card, all of them, in large copies (experts that lie side by side in RAM go in one copy, up to
48 MB a copy), while the card does the next layer's mixer and attention. When the picks arrive the experts are already there.

- **No more card memory.** The three copy buffers the old path already has (379 MB here) are used as one ring of 225 expert
  places. A layer's experts go in behind the previous layer's; a copy waits only for the launches that still read the places it
  overwrites. The memory is lent to experts between prompts as before; the copy queue is emptied at the end of every piece.
- A layer with more experts in RAM than places (the first test layout: 256 in RAM, 225 places): the rest go after the picks,
  only if picked, into places whose readers are done ("after the picks" in the timer line).
- Not used, old path kept, one line at load says why: experts in a RAM pool or on the drive (they move, or must be read first);
  layers whose RAM is not page-locked (they go through the staged buffers as before, layer by layer); DeepSeek V4 and Inkling
  readers; `TIERLM_Q4X_PREFILL_CPU`. NemoChonk and Nemotron: not used, and no line is printed for them (not done).
- Learned from Basalt (a ring of single-expert places fed by its own thread, every non-resident expert of every layer in a
  fixed order). Ours differs: merged copies of many experts, no thread (the copies are queued on the copy stream with events),
  the ring is memory we already had, and one layer ahead only.

## Switches
| Switch | |
|---|---|
| `TIERLM_Q4X_PREFILL_AHEAD=1` | on (default off: the old path, untouched) |
| `TIERLM_Q4X_PREFILL_AHEAD_MIN` | smallest piece, tokens (2048) |
| `TIERLM_Q4X_PREFILL_AHEAD_MB` | largest copy, MB (48; 12 and 144 timed the same) |
| `TIERLM_Q4X_PREFILL_AHEAD_PLAIN=1` | the plain version: every layer from place 0, its copies wait for all of the previous layer |
| `TIERLM_Q4X_PREFILL_AHEAD_GUESS=1` | send ahead only what the last piece picked at that layer; the rest after the picks |
| `TIERLM_Q4X_PREFILL_AHEAD_POISON=1` | test: each place is filled with 0xFF after its last reader, unused scales are NaN |
| `TIERLM_Q4X_PREFILL_AHEAD_SKIP=1` | test of the test: one copy a layer is left out; the output must change |

Log lines: at load `engine: long prompts: a layer's experts in RAM are sent to the card ahead of its picks (...): K of N layers; ...
225 places in the copy buffers' own 379 MB, no more card memory`, or `... asked for (TIERLM_Q4X_PREFILL_AHEAD), not used: <why>`;
at the end `engine: long prompts: N pieces were read with experts sent ahead of the picks (X GB ahead, Y GB after the picks)`;
with `TIERLM_Q4X_PREFILL_PROF` a `[prefill] ... GB of experts sent ahead of the picks in ... copies (...)` line.

## Same output, switch off and on
`acc.sh`: the 100 likeliest next words at 40 prompt lengths, 2,059 to 6,934 tokens; the file's sha256. The four prompt switches
(`BF16=1 ATTN2=2 GDN2=1 I8=2`) on unless said.

| Layout | off | on | on + poison |
|---|---|---|---|
| whole card | 42e797c7 | same | same |
| whole card, four switches off | e87f970f | same | not run |
| whole card, `TIERLM_HOT=live` | 42e797c7 | same | same |
| `TIERLM_VRAM_MB=12000 TIERLM_HOT=live` | 42e797c7 | same | same |
| `TIERLM_VRAM_MB=8000 TIERLM_HOT=live TIERLM_PIN_PARTS=1 TIERLM_Q4X_PREFILL_STAGE=4` (33 of 40 layers ahead) | 42e797c7 | same | same |
| RAM pool (`TIERLM_HOT=live TIERLM_TEST_PC_RAM_MB=31000,14000 TIERLM_RAM_POOL_MB=12500`) | 42e797c7 | same (not used, old path, says so) | |

- Switch off is unchanged from before this work: `e87f970f3f30f0bf` is the hash the build before it gave for the same 40
  lengths (`../ram-experts-build/README.md`). With the four switches on there is no earlier record of the hash.
- At 5 lengths on the whole card: off = on = plain + poison = guess + poison = `TIERLM_Q4X_PREFILL_RING=64` + poison (most
  experts after the picks) = 8e01215a; with `..._SKIP=1` the output differs, so the test notices a stale expert.
- A slip found by this test: the first build ("b1") gave different output with the switch on. A late expert reusing a place
  overwrote the scale of an earlier batch of the same layer. Fixed in b2 (late batches' scales are copied in stream order);
  the poison switch now also covers the scales. All results here are b2's except where b1 is named.

## Speed: whole prompts, tok/s, repeat reads (three each), order off, on, on, off
Whole card (24 layers wholly in RAM, 9.6 GB copied a 4,096 piece):

| tokens | off | on | on | off |
|---|---|---|---|---|
| 1,024 (old path: under 2,048) | 4,344 to 4,364 | 4,313 to 4,361 | 4,288 to 4,312 | 4,350 to 4,361 |
| 4,096 | 9,193 to 9,232 | 11,221 to 11,271 | 10,819 to 11,122 | 9,195 to 9,216 |
| 16,384 | 8,860 to 8,904 | 10,871 to 10,914 | 10,841 to 10,873 | 8,873 to 8,901 |
| 65,536 | 8,388 to 8,394 | 10,223 to 10,244 | 10,197 to 10,220 | 8,364 to 8,386 |

Whole card, `TIERLM_HOT=live` (40 layers partly in RAM, 9.0 GB picked, 10.8 GB sent ahead):

| tokens | off | on | on | off |
|---|---|---|---|---|
| 1,024 | 4,837 to 4,874 | 4,883 to 4,902 | 4,865 to 4,888 | 4,786 to 4,829 |
| 4,096 | 9,859 to 9,910 | 11,524 to 11,604 | 11,698 to 11,764 | 9,928 to 9,949 |
| 16,384 | 9,557 to 9,593 | 11,094 to 11,183 | 11,245 to 11,277 | 9,593 to 9,598 |
| 65,536 | 8,947 to 8,967 | 10,471 to 10,508 | 10,491 to 10,535 | 8,941 to 8,959 |

`TIERLM_VRAM_MB=12000 TIERLM_HOT=live` (40 layers partly in RAM, 12.1 GB picked, 14.0 GB sent ahead; the first read after a
load is slower in this layout at 1,024):

| tokens | off | on | on | off |
|---|---|---|---|---|
| 1,024 (best two of three) | 3,895 to 3,915 | 3,878 to 3,911 | 3,883 to 3,885 | 3,889 to 3,931 |
| 4,096 | 8,915 to 8,945 | 10,909 to 10,963 | 10,565 to 10,711 | 8,949 to 8,969 |
| 16,384 | 6,920 to 7,075 | 8,364 to 8,427 | 8,314 to 8,512 | 6,985 to 7,140 |
| 65,536 | 6,955 to 7,031 | 8,402 to 8,457 | 8,352 to 8,457 | 7,016 to 7,090 |

The whole-prompt runs at 8 GB, with the four switches off and with the pool were not made.

So +16 to +23% in these three layouts at 4,096 tokens and more (the estimate before building was +12 to 22%).

## Stage times, ms a 4,096-token piece (`TIERLM_Q4X_PREFILL_PROF=2`, second repeat read)
| Layout | | total | experts | expert plan | mixers | sent ahead | after the picks | for experts no token picked |
|---|---|---|---|---|---|---|---|---|
| whole card | off | 423.8 | 202.6 | 10.7 | 65.0 | | 9.61 GB | |
| | on | 339.8 | 90.1 | 25.6 | 74.3 | 9.56 GB, 648 copies | 1.20 GB | 12% |
| whole card, live | off | 377.9 | 154.0 | 13.6 | 64.0 | | 8.95 GB | |
| | on | 322.5 | 91.3 | 6.4 | 70.9 | 10.84 GB, 750 copies | 0 | 17% |
| 12000, live | off | 427.1 | 202.5 | 15.0 | 64.1 | | 12.07 GB | |
| | on | 356.1 | 90.6 | 8.3 | 93.9 | 13.97 GB, 960 copies | 0 | 14% |
| 8000, live, PIN_PARTS, STAGE=4 | off | 593.2 | 362.3 | 15.7 | 66.9 | | 15.40 GB | |
| | on (33 of 40 layers) | 482.7 | 206.3 | 42.1 | 76.1 | 13.14 GB, 891 copies | 1.01 GB + 2.70 GB staged | 11% |
| pool | off | 698.5 | 481.1 | | | | | |
| | on (not used) | 660.7 | 443.4 | | | | | |
| whole card, four switches off | off | 525.1 | 202.1 | 10.3 | 88.8 | | 9.56 GB | |
| | on | 418.2 | 90.7 | 6.0 | 94.1 | 9.56 GB, 648 copies | 1.19 GB | 12% |

- "experts" falls from 154 to 203 ms to about 90 ms: the wait for the copies is gone. Part of it comes back elsewhere: the
  mixers and the other stages are 5 to 30 ms slower in all, because small copies and the picks' copy back queue behind the
  large ones, and the timer's own waits now fall into those stages.
- The timer line's "waited ... ms" shows 0.0 in every run. It is measured too late in the layer to be of use: do not rely on it.
- "expert plan" is 25.6 ms in one run and 6 to 8 ms in the others with the same code: not explained.
- The pool pair differs by 38 ms with the switch not used: run-to-run change of the pool, not this change.

## Which version stays (4,096 / 16,384 tokens, tok/s, two starts)
| | whole card | 12000 live (4,096: best two of three) |
|---|---|---|
| off | 9,150 to 9,211 / 8,802 to 8,863 | 8,811 to 8,923 / 6,937 to 7,372 |
| ring (the default of `=1`) | 11,195 to 11,253 / 10,838 to 10,920 | 10,400 to 10,936 / 8,234 to 8,728 |
| plain | 10,649 to 10,737 / 9,733 to 10,478 | 9,932 to 10,214 / 7,780 to 8,283 |
| guess | 11,753 to 11,794 / 10,974 to 11,010 | 11,064 to 11,622 / 8,099 to 8,926 |

The ring beats the plain version and stays. Guess looks best at 4,096, but that is a repeat read of the same text, where the
guess is always right; at 16,384, where the pieces differ, it is within 1% of the ring. It stays a switch.

## Card memory
The same buffers as before (379 MB here), nothing added on the card; 4 KB more page-locked host memory for the scales.
After-prompt free card memory and replies off against on were NOT measured (see below).

## Not done (stopped for the day's build)
- Replies after a prompt, off against on, and card memory free after a prompt (`reply.sh`, `q6.sh`: written, not run).
- The real server: a continued chat with everything on (`srv.sh`: not run). The switch has only run in `tierlm-logits`.
- `scripts\check-cards.bat nvidia` and `amd`: not run. The AMD build has not compiled this code.
- Whole prompts at 8 GB, with the four switches off, with the pool; experts read from the drive (pool too small).
- "Not used" lines for NemoChonk, Nemotron, models without experts and models wholly in VRAM: written, then taken out again
  unbuilt, so the source is exactly what b2 was built from. After that last edit the source was not compiled again.
- Any other model than Qwen4 NVFP4; a card of 12 GB for real (the limit was set by `TIERLM_VRAM_MB`).

## About "B" (several pieces through a layer before the next)
A hides the copies only while the layer's other work lasts as long as its copies. Here 9.6 to 14 GB a piece is 200 to 300 ms of
bus in a piece of 320 to 360 ms: nearly full. When the other stages get faster, or on a card with less VRAM, the bus is the
limit again, and only B (each expert crosses once for a group of pieces) lowers the bytes. B is the next step for small cards;
A was right to build first, and B can use the same ring.

## Files
Scripts: `lock.sh q.sh runs.sh eb.sh cc.sh base.sh acc.sh reply.py reply.sh srv.sh summ.py q4.sh q5.sh q6.sh`. Logs: `logs/`
(`q-*.log` the queues, `*.out` each run's summary lines, `p*.err` the stage-time runs). A slip: early runs `s-off`/`s-on` had
their `.out` overwritten by a second run with the same tag; and one build was started with `lock.sh` directly, not `q.sh`.
