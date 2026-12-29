# Experts in RAM that the card can read at full speed (5080 PC, Dec 29 2026)

Built from the measurement in `../ram-experts/README.md` (its change "C"). Code of `688f945` plus the uncommitted change
(`C:\dev\referee\ramx\ramx.patch`). Everything below is **measured** on the RTX 5080 (16 GB, 31 GB RAM) with the quick build,
unless it says estimate. Model: Qwen4-35B-A3B NVFP4, 128K context, f16, 4,096-token pieces, guessing off, `TIERLM_HOT=live`.
Other teams' jobs took turns on the same card and processor all night; every run here had the card to itself.

## What was wrong
When the experts in RAM can't be page-locked, each copy to the card stops the engine's own thread and goes at 18 to 21 GB/s.
On the card held to 8 GB that was 744 to 815 ms of every 4,096-token piece (708 to 711 of a 1,024-token one).

## What is built (all off unless switched on)
| Switch | What it does |
|---|---|
| `TIERLM_PIN_PARTS=1` | At load, when all the weights in RAM can't be page-locked in one request, the experts in RAM are locked a layer at a time, each its own request, until a limit or the first refusal. A RAM pool's memory is locked the same way, in pieces of about 256 MB (this is the "better design": the plain version only passed the pool's experts through buffers). |
| `TIERLM_Q4X_PREFILL_STAGE=n` | Experts in RAM that isn't locked go to the card through page-locked buffers (16 MB each, 128 MB together; `TIERLM_Q4X_PREFILL_STAGE_MB`) filled by n threads, so the engine's thread no longer waits in a copy. Covers fixed RAM experts and a RAM pool's. |
| `TIERLM_TEST_PIN_FAIL_AT=k` | Test: the k-th lock request is refused. |
| `TIERLM_PIN_SPARE_MB` (2048), `TIERLM_PIN_ROOM_MB` | Tests: what is left of the PC's lockable memory for the engine's own buffers; the free RAM left to Windows (default: the loader's 8 GB, 9 GB for a pool). |

Log lines: `RAM: 14.3 of 17.4 GB of the experts in RAM page-locked (33 of 40 layers; this PC locks no more beside the engine's own); the rest are copied through locked buffers`,
`RAM pool: 4.8 of its 13.1 GB page-locked; ...`, `engine: long prompts: experts in RAM that isn't page-locked go to the card through 8 page-locked buffers of 16 MB filled by 4 threads`,
and with the timer `[prefill] 12.65 GB from page-locked RAM, 2.68 GB staged by 4 threads at 22.2 GB/s`.

The limits on what is locked: (1) free RAM less what the plan still needs less 8 GB (the loader's own margin); (2) what Windows can still promise,
less 1 GB; (3) **half the PC's RAM, less what is locked already, less 2 GB**. (3) is new and was found the hard way, see "The slip".
After a refusal the last 2 GB locked are given back, so the engine's own buffers still get theirs.

## The same reading?
`acc.sh`: the next-word chances (100 likeliest) at 40 prompt lengths, 2,060 to 6,935 tokens. The file's sha256 starts `e87f970f3f30f0bf`
in **every** run: off, on (both switches, without and with the timer), the unchanged build (`bin0`), each switch alone, and the forced refusals.

| Setting | Runs with that same file |
|---|---|
| Card held to 8 GB (`TIERLM_VRAM_MB=8000`) | off, on, on with timer, unchanged build, stage only, 10th request refused (4 of 40 layers stay locked) |
| RAM pool (`TIERLM_TEST_PC_RAM_MB=31000,14000 TIERLM_RAM_POOL_MB=12500`) | off, on, on with timer, unchanged build, lock only, stage only, 3rd request refused (no piece stays locked) |
| Card held to 12 GB | off, on (all 15.1 GB are locked in one request as before: the change does nothing) |
| Whole card | off, on (11.9 GB locked in one request as before); 1st request refused: locked by layers instead, 40 of 40 |

Other families, 12 lengths (2,060 to 4,810 tokens of a text in their own tokens), off against on:
- Qwen3.6-35B-A3B Q6_K, card held to 8 GB (a real 23 GB RAM pool, 13.9 GB of it locked, some experts from the drive): the same file (`0cd29b5d...`).
- NemoChonk UD-Q8_K_XL (58 GB; RAM pool 22 GB, 12.9 GB locked, half the experts from the drive; `TIERLM_POOL_PREFILL=1`, 2,048-token
  pieces; 4 lengths, then 2 lengths twice more): three of four lengths the same in the first pair; the first length (2,060) differed.
  It also differs between two starts **with the switches off** (`acc-nc-off` against `acc-nc-off2`): the start that placed 11,907 experts
  outside VRAM reads it one way, the starts that placed 12,344 (off and on alike) the other way. Two more pairs at 2 lengths
  (off2, on2, off3, on3, all placing 12,344): all four files the same (`545e9975...`), and their 2,060 line is the first pair's "on" line.
  So this is NemoChonk's placement from start to start, not the switches; it is an open fault of its own (not looked into here).

## Prompt speed, tok/s (a prompt read again after a first read; timer on unless said)
Order of starts: off, on, on, off.

| Setting | Prompt | off | on (both switches) |
|---|---|---|---|
| **8 GB card** | 1,024 | 1,049 to 1,216 | 1,991 to 2,469 |
| | 4,096 | 3,176 to 3,422 | 5,703 to 5,746 |
| | 16,384 | 3,027 to 3,136 | 5,127 to 5,161 |
| 8 GB card, timer off, 3 reads | 1,024 | 1,009 to 1,290 | 2,049 to 2,484 |
| | 4,096 | 3,170 to 3,538 | 5,647 to 5,801 |
| | 16,384 | 3,052 to 3,236 | 5,122 to 5,224 |
| **RAM pool, whole card** | 1,024 | 1,338 to 2,163 | 2,003 to 2,904 |
| | 4,096 | 4,413 to 5,081 | 6,026 to 6,212 |
| | 16,384 | 4,379 to 5,059 | 5,888 to 6,072 |
| RAM pool, timer off, 3 reads | 1,024 | 1,435 to 1,857 | 2,006 to 2,914 |
| | 4,096 | 4,549 to 4,601 | 6,081 to 6,238 |
| | 16,384 | 4,491 to 4,553 | 5,973 to 6,097 |
| 12 GB card | 1,024 / 4,096 / 16,384 | 2,232 to 3,528 / 7,169 to 7,226 / 5,811 to 5,976 | 2,297 to 3,521 / 7,196 to 7,227 / 5,821 to 5,949 |
| Whole card | 1,024 / 4,096 / 16,384 | 2,605 to 4,318 / 7,836 to 7,895 / 7,460 to 7,543 | 2,683 to 4,291 / 7,858 to 7,871 / 7,511 to 7,549 |

At 12 GB and on the whole card nothing changes because nothing needs to: all the weights in RAM are already locked in one request.

Stage times of one 4,096-token piece, ms (timer):

| | expert plan (where the copy used to wait) | experts | whole piece | copied |
|---|---|---|---|---|
| 8 GB off | 744 to 815 | 104 to 107 | 1,188 to 1,267 | 15.85 GB from ordinary RAM |
| 8 GB on | 13 | 360 | 714 | 12.99 GB from locked RAM, 2.86 GB through buffers at 22 GB/s |
| pool off | 8 to 9 | 433 to 554 | 789 to 913 | 9.41 GB through the 4 small buffers |
| pool on | 8 | 285 to 311 | 648 to 670 | 4.12 GB from locked places, 5.29 GB through buffers at 21 to 24 GB/s |

Each switch alone, and more (one start each, timer on, 4,096-token prompt):

| | 8 GB card | RAM pool |
|---|---|---|
| off | 3,176 to 3,422 | 4,413 to 5,081 |
| buffers only (`STAGE=4`) | 3,820 to 3,826 | 4,763 to 4,811 |
| lock only (`PIN_PARTS=1`) | 5,609 to 5,611 | 5,345 to 5,365 |
| both | 5,703 to 5,746 | 6,026 to 6,212 |
| both, 2 threads / 8 threads | 5,718 to 5,751 / 5,675 to 5,684 | |
| both, the whole pool locked (`TIERLM_PIN_ROOM_MB=0`; less free RAM than the margin allows) | | 6,692 to 6,847 |

What this says: **locking is the gain.** Buffers alone take the wait off the engine's thread but the bytes still cross the RAM three times,
at 21 to 25 GB/s whatever the thread count (the bench `engine/kernels/tests/ramx_stage.cu`, `stage1.txt`: 17.8 GB/s straight from ordinary
RAM, 22.1 with 1 thread, 25.2 with 2, 24.8 to 27.3 with 4 to 8; beside a locked copy 17.5 against 56.3). On the pool, the plain version
(buffers only) gains about 5%; with the pool's places locked, 35%.

Against the estimate (8 GB card, 4,096 tokens: 5,500 to 6,500): 5,650 to 5,800, the low end. Why not more: a piece still moves 15.85 GB,
and at the card's link speed that alone is the 360 ms now seen in "experts"; 2.86 GB of it still goes through buffers because this PC locks
only half its RAM (below). The rest of a piece (about 350 ms) is the other stages, which this change does not touch.

## Replies (server, 300 tokens each, tok/s)
| | off, start 1 | on, 1 | on, 2 | off, 2 |
|---|---|---|---|---|
| 8 GB card: three code replies | 86.0 / 91.4 / 90.1 | 87.2 / 90.5 / 90.9 | 87.2 / 89.9 / 89.1 | 86.2 / 90.5 / 89.9 |
| 8 GB card: reply after 4,906 / 16,840-token prompt | 68.1 / 58.0 | 70.7 / 60.4 | 70.9 / 60.0 | 67.2 / 56.0 |
| 8 GB card: those prompts (first read, server) | 1,803 / 2,241 | 2,590 / 3,287 | 2,580 / 3,263 | 1,686 / 2,224 |
| Whole card: three code replies | 117.1 / 128.5 / 128.7 | 120.2 / 127.9 / 129.7 | 121.4 / 127.4 / 127.2 | 120.5 / 129.5 / 127.4 |
| Whole card: reply after the long prompts | 98.1 / 71.1 | 91.1 / 69.5 | 92.8 / 68.5 | 90.4 / 70.2 |

Replies are not slower. (98.1 in the first whole-card start is that start, not the switch: the second off start gave 90.4.)
The reply texts are not the same from start to start, off against off included (4 of 5 texts), so they prove nothing about the switches.
One text (after the 16,840-token prompt, 8 GB) was the same in both off starts and the same in both on starts but differs between them from
character 386 of about 430. Not explained.

## RAM
| Run | Free RAM at the start | Least during | Pages written to the page file |
|---|---|---|---|
| 8 GB card, off / on | 26.5 GB | 6.6 to 6.8 / 6.5 to 6.7 GB | none in any run |
| RAM pool (test settings), off / on | 26.4 to 26.7 GB | 13.0 to 13.2 / 12.8 to 13.3 GB | 0 to 6 MB at the end of some runs, off and on alike |
| RAM pool, all of it locked (`TIERLM_PIN_ROOM_MB=0`) | 26.5 GB | 10.8 GB | none |
| Qwen3.6 Q6_K, 23 GB pool, off / on | 26.5 GB | 3.2 / 2.4 GB | 10 MB / 61 MB |
| NemoChonk, 22 GB pool, off / on (three pairs) | 26.5 to 26.7 GB | 3.0, 3.1, 2.6 / 2.5, 3.0, 2.9 GB | 211, 4, 4 MB / 9, 4, 0 MB |

With the fixed experts (8 GB card) the lock takes nothing more from Windows: the same weights were held in RAM before. With a real pool
that already fills RAM to the pool's own margin (about 3 GB left), free RAM was lower with the lock in three of four pairs (by 0.2, 0.5
and 0.8 GB) and higher in one (by 0.3), and a few MB are written to the page file with and without it. Other teams' compiles ran beside
these, so the differences are not cleanly the lock's. Nothing was paged in bulk in any run. In these runs free RAM is at 2.4 to 3.2 GB
with or without the lock: that is the pool's own size rule, not this change.

## The slip, and what it found
The first build locked layers until Windows refused: 15.6 of 17.4 GB, then nothing was left for the engine's own page-locked buffers, and
prompts fell back to 16 tokens at a time (about 200 tok/s). **This PC gives one program about half its RAM as page-locked memory** (31 GB:
about 15.6 GB), whatever is free. So today's single request for 18.4 GB can never succeed here, and no layout can lock more than
about 14.3 GB of experts. Fixed with limit (3) and the give-back after a refusal; the 8 GB runs above are all after the fix.
Not checked on another PC: whether "half" holds for 16, 64 or 128 GB of RAM (it is the driver's or Windows' rule, not ours).

## Should they be on by default? (the builder's reading of the evidence)
- `TIERLM_PIN_PARTS=1`, fixed RAM experts: **yes** for NVIDIA. 3,300 to 5,700 tok/s on the 8 GB layout, the same reading, replies the same,
  no more RAM taken from Windows, a refusal handled. Nothing changes where one request already works.
- `TIERLM_PIN_PARTS=1`, RAM pool: gains 35% in the test pool, but with a real pool free RAM ran up to 0.8 GB lower in three of four pairs. Wants one clean look
  with nothing else running before it is on by default; the margin (9 GB counted before the pool's ordinary part is filled) may need to count the pool itself.
- `TIERLM_Q4X_PREFILL_STAGE`: worth 2 to 3% on top of the lock on the 8 GB layout and about 15% on the pool; alone 5 to 15%. 2 threads are enough.
  On with the lock; costs 128 MB of locked RAM.
- 5090: not timed there. With everything in VRAM none of this code runs.

## Does it compile for every card?
`scripts\check-cards.bat nvidia`: ok (sm_75, 86, 89, 120). `scripts\check-cards.bat amd`: engine ok (11 targets, RX 5000 to 9000), app ok (RX 9070 family).

## Not tested
- AMD: compiles; never run on an AMD card. The code is the same there (ROCm's page-locked memory and copy calls).
- A PC with less RAM (16 GB), or where the lock is refused for real at an unexpected point (only the test switch and the first build's real refusal).
- Models over 128K, pictures, replies with guessing on. Chad's own chat-page test.
- NemoChonk and Qwen3.6 speeds off against on (only their reading was compared).
- 256K context.

## Not explained
- The RAM pool's "off" speed moves between starts: 4,413 to 4,601 in three starts, 5,058 to 5,081 in one (the measurement record had 4,962 to 5,085).
- The one reply text above. NemoChonk's first read after a load depending on the start.
- Why locking the whole test pool lowers free RAM by 2.2 GB (10.8 against 13.0) when the pool is held in RAM either way.

## Files
`lock.sh` (the card's lock), `build.sh`, `run.sh` (one load), `acc.sh` (the chances), `jobs.sh` and `queue.sh` (what ran, in which order),
`q1.sh` (the first three loads), `reply.py`, `ram.py` and `ramsum.py` (free RAM twice a second), `table.py` (the tables from the logs).
`free-ram.txt` (every run's free RAM), `stage-bench.txt` (the buffer bench). Logs, as with the measurement record, outside the repo:
`C:\dev\referee\ramx` (`*.err`, `*.ram`, `acc-*.txt`, `queue*.log`, `reply-*`, `build*.txt`, `cards-*.txt`).

About the lock: it was asked for once a second as agreed until 04:25. Two other queues asked every 3 to 10 ms and this one had no turn for
58 minutes, so from 05:05 it asks every 10 ms too (written in `lock.sh`). It still leaves 20 seconds after each of its own jobs.
One NemoChonk job was stopped by hand after 14 minutes (it read prompts 16 tokens at a time, a path this change is not in).
