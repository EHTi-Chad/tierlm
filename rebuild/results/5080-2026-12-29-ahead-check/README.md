# Independent check: experts sent ahead of the picks (`TIERLM_Q4X_PREFILL_AHEAD=1`). On by default?

Dec 29, 2026, 3:55 to 8:50 PM, the 5080 PC (RTX 5080 16 GB, 31 GB RAM). Claude's measurements, not Chad's, by an agent that did
not build it. Everything is measured on this one PC unless it says otherwise. 128K context, f16 context memory everywhere.

## After this check: fixed, and on for Qwen4 NVFP4 only (Dec 29, 9:30 PM on; the rest of this page is 0.9.16 as published)

The likely cause below is proven. `pfa_send` compared places by number, but a place lies at its number times the layer's own expert
size, so where the next layer's experts have another size its copy landed on bytes still being read. It now compares bytes. Two builds
of the same code (RTX 50, every weight type), one without the fix and one with it; server, whole card, 128K, f16, users' settings:

| UD-Q4_K_M, switch on | Codes right |
|---|---|
| without the fix, 2 starts | 26/32, 28/32 |
| **with it, 4 starts** | **32/32 each: 128 of 128** |
| with it, no switch given | 32/32, and it stays off by itself |

**On by default for Qwen4 with every expert in NVFP4** (`=0`: off; `=1`: on for other models too). NVFP4 with no switch given:
- Codes, one start each: 39 of 39 on the whole card, held to 12,000 MB and held to 8,000 MB.
- Whole card, experts held, no guessing: 16 of 16 greedy texts the same off and on. Held to 8,000 MB, 40 lengths: same bytes off, on
  and poison (`42e797c7`, as before the fix).
- Held to 8,000 MB, `tierlm-logits`, medians, off / on / on / off: 4,096 tokens 6,790 / 7,882 / 7,734 / 6,811 tok/s; 40,000 tokens
  5,978 / 6,942 / 6,824 / 5,978. About 15% faster, as before the fix.

Not run: the 5090, RTX 20 to 40, AMD, 256K, the chat page, a KV type but f16, pictures, UD-Q4_K_M at 8 or 12 GB, its speed with the fix.
Compiles for RTX 20 to 50 and the 11 AMD targets (`check-cards.bat`), not run there.
Script and outputs: `fix/` (`fix.sh`; its `ahead.py` and `run.sh` are the ones here with the program's folder from `BIN`).

## Verdict

**Not for every model. As built, the switch gives wrong answers with UD-Q4_K_M.** `=1` turns it on for every Qwen-type model with
experts in RAM, so it must not go on by default as it is.

| Model | Right? | Prompts | On by default? |
|---|---|---|---|
| Qwen4-35B-A3B **NVFP4** | yes: 309 of 309 codes, same bytes, same texts | +16 to 17% at 8 GB (`tierlm-logits`); in the server +7 to 9% (8 GB), +16 to 21% (12 GB), +9 to 11% (whole card) at 60,000 tokens | **yes, for this file type only** |
| Qwen4-35B-A3B **UD-Q4_K_M** | **NO: 24 of 136 codes wrong with it on, 0 of 104 with it off** | 4 to 6% **slower** | **no** |
| Qwen3.6-35B-A3B **Q6_K** | yes: 40 of 40, same bytes | 8 to 12% **slower** | **no** |

## The programs
- Server: `dist\tierlm-0.9.16-windows\tierlm-server.exe` (Dec 29, 14:00), as published, with its own web folder.
- `tierlm-logits.exe` from `build-release` (13:50:33). It carries no version text. Taken as the 0.9.16 code because it has this work's own
  messages, and the engine's object file it was linked from (13:50:33) is older than the 14:00 server, which is byte for byte the zip's.
  The commit `abac34d` was made at 13:59:51, after the compile, so "built from abac34d" rests on that order, not on a stamp.
- Both copied to `C:\dev\referee\check-ahead\bin` before any run. The four prompt paths of 0.9.16 are on, untouched.

## 1. The fault: UD-Q4_K_M in the server
Users' settings (whole card, DFlash 4, lookup 4, experts following, greedy, thinking off). A hidden 5-digit code in a text of 2,300 to
60,000 tokens, a new chat each. Every start:

| Start | Codes right |
|---|---|
| off: `q4ks-off`, `k-off1`, `k-off2`, `k-off3` | 8/8, 32/32, 32/32, 32/32 |
| **on:** `q4ks-on`, `k-on1`, `k-on2`, `k-on3`, `k-on4` | **6/8, 30/32, 28/32, 28/32, 20/32** |
| on, `..._PLAIN=1` (each copy waits for the whole layer before): `k-plain1`, `k-plain2` | 32/32, 32/32 |
| on, `..._POISON=1`: `k-onp` | 32/32 |
| experts held, no guessing: `kf-off`, `kf-on` | 32/32, 32/32, 33 of 33 texts the same |

The wrong answers are near misses (45435 read as 45535, 87153 as 87173) or worse (37548 as 32768, 57390 as 55123). They change from
start to start, so it is a matter of timing. No error is printed.

**To repeat:** `bash lock.sh me bash jobs4.sh k1` (about 4 minutes; `k-on1` against `k-off1`).

**The likely cause, from reading the code (not proven by a changed build).** A place in the ring is found as place number x the bytes of
THIS layer's experts (`pfa_at(k) + s0 * es[k]`), but what a copy waits for is kept by place number (`pfa_hold`). When two layers' experts
differ in size, the same number means other bytes, so a copy can land on an expert the layer before is still reading. UD-Q4_K_M's experts
change type at layer 8 and at layer 32; NVFP4 and this Q6_K have one type in all 40 layers. `PLAIN=1` takes the partial waiting away and
the misses stop, which fits. The poison test cannot see it: its fills make every later copy wait for the end of the layer, which hides
the fault. **Any file whose layers' experts differ in type is exposed**, most of unsloth's UD files among them (estimate).

**`tierlm-logits` did not show it:** 40 lengths the same bytes off, on and poisoned; 121 lengths differ only at 4,110 tokens, where two
"off" runs differ too. Why it needs the server is not explained. The builder's kind of test would have passed this file.

## 2. NVFP4: right
| | off | on (path ran, by the log) |
|---|---|---|
| Codes, server, all layouts (whole, 12 GB, 8 GB), 2,300 to 60,000 tokens, continued chats of six long turns, second long prompts | 250 of 250 | **309 of 309** |
| Greedy texts, experts held, whole card (`f16`) | | 16 of 16 the same |
| Greedy texts, experts held, 8 GB and 12 GB (`f8-onm`, `f12-onm`; the path made to run by lowering `..._AHEAD_MIN`) | | 16 of 16 and 16 of 16 the same |
| 40 lengths at 8 GB (`l8`): off / on / poison | 42e797c7 | same / same |
| the same with `..._SKIP=1` | | a6fb84c1: differs, so the test is not blind |
| 22 lengths around 2,048, 4,096 and 6,144, 8 GB (`e8`), two "off" | c099d2f7 | same, poison same |
| the same, whole card, experts held (`ef`), two "off" | 0236ec09 | same, poison same |

- With the experts following on the whole card (`e16`), 4,097, 4,100, 4,106, 4,112 and 4,113 tokens give other numbers from start to
  start, **with the switch off too**. Those are prompts whose last few tokens go through the reply step. With the experts held the
  difference is gone. This also fits the 4,106-token length that `check-all` could not explain.
- With users' settings (guessing, experts following) greedy texts differ from start to start, off against off as well; only the codes
  can be compared there.

## 3. Speed of prompts, tok/s
NVFP4 in `tierlm-logits` at 8 GB (`p8`; `TIERLM_VRAM_MB=8000 TIERLM_HOT=live`), three repeat reads:

| tokens | off | on | on | off |
|---|---|---|---|---|
| 1,024 (under the switch's 2,048) | 2184 2614 2629 | 2194 2627 2634 | 2174 2635 2671 | 2203 2633 2660 |
| 4,096 | 6769 6762 6766 | 7957 7968 7975 | 7937 7966 7831 | 6745 6786 6800 |
| 16,384 | 6073 6061 6064 | 7115 6989 7031 | 7126 7010 7041 | 6078 6042 6076 |
| 40,000 | 5931 5917 5943 | 6990 6976 6991 | 6947 6921 6944 | 5944 5970 5973 |

NVFP4 in the server, the two 60,000-token prompts of each start (first / second), order off, on, on, off:

| | off | on | on | off |
|---|---|---|---|---|
| Whole card (`c16`) | 6804 / 8710 | 7440 / 9718 | 7426 / 9669 | 6785 / 8745 |
| 12 GB (`c12`) | 6083 / 7563 | 7077 / 9176 | 7004 / 9144 | 6101 / 7587 |
| 8 GB (`c8`) | 3352 / 3723 | 3585 / 4051 | 3620 / 4118 | 3369 / 3797 |

At 8 GB the server reads 2,048 tokens at once, not 4,096, so the gain is about half of what `tierlm-logits` shows; prompts of about 2,500
tokens gain 1 to 3%.

**The other two, slower** (`q36p`, `q4kp`; experts following, whole card):

| | tokens | off | on | on | off |
|---|---|---|---|---|---|
| Q6_K | 4,096 | 4140 4173 4181 | **3645 3697 3689** | **3634 3677 3670** | 4127 4173 4188 |
| Q6_K | 16,384 | 3933 3938 3931 | **3607 3611 3603** | **3594 3589 3581** | 3946 3942 3936 |
| UD-Q4_K_M | 4,096 | 6360 7575 7579 | **6105 7275 7285** | 5350 6570 6555 * | 5801 7016 7038 * |
| UD-Q4_K_M | 16,384 | 7362 7341 7347 | **6917 6907 6913** | 6196 6225 6313 * | 6789 6793 6790 * |

\* Disturbed: compilers were running, and Windows let fewer layers be page-locked (31 and 35 of 40, against all). Only the first pair
compares like with like. Q6_K in the server is slower too: 60,000 tokens 3407 off, 3152 on (one start each).
A likely reason (estimate): these files' products take longer than the copies, so little waiting is saved, and 12 to 16% of what is sent is
for experts no token picked. In the stage times of UD-Q4_K_M (`pr4k`) "experts" is 278 ms off and 273 on, with 10.7 GB copied off and
12.9 on; for NVFP4 the builder saw it fall by half.

## 4. Replies after a 10,000-token prompt (`r16`, `r8`; NVFP4, 800 tokens, DFlash 4, four starts each way)
Mean of the three replies of a start, tok/s (ms a check):

| | off | on |
|---|---|---|
| Whole card | 266.5 (17.32), 258.8 (17.76), 277.0 (17.43), 267.4 (17.22): **267.4** | 291.5 (18.52), 263.0 (16.67), 267.9 (16.74), 282.7 (17.59): **276.3** |
| 8 GB | 160.3 (26.46), 153.5 (27.49), 163.4 (27.69), 153.8 (27.78): **157.8** | 153.3 (27.96), 156.6 (26.33), 167.0 (26.85), 158.6 (25.65): **158.9** |

No slowdown; the differences are within start-to-start change. Card memory free after a reply: 790 to 802 MiB off and on (whole card).
Free after a prompt was read, by the engine's own log: 554 to 617 MB off, 522 to 573 on, two or three readings a start: no clear change.

## 5. RAM at 8 GB: it runs out, with and without the switch
Least free RAM, MB, server at 8 GB, over a start with two 60,000-token prompts and a long chat (`c8`), and over `s8`:

| | off | on |
|---|---|---|
| after the first 60,000-token prompt (`c8`) | 2195, 2888 | 2471, 2488 |
| the whole start (`c8`) | **111, 536** | **206, 83** |
| `s8` (three 60,000-token prompts among others) | **8** | **21** |

The switch does not change it. But it is worse than the "about 1 GB" in the notes: saved conversations pile up in RAM (each 60,000-token one
about 1.2 GB) until almost nothing is free. No crash and no wrong answer came of it. Compilers ran beside the first
pair of `c8` only; the second pair (83 and 536) and `s8` had none at their start and end.

## 6. Where it must not run
- RAM pool (`pool`, 6,124 experts in 13.1 GB) and pool too small, the rest on the SSD (`ssd`, 4,708 of 6,124 in RAM): the log says "not used"
  with the reason, and the output is the old one (42e797c7 off and on). In the server with experts on the SSD (`ssds-on`): "not used",
  8 of 8 codes.
- NemoChonk (one load, 193 s, on only): loads and answers; its experts are in a pool, prompts are read 16 at a time. **No line says the
  switch was asked for and not used.** Not compared with an "off" load.

## 7. Trying to break it
- **A prompt stopped halfway cannot be tested, because 0.9.16 does not stop one.** When the page goes away, the server reads the whole
  prompt (59,521 tokens in the log), then ends at the first word. Same off and on. The prompts sent right after were right: 6 of 6, on and off,
  whole card and 8 GB. The switch's own clean-up for a failed piece never ran in any test.
- Experts following between six prompts on different subjects, with replies between (`s16`, `s8`): 6 of 6, on and off, both layouts.
- Two connections, whole card (`m16`): 8 of 8, on and off. The known first-load failure and second try happened both ways.

## Slips of mine
- `f8-on1` and `f12-on1` proved nothing: with the experts held the server reads 512 and 1,024 tokens at once there, under the switch's 2,048,
  and the path never ran. Run again with `..._AHEAD_MIN` lowered (`f8-onm`, `f12-onm`), a test setting only.
- `busy.sh` first counted `claude.exe` as a compiler. In logs up to 18:06 take 10 off the number. So compilers were running in `c16a`,
  `c8a` and `l8`, `r16a`'s second half and `edge`; `c8b`, `r8`, `r16b` and `p8` were quiet or nearly (0 to 1). The timed pairs agree across both.
- The first version of the summary at the end of a server start listed only 30 log lines and could leave the "pieces were read" line out
  (`q4ks-on`); the full log has it (27 pieces).

## Not tested
The 5090, RTX 20 to 40, AMD. The chat page itself (API only). Other files with mixed expert types, Qwen3-Next, Flash-Next. UD-Q4_K_M and Q6_K held
to 8 or 12 GB. 256K context, q8_0 context memory. Pictures. A piece that fails midway. Sampling. A build with the fault mended: whether
other faults hide behind it in UD-Q4_K_M is open, though `PLAIN=1` was right 64 of 64 times. The two slower models with `PLAIN` or `GUESS`.

## Files
`ahead.py` (the server test; its parts are listed at its top), `srv.sh`, `run.sh` (`tierlm-logits`), `compare.py`, `busy.sh`, `lock.sh`, `ram.py`,
`ramsum.py`; `jobs.sh` to `jobs6.sh` with their queues `q.sh` to `q6.sh`. `out/`: each job's output, and `q-log.txt`, when each ran.
The full logs are in `C:\dev\referee\check-ahead` on this PC only.
