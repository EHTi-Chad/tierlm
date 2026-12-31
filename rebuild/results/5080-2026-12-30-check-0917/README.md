# RTX 5080, Dec 30: 0.9.17's new Qwen4 defaults, and the page's VRAM figures with a model loaded

Claude's runs, not confirmed by Chad. RTX 5080 16 GB, driver 616.56, Ryzen 7 9800X3D, 31 GB RAM. Qwen4-35B-A3B NVFP4, 128K, f16, 8 threads, DFlash 2.
The plan: `rebuild/plan/5080-check-0.9.17.md`. **Both parts done; the new defaults can stay on: the same text, never slower.**

## 1. The published zip, new switches on against off
`tierlm-0.9.17-windows.zip` from the GitHub release, SHA-256 `12847b80...` as published. `ab.py`, 600 tokens a reply, greedy, two starts a side, in turns. tok/s (ms a check):

| | Prompt | On | Off | Gain | Text |
|---|---|---|---|---|---|
| Whole card, experts held still (step 4) | code | 129.5 (36.8) | 126.7 (37.6) | 2% | the same in all 4 runs |
| | C++ class | 112.6 (31.5) | 109.7 (32.4) | 3% | the same |
| | essay | 80.4 (23.6) | 77.9 (24.3) | 3% | the same |
| Held to 7,990 MB, experts held still (step 7) | code | 89.1 (46.8) | 87.3 (47.7) | 2% | the same |
| | C++ class | 86.3 (48.3) | 84.7 (49.2) | 2% | the same |
| | essay | 45.2 (46.4) | 44.3 (47.3) | 2% | the same |
| As users have it, experts moving (step 6b) | code | 247.7 (18.7) | 235.6 (20.2) | 5% | not compared |
| | C++ class | 247.2 (15.6) | 232.2 (17.5) | 6% | not compared |
| | essay | 134.5 (14.9) | 125.9 (15.8) | 7% | not compared |

- **Step 6 as the plan had it is not a fair test, so it was run again (6b).** `TIERLM_Q4X_PICKS=0` does more than undo the new default: with experts in RAM it
  also stops the VRAM experts following the reply (9 moved, against 349 to 1,761 a reply). With it in "off" the gains read 5, 16 and 7%. In 6b "off" leaves it out.
  A user should not be told to set `TIERLM_Q4X_PICKS=0`.
- With experts moving, the text depends on when each one moves, so words a check differ from run to run: ms a check is the fairer figure there.
- The log of "on" names `TAPS_ONE`, `GDN_ONE` and `COMMIT_ASYNC`; `ATTN_ONE` has no line, as it should on a card this size. `PLAN_FAST` says nothing, because with
  experts split between VRAM and RAM no layer can use it; `GROUP` and `PICKS` have no line of their own. So those three are not shown to have run by the log.
- Starts and ends of the "on" replies were read: right. The replies stop at 600 tokens; no whole program was run.

## 2. The page's VRAM figures (`vram.py`, build of `rebuild` for RTX 50 only)
| MB | Model | Lent experts | Context memory | Working memory, drafter | tierlm, all | Windows' count | Free |
|---|---|---|---|---|---|---|---|
| Whole card: loaded | 9,194 | 0 | 243 | 2,129 | 11,566 | 11,596 | 3,602 |
| after 500 tokens | 9,194 | 4,622 | 243 | 635 | 14,694 | 14,724 | 499 |
| after a prompt of 12,061 | 9,194 | 162 | 423 | 669 | 10,448 | 10,478 | 4,761 |
| Held to 7,990 MB: loaded | 3,656 | 0 | 243 | 2,025 | 5,924 | 5,957 | 9,285 |
| after 500 tokens | 3,656 | 3,146 | 243 | 654 | 7,698 | 7,731 | 7,511 |
| after a prompt of 12,061 | 3,656 | 162 | 423 | 649 | 4,890 | 4,923 | 10,319 |

- `known` is true every time. tierlm's part is 30 to 33 MB under Windows' count for the process (the counter behind Task Manager's "Dedicated GPU memory").
- The parts always make the total, but that proves little: "working memory" and "other programs" are worked out as what is left. The comparison with Windows is the check.
- The box and the bar change by themselves after a reply, without a reload (11.0 to 15.4 GB).
- Right after a long prompt some 4 GB is free: the experts lent there made room for the prompt, and the next reply takes it again.
- **With a VRAM limit** the page gives the whole card's total and free, and says nothing of the limit: 7.5 GB free can look like a fault. Not changed.

**Found and fixed: the copied line and the RAM box left out part of the RAM.** They counted the weights (12.7 GB); Windows counts 15.9 GB for tierlm. By Chad's rule
(everything tierlm uses, one number for each of VRAM, RAM and SSD) the line now reads:
`VRAM 14.3 GB of 15.9 GB used / RAM 14.8 GB of 31.1 GB used / SSD 19.1 GB`. The parts stay in Model info and the copied table. New: `mem` in `/api/info`
(`Model::cards_now`, `process_ram_bytes`). RAM was the same as Windows' figure to the byte. The page's memory figures now count as cards and Windows do, so a 16 GB card says 16, not 17.1.
**Not tested:** several cards (the total is written, "at least" is shown where Windows can't tell two cards of one name apart), AMD, no card, Linux.

Raw: `raw/`. Prompts of 12,061 tokens with a hidden code: 6,480 tok/s on the whole card, 4,121 held; both codes right (one run each).
