# Where the experts' time in a reply goes with AMD's choices, Dec 31, 2026, 5080 PC

Claude's work, not confirmed by Chad. **Nothing here has run on an AMD card:** an RTX 5080 making AMD's choices (`TIERLM_Q4X_TEST_AMD=1`) with the new mixers (`HC_ST`). Ryzen 7 9800X3D, 31 GB RAM, 8 threads.
Qwen4 UD-Q4_K_M, 128K, f16, greedy, experts spilling to RAM. No engine code was changed. Timer: `TIERLM_Q4X_GAPS=1`.

## In short
- With the experts **held still**, the card waits 12 to 22 ms of each check for the processor. In **normal use** (VRAM experts following the reply) it waits 0.3 to 4 ms. The "22 of 33 ms" noted before came from a held run and isn't real use.
- `TIERLM_RAMX_SHARE=auto` (the card fetches some RAM experts itself): 9 to 13% shorter checks held still, **no gain in normal use**. Stays off.
- `TIERLM_Q4X_TIER_T=1` (experts on the int8 matrix units): slower. Stays off.
- With NVIDIA's own choices a check takes about as long: for replies, this test shows no large AMD piece still missing.

## Held still (`exp-emu.sh`, 400 tokens, two starts each)
| | Code, ms a check | Essay, ms a check | Card waits, ms | Code, essay tok/s |
|---|---|---|---|---|
| AMD's choices | 28.00, 27.91 | 35.73, 35.72 | 11.9 to 21.8 | 159, 57.1 |
| and sharing | 25.41, 25.49 | 31.00, 31.01 | 3.1 to 5.1 | 159, 60.0 |
| and tiles for the experts | 30.55, 30.55 | 38.23, 38.20 | 7.2 to 18.1 | 130, 54.8 |
| NVIDIA's choices | 26.44, 26.64 | 32.95, 33.39 | 13.1 to 21.5 | 186, 56.1 |

The text differs between rows, so guesses kept differ too: compare ms a check.

## Normal use (`exp-real.sh`, 800 tokens, lookup 4, the same learned experts at each start)
| ms a check | Python | C++ class | Essay |
|---|---|---|---|
| AMD's choices, three starts | 21.14 21.89 21.07 | 16.00 17.44 17.62 | 13.00 13.01 13.35 |
| Sharing, the two starts where it ran | 21.20 21.52 | 15.30 17.52 | 13.22 13.19 |
| tok/s, AMD's choices | 220 234 230 | 219 227 248 | 147 145 144 |
| tok/s, sharing | 199 216 | 184 235 | 144 142 |

At the third sharing start (turn 2) `auto` measured 3 GB/s from RAM to the card and turned itself off. Why it read so low once is not known; `auto` can't be relied on as it is.

## The stages in normal use (`exp-prof.sh`, one start each; the stage timer adds some time)
| ms, 8 tokens wide (AMD: 288 checks, NVIDIA: only 32) | AMD's choices | NVIDIA's |
|---|---|---|
| Whole check | 16.9 | 20.2 |
| Experts, waiting for the processor included | 8.0 | 9.7 |
| DeltaNet in | 1.8 | 1.5 |
| Router, shared expert, head | 0.9, 0.8, 0.8 | 0.7, 0.7, 0.6 |
| n-gram rows, waited for inside the check | 0.1 | 2.9 |

2 tokens wide: 11.0 against 12.1 ms, experts 3.8 and 3.7. Mean wait for the processor over all widths 2.4 and 2.2 ms a check.
AMD waits for the n-gram rows (SSD) before the check instead: 1.05 to 1.35 ms in the lines read. NVIDIA's late rows (`LATE_PLE`) move that wait into the check; no gain from it shows here.

## Not tested
Any AMD card; other files, 8-bit context memory, several connections; cards of 8 GB, where more experts sit in RAM and sharing may still pay (Dec 27: 1.08 ms of 25.1 less, held to 7.6 GB).
