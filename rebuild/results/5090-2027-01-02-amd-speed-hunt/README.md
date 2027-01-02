# Where AMD loses time: six finders, three independent checkers, and what the built-in Radeon measured (Jan 2, 2027, 5090 PC)

Claude's work, not confirmed by Chad. No code was changed for it. Six agents read our AMD side beside Keyhole's source (`12e82ac`) and AMD's driver source, a part each (`find-A` to `find-F`). Three others got only the
claims (`CLAIMS.md`), not the reasoning, and tried to prove them wrong (`check-1` to `check-3`). What could be measured here was: gfx1036, two starts at most (`raw/`, probes in `rebuild/referee/amd-probe`).
**No time on an RX 9070 is measured. Every ms marked "est." is worked out.** Goal: 300 tok/s, which at 3.4 words a check is a round of 11.3 ms. `test5` took about 27 ms (128K f16) and 69 (256K q8_0).

## The answer on 300 tok/s
Not shown on paper. With the memory cured and everything below done, the checker's sum is **12 to 19 ms a round, about 180 to 280 tok/s, middle about 220**. Keyhole's 10 to 12 ms on the same card shows the card can do it;
what is missing is kernel time nobody has measured on that chip. The stage times of one RX 9070 run (test 6, choice 4) would say where.

## The list, most worth first
| | What | Worth, a check | Basis | What it takes |
|---|---|---|---|---|
| 1 | **AMD's driver keeps memory we give back, and Windows counts it as ours.** After a long prompt its 1 to 1.5 GB is lost to experts. In test 6 a later long prompt then finds "no room" and is probably read 16 tokens at a time | 0.5 to 1.5 ms est.; prompts up to 3 times slower | **Cause and cure measured here**: 2,210 MB still held after giving back 2,048, 162 with the cure; after one prompt 253 experts lent back, 716 with the cure (one run each). The slow reader was seen here once by itself (10 tok/s for 31), but not proved to come from this | `GPU_RESOURCE_CACHE_SIZE=64` set before the driver starts: a line beside `TIERLM_AMD_COPY_KB` |
| 2 | **Two kernels read one number at a time on AMD**: Q8_0 products (`k_wq8_tc`) and the router | about 3.8 ms est. (2.5 to 6.4) | Machine code, read twice independently. Router here: see below. The product kernel only an RX 9070 can show | No build: `TIERLM_Q4X_TC=0`, `TIERLM_Q4X_ROUTER2=1` |
| 3 | Smaller kernel faults: lane exchanges through shared memory, mixer norm and attention values read singly, RAM picks read one after another | 0.7 to 1.5 ms est. | Machine code, two readers | Our code, same bits; lane exchange (B3) hits every model |
| 4 | The card waits while n-gram rows come from the SSD; NVIDIA's late read is compiled out for AMD | 0.3 to 0.6 ms est. | 5080 | Port it, with the mailbox's clock |
| 5 | Each expert moved into VRAM makes 4 to 6 small copies that wait, into maps no kernel reads | 0 to 0.7 ms est. | Measured: 0.05 ms each against 0.001 from page-locked memory; a move costs 0.55 ms and 0.104 a MB | Drop the writes, keep the tensors (`has_split_experts` looks at them) |
| 6 | The host wakes about 80 us after the card is done, twice a round; our side queue holds the next guess back 150 us | about 0.3 ms | Measured here | Look at a word the last kernel writes; the commit on the main queue, then `DFL_BESIDE`, which also needs `card_reads` opened for the word table |
| 7 | A release gives AMD none of test 6's reply and prompt switches | 0.8 to 1.2 ms est.; prompts +12% at 381 tokens, +73% at 11,255 | 5080 making AMD's choices | On by default once an RX 9070 reads right |
| 8 | Long chats only: the attention indexer | 1.5 to 3.5 ms est. at 128K used, 0 under 2,050 tokens | Machine code | More blocks, reads together |

**Other models:** Gemma 4 and gpt-oss read prompts 16 tokens at a time on every card, DeepSeek V4 too by default (its fast reader: 93 to 20 s for 1,394 tokens on the 5090, Chad's decision). Guessing "with the experts in VRAM" makes
gpt-oss 120B, DeepSeek V4, Qwen3.6 and Inkling 2 20 to 45% slower here (measured; the page leaves it off). MTP models guess one word at a time on AMD when their word table is in RAM (gain not shown here).

## The router's other kernel, measured here
`TIERLM_Q4X_ROUTER2=1`, Qwen4 UD-IQ3_XXS all on the Radeon, 32K f16, no guessing, greedy, 100 tokens, experts held still, in turns: 224.6, 224.8 and 225.0 ms a check as it is, **212.3, 212.9 and 213.0 with it: 5.4% less**
(`raw/measure-R.txt`). The text differs from character 33 (sums in another order, as on NVIDIA) and reads well. An earlier pair (`raw/measure-B.txt`) had experts in RAM in one start and doesn't count.

## The 69 ms at 256K q8_0
Qwen4 UD-IQ3_XXS all on this Radeon: a check took 297 and 299 ms at 128K f16, 298 and 296 at 256K q8_0, 298 and 298 at 128K q8_0. **The setting itself costs nothing**, as on the 5080. So memory past Windows' limit stays the first suspect; a kernel
slow only on gfx1201 can't be ruled out here. By the units in Keyhole's notes test 5 stood about 1,000 MB over, not near zero (`find-E`).

## The RX 9070 XT's slow short prompts (166 tok/s)
By the work itself 512 tokens should take 0.35 to 0.65 s (est.); they took 3.1. The 5080 reads 145 to 174 tok/s when it goes 16 at a time. So that reader is the likely cause; one line of a log says it ("a prompt is read 16 tokens at a time").

## Checked and dropped
- A pause at every 129th kernel, where the driver cuts a list: none seen (A4).
- Kernels side by side with `hipExtAnyOrderLaunch`: works, but the installed runtime ignores it in recorded lists, which our replies use (A5).
- Other copy sizes (`TIERLM_AMD_COPY_KB` 0, 256) and rare experts to the processor in prompts (`TIERLM_Q4X_PREFILL_CPU=2`, its first run; the reply read as text): 29 to 34 tok/s against 31 to 33. No link on this device, so an RX 9070 could differ.
- Fewer launches: `HC_ST`, `HC_FUSED` and `GDN_MID` don't run on UD-IQ4_XS and don't say so; choices 1 and 3 hardly differ on that file (B6).

## What could not be shown here
The test 6 fault from start to finish (`raw/measure-N.txt`): held to 15 GB, test 6's way, the cured way and test 5's way all read 16 tokens at a time at 11 to 14 tok/s, because AMD's driver counts our memory twice on built-in graphics.
