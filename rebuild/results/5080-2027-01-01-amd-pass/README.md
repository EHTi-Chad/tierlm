# One check of Qwen4, ours on AMD's path beside Keyhole's pass (Jan 1, 2027, 5080 PC)

Claude's work, not confirmed by Chad. **Nothing here has run on an AMD card.** Our side is read from `engine/families/qwen4exp/q4x_engine.cu` and timed on an RTX 5080 making AMD's choices
(`TIERLM_Q4X_TEST_AMD=1`, the switches of start choice 1 of `amd-test5`, program of Dec 31). Keyhole's side is read from its source (`ac5ec3a`, in `C:\dev\keyhole-read`, never run) and its own notes.

## Measured here (`raw/run.sh`; Qwen4 UD-Q4_K_M, 6 threads, DFlash, lookup 4, greedy, 800 tokens, one start each)
| | 128K, f16 | 256K, q8_0 |
|---|---|---|
| Code, ms a check | 23.29 (4.85 tokens) | 21.05 (4.32) |
| C++ class, ms a check | 18.77 (4.37) | 16.81 (3.01) |
| Launches and copies in a check | 713 | 713 |
| In a guess, and the drafter's context | 89, 14 | 89, 14 |
| The processor's time to hand the card a check | 2.5 ms | 2.3 ms |
| Layers a check that wait for the processor | 33 to 35 of 40 | 25 to 30 |
| Card waits for the processor, a check | 2.2 to 3.2 ms | 1.1 to 1.7 ms |
| Card idle between check and guess | 1.5 ms | 1.2 ms |
| Experts in VRAM | about 5,770 of 10,240 | not read |

**256K in 8-bit is not slower than 128K in 16-bit with AMD's choices on this card.** So neither the choices nor the context setting explain the Radeon's 27 and 69 ms.

## The two paths, one pass
| | Ours, AMD build | Keyhole |
|---|---|---|
| Kernels and copies | 713 a check, 89 a guess: about 820 | 825 to 900 (its notes) |
| How they reach the card | ROCm replays a recorded list (`hipGraphLaunch`): the check, then the guess, then the kept state: three hand-overs a pass | one Vulkan submission a pass, guesses included; the list is written on another thread while the pass before runs |
| What a launch costs | **not known on a Radeon.** 3.5 us on the 5080 (2.5 ms for 713) | 2 to 3 us (its notes, RX 7900 GRE) |
| Experts in RAM | the card writes the layer's input to RAM (`k_mbx_post`), the processor works, a kernel loops on a RAM word until it is done (`k_mbx_combine`): 25 to 35 layers a check | the picks kernel writes input and picks to RAM and sets an event; the card waits on an event inside the submission; the processor writes its sum into VRAM |
| Wait for the processor, a pass | 1.1 to 3.2 ms on the 5080; **not known on a Radeon** | 0.47 ms (its notes) |
| Copies to and from RAM | inputs in, the report, picks and index keys out; a layer's input and results over the link | embeddings in, a few logits out; a layer's input and picks over the link |
| Share of picks from VRAM | about 90% here (3 to 6 of a layer's 24 to 54 picks from RAM) | 94 to 95% |
| Spare VRAM | 512 MB for other programs; lent experts fill the card ("the card is full") | 500 MB and 0.6 GB left free, "so that Windows does not move its memory into RAM" |

The plan is the same, and so is the amount of work: on the 5080 our AMD path takes 17 to 23 ms a check, Keyhole 10 to 12 on the RX 9070 XT. What differs is what a Radeon with ROCm on Windows makes of it.

## Where the Radeon's time most likely goes (guesses, in this order)
1. **The cost of a launch through ROCm.** About 820 a pass. At 3.5 us each that is 3 ms; at 50 us it would be 40 ms. Nobody has measured it on Windows.
2. **The card's memory over its edge at 256K.** `test5` showed 15.4 of 15.9 GB taken by tierlm. Windows then moves some of it to RAM without saying so, and everything read from there is slow. Would explain why 128K took 27 ms and 256K 69.
3. **The wait for the processor's experts.** Our kernel asks the card's clock and sleeps in a loop, 25 to 35 times a check; on AMD both go through calls never timed.
4. A kernel that AMD's compiler made slow (8-bit attention is the first to look at).

The tester's log settles 2 and 3 as it is (`[ram experts]` lines, the memory lines). 1 and 4 need `TIERLM_Q4X_GAPS=1` and `TIERLM_Q4X_PROF=32`, which are in the program and work in the AMD build.

## Written the same day, all switched off (`4eff2cc`): what test 6 tries
| Switch | What it does | On the 5080 with AMD's choices |
|---|---|---|
| `TIERLM_Q4X_PROBE=1` | at the load, in the log: 1,000 empty launches one by one and as one recorded list, one launch waited for, a word to the processor and back | 5.3 to 6.1 us a launch one by one, **0.7 us in a recorded list**; a launch waited for 9 to 16 us; with the word 12 to 33 us |
| `TIERLM_Q4X_SHARED_SPLIT=1` | in a layer split between VRAM and RAM the shared expert rides in the experts' two launches, as it does with the whole model in VRAM. It took four of its own: 160 a check | with the two below **444 launches a check for 713** |
| `TIERLM_Q4X_HC_FUSED=1`, `TIERLM_Q4X_GDN_MID=1` | older paths, never on: a mixer, and DeltaNet's middle with its two products, as one launch each | 572 for 713 |
| `TIERLM_MBX_CLOCK=32` | the kernel that waits for the processor asks the card's clock at every 32nd look | no change here |
| `TIERLM_FREE_WINDOWS=1` | the card's free memory is never read above Windows' budget for this program; `TIERLM_APPS_MB=1100` and `TIERLM_LEND_MARGIN_MB=1100` then leave 1.1 GB | not run: this card's driver reads right |
| `TIERLM_GRAPH_HASH=2` | developers: a recorded list's launches by kernel | |

Experts held still, greedy, 400 tokens, 6 threads, two starts each (`raw/run2.sh`, `raw/run3.sh`; the second table's runs had the processor to themselves, the first's shared it with a compile):
| | Launches a check | Code, ms a check | Essay, ms a check |
|---|---|---|---|
| Mixers in three launches | 794 | 22.20, 21.12 | 19.34, 17.52 |
| In two (`HC_ST`, test 5's choice 1) | 713 | 21.12, about 20 | 16.33, about 16 |
| Mixer and DeltaNet in one each | 572 | 21.00, 20.65 | 17.22, 18.78 |
| and the lighter wait | 572 | 20.43, 20.26 | 17.02, 18.47 |

| | Launches a check | Code, ms a check | Essay, ms a check |
|---|---|---|---|
| Mixer and DeltaNet in one each, lighter wait | 572 | 20.19, 20.04 | 17.78, 17.00 |
| and the shared expert riding (test 6's choice 3) | 444 | 20.30, 20.18 | 15.74, 16.63 |
| `HC_ST` and the shared expert riding | 585 | 19.11, 19.50 | 15.93, 16.74 |

**On this card the count of launches hardly matters** (0.7 us each). It is written for the Radeon, where nobody knows the cost yet: the probe's line says.
**The text** changes between the rows from character 59 to 284 on (another order of sums in the mixers and the shared expert, as `HC_ST` and NVIDIA's `HC_READ` do); each row gives its own text twice. The start of
the code reply and the end of the essay were read for three launches, one launch and the riding shared expert: they read as text. With the experts held still the card waits 6 to 8 ms of a check for the processor here; not so in normal use.

## Test 6's start choices (`scripts/start-amd-test.bat`; checked from a copy that prints the switches)
All five write the probe, `[q4x gaps]`, `[ram experts]` and the memory lines to the log. 1: as test 5's choice 1. 2: and 1.1 GB of the card left free, by Windows' budget. 3: 2 with the 444 launches and the lighter wait.
4: 1 with every stage timed (slower). 5: none of the newer steps.

## Not tested
Any AMD card. The new switches in normal use (experts moving), with q8_0 context memory, with more than one connection, on other files and families, on an NVIDIA card making its own choices (`SHARED_SPLIT` could serve 16 GB NVIDIA cards too).
`TIERLM_FREE_WINDOWS` was never run.
