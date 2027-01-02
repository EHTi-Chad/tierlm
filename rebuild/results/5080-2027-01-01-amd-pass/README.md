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
