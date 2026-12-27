# The plain matrix kernel for dense models on the 5090 too, Dec 27, 2026, morning

Claude's measurements, not confirmed by Chad. RTX 5090, Ryzen 9 9950X3D, f16 context memory, no other work on the PC while timing.
`TIERLM_Q4X_TC=1`: the int8 tensor cores (the default on the 5090 until today, for Q8_0 weights). `=0`: the plain kernel. Without the switch, dense models now take the plain one on every NVIDIA card.

## Speed
A plain word, `tierlm-logits --gen`, ms (the last two groups of 64 words):

| Model | Plain kernel | Tensor cores |
|---|---|---|
| Qwen3.8-27B UD-Q8_K_L, 4K, starts in turns 0 1 0 1 | 19.66 19.71, 19.69 19.71 | 20.72 20.73, 20.71 20.74 |
| SenseNova-Loop-9B Q8_0, 8K (Dec 27, 1:21 AM) | 11.84 | 12.98 12.95 12.95 |

3 guesses (MTP), through the server (`pair.py`), temperature 0, 500 tokens: C++ class / whales essay / Python module. tok/s, tokens a check, ms a check (guessing + checking), every start in order:

| Model | Kernel | C++ | Essay | Python |
|---|---|---|---|---|
| SenseNova Q8_0, 128K | plain | 147.4, 2.5, 4.1+12.8 | 111.1, 1.7, 3.4+12.4 | 171.8, 2.9, 4.3+12.8 |
| | tensor cores | 142.1, 2.5, 4.3+13.5 | 104.2, 1.8, 3.7+13.2 | 159.8, 2.9, 4.5+13.4 |
| | tensor cores | 141.9, 2.5, 4.3+13.5 | 104.1, 1.8, 3.7+13.2 | 159.6, 2.9, 4.5+13.4 |
| | plain | 147.6, 2.5, 4.1+12.8 | 111.1, 1.7, 3.4+12.4 | 171.7, 2.9, 4.3+12.8 |
| | the new build, no switch (plain) | 147.9, 2.5, 4.1+12.8 | 111.1, 1.7, 3.4+12.3 | 172.8, 3.0, 4.3+12.8 |
| | the new build, tensor cores | 142.2, 2.5, 4.3+13.5 | 104.2, 1.8, 3.7+13.2 | 159.8, 2.9, 4.5+13.4 |
| SenseNova Q8_0, 128K, no guesses, the new build | plain | 84.3 | 84.4 | 84.4 |
| Qwen3.8-27B UD-Q8_K_L, 8K, one start each | plain | 133.8, 3.5, 4.6+21.7 | 90.0, 2.3, 4.3+21.0 | 135.3, 3.6, 4.9+21.7 |
| | tensor cores | 133.0, 3.5, 4.7+21.6 | 96.5, 2.6, 5.1+21.5 | 134.5, 3.6, 5.0+21.5 |

The two kernels round differently, so greedy texts part: the 27B's essay is another text (2.3 against 2.6 tokens a check), not a slower check.

## Right?
Against the exact answer (`plain_ref`), mean KL, worst, same first word:

| Setup | New default | Tensor cores |
|---|---|---|
| SenseNova Q8_0, 749 tokens word by word: on the card; 9,000 MB and RAM; the same and the SSD | 0.00204, 0.0629, 98.0%, all three | 0.00248, 0.2475, 97.3% (Dec 26) |
| its whole prompts, 21 lengths: on the card; RAM | 0.00225, 0.0090, 100%, both | 0.00222 (Dec 26) |
| its MTP block, 300 tokens | 0.00040, 0.0103, 99.3% | 0.00038 (Dec 26) |
| Qwen3.8-27B UD-Q8_K_L, 160 tokens word by word | 0.00034, 0.0057, 99.4% | 0.00063, 0.0100, 99.4% |
| its whole prompts, 6 lengths | 0.00039, 0.0007, 100% | - |
| Qwen3.8-27B Q6_K, 160 tokens (no Q8_0 weights: the switch changes nothing) | 0.00053, 0.0056, 99.4% | - |

The 27B's rows are from the full build of `f6e828a6` with the switch set (the quick build leaves out Q5_K, which this file has); SenseNova's from the new code.
**The test was wrong first:** `plain_ref` ran the draft block as a 65th layer, and the 27B scored 0.103 with both kernels. Fixed: the count less `nextn_predict_layers`.

Both compile checks passed with this code: RTX 20 to 50, the engine for all 11 AMD targets, the whole AMD app for the RX 9070 family. AMD is compiled only; the change is for NVIDIA cards.
