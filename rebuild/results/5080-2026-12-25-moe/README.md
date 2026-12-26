# Qwen3 MoE and OLMoE on our engine (Dec 25, 2026, evening, RTX 5080 PC)

Claude's measurements, not confirmed by Chad. RTX 5080, Ryzen 7 9800X3D, 31 GB RAM. 16-bit context memory, greedy, no guessing.
Files: OLMoE-1B-7B-0125-Instruct Q4_K_M (its own limit: 4,096 tokens), Qwen3-30B-A3B Q4_K_M (its own limit: 40,960).

What is new: routed experts without a shared one; OLMoE's norm over a token's whole row of queries (and keys) instead of head by head, in the step and
in the prompt reader. Mixtral takes the same path and is no longer refused, but no Mixtral file has ever been run.

## Right? Against the exact answer (`plain_ref`, which now reads Q4_K, Q6_K and NVFP4, and works out experts)

Distance (mean KL) and how often the likeliest next word is the same. "Prompts": 15 lengths from 17 to 300 tokens, read at once.

| | Word by word, 300 tokens | Prompts |
|---|---|---|
| OLMoE, all on the card | 0.0035, 97.3% | 0.0048, 93.3% |
| OLMoE, 2,000 tokens | 0.0042, 95.8% | 0.0017, 100% (20 lengths to 2,000) |
| OLMoE, card limited to 3 GB, experts in RAM | 0.0035, 96.0% | 0.0049, 93.3% |
| OLMoE, experts as NVFP4 (test file), against that file's own exact answer | 0.0051, 96.3% | 0.0027, 100% |
| Qwen3-30B, experts in VRAM and RAM | 0.0037, 97.3% | 0.0020, 100% |
| Qwen3-30B, 2 layers on the SSD | 0.0037, 97.3% | 0.0043, 93.3% |
| Qwen3-30B, 5 GB RAM pool, the rest on the SSD | 0.0043, 97.7% | 0.0027, 100% |

A control: the Q4_K_M file's answers held against the NVFP4 file's exact answer: 0.039, 89%. Checked again after the shared attention code changed: Llama 3.2 1B
and Qwen3 4B, the same distances as before; Qwen4 NVFP4 the same text and speed as preview 8 (78.6 78.5 against 78.8 78.8).

A code hidden in the middle of a long prompt: found by Qwen3-30B at 2,054, 12,054 and 38,054 tokens (4,170, 4,244 and 3,012 tok/s), by OLMoE at 1,052 and 3,552.

## Speed (`speed.py`; replies: two of 200 tokens)

| | Prompts, tok/s (tokens) | Replies, tok/s |
|---|---|---|
| OLMoE Q4_K_M, all on the card, two starts | 5,101 (117), 13,161 (917), 14,365 (2,017), 14,105 (3,017) | 508.8 509.2 / 510.8 509.8 |
| OLMoE NVFP4 test file, the fast RTX 50 kernels, two starts | 11,032, 21,669, 22,297, 21,729 | 587.1 587.2 / 586.5 586.9 |
| The same, plain kernels (`TIERLM_Q4X_EXP2=0`, `TIERLM_Q4X_PREFILL_FP4=0`) | 7,698, 18,868, 19,760, 19,414 | 551.6 551.5 |
| Qwen3-30B, 48% of the expert work in VRAM, two starts | 916 (116), 3,765 (916), 4,960 (2,016), 4,806 (6,016) | 64.6 64.4 / 65.6 65.8 |
| The same, VRAM experts following the conversation, two starts | 4,681 (916), 5,019 (6,016) | 119.4 130.6 / 93.5 99.8 |
| The same, 5 GB RAM pool, the rest on the SSD | 812 (916), 930 (2,016) | 38.6 90.4 |
| 17 layers on the SSD, no pool (following off) | 221 (916), 196 (6,016) | 37.0 37.4 |

- The NVFP4 file is a TEST file made here from the Q4_K_M one (`rebuild/referee/to_nvfp4.cpp`), so its speed is real but its quality isn't NVIDIA's.
- "On the SSD" with a limited PC (`TIERLM_TEST_PC_RAM_MB`): Windows may still have had parts of the file in memory, so a cold drive is slower.
- With following off and layers on the SSD, prompts are read 16 tokens at a time: slow.

## Tried, no gain
Leaving out the experts' empty blocks for the shared expert these models don't have: 510 tok/s either way. Taken out again.

## A slip of the test
`TIERLM_PROMPT_LENS` does nothing together with `--step`: the first "prompt" numbers were the step's, to the last digit. Without `--step` it showed that OLMoE's
prompts were wrong (first word right 2 times in 15): the prompt reader has its own copy of the attention's first kernel, without the new norm.

## Not tested
AMD (not compiled); the chat page; sampling, guessing; any other file or weight type; NVIDIA's own NVFP4 files of these models; a KV type but f16; OLMoE from
the SSD; Mixtral; other cards (compiled for RTX 20 to 50); several connections (refused).
