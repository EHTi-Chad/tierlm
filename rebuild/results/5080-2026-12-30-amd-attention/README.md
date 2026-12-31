# AMD's prompt attention on the matrix units (`TIERLM_Q4X_PREFILL_ATT_ST=1`), and why short prompts may be slow there (Dec 30, 2026, 5080 PC)

Claude's work, not confirmed by Chad. **Nothing here has run on an AMD card.** The times are an RTX 5080 making AMD's choices (`TIERLM_Q4X_TEST_AMD=1`): not what a Radeon will do.

## What it is
`engine/kernels/attn_st.cuh`, for cards with matrix units (RX 7000 and 9000): the dense attention (as `attn_r.cuh`) and Qwen4's sparse one a whole piece at once
(as `attn_u.cuh`; AMD did it 16 tokens at a time), with its block scores. Context memory f16 or q8_0, heads of 128 or 256.
- AMD's tiles hold a result the other way round from NVIDIA's, so both products are turned over. A lane then owns one query row, and its scores go straight into the next product.
- 50 KB of shared memory (AMD's limit is 64). The next cells' keys and values are asked for before this stage is multiplied.
- Off unless asked for. At load the card's answer is held against the plain kernel's, dense and sparse; if they differ it is not used, and the log says so.

It was the largest part of a long prompt: 376 to 522 of 1,093 to 1,236 ms for 4,096 tokens (`TIERLM_Q4X_PREFILL_PROF=2`).

## The kernel alone, RTX 5080 (`engine/kernels/tests/st_attn.cu`)
Six shapes, dense and sparse, all right; as far from the exact sums as today's kernels (0.0064 against 0.0064, which is the 8-bit output's rounding). 2,048 tokens from cell 4,096, 16 heads of 256:
| | Today on AMD | `k_attn_st` | NVIDIA's own |
|---|---|---|---|
| Dense, ms | 16.9 | 4.3 | 2.4 |
| Sparse, ms | not timed alone | 3.8 | 1.8 |

## In the engine (Qwen4 UD-Q4_K_M, 128K, f16, 8 threads, experts spilling to RAM; both sides with start choice 1 of `amd-test2`)
Prompts, tok/s, experts moving, two starts each; the hidden code found every time:
| Tokens | Off | On | Gain |
|---|---|---|---|
| 381 | 836, 826 | 876, 824 | 2%, within the noise |
| 1,349 | 1,722, 1,699 | 1,657, 1,729 | none |
| 2,893 | 2,360, 2,361 | 2,811, 2,819 | 19% |
| 11,255 | 2,517, 2,510 | 3,338, 3,329 | 33% |

**Is it right?** `TIERLM_Q4X_PF_SPARSE_CHECK=1` did every sparse piece the old way too: 50 of 50 chose the same blocks, the outputs 0.07 to 0.15% apart.
Greedy replies are not the same: 4 of 5 changed (each side gave its own text twice). So the next word's probabilities were compared after 60 prompt lengths, 40 to 6,000 tokens (`raw/ast-kl.sh`):
| | Mean KL | Median | Worst | Same top word |
|---|---|---|---|---|
| Plain attention to the new one, AMD's choices | 0.0284 | 0.0055 | 0.69 | 56 of 60 |
| Plain attention to NVIDIA's own, as NVIDIA | 0.0225 | 0.0053 | 0.46 | 57 of 60 |

About the change NVIDIA's own attention makes, so rounding, not a fault.

With q8_0 context memory (one start, every piece checked): the four hidden codes found, 0 wrong lists in 50 pieces; in 7 pieces up to 2 tokens chose another block
(near ties); outputs 0.09 to 0.21% apart, worst token 0.6%.

## Short prompts on AMD: the likely cause
A short prompt with experts in RAM is mostly copying: 198 of 284 ms for 376 tokens (10.5 GB over the link). The user's 0.9.15 build had no page-locking by parts and no staging buffers.
The same prompts here, tok/s, one start each, only the copying changed:
| Tokens | Page-locked | Staged buffers | As 0.9.15 copies ordinary RAM |
|---|---|---|---|
| 381 | 833 | 492 | 335 |
| 1,349 | 1,716 | 1,130 | 948 |
| 11,255 | 3,312 | 2,598 | 2,175 |

The user had 177 at 512 tokens. **Not proven:** whether his RAM was page-locked in 0.9.15 is not known; his log will say. From `amd-test1` on both are in.

## Tried and left off
`TIERLM_Q4X_ROUTER2=1` with AMD's choices: 41.1 and 42.8 ms a check against 41.7 and 42.0 (code), 32.4 and 33.8 against 32.2 and 32.4 (essay). No gain.

## Not tested
Any AMD card; the other families; greedy text or speed with q8_0; a card held to less VRAM. The first prompt after a load read 57 tokens at 156 tok/s
with it on and 235 off, both times; not looked into. **Not compiled for NVIDIA's older cards after this change** (an AMD-only build): run `check-cards.bat nvidia` before the next NVIDIA release.

## The zip: `tierlm-0.9.17-amd-test3-windows-rx9070.zip`
Code of `e23be68`, gfx1201, 285,274,902 bytes, SHA-256 `7e4efa9e282a0b00474e0761511e26ac8bcb9831f13903f8b52d31b68586af86`. Unpacked on the 5080 PC: the page opens, the four start choices set
the right switches, nothing private found. No model was loaded with it: this PC has no AMD card. The engine compiles for all 11 AMD targets.
