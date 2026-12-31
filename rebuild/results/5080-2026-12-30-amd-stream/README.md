# AMD's streamed prompt products (`TIERLM_Q4X_PREFILL_STREAM=1`): written, the same bits, off (Dec 30, 2026, 5080 PC)

Claude's work, not confirmed by Chad. **Nothing here has run on an AMD card.** The times are an RTX 5080 making AMD's choices (`TIERLM_Q4X_TEST_AMD=1`): they show
the logic is right and the shape is faster, not what a Radeon will do. In the `0.9.17-amd-test2` zip, not in `amd-test1`.

## What it is
`engine/kernels/gemm_st.cuh`, our AMD version of `gemm_q8.cuh` and `gemm_u8.cuh`, for cards with matrix units (RX 7000 and 9000). RX 5000 and 6000 have none: nothing changes there.
- 52 KB of shared memory (AMD's limit is 64; NVIDIA's version takes 72 to 88).
- AMD has no copy that fills shared memory by itself. Here a thread asks for the next stage's numbers before it multiplies this one, and they wait in registers.
- Q8_0 is read as the file has it. Other types are unpacked once a piece (from 192 tokens), not again for every 64 columns.
- On only when asked for, and when the card's matrix units pass the check at load. The log says "the streamed products have run".

## The kernel alone, RTX 5080 (`engine/kernels/tests/st_gpu.cu`, 18 cases: Q8_0, Q4_K, Q6_K)
Every output bit-identical to `k_gemm`, odd sizes included. 8192 x 2048 by 4096 tokens, ms:
| | Plain | Matrix units (`PREFILL_TC`) | Streamed |
|---|---|---|---|
| Q8_0 | 4.63 | 3.36 | 1.22 |
| Q4_K | 4.48 | 3.46 | 1.21 |
| Q6_K | 4.44 | 4.39 | 1.48 |

## In the engine (Qwen4 UD-Q4_K_M, 128K, f16, 8 threads, experts spilling to RAM; both sides with the steps of start choice 1)
Prompts, tok/s, experts moving, two starts each; the hidden code found every time:
| Tokens | Off | On | Gain |
|---|---|---|---|
| 381 | 796, 815 | 846, 843 | 5% |
| 1,349 | 1,548, 1,580 | 1,678, 1,713 | 8% |
| 2,893 | 2,127, 2,123 | 2,361, 2,340 | 11% |
| 11,255 | 2,256, 2,250 | 2,522, 2,516 | 12% |

Greedy, experts held still, off and on twice each: **the same text in all 4 runs** for five prompts (35 to 57 tokens, 2,963 and 12,507). The 2,963-token prompt read at
2,123 and 2,116 off, 2,337 and 2,054 on: one of the two was slower, not explained. Replies: no change.

A first text run differed (character 11 and 582). It had no warm-up, and its two sides had 3,441 and 3,611 experts in VRAM: an expert on the processor rounds differently.
With the warm-up all had the same number.

Much less than the kernel's own gain: the dense products are only part of a prompt. As NVIDIA the same file read 11,255 tokens at 3,873 (Dec 28); the wide attention reader is the next part.

## AMD's compiler
`check-cards.bat amd`: all 11 targets and the RX 9070 app. `nvidia`: RTX 20 to 50. In the machine code (gfx1201, gfx1100) nothing waits for the next stage's loads before
the first product, and no registers go to memory: 131 to 179 of 256 used.

## The zip with it: `dist\tierlm-0.9.17-amd-test2-windows-rx9070.zip` (replaces `amd-test1`; not published)
284,781,450 bytes, SHA-256 `e7cf13e108b4ef3e35c90ef5bb43c8f3c1987c57e42299d55aaaebce5409f4f3`, engine code of `5d8a4dd`, gfx1201 alone (RX 9070 XT, 9070, 9070 GRE).
Start choices: 1 everything; 2 as his last test; 3 as 1 without the streamed products; 4 no matrix units. Checked here, without an AMD card: it unpacks, the program starts and
its page opens, the four choices set those switches (from a copy of the start file that prints them), and no private name or folder was found in it.

## Not tested
Any AMD card; the other families; a card held to less VRAM; the short-prompt cut (`gemm_cut`, still NVIDIA only).
