# RTX 5080 PC, Dec 25, noon: pictures read by our own kernels on the card

RTX 5080 (16 GB), Ryzen 7 9800X3D, 31 GB RAM. Claude's measurements, not confirmed by Chad.

**What changed**
- `engine/kernels/vision.cuh`, `engine/core/vision_gpu.cu`, `tlm/vision.h`: the vision transformer of the Qwen picture files (`qwen3vl_merger`: Qwen3.5, 3.6, 3.8, Flash-Next, Qwen4) on the f16 tensor cores.
- The weights stay in page-locked RAM as half floats (F32 file: 1,740 MB before, 879 now; BF16: 861) and stream through two places on the card, one block of the transformer each. Between pictures nothing is on the card.
  While one is read: about 170 MB plus 28 KB a patch, so some 390 MB for 1,980 words, 4 patches each (worked out from the code). A model that had room for the picture file on the card no longer puts it there.
- The card has no room, or refuses: the processor reads the picture, the log says so. `TIERLM_OWN_PICS=0`: ggml's graphs, as before; `=1`: ours on AMD too (off there: never run). `TIERLM_VISION_PROF=1`: the time of each step.

## Speed: `tierlm-vision`, a 3840 x 2160 screenshot, ms a read (reads 2 to 5, one start each)
| Words | Ours | ggml, weights on the card | ggml, weights in RAM |
|---|---|---|---|
| 252, F32 file | 27 | 47 to 48 | 138 to 141 |
| 1,008, F32 | 126 | 256 to 257 | 351 to 354 |
| 1,980, F32 | 329 to 331 | 717 to 720 | 828 to 873 |
| 1,980, BF16 | 327 | 671 to 672 | 730 to 735 |

In the server, Qwen3.5-9B, cutting up the image included, ours / ggml's: 400 words 0.05 / 0.17 s (first picture 0.05 / 1.01), 1,980 words 0.44 / 0.94 s. Qwen4 UD-Q4_K_M, 128K, f16, experts in VRAM and RAM: 0.05, 0.45 s.
1,980 words, ms: attention 199, the wide step 67, qkv 24, out 13, rope 11, norms 3, start 1. The first version's attention took 344: its keys and values were read from all over; laid out per head in tiles, the next one fetched ahead, 128 rows a block: 199.
Keeping the scores in registers gave 6% on the first layout.

## Exactness: difference from plain attention on the processor, same file (rms of the difference / rms)
| | Ours | ggml on the card |
|---|---|---|
| 245 words (F32; the first version) | 0.0024 | 0.0022 |
| 252 words (F32) | 0.0089 | 0.0096 |
| 1,008 words (F32) | 0.0153 | 0.159 |
| 1,980 words (BF16) | 0.0283 | 0.154 |

Most of it sits in a few words. Past 256 words ggml's graph changes to its flash attention, and is then 5 to 10 times further off than ours; why wasn't looked into.

## Answers, read by Claude
- Eight coloured quarters: right with Qwen3.5-9B and Qwen4 UD-Q4_K_M, in a folder without `ggml-cuda.dll` and cuBLAS, which nothing asked for.
- The screenshot (figures, a table, 1,980 words): everything right with both but one or two digits of a small 12-digit number. Qwen3.5-9B with ggml's reader: the same answer, word for word, the same digit wrong.

`check-cards.bat nvidia`: ok. AMD's ways through the kernels (shared memory; no tensor cores, for the RX 5000 and 6000) were run on the 5080 with `-DTLM_VIS_SHARED`, `-DTLM_VIS_NO_TILES`: right (0.0103 and 0.0057 at 1,980 words), 331 and 1,014 ms. Not compiled for AMD.

## Not tested
The chat page; the 5090; AMD; Flash-Next, Qwen3.6 and 3.8's own picture files; several pictures in one chat; the "no room" case itself (the processor's turn after a refusal was run: right); more than 1,980 words; RAM too full to lock 0.9 GB; the RTX 20 to 40's code (compiled only).
