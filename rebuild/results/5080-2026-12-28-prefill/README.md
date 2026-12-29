# RTX 5080 PC, Dec 28, 2026, late evening: prompts, the dense products in whole numbers

RTX 5080 (16 GB), Ryzen 7 9800X3D, 31 GB RAM. Claude's measurements, not confirmed by Chad. Qwen4-35B-A3B NVFP4, 128K, f16, no guessing, quick build (`build-dev`, RTX 50). Nothing here ran on the 5090.

## Where a piece of 4,096 tokens goes on this PC (`stages.txt`: before, then with the new kernel; timer on)
About 550 ms: experts about 205 (9.6 GB of them copied from RAM; the 5090 holds them all), the rest about 335. Of that: mixers 88 (norm 30, down 24, up and gate 30, z 4), DeltaNet's input product 46,
its output product 21, its convolution, preparation, scan and norm 61, shared expert 27, attention and its products 60 to 80.

## The new kernel: `engine/kernels/gemm_i8.cuh`, `TIERLM_Q4X_PREFILL_I8=1` (OFF by default; `check-cards.bat nvidia` and `amd`: ok)
Weights and inputs rewritten with one scale for 128 numbers, so four tile products add up as integers before one float step (`gemm_q8.cuh`: a float step every 32). Both sides are packed in whole tiles of
128 rows x 128 numbers, so a block fetches a stage with two copies. The kernel alone (`engine/kernels/tests/i8_gpu.bat`), made-up numbers, ms:
| Matrix, 4,096 columns | `gemm_q8` | row by row | tiles, 16-byte copies | tiles, bulk copies (RTX 40, 50) |
|---|---|---|---|---|
| 8,192 x 2,048 | 0.97 | 0.65 | 0.55 | **0.49** |
| 2,048 x 4,096 | 0.52 | 0.36 | 0.29 | **0.26** |
Rewriting weights and inputs: 0.04 more. Its sums are about twice as far from exact as the old kernel's (1.9% against 1.0%, inputs with large outliers on purpose).

**In the engine:** DeltaNet in 46 to 28 ms, DeltaNet out 21 to 13, q k v 11.4 to 6.9. Whole prompts, 4,096 / 16,384 tokens: 7,427 / 7,219 to 7,891 / 7,599 tok/s (+6%, +5%; two reads each, one start). This was before the mixers'
down product went back to the old kernel (it gained nothing: 26.8 against 24.4); not timed again since.
**Accuracy** against word by word, 118 lengths from 230 to 6,899 tokens (`acc.sh`, `pair.py`), the final kernel choice: old mean 0.0109, median 0.0015, worst 0.219; new 0.0095, 0.0020, 0.088. Difference -0.0014, standard error 0.0020; nearer at 67 of 118;
the same first word at 112 and 113. No loss shown. An earlier 40 lengths, mixers included: 0.0123 and 0.0148.
**Not run:** any other model (it would serve every family's dense products), the 5090, RTX 20 to 40, the server, chats, its cost in lent experts (about 70 MB on the card, worked out). So it is off.

## Tried, no gain
Blocks of 192 rows; other orders of the blocks; bulk copies of single rows (0.65 to 2.05 ms).

## The next guess queued behind the check (`queued-guess.patch`, not in the code)
Written against `011254a`, built, and it never ran: its counter stayed at 0. Most likely reason, not confirmed: the word table isn't on the card here. The first comparison (no gain, the same text) was therefore the old way
against itself. With it, `TIERLM_Q4X_GAPS=1` (`count.py`): check to guess 0.24 to 0.29 ms in three of four windows, 1.03 in one. It needs the anchor's word row read by the card.
