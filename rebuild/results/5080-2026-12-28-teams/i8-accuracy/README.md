# The whole-number prompt kernel made as exact as the old ones (`gemm_i8o.cuh`). RTX 5080 PC, Dec 29, 2026 (night)

A builder's run. Claude's measurements, not confirmed by Chad and not yet by an independent tester. Standalone kernel tests only: **nothing here ran inside the engine**
(`q4x_engine.cu` was not touched, `build-dev` not rebuilt), nothing on the 5090, on an older card or on AMD. RTX 5080 (16 GB), the card taken through `C:\dev\referee\card.lock` for every timing.

## In short
- **Where `gemm_i8.cuh`'s error comes from (measured, on the processor, real rows of Llama 3.2 3B and Qwen3-4B):** it is 1.8 to 2.0 times the old kernels' error (3.2 to 3.9 times its square,
  which is what the tester's 2 to 3 times in next-word distance shows). **Most of it is the inputs, not the weights:** one scale for 128 inputs alone gives 1.5 to 1.9 times the old error; the weights rounded again
  alone would add 14 to 47%. Keeping only the weights' own scales, the tester's guess, would not have been enough.
- **The fix: `engine/kernels/gemm_i8o.cuh`, new kernels beside the present ones** (`gemm_i8.cuh` is unchanged). Nothing is rounded again: the file's own codes and A8g's own codes, each block of 32 with its own
  scales, on `gemm_i8.cuh`'s tiles and bulk copies. Its outputs are **the old kernels' to the last bit** (measured: 0 outputs differ, in every case below), so its distance from exact is the old kernels' by construction.
- **Speed (measured, one matrix by 2,048 tokens, weights and inputs moved to tiles included):** Q8_0: 1.39 to 1.41 times as fast as `k_gemm_q8` where `gemm_i8` is 1.48 to 1.61: **76 to 87% of the gain kept.**
  Q4_K: 1.19 to 1.20 times as fast as `k_gemm_u8` (`gemm_i8`: 1.58 to 1.61): 42 to 46% kept. Q6_K: 1.03 times (`gemm_i8`: 1.97 to 2.05): nearly none; such formats may as well stay on `k_gemm_u8`.
- **Estimate, not measured:** whole Llama prompts about +28% where the tester measured +38% with `gemm_i8` (2,048 tokens; the dense stages' share from the tester's stage times).

## Where the error comes from (`where.cpp`, processor only; `00-where-llama.log`, `00-where-qwen3.log`)
Exact: the file's weights by float inputs, in doubles. 384 rows of each matrix by 192 tokens of real text. Inputs: the tokens' embeddings through the layer's own norms; for the down matrix silu(gate x) * (up x) of those.
Real numbers of the layer's shapes, **but not the stream a real layer 13 sees** (no layers were run before it). Figures: rms error / rms of the exact outputs. All measured.

| Llama 3.2 3B Q8_0 | old kernels | `gemm_i8` | (a) weights rounded again only | (b) inputs rounded again only | inputs rounded once, straight to one scale for 128 | weights for 128, inputs as old |
|---|---|---|---|---|---|---|
| layer 0 q (K 3,072) | 0.00167 | 0.00301 (1.80 x) | 0.00113 | 0.00279 | 0.00266 | 0.00202 |
| layer 0 up (K 3,072) | 0.00574 | 0.01081 (1.88 x) | 0.00570 | 0.00916 | 0.00821 | 0.00808 |
| layer 0 down (K 8,192) | 0.00778 | 0.01542 (1.98 x) | 0.00435 | 0.01480 | 0.01444 | 0.00887 |
| layer 13 q | 0.00575 | 0.01057 (1.84 x) | 0.00590 | 0.00877 | 0.00747 | 0.00827 |
| layer 13 up | 0.00544 | 0.01008 (1.86 x) | 0.00583 | 0.00828 | 0.00719 | 0.00797 |
| layer 13 down | 0.00889 | 0.01704 (1.92 x) | 0.00554 | 0.01609 | 0.01553 | 0.01045 |

Qwen3-4B Q8_0, layer 13: q 0.00577 to 0.01027 (1.78 x), up 0.00515 to 0.00949 (1.84 x), down 0.00799 to 0.01420 (1.78 x); (a) 0.0053 to 0.0057, (b) 0.0076 to 0.0132.

- **(a) The weights rounded again** (one scale for 128 where the file has four): an error of its own of 0.004 to 0.006 of the sums; with the inputs as old it adds 14 to 47% to the old error.
- **(b) The inputs** are the larger part everywhere: a run's largest block of 32 sets the step for the other three. A8g's own steps are what the old error is made of; one scale for 128 is 1.5 to 1.9 times that
  when the inputs are rounded twice (as now), and still 1.3 to 1.9 times when rounded once from the floats. Worst for the down matrix, whose inputs are the most unequal.
- **(c) The run length** (weights alone / inputs alone, Llama layer 13 up): 64: 0.0043 / 0.0071; 128: 0.0058 / 0.0083; 256: 0.0068 / 0.0093; a whole row: 0.0091 / 0.0131 (down: 0.078, nine times the old error).
  No run longer than 32 gives the old error on the inputs' side: 64 is still 1.3 times it.
- What would reach the old error with one scale for 128: inputs of 9 bits (0.65 to 0.95 times the old error), which the 8-bit tensor cores take only as two products. Weights in 16 bits or with their scales as 10-bit
  whole-number multipliers take (a) away entirely, and leave (b).
- So the inputs must keep their scale every 32, and then a float step every 32 is needed anyway; the weights' own scales come with it for one multiplication.

## The kernels (`engine/kernels/gemm_i8o.cuh`; test `engine/kernels/tests/i8o_gpu.cu`, `i8o_gpu.bat`)
- A run: 128 codes as they are, then its blocks' own scales: 144 bytes for formats with one scale a block of 32 and no offset (Q8_0, Q4_0, Q5_0), 176 bytes for the others (two floats a block for the weights, as
  `gemm_u8.cuh`'s units; A8g's d, s0, s1 for the inputs). Tiles of 128 runs, one bulk copy each, `gemm_i8.cuh`'s block shape (128 rows x 128 columns, a run a stage).
- `k_gi8o_w<T>` (weights to tiles), `k_gi8o_x<WIDE>` (inputs to tiles), `k_gemm_i8o<BULK, Q8SUM, SPLIT, OFF>`.
- The float step, per block of 32 and output: the tensor cores start from 1.5 x 2^23, so the result read as a float needs no conversion (learned from Basalt's `q8_gemm.cu`, which keeps the file's scales
  and makes a float after every block of 32 in its exact path, and rounds to one scale a row only in its other path); then `fma(that, d_w, -1.5 x 2^23 d_w)` is `d_w x dot` rounded once (ours: exact, as 3 d_w fits
  24 bits), and `fma(d_x, .., acc)`. Two operations where `k_gemm_q8` has four. These are `k_gemm`'s and `k_gemm_u8`'s sums, bit for bit. `Q8SUM` gives `k_gemm_q8`'s own bits instead (three operations, slower).

## Right (`04-all-types.log`; measured)
Each case: the outputs against the exact sums on a sample (as `i8_gpu.cu`), and every output compared bit by bit with the old kernel's. Tiles poisoned past the last row and column.

| Case | error: old | `gemm_i8` | own | outputs of own that differ from the old kernel's |
|---|---|---|---|---|
| made-up Q8_0, 8,192 x 2,048 x 4,096 | 0.00960 | 0.01864 | 0.00960 | 0 of 33.6 M (`k_gemm_u8`); with `Q8SUM` 0 from `k_gemm_q8` |
| made-up Q8_0, 3,000 x 1,024 x 1,000 (ragged) | 0.00988 | 0.01934 | 0.00988 | 0 and 0 |
| Llama layer 13 q, 3,072 x 3,072 x 2,048 | 0.00629 | 0.01136 | 0.00629 | 0 and 0 |
| Llama layer 13 up, 8,192 x 3,072 x 2,048 | 0.00543 | 0.01005 | 0.00543 | 0 and 0 |
| Llama layer 13 down, 3,072 x 8,192 x 2,048 | 0.00898 | 0.01823 | 0.00898 | 0 and 0 |
| OLMoE Q4_K q, 2,048 x 2,048 x 2,048 | 0.00644 | 0.01394 | 0.00644 | 0 (unpack + `k_gemm_u8`) |
| OLMoE Q4_K embedding rows, 8,192 x 2,048 x 2,048 | 0.00590 | 0.01233 | 0.00590 | 0 |
| OLMoE Q6_K v, 2,048 x 2,048 x 2,048 | 0.00578 | 0.01144 | 0.00578 | 0 |
| OLMoE Q6_K output rows, 8,192 x 2,048 x 2,048 and 3,000 x 2,048 x 1,000 | 0.00559, 0.00569 | 0.01101, 0.01106 | 0.00559, 0.00569 | 0 |

The build without bulk copies (for RTX 30 and 40) gives the same bits as the one with, on this card. For Q8_0 the default sums are 1 x 10^-7 of the sums away from `k_gemm_q8`'s (the order of two multiplications), and equal to
`k_gemm_u8`'s. OLMoE's cases use Llama's inputs cut to K 2,048 (real numbers, not that model's).

## Speed (`04-all-types.log`; measured; ms, best of 5 rounds of 30, old and new in turn; rows x K x tokens)
"All" = weights to tiles + inputs to tiles + product, as the engine would launch them for one matrix.

| Case | old | `gemm_i8`: product / all | own: product / all | own, `k_gemm_q8`'s bits: all | own without bulk copies: all | old / own | gain kept |
|---|---|---|---|---|---|---|---|
| Llama q, 3,072 x 3,072 x 2,048 (Q8_0) | 0.277 | 0.144 / 0.172 | 0.177 / 0.197 | 0.264 | 0.215 | 1.41 | 76% |
| Llama up, 8,192 x 3,072 x 2,048 | 0.739 | 0.367 / 0.478 | 0.455 / 0.529 | 0.686 | 0.573 | 1.40 | 80% |
| Llama down, 3,072 x 8,192 x 2,048 | 0.768 | 0.359 / 0.520 | 0.449 / 0.552 | 0.717 | 0.601 | 1.39 | 87% |
| made-up, 8,192 x 2,048 x 4,096 | 0.956 | 0.492 / 0.568 | 0.603 / 0.657 | 0.889 | 0.710 | 1.46 | 77% |
| made-up, 2,048 x 4,096 x 4,096 | 0.515 | 0.256 / 0.319 | 0.321 / 0.377 | 0.484 | 0.407 | 1.37 | 70% |
| made-up, 256 x 8,192 x 1,024 | 0.145 | 0.073 / 0.091 | 0.090 / 0.105 | 0.123 | 0.115 | 1.38 | 74% |
| OLMoE Q4_K, 2,048 x 2,048 x 2,048 | 0.156 | 0.080 / 0.099 | 0.114 / 0.130 | | 0.140 | 1.20 | 46% |
| OLMoE Q4_K, 8,192 x 2,048 x 2,048 | 0.505 | 0.256 / 0.314 | 0.370 / 0.425 | | 0.455 | 1.19 | 42% |
| OLMoE Q6_K, 2,048 x 2,048 x 2,048 | 0.199 | 0.082 / 0.101 | 0.176 / 0.194 | | 0.206 | 1.03 | 5% |
| OLMoE Q6_K, 8,192 x 2,048 x 2,048 | 0.643 | 0.258 / 0.313 | 0.567 / 0.623 | | 0.661 | 1.03 | 6% |

Old: `k_gemm_q8<runs>` for Q8_0; `k_gu8_unpack` + `k_gemm_u8` for the others. A side result: `k_gemm_u8<false, false>` fed Q8_0 rows as its units is faster than `k_gemm_q8<runs>` (0.630 against 0.739 ms, Llama up; product alone,
its unpacking not counted), because it has one float operation less a block.

## Tried, in order (measured; Llama up, 8,192 x 3,072 x 2,048, product alone; old 0.739, `gemm_i8` 0.367)
| Step | ms | Kept? |
|---|---|---|
| Own scales, `k_gemm_q8`'s arithmetic (subtract, multiply the scales, fma), scales read one by one (`01-own-first.log`) | 0.516 | as `Q8SUM` |
| The same without bulk copies | 0.649 | |
| A run's four scales read by one 16-byte load a row and column (`02-scale-loads.log`, v1) | 0.622 | **no: slower** (48 more numbers held in registers) |
| No scales at all, a timing probe (wrong sums; v3): what the float steps cost | 0.355 | |
| Two fma, no subtraction (`03-two-steps.log`, v4) | 0.455 | **yes** |
| That with the 16-byte scale loads (v5) | 0.454 | no (no gain) |

`01` to `03` were made with earlier forms of the test and kernel (a build switch `I8O_V` that is no longer in the file); `04-all-types.log` is the file as it stands.
The float steps are what is left between this and `gemm_i8`: from one operation per block and output (the probe) to two costs 0.10 ms here, and exact sums need two (the weight's scale, the input's scale).
In the file as it stands the `Q8SUM` product takes 0.623 ms, not the first form's 0.516 (`04-all-types.log`); why was not looked into, as it is there for a bit-for-bit check and not for speed.

**Not built, estimates only:** both sides as f16 on the f16 tensor cores (no float step at all, and from float inputs 20 times nearer exact than the old kernels, `where.cpp`: 0.0003; but twice the tensor-core
instructions and twice the bytes: likely no faster than this, and from A8g inputs no more exact than old). Weights in two 8-bit digits or inputs in 9 bits with one scale for 128: two to four times the products.
Tiles kept for the whole model instead of made for each product: a second copy of the weights on the card.

## What the engine must do to use it (`TIERLM_Q4X_PREFILL_I8=2`; not done, another agent owns `q4x_engine.cu`)
Beside the `pf_i8` block in `gemm_go`, with the same conditions (`!grouped`, `parts == 1`, `N >= u8_min`, `gemm_i8_ok(p, parts)`) and the same two buffers `i8w`, `i8x`:
1. `#include "../../kernels/gemm_i8o.cuh"`. For type T: `wide = gi8o_wide<T>()` (`Split16<T>::v || W<T>::OFF`), types allowed: `gi8o_type<T>()` (the same set as `gi8_type`).
2. Room: `gi8o_bytes(n, K, wide)` in place of `gi8_bytes(n, K)`: the same bytes when not wide (144 a run), 176 / 144 of it when wide. At load (`see`) take the larger.
3. Shared memory, set once with `opt()`: `gemm_i8o_smem(false)` = 73,744 bytes, `gemm_i8o_smem(true)` = 90,128 bytes, for `k_gemm_i8o<B, false, false, false>`, `<B, false, false, true>`, `<B, false, true, false>` (B = `cc_major >= 9`).
4. Launches for one product:
   - `k_gi8o_x<wide>`: grid `(ceil(K / 128 / 8), N)`, 256 threads, no shared memory, `(x, xs, K, i8x)`.
   - for each slice of at most `most = i8w_room / gi8o_bytes(128, K, wide) * 128` rows: `k_gi8o_w<T>`: grid `(ceil(K / 128 / 8), q.M)`, 256 threads, `(from, whole.row_bytes, K, i8w)`; then
     `k_gemm_i8o<B, false, Split16<T>::v, W<T>::OFF>`: grid `(ceil(N / 128), ceil(q.M / 128), parts)`, 512 threads, `gemm_i8o_smem(wide)`, `(q, i8x, part_stride)` with `q.w = i8w`, `q.y = whole.y + r`.
5. A log line of its own at load (the proof it ran), for example `engine: prompts: dense products on tiles, own scales`.
6. Worth a second value for the tester (`=3`): `k_gemm_i8o<B, true, false, false>` for Q8_0. Its logits must then be the same bytes as with `=0` for a Q8_0 model: the check that the engine feeds it right.
7. Suggested: Split16 formats (Q6_K, Q3_K) stay on `k_gemm_u8` (3% is not worth the tile memory); Q8_0, Q4_0, Q5_0, Q4_K, Q5_K, Q4_1, Q5_1 take the new kernels.

## Not tested
- Anything in the engine: no whole prompt, no next-word distance with `kl.py`, no hidden codes, no reply after a prompt, no spill to RAM, no 128K run. The claim "as exact as the old kernels" rests on the bit-for-bit
  comparison of the standalone kernels; the whole-prompt gain is an estimate.
- Cards without bulk copies (RTX 20 to 40): that build ran only on the RTX 5080; for sm_75, sm_86 and sm_89 the test only compiles. The 5090. AMD (NVIDIA only, as `gemm_i8.cuh`).
- `parts > 1` (the engine never asks for it here), launches inside a captured graph with the early-start waits, K not a multiple of 128 (refused by `gemm_i8_ok`).
- Weight formats other than Q8_0, Q4_K, Q6_K (Q4_0, Q5_0, Q4_1, Q5_1, Q5_K, Q3_K, the IQ formats with block scales): they compile through the same templates only as far as `i8o_gpu.cu` names them, which it does not.
- Real inputs of a deep layer (the stream after 13 real layers); Gemma 3 and Qwen3.8 rows; rows of a model whose experts come from RAM.
- `check-cards.bat`: no engine file includes the new header yet.

## Files
Here: `where.cpp`, `where.bat` (the breakdown), `extract.py` (a tensor's bytes out of a GGUF file), `cases.sh` (the real cases), `build.sh`, `card.sh` (a job under the card lock), the logs `00` to `04`.
In the repo: `engine/kernels/gemm_i8o.cuh`, `engine/kernels/tests/i8o_gpu.cu`, `i8o_gpu.bat`. Extracted rows, inputs and programs: `C:\dev\referee\i8-accuracy` on the 5080 PC (not in the repo).
