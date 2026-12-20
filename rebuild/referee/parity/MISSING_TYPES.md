# Weight types engine/quant.h lacks: the one list

This replaces the three lists of wave 1 (referee 9, contracts 9, kernels 11). Source of truth: `parity_cpu` run on the
fixtures `gen_fixtures.py` writes (Dec 19, rebuild at c9dff09): **18 formats pass, 11 missing**.

| # | Type | GGUF number | Weights a block | Bytes a block | Bits a weight | Fixture decoded by | Seen in |
|---|---|---|---|---|---|---|---|
| 1 | IQ1_S | 19 | 256 | 50 | 1.56 | gguf-py | very small Unsloth/bartowski quants of large MoE models |
| 2 | IQ1_M | 29 | 256 | 56 | 1.75 | gguf-py (768 of 32,768 fixture values not finite: random scale bits; the test skips them) | as IQ1_S |
| 3 | IQ2_XXS | 16 | 256 | 66 | 2.06 | gguf-py | UD-IQ2 quants |
| 4 | IQ2_XS | 17 | 256 | 74 | 2.31 | gguf-py | UD-IQ2 quants |
| 5 | IQ2_S | 22 | 256 | 82 | 2.56 | gguf-py | UD-IQ2 quants |
| 6 | IQ3_XXS | 18 | 256 | 98 | 3.06 | gguf-py | **UD-IQ3_XXS: DeepSeek V4 Flash and Flash-Next, in README's tested files** |
| 7 | IQ3_S | 21 | 256 | 110 | 3.44 | gguf-py | UD-IQ3 quants (mixed with IQ3_XXS) |
| 8 | TQ1_0 | 34 | 256 | 54 | 1.69 | gguf-py | ternary (BitNet-style) models |
| 9 | TQ2_0 | 35 | 256 | 66 | 2.06 | gguf-py | ternary models |
| 10 | Q1_0 | 41 | 128 | 18 | 1.13 | **ref_decoders.py** (gguf-py 0.19 knows the type but can't decode it) | 1-bit models (sign times one scale) |
| 11 | Q2_0 | 42 | 64 | 18 | 2.25 | **ref_decoders.py** (gguf-py 0.19 doesn't know the type) | 2-bit models (codes -1, 0, +1, +2 times one scale) |

Order to add them (line c), by what real files need first: IQ3_XXS and IQ3_S (DeepSeek V4 / Flash-Next UD-IQ3), then the
IQ2 family, then IQ1, then TQ, Q1_0, Q2_0.

## Q1_0 and Q2_0 reference decoders

`ref_decoders.py` (numpy) decodes both from the block layouts alone (written out in its header). Checked here:
- hand-made blocks with known values (`python ref_decoders.py`, also run by the self-test);
- the generated fixtures (16 rows x 2,048 weights each, random codes, finite half scales with zeros and subnormals mixed in)
  against the pinned ggml fork's own `dequantize_row_q1_0` / `dequantize_row_q2_0`, compiled on the CPU here:
  **0 of 32,768 numbers differ, for each type** (a one-off check; ggml is not part of the referee).

GGUF type numbers: gguf-py 0.19 has Q1_0 = 41 with the same block (128 weights, 18 bytes); it has no Q2_0. 42 is the
pinned fork's number for Q2_0. Before the new engine accepts type 42 from a downloaded file, check a published file that
carries it uses the same number and layout.

## Running it

```
python gen_fixtures.py fixtures          # needs numpy and gguf (pip install gguf numpy)
g++ -std=c++17 -O2 -I../../../engine parity_cpu.cpp -o parity_cpu && ./parity_cpu fixtures
```
A type moves from MISSING to pass (or fail) the moment engine/quant.h's table marks it supported; nothing here changes.
