# Weight types engine/quant.h lacks: the one list

Source of truth: the referee's `parity_cpu` run on the fixtures engine/kernels/tests/gen_fixtures.py writes (line c's
generator, the only one since wave 3; the referee's own copy, which wrote 768 non-finite IQ1_M references, is gone).

**Dec 19, rebuild at d1ed5db: 29 formats pass, 0 fail, 0 missing.** Nothing is missing today.

The 11 that wave 1 listed (IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, TQ1_0, TQ2_0, Q1_0, Q2_0) were added by
line c in wave 2. A new GGUF type goes here first, with its number, block size, bytes a block and the files that use it.

## Q1_0 and Q2_0 reference decoders

gguf-py 0.19 cannot decode Q1_0 (41) or Q2_0 (42, the pinned fork's number). The generator writes their references from
the formats' definitions; `ref_decoders.py` here is an independent second decoder (run on hand-made blocks by the
selftest). Before the new engine accepts type 42 from a downloaded file, check that a published file carrying it uses the
same number and layout.

## Running it

```
python3 -I ../../../engine/kernels/tests/gen_fixtures.py fixtures     # needs numpy and gguf (pip install gguf numpy)
g++ -std=c++17 -O2 -I../../../engine parity_cpu.cpp -o parity_cpu && ./parity_cpu fixtures
```
A type moves from missing to pass (or fail) the moment engine/quant.h's table marks it supported; nothing here changes.
