# Nemotron 3 Ultra 550B-A55B: made to fit our Nemotron code (Jan 1, 2027)

**Never loaded, never run on a card.** Written and checked on the processor; Chad tests it.

File: Unsloth's UD-Q2_K_XL, 202.2 GB in 6 parts, each checked against its sha256. 108 blocks: 48 Mamba-2, 48 of experts (512, 22 a word), 12 of attention. No draft block in the file.
By `tensors.py`: experts 180.5 GB (IQ3_XXS down, IQ2_XS up), everything else 27.7 GB, which our engine keeps on the card (the word table, 0.7 GB, may stay in RAM). So 24 GB cards and smaller can't run it yet.
Estimate for the 5090 at 128K, f16: 1.6 GB of context memory, 0.4 of Mamba memory, about 2.5 kept free for the engine: 0.2 to 0.9 GB to spare. Speed: under 1 tok/s (estimate).

| What was too small | Bolt and Super | Ultra | Now |
|---|---|---|---|
| The stream's width (norms, stream adds) | 4,096 | 8,192 | `k_nc_norm<1,32>`, `k_nc_turn<1,32>` |
| A Mamba group's numbers | 1,024 | 2,048 | `k_nm_mamba<*,16>` |
| Query heads a key/value head (replies) | 16 | 32 | `k_attn<128,*,32>` |
| The router's row, **with no check** | 4,096 | 8,192 | `k_router_x<T_F32,32,0,24>`, and a check |

The first three were refused at the load. The router would have read half of each word and picked wrong experts: 38 of 66 wrong in the test. Other models keep the builds they had.

**Checked on the processor** (`engine/families/nemotron/tests/wide_emu.cpp`, `wide-emu.txt`): at Ultra's sizes against double precision, all right; at the older sizes the wide builds give the same bits as the
old ones. Not covered: the prompt reader at this width, the matrix products at 16,384 numbers a row, the whole model.
