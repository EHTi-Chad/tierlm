# Nemotron 3 Ultra 550B-A55B on the 5090 PC, from VRAM, RAM and SSD (Jan 1, 2027)

Claude's measurements, not confirmed by Chad. RTX 5090, 64 GB RAM, the file on `G:` (an NVMe SSD). 128K, f16, no guessing, greedy, one start, page defaults (`ask.py`, `answers.txt`, `log-pool.txt`).

**It loads and writes right answers to three short questions** (the capital of France, 17 times 23, why the sky is blue; read by Claude). Nothing longer has been tried.

| | |
|---|---|
| Replies | **1.08 tok/s** over 60 tokens; 0.9 and 0.75 on the first two, 7 and 3 tokens long |
| A 27 to 32 token prompt | 37 to 45 s |
| Load | 134 s, of it about 80 the 2,048-token trial prompt |
| RAM | 50.0 GB held; 4.4 GB free at the least |
| VRAM | 717 MB free |
| A word, in the longest reply | 915 experts from RAM, 354 from the drive, 1.3 s of reading (the prompt's reads are in these averages) |

**How it is split:** everything but the experts on the card. The RAM pool holds the experts used last, of 47 of the 48 expert layers; the last layer's experts are larger (IQ4_XS and IQ3_XXS) and
would make every place of the pool a third larger, so it lies whole in RAM (4.9 GB).

**What went wrong first.** The pool served only layers with some experts in VRAM, and Ultra's card has room for that in 4 layers. The rest was left to Windows' file cache:

| Start | Split | What happened |
|---|---|---|
| 1 | 15 layers whole in RAM (55 GB), 33 on the drive | the plan went by the PC's RAM, not what was free: 0.6 GB left, paging, stopped before an answer |
| 2 | 13 layers in RAM (48 GB), 35 on the drive, experts following | load 536 s; RAM used up once the drive's layers were read; stopped by the test |
| 3 | the pool over every layer (`TIERLM_POOL_WHOLE=0`: off) | as above |

Changed for every Nemotron too big for VRAM and RAM together. Other families keep their split, but for one rule: a model that must read from the drive anyway no longer fills more RAM than is free.

**Chad's own try, in the page:** "Find the fastest settings", cancelled by him after about 20 minutes, no chat written. An SSD folder was chosen, so the loader copied what lies on the drive there:
137 GB, then 148 GB for a slightly different split, about 12 of the 20 minutes. Experts following, 6 layers sharing experts: 1.0 tok/s over 48 tokens, VRAM 3% of the expert work.
Since then a split read through the pool is never copied (built, not run). The copies and the model's file are deleted; Ultra is parked.

**The others after the change,** the same three questions, all right: Bolt, all on the card, 148.9 tok/s (73 tokens); Super Q4_K_M, VRAM and RAM, experts following, 30.9 (67 tokens; 38 to 48 on Dec 26 over
800 tokens, not comparable). Neither uses the pool here. Compiled for every NVIDIA and AMD card in scope.

File: Unsloth's UD-Q2_K_XL, 202.2 GB in 6 parts, each checked against its sha256. 108 blocks: 48 Mamba-2, 48 of experts (512, 22 a word), 12 of attention. No draft block in the file.
By `tensors.py`: experts 180.5 GB (IQ3_XXS down, IQ2_XS up), everything else 27.7 GB, which our engine keeps on the card (the word table, 0.7 GB, may stay in RAM). So 24 GB cards and smaller can't run it yet.
Estimated before the load: 0.2 to 0.9 GB of the card to spare, under 1 tok/s.

| What was too small | Bolt and Super | Ultra | Now |
|---|---|---|---|
| The stream's width (norms, stream adds) | 4,096 | 8,192 | `k_nc_norm<1,32>`, `k_nc_turn<1,32>` |
| A Mamba group's numbers | 1,024 | 2,048 | `k_nm_mamba<*,16>` |
| Query heads a key/value head (replies) | 16 | 32 | `k_attn<128,*,32>` |
| The router's row, **with no check** | 4,096 | 8,192 | `k_router_x<T_F32,32,0,24>`, and a check |

The first three were refused at the load. The router would have read half of each word and picked wrong experts: 38 of 66 wrong in the test. Other models keep the builds they had.

**Checked on the processor** (`engine/families/nemotron/tests/wide_emu.cpp`, `wide-emu.txt`): at Ultra's sizes against double precision, all right; at the older sizes the wide builds give the same bits as the
old ones.

**Not run:** a long prompt, a long reply, the chat page, sampling, experts following, q8_0, guessing, a distance from the exact answer, 24 GB cards and less (refused: no room), AMD.
