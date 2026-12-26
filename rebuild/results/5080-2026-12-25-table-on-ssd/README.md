# The n-gram table stays on the SSD when RAM is short (5080 PC, Dec 25, 2026, evening)

Claude's measurements. Qwen4 UD-Q4_K_M, 128K, f16, no guessing, greedy, experts following, `speed.py` (two replies of 200 tokens), 31 GB of RAM, full build.

**Cause:** the 11.5 GB table fitted the RAM budget by a hair, and then left the PC nearly none: 0.04 GB free at the worst moment of a load (24.7 GB of weights in RAM). Not the pinning: with the table on the SSD and nothing pinned, replies are nearly as fast.
**Fix** (`src/core/placement.cpp`): the table goes to the SSD when only that leaves the 8 GB the loader wants free before it pins the experts. `TIERLM_TABLE_PIN=0`: as before.

| Run | Table | Prompts of 127, 927, 2027, 6027 tokens, tok/s | Replies, tok/s |
|---|---|---|---|
| Before (from `-dense-spill`), two loads | RAM | 202, 1091, 2371, 2729; 244, 1149, 2512, 2561 | 51.0 58.1; 33.8 51.2 |
| New, load 1 | SSD | 974, 3088, 4961, 3894 | 92.8 93.2 |
| New, load 2 | SSD | 966, 3052, 4946, 3889 | 91.6 93.0 |
| New, nothing pinned (`TIERLM_PIN_WEIGHTS=0`) | SSD | 576, 2283, 4078, 3657 | 90.8 86.7 |
| New, `TIERLM_TEST_PC_RAM_MB=25000,40000`, load 1 | SSD (old rule on the recorded load: RAM) | 827, 2924, 4945, 3895 | 93.3 91.3 |
| The same, load 2 | SSD (old rule: RAM) | 974, 3055, 4868, 3873 | 89.6 90.6 |

The first two loads had 27 to 28 GB free, the edge of the old rule, so they alone don't prove the fix; the last two do.

**Plans at 32 amounts of free RAM** (`sweep.py`, a recorded load replayed, old rule against new): changed only from 28 to 31 GB free on a 31.8 GB PC and at 32 GB free on a 64 GB PC. With 33 GB free or more the table stays in RAM, as before.

Not tested: a real 64 GB PC, Flash-Next, a slow drive (a hard disk would make the table's rows slow; nothing checks the drive's kind), guessing on, the chat page. AMD: not compiled. Greedy texts were not compared.
