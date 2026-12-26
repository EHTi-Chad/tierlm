# The page's RAM figure, and SSD spill when RAM is nearly full (Dec 25, 2026, evening)

RTX 5080, 128K, f16, experts following, thinking off, one start each, a one-sentence question. Full build (RTX 20 to 50).

**Cause of the wrong figure:** experts that don't fit in RAM stay in the model's file, and the RAM pool holds the ones used last. Neither was
in any total (`cpu_weights`, `ssd_weights`, `weights_bytes`). Only the display was wrong. Now `file_weights`, `pool_bytes`, `file_rest` in
`Placement`, for showing only: nothing decides by them.

| Load | VRAM | RAM | SSD | All weights | Reply |
|---|---|---|---|---|---|
| Qwen4 UD-Q4_K_M, `TIERLM_TEST_PC_RAM_MB=16000` alone (28 GB really free), so no pool | 10.13 | 13.21 | 11.52 (n-gram table) | 34.85 | right |
| Qwen4 UD-Q4_K_M, `TIERLM_TEST_PC_RAM_MB=16000,12000`, pool 8,000 MB | 10.13 | 8.74 | 17.13 (n-gram table + 2,836 experts) | 34.77 | right |
| NemoChonk UD-Q8_K_XL, nothing forced | 12.72 | 24.84 | 16.88 (5,051 experts) | 54.38 | its thinking right, cut at 60 tokens |

- NemoChonk's files are 58.01 GB; 321 BF16 matrices are read as Q8_0, 3.75 GB less.
- VRAM + RAM + SSD can be a little more than all weights (Qwen4: 36.0 against 34.8): each place in the pool is as large as the largest expert.
  8.39 GB of pool held about 7.2 GB of experts. Worked out, not measured further.
- NemoChonk's page counted 40 layers of experts; it has 28. Fixed (`expert_layers`), the learned words too.
- "100% of the expert work" was right, for the few words it had learned from. The page says so now.

**SSD spill off when RAM is nearly full (a real bug, fixed):** with less RAM free than the safety margin, the budget came out as 0, which the plan
read as "not known", so nothing went to the SSD. The same recorded Qwen4 load, planned again (`placement_replay`), old / new:

| RAM free | Old: in RAM, SSD | New: in RAM, SSD |
|---|---|---|
| 12.6 GB, 8.4 GB | 14.3 GB, n-gram table | the same |
| 4.0 GB, 3.0 GB | **25.8 GB, nothing** | 14.3 GB, n-gram table |

Planned only: no real load was done with so little RAM free. The replay's file doesn't hold `cold_all` and `cold_when_short`, so it plans the
experts without the pool, before and after alike.

A slip of the test: `TIERLM_TEST_RAM_FREE_MB` changes only the warning. The free RAM is the second number of `TIERLM_TEST_PC_RAM_MB=total,free`.
