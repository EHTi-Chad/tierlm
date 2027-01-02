# RX 9070 XT, `0.9.17-amd-test5`: one benchmark line (passed on by Chad, Jan 1, 2027)

Radeon RX 9070 XT 16 GB (ROCm), Ryzen 7 7800X3D, 31 GB RAM, 6 threads. Qwen4-35B-A3B UD-IQ4_XS, 262,144 tokens, q8_0 context memory, one connection, experts in RAM with VRAM experts
following, and the SSD (10.7 GB). DFlash 2, 3 guesses, up to 7, prompt lookup 4. The page's quick benchmark, one run. Memory: VRAM 15.4 of 15.9 GB, RAM 11.0 of 31.1 GB.

| Build | Context | Writing | Tokens a check | Time a check (worked out) | Reading, 512 tokens |
|---|---|---|---|---|---|
| `0.9.15-amd-review` (`amd-2026-12-30-rx9070xt-user`) | 128K, f16 | 88.2 tok/s | 2.4 | about 27 ms | 177 tok/s |
| **`0.9.17-amd-test5`** | **256K, q8_0** | **47.5 tok/s** | 3.3 | about 69 ms | **166 tok/s** |
| `0.9.15-amd-review`, another file (Swift IQ3_XXS) | 256K, q8_0 | 38.4 tok/s | 2.9 | about 76 ms | 138 tok/s |

- A check takes about 2.5 times as long as in the 128K, f16 run, on the same file. The build and the context settings both changed, so which one did it is not known. Both 256K, q8_0 runs are slow.
- Short prompts are as slow as in the first test: the newer steps did not help there, if they were on (the start choice is not known).
- **Chad: another engine writes 370 tok/s with a similar build.** Unverified: its name, file, context and settings are not known.

To ask for: the start choice (1 to 4), the `logs` folder, whether the text reads right, the same at 128K f16 as the readme asks, and the other engine's name and settings.
