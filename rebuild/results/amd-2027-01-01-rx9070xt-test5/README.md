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

## Keyhole 0.1.36 on the same PC, the same file (two screenshots from Chad, Jan 1, 2027; not run by us)

| | Context | Writing | Tokens a pass | Time a pass | Experts used from VRAM | Reading |
|---|---|---|---|---|---|---|
| Keyhole's benchmark | 32K | **372.7 tok/s** (3,000 tokens) | 4.38 | 11.8 ms | 95.4% | 3,950 tok/s (16,384 tokens); 1,761 (300 at a time) |
| Keyhole, a real chat | 128K | **329.8** last reply, 321.4 the session (7,924 tokens of C++) | 3.4 | about 10 ms (worked out) | 94% | 1,675 |
| Ours, `test5` | 256K, q8_0 | 47.5 | 3.3 | about 69 ms (worked out) | not known | 166 (512 tokens) |

**What it says:** we keep about as many guesses as Keyhole does in its chat (3.3 against 3.4 tokens a pass). **Our pass takes six to seven times as long.** So the time is in the check itself: the card's kernels, where
the experts are, or waiting. Contexts differ (ours was the longest), so it isn't the same test.
Keyhole's own split of a token: card 1.9 ms, processor 0.6, drive 0.2. It had 5,673 experts in VRAM, 4,303 in RAM, 264 on the drive.

## Our own engine at the same context on an RTX 5080 (Chad's copied line, Jan 1, 2027)

tierlm 0.9.17, RTX 5080 16 GB, Ryzen 7 9800X3D, 31 GB RAM, 8 threads. Qwen4 NVFP4, 262,144 tokens, q8_0, experts in RAM with VRAM experts following, and the SSD (VRAM 9.1, RAM 13.2, SSD 20.5 GB).
DFlash 2, 3 guesses up to 7, prompt lookup 4. One reply of 4,966 tokens after a 54-token prompt: **297.1 tok/s**, 4.3 tokens a check, so about **14.5 ms a check** (worked out). Fastest moment 697.2 tok/s.

- So 256K in 8-bit with experts spilling doesn't by itself make a check slow: about 14.5 ms here, about 69 on the RX 9070 XT with `test5`. What is left: the card's own path on AMD, the file (NVFP4 runs on
  RTX 50 only; the AMD PC ran UD-IQ4_XS), two fewer threads and the build.
- Keyhole's pass on the RX 9070 XT (11.8 ms at 32K, about 10 at 128K) is shorter than ours on the RTX 5080. Its ways may help 16 GB NVIDIA cards too. Contexts differ: not proven.

To ask for: the start choice (1 to 4), the `logs` folder, whether the text reads right, and the same at 128K f16 as the readme asks.
