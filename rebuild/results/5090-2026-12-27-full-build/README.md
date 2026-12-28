# The full build of `2045efc` on the 5090, against 0.9.14: Dec 27 to 28, 2026, night

Claude's measurements, not confirmed by Chad. RTX 5090 (driver 621.47), Ryzen 9 9950X3D, 64 GB RAM. This build: `build-release`, RTX 20 to 50, all weight types. 0.9.14: its commit `4db59d0` built here the same
way (not the zip itself). Through the API with nothing drawn (`run.py`), f16, DFlash 2 with 4 guesses, automatic lookup, temperature 1, top-k 20, top-p .95, min-p .05, thinking off, unless said. One job on the card at a time.
The AMD compile ran beside the accuracy check only.

## Right?
**Word by word** (4,916 tokens, 8K): this build and 0.9.14 give the same chances in all three files (KL 0.0000). Against Dec 22's, top 40 words of both: the same to 2,048 tokens, after that KL 0.007 to 0.012, perplexity 2.825 (2.824), 2.828 (2.833), 2.802 (2.808).
| | Perplexity | Prompts against word by word, 24 lengths to 4,900: mean / median / worst KL | 0.9.14's |
|---|---|---|---|
| UD-Q4_K_XL | 2.891 | 0.0150 / 0.0003 / 0.075 | 0.0132 / 0.0014 / 0.146 |
| UD-IQ3_XXS | 2.884 | 0.0216 / 0.0004 / 0.371 (300 tokens; 0.285 there in 0.9.14) | 0.0189 / 0.0008 / 0.285 |
| NVFP4 | 2.856 | 0.0170 / 0.0022 / 0.135 | 0.0179 / 0.0014 / 0.122 |

**Chats, 128K:** a code hidden in 9,253 and 38,777 tokens found in all three, and in 65,310 and 74,220 (NVFP4, 256K) in both builds, every time. Short questions: 14 of 15; UD-Q4_K_XL spelled "bridge" backwards wrong (not run on 0.9.14).
**C++ through MSVC** (`cc.py`): some of the replies don't compile, in both builds: 9 of 12 with 0.9.14, 8 of 12 with this one have an error (2 of each only a missing `human.h`: a second file in the reply). The most common, `const Human&` before a copy constructor or `operator=`,
is the model's own: in 2,600-token replies 3 of 10 with guessing off, 4 of 10 with it, 2 of 10 with UD-Q4_K_XL.

## Speed
**Long prompt, NVFP4, 256K** (tok/s, every read):
| Tokens | 0.9.14 | This build |
|---|---|---|
| 65,290 / 65,310 (two starts) | 5,742 5,903 / 5,735 5,907 | 13,577 14,585 / 13,883 14,592 |
| 74,200 to 74,250 (three starts) | 5,712 5,816 5,802 / 5,598 5,814 5,810 / 5,629 5,816 5,802 | 13,924 14,468 14,429 / 13,588 14,473 14,436 / 13,417 14,467 14,439 |

The first read of a start is the slower one. Chad's 5,299 with 0.9.13: another text, 64,817 tokens, his chat page.

**Long C++ replies, NVFP4, 256K**, Chad's `human` prompt to its end, three starts each in turns, 12 replies each: 0.9.14 **549.8** tok/s (525 to 593), this build **547.1** (510 to 575); 8.76 ms a check both; at equal words a check +0.01 ms (standard error 0.02). The same speed.

**The three files, this build, 128K, one start** (C++ to the end twice, essay; prompts of 9,253 / 38,777 tokens):
| | C++ | Essay | Prompts |
|---|---|---|---|
| UD-Q4_K_XL | 498 518 | 238 | 9,134 / 9,946 |
| UD-IQ3_XXS | 505 474 | 237 | 7,825 / 8,312 |
| NVFP4 | 563 549 | 256 | 13,182 / 14,074 |

**What the page's drawing costs** (`page.sh`: Chrome as large as the 2560 x 1440 screen, 10 s of the same prompt, 24 replies, fitted at equal guesses a check): 0.9.14's page open +0.33 ms a check (standard error 0.04), tonight's +0.09 (0.04); minimized
-0.02 and +0.06. Of about 8.8 ms. Not at 4K, not in Brave.

## An 8 GB card: this build is SLOWER, not fixed yet
Chad's laptop settings (`lap.sh`: UD-IQ3_XXS, 128K, q8_0, DFlash 4, lookup 4, 12 threads, experts following), the 5090 held to 7,600 MB, two 2,500-token C++ replies a start, the same learned experts at each start (LEARNED), or none (FRESH):
| | FRESH, two starts | LEARNED, two starts | Experts at load, layers that share them (fresh / learned) | "VRAM share" shown |
|---|---|---|---|---|
| 0.9.14 | 228 230 / 230 239 | 205 237 / 205 221 | 599, 40 / 581, 40 | 63 to 73% |
| **This build** | **199 198 / 184 192** | **165 168 / 170 181** | 175, 25 / 120, **14** | 85 to 90% / 98 to 100% |
| This build, `TIERLM_Q4X_PREFILL_PIECE=2048` | 234 240 / 226 242 | 209 232 / 216 242 | 599, 40 / 581, 40 | 62 to 73% |

**Why:** an expert layer that gets fewer than 7 experts in VRAM at load gets none (`src/core/placement.cpp`), and only layers with some can take lent ones or follow the reply. Pieces of 4,096 keep 2,795 MB free at load, not 2,352, which leaves too little
for every layer to get its 7. With `TIERLM_Q4X_PREFILL_PIECE=2048` it is as fast as 0.9.14.
**The laptop's "99% of the expert work in VRAM" and its 1.9 GB of unused VRAM (`3070-2026-12-27-release-0914`) have the same cause:** the share counts only those layers (it says 98 to 100% here in the slowest runs), and once they are full nothing else may use the room. The laptop's own log would
prove it there: "N layers split" in its `hot experts:` line.

## AMD
`check-cards.bat amd`: ok. The engine for all 11 targets, the whole app for the RX 9070 family. Compiled only.

## Independent reviews (four agents, reading only)
- **The new prompt kernels:** no wrong output, bad read or race found on NVIDIA. To fix: `k_ple_late` counts clock ticks, so its 8 s are longer on a slower card (Windows may reset the card after 2 s: not seen); `ar_ldm4t` lacks `"memory"`; the slow path is taken quietly in some cases.
- **Memory:** the 8 GB fault above, found apart from the measurements; also one 4,096-token step wipes the learned scores (0.97^4096 is 0).
- **Against Basalt:** `rebuild/plan/basalt-agents.md`.
