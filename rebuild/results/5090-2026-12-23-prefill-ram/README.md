# Qwen4's own prompt reader with experts in RAM, Dec 23, 2026 (night)

RTX 5090 limited to 15.3 GB (`TIERLM_VRAM_MB=15300`), Qwen4 NVFP4, 128K, 16-bit context memory, experts in VRAM and RAM, VRAM experts following (`TIERLM_HOT=live`), the
first 2,000 tokens of this repo's documents, no drafter. The quick build (few weight types). `TIERLM_Q4X_PREFILL=1 TIERLM_Q4X_PREFILL_MAX=2048`, off by default. Claude's measurements.

## Right? 24 prompt lengths (150 to 1,990) against word-by-word reading (all on the card)
| Reader | Mean KL | Median | Worst | Same top word |
|---|---|---|---|---|
| Ours, experts in VRAM and RAM | 0.0138 | 0.0072 | 0.056 | 22 |
| Ours, everything on the card (`-prefill-2`) | 0.0138 | 0.0072 | 0.056 | 22 |
| NemoChonk UD-Q8_K_XL, whole card and RAM, after its copy code changed for this | 0.0019 | 0.0006 | 0.009 | 24 |

## Speed, tok/s, every run, one start each, all lengths in one load (`rebuild/referee/prefill/ram.sh`)
| Prompt | Ours | ggml's |
|---|---|---|
| 500 | 764 (first) 1,320 2,572 2,620 2,606 | 1,392 (first) 1,215 1,824 1,853 1,847 |
| 1,000 | 3,996 4,034 4,055 4,051 4,051 | 3,107 3,127 3,188 3,197 3,191 |
| 2,000 | 6,078 6,169 6,190 6,153 6,196 | 4,854 4,891 4,946 4,929 4,916 |

The same prompts again and again with the VRAM experts following, so the later runs have more of their experts in VRAM than a new prompt would: the first runs are nearer to that.
Ours was behind ggml's in the very first run at 500 tokens.

**The price:** ours keeps its memory (1.31 GB at 2,048 tokens at once) beside ggml's, so 4,813 MB were kept free against 3,553, and 5.28 GB of experts were in VRAM at load against 6.54.
What that does to a reply's speed is not measured.

## Preview 5's zip on this PC, card limited to 7.7 GB, 32K, 16-bit, one start each, replies read by Claude
| File | Our prompt reader | A 1,690-token prompt | Reply |
|---|---|---|---|
| Gemma 4 E4B Q4_K_M, all on the card | (none for it) | 1,706 tokens at 19,560 tok/s | 234, 231 |
| Qwen4 UD-IQ3_XXS, VRAM and RAM | off | 2,196 | 105, 106 |
| Qwen4 UD-Q4_K_XL, VRAM and RAM | on, 512 tokens at once, 0.65 GB | 1,274 | 63, 63 |

Different files, so the two Qwen4 rows don't compare the readers. An RTX 3070 laptop is a slower card on a slower bus: expect less there.

Not measured: NemoChonk's speed after the change; other types than NVFP4 against word by word or ggml's reader; 8-bit context memory with it; a chat; a real 16 GB or 8 GB card; the full build.
`TIERLM_Q4X_PREFILL_RAM=0`: such prompts go to ggml's reader, as before.
