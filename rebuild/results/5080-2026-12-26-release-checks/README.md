# Checks before 0.9.13, Dec 26, 2026, 10:50 to 11:15 PM (5080 PC)

RTX 5080, Ryzen 7 9800X3D, 31 GB RAM, `build-release` (0.9.13, RTX 20 to 50, code of `70f3c73`), 128K context, f16.

## "Find the fastest settings" (`rebuild/referee/tune.py`, sampling on, one run each)
Both finished, saved, and a new start loaded with the saved choice (guesses and guess rule the same).

| Model | Chosen | In real use | Lines |
|---|---|---|---|
| Qwen3.8-9B Q8_0, card limited to 9 GB (`vram_limit_mb=8583`), MTP | part of the context memory in RAM, 2 guesses, guess rule on, 8 threads | 69.8 tok/s (code 85.5, text 59.0), 2,000 tokens into a chat | `tune-qwen38-9gb.txt` |
| Qwen4 UD-Q4_K_M, DFlash | VRAM experts following, 3 guesses, guess rule on, 8 threads | 154.3 tok/s (code 185.8, text 131.9), 1,000 tokens into a chat | `tune-qwen4.txt` |

Old test files were deleted from the disk during the Qwen4 run (its first load took 162 s), so its early numbers may read low.

## Speed against preview 9 (`rebuild/referee/speed-pair.py`: greedy, 400 tokens each of code, essay, code; about 6,000 tokens of prompt; two starts each, old old new new)
`speed-pair.txt` has every row. **6 of 14 models were done when this was written: OLMoE, Llama 3.2 3B, Qwen2.5 3B, Qwen3 4B, Gemma 3 4B, Qwen3.8-9B. None slower (replies within 1%, prompts within 2%),
the same text in all 18 replies.** Not done here: Qwen4 UD-Q4_K_M and NVFP4, GLM-4.7-Flash, Qwen3-30B, Gemma 3 27B, Qwen3.6, Qwen3-Coder-Next, NemoChonk: every one where experts or layers spill.
The script runs the two builds as old, new, new, old, but the rows are printed sorted by build.
