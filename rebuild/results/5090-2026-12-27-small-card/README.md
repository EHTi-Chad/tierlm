# The card's free memory, the quick tuner and the F16 picture file, on the RTX 5090, Dec 27, 2026

Claude's measurements, not confirmed by Chad. RTX 5090, Ryzen 9 9950X3D, 64 GB RAM. `rebuild/referee/small-card.py`; every run in `runs.jsonl`. 128K, sampling on (temperature 1, top-k 20, top-p .95, min-p .05), DFlash,
prompt lookup 4. "Zip": the first 0.9.13 zip's program. **Made-believe small card:** VRAM limit 7,150 MB, a PC with 32 GB of RAM, 8 threads, Qwen4 UD-IQ3_XXS, VRAM experts following. The 5090's speed and this
processor's (with AVX-512): not what an RTX 3070 does.

**VRAM left for other programs (one start each):**

| Build, context memory | Loads | Load, s | Code / essay, tok/s | Prompt of 2,601 | Left at the fullest, MB |
|---|---|---|---|---|---|
| zip, q4_0 | 2 | 34 | 119.2 / 99.3 | 224 | 364 |
| new, q4_0 (an amount before the last: 1,184 MB kept) | 1 | 12 | 128.5 / 125.7 | 269 | 494 |
| new, f16 (final: 1,024 MB kept) | 1 | 13 | 133.4 / 97.6 | 237 | 510 |
| the old way (`TIERLM_ROOM_OLD=1`), f16 | - | - | refused: "DeltaNet memories not on the card" | | |

On the way: 256 MB for the engine was too little with a drafter (it took 410: loaded twice); 1,184 MB kept with f16 left no room for any VRAM expert (89.3 / 68.5); lent experts were counted as gone, a false "card is full".

**Find the fastest settings, the same small card, q4_0:** quick 72 s, one load; thorough (`TIERLM_TUNE_FULL=1`) 682 s, two loads. **The same choice:** VRAM experts following, 3 guesses, 12 threads. Its number: 154.6 against 163.0.
Quick with f16: 66 s, the same choice. One run each, one model.

**The F16 picture file** (Qwen3.8-27B Q3_K_S with `mmproj-F16.gguf`, 32K, whole card): the zip crashed on 2 of 3 starts, 0xC0000005 at ...2260, the laptop's address. New: 3 of 3 starts, both pictures right each time.

**The whole 5090, zip against new:**

| Model | Load, s | Code | Essay | Prompt of 2,600 |
|---|---|---|---|---|
| Qwen4 NVFP4, 4 guesses, 2 starts of 6 replies each | 44, 44 / 46, 45 | **439.5 / 439.5** | 274.2 / 276.2 | |
| the same, first loads, one reply | 92, 87 / 44, 45 | 432.1, 395.9 / 389.5, 400.8 | 281.8, 265.9 / 254.3, 260.0 | 5,969, 5,975 / 5,959, 5,952 |
| Qwen4 UD-Q8_K_XL, experts following | 130 / 60 | 220.4 / 223.4 | 166.2 / 167.3 | 4,145 / 4,125 |
| Qwen3.8-27B UD-Q8_K_L | 42 / 19 | 143.3 / 144.8 | 97.0 / 99.5 | 2,225 / 2,207 |

Not run: a real small card, the MTP block instead of DFlash, other families, a long chat on the small card, other programs taking VRAM during a chat, a model from the SSD.
