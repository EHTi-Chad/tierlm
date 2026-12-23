# Gemma 4 on the new engine, Dec 23, 2026

26B-A4B UD-Q4_K_M and E4B Q4_K_M, a recipe inside Qwen4's engine (`engine/families/gemma4/g4_recipe.inc`, `g4_kernels.cuh`), so RAM and SSD spill and every context memory
type come with it. `TIERLM_G4=0`: ggml's graph, as before. RTX 5090. Claude's measurements, not confirmed by Chad.

## Is it right?

Against `rebuild/referee/gemma4_ref.py` (the whole model worked out on the processor in full precision), with `gemma4-acc.sh`. Text: a chat turn (45 tokens) and the model's own
reply to it, 1,400 tokens, past the sliding window. Scores are for the reply, from token 45 on.

| Setup | 26B: mean KL, same top word | E4B: mean KL, same top word |
|---|---|---|
| All on the card | 0.0045, 98.5% | 0.0007, 98.7% |
| Part in RAM (26B: card limited to 9 GB; E4B: 4.2 GB, build before the speed work) | 0.0062, 98.2% | not scored apart; all 1,400 tokens 0.0009, 98.7% |
| Too little RAM, the rest read from the file (card 9 GB / 2.6 GB, RAM set to 16 and 6 GB free / 8 and 1.2) | 0.0053, 98.6% | 0.0008, 98.9% |

- The first 45 tokens (the chat format's own words) are touchy in 26B: mean KL over all 1,400 is 0.02, with bad words from token 4. The exact calculation with only its inputs
  rounded to 8 bits, as the engine does, moves as much there (29-token text: 0.114, the engine 0.169). So a short chat turn can't judge 26B; `SKIP=45` in `vs_ref.py` scores without them.
- "Too little RAM" is imitated: Windows may still have had the file in memory, so this checks the answers, not the drive's speed.

Context memory types, the reply only; next to each, the exact calculation with the same rounding (what the type itself costs). Build before the speed work, which didn't touch them:

| Type | 26B engine | 26B exact | E4B engine | E4B exact |
|---|---|---|---|---|
| f32 | 0.0056, 97.9% | | 0.0008, 99.0% | |
| q8_0 | 0.0070, 98.3% | 0.0022, 98.7% | 0.0008, 98.9% | 0.0001, 99.7% |
| q5_0 | 0.0259, 95.4% | 0.0263, 95.2% | 0.0044, 97.4% | 0.0036, 97.6% |
| q4_0 | 0.0803, 92.3% | 0.0797, 91.9% | 0.0164, 94.7% | 0.0179, 94.5% |

q5_0 and q4_0 cost 26B quality; the engine adds nothing to it.

## Speed

128K, 16-bit, sampling on (temperature 1, top-k 20, top-p .95, min-p .05), no guessing, 1,024 tokens, through the API, one start, in order: human, python, nico, castle, essay.

| Setup | First version | Final | Average, code | Old engine, published |
|---|---|---|---|---|
| 26B, all on the card | 163 164 164 162, 162 | 215 215 216 215, 217 | **215** | 178 at 64K, 183 to 193 at 4K |
| 26B, card limited to 15.3 GB, the rest in RAM | 136 156 150 151, 147 (700 tokens) | 175 202 186 191, 189 | **188** | |
| 26B at 64K, card limited to 12 GB | | 143 169 153 152, 150 | **154** | 85 |
| E4B, all on the card | 131 131 131 131, 132 | 113 231 231 231, 231 | **231** without the first | 210 to 250 at 4K |

The 113 is the first reply ever of a new build (several seconds of setting up); two later starts gave 223 and 222 on the first reply, 233 and 235 on the second (600 tokens).

What made it faster (ms a step, with the profiler on, `gemma4-prof.sh`): E4B 8.3 to 4.9, 26B 6.5 to 5.0.
- The dense part ran on the experts' kernels, 80 to 90 long blocks; now on the wide matrix kernel (`TIERLM_G4_WIDE=0`: as before). E4B: 4.0 to 1.7 ms.
- The norms around each part: one block of 256 threads reading memory in about ten waits a pass, three passes. Now 1,024 threads, each number read once, and the next part's norm in
  the same launch (`TIERLM_G4_FUSE=0`: apart). Joining the launches alone gained nothing.
- E4B's per-layer gate in 16 pieces a row: 1.6 to 0.8 ms.
- 26B's Q8_0 matrices on the ordinary kernel, not the tensor cores: 0.6 ms (`TIERLM_Q4X_TC=1`: the tensor cores).

No gain: the wide down matrix in 4 pieces a row (4.95 against 4.85 ms), 6, 8 or 12 blocks a core instead of 4.

## Compiles

`check-cards.bat` nvidia (RTX 20 to 50) and amd (11 targets, and the whole app for the RX 9070 family): both pass with this code.

## Preview 3 (`tierlm-0.9.13-preview3-windows-rtx50.zip`), tried from its own unpacked folder

RTX 5090 limited to 15.3 GB, 128K, 16-bit, sampling on, one start; replies read for sense. A compile ran beside all but the last row, so those speeds read low. Order: python, essay.

| Model | Tokens | tok/s |
|---|---|---|
| Gemma 4 26B / E4B | 250 | 144 151 / 219 235 |
| gpt-oss-20b | 250 | 260 273 |
| Qwen3.6-35B-A3B Q4_K_M | 250 | 156 163 |
| Qwen4 NVFP4, DFlash, 4 guesses | 250 | 151 141 |
| Qwen3.8-27B Q6_K, no guessing | 100 | 6 6 |
| gpt-oss-120b, all of this PC's RAM | 100 | 30 39 |
| NemoChonk UD-Q8_K_XL (58 GB), all of this PC's RAM, no guessing | 200 | 59 63 |
| **NemoChonk, a 32 GB PC imitated (29 GB of RAM locked, 23.3 free), 8.5 to 9.8 experts a word from the drive** (python, human, essay; nothing else running) | 250 | 36 39 37 |

Not tried from the zip: Flash-Next, a real 5080.

## Preview 4, the all-NVIDIA zip, from its own unpacked folder

The same setup (15.3 GB limit, 128K), 250 tokens, one start, nothing else running but a file check at the start. Python, essay: E4B 207 240; 26B 157 159; gpt-oss-20b 262 274; Qwen4 UD-IQ3_XXS,
no guessing 129 170; Qwen4 NVFP4, DFlash, 4 guesses 157 126. Short first replies on a fresh start: lower than the tables above. The AMD zip: its page opens; no AMD card here.
