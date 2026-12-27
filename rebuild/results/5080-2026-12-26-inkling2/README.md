# Inkling 2 Mini on our engine, Dec 26, 2026 (5080 PC)

`Inkling-2-Mini-UD-Q8_K_XL.gguf`, 22,867,452,896 bytes, checksum the same as on Hugging Face.

Worked out exactly by `rebuild/referee/plain_ref.cpp` with `ink_ref.inc`: perplexity 12.113 over 300 tokens, 8.812 over 1,300.

Does each part matter? The first 100 tokens with one part taken out (`BREAK=name`), perplexity: nothing out 27.750.

| Out | Perplexity | | Out | Perplexity |
|---|---|---|---|---|
| conv (short convolutions) | 519,725.812 | | loop (messages) | 70.632 |
| gate (output gate) | 565,648.212 | | situ (the experts' soft limits) | 29.100 |
| rel (relative positions) | 1,048.646 | | dyn (taps a word) | 27.779: hardly seen, judge by the distance |
| sink | 252.143 | | res (reading over the depth) | no result: the run never finished |
| clip | 110.211 | | tau (full layers past 8,192 tokens) | can't show in a text this short |

`step.sh NAME IDS EXACT [VAR=value]`: the engine word by word against it. `where.py EXACT IDS LIST`: the distance by position. The ids and exact answers (`i300`, `x300`, `i1300`, `x1300`)
are in `C:\dev\referee\ink` on the 5080 PC.

## The engine against it (evening, quick build `build-dev`, word by word, 8K context, f16)

The first try was refused: the type was missing from `kArchs` in `src/model/load.cpp`. With that one line added it was right at the first run.

| Where the experts were | Tokens | Mean distance | Worst | Same first word |
|---|---|---|---|---|
| VRAM and RAM | 300 | 0.0035 | 0.052 | 96.0% |
| VRAM and RAM | 1,300 | 0.0049 | 0.485 (token 848) | 96.7% |
| the same, `TIERLM_BF16_Q8=0` (the BF16 matrices kept) | 1,300 | 0.0049 | 0.477 (848) | 96.7% |
| VRAM, the rest from the model file, no RAM pool made ("not enough RAM free") | 300 | 0.0030 | 0.034 | 97.0% |
| VRAM and RAM, `TIERLM_HOT=live` | 1,300 | 0.0055 | 0.638 (848) | 97.2% |
| VRAM, an 11.0 GB RAM pool (691 of 1,235 experts), the rest from the SSD | 300 | 0.0032 | 0.044 | 95.7% |

(The program's own figures. `where.py` counts only the 100 likeliest words and reads a little lower.) Nothing jumps past the 1,024-token window.

**Token 848 is the 8-bit rounding of the products' inputs, which every family has, not a mistake.** The exact answer worked out with the same
rounding (`Q8IN=1`, 900 tokens) is 0.0042 from the plain one, with the same rough stretch (tokens 700 to 900: 0.0076 and 0.0126 a hundred) and the same worst token (0.258).

**The RAM pool needs 512 places as large as the largest expert:** with this file's BF16 experts 3.1 GB was too little, 11.0 GB enough (the size between isn't tried).
Without a pool the experts come from the file through Windows' memory: right, its speed not timed.

## Speed: `srv.py`, 128K, f16, no guessing, sampling on, up to 800 tokens, experts in VRAM and RAM, one start each

| | C++ | essay (403, 425, 258 tokens) | C++ again | a 1,020-token prompt | 9,221 tokens |
|---|---|---|---|---|---|
| Automatic setting (13 of 24 layers' experts in VRAM), two starts | 32.2 / 32.5 | 32.5 / 32.5 | 32.5 / 32.5 | 104 / 104 | 103 / 103 |
| VRAM experts following (`hot_experts`, `live_experts`) | 56.7 | 52.9 | 58.0 | 173 | 216 |

Prompts are read 16 tokens at a time. Three short questions and the code hidden in both prompts: right in all three starts. The replies were read in part.

## The other families

`ab.py`, OLMoE Q4_K_M all on the card, greedy, 800 tokens, 9 replies each in turns: preview 9's build 482.3 (481.1 to 483.7), this code 481.8 (481.2 to 483.7).
`check-cards.bat nvidia` passes (sm_75, 86, 89, 120), run before the switch was turned on by default (that change is outside the engine library). AMD not compiled.
On by default since this evening; `TIERLM_INK=0`: off (the load is refused, checked).
