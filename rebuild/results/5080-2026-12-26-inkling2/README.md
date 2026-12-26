# Inkling 2 Mini: the exact answer, Dec 26, 2026 (5080 PC, processor only)

`Inkling-2-Mini-UD-Q8_K_XL.gguf`, 22,867,452,896 bytes, checksum the same as on Hugging Face. No engine run yet: nothing here is a speed.

Worked out exactly by `rebuild/referee/plain_ref.cpp` with `ink_ref.inc`: perplexity 12.113 over 300 tokens, 8.812 over 1,300.

Does each part matter? The first 100 tokens with one part taken out (`BREAK=name`), perplexity: nothing out 27.750.

| Out | Perplexity | | Out | Perplexity |
|---|---|---|---|---|
| conv (short convolutions) | 519,725.812 | | loop (messages) | 70.632 |
| gate (output gate) | 565,648.212 | | situ (the experts' soft limits) | 29.100 |
| rel (relative positions) | 1,048.646 | | dyn (taps a word) | 27.779: hardly seen, judge by the distance |
| sink | 252.143 | | res (reading over the depth) | no result: the run never finished |
| clip | 110.211 | | tau (full layers past 8,192 tokens) | can't show in a text this short |

`step.sh NAME IDS EXACT [VAR=value]`: the engine word by word against it (never run). The ids and exact answers (`i300`, `x300`, `i1300`, `x1300`)
are in `C:\dev\referee\ink` on the 5080 PC.
