# Muse Glimmer 1.5 30B on our engine: first runs (5080 PC, Jan 2, 2027)

Code: commits `3d78f32` (the layer) and `72b4198` (the chat format) on `rebuild`. The family loaded only with `TIERLM_MUSE=1` in these runs; since then it is on by default (`TIERLM_MUSE=0`: off), checked with one short chat.
File: `Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS.gguf` (12.6 GB) from `ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF`, SHA-256 as Keyhole lists it.
Card: RTX 5080 16 GB, 31 GB RAM. Everything below is measured, one start each, unless it says otherwise.

## The formula, against a plain reference

`rebuild/referee/muse_ref.inc` (with `plain_ref.cpp`) computes the model in plain floats on the processor, from the file's own keys and
Keyhole's description of the layer. Its perplexity on our own text (`docs/ARCHITECTURE.md`), and with one part broken on purpose:

| | Perplexity, 96 tokens |
|---|---|
| As written (neighbouring pairs rotated) | 43.1 |
| Halves rotated instead (`MUSE_ROT=halves`) | 1,894 |
| Positions in every block (`MUSE_BREAK=2`) | 50.2 |
| No attention gate (`3`) | 17,512 |
| Embedding not normed (`4`) | 28,901 |
| No norms after a part (`5`) | 495,619 |
| After-part epsilon 1e-5 instead of 1e-8 | 43.2 |

Over 320 tokens: 12.9. The token ids come from `raw/exact/tok.py`, a plain GPT-2-like split with the file's merges: not proven to be the
model's own `llama4` split, so the perplexities are a check of the formula, not the model's published figure. The two epsilons can't be
told apart by this test. No run of another program stands behind the reference.

## Our engine against the reference (RTX 5080, all in VRAM, word by word)

| Tokens | Same first word | Mean KL | Worst KL |
|---|---|---|---|
| 96 | 100% | 0.00012 | 0.0038 |
| 320 | 99.4% | 0.00083 | 0.0365 |

Both texts are shorter than the 2,048-token window, so the window's ring is not held against the exact answer here.

## Chats (128K, f16, greedy, thinking off = reasoning strength 8, no drafter)

| Where the model is | Replies, tok/s | ms a check | Notes |
|---|---|---|---|
| All in VRAM | 59.2, 57.2 | 19.8, 19.1 | a sum, then a Python task (300 tokens) |
| Held to 8 GB of the card (`vram_limit_mb=8000`) | 11.1, 10.3 | 108, 103 | 6.2 GB of weights in RAM; 13 layers' context memory in RAM, read by the card |
| The same, context memory kept on the card (`TIERLM_KV_LAYERS_RAM=0`) | 7.7, 7.5 | 151, 149 | 8.0 GB of weights in RAM |
| Held to 6 GB, the PC made to look like 5 GB of free RAM (`TIERLM_TEST_PC_RAM_MB=8000,5000`) | 6.0, 5.9 | 184, 184 | SSD tier: 44 layers, 6.4 GB, read as needed |

Every reply reads right (`raw/*/`): 17 + 25 = 42 with two sentences about the sea; the README summed up correctly (2,963 tokens, past the window);
runnable-looking Python. Prompts in these runs were read 16 tokens at a time (about 300 tok/s); the whole-prompt reader came after them, below.
The SSD run's file was in Windows' file cache (the PC really has 31 GB), so a PC that is truly short of RAM will be slower than 6 tok/s.

## The whole-prompt reader (added after the runs above; `TIERLM_MUSE_PREFILL=0` switches it off)

Against the reference, the last token's answer at 16 prompt lengths from 17 to 320: the same first word at all 16, mean KL 0.00027, worst 0.0018.

| Prompt | Read at once, tok/s | 16 tokens at a time, tok/s |
|---|---|---|
| 169 tokens | 718 | 312 |
| 2,735 tokens (2,586 new) | 875 | 320 |
| 11,964 tokens (11,810 new) | 876 | 290 |
| 2,735 tokens, held to 8 GB of the card | 869 | not run |

All in VRAM unless said. Replies after each: 58.5, 54.0, 46.8 tok/s (reader) and 59.2, 52.5, 46.0 (without). The two ways' greedy texts part within the
first 50 to 230 characters and both read right, the 11,964-token one included (`raw/prompt-reader/`). Held to 8 GB the reader takes 1.5 GB of the card,
so 6.7 GB of weights sit in RAM instead of 6.2 and replies were 9.0 and 8.6 tok/s against 11.1 and 10.3 without it (one start each: not a fair timing).

## Compiles
`scripts\check-cards.bat nvidia` and `amd` passed on the layer and chat-format commits (`raw/check-cards.txt`): sm_75, 86, 89, 120; all 11 AMD targets and
the app for gfx1201. Not run again after the prompt reader was added.

## Tool calls (OpenAI API, `raw/tools/`)

One tool, `reasoning_effort` low, greedy: the model reasoned, wrote a note, called `get_weather` with `{"city":"Toronto","days":3,"units":"c"}`
(the integer as an integer), and after the tool's result wrote the forecast. `raw/tools/2.txt` is the second prompt exactly as the model read it.
The prompt builder was written from the file's chat template by reading it; it was not compared with a run of the template itself.

## Not done
The GGUF drafter (guessing), pictures, AMD (compiles; not run), several connections,
a real 8 GB card, q8_0 context memory, the chat page by hand, sampling other than greedy.

## Past the 2,048-token window
A 2,400-token text, word by word on the engine: its own perplexity by stretch is 10.1 (0 to 319), 7.3, 12.4, 7.2, 8.0 and 9.0 (2,040 to 2,399), so nothing
changes where the window starts to cut. The exact answer for that text was first computed with the wrong rotation (an old copy of the reference program:
perplexity 1,197) and is being computed again; until it is compared, past the window the engine is held only against its own steadiness and the replies read.
