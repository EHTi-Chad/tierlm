# gpt-oss on the new engine, Dec 23, 2026

The step written on Dec 20 (`engine/families/gptoss`), now a recipe inside Qwen4's engine (`gpo_recipe.inc`), so it has the RAM and SSD spill and every context memory type.
`TIERLM_GPO=0`: ggml's graph, as before. Speeds: `5090-2026-12-23-128k`. RTX 5090, 20b MXFP4 unless a row says otherwise.

## Is it right?

`rebuild/referee/gptoss_ref.py` works the whole of 20b out in full precision on the processor (26 s for 517 tokens). Text: a chat turn and gpt-oss's own reply to it.

| Against the exact calculation | Tokens | Mean KL | Same top word |
|---|---|---|---|
| All on the card | 517 | 0.0042 | 98.8% |
| 230 of 768 experts on the card, the rest in RAM | 517 | 0.0023 | 98.1% |
| RAM too small, the rest from the drive, fixed / following the reply | 200 | 0.0057 / 0.0080 | 99.5% / 96.0% |
| Context memory f32 / q8_0 | 200 | 0.0055 / 0.0125 | 97.0% / 94.0% |
| Context memory q5_0 / q4_0 | 200 | 0.17 / 0.52 | 78.5% / 67.5% |

- ggml's prompt reader against the exact calculation, after 333 and 517 tokens: 0.0017 and 0.0275; the engine there: 0.0000 and 0.0003.
- **q5_0 and q4_0 cost gpt-oss quality, on any engine**: the same rounding in the exact calculation gives 0.15 and 0.65 (80.0% and 65.0%).
- 120b: its replies were read (part of a C++ class, an essay), also with most of it on the drive; no exact calculation.

## A loader bug, also in the released versions' code

With too little RAM, the experts' small bias tables were left on the drive, and the card's copies of them were never filled: wrong text from gpt-oss (27.9% same top word). Found
in the first SSD run here. They stay in RAM now (`src/core/placement.cpp`). It is in the loader both engines share; the old engine wasn't run to confirm it there.

## Not tested

The chat page, guessing (prompt lookup), long chats and prompts, HyperNova-60B, other files than MXFP4, a drafter (goes to ggml), AMD (compiled only). More than one connection or card: ggml.
