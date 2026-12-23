# NemoChonk's guessing block (MTP) on the new engine, Dec 23, 2026

RTX 5090, NemoChonk UD-Q8_K_XL with its Q8_0 draft file, f16 context memory. Claude's measurements, not confirmed by Chad. Off: `TIERLM_Q4X_MTP=0`.

## Is it right?

3,072 tokens of text, so past the 2,048 where its attention turns sparse. `rebuild/referee/nemochonk/mtp_ref.py` works the block out in full precision on
the processor from the same input.

| Compared | Mean KL | Same first word |
|---|---|---|
| Exact calculation / the engine, same input | 0.0020 (0.0009 past 2,048) | 98.8% |
| The engine word by word / after a prompt of 2,560 read 16 at a time, same input | 0.0000 | 100% |
| ggml's block / the engine, each with its own run's input | 0.0108 | 98.1% |

Not a fair comparison, so no claim: ggml's block against the exact calculation (its run's input was a little different). Two correct runs of the engine
with inputs from different text lengths differ by 0.067: the block magnifies small changes in what the main model hands it.

## The crash case

Chad's crash state (`5090-2026-12-23-lend-crash`), "Find the fastest settings" past the crash point, with the ggml fix switched off
(`TIERLM_TRIM_KEEP_GRAPHS=1`): no crash, one run. There, 256K, automatic batch, experts in VRAM: no guessing 66.3 tok/s, 2 guesses 64.1 (one start).

## Speed

64K, batch 1,024, learned experts, 700 tokens a reply, sampling on, order on / off / off / on, every start from the same learned experts.

| Start | python | essay | human | python | essay | human |
|---|---|---|---|---|---|---|
| 2 guesses, first | 125.0 | 104.5 | 125.6 | 127.9 | 106.6 | 130.0 |
| No guessing, first | 99.3 | 96.5 | 99.6 | 106.1 | 93.3 | 100.2 |
| No guessing, second | 99.8 | 94.4 | 99.3 | 104.9 | 94.2 | 100.1 |
| 2 guesses, second | 125.8 | 106.3 | 122.7 | 136.6 | 105.9 | 129.7 |

Code: 127.9 against 101.2 (26% faster). Essay: 105.8 against 94.6 (12%). Guesses kept: 55% on code, 48% on the essay. A check: 15.5 to 18.9 ms, 2.9 to 3.5 of
it guessing.

Card limited to 15.3 GB (`vram_limit_mb=15300`, RAM not limited, so not the 5080 PC), 2 guesses, 400 tokens, one start: 68.7, 67.3, essay 62.5. The block stayed
on the card and on the engine. Not timed there without guessing.

## Not tested

- The block's experts in RAM or on the SSD: they go on the card before the model's, but if they don't fit the block falls back to ggml's graph.
- 1, 3 or more guesses at 64K, a full reply in the chat page, pictures, other context memory types, AMD (compiled only).
- Why 256K with the automatic batch gains nothing: far fewer experts are in VRAM there (2,158 of 20,480; 6,113 at 64K without guessing). A likely cause, not checked.
