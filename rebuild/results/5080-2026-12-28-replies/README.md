# RTX 5080 PC, Dec 28, evening: Qwen4's replies

RTX 5080 (16 GB), Ryzen 7 9800X3D, 31 GB RAM. Claude's measurements through the API, not confirmed by Chad. Qwen4-35B-A3B NVFP4, 128K, f16, DFlash 4 (up to 7) unless a line says otherwise.
Quick build with every weight type, RTX 50 only. Every number: `runs.txt`. The scripts are beside it.

## Kept, on
- **Small float matrices read 16 bytes at a time** (`TIERLM_Q4X_FLOAT_WIDE=0`: as before; `wgemv_epi.cuh`). The sparse attention's indexer (640 rows, BF16) was read one number at a time.
  Attention's first stage at 8 words wide: 2.34 to 0.55 ms. The whole check about 0.6 ms less (C++ 22.2 to 21.6, Python 23.0 to 22.4 and 22.9, essay 27.6 to 26.9), the same text in every run.
- **DFlash's guesses drawn at 0.4 of the temperature** (`TIERLM_DFL_TEMP=1`: as before). 6,270 recorded guesses: the chance one is kept rises in all five prompts (C++ .869 to .881, essay .588 to .628).
  Sampled replies, 4 starts each: words a check 2.5 to 6% more in all five, tok/s +0 to 3%, 1.8% on average: no more than the spread between runs, so the speed by itself isn't proven.
- **A fault in every version before, fixed** (`TIERLM_SPEC_CUT_OLD=1`: as before): with sampling and an MTP block, guesses past the set number were left out by looking at how sure the *later* ones were, which depends
  on the words drawn. By simulation (a small made-up model) that leans replies to some words and to ending (0.713 to 0.737; 0.0228 to 0.0252). Now each place is decided before its word is drawn and nothing is cut.
  Qwen3.8-9B Q8_0, 7,500 words a set: no lean seen in the old way either, so it was small in practice. Speed, 3 starts, new / old: essay 133.5 / 132.7, C++ 177.5 / 181.0, Python 189.4 / 197.7: no difference shown.
  With DFlash and the guess rule (the default) it never applied.

## Do the words keep their chances?
Counting first words against a run without guessing said no (p .000 to .047), for the old guesses as for the new: "brass" 32% without, 23 to 25% with. The new per-word log (`TIERLM_SPEC_ROWS`, `rebuild/referee/rows.py`)
shows why it isn't the guessing: at that very place the model's own chance is .251 with guesses checked and with none checked (`TIERLM_SPEC_OFF=1`), the other words the same to three decimals. The run "without" had loaded
without the drafter, so other experts were in VRAM. That this is the cause is likely, not shown. The words that came out follow the logged chances (z +0.7 and +0.0 over 1,012 choices).
An independent review of the whole path (draw, choice of how many, keep test, replacement) found it right for Qwen4 with DFlash.

## Tried, no gain, off
- `TIERLM_Q4X_GDN=1` and `2`, `TIERLM_Q4X_COMMIT_ASYNC=1`: within 0.1 ms of 21. `TIERLM_Q4X_GDN_MID=1`: other text, no faster.
- `TIERLM_Q4X_GROUP` (reads issued together: 1 the experts' last sum, 2 attention's values, 4 DeltaNet lets the next launch load early): the same text, within 0.1 ms. **1 never runs where a layer's experts are split
  between VRAM and RAM, so on this card not at all: time it on the 5090** (estimated from the code: 0.18 ms a check at 8 words wide).
- `TIERLM_DRAFT_COST_WHOLE=1` (how many guesses by the whole reply's speed) and `TIERLM_DFL_ROUND=32` (longer rounds before the drafter rests): 15 replies each way, +2.6 and +3.3% alone, +1.9% together; taken apart
  about 0.6 and 1.3%, less than the luck between replies. A simulation from recorded guesses says about 1% each.

## Left, from the two agents' reading (estimates, nothing timed)
Context update and next guess queued behind the check, without the host between them (0.15 to 0.25 ms); the attention indexer's keys, a block a token (0.08); the router's plan (0.07); taps copied to the host that nobody reads (up to 0.1);
prompt lookup longer than 6, so it can lengthen a full guess.

## Not run
The 5090, an AMD card, the chat page, the release build, other KV types, pictures; Flash-Next and Nemotron, which use the wide read too (no files here).

## Checked
Final code: 16 of 16 hidden codes (prompts of 370 to 11,291 tokens) in Qwen4 UD-Q4_K_M and NVFP4, Qwen3.6 Q6_K and Qwen3.8-9B Q8_0 (`small-card.py`, mode prompts). `check-cards.bat nvidia` and `amd`: ok.
