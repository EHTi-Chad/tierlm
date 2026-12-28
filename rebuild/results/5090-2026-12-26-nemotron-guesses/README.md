# Nemotron 3.5 Super's own draft block on our engine (Dec 26, 2026, RTX 5090 PC)

Claude's measurements, not confirmed by Chad. RTX 5090, Ryzen 9 9950X3D, 64 GB RAM. NVIDIA's Super-VL 120B-A12B Q4_K_M (70 GB, `G:`). Quick build (`build-dev`, RTX 50 only) of `8f371bef` plus this folder's commit.

**What it is:** `blk.88`: `eh_proj` on [the token's embedding ; the hidden state of the token before], each behind its own norm; attention, then latent experts beside the shared one, a norm before each, both added to
the stream; a last norm; the model's own head. The order was checked against SGLang's `nemotron_h_mtp.py`; what that file leaves open was measured: the hidden state is the one after the model's last norm (perplexity of the exact block 13.6; with the
one before the norm 29.3). Code: `nm_mtp_body` in `engine/families/nemotron/nm_recipe.inc`. `TIERLM_NM_MTP=0`: not loaded. It takes about 1.6 GB of VRAM (worked out), so more of the model's own experts lie in RAM (42.1 GB against 40.3).

## Right?

- The block alone, 294 tokens of an English text, against the exact answer (`plain_ref`, `MTP_HIDDEN=`): mean KL 0.00055, worst 0.0111, same first word 99.0%. With the two inputs swapped in the exact answer 8.5: the test sees a mistake.
- Greedy replies, experts held in place, 0 / 2 / 4 guesses: a C++ class, an essay (250 tokens) and a sum, letter for letter the same, with 45 and 52 guesses thrown away on code and essay at 2. The same with a RAM pool of 14.7 GB (4,728 of 12,704
  experts outside VRAM) and the rest on the SSD, 150 tokens, 0 and 2 guesses, twice.
- A code hidden in 14,375 tokens found, with guessing and without; that prompt read at 1,686 and 1,562 tok/s.

## Speed: 128K, f16, sampling on (temperature 1, top-k 20, top-p .95, min-p .05), 800 tokens, VRAM and RAM, experts following, prompt lookup off, every run in order

| Setting | C++ class | Average | Essay | Average |
|---|---|---|---|---|
| Block not loaded, one start | 44.2 42.2 | 43.2 | 39.1 41.2 | 40.2 |
| Block loaded, no guessing, one start | 42.8 42.0 | 42.4 | 38.0 40.3 | 39.2 |
| 2 guesses, guess rule off, two starts | 45.5 45.4 / 45.0 49.8 | 46.4 | 44.7 46.2 / 37.7 42.4 | 42.8 |
| 3 guesses, guess rule off, one start | 45.7 45.1 | 45.4 | 42.5 46.1 | 44.3 |
| **2 guesses, guess rule on (the default), two starts** | 48.2 51.6 / 47.0 48.6 | **48.9** | 43.0 49.5 / 40.6 48.9 | **45.5** |
| 3 guesses, guess rule on, one start | 48.4 49.0 | 48.7 | 45.4 47.3 | 46.4 |

- About 13% more than without the block, on both. A check of 2.7 words took 57 ms, a single word about 24: the experts in RAM cost nearly as much for every word of a check, so guesses gain little here.
- **From the SSD guessing gains nothing** (greedy, experts held, 150 tokens, a short PC imitated): code 7.3 7.3 without, 6.9 6.9 with; essay 6.4 6.4 and 6.4 6.4. The file may have been partly in Windows' memory.
- The guess rule (`TIERLM_DRAFT_COST_MTP`) is on by default for this family only; `=0`: off. For the others it stays off (NemoChonk from the SSD, Dec 24).

**Not run:** "Find the fastest settings" and the chat page with it, prompt lookup beside the block, more than 4 guesses, q8_0, a 24 GB or smaller card, whether sampled words keep their chances with this model (`chances.py`), RTX 20 to 40 and AMD (compiled only).

Scripts: `mtp.sh` here (the block word by word), `rebuild/referee/guess_real.py` (several numbers of guesses in one load).

**The full build too** (`build-gate-cu12.9`): Super's sum right, an essay of 400 tokens at 40.3 tok/s with 2 guesses. NemoChonk UD-Q8_K_XL (its block's hand-over shares this code), greedy, experts held, 250 tokens: the same text at 0 and 2 guesses, 61.0 and 60.8
against 65.7 and 65.8 tok/s. **Both compile checks pass:** RTX 20 to 50; the engine for the AMD targets and the app for the RX 9070 family.
