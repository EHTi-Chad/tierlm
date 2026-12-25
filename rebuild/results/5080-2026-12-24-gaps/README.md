# RTX 5080 PC, Dec 24, night: the time between the card's jobs in a reply

RTX 5080 (16 GB), Ryzen 7 9800X3D, 31 GB RAM. Claude's measurements through the API (`rebuild/referee/gaps.sh`, `ab.py`), not confirmed by Chad. The timers: `TIERLM_Q4X_GAPS=1`
(card: events around the guess and the check; host: `src/gap_clock.h`).

## Where it was (Qwen4 UD-Q4_K_M, 128K, f16, DFlash 4 + lookup 6, greedy, VRAM limited to 14.5 GB, experts held, n-gram table on the SSD)
A check about 2.2 tokens wide, ms: card idle before the guess 0.24, guess 1.54, idle before the check 0.6 to 0.7 (0.9 at 5.5 wide), check 14 to 18. Launching a job: 0.02 to 0.09. Of the idle time before the check
0.47 to 0.6 was one thing: reading the n-gram table's rows. Without Windows' read-ahead call: 6 to 15.

## What changed
- **A check starts before its n-gram rows are read** (`Engine::late_ple`, `k_ple_late`): only layer 1 needs them, and the card waits there if they aren't in. The rows of the word a guess starts from are read while the card guesses.
  `TIERLM_Q4X_LATE_PLE=0`: as before. NVIDIA only. The wait gives up after about a second (Windows resets a card stuck for 2) and the step then fails with a message.
- **The next guess starts as soon as a check is accepted**, while the words are handed out (`TIERLM_Q4X_AHEAD=0`: as before).
- No copy of the whole chat for a check's n-gram rows; prompt lookup goes through the chat once, not up to four times; the check of the context memory's cells runs without early exits.

## Result: new / old (both switches off), 800 tokens, three starts each in turns, the same text in all six
| | tok/s | ms a check |
|---|---|---|
| Python code, new | 154.3 156.8 155.4 (**155.5**) | 27.15 26.71 26.95 |
| old | 149.4 151.8 151.4 (150.9) | 28.03 27.59 27.66 |
| Essay, new | 99.5 100.9 101.2 (**100.5**) | 16.90 16.59 16.50 |
| old | 95.9 98.9 98.7 (97.8) | 17.49 17.55 17.47 |

Idle before the check: 0.07 (old 0.68). Before the guess: no change (0.24), although nearly every guess was started early: the API hands words out in 0.03 ms, so there was little to win. How much of the gain is each switch's wasn't
separated in this test. The two other savings (lookup, chat copy) are in both columns: not timed. Earlier single starts of half-finished versions: 100 to 111 on Python, 71 to 88 on the essay, on and off alike; the speed rose from start to start
as the learned experts did, so they don't compare.

With sampling (temperature 1, top-k 20, top-p .95, min-p .05), no VRAM limit, one start: C++ class 181.7, essay 126.0, a summary 136.5; the parts read were right.

## The next gap: MTP guesses with sampling (Qwen3.8-9B Q8_0, all on the card, 128K, f16, 3 guesses, one start)
Code 169.9 tok/s, essay 115.2. A check of about 21 ms: the guesses 6.1 to 6.9 (one at a time, each waited for), the block catching up 1.9 to 2.0 (also waited for), the check 12.6. Greedy guesses already run as one job.

## Not tested
The 5090 and Chad's file (NVFP4, all on the card; whether its n-gram table is in RAM there, and so what this gains, isn't known); the chat page; sampled text compared word for word; pictures; Flash-Next (same code, no file here); an SSD
that stalls for over a second; the early guess with the word table on the card; AMD (not compiled). `check-cards.bat nvidia`: ok (sm_75, 86, 89, 120), run on the final code.
