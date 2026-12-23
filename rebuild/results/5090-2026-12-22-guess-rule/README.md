# RTX 5090, Dec 22, 10 to 11:30 PM: what a reply loses in the chat page, and the guess rule's wrong timings

Qwen4 NVFP4, 256K, f16, DFlash 2, T 1, top-k 20, top-p .95, min-p .05, build `975991bd` unless noted. `rebuild/referee/page-speed.mjs`: the real page in a
browser window of its own, against the API alone, the same prompt, stopped after 12 to 50 s. Thinking low where Chad's prompt is used.

## The chat page costs 0.1 to 0.4 ms a check, not 1.2 to 1.8
| Prompt, setup | tok/s | Words a check | ms a check |
|---|---|---|---|
| Castle, 12 s, API: 3 runs | 396.7 463.8 468.5 | 3.1 3.9 3.9 | 7.81 8.41 8.32 |
| The same, page drawing (126 frames a second), every frame: 2 | 392.3 441.6 | 3.1 3.7 | 7.90 8.38 |
| The same, every 3rd frame: 2 | 366.3 406.2 | 2.7 3.1 | 7.37 7.63 |
| A three.js shop page, long, 50 s: page, API | 463.9 478.5 | 4.0 3.9 | 8.62 8.15 |
| The same, 25 s, 2 guesses, rule off: page, API, page | 497.0 507.4 513.9 | 4.3 4.2 4.5 | 8.65 8.28 8.76 |
| The same in Brave, 22 s, his settings: full screen, window, full screen every 3rd frame, API | 514.9 520.7 554.5 566.7 | 4.7 4.9 5.2 5.2 | 9.13 9.41 9.38 9.18 |

So his 9.0 to 9.6 ms a check at 3.3 words (8 PM, `61e0f985`) is **not explained**: not the page, browser, screen size, build or settings.

## His own prompt (a three.js web page), API
| Setup | tok/s, every run | Average |
|---|---|---|
| Right after the runs above, same server: page, page, API | 503.1 515.9 543.4 | 521 |
| `975991bd`, rule on, 4 guesses, 24 s, two starts | 428.2 431.8 428.8, 389.9 454.6 449.6 | 430 |
| `61e0f985`, rule off, 2 guesses, 24 s, two starts | 417.0 440.5 428.3, 414.7 440.5 401.7 | 424 |
| 15 s: new, rule off, 2; 8 PM build, rule on, 4; new, on, 4, short prompts the old way | 414.9 417.6 437.7; 401.8 392.5 450.5; 410.4 419.6 427.5 | 423; 415; 419 |
| Twice, then the long prompt twice, then his twice, 20 s | 449.9 460.4, 518.7 463.2, 458.5 468.1 | |

The first row's 4.7 to 4.9 words a check came back in no other start: not explained. Text written before doesn't carry over (last row).

## The guess rule (`TIERLM_DRAFT_COST=1`) learned wrong times
It picks how many guesses to check from each width's time so far. The first check of a width also sets it up on the card, and that time kept 95% of the
weight: 5 wide 11.4 ms, 6 10.3, 8 13.9, against 7.9 for 7. Those widths were then hardly picked. Now the first two checks of a width aren't timed, the next
are averaged, and a slow one counts at most 1.5 times (`TIERLM_DRAFT_COST_RAW=1`: as before).

| His prompt, 20 s, starts in turns | tok/s | Average | Times learned, 1 to 8 wide |
|---|---|---|---|
| Fixed | 408.7 419.5 483.3, 426.9 495.8 487.6 | **454** | 4.4 5.0 5.8 6.4 7.1 7.9 8.3 9.3 |
| As before | 431.3 438.2 456.3, 417.7 420.5 406.1 | 428 | 4.4 5.0 5.8 6.4 8.2 7.9 9.8 14.0 |

The times are right now. The speed: 6% more on average, with runs that spread by 20%: promising, not proven. The first runs of a start are the slow ones.

`scripts\check-cards.bat` with it: NVIDIA sm_75, 86, 89, 120 ok; AMD's 11 targets and the app for gfx1201 ok.

## Settings (`rebuild/referee/settings-check.py`, 41 cases), three run
As usual: new engine, 2 of 2 answers right. KV `q8_0`: the same. 2 connections: right, but **on the old engine** ("this context memory layout").
