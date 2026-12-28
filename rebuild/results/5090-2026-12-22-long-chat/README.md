# RTX 5090, Dec 22, 9:15 to 9:45 PM: why Chad's long chats were slow, and a position bug after pictures

Qwen4 NVFP4, 256K, f16 context memory, DFlash 2, all on the card. His two chats (8:12 to 8:33 PM, build `61e0f985`, his chat page; every
reply's numbers are saved in the chat): tool steps in a workspace, with 8 and 7 screenshots.

## His chats
| Chat | Largest replies | All of it | Prompts |
|---|---|---|---|
| Three.js web page, 2 guesses, cost rule off | 21,768 tokens at 366.5 (3.3 words a check, 9.0 ms), 29,536 at 344.2 (3.3, 9.6 ms) | 57,991 tokens, 337 tok/s | 22 to 41 new tokens 0.2 s, a screenshot 2.4 to 3.2 s (54K to 68K) |
| Voxel scene, 4 guesses, cost rule on, much thinking | 15,673 at 306.6 (2.6, 8.5 ms) | 25,868 tokens, 289 tok/s | 22 to 74 new 0.1 to 0.2 s, a screenshot 1.0 to 1.6 s (18K to 35K) |

Text that is mostly thinking: 221 to 261 tok/s, 1.7 to 2.1 words a check.

## The bug: rotary positions after a picture
A picture of r x c words takes r c cells and moves the text after it on by max(r, c) (a screenshot: about 1,040 cells, 40 places). The new engine
turned every token by its cell, so what it wrote after a screenshot was about 1,000 places off, once more for each picture; prompts, on
ggml's graph, were right. Since the engine first ran in the app. Now each step carries its tokens' 3-part positions (`Engine::set_rope`,
`attn.cuh` r3, b3), the look-back keys too.
- No pictures: 600 words the same, digit for digit. Every position + 1,000 (`TIERLM_Q4X_ROPE_TEST`), 3,000 words: KL 0.011, 0.004, 0.003 by thousand.
- Pictures of four coloured quarters (`long-chat.py`, `PICS=quads`): every colour and place right, 3 pictures a chat, at 21K and 69K, and the first
  picture remembered; also Qwen4 UD-Q8_K_XL from VRAM, RAM and SSD with `q8_0` and DFlash (2 pictures).

## Prompts (`rebuild/referee/long-chat.py`, API, nothing drawn)
| Step | Before | Now |
|---|---|---|
| 43 to 50 new tokens in a 69K chat | 0.26 s (85 tokens) | 0.06 to 0.07 s |
| 18 to 21 new tokens, 21K or 69K | 0.03 to 0.04 s | not changed |
| A 1,280 x 800 picture, 21K | 1.0 to 1.2 s | 1.03 to 1.05 s |
| The same at 69K | not measured here; his chats 2.5 to 3.2 s | 1.2 s |
| First message, 69,103 tokens | 10.8 to 11.9 s (5,800 to 6,400 tok/s) | the same, ggml's graph |

- Up to 256 new text tokens (`TIERLM_Q4X_SHORT`) and pictures of any size (`TIERLM_Q4X_PICS=0`: off) are read by the new engine in windows of 16. ggml's
  graph sent every look-back key to the card again (about 190 MB at 69K, worked out) and, with a picture, chose the look-back on the CPU
  (662 to 851 ms of a step, more with length).
- Only with all experts on the card, or with the RAM pool. A split without the pool (Flash-Next's UD-IQ3_XXS): text as before.

## Not the cause (tested)
Chat length (18 to 21 tokens: 0.04 s at 21K and 69K); idle pauses of 2 s between steps; 3D pages in a browser on the same card (his two pages: 3 to
18% of the card, at most 0.02 s a step). My first two explanations were these.

## Long code replies through the API (build `975991bd`, 4 guesses up to 7, cost rule on, 256K, sampling T 1, top-k 20, top-p .95, min-p .05)
| Prompt | Tokens | tok/s | Words a check | ms a check |
|---|---|---|---|---|
| human | 6,000 | 513.4 | 4.5 | 8.72 |
| castle | 6,000 | 408.9 | 3.2 | 7.84 |
| python | 6,000 | 513.3 | 4.6 | 8.94 |
| human again | 6,000 | 500.2 | 4.4 | 8.81 |
| castle, as long as it can | 20,000 | 422.8 | 3.9 | 9.1 (1.3 guessing, 7.8 checking) |

No slowdown with length: by 2,000 tokens 365 417 437 448 451 449 450 366 407 tok/s.

## Open
His code replies in the chat page: 9.0 to 9.6 ms a check at 3.3 words, 1.2 to 1.8 more than the API at 3.2. Not length, not 3D pages, and
not the page either (`-guess-rule`, measured later). The floor needs about 7.1 at 3.3 words. Drafter positions after a picture still
follow the cells: not looked into.
