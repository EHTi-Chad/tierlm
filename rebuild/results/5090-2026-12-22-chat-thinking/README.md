# RTX 5090, Dec 22, 11:40 to 11:43 PM: Chad's chat page on build `71e3a34f`, with thinking on

Qwen4 NVFP4, 256K, f16, all on the card, DFlash 2, guess rule on, temperature 1, top-k 20, top-p .95, min-p .05, thinking Low. A new
chat for each prompt. Speeds are the page's own; the thinking share is counted in characters of the saved chat.

| Reply | Tokens | tok/s | Checks | Words a check | ms a check | Thinking |
|---|---|---|---|---|---|---|
| C++ `human` class | 9,983 | 407.9 | 2,610 | 3.8 | 9.4 | 15% |
| C++ `Nico` class | 4,450 | 397.6 | 1,237 | 3.6 | 9.0 | 20% |
| Voxel castle | 12,191 | 304.3 | 5,037 | 2.4 | 8.0 | 62% |
| **Average** | | **369.9** | | | | |

## Not comparable with Dec 21 as it stands
The replies of Dec 21, by the same count: `human` 494.4 tok/s, 0% thinking; castle 453.1, 12%; castle 440.9, 0%; `Nico` 423.0, 0%; `Nico` 352.8,
58%; animated castle 297.9, 60%. The four with little or no thinking average 453, the two with much 325. Thinking text runs at 221 to
261 tok/s (`-long-chat`). Taking that out, tonight's code would be about 450 to 500 tok/s for `human` and `Nico`: **an estimate**. The
castle has too much thinking to say. The same prompts with thinking off: not run.

Still there: about 9 ms a check at 3.6 to 3.8 words, against 8.2 to 8.4 at 3.9 in the API runs of `-guess-rule`. Not explained.

## Find the fastest settings, 11:39 PM, just before
No guessing 227.2 tok/s; 1 guess 291.5, 2 286.1, 3 291.0, 4 288.0; in real use, 2,000 tokens into a chat: code 349.0, text 276.9. It saved 1
guess, which is noise. It didn't slow these replies: with the guess rule on, DFlash offers all 7 guesses whatever is set (read from
`src/speculate.cpp`), and these replies averaged 4.0, 3.8 and 2.4 guesses a check. It also turned "Keep the busiest experts in VRAM" and
"Let the VRAM experts follow the conversation" off.

## The thinking setting was forgotten (fixed in `92278166`)
Finding the fastest settings, and every load from the setup screen, saved over the model's settings without the thinking choice, so the
next load turned thinking off. Checked: the new function by itself (5 cases), and it compiles for every card
(`scripts\check-cards.bat nvidia`, `amd`). Not checked: a real load or a real run of the fastest settings.
