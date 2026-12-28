# The released 0.9.13 zip on Chad's RTX 5090, Dec 27, 2026, evening

Chad's own runs in his chat page, one reply each. Qwen4-35B-A3B NVFP4, 256K, f16, DFlash 2 with 4 guesses (up to 7), prompt lookup 6, all experts in VRAM (21.0 GB; the n-gram table in RAM, 21.5 GB).
Driver 621.47, Ryzen 9 9950X3D. Sampling and the thinking setting aren't in the specs lines.

| Reply | Prompt | Reply tokens | tok/s | Words a check | Guesses kept | ms a check (worked out) | Basalt, the same evening |
|---|---|---|---|---|---|---|---|
| C++ `human` class, new chat | 58 | 7,287 | **462.1** (fastest moment 963.9) | 4.7 | 81% | 10.2 | 675.4, 4.4 words, 6.5 ms |
| Whale essay, same chat | 7,371 (26 new) | 2,324 | **220.9** | 1.6 | 47% | 7.2 | 349.9, 1.85 words, 5.3 ms |
| Web page about tierlm, long prompt | 64,817 | 12,207 | **360.4** (fastest moment 862.5) | 3.5 | 73% | 9.7 | not known |

**Prompt: 64,817 tokens read at 5,299 tok/s (12 s)**, 189 us a token, about 387 ms for each 2,048. Basalt read about 50,000 at 20,813 (48 us a token): 3.9 times as fast, not the same prompt.
The earlier record of 5090 prompts (`5090-2026-12-24-prefill-short`) gives about 160 ms for a first piece of 2,048, so roughly 225 ms of each later piece would be the sparse attention (an estimate; on the 5080 it is measured: 251 ms a piece against 9).
One code reply, so not the floor test (464 on average).

## A smaller browser window, the same evening
C++ class, new chat, 55-token prompt, the window shrunk to about 1,120 x 680: **510.5 tok/s**, 5,530 tokens, 5.3 words a check, 81% of guesses kept (lookup 31 of 46; 5 of 24 in the 462.1 run), fastest moment 1009.5.
Worked out: 10.4 ms a check, against 10.2 in the big window. So this run was faster by its words a check, not by its time a check: the two replies are different texts, and one run each can't show what the window costs.
Chad: there is lag between writing words and drawing them. Known: drawing shares the card with the model, 0.1 to 0.4 ms a check in `5090-2026-12-22-guess-rule`, about 0.8 of 8.8 on a 165 Hz screen by the note in `web/index.html` (half of that at every 3rd frame).
Not explained: his page's 10.2 to 10.5 ms against 7.2 to 7.7 through the API (another day, shorter replies).
To settle it: the same prompt at temperature 0 (the same text, or nearly), once with the big window, once minimized while it writes; compare the ms a check.
Chad, right after: his point is the page itself: at 4K drawing is slower, and the larger the window, the more it holds things back. The page is being worked on for that.

## Completely minimized
The C++ class again, new chat (56-token prompt), the browser and the program's log window both minimized (Chad), so it can't tell the two apart: **534.8 tok/s**, 7,494 tokens, 5.1 words a check, fastest moment 1015.9.
Worked out: 9.5 ms a check, against 10.2 (big window) and 10.4 (small window): about 0.7 to 0.9 ms less without drawing, 7 to 8%. One run each and different texts, so the size of it isn't settled. About 2 ms against the API's 7.2 to 7.7 stays unexplained.

## 563.5, the fastest so far
The C++ class, new chat (56-token prompt), same settings: **563.5 tok/s**, 4,509 tokens, 5.3 words a check, fastest moment 1025.6. Worked out: 9.4 ms a check, against 10.4 in the small-window run with the same 5.3 words. **In Chrome, not Brave** (Chad; the runs before it were in Brave). The window's size, or whether it was minimized: asked, not answered yet. So the page has to be measured in both browsers.
