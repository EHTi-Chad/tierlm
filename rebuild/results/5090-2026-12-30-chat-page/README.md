# RTX 5090, Dec 30: the floor test in the real chat page, the six reply switches on and off

Run by Claude at Chad's word, in his place; **not his own test**. The preview's program (`build-gate-cu12.9`, code of `9e428627`) and its page, port 8041,
in a Brave window of 1920 x 1080 with a temporary profile. Driver 621.47, Ryzen 9 9950X3D. Qwen4-35B-A3B NVFP4, all in VRAM, 262,144 tokens, KV f16,
1 connection, the settings saved in Chad's own copy: speculative 1 (adaptive up to 7), DFlash 2, lookup automatic, temperature 1; thinking off.
Five code prompts, each in a new chat, each reply run to its own end. Starts in the order on, off, off, on. "On": the six and the expert map (`TIERLM_Q4X_PICKS=1`).

| tok/s (tokens, ms a check) | on, start 1 | on, start 4 | off, start 2 | off, start 3 |
|---|---|---|---|---|
| castle, three.js | 637.6 (18,001, 7.06) | 537.2 (10,888, 6.70) | 572.1 (13,943, 7.87) | 495.5 (12,577, 7.47) |
| C++ class | 680.4 (12,094, 7.35) | 687.6 (6,375, 6.98) | 562.3 (10,027, 8.54) | 570.5 (18,001, 7.89) |
| Python todo | 690.4 (9,194, 7.39) | 717.0 (9,189, 7.25) | 582.1 (13,074, 8.76) | 566.1 (6,094, 7.95) |
| snake, HTML | 670.1 (12,685, 7.31) | 703.1 (10,232, 7.11) | 577.4 (11,266, 8.66) | 589.4 (12,028, 7.80) |
| inventory API | 764.9 (20,677, 7.45) | 748.9 (22,545, 7.61) | 644.8 (21,093, 8.53) | 630.6 (18,584, 8.25) |
| **plain average** | **688.7** | **678.8** | 582.0 | 570.4 |

**On: 683.8 tok/s over ten replies, 7.22 ms a check, 4.95 words. Off: 579.1, 8.17 ms, 4.74 words.** 18% more; a check is 12% shorter, worth about 13%; the rest is
more words a check, luck of the texts. Over the 560 floor and the goal of 675 for code; ms a check is still above Basalt's 6.5.
The estimate of the night before (about 610 in the page) was too low. Off is also above Chad's 0.9.16 replies (480 to 621): those followed a 65,000-token prompt in part, and were other jobs.

- **The text:** all 20 replies ended by themselves, code fences closed, no stray marks. Every page script passes `node --check`. Every Python block parses but two, in one reply (on, start 1):
  the model named an enum member `in`, a reserved word, and used it the same way in both. A model's slip, not damaged text. The C++ was not compiled, nothing was run but the snake page's start screen.
- **The expert map on the page**, everything in VRAM: full, 3,870,400 picks after one 12,091-token reply (40 layers x 8 x 12,095 words: right). That reply: 723.8 tok/s, not in the average.
- Not run: long prompts, thinking on, prose, pictures, several chats, the preview's start file itself (its switches were read from it, and the same program started).

## Chad's own runs, the same morning
The preview from its start file, the six and the map on, 256K, f16, his Brave window; the first two read from his screenshots, the third from the line he sent (speculative 4, adaptive up to 7).

| | Reply | Words a check | ms a check (worked out) |
|---|---|---|---|
| castle, three.js | 16,148 tokens at **637.4 tok/s** | 4.6, 71% kept | 7.2 |
| a snake game and a C++ class of 23 properties, one prompt | 11,934 tokens at **607.2 tok/s** | 4.3, 68% kept | 7.1 |
| third: C++ class "human", 20 properties | 4,671 tokens at **689.5 tok/s** | 5.0 | 7.3 |

Average 644.7, three replies of the five the floor test asks for. His words: the text looks good, the expert map is working, "super fast". The castle page runs.

Again: `rebuild/referee/page-floor.mjs on off off on` (needs `C:\dev\referee\page-test\tierlm-settings.json`), then `check-code.py`.
