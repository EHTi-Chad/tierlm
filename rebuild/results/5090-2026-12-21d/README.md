# RTX 5090, Dec 21 night: what the chat page's drawing costs

The preview's program (built from 6b9e84b; four kernels on, Q8S off), Qwen4-35B-A3B NVFP4 with DFlash 2, 256K, f16 KV, batch
1024, guesses 4 adaptive to 7, T 1, top-k 20, top-p .95, min-p .05. 6.9 GB of the card free after loading, 2.8 to 3.2 GB
while writing. Every reply's checks were picked on the card. Replies cut at 2,048 tokens (castle: 8,192), prompt "human"
unless said. Brave 159, blank profile, maximized on a 3840x2160 screen at 165 Hz; the cases took turns.

A check's time grows with its guesses (about 0.7 ms each), so "extra" is fitted at 4.75 guesses a check, against the same
request made by the page with nothing drawn. The +- is one standard error.

| Case | Runs | ms a check | Extra |
|---|---|---|---|
| Nothing drawn | 3 | 7.95 | |
| Page as it is, every frame | 3 | 8.86 | +0.91 +- 0.06 |
| Every 2nd frame | 3 | 8.59 | +0.64 +- 0.06 |
| Every 3rd frame | 3 | 8.32 | +0.38 +- 0.06 |
| Castle prompt: every frame / every 3rd | 2 / 2 | 8.93 / 8.68 | +0.81 +- 0.11 / +0.56 +- 0.07 |
| Preview panel with a small 3D scene (3,600 cubes, 165 frames a second) | 2 | 9.06 | +1.10 +- 0.05 |
| The same, the scene hidden | 2 | 8.74 | +0.78 +- 0.04 |
| Hidden, and every 3rd frame | 2 | 8.34 | +0.38 +- 0.04 |

Earlier the same night, before the setting existed (frames held back from outside the page), Brave: every frame +0.79, 3rd
+0.28. In the app's own browser pane: every frame +0.79, 2nd +0.56, 3rd +0.44, experts map in view +0.89 (+- 0.07).

- The speed graph is not it: with its drawing off, 9.26 ms against 9.20 (three runs each, not fitted).
- Drawing without the card is worse: Brave with --disable-gpu 9.4 to 9.6 ms, with --disable-gpu-rasterization 8.8 to 9.9.
- The page against the API was put at 1.3 ms before; like for like it is 0.8 to 0.9.
- tok/s, castle, every run: nothing drawn 495, 532; every frame 392, 381; every 3rd 499, 473. Most of that gap is luck in the
  tokens kept (3.3 to 4.3 a check), not the drawing: the drawing's share is about 5%.
- Not measured: whole replies of 10,000 tokens and more, Chad's own Brave profile with its extensions, a heavier 3D page.
