# RTX 5090, Dec 22: NemoChonk on the new engine

NemoChonk-Nano-95B-A7B-Preview, Unsloth UD-Q8_K_XL (58 GB, experts in MXFP4), f16 context memory, no guessing, temperature
1, top-k 20, top-p .95, min-p .05. Through the API with nothing drawn, so the chat page will read lower. Every run listed, in
the order run. **Not run on an RTX 5080 yet**, nor in the chat page.

## All of the 5090 (64K context; experts in VRAM and RAM)

| | tok/s (tokens) |
|---|---|
| Old engine, 6,479 experts in VRAM | python 81, essay 87 (300) |
| New engine, final layout | python 103, essay 97, human 103, castle 101, nico 105 (900): 102 on average |

Not a like-for-like pair: the old runs were first of the day, with fewer experts learned and no spare VRAM lent (a size
check left NemoChonk out of that until today, on both engines).

## The 5080 PC imitated: the 5090 limited to 15,300 MB, 29 GB of RAM locked away (23 GB free), the file on a 2 GB/s NVMe

Four 400-token replies: python, essay, human, castle. "Learned" runs start from the same learned experts.

| | tok/s | Average | Load |
|---|---|---|---|
| Old engine, 32K, learned | 42.2 39.2 50.4 45.9 | 44.4 | 97 s |
| New, RAM pool, 32K, learned | 58.6 42.7 45.1 48.9 | 48.8 | 58 s |
| New, the packaged preview 2, 64K, after two replies (order: python, human, essay, castle) | 44.7 53.5 44.0 43.6 | 46.5 | 132 s |
| New, 32K, a PC new to the model (before the last two fixes) | 38.7 38.9 45.4 50.8 | 43.5 | 137 s, loads twice the first time |
| Packaged preview 2 with MTP guessing (2), new to the model, 300 tokens: python, human | 32.6 44.1 | | 140 s |

A word waits 6 to 12 ms for about 3 to 6 experts from the drive; that part goes with the PC's SSD, and the 5080 PC's isn't known.
Prompts, read in windows of 16 tokens: 27 to 88 tok/s on 26 to 67 tokens. Long prompts weren't timed.

## Accuracy: 4,654 tokens (a document, HTML, Python, C++), one at a time, against the old engine

| | Perplexity | First 2,048 | After (sparse attention) | Same first word as old |
|---|---|---|---|---|
| Old | 3.080 | 3.386 | 2.859 | |
| New, VRAM and RAM | 3.080 | 3.387 | 2.858 | 98.4% |
| New, VRAM, RAM and SSD (pool) | 3.079 | 3.380 | 2.861 | 98.3 to 98.6% |

## What was tried for the RAM and didn't hold up

| Idea | Result |
|---|---|
| Every layer's RAM experts through Windows' file cache | 15 to 51 tok/s, 0.8 GB of RAM left |
| The busiest experts locked in RAM (ssd_keep), VRAM fixed | 38 to 43 |
| The same, VRAM following the reply without writing back | 30 to 42: experts leaving VRAM weren't in RAM, 76 to 81% of picks found in RAM, not 89 to 94 |
| Keeping by a decayed count and learned use (on paper) | 6.1 to 10.7 drive reads a word; last-used 6.3; knowing the future 2.7; 1,000 more places in RAM 4.0 |
| Reading an expert in 256 KB pieces | 3.7 ms; 1 MB pieces 2.2; a part at once 1.9 (the file is also mapped, and Windows checks each read against that) |

Time of a plain step on the full 5090, before two launches were fused: 10.0 to 10.7 ms: experts 2.5 to 3.2 (much of it
waiting for RAM's), GDP in-products 1.7, router and latent input 1.1, stream reads 1.7, shared expert 0.9, head 0.5.
