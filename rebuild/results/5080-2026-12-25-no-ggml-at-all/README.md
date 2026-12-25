# The first runs of tierlm with ggml removed (RTX 5080, 31 GB RAM, Dec 25, 5:31 to 5:47 PM)

Code of `08dcef0`. Each program ran in a folder holding only our files. One start each, by Claude, 16-bit context memory.

| Model | Setup | Result |
|---|---|---|
| Qwen4 UD-Q4_K_M | 128K, experts following, no DFlash, greedy | two answers right; 150 tokens at 86.0 tok/s; load 186 s (a first load runs twice, as before) |
| Qwen4 NVFP4, from the preview 8 zip | DFlash, through the page's load request, context as the script sets it | code 192.5 tok/s (700 tokens, 3.9 words a check), essay 115.6, a 5,922-token prompt read in 1.8 s and its hidden code found; load 120 s |
| Qwen3.5-9B Q8_0 with a picture, from the zip | | eight colours, all right |
| Qwen3.8-9B Q8_0, from the zip | 32K, 2 connections set, one reply at a time | two answers right, 93.7 tok/s |
| NemoChonk UD-Q8_K_XL, from the zip | 128K, experts following, no MTP block, VRAM, RAM pool (7,069 of the 11,814 experts outside VRAM) and SSD, no learned experts | two answers right; 12.8 then 20.5 tok/s (111 and 496 tokens, thinking included); load 400 s (twice, as a first load) |
| nomic-embed-text | `tierlm-embed`, on the processor | numbers come out; not compared |

Not run: Qwen3.6, gpt-oss, Gemma 4, Flash-Next, two replies at the same time, MTP guesses, the page in a browser, a 5090, AMD.
