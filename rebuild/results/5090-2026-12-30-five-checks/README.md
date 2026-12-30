# RTX 5090, Dec 30: five checks of the 0.9.17 zip, beside 0.9.16

Claude's runs, through the API. "New" is the zip's own program (built from `4e67a338`), "old" the published 0.9.16 (Chad's copy, its two files copied out). Driver 621.47, Ryzen 9 9950X3D, 64 GB RAM. Greedy, f16 and 128K unless said. Chad chose these five in place of `PROCESS.md`'s full list.

| Check | Result |
|---|---|
| **Qwen4 NVFP4**, 256K, all in VRAM, experts held, 2 starts a side in turns | the same text in all 16 replies. Python 676.4 against 600.6 tok/s, C++ 583.3 / 494.2, essay 291.2 / 246.0, a 2,000-token prompt's summary 347.2 / 299.6: **12 to 18% faster** |
| **8-bit, then 16-bit**, UD-IQ3_XXS held to 6,990 MB, one folder | "Find the fastest settings" at q8_0, then at f16, then prompts at f16: all load and finish; hidden codes in prompts of 381 to 11,261 tokens: 4 of 4; code 146.2, essay 100.8 tok/s |
| **Qwen3.6-35B-A3B Q4_K_M**, no guessing, 2 starts a side | the same text in all 12 replies; 309.6 / 309.3 tok/s |
| **NemoChonk UD-Q8_K_XL** (58 GB, VRAM and RAM), equal starts, 2 a side | code 100.9 / 100.6, essay 102.2 / 103.3, summary 100.6 / 100.9: the same speed. Answers right (17 + 25) |
| **Flash-Next Q4_K_M** (111 GB; 35 GB read from the SSD, 13,796 of 18,722 experts outside VRAM in RAM), equal starts, 2 a side | code 53.0 / 51.2, a sum 18.1 / 18.3; the summary swings with what the drive has to read (19.9, 59.1 / 17.8, 24.4). Answers right |

**A comparison that misled first:** with one start each and nothing learned, NemoChonk and Flash-Next read 5 to 21% slower in the new version: it ran first, and the old one used what it had learned (`raw/five.txt`). From the same learned experts (`ab.py --seed`) the gap is gone (`raw/again.txt`).
NemoChonk's and Flash-Next's greedy texts part after some 200 characters, as they do between any two starts whose VRAM experts move.

Not run from this zip: the other families, long chats, an RTX 5080 (the new defaults have never run on one), RTX 20 to 40, the laptop.
