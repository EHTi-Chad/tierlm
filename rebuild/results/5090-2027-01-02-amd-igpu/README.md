# Every model on G:\Models on the 5090 PC's built-in Radeon, with the AMD build (Jan 2, 2027)

Claude's work, not confirmed by Chad. Ryzen 9 9950X3D's graphics (gfx1036, ROCm 10, hipInfo: 36 GB of the PC's 61 GB of RAM); no matrix units, so the plain products ran. Commit `249fd567` built for that one name
(`C:\dev\referee\amd-igpu-build.bat`), the last eight models with the change to `src/core/placement.cpp` below. `ab.py --temp 0 --prompts sum,long --n 250`, one start each, 8 threads, experts moving, thinking off.
128K, f16 for all but one. **It shows whether our AMD code is right. It says nothing about an RX 9070's speed.** Replies, settings and timings: `raw/all.txt`.

**25 of 27 wrote right text:** the sum right and a summary true to the README (read whole; five were cut at 250 tokens, NemoChonk's while still thinking). One short and one 3,000-token prompt each: not a family's whole test.

| Model | Where it ran from | Replies, tok/s (short, long prompt) | Reading the long prompt, tok/s |
|---|---|---|---|
| Gemma 4 E4B Q4_K_M | all on the Radeon | 1.8, 1.6 | 9 (16 tokens at a time) |
| Gemma 3 12B Q4_K_M | all on it | 1.2, 1.0 | 12 |
| SenseNova-Loop 9B Q8_0; BF16 (read as Q8_0) | all on it, MTP block too | 1.2, 1.2; 1.3, 1.3 | 12; 13 |
| gpt-oss 20B, two files | all on it | 4.7, 3.2; 4.7, 3.1 (the same text) | 10; 9 (16 at a time) |
| Qwen2.5-Coder 14B Q6_K, **64K** (128K f16 refused: 25.8 GB of context memory) | 3.9 GB in RAM | 1.4, 1.0 | 9 |
| Qwen3.8 27B Q3_K_S; Q6_K; UD-Q8_K_L | all on it; 7.2 GB; 12.7 GB in RAM | 0.8, 0.7; 1.0, 0.9; 0.9, 0.9 | 5; 5; 6 |
| Gemma 4 26B-A4B UD-Q4_K_M | all on it | 3.8, 2.6 | 7 (16 at a time) |
| Qwen3.6 35B-A3B Q4_K_M | 6.7 GB in RAM | 2.7, 2.5 | 34 |
| Nemotron 3.5 Bolt 74B | 2.1 GB in RAM | 1.5, 1.4 | 15 |
| Inkling 2 Mini UD-Q8_K_XL | 10.7 GB in RAM | 1.3, 1.3 | 24 |
| Qwen4 UD-IQ3_XXS; GSQ-RCO IQ3_S | all on it, DFlash | 3.4, 3.7; 3.4, 3.4 | 36; 30 |
| Qwen4 UD-Q4_K_XL | 19.7 GB in RAM | 2.7, 3.1 | 36 |
| Qwen4 NVFP4 (ours for RTX 50 only, `CLAUDE.md`; it loaded and ran here) | 7.1 GB in RAM, n-gram table on the SSD | 2.2, 3.2 | 28 |
| Qwen4 UD-Q8_K_XL | 35.4 GB in RAM, n-gram table on the SSD | 3.6, 4.7 | 27 |
| NemoChonk 95B UD-Q8_K_XL | VRAM, RAM, SSD | 3.7, 2.6 | 18 |
| gpt-oss 120B | VRAM, RAM, SSD | 2.5, 1.7 | 7 |
| Nemotron 3.5 Super 120B Q4_K_M | VRAM, RAM, SSD | 2.0, 1.8 | 4 |
| Flash-Next UD-IQ3_XXS; Q4_K_M | VRAM, RAM, SSD | 1.9, 1.6; 2.1, 1.7 | 11; 11 |
| DeepSeek V4 Flash UD-IQ3_XXS | VRAM, RAM, SSD | 1.3, 1.1 | 3 |

- **Four speeds in the table are too low: `ab.py` had the models guess for themselves "with the experts in VRAM", which the page leaves off.** An essay, 120 tokens, 128K f16, greedy, guessing on, then off (two starts):
  gpt-oss 120B 2.4, then 3.5 and 3.4 tok/s; DeepSeek V4 1.2, then 1.6 and 1.6; Qwen3.6 3.0, then 3.8 and 3.9; Inkling 2 1.4, then 2.4 and 2.6 (`raw/guessing.txt`). For gpt-oss and V4 (every card) and Qwen3.6 (AMD)
  the guess runs RAM's experts too, so it costs a whole word; Inkling 2's is cut down and still loses.
- **Moonlight 16B Q4_K_M** (4.8, 3.9): the sum right, its summary wrong in its facts. The same questions on the RTX 5090 (`raw/moonlight-5090-*`): the same kind of wrong summary, the short reply the same for
  266 characters. The model is weak, not our AMD code.
- **Qwen2.5-VL 7B:** refused, `qwen2vl` is not supported on any card (as on Dec 27).
- Qwen4's biggest file was its fastest: the processor did most of its expert work, and it is far stronger than this Radeon.

## Found and changed: built-in graphics and the SSD
The Radeon borrows its memory from the PC's RAM, but what goes to the SSD was decided against the PC's whole RAM. NemoChonk kept 40.8 GB for RAM with room for 23.7, and Windows paged it. Now the RAM free after the
Radeon's share decides (`free_decides` in `src/core/placement.cpp`, built-in graphics only; a PC with a card of its own places as before). After it NemoChonk never had less than 3.1 GB free.
It went through Qwen4's second load too (NVFP4's table then went to the SSD; that run had the change's first version).
NVFP4's first try was stopped by this test's own RAM watch (free RAM 0 for some seconds while the file's pages filled it: Windows takes them back), not by tierlm.

## Not tested
Any Radeon card of its own; the matrix units; long chats and replies; sampling; pictures; more than one connection; the chat page; 8-bit context memory.
