# IQ3 files' prompts read at once, and the prompt reader's memory lent to experts, on the RTX 5080, Dec 27, 2026

Claude's measurements, not confirmed by Chad. RTX 5080, Ryzen 7 9800X3D, 31 GB RAM. Every run in `runs.jsonl` (`speed`: before the lending; `lent`: with it; `hard`: the other cases).
**Made-believe 8 GB card:** VRAM limit 7,150 MB, 32 GB of RAM, 25 GB free. Qwen4 UD-IQ3_XXS, 128K, DFlash 3 guesses, prompt lookup 4, sampling on, VRAM experts following. The 5080's own speed, not an RTX 3070's.

**Why:** our prompt reader refused IQ1 to IQ3 and Q2_0 experts, so these files' prompts were read 16 tokens at a time (Chad's 3070 laptop: 40 to 60 tok/s).

**f16, two starts each (tok/s by prompt length, then a 700-token code and essay reply):**

| | 381 | 1,349 | 2,893 | 11,319 | Code | Essay |
|---|---|---|---|---|---|---|
| Before, 16 at a time | 146 145 | 174 173 | 181 182 | 177 177 | 125.8 122.3 | 83.1 84.1 |
| 512 at once, lent | 839 829 | 1130 1136 | 1269 1265 | 1317 1313 | 123.2 107.0 | 77.8 84.8 |
| 1,024, lent | 834 831 | 1351 1337 | 1673 1670 | 1734 1735 | 122.5 115.6 | 85.0 86.5 |
| **2,048, lent (now the default)** | 817 821 | 1638 1635 | 1895 1879 | 2111 2098 | 120.2 122.4 | 79.1 88.1 |

**q4_0, two starts each:** before 164 162 / 214 210 / 259 258 / 252 252, code 128.2 129.5, essay 98.6 101.2 (two earlier starts: 110.1 132.1, 77.6 101.1). 2,048 lent: 831 818 / 1553 1515 / 1846 1832 / 2082 2080, code 130.4 136.4, essay 91.8 90.2.

**The code as it was handed over couldn't be switched on:** the reader kept its memory for good. At f16 the load was refused with 512, 1,024 or 2,048 at once ("DeltaNet memories not on the card"); with 256 no expert stayed on the card, code 81.8 82.5.

**The lending (`TIERLM_PROMPT_LEND=0`: off; `prompt_lend_` in `src/model/engine.inc`, `src/model_lend.cpp`):** the reader's memory is an address range with memory behind it only while a prompt is read. Between prompts lent
experts have it. One NVIDIA card, one conversation, VRAM experts following the conversation; Qwen4's, Qwen3.x MoE's and DeepSeek V2/V3's readers. The load keeps room for it where that fits, less where it doesn't.
Without lending (experts not following) a card up to 9 GB reads 512 at once, up to 13 GB 1,024 (`TIERLM_Q4X_PREFILL_FIT=0`: always 2,048), and where even that doesn't fit, 16 at a time instead of a refused load.

**Right** (distance from the same text word by word, card held to 7,150 MB): 50 lengths, 70 to 2,600 tokens: 16 at a time 0.0139, 2,048 lent 0.0080, 1,024 lent 0.0097, the best next word the same at all 50. `iq3-check.sh`, 16 lengths, before the lending: 0.0166; 2,048 to 256: 0.0169 0.0147 0.0143 0.0135.

**Other cases, one start each:** a chat to 115,054 tokens at f16 (`fill-chat.py`): 65,058 tokens at 1,997 tok/s, the next 49,573 at 228, all three hidden codes right. **From about 70,000 tokens on the 8 GB card has no room for the reader: 16 at a time.** Experts not following: f16 155 to 161 (16 at a time),
code 80.9; q4_0 949 to 1,316, code 87.7. RTX 30 code on the 5080 (sm_86): 835 to 1,987, code 124.2, right. GLM-4.7-Flash Q4_K_M held to 12 GB, q8_0, lent / kept: 1010 1838 1793 901 / 1021 1435 1689 844, code 73.0 / 68.4, essay 74.7 / 70.4; its first answer (343 tokens) is wrong with any reader, 16 at a time too.
**The whole 5080, Qwen4 UD-Q4_K_M, f16, lent / kept, two starts in turns:** prompts 839 847 / 867 848, 1581 1602 / 1631 1628, 2136 2144 / 2156 2159, 2386 2391 / 2398 2397; code 170.6 166.1 / 146.7 165.3; essay 119.6 130.1 / 114.1 117.2.

**On the way:** the first lent version found no room at an 8K context, where there is little context memory to borrow from (seen only in the log: "didn't get 1252 MB"); one accuracy run was the old program again (the build couldn't replace a running file); both repeated.

Not run: a real 8 GB card, Flash-Next, other IQ files, the chat page, AMD (not compiled: no ROCm on this PC), a RAM pool with it.
