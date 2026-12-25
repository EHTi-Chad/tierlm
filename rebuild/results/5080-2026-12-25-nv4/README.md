# Native 4-bit math (NVFP4) for prompts, RTX 5080, Dec 25, evening

`TIERLM_Q4X_PREFILL_NV4` (off; 1: gate, up and down; g: gate and up; d: down), `TIERLM_Q4X_NV4_TRIES` (8 scales tried for each 16 inputs). NVFP4 files only, RTX 50 only, prompts only.
The weights are the file's own; the inputs are rounded to 4 bits too, which costs accuracy. **It stays off.** By Claude.

**The kernel alone** (`kernel.txt`): all 12 checks against exact sums right. 1.64 to 3.15 times as fast as the f16 kernel; making its inputs takes 0.033 to 0.392 ms on top, more than it saves in several cases.

**Accuracy**, Qwen4 NVFP4, context 8,192, f16, experts partly in RAM, no guessing, 80 prompt lengths from 60 to 5,985 against word by word (its text loss: 3.151):

| | Text loss | Mean KL | Median | Worst | Same top word |
|---|---|---|---|---|---|
| now | 3.084 (-0.067 +- 0.039) | 0.0220 | 0.0113 | 0.144 | 96% |
| all three, 8 tries | 3.104 (-0.047 +- 0.035) | 0.0409 | 0.0268 | 0.195 | 94% |
| gate and up | 3.070 (-0.081 +- 0.068) | 0.0379 | 0.0240 | 0.587 | 91% |
| down | 3.014 (-0.138 +- 0.075) | 0.0498 | 0.0195 | 1.392 | 86% |

**Speed, tok/s, five reads, one start each, downloads and compiles beside them:**

| Tokens | now | all three |
|---|---|---|
| 512 | 2698 2698 2774 3079 3075 | 2717 2717 2767 2771 2753 |
| 1,024 | 3768 3855 3816 3775 3856 | 3885 3951 3886 3894 3960 |
| 2,048 | 4879 4879 4878 5531 5343 | 5135 5149 5144 5142 5146 |
| 4,096 | 3985 4206 3992 3655 4245 | 4052 4333 4370 4313 4287 |

**Stage times, 2,048 tokens, waiting for the card after each stage** (`prof-*.err`; a compile ran beside "now"): the experts' stage 161 161 161 163 ms now, 141 143 143 143 native; the whole 427 428 428 422 against
414 398 394 394. That stage includes copying about 6.15 GB of experts from RAM, the same in both.

Not done: one try instead of 8, a repeat on a quiet PC, the 5090 with every expert in VRAM (where it could gain more), replies.
