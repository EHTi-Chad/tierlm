# Older cards' code on the 5080, and why preview 8 stops on some PCs (Dec 26, 2026)

Claude's measurements, not confirmed by Chad. RTX 5080, Ryzen 7 9800X3D. No older card was used: this shows whether the answers are right, not those cards' speed.

## Preview 8 stops at once without AVX-512

A tester with an RTX 4060 Ti and a Ryzen 7 5800XT (AVX2, no AVX-512) got only "Press any key to continue": no message, no server lines. Preview 7 ran on that PC.
In preview 8's `tierlm-cpu.dll`, functions that run while the DLL loads hold AVX-512 instructions: two `static const __m512i` of `engine/cpu/skern.inc`, and `Tabs` of `kern.inc`, worked out once a processor level in
that level's own instructions. Read from the file's start-up table and its machine code. **Not reproduced: no such processor here, and not yet confirmed by the tester. Preview 9 has the fix.** (exit code -1073741795 would).

Fixed: plain arrays, and one table worked out in `cpu.cpp`. `rebuild/referee/cpu_start_check.py`: preview 8 has 8 start-up functions with AVX, the new build none. Both packaging scripts run it and stop if it fails; the start file
shows the exit code when tierlm stops by itself. The processor's own tests (`parity`, `worker_test`) pass at every level after it.

## The older cards' code

`old-card-test.bat` 75, 86, 89, with `TIERLM_Q4X_TEST_CC` 7, 8, 8; 4,096 context, f16. Distance: mean KL.

**Against the exact answer**

| | RTX 20 | RTX 30 | RTX 40 | RTX 50 |
|---|---|---|---|---|
| DeepSeek V4, made-up file C, word by word / prompts | 0.0098 / 0.0144 | 0.0094 / 0.0177 | 0.0094 / 0.0177 | 0.0102 / 0.0182 |
| The same, 2.1 GB RAM pool and SSD | 0.0101 / 0.0167 | 0.0099 / 0.0177 | 0.0102 / 0.0172 | 0.0100 / 0.0161 |
| File B | 0.0079 / 0.0034 | 0.0071 / 0.0022 | 0.0071 / 0.0022 | 0.0069 / 0.0032 |
| GLM-4.7-Flash Q4_K_M, word by word (80) | 0.0027 | 0.0027 | - | 0.0027 |
| Gemma 3 4B Q8_0, 20 prompts to 1,400 tokens | 0.0008 | 0.0006 | 0.0006 | 0.0014 |

**Against the RTX 50 code**, 300 tokens word by word and 5 prompts, RTX 20 and 30 code: 0.000 to 0.003 for OLMoE (word by word only), Llama 3.2 1B, Qwen2.5 3B, Qwen3 4B and Qwen3.8-9B. Held to 7.6 GB with the processor at AVX2:
Qwen3-30B-A3B up to 0.006, Qwen4 UD-Q4_K_M up to 0.027 (its experts move, so what the processor works out differs from run to run). Qwen3.6-35B-A3B Q6_K up to 0.001.

Qwen4 UD-Q4_K_M in five short chats, RTX 40 code and AVX2, whole card: right. The release build at AVX2: right.
A first run without `TIERLM_Q4X_TEST_CC` gave two wrong answers of five: the engine picked RTX 50 kernels a program for the RTX 40 doesn't have. No real PC does that.

On the RTX 40 code only V4, Gemma 3 4B and Qwen4 were run (its answers for V4 and Gemma equal the RTX 30 ones to the digits shown, all on the card).

Not run on the older code: NemoChonk, Qwen3-Coder-Next, Gemma 3 1B and 27B, gpt-oss, Gemma 4, Flash-Next, several connections, pictures, guessing, chats past 1,400 tokens.
