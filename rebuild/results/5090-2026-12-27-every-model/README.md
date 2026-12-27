# Every model on `G:\Models`, Dec 26 to 27, 2026 (5090 PC)

Claude's measurements, not confirmed by Chad. RTX 5090, Ryzen 9 9950X3D, 64 GB RAM. This PC's own full build of `f6e828a6`; Inkling 2's last two rows: a quick build with the fix of `85545390`.
`rebuild/referee/every-model.py`: through the real server, 128K context (Moonlight's last row: its own 8K), f16, thinking off, guessing with what the model brings, V4's prompt reader on (`TIERLM_D4_PREFILL=1`).
Four questions with known answers; two replies of 800 tokens, sampling on; a code hidden in a text of about 9,500 and one of about 35,000 tokens; a third reply. **One start each: samples, not results.**
"VRAM experts following" is on for v4, super, nemochonk, both flash files, oss120, q8-xl.

| Model | Where | Answers | Code, tok/s | Essay | Code after the long texts | Prompt: tokens, tok/s, the code | The longer one |
|---|---|---|---|---|---|---|---|
| sn-q8 | all on the GPU | 4 of 4 | 143.5 | 98.4 | 138.8 | 9866: 5367, found | 35615: 4923, found |
| sn-q8:speculative=false | all on the GPU | 4 of 4 | 77.0 | 76.9 | 76.9 | 9866: 5752, found | 35615: 5243, found |
| sn-bf16 | all on the GPU | 4 of 4 | 151.8 | 107.5 | 150.0 | 9866: 5349, found | 35615: 4907, found |
| oss20 | all on the GPU | 4 of 4 | 277.2 | 276.6 | 276.6 | 9574: 1384, found | 33622: 790, found |
| oss20-b | all on the GPU | 4 of 4 | 276.7 | 276.6 | 277.2 | 9574: 1384, found | 33622: 789, found |
| gemma4-e4b | all on the GPU | 4 of 4 | 232.8 | 232.7 | 233.2 | 10060: 1352, found | 36485: 833, found |
| gemma4-26 | all on the GPU | 4 of 4 | 219.0 | 216.7 | 219.0 | 10064: 1140, found | 36489: 775, found |
| gemma3-12 | all on the GPU | 4 of 4 | 143.9 | 142.8 | 143.8 | 10060: 3311, found | 36485: 3189, found |
| bolt | all on the GPU | 4 of 4 | 151.8 | 151.6 | 151.9 | 9878: 3970, found | 35778: 3883, found |
| moonlight | all on the GPU | 3 of 4 | 309.3 | 309.0 | 309.1 | 9397: 8893, NOT found | 33319: 5653, NOT found |
| coder14 | all on the GPU | 4 of 4 | 101.9 | 102.3 | 101.1 | 9728: 1807, found | 35258: 1743, found |
| qwen25vl | refused: error:the qwen2vl architecture is not supported yet | | | | | | |
| qwen36 | all on the GPU | 4 of 4 | 279.2 | 278.6 | 278.8 | 9866: 8425, found | 35615: 7607, found |
| inkling2 | refused: error:tierlm's engine can't run this model with these settings yet: the earlier layout of Inkling 2's files | | | | | | |
| q38-q3 | all on the GPU | 4 of 4 | 132.8 | 92.4 | 132.8 | 9866: 941, found | 35615: 919, found |
| q38-q6 | all on the GPU | 4 of 4 | 169.2 | 114.6 | 180.6 | 9866: 976, found | 35615: 953, found |
| q38-q8 | 1.4 GB in RAM | 4 of 4 | 141.9 | 94.0 | 130.7 | 9866: 2392, found | 35615: 2258, found |
| nvfp4 | all on the GPU | 4 of 4 | 431.9 | 247.5 | 402.9 | 9877: 6350, found | 35626: 6199, found |
| q4-iq3 | all on the GPU | 4 of 4 | 348.8 | 244.6 | 408.1 | 9877: 1009, found | 35626: 1007, found |
| q4-xl | all on the GPU | 4 of 4 | 377.3 | 244.4 | 395.8 | 9877: 5149, found | 35626: 5067, found |
| q4-gsq | all on the GPU | 4 of 4 | 407.4 | 275.8 | 491.1 | 9877: 1059, found | 35626: 1056, found |
| q8-xl | 33.0 GB in RAM | 4 of 4 | 231.5 | 182.9 | 257.7 | 9877: 4579, found | 35626: 4588, found |
| nemochonk | 28.6 GB in RAM | 4 of 4 | 100.8 | 97.5 | 120.2 | 9513: 2258, found | 33628: 2183, found |
| oss120 | 38.5 GB in RAM | 4 of 4 | 73.2 | 84.2 | 73.5 | 9574: 216, found | 33622: 261, found |
| super | 42.1 GB in RAM | 4 of 4 | 50.1 | 50.3 | 50.9 | 9878: 1564, found | 35778: 1665, found |
| flash-q4 | 48.6 GB in RAM, and the SSD | 4 of 4 | 46.6 | 41.2 | 52.5 | 9866: 117, found | 35615: 152, found |
| flash-iq3 | 32.3 GB in RAM, and the SSD | 4 of 4 | 81.0 | 64.5 | 91.1 | 9866: 170, found | 35615: 179, found |
| v4 | 48.1 GB in RAM, and the SSD | 4 of 4 | 13.4 | 15.7 | 14.8 | 9631: 79, found | 34015: 89, found |
| moonlight:ctx=8192 | all on the GPU | 3 of 4 | 308.9 | 309.0 | 308.6 | - | - |
| inkling2 | all on the GPU | 4 of 4 | 111.1 | 111.1 | 110.9 | 10440: 3606, found | 36732: 2427, found |
| inkling2:live_experts=true | all on the GPU | 4 of 4 | 110.9 | 110.9 | 110.7 | 10440: 3605, found | 36732: 2426, found |

- **Inkling 2:** the file here (Nov 22) is an earlier layout than the 5080 PC's: `inkling2` with `num_loops`, the loop's message queries in two tensors of the whole model. The engine refused it (first row). Fixed in `85545390`.
  Against the exact answer, 300 tokens: word by word 0.00425 (worst 0.1115), 12 whole prompts 0.00050, with the card held to 12,000 MB and experts in RAM (3,300 answers by the processor) 0.00416.
- **Moonlight:** its wrong sum and unfound codes are the model's or its file's, not the engine's: 0.00687 from the exact answer word by word, 0.00227 over 12 prompts (300 tokens, 8K). Its limit is 8,192 tokens, so both long texts were past it.
  The file says YaRN x 40 and `gpt-2` word splitting; whether that is right for Moonlight wasn't checked.
- **Qwen2.5-VL 7B:** refused, not on the list (`rebuild/MODELS.md`).
- Prompts read 16 at a time, and slow: gpt-oss, Gemma 4, Qwen4 and Flash-Next in IQ3, Flash-Next Q4_K_M (many experts on the drive).

## Against the saved exact answers, the same build (`acc.sh`)
| Model | Now | Before |
|---|---|---|
| Nemotron Bolt, word by word / prompts | 0.0037 / 0.0026 | 0.0037 / 0.0011 to 0.0048 |
| Nemotron Super, VRAM and RAM | 0.0035 / 0.0048 | 0.0038 / 0.0011 to 0.0048 |
| DeepSeek V4 Flash, VRAM, RAM and SSD | 0.0087 | 0.0082 |
| Gemma 4 26B, 1,400 tokens / from token 45 | 0.0208 / 0.0045 | 0.0192 / 0.0057 |
| Gemma 4 E4B, the same | 0.0008 / 0.0007 | 0.0009 / 0.0008 |

(Gemma: `long.ids` goes with `long.npy`; its first run here used another pair, and that 0.38 meant nothing.) Not compared here: gpt-oss, Qwen4, Flash-Next, NemoChonk, Qwen3.6, Qwen3.8, Gemma 3, Qwen2.5.

## SenseNova-Loop: a slower kernel by default
A word without guesses, Q8_0, 8K, greedy: 12.95 ms (12.98, 12.95), with the tensor-core products off (`TIERLM_Q4X_TC=0`) 11.84. The feed-forward parts are 6.6 of 13.9 ms, the two streams' mixers 2.2 (timer on).
In the server with 3 guesses, in turns off / on / off / on: code 157.8 135.7 139.0 153.1, essay 109.8 104.0 100.4 99.8, code after 154.2 147.4 149.4 142.4: no clear winner. Qwen3.8-27B Q6_K without guesses: 60.1 both ways. The default wasn't changed.
