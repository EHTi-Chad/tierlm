# RTX 5080 PC, Dec 24: model files read, and prompts read, without ggml

RTX 5080 (16 GB), Ryzen 7 9800X3D, 31 GB RAM. Claude's measurements through the API, not confirmed by Chad. 128K, f16, temperature 0, no guessing, one start each.

## Our file reader against ggml's
17 GGUF files on this PC, every setting and tensor compared (about 4.6 million items): identical. Big files 32 to 59 ms, ggml 35 to 64 ms. Cut, damaged, junk and empty files: refused with a reason, no crash.

## Prompts (`rebuild/referee/prompts.py`): "ours" is the default now, "ggml" is `TIERLM_OWN_PROMPTS=0`
Each prompt is new and hides codes in numbered lines; the model is asked for two of them. **Every answer was right, in every run below.** Tokens a second, the first read of each length left out.

| Model, where its experts are | About 180 to 190 tokens | 350 | 1,130 | 2,270 | 9,330 |
|---|---|---|---|---|---|
| Qwen4 UD-Q4_K_M, VRAM and RAM: ours | 1191 1216 | 1880 1920 | 3174 3219 | 2811 2792 | 891 887 |
| ggml | 186 242 | 377 364 | 397 409 | 385 383 | 392 391 |
| Qwen3.6-35B-A3B Q6_K, VRAM and RAM: ours (`TIERLM_Q4X_SHORT=32`, the default since) | 350 437 | 781 838 | 1520 1606 | 1924 1759 | 2112 2280 |
| ggml | 172 182 | 282 306 | 282 292 | 278 276 | 291 288 |
| Qwen3.8-9B-Distill Q8_0, all on the card: ours (the same) | 2102 2105 | 3334 3284 | 5658 5674 | 5750 5775 | not run (6174 6173 at 256) |
| ggml | 1087 1084 | 4644 4833 | 7251 7093 | 4820 4886 | 7984 7986 |

- **Still slower than ggml:** the 9B at 350, 1,130 and 9,330 tokens. Of 2,048 tokens' 305 ms (stage by stage, `TIERLM_Q4X_PREFILL_PROF=2`), the feed-forward products take 182.
- With leftovers of 17 to 256 tokens read 16 at a time (`TIERLM_Q4X_SHORT=256`): the 9B 1,080 tok/s at 178 tokens and 4,212 at 2,266; Qwen3.6 269 and 1,504.
- Earlier runs with a 24-token reply limit cut some answers off; they were repeated with 150.
- One load of Qwen4 failed (error 500, its reason not printed by the test then); the same load worked right after, and in every start since. Not explained.
