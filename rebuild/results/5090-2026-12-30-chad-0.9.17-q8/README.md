# 0.9.17 on Chad's RTX 5090 with 8-bit context memory, Dec 30, 2026

Chad's own chat, one run, from his screenshot. Qwen4, 256K, KV q8_0. A 50,880-token prompt at 10,711 tok/s, a 48,245-token reply at 449.7 tok/s.
Both are under his 16-bit runs (prompts 18,262 and 18,572 with 0.9.16; replies in `STATUS.md`). Why is not known: 8-bit wasn't compared with 16-bit on the same prompt, and the reply is very long.
About 6 GB of VRAM was free: normal, every expert (10,240) was on the card.

## A second run, short chat, Dec 31

Chad's own chat, 0.9.17, his copied line. Qwen4 NVFP4, 256K, KV q8_0, all in VRAM (21.0 GB; RAM 21.5 GB), DFlash 2 (2 guesses, up to 7) with prompt lookup 6.
A 66-token prompt, a 6,934-token reply at 688.1 tok/s, 5.1 tokens a check. Prompt speed not timed.
In the range of his 16-bit chats (607.2 to 689.5), so 8-bit isn't slow in a short chat. Whether the first run was slow because of its length (about 99,000 tokens by the end)
or its text isn't known: 8-bit and 16-bit haven't been compared on the same long prompt on this card.
