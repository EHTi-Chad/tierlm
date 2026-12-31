# 0.9.17 on Chad's RTX 5090 with 8-bit context memory, Dec 30, 2026

Chad's own chat, one run, from his screenshot. Qwen4, 256K, KV q8_0. A 50,880-token prompt at 10,711 tok/s, a 48,245-token reply at 449.7 tok/s.
Both are under his 16-bit runs (prompts 18,262 and 18,572 with 0.9.16; replies in `STATUS.md`). Why is not known: 8-bit wasn't compared with 16-bit on the same prompt, and the reply is very long.
About 6 GB of VRAM was free: normal, every expert (10,240) was on the card.
