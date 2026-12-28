## tierlm 0.9.15: faster prompts and replies (DRAFT, not published)

For NVIDIA GeForce RTX 20, 30, 40 and 50 cards. Measured on an RTX 5090 with 128K of 16-bit context memory unless said.

**Long prompts are read faster**
- Qwen4 NVFP4: a 65,300-token prompt about 2.4 times as fast as 0.9.14 (256K).
- Qwen3.8-27B Q6_K and Q3_K_S about 3 times, Qwen2.5-Coder 14B and Gemma 3 12B 2.3 to 2.9 times, Qwen3.6-35B about 30%.

**Replies**
- 6 to 12% faster with Qwen3.6, Qwen3.8, Qwen2.5-Coder, gpt-oss-20b and Moonlight.
- 8 GB cards, Qwen4 UD-IQ3_XXS: code 211 tok/s against 126, essays 136 against 98 (an RTX 5090 held to 8 GB; a real 8 GB card is slower).
- Qwen4 all in VRAM: the same speed as before.
- The chat page draws less while a reply is written.

**Fixed**
- Qwen3.8-Flash-Next UD-IQ3_XXS loaded and never replied.
- A model bigger than VRAM could fail to load when Windows was short of memory it could promise (seen with Nemotron 3.5 Super).
- A drive that stalls for a few seconds no longer ends a reply.

**To update:** download `tierlm-0.9.15-windows.zip`, extract it into a new folder and double-click `start-tierlm.bat`. To keep your models, settings and chats, copy `models`, `chats`, `tierlm-usage` and `tierlm-settings.json` from the old folder.

> **AMD, Intel, GTX and older NVIDIA cards, several cards at once, or no graphics card:** please stay on [0.9.12](https://github.com/EHTi-Chad/tierlm/releases/tag/v0.9.12).
