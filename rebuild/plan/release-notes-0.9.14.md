## tierlm 0.9.14: fixes wrong text when RAM is short

**If you downloaded 0.9.13, please update.** For NVIDIA GeForce RTX 20, 30, 40 and 50 cards.

**What was wrong:** 0.9.13 could write broken text, such as code with missing words and symbols, and showed no error. It needed all three of these:

- a mixture-of-experts model that doesn't fit in VRAM,
- too little free RAM to hold the rest of it, so tierlm keeps a RAM pool and uses the SSD (the log says `RAM pool:`),
- "Let the VRAM experts follow the conversation" on, which "Find the fastest settings" can turn on.

Part of the model was lost track of when tierlm took back memory it had lent, and counted as zeros from then on. Models that fit in VRAM weren't affected, and neither is 0.9.12. Previews 6, 7 and 9 of 0.9.13 have the same fault.

**What changed:** that fault is fixed. If a part of a model ever loses its place again, tierlm now stops with an error instead of writing wrong text. Nothing else is different from 0.9.13.

**To update:** download `tierlm-0.9.14-windows.zip` below, extract it into a new folder and double-click `start-tierlm.bat`. To keep your models, settings and chats, copy `models`, `chats`, `tierlm-usage` and `tierlm-settings.json` from the old folder.

**Known limit, as in 0.9.13:** when Qwen4's look-up table is read from the SSD, a reply stops with an error if the drive doesn't answer for about a second, for example during heavy disk use. Load the model again to go on.

Everything new in this engine: [the 0.9.13 notes](https://github.com/EHTi-Chad/tierlm/releases/tag/v0.9.13).

> **AMD, Intel, GTX and older NVIDIA cards, several cards at once, or no graphics card:** please stay on [0.9.12](https://github.com/EHTi-Chad/tierlm/releases/tag/v0.9.12).
