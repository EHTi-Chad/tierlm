<!-- DRAFT, not published. Before publishing: fill in "How it was tested" with what the zip's own program did. The size and SHA-256 are the zip's built Dec 30 from 4e67a338 on the 5090 PC (`dist`). -->
## tierlm 0.9.17: Qwen4 writes faster on RTX 50, and the expert map is back

**For everyone with an NVIDIA GeForce RTX 20, 30, 40 or 50 card.** Free and open source. Unzip it, double-click `start-tierlm.bat`, pick a model and chat.

- **Qwen4-35B-A3B NVFP4 writes replies 12 to 18% faster than 0.9.16** when the whole model is on an RTX 5090, with the same text. With code, the chat page averaged 684 tok/s, 579 without the new steps.
- **Long prompts are read about 15% faster when Qwen4 NVFP4 spills to RAM** on an RTX 50.
- **Fixed: a model could refuse to load on a small card** with "DeltaNet memories not on the card", after you had loaded it with 8-bit context memory and then chose 16-bit.
- **Fixed: the expert map was empty** when all of Qwen4 was on the card (RTX 50).
- If you don't use Qwen4, you will see no difference in speed.

**Download `tierlm-0.9.17-windows.zip` below** (297 MB). Nothing else to install but your normal NVIDIA driver.

> **AMD, Intel, GTX and older NVIDIA cards, several cards at once, or no graphics card:** please stay on [0.9.12](https://github.com/EHTi-Chad/tierlm/releases/tag/v0.9.12). This version doesn't run there yet.

### Replies: Qwen4-35B-A3B NVFP4 on an RTX 5090

The real chat page, 256K context, 16-bit context memory, everything in VRAM, the DFlash 2 drafter, temperature 1, thinking off. Five code prompts, two starts a side, every reply finished (6,000 to 22,500 tokens).

| | New steps off | New steps on |
|---|---|---|
| Average of ten replies | 579 tok/s | **684 tok/s** |
| Slowest and fastest | 496 to 645 | 537 to 765 |
| Time a check | 8.17 ms | **7.22 ms** |

- About 13% comes from the new steps. The rest of the 18% is guesses that happened to be kept more often.
- Ordinary writing is slower than code, because fewer guesses are right: an essay went from 244 to 290 tok/s.
- **A model that spills to RAM gains little:** with the card held to 7 GB, 0 to 3%.

### What's changed, in detail

**1. Six shorter steps in every check (Qwen4, RTX 50).** tierlm guesses several words ahead and the model checks them. Pieces of that check that ran as several launches on the card now run as one, or beside each other. The numbers are the same to the last bit. One of the six, attention's input, is used only on cards the size of a 5090: on an RTX 5080 it was slower.

**2. Experts are sent to the card ahead of time (Qwen4 with every expert in NVFP4, RTX 50).** While one layer reads a prompt, the next layer's experts in RAM are already on their way. It was in 0.9.16, switched off. Its check found wrong answers with another file type (UD-Q4_K_M). That is fixed, and it is on for NVFP4 only. RTX 5080 held to 8 GB, 128K: 4,096 tokens at about 7,800 tok/s against 6,800; 40,000 tokens at about 6,880 against 5,980.

**3. The note of how much card memory to keep free goes by the type of context memory.** The amount noted by an 8-bit load was used for a 16-bit one, and left the model no room. It can no longer cost the model its own memories.

**4. The expert map with everything in VRAM (Qwen4, RTX 50).** Empty since 0.9.8.3. It costs no speed we could measure. For other models that fit the card whole it is still empty.

**5. Model info:** the total of experts counts only the layers that have them, and "Long prompts" shows again what was sent to the card.

**Each has its own switch.** Set it to `0` before starting tierlm to turn it off: `TIERLM_Q4X_GDN_ONE`, `TIERLM_Q4X_PLAN_FAST`, `TIERLM_Q4X_COMMIT_ASYNC`, `TIERLM_Q4X_TAPS_ONE`, `TIERLM_Q4X_GROUP`, `TIERLM_Q4X_ATTN_ONE` (1), `TIERLM_Q4X_PREFILL_AHEAD` (2), `TIERLM_NOTE_KV` (3), `TIERLM_Q4X_PICKS` (4).

### Not there yet

- Two chats at once can give a different (equally good) text from run to run, as before.
- gpt-oss, Gemma 4 and pictures still read prompts 16 tokens at a time.
- Not in this version: Flint, AMD, Intel, several cards, processor only.

### Updating

Extract the zip into a new folder. To keep your models, settings and chats, copy `models`, `chats`, `tierlm-usage` and `tierlm-settings.json` from the old one.

### How it was tested

- **Replies (1) and the map (4):** one RTX 5090 PC, with a build for that PC, not this zip. The same greedy text on and off in code and an essay, in Flash-Next, and with the card held to 7 GB; long chats with hidden codes, no fault; two chats at once; pictures right.
- **Experts sent ahead (2):** one RTX 5080 PC. Hidden codes 39 of 39 at 16, 12 and 8 GB.
- **The load fix (3):** made to happen on the 5090 held to a small card's memory, then gone, also with this zip. Not yet run on the laptop it was seen on.
- **This zip's own program:** on the RTX 5090, Qwen4 NVFP4 in the chat page, with two pictures, and held to 8 GB with two 12,000-token prompts and a hidden code in each: all right. Beside the 0.9.16 program: the same greedy text in Qwen4 and Qwen3.6-35B-A3B; Qwen3.6, NemoChonk (58 GB, in VRAM and RAM) and Flash-Next Q4_K_M (111 GB, down to the SSD) as fast as before.
- **Not run with this version:** the new reply steps as defaults on an RTX 5080, RTX 20 to 40 cards, real 8 and 12 GB cards, the other model families. The code for all cards in scope compiles. If you try one of these, please [tell us how it goes](https://github.com/EHTi-Chad/tierlm/issues).
- Something wrong or slow? Start it with `start-tierlm-with-log.bat` and add the newest file in `logs` to your report, with your card and processor. The log names your PC's parts, folders and the model, not what you write in chats.

SHA-256:
```
12847b803b2907ad2890e5038fbbb1329ff1e4a21635036a8359e161dc006e06  tierlm-0.9.17-windows.zip
```
