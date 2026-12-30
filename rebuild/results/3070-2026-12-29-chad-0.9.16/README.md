# 0.9.16 on Chad's RTX 3070 laptop, Dec 29, 2026, night

Chad's own runs in his chat page (Brave), one reply each. RTX 3070 Laptop 8 GB, driver 617.42, Ryzen 9 5900HX, 31 GB RAM. Qwen4-35B-A3B UD-IQ3_XXS, KV **q8_0**, 1 connection,
VRAM experts following, the n-gram table on the SSD (11.5 GB). A C++ class with 20 properties, a new chat. From two pictures of the page, and the page's own line for the second run.

| Context | Guesses | Reply | tok/s | Words a check | ms a check (worked out) | Expert work in VRAM | Fixed VRAM experts | Card used |
|---|---|---|---|---|---|---|---|---|
| 65,536 | not in the picture | 6,312 tokens | **63.8** | 4.9 (88% kept; lookup 26 of 40) | 77 | 57% (9,919 moved in) | 544 | 8.05 of 8.59 GB |
| 131,072 | 3 (up to 7), lookup 4, 12 threads | 7,088 tokens | **59.1** | 4.5 (85% kept; lookup 6 of 26) | 76 | 54% (12,074 moved in) | 477 | 8.05 of 8.59 GB |

Against 0.9.14 at 131,072 (`3070-2026-12-27-release-0914`: 4 guesses, 12 threads, the same file, KV and kind of prompt): 44.2 tok/s, 4.1 words a check, 93 ms, 6.68 GB of the card used.
**A third faster, a check 18% shorter; the 1.9 GB left unused in 0.9.14 is gone.** One reply each, different texts, 4 guesses there and 3 here.
(Chad, the same night: cards of 8 GB are tested at q8_0 or q4_0 from now on, so these two are this laptop's real numbers.)
The replies' ends, as seen in the pictures, are sensible; the code was not compiled.

**What stays free is the reserve:** 0.54 GB is about the 512 MB `apps_mb` leaves for other programs (`load.cpp`; the lent experts' margin is the same number). The card's free memory is read at the load, so what the
desktop and open programs use is counted already and the reserve comes on top. Chad: 300 to 500 MB at most is enough on this card, as much of the model in VRAM as possible.

**Misleading on the page:** the VRAM box (4.39 and 5.20 GB) counts the fixed weights and the whole context memory (1.83 GB at 128K, though the chat used 7,139 tokens), and leaves out the lent experts,
the engine's own memory and other programs. It reads as if half the card were empty. The line under it (8.05 of 8.59 GB) is the whole card.

## A load refused, the same night (11:52 PM)
"Find the fastest settings", 131,072 tokens, the same file: **"tierlm's engine can't run this model with these settings yet: DeltaNet memories not on the card"**, after about 95 s of loading. Two pictures (console and page). The KV type
isn't in them; f16 is likely (Chad had said he would change it; the runs above were q8_0). The run before it in the same console, q8_0, tuned and replied normally: 49.4 tok/s (code 58.3, text 42.8), 81 s.
This breaks the rule that a model that spills is run, not refused. Seen before with this file at f16 on an 8 GB limit (`5080-2026-12-27-iq3-prompts`, `5090-2026-12-27-small-card`), then thought solved.

**Cause, reproduced on the RTX 5090 held to 6,990 MB (Dec 30, `5090-2026-12-29-replies/refused-load.md`):** the size of the card isn't it. f16 at 128K loads from a clean start, with the card held as low as 6,400 MB.
A load notes for the next one how much of the card to keep free, and the note's name left out the context memory's type. q8_0's load noted 1,961 MB; the f16 load after it kept that much where 1,024 is
needed, and the chat's memory, which goes on the card whole or not at all, no longer fitted. So: any 8-bit load, then 16-bit, on a small card. **Fixed on `rebuild` (`TIERLM_NOTE_KV=0`: as before); 0.9.16 has the fault.**
Until a release has it: deleting the model's `.vram` file in the `tierlm-usage` folder makes the f16 load work from a clean start.
