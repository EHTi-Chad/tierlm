# The 0.9.13 zip on Chad's RTX 3070 laptop: a crash while a picture file loads, Dec 27, 2026

RTX 3070 Laptop 8 GB, Ryzen 9 5900HX, 33.7 GB RAM, driver 617.42. Qwen4-35B-A3B UD-IQ3_XXS with its MTP file, 131,072 tokens, "Find the fastest settings". From the log Chad sent; the context memory's type isn't in it.

**The crash:** 0xC0000005 at ...2260, 46 s after "engine: ready" in the first load with the busiest experts in VRAM. The zip's program was linked again with a symbol map (same code but for 6 bytes): of the
addresses that end so, three read memory, and one is the half-float loop of `read_floats` in `src/vision.cpp`. `mmproj-F16.gguf` is read at that point of a load. Reproduced later that day on the 5090, at the same address (`5090-2026-12-27-small-card`).

**Cause (`86bb1b72`, so preview 9 has it too):** the steps of a 4-part tensor were set by hand, the last two equal. Measured on Qwen3.8-27B's `mmproj-F16.gguf`, processor only: the two patch weights
[16 16 3 1152] need 1,769,472 bytes, 590,848 were set aside; the other 110 F16 tensors right. What lies past the end decides whether it crashes: the same file loaded at 9:48. A BF16 file doesn't take this path.
**Fix (`e61c8b61`):** `tmem::shape`; all 112 right. A wrong size is an error message now. Run on the 5090: right on 3 of 3 starts.

**Speeds in the log** (experts in RAM, 8 threads, 800 tokens into a chat, 160-token replies; tok/s, the two long runs, then the tuner's figure):

| Guesses | Runs | Figure |
|---|---|---|
| none | 17.6, 17.9 | 17.7 |
| 2 | 19.9, 19.3 | 19.7 |
| 3 | 20.2, 19.3 | 19.8 |
| 4 | 20.1, 19.3 | 19.7 |

The 40-token runs before them: 17.2, 16.9, 15.8, 14.7. Prompts of 812 and 821 tokens: 40 to 42 tok/s.

**Also in the log:** 1,312 MB of the card goes to the reader of whole prompts, which then refuses the file ("IQ1 to IQ3 or Q2_0 experts"). After the second load kept 1,999 MB free there is no "VRAM lent to experts" line:
it seems no experts fitted in VRAM. Not looked into further.

**The new zip:** `tierlm-0.9.13-test2-windows.zip`, 274,069,945 bytes, sha256 5cf09b04191916da5a4e87a0e605d720d5106e99fe2993e471bc348c29ce6553; the start-up check passed. Not run anywhere yet.

## Later the same day: it runs with the picture file off (confirmed by Chad)

The page says 0.9.13 and "Reads images: no"; the test2 zip was blocked, so this is the first zip. The page's line: Qwen4-35B-A3B UD-IQ3_XXS, experts in RAM, VRAM experts following, SSD (VRAM 4.0 / RAM 13.2 / SSD 11.5 GB), 131,072 tokens,
**q4_0**, 12 threads, DFlash 2 with 3 guesses (up to 7), prompt lookup 4, temperature 1, thinking off. A C++ class with 20 properties, 9,909 tokens after a 51-token prompt: **52.8 tok/s**, fastest moment 87.6, 4.3 words a check,
87% of guesses kept (lookup 50 of 115), 53% of the expert work in VRAM (921 experts there, 17,418 moved in). The prompt: 59 tok/s. One reply; not f16, so not the model's real number by the project's rule.

**The test2 zip was blocked by Defender on the laptop, twice:** `Trojan:Script/Wacatac.B!ml` (`!ml`: machine learning). On the 5090 PC Defender finds nothing in it or its folder (definitions 1.467.197.0 and 1.467.199.0),
and GitHub's copy has the checksum of the one built. The programs aren't signed. Not yet reported to Microsoft.
