# RX 9070 XT: the first two results of our engine on an AMD card (a user's PC, passed on by Chad on Dec 30, 2026)

tierlm `v0.9.15-amd-review`, Radeon RX 9070 XT 16 GB (ROCm), Ryzen 7 7800X3D, 31 GB RAM. Qwen4-35B-A3B, experts in RAM with VRAM experts
following, the n-gram table on the SSD (11.5 GB), 6 threads, DFlash 2 (3 guesses, up to 7) and prompt lookup 4. The page's quick benchmark
(short answers, a 512-token prompt), one run each, not whole chat replies. From the page's own lines; no log yet.

| | Context | VRAM / RAM | Writing | Tokens a check | Time a check (worked out) | Reading |
|---|---|---|---|---|---|---|
| Unsloth UD-IQ4_XS | 128K, f16 | 10.8 / 9.5 GB | **88.2 tok/s** | 2.4 | about 27 ms | 177 tok/s |
| Swift IQ3_XXS | 256K, q8_0 | 10.4 / 6.8 GB | 38.4 tok/s | 2.9 | about 76 ms | 138 tok/s |

Beside 0.9.12 (the old engine, MTP guesses; the same card and processor, `README.md`): UD-IQ4_XS at 128K f16 wrote 54.9 and read 1,075 tok/s;
Swift IQ3_XXS at 128K q8_0 wrote 49.8 and read 596.

- **UD-IQ4_XS writes 61% faster than in 0.9.12, and reads the short prompt about 6 times slower.**
- The Swift run is slower at both. Three things differ from the other run (file, context length, context memory type), so the cause is not known.
  The user says 16-bit was better. 8-bit was slower on AMD in 0.9.12 too.
- Our 5080 with AMD's missing paths switched off read a 381-token prompt at 746 tok/s, so the missing paths alone don't explain 177.
- **Not known:** whether the text reads right, long prompts, whole replies, pictures, which start choice (1 or 2) was used.

**Why the line says only 10 to 11 GB of VRAM on a 16 GB card:** it counts the model's weights alone. Worked out, not measured there: context
memory about 3.0 GB (128K f16, as measured with Qwen4 on the 5090) or 3.2 GB (256K q8_0), the drafter 0.5 to 0.8 GB, and the rest, 1.5 to 2 GB, for the
engine's working memory and 512 MB for other programs. Experts lent after the load are not in the line either. The log settles it.

To ask for: is the text right; the `logs` folder; Swift IQ3_XXS again at 128K f16; one long prompt.
