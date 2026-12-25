# RTX 5080 PC, Dec 25, late morning: context memory's entries, the drafter's 8-bit copies and the card's free memory by our own code

RTX 5080 (16 GB), Ryzen 7 9800X3D, 31 GB RAM, models on a SATA SSD. Claude's measurements through the API, not confirmed by Chad. 128K, f16, temperature 0.

**What changed**
- The context memory's entries, the copies of DeltaNet's running memories (`draft_mark`) and the DFlash drafter's ring are made by `TensorTab`, not a ggml context. `TIERLM_OWN_TABLE=0`: ggml's.
- The DFlash drafter's 47 large matrices become Q8_0 while the file is read. Before, they went to the card in BF16, were read back, turned, and put there again, and **the BF16 ones (0.54 GB) stayed on the
  card for nothing.** `TIERLM_OWN_DRAFT_Q8=0`: as before.
- BF16 to Q8_0 (drafter, and the model's own BF16 matrices) by our code, `src/bf16_q8.h`. `TIERLM_OWN_Q8=0`: ggml's; `=2`: ours, each matrix compared.
- The card's free memory is asked by our code (Windows, NVIDIA) in the loader, replies, pictures, embeddings, server page and device list. `TIERLM_OWN_ROOM=0`: ggml's.
- Copies between our own card memory are queued together and waited for once (`card_copy_many`).
- Later that morning: 32-bit floats to and from F16 and BF16 in the model and picture code by our code too (`src/bf16_q8.h`; no switch, as the results are exactly the same).

## Is it the same?
- F16 conversions, every value there is (`rebuild/referee/half-check.cpp`): 4,294,967,296 floats and 65,536 halves, none different. Qwen3.8-9B's text as before, pictures right.
- Entries against ggml's (`TIERLM_OWN_TABLE=2`): none different, over 3,328 in Qwen4's two loads, over 768 with Qwen3.8-9B. BF16 to Q8_0 (`=2`): over 80 matrices, none different.
- The same text: Qwen3.8-9B (entries, memory query), Qwen4 with our entries against ggml's (both with `TIERLM_OWN_DRAFT_Q8=0`). With the drafter's change Qwen4's texts differ: more experts are on the card, and
  one on the processor rounds differently.
- Pictures (Qwen3.5-9B): all eight colours right. Context changed in a chat (32K, 64K, 16K): right. Embeddings, one sentence, on the card: byte for byte the same.

## Speed: new / old
| | Python | Essay | C++ | Experts on the card |
|---|---|---|---|---|
| Qwen4 UD-Q4_K_M, DFlash 4, lookup 6, limit 14,500 MB, experts held, 400 tokens, first start | 175.6 / 168.7 | 117.9 / 115.5 | - | 3,502 / 3,373 |
| The same, 600 tokens, second start (memory query new / old too) | 171.1 / 157.1 | 114.3 / 112.2 | 174.5 / 175.6 | 3,357 / 3,231 |
| Qwen3.8-9B Q8_0, 3 MTP guesses, 300 tokens, one start | 175.6 / 175.5 | 124.9 / 125.0 | - | all |

**A gain in memory, not a proven one in speed:** 126 to 129 more experts on the card (they do 1 to 3% more of the work), but a check takes 21.38 / 21.10 ms (Python), 13.13 / 13.07 (essay) in the second start. The Python
difference is mostly words kept a check (3.66 / 3.31), so luck in the text. A third run, Qwen4 with ggml's entries: 168.4 and 119.1.

**Loading:** 50 of Qwen4's 58 s are the drive: 0.7 GB/s in the loader, and the SSD gives 0.55 at best with 1 or 8 reads at once. Nothing to win there on this PC. A model's first load still reads the file twice
(its working memory is measured in the first).

## Not tested
`draft_mark`'s copies and `card_copy_many` (only guesses on ggml's graph use them, and that isn't run in tests); DeepSeek V4's and Inkling 2's entries (no files); the drafter's ring (ggml's graph); NVIDIA's NVFP4 file;
a drafter that doesn't fit on the card; the chat page; NemoChonk; a KV type but f16; the 5090; AMD (not compiled).
