# RTX 5080 PC, Dec 25, 12:30 PM: the loader's memory types, size sums, device list and embeddings, our own code

RTX 5080 (16 GB), Ryzen 7 9800X3D, 31 GB RAM, models on a SATA SSD. Claude's measurements through the API, not confirmed by Chad. 128K, f16, temperature 0 unless said.

**What changed**
- `src/tmem.h`, `src/tmem.cpp`: number types and sizes, plain RAM and a mapped file as memory, placing tensors, reading and writing them, what a device says of itself. 694 calls in 22 files moved from ggml's functions to these.
  The things keep ggml's shapes (`ggml_tensor`, `ggml_backend_buffer`), because the graphs of unmoved models still read them.
- `TIERLM_OWN_BUF=0`: ggml's functions, as before. `=2`: every size and type compared with ggml's (over 10,000 in one load and three replies of Qwen3.5-9B, none different).
- `src/ggml_calls.*`: `TIERLM_GGML_CALLS=1` counts every call the server makes into ggml's files and logs it after a load and a reply (Windows, for developers).
- The same day, with it: our own list of devices (ggml's is only read when ggml found something itself: Vulkan, several cards, one-program builds) and our own unpacking of a row
  (28 number types, made-up bits: to the last bit as ggml's, but F8_E4M3's "not a number", which we read as 0 on purpose).
- **Embeddings on the card by our own kernels** (`engine/core/embed_gpu.inc`, the picture kernels plus rotary positions along one axis and SwiGLU; `TIERLM_OWN_EMBED=0`: ggml's graph; NVIDIA). The weights are 16-bit there.

## Calls into ggml, a load and replies about a picture (counted by `TIERLM_GGML_CALLS=1`)
| | before | now |
|---|---|---|
| Qwen3.5-9B Q8_0: the load / each reply | 13,778 / 406 and 611 | **4 / 0** |
| Qwen4 UD-Q4_K_M: the load / each reply | 25,200 / 585 and 850 | **6 / 0** |

The 4: two sizes of ggml's own structures, its log and its "stop" hook. (Between the two, with the memory types alone: 74 / 37.)

## Embeddings, nomic-embed-text v1.5 Q8_0, made-up tokens, 8 texts each, the first left out
| Tokens | ours, ms | ggml's on the card, ms | off the exact answer: ours / ggml's card / processor |
|---|---|---|---|
| 8 | 1.56 to 1.57 | 2.54 to 3.15 | 0.13% / 4.7% / 4.8% |
| 130 | 2.24 to 2.25 | 3.06 to 3.81 | 0.13% / 4.6% / 4.7% |
| 700 | 5.46 to 5.66 | 7.22 to 8.33 | 0.12% / 6.1% / 6.3% |
| 2,048 | 17.2 to 18.4 | 21.9 to 23.3 | 0.11% / 4.1% / 4.3% |

The first text after a load: 4 to 19 ms against 118 to 139 (ggml's card file has to load). Exact: the same graph with every matrix as 32-bit floats, on the processor (`TIERLM_EMBED_EXACT=1`). 252 MB on the card.
Embeddings kept from before by another program were made with ggml's rounding: the new ones differ from them by about 5%, so an old search index is best made again.
On the processor (no card, or no room) embeddings still use ggml's graph, worked out by `tierlm-cpu.dll`.

## Ours / ggml's, same program, one start each
| | ours | ggml's |
|---|---|---|
| Qwen3.8-9B Q8_0, 3 MTP guesses, 300 tokens: Python / essay (the same text) | 175.2 / 124.9 | 175.3 / 124.8 |
| Qwen4 UD-Q4_K_M, DFlash 4, limit 14,500 MB, experts held, 400 tokens: Python / essay (the same text) | 172.4 / 101.1 | 175.3 / 101.3 |
| Qwen3.8-9B, 2 connections, 32K, ggml's graphs, 100 tokens (the same text) | 98.9 | 97.6 |
| NemoChonk UD-Q8_K_XL, no guessing, 400 tokens: after 8,296 tokens / after a short prompt | 22.2 / 45.9 | 22.1 / 42.0 |
| Qwen4 UD-Q4_K_M, experts moving, 400 tokens: after 9,336 tokens / after a short prompt | 60.4 / 116.6 | 59.8 / 114.9 |

No proven change in speed; none was expected. (These five: the memory types alone, before the device list and embeddings.) Loads the same once the file is in Windows' memory.
The last build (list of devices, unpacking, embeddings) again: Qwen3.8-9B 175.6 / 125.0 against 175.5 / 124.9, the same text; two connections right; pictures the same time and error as before (`-own-pics`), Qwen4 named all eight colours.
Pictures (Qwen3.5-9B, all eight colours), context changed in a chat (32K, 64K, 16K), a q8_0 reply: right. An embedding on the processor: byte for byte the same. `check-cards.bat nvidia`: ok.

## Not tested
The chat page; the 5090; a zip; NVFP4; gpt-oss, Gemma 4, Flash-Next, Qwen3.6; several cards; BERT files (bge, e5, MiniLM: none here, only nomic ran); a card too full for the embedding model; a load that runs out of RAM; NemoChonk with MTP; AMD and Linux (not compiled).
