# RTX 5080 PC, Dec 24, before midnight: the list of a model's tensors by our own code

RTX 5080 (16 GB), Ryzen 7 9800X3D, 31 GB RAM. Claude's measurements through the API, not confirmed by Chad. 128K, f16, temperature 0.

**What changed:** the entry of each weight (name, type, shape, where it is) is made, named and looked up by `TensorTab` (`src/tensor_tab.h`), not by a ggml context: for models, drafters, the parts of split
expert tensors, picture files and embedding models. `src/gguf_descs.h` is gone. `TIERLM_OWN_TABLE=0`: ggml's way; `=2`: ours, each entry compared with ggml's. **Still ggml's:** the shape of an entry
(`ggml_tensor`, read by the graphs of the models not moved), views of packed tensors (Inkling 2), DFlash's 8-bit copies and ring, the context memory's entries, every graph.
`engine/core/tensor_table.h` (the engine's own later table) is still not connected.

## Is it the same?
- Each entry against ggml's (`=2`: type, shape, strides, bytes, name; a difference prints at once): **none different** in Qwen3.5-9B Q8_0 with its picture file (over 1,024 entries), Qwen3.8-9B Q8_0 with MTP
  (over 768), Qwen3.6-35B-A3B Q6_K (over 2,816), Qwen4 NVFP4 (over 4,096), NemoChonk UD-Q8_K_XL with its MTP file (over 2,816). Counts are of every load in the run, printed each 256. Short replies read, right.
- Pictures (`picture.py`, with the check on): all eight colours right. Embeddings (nomic-embed-text-v1.5 Q8_0, one sentence, processor): byte for byte the same three ways.
- A draft file with an entry that can't be right (a 77-letter name, made for the test, beside a copy of Qwen3.5-9B): skipped with a message, the model loads and answers.

## Speed: ours / ggml's
| | Code (Python) | Essay | Load, s |
|---|---|---|---|
| Qwen3.8-9B-Distill Q8_0, 3 MTP guesses, 300 tokens, two starts each in turns, the committed build | 176.7 176.7 / 176.9 176.8 tok/s | 126.1 126.0 / 126.1 126.1 | 23 (first read of the file) 5 / 5 5 |
| Qwen4 UD-Q4_K_M, DFlash 4, lookup 6, card limited to 14,500 MB, experts held, 400 tokens, one start | 146.6 / 145.1 | 91.5 / 92.6 | 58 / 58 |

The same text in every run. The Qwen4, picture, embedding and entry checks ran on the build before the draft-file fix (one check added in `src/model/load.cpp`).

## Not tested
The families not on this PC, Inkling 2 above all (its packed tensors and renamed layers use new code), DeepSeek V4, Flash-Next, gpt-oss, Gemma 4; models in several parts with the same name twice; the
chat page; the 5090; AMD (not compiled). The compare runs of Qwen3.6, NVFP4 and NemoChonk had the check on, so they give no speed. The check for all NVIDIA cards had nothing to compile: no card code changed.
