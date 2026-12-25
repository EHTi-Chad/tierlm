# RTX 5080 PC, Dec 25, midday: the card found and started by our own code; ggml's card file only loaded when one of its graphs needs it

RTX 5080 (16 GB), Ryzen 7 9800X3D, 31 GB RAM, models on a SATA SSD. Claude's measurements through the API, not confirmed by Chad. 128K, f16, temperature 0 unless said.

**What changed**
- `src/card_dev.cpp`: the card as the loader, the server and ggml's scheduler see it (name, memory types, queue, events), on `engine/core/backend_gpu.cu`. `ggml-cuda.dll` is loaded the first time a graph of ggml's
  must run on the card; the log says so and why ("ggml's card code loaded, needed for: ..."). `TIERLM_OWN_DEV=0`: ggml's code finds the card, as before.
- For one NVIDIA card, Windows, the zip kind of build (engines in separate files). ggml's stays for: several cards, AMD, Linux, one-program builds (the 5090 PC's own), a program folder with non-English letters, any of `TIERLM_OWN_MEM`, `_VRAM`, `_PIN`, `_ROOM` at 0.

## Without the file at all
A folder with the server, `tierlm-cpu.dll`, `ggml.dll`, `ggml-base.dll` and `cudart64_12.dll` only: no `ggml-cuda.dll` (172 MB), no `cublas64_12.dll`, `cublasLt64_12.dll` (770 MB). Loaded, read prompts and replied, texts read by Claude:
Qwen3.8-9B Q8_0 (MTP), Qwen4 UD-Q4_K_M (DFlash, RAM pool, experts moving, 9,336-token prompt), NemoChonk UD-Q8_K_XL (VRAM, RAM, SSD, 8,296-token prompt). A picture with Qwen3.5-9B: right too, but read by the processor (1.6 s).
400-token replies there, one start: NemoChonk 20.5 after the long prompt, 48.8 after a short one; Qwen4 86.5, 113.5.

## Our device / ggml's, same program, one start each
| | ours | ggml's |
|---|---|---|
| Qwen3.8-9B Q8_0, 3 MTP guesses, 300 tokens: Python / essay (the same text) | 175.5 / 124.8 | 175.5 / 124.9 |
| Qwen4 UD-Q4_K_M, DFlash 4, limit 14,500 MB, experts held, 400 tokens: Python / essay (the same text) | 156.4 / 115.7 | 159.7 / 109.4 |
| Qwen4, experts moving, 800 tokens: after 9,336 tokens / after a short prompt (other texts); the prompt | 95.6 / 116.5; 4.5 s | 81.5 / 113.1; 7.2 s |
| NemoChonk, no guessing, 800 tokens: after 8,296 tokens / after a short prompt (other texts); the prompt | 28.5 / 54.2; 33.5 s | 30.0 / 53.6; 33.3 s |
| Qwen3.8-9B, 2 connections, 32K, ggml's graphs, 150 tokens (the same text) | 96.7 | 97.0 |

No proven change in speed. Loads the same (NemoChonk 174 / 178 s). `tierlm-devices`, start to end: 175 / 276 ms.
Pictures (Qwen3.5-9B, all eight colours), context changed in a chat (32K, 64K, 16K): right. An embedding on the card: byte for byte the same. `check-cards.bat nvidia`: ok.

## Not tested
The chat page; the 5090; a zip made with it; a KV type but f16; NVIDIA's NVFP4 file; a second start for any speed; NemoChonk with MTP; two chat models loaded; a card unplugged or reset; AMD (not compiled).
