# RTX 5080 PC, Dec 24, evening: mapped card memory by our own code

RTX 5080 (16 GB), Ryzen 7 9800X3D, 31 GB RAM. Claude's measurements through the API (`rebuild/referee/long-reply.py`), not confirmed by Chad. 128K, f16, temperature 0, 800-token replies, two starts each in turns.

**What changed:** the experts lent spare VRAM and the growing context memory use our own mapped memory (`src/card_mem.cpp` over `engine/core/backend_gpu.cu`) in place of ggml's `ggml_backend_cuda_vmm_*`.
`TIERLM_OWN_MEM=0`: ggml's, as before. AMD: off by default, never run (`=1`: on). Still handed to the loader as a ggml buffer; the ordinary, non-growing card memory is still ggml's.

| Ours / ggml's, start 1 and 2 | Prompt, s | Reply after it, tok/s | Reply to a short prompt | Load, s |
|---|---|---|---|---|
| Qwen4 UD-Q4_K_M, DFlash, 9,336 tokens | 3.55 3.56 / 3.57 3.56 | 108.5 107.4 / 104.6 109.1 | 123.2 128.0 / 128.6 135.5 | 60 59 / 59 59 |
| NemoChonk UD-Q8_K_XL, no guessing, 8,296 tokens | 37.6 37.7 / 37.6 36.9 | 26.9 26.5 / 26.0 25.8 | 50.9 51.5 / 50.5 52.1 | 177 176 / 177 176 |
| Qwen3.8-9B Q8_0, all on the card, no guessing, 9,325 tokens | 1.52 1.52 / 1.52 1.52 | 72.1 72.1 / 72.1 72.2 | 77.3 77.4 / 77.4 77.4 | 28 9 / 9 10 |

- The same speed within the runs' own spread. Qwen4's short replies read about 5% lower with ours: two starts can't settle it.
- The 9B's two replies are the same text, byte for byte, with either code (first start compared). The 28 s load was the first, with the file not yet in Windows' memory.
- `tlm_backend_test`: passes. `check-cards.bat nvidia`: ok, but it builds only the engine library, which this didn't touch.

Not tested: the chat page, AMD (not compiled), other models and KV types.
