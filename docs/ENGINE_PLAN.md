# The engine branch: closing the gap to Basalt (NVIDIA first)

Goal: on the same PC, model and settings as Basalt, at least 280 tok/s where Basalt does 382, and as much past that
as we can. Not a ceiling.

## The yardsticks (RTX 5090, 9950X3D, 64 GB, Windows; Qwen4-35B-A3B NVFP4, 256K context, f16 KV, one connection)

| | Basalt 0.9.0 | tierlm 0.9.12-dev (Dec 19) |
|---|---|---|
| Prose reply | 382 tok/s | 91 tok/s (22.0 GB of weights in VRAM, 22.9 GB in RAM) |
| Code reply (a C++ Human class, 16K tokens) | 583 tok/s | 185 tok/s at best (Find the fastest settings) |
| Prompt reading (1.8K tokens) | 12,872 tok/s | about 4,400 tok/s (37K tokens) |
| Experts in VRAM | 100% | about 55% of the expert work at best |

## Why (measured)

1. **The model doesn't fit.** tierlm reserves the whole 256K context (5.4 GB at f16) and a long prompt's working
   memory (2.8-4.7 GB, mostly the sparse attention's full-size mask over the context) at load, so about half the
   experts stay in RAM. Basalt's context grows with the chat (it held 320 MB) and a prompt borrows expert slots.
2. **Each token's GPU work is slow.** With every layer in VRAM (Q4_K_XL): 6.1 ms of kernels a token, against about
   1.5 ms to read the weights at the card's speed. Where it goes (nsys): Q8_0 products 2.1 ms (about 370 a token at
   half the card's speed), quantize_q8_1 0.6 ms (360 launches), expert products 0.7 ms, output head 0.27 ms, norms
   0.4 ms, and about 1,800 small kernels for the rest (hyper-connections, gates, adds, top-k).
3. **Around each check:** about 1 ms to build and place the graph and 2-3 ms to read the logits out to the CPU.

## The steps, in order (each with its own off switch, each measured against the yardsticks)

0. **Measure what's built** (kbench.bat; tq8-off.bat against the default; the chat page's streaming).
1. **Fit the model.** Done in code, not measured: context memory that grows (`kv_grow_`, TIERLM_KV_GROW=0 off) and
   a long prompt's working memory lent to experts (`lend_`, TIERLM_LEND_VRAM=0 off). Needs live experts on.
   Next: the prompt's working memory itself smaller (sparse attention without the full-size mask).
2. **Our own token engine for Qwen4 (qwen4exp) on CUDA.** Reads the GGUF's tensors where tierlm placed them; prompts
   stay on the current path for now.
   - A per-layer check against the current path (hidden states after every layer, a token at a time).
   - Kernels: rms_norm fused with the hyper-connection pre/post mixing; several products sharing an input in one
     launch (Q8_0 from the GGUF layout, as tq8.cu: no quantizing of activations); the gated DeltaNet step for one
     token; QSA decode attention over the selected blocks; router + top-8 in one kernel; the experts with gate, up,
     SwiGLU and down fused (Q4_K/Q5_K/NVFP4 from the GGUF layout); the shared expert; the output head.
   - One CUDA graph per token (and per check width), captured once and replayed.
   - The next token chosen on the GPU (only the candidates come back).
3. **RAM experts in the new engine** (the mailbox), for 16 GB cards; rematch against the 9070 XT's RustingStrata.
4. **Prompt reading** toward Basalt's 12.9K tok/s.
5. **Other models and AMD** onto the engine.

## Done on this branch so far

- tq8.cu (ggml fork): Q8_0 times 1-8 columns from the GGUF layout, no activation quantizing. Not measured.
- tierlm-kbench: times it against ggml's path on Qwen4's Q8_0 shapes.
- VRAM lent to experts (measured: +17% writing at an honest 16 GB, prompt reading -7% to win back).
- Context memory that grows with the conversation. Not measured.
- The chat page draws only what changed while a reply streams. Not measured.

## Measured 2026-12-19 (RTX 5090, Qwen4-35B-A3B NVFP4, 256K, f16 context memory, plain decode)

- Before: 119–120 tok/s, 8.3 ms a word (6.9 ms GPU work). Only 36 of 40 layers' experts fitted in VRAM.
- NVIDIA's NVFP4 file keeps attention, the shared expert, hyper-connections and the head in BF16 (about 5 GB read
  per word; the head alone 0.58 ms). `bf16_q8` (on; `TIERLM_BF16_Q8=0` off) reads those 340 matrices as Q8_0:
  1.98 GB less per word, and the whole model (10,240 experts) fits on the card.
- After: 175.4 / 176.7 tok/s, 5.7 ms a word (5.45 ms GPU work). Basalt: 382 (2.6 ms).
- kbench (products inside one graph, own weight copies): ggml's Q8_0 mmvq is at 1.3–1.5 TB/s on the large matrices
  (card ~1.8 TB/s). tq8 was no faster (now opt-in, `GGML_CUDA_TQ8=1`). The gap is the many small ops between the
  products: next is fusing them (activation quantize ~0.6 ms, norms ~0.4, router + top-k ~0.35, hc ~0.3 a word).
