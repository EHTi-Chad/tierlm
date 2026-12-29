# Muse Glimmer 1.5 30B: the next model to add

Chad, Dec 28: the next model to get full support (every card in scope, VRAM, RAM and SSD), for the build after 0.9.15.
Not started, and not now: it waits for his word. Everything below is from the model's page, not from the file: unverified.

## The files
From `unsloth/Muse-Glimmer-1.5-30B-GGUF`, three files, about 34 GB together:

| File | Size |
|---|---|
| UD-Q4_K_XL | 15.7 GB |
| NVFP4 | 16.4 GB |
| `dflash-...-Q4_K_M` (its drafter) | 1.9 GB |

Chad agreed to the download into `G:\Models\unsloth\Muse-Glimmer-1.5-30B` on the 5090 PC, then set it aside while he uses
that PC. Open: there when its card is free, or on the 5080 PC (C: had 111 GB free on Dec 28). Ask before downloading.

## The model, from its page
- Name in the file: `muse-glimmer`. Dense (no experts), 52 layers, width 6,656.
- Attention: 32 heads of 128 (2 for keys), gated. Every 4th layer sees the whole chat, without positions; the others see
  2,048 tokens, with RoPE 500,000.
- Feed-forward: 19,968, SwiGLU.
- Vocabulary 202,048. Context up to 1M. Pictures and video come in files of their own.

## Order of work
1. Read the file's own keys first: the page may be wrong.
2. Right answers against an exact reference.
3. Fast prompts.
4. RAM and SSD spill.
5. DFlash guessing.
6. Pictures last.
