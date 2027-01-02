# Muse Glimmer 1.5 30B: the model being added

Chad, Jan 1, 2027: run this one, on the 5080 PC. Full support: every card in scope, VRAM, RAM and SSD.
Nothing is written yet. Everything below is from the model's page on Hugging Face, not from the file: unverified.

## The file
Chad's choice: `Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS.gguf`, 12.6 GB, from `ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF`.

| Beside it, same repository | Size |
|---|---|
| `dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf` (its DFlash 2 drafter) | 1.9 GB |
| `mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf` (pictures) | 2.1 GB |

Weights for the card: 9.9 GB; the word table (BF16, 2.7 GB) can stay in RAM. So it should fit a 16 GB card. Each tensor has its own number type.
Other files of this model: `unsloth/Muse-Glimmer-1.5-30B-GGUF` (UD-Q4_K_XL 15.7 GB, NVFP4 16.4 GB).

## The model
- Name in the file: `muse-glimmer`. Dense (no experts), 52 layers, width 6,656.
- Attention: 32 heads of 128 (2 for keys), gated. Three layers see 2,048 tokens, with RoPE 500,000; every 4th sees the whole chat, without positions.
- Feed-forward: 19,968, SwiGLU. Vocabulary 202,048. Context up to 1M.
- Its makers' sampling: temperature 1.0, top-p 0.95, top-k 64. Reasoning effort can be set.

- Keyhole runs this very file: 189 tok/s writing, 1,116 reading on an RX 7900 GRE, by its README. Learn from its `docs/muse-glimmer.md` (`rebuild/plan/amd-speed.md`: how we use it).

**Watch:** 6,656 is wider than the 4,096 some kernels take, and 32 / 2 heads is 16 a key head, the most `k_attn` takes without its wide build. Check every kernel's width, not only the refusals
(`LESSONS.md`).

## Order of work
1. Read the file's own keys first: the page may be wrong.
2. Right answers against an exact reference.
3. Fast prompts.
4. RAM and SSD spill.
5. DFlash guessing.
6. Pictures last.
