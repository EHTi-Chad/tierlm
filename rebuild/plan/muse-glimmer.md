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

## What the file itself says (read Jan 2, 2027, 5080 PC; `C:\dev\referee\muse\head.txt`)
The page was right: `muse-glimmer`, 52 blocks, width 6,656, feed-forward 19,968, 32 heads and 2 for keys of 128, RoPE base 500,000, context 1,048,576, vocabulary 202,048. Also:
- `attention.sliding_window` 2,048; `sliding_window_pattern` true, true, true, false, repeated: blocks 3, 7, ... 51 see everything.
- `final_logit_softcapping` 20; `logit_scale` 0.19612; norm epsilon 1e-5. No key for a RoPE dimension count, an embedding scale or an attention scale.
- Tokenizer `gpt2` with pre-tokenizer `llama4`; BOS 200000 (added), EOS 200001, end of turn 200008, padding 200018; 439,802 merges. The file's own chat template, with `reasoning_effort` low, medium, high, xhigh (8, 32, 256, 512).
- 731 tensors. A block: `attn_norm`, `attn_q` [6656, 4096], `attn_k` and `attn_v` [6656, 256], `attn_q_norm` and `attn_k_norm` [128], `attn_gate` [6656, 4096] (a matrix of its own), `attn_output` [4096, 6656],
  `post_attention_norm`, `ffn_norm`, `ffn_gate` and `ffn_up` [6656, 19968], `ffn_down` [19968, 6656], `post_ffw_norm`. Then `output_norm`, `output.weight` (IQ4_XS), `token_embd.weight` (BF16).
- Types: Q8_0 104 (every key and value matrix), IQ3_S 65, IQ3_XXS 61, IQ2_S 48, Q3_K 30, Q2_K 23, IQ2_XS 22, IQ2_XXS 19, IQ1_M 13, IQ1_S 11, IQ4_XS 9, Q2_0 8, Q4_K 4. `ffn_gate` and `ffn_up` of one block often differ in type.

The layer's formula, from Keyhole's `docs/muse-glimmer.md` (theirs, to be proven against our own reference): see that page, section 3 and 5. Its after-part norms use epsilon 1e-8, which no key of the file says.

## What our engine needs for it (a read of the code, Jan 2; nothing written yet)
Start from Gemma 3's path (`engine/families/gemma4/g4_recipe.inc`): norms before and after each part, window and whole-chat layers, a logit cap. To change or add:
- `kPostMax` 6 to 7 in `g4_kernels.cuh` (6,144 is under 6,656: checked). `k_norm_wide` has the same limit and falls back.
- The load check `g4_shapes` refuses IQ1 to IQ3 and a block whose gate and up differ in type: use `ex_type_ok`, drop the second check.
- SwiGLU for GELU (reply, prompt reader, the processor's part); the attention's own gate matrix (`k_attn_comb` expects it interleaved with q); no positions in the whole-chat blocks; 16 query heads a key head is `k_attn`'s limit exactly.
- `logit_scale` beside the cap, and the cap in the prompt reader (today a cap sends prompts to 16 tokens at a time).
- `llama4` in `src/tokenizer.cpp` (absent: checked); the chat format in `tools/server.cpp`.
- The drafter as a GGUF file (`dflash_companion` knows only a folder with `config.json` and `model.safetensors`: checked); pictures (`src/vision.cpp` takes `qwen3vl_merger` only: checked).
- The exact answer: a Muse branch in `rebuild/referee/plain_ref.cpp`, whose decoder lacks Q2_K, Q3_K and IQ4_XS.

## Order of work
1. Read the file's own keys first: the page may be wrong. **Done.**
2. Right answers against an exact reference. **Done for texts inside the window** (`rebuild/results/5080-2027-01-02-muse-glimmer`): the layer on Gemma 3's path (`hp.muse`, `m.muse`), the chat format in `tools/muse.h`. On by default (`TIERLM_MUSE=0`: off).
3. Fast prompts. **Read 2,048 at once**: 876 tok/s on an RTX 5080 against 300 (`TIERLM_MUSE_PREFILL=0`: off). Slow beside other families: the small weight types are unpacked piece by piece.
4. RAM and SSD spill. **Both load and write right text** (same results folder); not on a PC truly short of RAM.
5. DFlash guessing.
6. Pictures last.
