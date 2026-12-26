# DeepSeek V2 / V3 on our engine (Dec 26, 2026, morning, RTX 5080 PC)

Claude's measurements, not confirmed by Chad. RTX 5080, Ryzen 7 9800X3D, 31 GB RAM. Greedy, no guessing, 16-bit context memory unless a row says otherwise.
**No real DeepSeek file has been run: no speed is known.** The test files are random numbers (`rebuild/referee/make_deepseek.cpp`, 13 seconds to remake): 5 layers, 64 experts, with the sizes of

- **Lite** (DeepSeek-V2-Lite): 16 heads, q in one product, experts chosen by a softmax, YaRN;
- **V3**: 128 heads, a sigmoid and a bias, 3 dense first layers, YaRN, the heads' key and value matrices apart (`attn_k_b`, `attn_v_b`);
- **GLM** (GLM-4.7-Flash): 20 heads of 192 + 64, values of 256, no YaRN.

They say whether the arithmetic is right, not whether text is good. Random experts are often nearly tied, so rounding alone changes some picks: the row "Rounding alone" is the exact answer
against itself with its inputs rounded to 8 bits, as every engine does. An engine can't be expected to do better than that row.

What is new: `engine/kernels/mla.cuh` (attention over the packed rows: a head's query is turned once, keys and values are never unpacked), `engine/families/deepseek/ds_recipe.inc`. `TIERLM_DS=0`: off (the load is refused, checked).

## Distance from the exact answer (`plain_ref`, mean KL)

Word by word: 300 tokens. Prompts: 15 lengths from 17 to 300.

| | Lite | V3 | GLM |
|---|---|---|---|
| **Rounding alone** (300 positions) | 0.0026 | 0.0246 | 0.0277 |
| All on the card, word by word / prompts | 0.0021 / 0.0042 | 0.0252 / 0.0218 | 0.0282 / 0.0520 |
| Prompts with plain threads (`TIERLM_Q4X_PREFILL_ATT=0`) | 0.0039 | 0.0275 | 0.0231 |
| Experts in RAM, following the text | 0.0021 / 0.0042 | 0.0256 / 0.0216 (nothing to lend at that limit) | 0.0285 / 0.0520 |
| Layers on the SSD, no pool | 0.0020 / 0.0021 | 0.0256 / 0.0119 | 0.0295 / 0.0069 |
| Card limited until context memory goes to RAM too | 0.0023 / 0.0042 (3 of 5 layers) | 0.0256 / 0.0216 (4 of 5) | not run |
| `TIERLM_KV_LAYERS_RAM=3` | the same numbers as on the card | the same | the same |
| Prompts of 1,500 to 4,500 tokens at 128K, context memory growing | 0.0007 | 0.0307 | 0.0085 |
| f32 | 0.0019 / 0.0052 | 0.0228 / 0.0143 | 0.0269 / 0.0579 |
| q8_0 | 0.0033 / 0.0071 | 0.0307 / 0.0275 | 0.0403 / 0.0662 |
| q5_0 | 0.041 / 0.034 | 0.171 / 0.202 | 0.093 / 0.084 |
| q4_0 | 0.156 / 0.194 | 0.402 / 0.403 | 0.187 / 0.189 |

GLM with NVFP4 experts (`to_nvfp4`), against its own exact answer: 0.0252 / 0.0665. GLM with 256 experts a layer (rounding alone 0.0549): all on the card 0.0523 / 0.0818;
a 1.2 GB RAM pool holding 685 of 972 experts, the rest on the SSD: 0.0522 / 0.0645 with prompts 16 at a time, 0.0523 / 0.0814 at once.

4-bit and 5-bit context memory lose much more here than 8-bit: one row serves every head, as keys and as values. Whether a real model minds isn't known.

After the shared change: OLMoE 0.0013 / -0.0038 and Llama 3.2 1B 0.0007 / 0.0005 (300 other tokens than before), right. Qwen4, Qwen3.6, NemoChonk, Qwen3-Next, Gemma: not run since.

## The bug found on the way

Word by word was far off at first (0.86) while prompts were right. A shared expert of the same weight type as the routed ones rides in their launch, which took it to be as wide as they are.
DeepSeek's is twice as wide; Qwen's never was. Fixed for every family (`Fs` in `q4x_engine.cu`).

## What it refuses

A card that can't hold everything but the experts and the context memory (attention, dense first layers, head); experts chosen by groups (the first DeepSeek-V2, 236B); packed rows of another size than 512 + 64; several connections.
