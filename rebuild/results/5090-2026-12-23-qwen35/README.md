# Qwen3.6-35B-A3B and Qwen3.8-27B on the new engine, Dec 23, 2026

RTX 5090. They run as Qwen4 with one stream and no mixers (`Model::plain` in `q4x.h`), not as the separate engine of Dec 20 (`engine/families/qwen35`).
`TIERLM_Q35=0` puts them back on ggml's graph. Claude's measurements, not confirmed by Chad.

## Is it right?

`rebuild/referee/qwen35-acc.sh`: word by word on the engine against the app's prompt reader (ggml's graph, which still reads long prompts), same text.

| Model | KL after 300 / 900 / 1,536 tokens | Same top word | Perplexity (1,536 tokens) |
|---|---|---|---|
| Qwen3.6-35B-A3B Q4_K_M | 0.0006 / 0.0001 / 0.0001 | all three | 5.025 |
| Qwen3.8-27B Q6_K | under 0.001 at each | all three | 3.944 |

- Qwen3.6 with experts elsewhere, same text: 15.3 GB card, 7.8 GB of experts in RAM 4.999; 8 GB card, a 4.2 GB RAM pool holding 2,043 of 7,130 experts, the rest read
  from the drive 4.994. Mean KL to each other 0.005.
- Qwen3.8's MTP block (3 guesses, always the likeliest word): the same 300 words with and without guessing; 211 of 264 guesses kept.
- Context memory types, Qwen3.6, 1,000 tokens (`kv-types.sh`): stored bytes exact for all five; perplexity f32 8.379, f16 8.391, q8_0 8.373, q5_0 8.369, q4_0 8.447.

## Speed

64K, f16, sampling on, 800-token replies through the API, one start each, in this order: python, human, essay, twice. The AMD compile check ran at low priority on
about one core meanwhile, so these may read a little low, the RAM row most.

| Setup | python | human | essay | python | human | essay | Old engine, published |
|---|---|---|---|---|---|---|---|
| Qwen3.6 Q4_K_M, all on the card | 278.6 | 279.5 | 280.4 | 280.0 | 280.0 | 278.8 | 177 |
| Qwen3.6, card limited to 15.3 GB, the rest in RAM | 174.7 | 195.0 | 196.2 | 183.1 | 198.2 | 199.3 | none |
| Qwen3.8 Q6_K, all on the card, 3 guesses | 170.6 | 158.0 | 117.4 | 174.5 | 149.2 | 116.8 | about 80 |
| Qwen3.8 Q6_K, no guessing | 60.0 | 59.9 | 59.5 | 59.9 | 59.9 | 59.9 | none |

The old engine's numbers are from README.md: other replies, other settings. Guesses kept by Qwen3.8: 71 to 84% on code, 52% on the essay.

## Not done, not tested

- **A dense model that doesn't fit on the card** (Qwen3.8-27B on a smaller card, or at a long context): its layers in RAM send the whole model to ggml's graph.
- The MTP block's experts off the card; Qwen3-Next; more than one connection or card: ggml.
- Prompts of more than 256 tokens without a RAM pool are still read by ggml.
- The chat page, pictures, long chats, other files of these models (Q3_K_S, UD-Q8_K_L, Q8_0), Qwen3.5, SSD spill's speed. AMD: compiled only.
