# Llama, Qwen2 and Qwen3 (without experts) on our engine: first runs, RTX 5080, Dec 25, evening

By Claude; one start each. Files from Hugging Face, in `C:\dev\models`, all Q8_0.

**Against the exact answer** (`rebuild/referee/plain_ref.cpp`: the whole model worked out on the processor), 300 tokens, f16, all on the card. The engine's 100 likeliest words are compared.

| Model | Word by word, 300 positions: mean KL, worst, same first word | Prompts of 20 to 300 tokens read at once, 15 lengths |
|---|---|---|
| Llama 3.2 1B | 0.00134, 0.0473, 98.0% | 0.00116, 0.0074, 100% |
| Llama 3.2 3B | 0.00055, 0.0114, 98.3% | 0.00126, 0.0048, 100% |
| Qwen2.5 3B | 0.00333, 0.0974, 98.0% | 0.00152, 0.0184, 93.3% |
| Qwen3 4B | 0.00073, 0.0140, 99.0% | 0.00133, 0.0073, 93.3% |

**Chat through the server** (`rebuild/referee/chat.py`), greedy, no guessing, the quick build, answers in the `.txt` files. Context set to 128K, f16; Qwen2.5's and Qwen3's own limits are smaller (not reached: chats under 600 tokens).
A compile ran beside the first ones.

| Model | Where | Code, essay, tok/s |
|---|---|---|
| Llama 3.2 1B | card | 441.8, 439.3 |
| Llama 3.2 3B | card | 191.0, 190.8 |
| Qwen2.5 3B | card | 190.5, 189.9 |
| Qwen3 4B | card, some feed-forward parts in RAM | 48.0, 47.9 |
| Llama 3.2 3B, 8K, VRAM limited to 3.8 GB | card and RAM | 38.9, 38.8 |
| Qwen2.5 3B, 8K, VRAM limited to 3.8 GB | card and RAM | 85.9, 84.8 |
| Qwen3.8-9B Q8_0, as a check that nothing broke | card | 87.3, 88.8 |

Short questions right in all (17 x 23, three capitals, a second turn; the 1B calls Japan "East Asia" when asked its continent). Prompts with feed-forward parts in RAM are read 16 tokens at a time.

**Refused:** Llama 3.2 3B at 128K with VRAM limited to 3.5 GB: "context memory not on the card". Every dense family has this gap. Also refused: Mixtral (experts), more than one connection, YaRN files, widths that aren't a multiple of 256 (Qwen2.5 0.5B).
Not run: SSD spill, long prompts and chats, other file types, other KV types, guessing, Mistral and TinyLlama files, any other card, AMD (not compiled).
