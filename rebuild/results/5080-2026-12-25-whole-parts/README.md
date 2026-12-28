# The prompt reader's memory holds whole feed-forward parts (5080 PC, Dec 25, 2026, late evening)

Claude's measurements. f16, greedy, two replies of 200 tokens (`speed.py`, second read of each prompt), quick build (RTX 50 only). The card was limited to force
the spill (`vram_limit_mb`: 9B 9,000 at 16K, Llama 3,800 at 8K), so these are not 128K numbers.

**Cause:** between prompts the reader's memory holds feed-forward parts for replies (`-dense-spill`). For Qwen3.8-9B it was 1,221 MB, 7.6 parts of 160 MB: 7 ran on the
card, the rest was wasted, and one part more than before went to the processor (about 3 ms a check). **Fix** (`dn_even`, `q4x_prefill_dense.inc`): that memory is made a
whole number of parts, 62 MB more here. `TIERLM_Q4X_PREFILL_LEND_EVEN=0`: as before.

| Model, where | Parts on the card | Prompt tok/s | Replies, new | Not evened | No reader (`TIERLM_Q4X_PREFILL_RAM=0`) |
|---|---|---|---|---|---|
| Qwen3.8-9B Q8_0, MTP, start 1 | 29 of 32 (28; 29) | 1041, 3807, 5097, 5547 | **104.4 113.3** | 93.5 96.6 | 104.3 113.0 |
| the same, start 2 | | 1039, 3819, 5072, 5520 | **104.5 113.3** | 93.6 96.8 | 104.4 113.0 |
| Qwen3.8-9B, no guessing | 31 (30) | 1148, 4146, 5598, 6074 | **78.5 78.6** | 63.9 64.0 | 52.6 52.7 (`-dense-spill`) |
| Llama 3.2 3B Q8_0, RAM | 19 of 28 (18) | 3578, 11881, 15004, 13611 | **59.6 59.5** | 55.1 54.9 | |
| the same, 10 layers on the SSD (in Windows' memory) | 19 (18) | 2371, 11781, 15227, 13779 | **59.1 59.3** | 54.4 54.6 | |
| Qwen3 4B at its 40K, all on the card | all | 6441, 9620, 11664, 10324 | 153.8 153.9 | | |

Without the reader the 9B's prompts run at 517 to 572 tok/s. Texts: the 9B with MTP the same in both starts and as without the reader; Llama the same evened or not, RAM or SSD.
With MTP "not evened" differs from character 1,480 on (another part on the processor, which rounds differently).

Not tested: 128K, Qwen3.8-27B, Qwen2.5, a card really that small, a cold SSD, the chat page, sampling, AMD (not compiled).
