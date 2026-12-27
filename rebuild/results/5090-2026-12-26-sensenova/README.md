# SenseNova-Loop-9B on our engine, Dec 26, 2026, evening (5090 PC)

Claude's measurements, not confirmed by Chad. RTX 5090, Ryzen 9 9950X3D, 64 GB RAM. The official files on `G:`: Q8_0 (9.8 GB) and BF16 (18.4 GB).

**How:** a word runs 56 layers from 32 (4 to 27 twice). The engine takes every visit as a layer of its own: the weights shared, each pass with its own context memory and
running memories. New kernels only for the two streams (`engine/families/sensenova`). `TIERLM_SN=0`: off.

## Right?
The exact answer: `plain_ref` with `sn_ref.inc` (written from `tests/tiny_sensenova.py`, not from the engine). A piece of `docs/ARCHITECTURE.md`, 749 tokens (perplexity 15.856), or its first 160 or 300. 8K context, f16.

| Setup | Word by word: mean KL, worst, same first word | Whole prompts |
|---|---|---|
| Q8_0 on the card, 749 tokens | 0.00248, 0.2475 (one word, 446), 97.3% | 21 lengths, 17 to 550: 0.00222, 0.0090, 100% |
| card held to 9,000 MB, RAM; and the SSD (12 GB PC with 5 free made believe) | both 0.00248 | both 0.00222 |
| card held to 5,500 MB, RAM: the processor answered 8,000 times, 160 tokens | 0.00194 (on the card 0.00193) | 749 tokens' lengths: 0.00219 |
| the same, prompt memory not lent (`TIERLM_Q4X_PREFILL_LEND=0`) | 0.00202 | - |
| card held to 5,500 MB, 24 to 31 layers' parts on the SSD | 0.00205 | - |
| BF16 on the card, 160 tokens | 0.00206, 98.1% | 6 lengths: 0.00120, 100% |
| MTP block alone, 300 tokens | 0.00038, 99.7% | - |
| 3 conversations at once, each one's last word against the same alone | 0.0033, 0.0023, 0.0038, the same first word | - |

Against the exact answer with its inputs rounded to 8 bits as the engine does, 160 tokens: 0.00111.
Does the test see a mistake? The exact answer with one part broken, 160 tokens (right: 0.0019): no mixing matrix 0.058, the matrix turned round 0.033, one pass 0.508, post without its 2 0.253, no YaRN 0.0029 (hardly seen at this length).
Greedy text of 150 tokens the same without guesses, with MTP guesses (69 of 197 kept), and with every third scripted guess wrong (100 of 149 kept).

`run.sh step|lens NAME IDS EXACT [VAR=value]`: the comparison. `bld.bat`: the quick build here.
