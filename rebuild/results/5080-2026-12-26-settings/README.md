# Every setting of the panel on our engine, Dec 26, 2026, evening (5080 PC)

RTX 5080, Ryzen 7 9800X3D, 31 GB RAM. `rebuild/referee/settings-panel.py`: one load a setting (the chat's sampling settings share one), 128K context, f16, temperature 0.7
unless the row says otherwise, thinking off, 300 tokens. Two known answers: 17 + 25, and one read out of a short text. **The speeds are single short runs, some with a compile beside
them: they show that a setting works, not how fast it is.** "1 of 2": each time the reply left the sum out and went straight to the code, and the second answer was right.

## Found and changed
- **"Split by whole layers" refused every dense model that spills**, and "Find the fastest settings" starts with that load for a dense model. Both asked for the old engine's layouts. The engine now
  always splits its own way; "Split context memory" (and the tuner) choose whether whole layers' context memory may wait in RAM.
- **CPU threads and "Fast cores first" did nothing.** Now used by the worker that runs the part in RAM: the panel's number less one, for the card's thread, so the default (8 here) is the 7 it always was.
- **2 or more connections with a family that writes one reply at a time** (Llama, Gemma, OLMoE and others): the server kept several conversations, the model had one. Now loaded as 1 with the length asked for; the page says so.
  Three questions sent together, 4 connections asked for: Llama 3.2 3B and OLMoE answered all three right.
- 4 connections of 128K, f16, Qwen3.8-9B (19.5 GB of context memory): still refused, with a message that says what takes less.
- Off the page: Force CPU, Use every graphics card (neither can work in this version), Flash attention, One GPU pass, the split choice (they did nothing). The page's plan uses one card.

## Qwen4-35B-A3B UD-Q4_K_M, VRAM, RAM and the n-gram table on the SSD, release build (before the last change to threads and connections)
| Setting | Known answers right | tok/s |
|---|---|---|
| as usual | 2 of 2 | 159.9 |
| KV q8_0 | 2 of 2 | 214.3 |
| KV q5_0 | 2 of 2 | 239.6 |
| KV q4_0 | 2 of 2 | 220.3 |
| KV f32 | 2 of 2 | 124.0 |
| context 32K | 2 of 2 | 215.0 |
| batch 256 | 2 of 2 | 207.0 |
| batch 4096 | 2 of 2 | 168.0 |
| threads 2 | 2 of 2 | 156.3 |
| threads 16 | 2 of 2 | 180.7 |
| fast cores | 2 of 2 | 207.0 |
| VRAM limit 12 GB | 2 of 2 | 141.9 |
| VRAM limit 9 GB | 2 of 2 | 98.8 |
| RAM to keep 10 GB | 2 of 2 | 184.9 |
| split by layers | 2 of 2 | 146.1 |
| lend VRAM off | 2 of 2 | 198.4 |
| BF16 kept | 2 of 2 | 202.4 |
| SSD off | 2 of 2 | 43.5 |
| no guessing | 2 of 2 | 100.2 |
| prompt lookup only | 2 of 2 | 101.7 |
| lookup off | 2 of 2 | 184.7 |
| 1 guess | 2 of 2 | 200.4 |
| 8 guesses | 2 of 2 | 190.0 |
| guess rule off | 2 of 2 | 209.5 |
| 2 connections | 2 of 2 | 142.8 |
| thinking | 2 of 2 | 174.6 |
| MTP block, not DFlash | 2 of 2 | 113.6 |
| experts used 4 | 2 of 2 | 216.9 |
| busiest off | 2 of 2 | 57.4 |
| busiest only, no following | 2 of 2 | 202.9 |
| as usual | 2 of 2 | 205.6 |
| temperature 0 | 2 of 2 | 213.7 |
| temperature 1.5 | 2 of 2 | 303.9 |
| repeat penalty 1.1 | 2 of 2 | 293.4 |
| presence penalty 1.0 | 2 of 2 | 259.7 |
| top-k 0 | 2 of 2 | 288.1 |
| top-k 2000 | 2 of 2 | 223.7 |
| top-p 1, min-p 0 | 2 of 2 | 299.5 |
| top-p 0.5 | 2 of 2 | 303.0 |
| min-p 0.3 | 2 of 2 | 278.3 |

## Qwen3.8-9B Q8_0, quick build; the first pass, then the settings that were changed, again
"split by layers" and "4 connections" failed to load in the first pass, so they have no row there. "9 GB": the card limited to that. "Fast cores" with `TIERLM_TEST_FAST_CPUS=0,2,4,6`: this processor's cores are all alike.
| Setting | Known answers right | tok/s |
|---|---|---|
| as usual | 2 of 2 | 191.1 |
| KV q8_0 | 2 of 2 | 189.1 |
| KV q5_0 | 2 of 2 | 206.0 |
| KV q4_0 | 1 of 2 | 199.3 |
| KV f32 | 2 of 2 | 194.0 |
| context 32K | 2 of 2 | 180.1 |
| batch 256 | 2 of 2 | 197.0 |
| batch 1024 | 1 of 2 | 195.0 |
| batch 4096 | 2 of 2 | 199.2 |
| threads 4 | 2 of 2 | 191.1 |
| fast cores | 2 of 2 | 196.1 |
| flash attention off | 2 of 2 | 196.5 |
| VRAM limit 12 GB | 2 of 2 | 182.4 |
| VRAM limit 9 GB | 2 of 2 | 120.2 |
| RAM to keep 10 GB | 2 of 2 | 195.3 |
| split by experts | 2 of 2 | 200.1 |
| mailbox off | 2 of 2 | 187.0 |
| lend VRAM off | 2 of 2 | 210.1 |
| BF16 kept | 2 of 2 | 193.8 |
| SSD off | 2 of 2 | 191.9 |
| no guessing | 2 of 2 | 86.6 |
| prompt lookup only | 2 of 2 | 94.6 |
| lookup off | 2 of 2 | 194.3 |
| lookup 16 | 2 of 2 | 197.7 |
| 1 guess | 2 of 2 | 190.5 |
| 8 guesses | 2 of 2 | 139.6 |
| guess rule off | 2 of 2 | 196.8 |
| 2 connections | 2 of 2 | 176.1 |
| fixed seed | 2 of 2 | 189.5 |
| thinking | 2 of 2 | 192.4 |
| one graphics card | 2 of 2 | 170.8 |
| device auto | 2 of 2 | 191.5 |
| context split on | 2 of 2 | 181.1 |
| temperature 0 | 2 of 2 | 196.5 |
| temperature 1.5 | 2 of 2 | 191.5 |
| repeat penalty 1.1 | 2 of 2 | 195.0 |
| presence penalty 1.0 | 2 of 2 | 211.8 |
| top-k 0 | 2 of 2 | 206.8 |
| top-k 2000 | 2 of 2 | 160.9 |
| top-p 1, min-p 0 | 2 of 2 | 217.1 |
| top-p 0.5 | 2 of 2 | 214.0 |
| min-p 0.3 | 2 of 2 | 199.8 |
| as usual | 2 of 2 | 185.0 |
| split by layers | 2 of 2 | 191.9 |
| split by experts | 2 of 2 | 187.3 |
| context split on | 2 of 2 | 188.5 |
| context split off | 1 of 2 | 201.4 |
| 9 GB, context split off | 2 of 2 | 48.6 |
| 9 GB, split off, 2 threads | 2 of 2 | 28.3 |
| 9 GB, split off, fast cores | 2 of 2 | 48.2 |
| KV q4_0 | 2 of 2 | 186.5 |
| temperature 0 | 2 of 2 | 202.1 |
| temperature 1.5 | 2 of 2 | 173.8 |
| repeat penalty 1.1 | 1 of 2 | 176.0 |
| presence penalty 1.0 | 2 of 2 | 198.7 |
| top-k 0 | 2 of 2 | 198.8 |
| top-k 2000 | 2 of 2 | 174.0 |
| top-p 1, min-p 0 | 2 of 2 | 215.3 |
| top-p 0.5 | 2 of 2 | 193.4 |
| min-p 0.3 | 2 of 2 | 200.6 |

## The final release build (0.9.13, RTX 20 to 50), Qwen3.8-9B
| Setting | Known answers right | tok/s |
|---|---|---|
| as usual | 2 of 2 | 204.5 |
| split by layers | 2 of 2 | 202.7 |
| 9 GB, context split off | 2 of 2 | 52.8 |
| 9 GB, split off, 2 threads | 2 of 2 | 27.7 |
| 9 GB, split off, fast cores | 2 of 2 | 49.9 |

Not run: "Find the fastest settings" since its change, any other model family, connections with Gemma, a processor with fast and slow cores, thread counts chosen by the tuner. The page was looked at in a browser (setup screen only).
