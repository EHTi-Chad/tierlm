# RTX 5080 PC, Dec 24: the guess rule for MTP models with normal sampling (`TIERLM_DRAFT_COST_MTP=1`)

RTX 5080 (16 GB), Ryzen 7 9800X3D, 31 GB RAM. Claude's measurements through the API, not confirmed by Chad. 128K, f16, temperature 1, top-k 20, top-p .95, min-p .05, thinking off, code of `ca4e32e`.

## Do the words keep their chances? (`rebuild/referee/chances.py`)
Qwen3.8-9B-Distill Q8_0, 700 short sampled replies to each of two prompts, twice, for no guessing, rule off and rule on. The counts of the first words compared (chi-square; a small p would mean another spread).
| Against no guessing | animal, run 1 / run 2 / both | city, run 1 / run 2 / both |
|---|---|---|
| Rule on | 0.031 / 0.684 / 0.031 | 0.941 / 0.504 / 0.654 |
| Rule off (as before) | 0.594 / 0.512 / 0.164 | 0.006 / 0.837 / 0.120 |

One low value each way in run 1, on different prompts; neither came back in run 2, and neither leans to the likelier words. No sign of a change, with the rule or without. Two prompts and one model only.

## Speed, the same model, all on the card, up to 3 guesses, 800-token replies, four starts each in turns (`ab.py`)
| Prompt | Rule off | Average | Rule on | Average |
|---|---|---|---|---|
| Python | 144.7 147.7 153.1 151.2 | 149.2 | 181.4 162.9 175.0 177.9 | **174.3** |
| C++ `human` | 151.7 179.3 134.0 136.5 | 150.4 | 160.9 169.1 171.5 165.5 | **166.7** |
| Essay | 113.6 108.6 112.7 114.3 | 112.3 | 114.9 117.9 121.2 119.5 | **118.4** |

First trial, 500 tokens, one start, off / on: Python 147.5 / 169.4, essay 115.0 / 119.9, a sum 110.1 / 102.5. The parts of the replies that were read were right.

## NemoChonk UD-Q8_K_XL (58 GB: VRAM, RAM and SSD), 300-token replies, one start each
| Setting | Python | C++ `human` | Essay | Words a check |
|---|---|---|---|---|
| No guessing | 14.2 | 29.8 | 19.5 | 1 |
| Up to 2 guesses, rule off | 5.9 | 8.2 | 9.9 | 1.1 to 1.2 |
| Up to 2 guesses, rule on | 4.1 | 6.2 | 8.0 | 2.0 to 2.1 |

**So the rule stays off by default.** With experts on the SSD any guessing costs far more than it gives here, and the rule guesses more, not less. The run was stopped after these three starts; the no-guessing
start came first, with the experts' files new to the PC. No guessing is the setting for this model on this PC.
