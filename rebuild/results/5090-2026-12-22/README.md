# RTX 5090, Dec 22: NVFP4 with experts in RAM on the new engine

Qwen4-35B-A3B NVFP4 with DFlash 2, f16 KV, batch 1024, guesses 4 adaptive to 7, T 1, top-k 20, top-p .95, min-p .05,
switches as in the preview's start file. Through the API with nothing drawn, so the chat page reads lower. Every run is
listed, in the order run. The 5090 was limited to 15,300 MB (`vram_limit_mb`), 64K context: a stand-in for a 16 GB card,
with the 5090's own speed and this PC's 61 GB of RAM. Not run on an RTX 5080.

| 15.3 GB limit | Prompt: tok/s (tokens) | Expert work done in VRAM |
|---|---|---|
| Old engine, experts following the conversation | human 123, python 133 (600) | 93 to 94% |
| New engine, the same | human 236, python 256, castle 162 (800) | 91 to 95% |
| New engine, automatic placement (20 of 40 layers' experts in RAM), from the preview zip | human 144, python 166, castle 148 (1,000) | 50% |

A first old-engine run (107, 164) had a build running beside it and isn't used.

**Memory.** The mixer kernel's bulk copy made the driver set aside 3,086 MB at its first graph. With 16-byte copies the
engine takes about 530 MB. All on the card at 256K, writing: about 7.1 GB of the card free, against 2.8 to 3.2 on Dec 21.

**All on the card, 256K, after the change** (2,048 tokens): human 464, 503; nico 542; python 560; castle 352, 409. 7.3 ms a
check at 3.9 guesses, as before it.

**Accuracy.** `tierlm-logits --step` with TIERLM_STEP_TOP=40 over 2,017 tokens (a document, HTML, Python), one at a time:

| Setup | Perplexity | Right first word | KL from new, all on the card |
|---|---|---|---|
| New, all on the card | 3.314 | 71.4% | |
| New, whole layers in RAM | 3.318 | 71.1% | 0.0013 |
| New, 5,806 busiest experts in VRAM | 3.341 | 71.0% | 0.0142 |
| Old, all on the card | 3.335 | 70.9% | 0.0144 |
| Old, 6,144 busiest experts in VRAM | 3.326 | 71.3% | 0.0151 |

Split layers use the 8-bit expert kernels on the card, not the pipelined f16 ones, hence the KL like the old engine's.

AMD: the engine file compiles for gfx1100, 1101, 1102, 1200 and 1201. Not run.

## Why code replies keep different numbers of guesses (all on the card, 256K)

TIERLM_SPEC_DIST, 4,368 tested guesses on five prompts: 78% kept (human 76, nico 84, castle 76, python 84, essay 47).
- **The text decides most of it.** The drafter's own chances for the next word overlap the model's less in the castle
  scene and the essay than in the plain classes and Python.
- **The drafter draws without the reply's top-p and min-p.** Matching them, or drawing at a lower temperature, would keep
  1 to 2 points more: about 3% more tokens a check at 4 guesses (worked out from the logged chances, not run).
- **Pauses.** After 8 checks slower than plain steps the drafter rests 32 steps, then 64, up to 512. On nine code replies
  that was 0 to 9% of the time, at 4.0 ms a word against about 2.1 with guesses: a few percent at most.
