# The new engine (ggml-free)

tierlm is moving to its own engine, written from scratch without ggml (the general-purpose library most local LLM programs
share), with GPU kernels built for each model family.

**It is always on.** There is no Engine setting anymore: in builds that have it (NVIDIA CUDA and AMD ROCm), it writes the replies of
every model it can run. Settings saved by older versions that said "Legacy" are ignored.

## Which models

Qwen4-35B-A3B and Qwen3.8 Flash-Next, NemoChonk, Qwen3.5 / 3.6 / 3.8, gpt-oss, and Gemma 4. The others follow, one family at a time.

It needs one NVIDIA or AMD card with the context memory on it, and one connection. Experts can be in RAM or on the SSD, and every
context memory precision works.

## What still uses the old engine (ggml)

Until each piece has moved, tierlm uses ggml by itself for:

- every other model;
- several connections, two cards, CPU only (the processor's work itself is ours, ggml hands it out), or a context memory that doesn't fit on the card;
- loading the model, making a picture's words, and long prompts (over 256 new tokens) unless our own prompt reader is switched on.

The console says why when a model's replies can't run on the new engine.

## Which engine ran?

**Copy specs** names it, for example `engine new (ggml-free), DFlash 2 on it` or `engine old (ggml)`.

If replies look wrong, please report it with your Copy specs line and the log.
