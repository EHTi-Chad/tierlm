# tierlm's engine

tierlm runs on its own engine, start to finish: opening the GGUF file, deciding what goes in VRAM, RAM and on the SSD, loading,
reading prompts, writing replies, guessing, pictures and embeddings. No other inference library is in the program: ggml, which
versions up to 0.9.12 used for their math, has been removed.

## Which models

Qwen4-35B-A3B and Qwen3.8 Flash-Next, NemoChonk, Qwen3.5 / 3.6 / 3.8, gpt-oss, and Gemma 4, with their DFlash or MTP guessing models
and vision files; BERT-style and Nomic embedding models. A file of another kind gets a message that it isn't supported yet.
Models are added one family at a time. Version 0.9.12 still runs the older ones.

## What it needs

One NVIDIA card (GeForce RTX 20 to 50) with room for the context memory. Experts can be in RAM or on the SSD, and every context
memory precision works. AMD builds come from the same code and have not run on a real card yet. Not supported at the moment: several
cards for one model, and PCs with no graphics card.

If a model or a setting can't run, tierlm says why when it is loaded.
