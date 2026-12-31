# tierlm: notes for Claude Code

This is the fixed scope. Only I change it. (Chad, Dec 22 2026)

SCOPE
- Runs on NVIDIA (CUDA 12.9) and AMD (ROCm), as two builds from the same code.
- NVIDIA cards: RTX 20 series up to the current generation.
- AMD cards: RX 5000 series up to the current generation.
- The finished program has NO ggml and NO use of the old engine, including loading, prompt reading, images and fallbacks.
- All supported models (every model the old engine supported, moved to our own new code) must run on BOTH AMD and NVIDIA. GGUF format only, for now. The one exception is NVFP4: NVIDIA RTX 50 series only.
- Models bigger than the graphics card must run: VRAM first, then RAM, then SSD. This includes models too big for VRAM and RAM together. This is a core part of tierlm, not an extra, and it applies to every model family.
- When a model spills to RAM or SSD, don't refuse to run it and don't tell me to use a smaller file. Run it, and tell me what speed to expect.
- A model isn't finished moving to the new engine until its RAM and SSD spill works there too.

**The name:** the app is called tierlm because, as models grow larger, we split them, based on your performance metrics and the
model's composition, into the VRAM tier first, then the RAM tier, and finally the SSD tier. The order is the same for every
model; how each one is split differs, for performance.

## What to read

`STATUS.md` is put in front of every new session automatically. The rest only when the work needs it:

| File | Read it before |
|---|---|
| `PROCESS.md` | starting a change, measuring speed, building, releasing, or moving between the two PCs |
| `rebuild/MODELS.md` | touching a model family |
| `rebuild/LESSONS.md` | kernel, memory, guessing or test work |
| `rebuild/UNTESTED.md` | saying something works |

Timings: `rebuild/results/`. Plans for the piece in hand: `rebuild/plan/`. `rebuild/archive/` is history: search it, never read it whole.

## Rules (Chad's; changing one is his decision)

Chad Jameson owns the project and decides. He is not a kernel programmer: plain words, one step at a time, numbers with their settings.

**The work**
- Correct output before speed. A build that writes wrong text has no speed.
- tierlm is a custom, standalone engine, all our own code. No ggml, ever again. A new model he brings gets its support written
  in our engine and loads and runs like any other. ALL settings in the panel must work on it.
- **The goal: Basalt's speed** with Qwen4-35B-A3B NVFP4, 256K, f16, on his RTX 5090: replies at 675 tok/s writing code,
  prompts at 28,000 tok/s. Where we are: `STATUS.md`.
- Floors on the way there, same model and settings: replies 560 tok/s on average, in his own chat-page test; prompts
  20,000 tok/s. No floor for AMD, other models or other cards: correct, and as fast as we can.
- **Learn from Basalt, now.** Where Basalt is faster, read its code and write our own version, as good or better, without
  being asked again and without a plan for later. Start from its source, not from guesses. Its code is never copied.
- Be a trailblazer: where you see a better, faster way than the code you learn from, write that. The fast way is written
  first and timed on the card against our own plain way; the winner stays.
- ALL models are tested at 128K context with 16-bit (f16) context memory, spills included. A model whose own limit is
  smaller: at that limit, and say so. The floor test stays at 256K.
  The exception: cards of 8 GB are tested at 128K with 8-bit (q8_0) context memory, or 4-bit (q4_0); 16-bit isn't realistic there. Say which.
- Compile for the cards a change can affect: `scripts\check-cards.bat nvidia` or `amd` only when it touches their code.
- Gains must reach cards of 16 GB and less: that is most users (some have 24 GB, rarely 32). A speed change is timed there
  too, with the model spilling to RAM, not only with everything in VRAM.
- Work for small cards must not slow the 5090.
- Context memory that can't fit on the card isn't moved to RAM: that setting (its precision at that length) is not available for
  the card. tierlm says so before the load, says it would slow the model down drastically, and names what does fit. The model's
  own weights still spill to RAM and SSD as in SCOPE.
- The 5080 PC gets the same 58 GB NemoChonk file (UD-Q8_K_XL), from VRAM, RAM and SSD. Not a smaller file.
- Model files as they come from Hugging Face. No Vulkan.
- The copied line shows ALL the memory tierlm uses, one total each for VRAM, RAM and SSD: model, experts, context memory, drafter,
  working memory, everything. A full card shows as full. On every system and every model.
- Each new path gets a switch, so it can be turned off without a rebuild.
- Wherever tierlm shows VRAM, it shows all of it: the model, context memory, drafter and working memory, other programs, and what is free.
- Say what is measured and what is an estimate, with the settings. His own test of a build decides.

**His PCs, git and GitHub**
- `C:\tierlm` is the copy he uses. Never write there. All work happens under `C:\dev`.
- The 5090 PC is his own: ask before the first use of its card each day, and always before restarting his preview.
  The 5080 PC is the development PC, its card included, until he says otherwise.
- Push, publish and release only when he says so. The repo is public: nothing private in it.
- Commits are authored `ehti-chad <chad@ehti.ca>`, plain messages, no session links.
- One working branch: `rebuild` (https://github.com/EHTi-Chad/tierlm), the new engine. All work and every commit go there;
  unfinished work goes on it switched off. No other working branches, and no renaming until Chad says. `main` is what
  visitors see: brought level with `rebuild` by a merge at each release, never by a force push.

**The notes**
- Each fact lives in one file. A rule here, how we work in `PROCESS.md`, today's state in `STATUS.md`, a model's state in
  `rebuild/MODELS.md`, a lesson in `rebuild/LESSONS.md`, a gap in `rebuild/UNTESTED.md`.
- After each finished piece: `/handoff`. It replaces `STATUS.md`; it never adds to it. History is git, `rebuild/results/` and
  the release notes.
- Rules are written as they stand now, without dates or what they used to be. A rule is never cut, and SCOPE is never changed, except by Chad.
- Automatic (`.claude/settings.json`): a new session or `/clear` starts with `STATUS.md`; a session that ends or is compacted
  is saved in `.claude/transcripts/` (private, never committed, for searching only).
