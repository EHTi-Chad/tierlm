---
name: tierlm-setup
description: Helps someone install tierlm on Windows, get a first model running, choose settings for their hardware, read tierlm's summary line, and fix common setup problems. Use when a person asks for help installing, starting, configuring or troubleshooting tierlm, the local LLM app from github.com/EHTi-Chad/tierlm.
---

# Getting tierlm running

tierlm is a free, open-source app that runs AI models (GGUF files) on the person's own Windows PC, in the browser,
fully offline once a model is downloaded. It places each model across graphics-card memory (VRAM), system RAM and
the SSD, so models bigger than the card still run. Home page: https://tierlm.com. Code and downloads:
https://github.com/EHTi-Chad/tierlm.

Walk the person through one step at a time and wait for them to report back before the next. Ask for what you
can't see: their graphics card and its VRAM, how much RAM they have, and what the screen shows. If you can run
commands on their PC, you may do the file steps yourself, but ask before downloading anything large, and never
delete their files or settings.

## 1. Check the PC

- Windows 10 or 11, 64-bit.
- RAM: 16 GB works for small models; 32 GB or more for the 30B-class models that make tierlm worthwhile.
- A graphics card helps a lot: NVIDIA (CUDA), AMD Radeon or Intel Arc (Vulkan). No card works too, slowly.
- Disk: room for the models (5 to 60 GB each).
- An up-to-date graphics driver.

## 2. Download and unzip

From the newest release on https://github.com/EHTi-Chad/tierlm/releases:

- NVIDIA RTX card: `tierlm-<version>-windows.zip` (about 760 MB, includes CUDA, the fastest on NVIDIA).
- AMD, Intel Arc, or no graphics card: `tierlm-<version>-windows-lite.zip` (about 20 MB, Vulkan).

Right-click the zip, **Extract All…**, to a simple folder such as `C:\tierlm`. Each folder is a separate copy with
its own settings; to try a new build next to an existing one, extract it to a **new** folder (for example
`C:\tierlm-new`) rather than over the old one.

## 3. Start it

Double-click `start-tierlm.bat`. A black window opens: it *is* tierlm, so it stays open. The browser opens
http://127.0.0.1:8040. If Windows says "Windows protected your PC", that's because tierlm isn't signed with a paid
certificate: **More info**, then **Run anyway**. A firewall prompt can be cancelled: tierlm only listens on this PC.

On the setup screen, **New here? Get started** (top right) walks through the next steps inside tierlm.

## 4. Get a model

- Already has GGUF files (LM Studio keeps them in its own folder)? **Change folder…** on the setup screen and pick
  that folder.
- Otherwise **Get models…** searches Hugging Face and downloads into the models folder shown on the setup screen.
  Good first picks:
  - Up to 8 GB of VRAM, or no graphics card: **Gemma-4-E4B**, `Q4_K_M` (about 5 GB). Small and quick.
  - 8 to 12 GB of VRAM with 32 GB of RAM: **Qwen3.6-35B-A3B**, `UD-Q4_K_XL` (about 22 GB). Runs partly from RAM
    and stays fast, because only a few of its experts work on each word.
  - 12 GB of VRAM or more, with at least 32 GB of RAM: **Qwen4-35B-A3B**, `UD-Q4_K_M`. For Qwen4, also click
    **Download the DFlash 2 drafter** on the setup screen for faster replies.
- A model split into parts (`...-00001-of-00003.gguf`) needs every part in the same folder; tierlm shows them as one.
- Only cards marked **Supported** can be loaded; others say why.

## 5. Settings for a first run

- **Context length**: 32K to start. Each step up uses more memory and, on a smaller card, pushes more of the model
  into RAM, which slows replies. 256K on a 16 GB card costs about a third of the speed compared with 32K.
- **Context memory precision**: 8-bit (`q8_0`). Half the memory of 16-bit, practically the same quality.
- **Speculative decoding**: leave it on.
- Everything else: leave the defaults. **Find the fastest settings** measures this PC and keeps the fastest; it
  takes a few minutes, once per model.

Then **Load and start chatting**. The first load can take a minute or two.

## 6. Read the summary line

**Copy specs** (in **Model info**) copies one line like:

```
tierlm 0.9.12 | Qwen4-35B-A3B UD-Q4_K_M | NVIDIA GeForce RTX 5080 16 GB (CUDA 12.9, driver ...) | ... |
experts in RAM, VRAM experts following the conversation + SSD (VRAM 12.3 GB / RAM 11.4 GB / SSD 11.5 GB) |
131,072 tokens, 1 connection, KV cache q8_0 | 8 threads | speculative 4 (adaptive up to 7) + prompt lookup 4 ->
prefill 531 tok/s (...), decode 90.5 tok/s (493-token reply, 2.6 tokens a check, ...)
```

- The GPU part lists the cards tierlm uses and their engine (CUDA or Vulkan).
- The placement part says where the model went. "all in VRAM" is fastest. A large VRAM number with RAM beside it is
  normal for big models. An `SSD` figure of about 11 GB with Qwen4 or Qwen3.8 Flash-Next is their word table, read
  from the drive as needed, and costs little.
- `decode` is the reply speed in tokens a second; `prefill` is how fast the prompt was read. "tokens a check" above
  1 means speculative decoding is helping.

## 7. Common problems

- **The browser shows the old version, or another copy.** Two copies use the same port. Close the other copy's
  black window, or start the second one on another port from a command prompt in its folder: `start-tierlm.bat 8050`,
  then open http://127.0.0.1:8050.
- **No models listed.** The folder on the setup screen is the wrong one: **Change folder…**. Check that
  **Include subfolders** (⋯ menu) is on if the files sit in subfolders.
- **Slow replies.**
  - Lower the context length and set 8-bit context memory, so more of the model fits on the card.
  - Close programs that use the graphics card (games, another AI app, many browser tabs); the setup screen shows
    what other programs hold.
  - On NVIDIA, use the full zip: the lite one runs NVIDIA cards through Vulkan, which is slower.
  - Run **Find the fastest settings**.
- **The PC slows down or stops responding while it runs.** RAM is too full. Use a smaller model or quant, a shorter
  context, or close other programs.
- **Something fails.** Start with `start-tierlm-with-log.bat`, repeat the problem, and send the log file from the
  `logs` folder with a report at https://github.com/EHTi-Chad/tierlm/issues, along with the Copy specs line.

## Using tierlm from other apps

tierlm speaks the OpenAI API: set the app's base URL to `http://127.0.0.1:8040/v1` and any API key, unless one is
set in tierlm. `GET /v1/models` lists the loaded model's name. The **API** section in tierlm's side panel shows the
exact address. Agent apps send long system prompts and tool lists, so give them 64K of context or more. Full
reference: https://github.com/EHTi-Chad/tierlm/blob/main/docs/API.md
