# Getting started with tierlm

This guide gets you from nothing to chatting with a model in your browser. No programming needed.

tierlm is an early-stage project: it runs the most common model families (Llama, Mistral, Qwen up to Qwen3.8, Gemma 3 and 4,
OLMoE) but not yet everything on Hugging Face. See [Supported models](#supported-models) before downloading anything.

## What you need

- **Windows 10 or 11, 64-bit**, on any 64-bit Intel or AMD processor. tierlm uses the fastest instructions your
  CPU has (the hardware card says which: AVX-512 on a Ryzen 7000/9000, AVX2 on most PCs from 2015 on).
- **System RAM: at least 32 GB** to run models bigger than your GPU, which is what tierlm is for; **64 GB or
  more is recommended**. Models up to the size of GPU memory and RAM together, less about 8 GB for Windows and your
  other apps, run entirely from memory, which is fastest (8 GB GPU + 32 GB RAM: models up to about 30 GB; 8 GB +
  64 GB: about 60 GB; 32 GB + 64 GB: about 85 GB). Bigger models run too: tierlm keeps the parts they use least on
  an SSD and reads them as needed, more slowly ([the SSD tier](#models-bigger-than-your-ram-the-ssd-tier)). Small
  models that fit in the GPU run with less RAM.
- **Disk space** for the models you download (1 to 60 GB each) plus about 1 GB for tierlm.
- **Optional: a GPU** for much faster replies: NVIDIA GeForce, Intel Arc (including the built-in Arc graphics in
  Core Ultra laptops) or AMD Radeon. Which download has your card's engine is in step 1. Without a GPU, tierlm runs on the CPU, which is slower but works.
- Keep your **graphics driver up to date**; Vulkan support comes with it.

On Linux, or to build it yourself, see [BUILD.md](BUILD.md).

## Step 1: Download tierlm

1. Go to the [Releases page](https://github.com/EHTi-Chad/tierlm/releases).
2. Pick the download for your graphics card:
   - **NVIDIA GeForce RTX 20, 30, 40 or 50:** `tierlm-<version>-windows.zip` of the newest release. Since 0.9.13 it has
     tierlm's own new engine for the models it runs, and ggml's CUDA engine for the rest.
   - **AMD Radeon RX 6000, 7000 or 9000, or Ryzen AI Max:** `tierlm-0.9.12-windows-rocm.zip` (about 1 GB, beta) from
     [release 0.9.12](https://github.com/EHTi-Chad/tierlm/releases/tag/v0.9.12), with AMD's ROCm engine.
   - **Intel Arc, an older AMD card, an older NVIDIA card (GTX, Tesla V100), or no graphics card:**
     `tierlm-0.9.12-windows-lite.zip` (about 20 MB) from the same 0.9.12 page, with the Vulkan engine.

   0.9.13 is for NVIDIA RTX cards only: AMD follows once the new engine has run right on a real AMD card.
3. Right-click the zip, choose **Extract All...**, and extract it somewhere simple, such as `C:\tierlm`.

## Step 2: Download the model

1. Open [bartowski/OLMoE-1B-7B-0924-Instruct-GGUF](https://huggingface.co/bartowski/OLMoE-1B-7B-0924-Instruct-GGUF/tree/main)
   on Hugging Face.
2. Download **`OLMoE-1B-7B-0924-Instruct-Q4_K_M.gguf`** (about 4.2 GB).
3. Move it into the **`models`** folder inside your tierlm folder, for example
   `C:\tierlm\models\OLMoE-1B-7B-0924-Instruct-Q4_K_M.gguf`. If you already keep models somewhere else
   (LM Studio's folder, say), leave it there: you can point tierlm at that folder in step 4.
4. Big models often come as **several files**, named like `...-00001-of-00003.gguf`, `...-00002-of-00003.gguf`.
   Download **all** of them into the same folder. tierlm shows them as one model ("3 files") and loads them
   together.

Already running tierlm? **Get models…** (setup screen, GGUF models) searches Hugging Face for you: it shows each
model's files with how they'd fit this PC (all in VRAM, part in RAM, or with the SSD tier), greys out the kinds of
model this version doesn't run yet, and downloads the one you pick, with its vision file if it has one, into the
models folder shown on the setup screen (since 0.9.12; tierlm's own `models` folder if none is chosen). tierlm's own
folder is always listed too, even when you browse another one (LM Studio's, say). Downloads continue where they left off if stopped, and are checked against Hugging Face's checksums.
**Open in its own window** gives it a browser window of its own.

Since 0.9.10 downloads are laid out by publisher and model, with each model's extra files in folders of their own:

```
models
└── unsloth                          the publisher
    └── Qwen4-35B-A3B                the model (the repo's name without "-GGUF")
        ├── UD-Q4_K_XL\              a quant split into parts, in its own folder as the repo has it
        ├── Qwen4-35B-A3B-Q8_0.gguf  a quant in one file
        ├── MTP\                     draft files (mtp-...gguf), for speculative decoding
        ├── DFlash2\                 a DFlash 2 drafter (config.json and model.safetensors), 0.9.11
        └── mmproj\                  vision files (mmproj-...gguf)
```

It's a good layout for files you add yourself too. tierlm finds a model's vision file and draft file in its own
folder, the folders above it, and their `mmproj` and `MTP` folders, so one copy serves every quant of that model.
Away from the model's own folder, the file's name must be for that model (sharing its first letters, as
`mtp-Qwen4-35B-A3B-Q8_0.gguf` does `Qwen4-35B-A3B-UD-Q4_K_XL`), or say only its precision (`mmproj-F16.gguf`) and
sit in the folder just above the quant's. Keep a fine-tune in a model folder of its own, so it doesn't share the
base model's draft file. A separate draft file is used over a model's built-in one (a newer one comes that way:
Qwen4-35B-A3B's of Dec 7); `TIERLM_MTP_FILE=0` keeps the built-in one.

**DFlash 2 drafters (0.9.11).** A drafter is a small separate model that guesses up to 7 words in one go, for
speculative decoding (Qwen4-35B-A3B's: RadixArk's, 790 MB, Apache 2.0). tierlm uses one in a folder with "dflash" in
its name (`DFlash2`) next to the model's folder, or next to its quant's folder, holding the drafter's `config.json`
and `model.safetensors` as Hugging Face has them. For a Qwen4-35B-A3B without one, the setup screen has a button,
**Download the DFlash 2 drafter**, that puts it there. `TIERLM_DFLASH=0`: never use one; `TIERLM_DFLASH=<folder>`:
that one.

## Step 3: Start it

1. Double-click **`start-tierlm.bat`**.
2. The first time, Windows may show **"Windows protected your PC"**. tierlm isn't signed with a paid
   certificate, so Windows doesn't recognise it yet. Click **More info**, then **Run anyway**. (If you want to
   check the download first, compare its SHA-256 with the `.sha256` file on the Releases page.)
3. A black window opens. Leave it open while you use tierlm: it **is** tierlm.
4. Your browser opens **http://127.0.0.1:8040** automatically. If it doesn't, open that address yourself.
5. If Windows Firewall asks about network access, you can click **Cancel**: tierlm only listens on your own
   computer.

## Step 4: Choose your model

New to it? **New here? Get started** (top right of the setup screen, since 0.9.12) walks you through this step and
the next in six short steps, and suggests a first model for your PC. It opens by itself the first time.

Using an AI assistant (Claude, Codex, Copilot...)? The [tierlm-setup skill](../skills/tierlm-setup/SKILL.md) teaches it
to walk you through installing and setting up tierlm, and to help with common problems.

The setup screen shows:

1. **Detected hardware**: every GPU tierlm found, plus the CPU, with free memory. You don't choose: tierlm
   uses the GPU if the model fits there (a dedicated GPU first, then integrated graphics), otherwise the CPU,
   and marks it **Will be used**. Below them, a **VRAM** bar shows how the GPU's memory will be used: the
   **model**, its **context** (the KV cache, which grows with the context length you choose), the engine's
   **working memory**, what **other programs** already use, and what's left **free**. If the model doesn't all
   fit, a **System RAM** bar shows the part that goes there. If other programs are using a lot of VRAM (another
   tierlm window, LM Studio, a game), tierlm says so: close them and click **Rescan**. Integrated
   graphics, such as Intel Arc in a laptop, are labelled **Shares system RAM**: they work well, but use the
   computer's normal memory.
2. **GGUF models**: the `.gguf` files in your models folder and its subfolders. Supported ones can be
   selected; others say why they can't be used yet. The **⋯** menu at the top right lets you:
   - **Choose models folder…**: point tierlm at a folder where your models already are. If you use LM Studio,
     tierlm offers its folder directly.
   - **Include subfolders**: on by default.
   - **Find GGUF models on Hugging Face**: opens Hugging Face in your browser.
3. **Settings**: **context length** (how much of the conversation the model remembers; longer uses more
   memory), **context memory precision** (16-bit normally; **8-bit** halves the context's memory with practically
   the same quality, which can let more of the model fit in VRAM; 5-bit takes a third and 4-bit a quarter, at some cost in quality) and
   **CPU threads** (on a processor with faster and slower cores, Intel's P-cores and E-cores or AMD's X3D chips
   with V-Cache on one CCD, **Fast cores first** keeps the threads on the fast ones, one each: off unless chosen;
   try it both ways), and **Speculative decoding** for models that include a draft layer (most Qwen3.5 / 3.6 / 3.8
   files, or with a matching `mtp-*.gguf` file in the same folder; the model card says "Speculative decoding"): the
   draft layer guesses a few words ahead and the model checks them all at once, for faster replies with the same
   answers. It's on by default when available; the chat shows how many tokens each check produced. Since 0.9.0 it
   also works for mixture-of-experts models with no draft layer when part of their experts are in RAM: the guesses
   come from the experts in VRAM (see the [FAQ](FAQ.md)). With a DFlash 2 drafter next to the model (0.9.11),
   **Guesses from** chooses the drafter or the MTP draft layer: the drafter, at 4 guesses a check, is fastest when
   the model fits in VRAM (Qwen4-35B-A3B on an RTX 5090: about 350 tok/s on code, against about 280 with the draft
   layer); with experts in RAM each extra guess costs more, so try both. **Advanced** has more: flash attention, prompt batch size,
   active experts per token, a seed for repeatable replies, how to split a model that doesn't fit in VRAM,
   **Keep the busiest experts in VRAM** (off by default; see the [FAQ](FAQ.md)), a **VRAM limit**, and **Force CPU**.
   Or click **Find the fastest settings** and let tierlm measure what's fastest on your PC.

Click **Load and start chatting**. A bar shows the loading progress; big models take a minute or so, and the
first time on a GPU it can take a little longer while the graphics driver prepares itself.

**Find the fastest settings** (next to it) does the experimenting for you: it loads the model and measures the
settings that change speed on your PC (how to split the model, CPU threads, and speculative decoding with 1 to 4
guesses), shows each result as it goes, then keeps the fastest and saves it for that model. It takes about a
minute, and much longer for models far bigger than VRAM (half an hour or more: it loads the model once per way of
splitting it). **Once per model is enough**: every later load uses what it found. Run it again after a tierlm update,
a change to the PC (graphics card, RAM), another quant of the model, or a much different context length (see the
[FAQ](FAQ.md)). Click **Start chatting** when it's done. tierlm remembers the folder, and your settings for each
model, in `tierlm-settings.json`. **Change setup** (top right) brings this screen back. **Eject**, next to it,
unloads the model (and the embedding model) and frees their VRAM and RAM, for when a game or another app needs the GPU.
tierlm can also do this by itself: **Settings**, **Put the model away** (Never unless you choose a time) ejects it after
that long with nothing to do, and the next message (from the page or an app) loads it again with the same settings.

**Changing the context length while chatting:** **Change length…** under the Context card has a slider (and a box for any
number). While you move it, it shows how much more (or less) VRAM and RAM the cache would take and whether it applies
right away or needs a reload: right away when there's the free memory where the cache is now, a reload when there
isn't (part of the model would then move to RAM). **Apply** changes it in about a second; the conversation is kept.
On the setup screen, **Context length** now has more steps (12K, 24K, 48K, 96K...) and **Custom…** for any length.

## Step 5: Chat

Type a message and press **Enter**, or click one of the suggestion buttons. The reply streams in word by word.

**The side menu** on the left: click an icon to open its section, click it again (or the arrow at the bottom) to
fold the menu away and give the chat more room.

- **Settings**: **Temperature** (how adventurous replies are: 0 always picks the most likely word), **Repeat
  penalty**, **Max reply** (the default, **No limit**, lets the model finish; thinking models such as Qwen3.x often
  use thousands of tokens before they answer), **Max thinking** (0.9.10; for models that think: the most tokens a
  reply may think before it answers, from 4K to 32K, so a simple task can't take 60K tokens of thinking; at the limit
  the thinking ends at the end of its line and the model answers; **No limit** is the default), **Speculative decoding** on or off and guesses per check (when the
  draft layer is loaded), **Prompt lookup** (faster replies when the model repeats text from the conversation, such
  as a file it's rewriting; Automatic suits most PCs), the **Workspace** (below), and a **System prompt**:
  instructions the model follows in every reply.
- **API**: the addresses for other apps, the **Allow other devices** switch and the API key (see below).
- **Console**: what the engine is doing, as in its black window: loading, where each part went, every request
  and its speed. **Verbose** adds the graphics driver's and ggml's own messages. **Copy log** helps with bug reports.
  **Expand** shows it full size in place of the chat; **Back to chat** returns.
- **Model info**: the model, where each part of it lives, and the hot experts: how many are in VRAM and the share of
  the expert work they did (**Forget** resets what tierlm has learned).
- **Chats**: your past chats and system-prompt presets. Each chat is saved as a folder in `chats` next to tierlm
  (for example `C:\tierlm\chats\2026-11-03 Backup plan (mw0rkoej)`), with `chat.md`, the conversation as a
  readable file you can open in Notepad, VS Code or Obsidian, and the files you attached. **Open the chats folder**
  shows them in Explorer. (Opened from another device, the page keeps its chats in that browser instead.)
  **Select…** deletes several at once: tick them (or **All**), then **Delete**.
- **Benchmark**: **Open the full benchmark** opens a page of its own (`/bench`) that tests the loaded model on this
  PC, in under a minute for a model all in VRAM to 10 minutes or more for a big one mostly in RAM: prompt reading
  at 512 to 32K tokens (from scratch, and again with the prompt cached), the time to the first word, writing speed
  for replies of 256 and 2K tokens (8K and 16K with **Long replies**) and after a long context, guessing ahead on and
  off, with charts; **Several at once** (with **Connections** set above 1 in **Change setup**) starts 1, 2, 4…
  512-token replies together, up to the Connections setting, and shows the total writing speed, each reply's speed
  and the time to the first word (guessing ahead is off for that test, as it is whenever several replies are writing); and
  30 fixed questions from public
  benchmarks: 10 maths (GSM8K), 10 knowledge (MMLU and ARC-Challenge), 5 code (HumanEval, written in JavaScript and
  run against its tests in the page) and 5 instructions to follow (IFEval). The questions are the same every run, at
  temperature 0 with thinking off, so runs compare across models, quantizations and PCs; every run is kept on this PC
  (the newest 200) in a table, with copy buttons (one line, Markdown, JSON). 30 questions are a quick check (a few
  points either way), not a leaderboard. **Run the quick check** still measures speed alone in about 10 seconds.
- **Copy specs** (in **Model info**, and next to a benchmark result): copies everything people ask for when you post
  a speed: this PC (CPU, RAM, GPU and VRAM, driver and CUDA versions), the model, its quantization and file size, what
  went in VRAM, RAM and on the SSD, the settings, and the latest benchmark and chat speeds with the prompt and reply
  lengths behind them. **Copy one line** for chats, **Copy table (Markdown)** for Reddit, GitHub and forums,
  **Copy JSON** for bug reports.

**Speed and Context** sit at the top of the menu: **Speed** (tokens per second; a token is roughly ¾ of a word) with
a chart of speed as the conversation grows and, since 0.9.11, the chat's **Max Prefill** (its fastest prompt reading,
from prompts of 256 new tokens or more) and **Max Decode** (its fastest writing over 32 tokens in a row; a reply's own
speed is its average, which a slow start or a hard stretch pulls down), kept with the chat and added to the summary
line, and **Context** (how much of the model's memory of this conversation is
used; **New chat** clears it). With the menu collapsed, the icon strip still shows the speed and a small context bar
(click it to open the menu). **Model info** has **Memory right now** (what's in VRAM and RAM) and, for
mixture-of-experts models, **Which experts are working**. That map has a **?** that explains it: each row is a layer, each square one of its experts, brighter means picked
more often and a flash means picked for the word just written. In **Sorted** view each row shows its busiest experts
first, and the strip on the left shows whether that layer's experts are in VRAM or RAM. **⤢** opens it full size.

The **Auto / Light / Dark** switch at the top chooses the theme; Auto follows Windows. **Stop** ends a reply early.

### The workspace: let the model work on a project folder

In **Settings**, **Workspace** → **Choose…** (or **+** → **Work in a folder…**) picks a folder (a project, say) for
the chat you're in. Each chat keeps its own folder: switching chats switches to it, a new chat starts without one, and
the **+** menu lists your recent folders for one click. The folder is saved with the chat (and named in its `chat.md`). The model can then **list, read and search** the files in that folder, and **suggest changes**: each one
shows in the chat as a diff (red lines removed, green lines added) with **Apply change** and **Skip**, and nothing is
written until you click Apply. If the file changed in the meantime, the change isn't made. Each step the model takes
shows as a small card in the chat; the model keeps going after each one until it has answered. A model that reads
images (Qwen3.5 / 3.6 / Qwen4 with their vision file) can also **look at the pictures** in the folder, a reference
image or a screenshot, without you attaching them (0.9.9).

**Adding to what it's doing (0.9.9).** While the model works, the **Send** button reads **Add**: a message sent then
shows at once, marked as waiting, and the model gets it at its next step (with the results of the tools it asked
for), or as your next message when its reply ends, without stopping it. "Use the other library", "the file is in
src/", "stop and explain first": it changes course from there. **Stop** still stops it at once; a waiting message
is then sent as the next one.

When the model proposes a change, the **preview** opens beside the chat: the whole file before and after, side by
side, with **Apply change** and **Skip** at the top (long unchanged parts fold away; click them to show them). The
chat moves to the left while the preview is open, and back to the middle when you close its last tab. The preview also
opens for: a file name in a step card (click it), an attached file's chip, and **Open** on a block of code in a reply.
Code is shown with line numbers and colour, Markdown rendered, images as images, and HTML as a working page
(**Source** shows the code). A page's scripts run, so animations, Three.js scenes and games work, but the page is walled
off from tierlm and can load only public code libraries (Three.js, GSAP, web fonts and the like), nothing from your
PC. **Run page scripts** in the preview's header turns that off: pages are then only drawn. When a running page has
errors (a crash, a script that wouldn't load), the preview's header says how many; click it to see them, or **Ask the
model to fix** to send them to the model (0.9.9). Drag the bar between chat and preview to resize them.

**Running commands (0.9.9).** With **Let the model ask to run commands** on (under Workspace in Settings; on by
default), the model can ask to run a command in the folder: tests, a build, a script. The card shows the exact command
with **Run**, **Always allow** (run it, and run that exact command again in this chat without asking) and **Skip**;
nothing runs until you choose. The command runs in the folder (cmd.exe on Windows), its output and exit code go back
to the model, and it is stopped after 5 minutes unless the model asks for longer (at most 30). It can't be typed into,
so a command that waits for input gets none. `TIERLM_RUN_COMMANDS=0` turns this off on the computer.

**The sandbox** (**Keep commands in the workspace**, on by default): on Windows a command runs at low integrity, the
level Edge and Chrome give their tabs, and the workspace folder is marked writable at that level, so Windows itself
stops it writing anywhere else: your profile, Program Files, other folders, most of the registry. Everywhere, the
places programs install into and keep caches in point into a `.tierlm` folder in the workspace, so `pip install`
(as a user package there), `npm install -g`, caches and temp files land in the workspace and nowhere else, and what's
installed there runs by name. A command can still read files elsewhere and use the network (installs need it). On
Linux and macOS only the second part applies. Turn it off for a command that has to change your system, or with
`TIERLM_COMMAND_SANDBOX=0`. Files moved into the workspace from elsewhere may keep their old permissions and give
"Access is denied" to a sandboxed command: copy them in instead.

A command that installs or downloads software (`pip install`, `npm install`, `npx`, `winget`, `curl` and the like)
says so on its card: antivirus may scan it, slow it down or block it, and company security tools may flag a program
that starts installs (tierlm isn't code-signed yet). Run those only when you trust where they come from.

**Screenshots of its pages (0.9.9).** A model that reads images can open a web page it made in the folder in a
hidden Microsoft Edge (or Chrome), let it run for a couple of seconds, look at a screenshot of it, with anything the page
wrote to the console, and fix what's wrong, on its own. Each one shows as a card with the picture. Edge comes with
Windows; it runs with a throwaway profile of its own, so it never touches your browser's. **Let the model screenshot
its pages** (under Workspace in Settings; on by default) turns it off, and `TIERLM_SCREENSHOTS=0` on the computer.

**Letting it carry on (0.9.10).** A change card has **Apply all in this chat** and a command card **Run all in this
chat**: from then on that chat's changes are written, or its commands run, without stopping for each one (commands
that install or download still ask). The chips above the message box say so; click a chip's **×** to go back to
asking. One reply may take 25 rounds of tool use before the model stops and waits for you; **Tool rounds per
reply** (under Workspace in Settings, 0.9.10.1) sets 50, 100 or no limit.

**When it's waiting for you (0.9.10).** A card that needs your click glows and its buttons flash, the status at the
top reads **waiting for you**, and a message you send meanwhile says what it's waiting on, so a stopped model doesn't
look like a busy one. While it works, a line under the reply says what it's doing (reading your message, thinking,
writing) with a timer from when you sent the message, the tokens so far and their speed.

Without commands, the model can't run anything, and it can't read or write outside the folder. The workspace only works from the tierlm
page on the computer running tierlm, not from other devices, so nobody on your network can reach your files through
it. It works best with models that are good at tools: Qwen3.5 / 3.6, Qwen3-Coder, gpt-oss.

### Attaching files and folders: the **+** button

The **+** under the message box adds things to your message. **Attach files** puts the text of one or more text or
code files into your message (up to 2 MB each); you can also drag files onto the chat or paste them into the box.
Images (PNG, JPEG, GIF, BMP, WebP; a pasted screenshot too) go with the message as images, for models that read
them (below). **Work in a folder…** turns the workspace on or off. What's attached shows as chips above the box, each
with an ✕ to remove it. PDFs and Word files aren't supported yet.

### Reading images

Qwen3.5 and 3.6 models read images: screenshots, photos, scanned and handwritten documents. They need their
**vision file**, a `mmproj-….gguf` downloaded with the model (LM Studio and Hugging Face put it in the same folder,
for example `Qwen3.5-9B-Q4_K_M.gguf` and `mmproj-Qwen3.5-9B-F16.gguf`). tierlm loads it with the model when it's
there; **Model info** then says **Reads images: yes**. Attach an image with **+**, drag it onto the chat or paste
it, and ask about it. Each image becomes "image words" (one per 32 x 32 pixels), which take that much context;
**Image detail** in Settings sets the most per image (bigger images are scaled down): **High** (2,048, for
scanned pages and small text), **Medium** (1,024) or **Low** (512, quickest). **Automatic** is High when a GPU reads
images and Medium when only the CPU does. The image reader goes on the GPU when there's room next to the model;
when the model fills the GPU, its weights stay in RAM and the GPU still does the heavy work if it has a little room
(Model info: **Reads images: yes, on CPU + …**), else the CPU reads images, which takes much longer (about a
minute for a full-size screenshot on a laptop). The image is kept with the chat (in its `files` folder, and shown in
`chat.md`). Apps send images through the API as OpenAI's do ([API](API.md#images)).

### Several people or apps at once: Connections

By default tierlm writes one reply at a time and other requests wait in line. With **Connections** (under
**Advanced** on the setup screen) set to more than one, it writes that many at once: each connection gets its own
context of the length you chose (so the context part of the memory bars grows with each), and every running reply
advances in the same step, so the total speed goes up while each reply gets a bit slower. Requests beyond that wait
in line; the top bar shows how many connections are busy. Speculative decoding works while one reply is writing, and turns off while several are (since 0.9.3).

**Find the fastest settings** measures it when Connections is more than one: 1, 2, 4… replies at once, and
recommends the most that keeps every reply at or above **Slowest speed per reply** (5 tok/s unless you change it).
It loads the model with that recommendation, and you can choose differently.

### Models bigger than your RAM: the SSD tier

When a model doesn't fit in VRAM and RAM together, tierlm keeps the parts used least on a drive and reads them as
each word needs them: in a mixture-of-experts model, the experts the router rarely picks (each word reads only the
few it picks, and Windows keeps the recently read ones in spare RAM, so busy experts are read once). It happens by
itself: the setup screen's bars show an **SSD** part, and **Model info** shows how much of the model is on the drive.

**SSD tier: where the part that doesn't fit in RAM goes** (setup screen, Settings) picks the drive. Pick your fastest
one, an NVMe SSD if you have one: tierlm copies just those parts there once (to a `tierlm-ssd` folder on it) and
reads them from the copy from then on. **The model's own drive** reads them straight from the model file instead.

Any size of model runs this way, but replies are much slower than all in RAM: the drive's speed decides. The answers
are exactly the same as with everything in RAM.

### Two models at once: an embedding model

Search, document comparison and retrieval (RAG) tools need an **embedding model**: a small model that turns a text
into a list of numbers, so similar texts get similar numbers. tierlm can keep one loaded next to the chat model, as
LM Studio does. In the side menu open **Model info**: **Download nomic-embed-text (146 MB)** fetches
**nomic-embed-text-v1.5** (Q8_0, Apache 2.0) from Nomic's own Hugging Face page into your models folder, checks it
against Hugging Face's SHA-256 and loads it. Or put any GGUF embedding model in the models folder and choose it under
**Embedding model**. If you have LM Studio, the one built into it
("text-embedding-nomic-embed-text-v1.5") is listed there too, marked **built into LM Studio**, with nothing to download.
tierlm remembers your choice and loads it again next time. Apps reach it at `/v1/embeddings` on the same address as the chat model ([API](API.md#post-v1embeddings)).

## Step 6: Stop it

Close the black tierlm window, or press **Ctrl+C** in it.

## Without the browser

To use tierlm from another app (Open WebUI, SillyTavern, a coding agent) with no page or browser open, start it from
`start-tierlm-console.bat` instead: edit the model and its settings at the top of the file, then double-click it.
Every option, a step by step with Qwen3.8 Flash-Next, and how to connect common apps: **[CONSOLE.md](CONSOLE.md)**.

## Connect other apps

tierlm speaks the same API as OpenAI, so apps made for OpenAI (or for LM Studio and Ollama) can use the model
you've loaded. The quickest way: in the chat's side menu, open **API** and use **Set up an app**: pick the app
(opencode, Open WebUI, Continue, Cline or a Python script) and where it runs, and tierlm writes the settings for the
model you've loaded, with its name, context length and the right address, ready to copy (for opencode, also as a
PowerShell command that saves the file). The details for each app follow. On the setup screen (**Change setup**, top right, from the chat), scroll to **Connect other
apps**: it shows the address to give them, the **Allow other devices** switch, and the **API key**.

- **Apps on this computer** use `http://127.0.0.1:8040/v1` as the base URL, and any text as the API key unless
  you've set one.
- **Other computers and phones** need **Allow other devices** on, then use the second address shown, such as
  `http://192.168.1.20:8040/v1`. If Windows asks whether to let tierlm through the firewall, choose **Private
  networks**. Set an API key, or anyone on your network can use your GPU.

**Open WebUI.** In Open WebUI, open **Admin Panel → Settings → Connections**, add an **OpenAI API** connection with
URL `http://host.docker.internal:8040/v1` if Open WebUI runs in Docker on this computer (turn on **Allow other
devices**: Docker's traffic doesn't count as this computer), or tierlm's network address if it runs elsewhere,
and the API key if you set one. tierlm's models appear in Open WebUI's model list; picking one that isn't loaded
loads it. (In the Open WebUI desktop app, the **Connections** list on the left is for other Open WebUI servers, not
for tierlm: choose **Get Started** to run Open WebUI on this computer, then add tierlm in its Admin Panel as above.)

**opencode (coding agent).** Install it with `npm install -g opencode-ai` (needs Node.js), then save this as
`opencode.json` in `%USERPROFILE%\.config\opencode\` (on Linux, `~/.config/opencode/`):

```json
{
  "$schema": "https://opencode.ai/config.json",
  "provider": {
    "tierlm": {
      "npm": "@ai-sdk/openai-compatible",
      "name": "tierlm",
      "options": { "baseURL": "http://127.0.0.1:8040/v1", "timeout": false },
      "models": {
        "qwen3.6": {
          "name": "Qwen3.6 (tierlm)",
          "tool_call": true,
          "reasoning": true,
          "limit": { "context": 32768, "output": 8192 }
        }
      }
    }
  },
  "model": "tierlm/qwen3.6"
}
```

Start `opencode` in your project folder. The model name can be anything that isn't a file in tierlm's models
folder: tierlm then uses the model that's loaded. Set `context` to the context you load the model with, at least
32K: opencode's instructions and tools are about 11,000 tokens. The first message of a session reads them (after
a short request that names the session), so it takes longer; later messages reuse them from tierlm's cache.
`"timeout": false` stops opencode from giving up while a long prompt is read on a slower PC. For tierlm on
another computer, turn on **Allow other devices** there and use its network address in `baseURL`. Cline and
Continue's agent mode work the same way, through their OpenAI-compatible provider.

**Continue (VS Code / JetBrains).** Add a model to Continue's `config.yaml`:

```yaml
models:
  - name: tierlm
    provider: openai
    model: any            # the model loaded in tierlm
    apiBase: http://127.0.0.1:8040/v1
    apiKey: none          # or your tierlm API key
```

**Cursor.** Cursor sends requests for custom models from its own servers, so it can't reach `127.0.0.1`: tierlm
needs a public HTTPS address from a tunnel, such as Cloudflare's `cloudflared tunnel --url http://localhost:8040`.
Turn on **Allow other devices** and **set an API key** first (anyone who finds the tunnel's address could
otherwise use your GPU). In Cursor's **Settings → Models**, enter the API key, set **Override OpenAI Base URL**
to the tunnel's address plus `/v1`, and add the model name.

Details: [API.md](API.md#openai-compatible-api).

## Supported models

tierlm reads the architecture from the file. The setup screen marks each model as supported or says why not.

| Family | GGUF architecture | Examples | Status |
|---|---|---|---|
| OLMoE | `olmoe` | OLMoE-1B-7B-0924-Instruct | Tested on real hardware |
| Qwen3 | `qwen3` | Qwen3-0.6B ... Qwen3-32B | Tested: Qwen3-0.6B |
| Qwen3 MoE | `qwen3moe` | Qwen3-30B-A3B, Qwen3-235B-A22B | Tested: Qwen3-30B-A3B Q3_K_M on an RTX 3070 laptop |
| Qwen2 / 2.5 | `qwen2` | Qwen2.5-7B-Instruct, Qwen2.5-Coder | Model math verified, real-model test pending |
| Llama 3 / 3.1 / 3.2 / 3.3 | `llama` | Llama-3.2-3B-Instruct, Llama-3.1-8B-Instruct | Tested: Llama-3.2-1B |
| Llama 2, Mistral 7B, Mixtral, TinyLlama | `llama` | Mistral-7B-Instruct, Mixtral-8x7B | Tested: TinyLlama-1.1B; Mistral and Mixtral math verified |
| Qwen3.5 / 3.6 / 3.8 dense (hybrid) | `qwen35` | Qwen3.8-27B, Qwen3.5-9B | Tested: Qwen3.6-27B on an RTX 3070 laptop, with speculative decoding |
| Qwen3.5 / 3.6 MoE (hybrid) | `qwen35moe` | Qwen3.6-35B-A3B, Qwen3.5-122B-A10B | Tested: Qwen3.6-35B-A3B Q8_0 on an RTX 5090 |
| Qwen3-Next (hybrid MoE) | `qwen3next` | Qwen3-Coder-Next-80B-A3B, Qwen3-Next-80B-A3B | Model math verified, real-model test pending |
| gpt-oss | `gpt-oss` | gpt-oss-20b, gpt-oss-120b, HyperNova-60B | Tested: gpt-oss-20b and gpt-oss-120b on an RTX 5090 |
| Embedding models: BERT-style | `bert` | bge-small/base/large, all-MiniLM-L6-v2, e5 | Loaded as the embedding model; model math and tokenizer verified, real-model test pending |
| Embedding models: Nomic | `nomic-bert` | nomic-embed-text v1, v1.5 | Loaded as the embedding model; model math and tokenizer verified, real-model test pending |
| DeepSeek V3 / R1 / V3.1, Kimi K2 / K2.5 / K2.6, Moonlight, DeepSeek V2 / V2-Lite | `deepseek2` | DeepSeek-V3-0324, DeepSeek-R1, Kimi-K2-Instruct, Moonlight-16B-A3B, DeepSeek-V2-Lite | Early. Model math checked against Hugging Face's own code (latent attention, grouped routing, YaRN); tokenizers (DeepSeek V3, Kimi K2) checked against Hugging Face's tokenizers; tested on the real Moonlight-16B-A3B Instruct Q4_K_M (right answers in English and Chinese, code; about 300 tok/s on an RTX 5090). The big ones need the SSD tier |
| DeepSeek V4 Flash | `deepseek4` | DeepSeek-V4-Flash | Early (since 0.9.0). Model math checked against Hugging Face's own code (hyper-connections, sliding-window and compressed attention with its indexer, hash-routed first layers), on the CPU and on CUDA; tested on Unsloth's real UD-IQ3_XXS (about 96 GB) on an RTX 5090 with 64 GB RAM and the SSD tier: 9.6 to 10.8 tok/s in chats. Tool calls in its own format aren't read yet |
| Qwen4-35B-A3B | `qwen4exp` | Qwen4-35B-A3B (256 experts, 8 active and one shared) | New in 0.9.8. Unsloth's files with the model's MTP draft file and vision file; its own chat format (reasoning effort off, low, high or extra high; tool calls), checked against the template in the files. UD-Q8_K_XL on an RTX 5090 with 64 GB RAM |
| Qwen3.8 Flash-Next | `qwen4exp` | Qwen3.8-Flash-Next (512 experts, 10 active) | Model math checked against Hugging Face's own code, including its hyper-connections, the n-gram embedding on layer 1 and its sparse attention past 2,048 tokens, and against llama.cpp; tested on the real model (Q4_K_M, 120 GB): 37 tok/s on an RTX 5090 with 64 GB RAM and the SSD tier. Its draft file (Unsloth's `mtp-...-shared-Q8_0.gguf`, in the same folder) is used for speculative decoding since 0.8.5: UD-IQ3_XXS on the same PC at 84 tok/s with 4 guesses (62 without). Text only for now (its vision file isn't used yet). Its 35 GB n-gram table is the first thing the SSD tier moves to the SSD; the rows each step needs are asked for all at once |
| NVIDIA Nemotron 3.5 (Mamba-2, LatentMoE) | `nemotron_h_moe` | Nemotron-3.5-Bolt-74B-A9B | Tested: Bolt 74B-A9B on an RTX 5090, all in VRAM and with its experts in RAM; images not yet |
| Gemma 3 (text) | `gemma3` | gemma-3-1b-it ... gemma-3-27b-it | New in 0.9.1. Model math checked against Hugging Face's own code (sliding-window layers with their own RoPE base, scaled full layers, GELU, the norms after attention and after the MLP); tested on the real gemma-3-12b-it Q4_K_M on an RTX 5090 (right answers, code, a 2,700-token prompt). Images not yet (its vision file isn't read) |
| Gemma 4 (text) | `gemma4` | gemma-4-E2B-it, gemma-4-E4B-it, gemma-4-26B-A4B-it, gemma-4-31B-it | New in 0.9.1. Model math checked against Hugging Face's own code (wider full-attention heads with keys reused as values and proportional RoPE, the later layers reading an earlier layer's cache, per-layer inputs, the 26B's MLP-beside-experts block), and its chat format with thinking on or off; tested on the real gemma-4-E4B-it Q4_K_M (210-250 tok/s) and gemma-4-26B-A4B-it UD-Q4_K_M (180-190 tok/s) on an RTX 5090: right answers, code, thinking, a 3,300-token prompt. The 31B not yet. Tool calls in Gemma 4's own format (prompts identical to its chat template), tested with both models. Images and audio not yet |
| Inkling 2 (text) | `inkling2_loop`, `inkling2` | Inkling-2-Mini (Unsloth's files and llama.cpp's converter's) | Early (new in 0.9.4). Model math checked against Hugging Face's own code (the loop, attention over the depth, both GGUF layouts, BF16 and NVFP4 experts); tested: Unsloth's Inkling-2-Mini-UD-Q8_K_XL all in VRAM on an RTX 5090, UD-Q4_K_M and UD-IQ3_XXS on an 8 GB RTX 3070 laptop; 8-bit context memory since 0.9.5; images not yet |
| SenseNova-Loop (text) | `sensenova_loop` | SenseNova-Loop-9B (the official GGUF files) | New in 0.9.5. Model math checked against SenseNova's own Hugging Face code (24 layers run twice, each pass with its own context memory; two residual streams mixed by mHC; the MTP draft block); tested: Q8_0 and BF16 on an RTX 5090 and Q4_K_M on an RTX 3070 laptop, all in VRAM, with its built-in guesser. Images not yet (its vision file isn't in the GGUF repo) |
| GLM-4.7-Flash | `deepseek2` | GLM-4.7-Flash | Runs as DeepSeek V2's layout; GLM's own chat format and tool calls since 0.9.4 (checked against Z.ai's templates, not yet with a real file here) |
| Phi, GLM-4.5 / 4.6, MiniMax, ... | various (`glm4moe`, ...) | | Not yet |

A `mmproj-*.gguf` file next to a model is its **vision file**: tierlm loads it with the model so it can read
images (Qwen3.5 / 3.6; see [Reading images](#reading-images)). Checked against Hugging Face's code; tested with Qwen3.5-9B on an RTX 3070 laptop.

The OLMoE file used in this guide is the safe choice to start with.

## Options

`start-tierlm.bat` uses port 8040. To use another port, run it from a command prompt as
`start-tierlm.bat 8050`.

`start-tierlm-with-log.bat` starts tierlm the same way, with more detail in its window and everything the window
shows saved to a file in the `logs` folder: use it when something goes wrong and send that file with your report
([docs/FAQ.md](docs/FAQ.md)).

You can also run the server directly from a command prompt in the tierlm folder. Give it a model to skip the
setup screen:

```bat
tierlm-server.exe models\OLMoE-1B-7B-0924-Instruct-Q4_K_M.gguf --port 8040 -c 4096 -d Vulkan0
```

| Option | Meaning |
|---|---|
| `--port N` | Web page / API port |
| `-c N` | Context length in tokens (default 4096). Smaller uses less memory |
| `-d auto\|cpu\|<device>` | Which device to use: `auto` picks the best GPU, `cpu` forces the CPU, or a name such as `Vulkan0` (`tierlm-devices.exe` lists them) |
| `--models <folder>` | Where to look for models (default: the folder chosen on the setup screen, else `models`) |
| `-t N` | CPU threads |

Other tools in the folder: `tierlm-devices.exe` (shows which GPU tierlm can use), `tierlm-bench.exe` (speed
test), `tierlm-run.exe` (one-off generation in the command prompt). See [TOOLS.md](TOOLS.md).

## Something not working?

See the [FAQ](FAQ.md).
