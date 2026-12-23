# The new engine (ggml-free)

tierlm is moving to its own engine, written from scratch without ggml (the general-purpose library most local
LLM programs share). The new engine has its own model loading, memory placement and GPU kernels, built for each
model family. For you that means the same answers with fewer steps per word, and speeds closer to what your card
can do.

It's new, so it is **off by default**. The engines tierlm has shipped so far stay available as **Legacy**, and you
can switch back at any time.

## Turning it on

1. On the setup screen, pick the model, then open **Settings**.
2. Under **tierlm's own engine for replies**, set **Engine** to **New engine (ggml-free)**.
3. Click **Load and start chatting**. The choice is saved for that model.

The **Engine** setting only shows up when it can do something:

- your tierlm build includes the new engine (NVIDIA CUDA and AMD ROCm builds), and
- the model's family is one the new engine runs. Today that's **Qwen4** (`qwen4exp`, e.g. Qwen4-35B-A3B). More
  families follow, one at a time.

It also needs **one NVIDIA or AMD card** with the context memory on it, and one connection. Experts can be in RAM or
on the SSD, and every context memory precision works. If a setting rules it out, tierlm uses Legacy for that model
and says why in the console.

## Options for speculative decoding

With the new engine chosen and a draft model available (the model's MTP layer or a DFlash 2 drafter), two more
options appear:

- **Run the draft model on the new engine** (on by default). The small model that guesses the next few words runs
  on the new engine too, so there's no hand-over between engines. Turn it off to run the draft model the legacy way.
- **Check guesses on the graphics card (on-device verification)**. The card now picks every word and decides which
  guesses to keep whatever this says, with the reply's own settings (temperature, top-k, top-p, min-p and the
  penalties), and only the kept words go back to the CPU. The CPU still picks when the settings ask for a top-k above
  1024, when end-of-reply words are banned (the benchmark's fixed-length replies), and while a thinking limit is about
  to close the thinking. The environment variable `TIERLM_Q4X_CARD_SAMPLING=0` turns this off; the setting then
  decides for replies at temperature 0, as before.

## Which engine ran?

**Copy specs** now names the engine, so posted numbers say what produced them, for example
`engine new (ggml-free), DFlash 2 on it` or `engine legacy (token engine)`. The table version has a
**Reply engine** row.

## If something goes wrong

Set **Engine** back to **Legacy** and load the model again. If replies looked wrong or slower with the new engine,
please report it with your Copy specs line.

For scripts: `/api/load` takes `engine_v2`, `engine_v2_drafter` and `engine_v2_accept` (see [API.md](API.md)).
The `TIERLM_ENGINE` environment variable (`2` new, `1` or unset legacy, `0` ggml graph only) overrides the setting.
