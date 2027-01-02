# What has not been tested

Read this before saying something works. `/handoff` keeps it current: a line comes out when a result exists, and a new gap
replaces the older line about the same thing. The change-by-change list up to Dec 28, 2026 is in `rebuild/archive/`.

## Never run at all
- **Muse Glimmer 1.5 (`5080-2027-01-02-muse-glimmer`):** its text past the 2,048-token window against the exact answer; the exact reference itself against another program (it is our own reading of Keyhole's description); the `llama4` word split against the model's own tokenizer; the chat prompt against a run of the file's template; the chat page by hand; any sampling but greedy; q8_0 context memory; a real 8 GB or 16 GB-and-less PC short of RAM (the SSD run's file sat in Windows' cache); AMD; several connections; other files of the family than IQ3_XXS.
- **Nemotron 3 Ultra** (UD-Q2_K_XL): three short questions only. Long prompts and replies, the chat page, sampling, its distance from the exact answer (`5090-2027-01-01-nemotron-ultra`).
- The RAM pool over layers with no expert in VRAM, with any Nemotron but Ultra (Super on a PC short of RAM), and with experts following.
- A Nemotron read through the pool with an SSD folder chosen: no longer copied there (built for NVIDIA and AMD, never run).
- `TIERLM_Q4X_HOST_FAST=1`, a prompt's host work by several threads: compiled only (`5090-2027-01-01-prompts`).
- **Test 6's switches (`5080-2027-01-01-amd-pass`):** `TIERLM_Q4X_SHARED_SPLIT`, `HC_FUSED`, `GDN_MID`, `TIERLM_MBX_CLOCK`, `TIERLM_Q4X_PROBE` ran on an RTX 5080 with AMD's choices, experts held still; never on an AMD card, with experts moving, q8_0, several connections or NVIDIA's own choices. `SHARED_SPLIT` not compiled for AMD or RTX 20 to 40. `TIERLM_FREE_WINDOWS` ran on the 5080 by its switch (`5080-2027-01-01-amd-rocm-read`).
- **AMD's cures of Jan 1 (`5080-2027-01-01-amd-rocm-read`), on by default in the AMD build:** the card kept under Windows' budget (`TIERLM_FREE_WINDOWS`), the recorded-event kick (`TIERLM_AMD_KICK`), copies under 1 MB in the kernels' list (`TIERLM_AMD_COPY_KB`), small copies through page-locked memory (`TIERLM_AMD_STAGE`): ran on the 5080 PC's built-in Radeon (gfx1036) with Qwen4 and six other families, one short chat each, text right; never on an AMD card of its own, where alone the memory cure can show. `GPU_ENABLE_PAL=0` (test 7's start choice 3) starts on the built-in Radeon with the probe; never run with a model.
- **AMD on a card of its own: all but three short benchmarks** of Qwen4 on a user's RX 9070 XT, text not confirmed. Every family ran on a built-in Radeon only (`5090-2027-01-02-amd-igpu`), without matrix units. Never run: test 6's prompt
  switches on a real card, `TIERLM_Q4X_TC=0` on an RX 9070, `GPU_RESOURCE_CACHE_SIZE=64` with a card of its own (on by default now as `TIERLM_AMD_CACHE_MB`: on the 5080 PC's built-in Radeon its log line shows and Qwen4 writes right text with choice 1's and 2's switches, `5080-2027-01-02-amd-test7`; its effect can't show there, and the start file's menu was not clicked through), pictures, long chats, sampling. **Test 6: later long prompts are probably read 16 tokens at a time** (`5090-2027-01-02-amd-speed-hunt`).
- The page's memory figures and the copied line's totals (`Model::vram_now`, `cards_now`): right on one RTX 5080 (`5080-2026-12-30-check-0917`); never seen with several cards, on AMD (whether Windows gives them), without a card, or on Linux.
- **A real RTX 20 or RTX 40 card.** Their code has run only on the 5080 and 5090 (`old-card-test.bat`). The one RTX 40 report is
  a user's 4060 Ti on preview 7.
- Files with no result: Mixtral, Mistral, TinyLlama, Kimi, DeepSeek V2-Lite and V3 (made-up files only), HyperNova, Gemma 4 E2B
  and 31B, BERT-style embedding files, NemoChonk's smaller files (IQ1 to Q4), Qwen4 UD-IQ4_XS and IQ1_S experts.
- Guessing with Qwen3-Next, DeepSeek, Inkling 2 and Gemma (prompt lookup).
- Linux: `mapped_file_posix.cpp` isn't compiled; the emulator tests (`make test`) haven't run since the kernels changed.

## Thin everywhere (true of most families unless `MODELS.md` names a result)
- **Chad's chat page.** Most families have only been run through the API and test tools.
- **KV types other than f16** (Qwen4 and NemoChonk have all five; a few others q8_0).
- **Several connections at once**, and pictures or tool calls in a long chat.
- **Long chats and long prompts** past each family's checked length; exactness past a few thousand tokens.
- **A real small PC:** an 8 GB card and short RAM are mostly made believe on the bigger PCs; a cold SSD never.
- **A second start** for most speeds, and whole replies read by a person (starts and ends were).
- Processors other than the two Zen 5s: Intel P and E cores, AVX2-only (preview 9's start-up fix isn't confirmed on one).

## The work of Dec 28
- **The Dec 29 prompt paths, on by default for Qwen4 on RTX 50 (0.9.16 zip):** the 5090; 256K; any file but NVFP4; a KV type but
  f16; pictures; each path alone; 65,536-token prompts with all six; the before-a-release list. The first, inexact whole-number
  kernel (`TIERLM_Q4X_PREFILL_I8=1`) stays off.
- **The expert map with everything in VRAM:** on only for Qwen4 on RTX 50; empty for other models and cards unless `TIERLM_Q4X_PICKS=1`. NemoChonk's map lacks 30% of its picks, with or without it.
- **The six reply switches, on by default for Qwen4 on RTX 50 (`5090-2026-12-30-default-on`, `5080-2026-12-30-check-0917`):** any card but the 5090 and 5080, C++ through a compiler, more than two chats at once, a KV type but f16 with NVFP4, models but
  Qwen4 NVFP4 and UD-IQ3_XXS, RTX 20 to 40, AMD.
- **The noted VRAM amount kept by KV type (`TIERLM_NOTE_KV`, on):** a real 8 GB card; other families. **300 MB for other programs, and lent experts given back (`TIERLM_LEND_GIVE`, off):** a real 8 GB card, a real program beside it, the 5090, other models, AMD (`5080-2026-12-31-give-back`).
- **Context that can't fit the card is refused (`TIERLM_CTX_CARD`, on):** a real 8 GB card, an AMD card, the SSD tier (`5080-2026-12-31-context-on-card`).
- **Replies' second attention kernel (`TIERLM_Q4X_ATTN_WIDE`, on for NVIDIA; `5080-2026-12-31-long-chat-attention`, `5090-2027-01-01-long-chat-attention`):** a real RTX 20, 30 or 40 (their code ran on the 5090); AMD (off there); several connections with Qwen4; pictures; the chat page; spills on the 5090.
- **A VRAM limit on the page, and a live length change that stays under it (`TIERLM_LIMIT_LIVE`, on; `5080-2026-12-31-vram-limit-bars`):** a real 8 GB card, AMD, several cards or connections, the SSD tier, a drafter.
- **Page-locking by parts and the staging buffers, on by default:** any model but Qwen4 NVFP4; a real 8 or 12 GB card (the
  card was held with `TIERLM_VRAM_MB`); a RAM pool or the SSD tier (the pool keeps its old path); a real refusal by Windows.
- **Experts sent ahead (`TIERLM_Q4X_PREFILL_AHEAD`, on for Qwen4 NVFP4 on `rebuild`, not in 0.9.16):** Chad's own test; the 5090; RTX 20
  to 40; AMD; 256K; a KV type but f16; pictures. Other models (`=1`): UD-Q4_K_M at 8 or 12 GB, other files with mixed types.
- **The evening's reply work (in 0.9.16):** the 5090, the chat page, a KV type but f16, pictures, several connections, Flash-Next
  and Nemotron (they use the wide read too), the sampling fix with NemoChonk and Qwen3.6.
- **0.9.15 as released:** the 5090, the 3070 laptop, the chat page, its start files, NemoChonk with the zip's own program,
  chats past 11,440 tokens. Whether Defender takes it.
- **The 8 GB rule (third version):** any model but three Qwen4 files; q4_0; long chats on a real 8 GB card (short ones at q8_0 are right: `3070-2026-12-29-chad-0.9.16`).
- One sampled pair each was slower with guessing, perhaps luck: Qwen4 UD-Q4_K_XL code, Qwen3.8 Q3_K_S essay, NemoChonk code.

## Not explained
- A check takes about 7.5 ms through the API and about 10.4 in Chad's chat page with the same model.
- GLM-4.7-Flash's wrong answer at 343 tokens, with any reader.
- Why greedy text differs with and without a model's self-guesses.
- Qwen4 NVFP4 at 256K had 2.7 GB of the card free where it once had 7.2; with learned experts its context memory is all taken at load.
