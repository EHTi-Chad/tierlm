**Done on Dec 27, afternoon, but for AMD's compile check: `rebuild/results/5080-2026-12-27-iq3-prompts`. Below: the handover as it was; the switches are now on by default.**

# Handover to the 5080 PC: IQ3 files read prompts slowly (Chad, Dec 27, 2026: "Fix it now")

**Why:** Qwen4 UD-IQ3_XXS on his RTX 3070 laptop reads prompts at 40 to 60 tok/s. Our prompt reader refuses IQ1 to IQ3 and Q2_0 experts; until Dec 25 ggml then read
them in big batches (README: Flash-Next UD-IQ3_XXS 2,201 tok/s on the 5090, a Swift IQ3_XXS 1,347 on an RX 9070 XT); since ggml went, they are read 16 at a time by the replies' code.
These are the files people with 8 GB cards use: 0.9.13 needs this before its release. No ggml.

**Written, switched off, compiled, never run:**

| Switch | What it does |
|---|---|
| `TIERLM_Q4X_PREFILL_IQ=1` | the reader takes these types (`pf_iq_on` in `q4x_engine.cu`; `reader_refuses` in `load.cpp` then keeps its memory). The products had the types already: DeepSeek V4 is read so |
| `TIERLM_Q4X_PREFILL_FIT=1` | fewer tokens at once on a small card, so the reader takes less of it: 512 up to 9 GB, 1,024 up to 13 GB. A guess to start from |
| `TIERLM_Q4X_PREFILL_MAX=n` | tokens at once by hand; wins over both |

**On the 5080 PC, in this order** (its card only after Chad's go there):

1. `git pull` on `rebuild`. Full build, not the quick one (it leaves the IQ types out): `C:\dev\referee\rel.bat`.
2. The model: is Qwen4 UD-IQ3_XXS (two parts, about 28 GB, its DFlash or MTP file beside it) in `C:\tierlm\models` or `C:\dev\models`? Not known here. If not, ask Chad: a download needs his OK. It is
   on the 5090 PC in `G:\Models\unsloth\Qwen4-35B-A3B\UD-IQ3_XXS`.
3. **Right first:** `rebuild/referee/iq3-check.sh MODEL OUTDIR`. At once must be about as near the word-by-word answer as 16 at a time, at every length and size. Not so: find why; nothing is switched on.
   Then all on the card too (`VRAM=0`), if it fits.
4. **Then fast,** as an 8 GB card: `MODELS=C:/tierlm/models python rebuild/referee/small-card.py OUT EXE prompts FILE vram_limit_mb=7150 TIERLM_TEST_PC_RAM_MB=32140,25080 'kv_type="q4_0"'`: with nothing more
   (as now), then with `TIERLM_Q4X_PREFILL_IQ=1` and `TIERLM_Q4X_PREFILL_MAX=` 256, 512, 1024, 2048. Prompt speed at each length, both replies, VRAM left. Again with f16, the project's rule.
   Two starts each, in turns, before choosing. FILE: its path inside MODELS, with forward slashes.
5. **Choose** the size for 8 and 12 GB cards: long prompts much faster, replies no more than a few percent slower. If replies lose more: the reader's memory lent to experts between prompts (`lend_`,
   as `VRAM lent to experts` does for the context memory) is the next thing to write.
6. Switch both on by default (`=0`: off), RTX 30 code too (`old.bat 86`), both compile checks, a big card no slower. Results in `rebuild/results/5080-<date>-iq3-prompts`; STATUS.md; then a new zip, if Chad asks.

NemoChonk refuses the same types in `nc_prefill.inc`: the same change, after this one.

**What to compare with** (5090 as an 8 GB card, q4_0, DFlash, `5090-2026-12-27-small-card`): prompts of 2,601 tokens at 224 to 269 tok/s 16 at a time, code 128 to 135, essay 123 to 126, 494 to 500 MB left.
The 5080's own numbers differ: run "as now" there first.
