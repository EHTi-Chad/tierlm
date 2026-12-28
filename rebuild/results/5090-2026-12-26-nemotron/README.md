# Nemotron 3.5 on our engine: Bolt 74B and Super 120B (Dec 26, 2026, RTX 5090 PC)

Claude's measurements, not confirmed by Chad. RTX 5090, Ryzen 9 9950X3D, 64 GB RAM. Files on `G:`: NVIDIA's Bolt 74B-A9B (22 GB; IQ2_XXS experts, NVFP4 Mamba matrices, Q8_0) and
Super-VL 120B-A12B Q4_K_M (70 GB in 2 parts; Q4_K up and IQ4_NL down experts). This PC's own build of `7e27b898` plus this folder's commit.

**What it is:** 88 blocks, each one thing behind one norm: 40 Mamba-2 mixers, 8 attention blocks without positions, 40 blocks of latent experts beside a shared one. A recipe in Qwen4's engine
(`Model::nm`, `engine/families/nemotron`): NemoChonk's latent experts, the shared attention, and new kernels for the Mamba memory. `TIERLM_NM=0`: off. `TIERLM_NM_PREFILL=0`: prompts 16 tokens at a time.

## Right? Against the exact answer (`plain_ref` with `nm_ref.inc`), 294 tokens of an English text, mean KL (worst; same first word)

| Where it lies | Word by word | Whole prompts, 12 lengths from 17 to 290 |
|---|---|---|
| Bolt, all on the card, f16 | 0.0037 (0.055; 96.3%) | 0.0026 (0.019; 91.7%), 0.0011 in an earlier build |
| Bolt, all on the card, q8_0 | 0.0040 (0.057; 96.6%) | 0.0014 (0.005; 91.7%) |
| Bolt, 12 GB of VRAM and RAM, experts following | 0.0044 (0.101; 96.3%) | 0.0025 (0.019; 91.7%) |
| Super, VRAM and RAM | 0.0038 (0.062; 94.9%) | 0.0048 (0.020; 100%) |
| Super, VRAM, a RAM pool of 14.7 GB (4,728 of 12,547 experts outside VRAM) and the SSD | 0.0039 (0.039; 94.9%) | 0.0048 (0.020; 100%), `TIERLM_POOL_PREFILL=1` |

- The exact answers' perplexity: Bolt 9.79, Super 8.54. Bolt's own answer with every product's input rounded to 8 bits: 9.64; the first build was 0.0052 from that and 0.0049 from the exact one.
- The SSD rows imitate a short PC (`TIERLM_TEST_PC_RAM_MB=31000,23000`); the file may have been partly in Windows' memory.
- Bolt, guesses given to it with every third one wrong: 330 made, 133 kept, 197 undone, 200 tokens the same as without. Prompt lookup on a text given twice: 119 of 123 kept, the same 150 tokens in 0.40 s against 1.00.
- Five short chats with Bolt (first build): right, read by Claude. A code hidden in 1,197, 4,592 and 14,370 tokens of our own notes: found by both models. The timed replies' openings read well (not read to the end).

## Speed: 128K, f16, sampling on (temperature 1, top-k 20, top-p .95, min-p .05), no guessing, one start each

| | C++ class | C++ class, again | Essay | Prompts of 1,197 / 4,592 / 14,370 tokens |
|---|---|---|---|---|
| Bolt, all on the card | 150.4 | 150.4 | 150.3 | 3,188 / 3,804 / 3,957 tok/s |
| Super, VRAM and RAM, experts following | 38.2 | 48.1 | 39.4 | 983 / 1,453 / 1,700 |

800 tokens a reply. Super's experts in VRAM did 61, 73 and 63% of the expert work. For comparison, tierlm 0.8.8 on this card: Bolt 137 to 147 tok/s (`README.md`).

**What made it faster** (Bolt, the stage timer on): a word 9.43 to 7.87 ms, from the stream's add and the next norm in one launch of 1,024 threads (1.30 to 0.54 ms) and the Mamba memory, its group norm and the
convolution's inputs in one launch (1.68 to 0.92). A 2,048-token prompt 615 to 485 ms: the router over every token at once (153 to 25 ms). Largest now: experts 222 ms, the Mamba matrices 164.

## Found on the way

- The loader ran Super's draft block (its 89th) as one of the model's own. The distance was 0.0053, small enough to pass; without it 0.0038. Seen only because the log said 89 layers.
- Bolt's shared experts are IQ2_XXS: single products read IQ1 to IQ3 and Q2_0 now.
- Super picks 22 experts a word; the router took 16. It has a build for 24 (`kTopkWide`); the other families keep theirs.
- Blocks with different numbers of experts (Bolt: 240 to 496) can be split between VRAM and RAM now (`place::Input::experts_at`).

**Shared code changed, checked again:** NemoChonk UD-Q8_K_XL, 500 tokens word by word against Dec 22's saved run: 0.0041, 98.4%; ten whole prompts against its own word by word: 0.0074, 100%. Qwen4 NVFP4: five short chats right,
244 to 247 tok/s. **Both compile checks pass:** RTX 20 to 50; the engine for 11 AMD targets and the app for the RX 9070 family.

**Not run:** Super's draft block (not used: a load says so) and its pictures, the chat page, "Find the fastest settings" (it may put experts in VRAM for this family since this commit), Bolt from the SSD, Bolt's speed with experts in RAM, a really short PC,
prompts past 14,370 tokens, any KV type but f16 and q8_0, several connections (refused), other Nemotron files, RTX 20 to 40 and AMD (compiled only), a second start for any speed.

Scripts here: `step.sh`, `lens.sh`, `long.sh` (Bolt), `super.sh`, `cmp.py`; `rebuild/referee/speed_real.py` for the speeds.
