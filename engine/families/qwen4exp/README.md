# engine/families/qwen4exp: the Qwen4 decode step, ggml-free (compartment 4, N1; wave 3 line h)

**Status (Dec 20, night).**
- **Chained MTP guesses:** `Engine::mtp_chain` makes k guesses in one graph. Each guess reads the previous pick on the
  card, gathers its embedding row there, and feeds the block's own copies forward. It is on by default with
  TIERLM_ENGINE=2; TIERLM_Q4X_CHAIN=0 goes back to a guess at a time. A cycle with TIERLM_Q4X_ACCEPT=1 is a draft graph,
  then a check graph that returns only the report, then a 1-token MTP catch-up graph (not yet folded into the next draft
  graph).
- **Draft vocabulary:** set with TIERLM_Q4X_DRAFT_VOCAB=rows; off by default. Chained guesses read a compact copy of the
  head's rows for a shortlist and map picks back to ids on the card. The shortlist starts as the lowest three quarters of
  ids (in byte-level BPE, the earliest merges) and fills with the conversation's tokens. Checks keep the full head.
- **Evidence (emulated):**
  - Chained guesses and their confidences are identical to one at a time (15/15 checks).
  - The draft vocabulary picks the same token whenever the full head's best is in the shortlist: 40/40, 44/44, 70/70.
  - Output with guessing equals output without, in every mode.
- **DFlash 2 on the engine: not done.** Its taps already come from the engine. Still to do:
  - the drafter's forward pass (src/dflash.*: fc over the taps into its context ring, 5 layers over an 8-token block
    with its own attention, per-token convolutions and norms), on the window products and attention kernels;
  - its head over the draft vocabulary (the shortlist machinery above);
  - the selector walk on the card;
  - parity against tests/dflash_ref.py.

**Status (Dec 21): checks are picked and accepted on the card with the reply's own settings.** Engine::check takes all of
src/sampler.h's settings (CheckRules: temperature, top_k up to 1024, top_p, min_p, the penalties and their recent tokens),
the guesses' flags (never penalised, ends the reply) and their candidate lists. They are one block of device memory
(CheckIn) written before each check, the sampler's job with them, so one graph a width serves every setting. The
generator stays the host's std::mt19937: its next 32 outputs go along, and it moves on by the count that comes back, so
card and host picks can alternate within a reply. Engine::mtp_dist gives a drawn MTP guess's distribution the same way.
Speculator::set_card_sampling, on by default in tierlm-server (TIERLM_Q4X_CARD_SAMPLING=0: off). Tests: emu_test part 4
(4000 checks), tests/sample_e2e.cpp (whole replies, card against host against switching), engine/kernels' sampler_check.sh.

**Status (Dec 20, evening): Y1's guessing loop on the engine.** (1) The MTP draft block runs on the engine
(Engine::mtp_step: eh_proj input, the block's attention layer through the shared layer body, its own mixer, the head, the
pick on the card; one graph per width); Model::mtp_eval asks the engine first (TIERLM_Q4X_MTP=0: ggml's graph).
(2) Checks can be accepted on the card (Engine::check: window, engine/kernels/sampler.cuh's accept step, the state advanced
by the report's count, one graph per width and setting; only the report comes back, no logits). Speculator uses it with
TIERLM_Q4X_ACCEPT=1 or set_device_accept(true), for callers whose pick is plain greedy (tierlm-logits --gen-spec, the
referee's Y1); its stop() becomes a list of end tokens once. Host accept stays the default and the fallback.
(3) A round today: k MTP steps (one graph each, a sync each for the pick), one check graph, one MTP catch-up graph. Not
yet: chaining the k draft steps in one graph (needs the embedding row read on the card from the pick; tok_embd may sit in
RAM), a device-side drafter for DFlash, sampled checks on the card from tierlm (the engine takes them: CheckRules with
ratio / temperature and the generator state; the Speculator's sampling callbacks would need explicit settings).
Evidence (host emulation): MTP logits within 1.0e-2 of ggml's block, same pick; device accept vs src/sampler.cpp on the
same logits and generator: greedy match 10/10, sampled match 10/10, speculative ratio 10/10 (tokens, kept count and
generator state identical); end to end through tierlm (tests/e2e_tierlm.sh), greedy with guessing == without in every
mode (scripted, lookup, MTP on the engine or on ggml, accept on the card or the host), no fallbacks.

**Status (Dec 20, later): tierlm reaches the engine for checks.** window_hook.patch is applied (src/model/engine.inc,
step.cpp, model_engine.cpp): with TIERLM_ENGINE=2, plain replies, checks of 2-16 guesses, plain windows (prompts of up to
16 tokens) and steps that want hidden states run on the engine; Model::accept hands it n_keep. The engine writes MTP's
input (the copies before the last mixer) and DFlash's taps every step, so MTP / DFlash checks stay on it. Not yet on the
engine: the MTP block's own draft step (still ggml's graph), DFlash's drafter, the accept on the device (the host
accepts). tests/build_emu_tierlm.sh builds tierlm-logits with the engine on the host emulator; tests/e2e_tierlm.sh:
greedy output with guessing (scripted guesses wrong at depths 2-6 with 3-15 guesses, prompt lookup, MTP) identical to
without, 0 fallbacks to ggml, on the tiny model and the tiny model with an MTP block (make_tiny.py --mtp). Against
ggml's path: 24/24 tokens on one model; on the other they part at token 2, where ggml's top two logits are 0.6% of the
scale apart (the two paths round products' inputs differently: logits ~1.4e-2 apart, same as ggml vs the reference).

**Status (Dec 20, db4eb1e + window_hook.patch):** the step runs on line m's kernels (engine/kernels); this folder keeps
k_embed, k_quant, k_ple, k_plecommit, k_args, k_swiglu_quant, k_add_inject, k_to_f32. The window regression of Dec 19 was
two bugs here (none in engine/kernels): the experts' activation buffer was smaller than the library's [n][topk+1][F/32]
layout (overflow from column 11 of a 16-wide window), and undo-mode graphs advanced the n-gram history twice for plain
windows. Now, tier P: windows 2-16 vs one token at a time 57/57 bit-identical, standalone vs family 66/66; per point with
state forced: logits <= 2e-7, 6 of 528 points over 1e-4 (8-bit flips, worst 7.8e-3). Tier T is off by default
(TIERLM_Q4X_TIER_T=<width>): line m's T kernels aren't bit-identical to P by design (their tests compare each tier with
the reference and widths within a tier only); with T from width 4, 20/57 identical, logits within 1.8e-2.

---

The ggml fork's token engine (src/ggml-cuda/tlm-engine.cu at 16cc67d8, ~1,700 lines, one graph a token) ported onto the
engine's own primitives, with windows of 1-16 tokens.

| File | What |
|---|---|
| q4x.h | plain C++ API: `Model` (weights, caches, settings as device addresses and GGUF type numbers), `Engine` (standalone and family modes) |
| q4x_kernels.cuh | every kernel, on engine/gpu.h, wdot.cuh (`Dq`, `A8g`, `dq_dot`) and quant.h (`deq`); CUDA, HIP and the host emulator from one source |
| q4x_engine.cu | host side: record a window (~15 launches a DeltaNet layer, ~20 an attention layer), graphs per width, commit, check G hashing |
| family.cpp | `tlm::Family` "qwen4exp": describe, bind, before_step (n-gram rows), record_decode[_traced], accept, accept_on_device, save/load_host, trace_points (attn_out-L, ffn_out-L, final); registered with `tlm::FamilyEntry` |
| tests/ | SIMT emulator, tiny model + numpy references, emulator test with a fake core, compile checks, HIP shim extras |
| CMAKE_CHANGES.md | the lines the integrator adds; the step.cpp/model.h hook windows need |

## What changed from the token engine

- **No ggml**: ggml's `vec_dot_*_q8_1` and `block_q8_1` replaced by wdot.cuh's shared form (each half unit of 16 weights
  as int8 codes + scales, dp4a / v_dot4) and 8-bit activation blocks `A8g`; `ggml_type` by `tlm::Type`; common.cuh
  helpers by gpu.h (`tlm_warp_sum`, `tlm_shfl*`, `tlm_pdl_*`, `tlm_launch`). The products' thread mapping is one half
  unit a thread (every thread busy on a 2,048-wide row at one token), not ggml's vdr mapping.
- **Windows 1-16**: every buffer has 16 columns, every kernel reads n from device memory, grids are sized by the recorded
  width. Column c's arithmetic doesn't depend on n (sums in fixed order), so a token's numbers are the same in a plain
  step and inside a check (tested bit for bit).
- **Undo without copies**: an undoable window doesn't write the DeltaNet memories, convolution inputs or n-gram history;
  it keeps a per-layer journal (post-convolution q/k/v, beta/alpha, raw convolution inputs, n-gram inputs) and three
  commit launches advance the state by the kept tokens (KERNEL_LIST K6's recompute idea). Plain windows write state
  directly.
- **Deterministic QSA selection**: kept blocks listed in block order through block-wide prefix counts (the token engine
  used atomics, so the list order varied run to run).
- Kept as measured faster (WHY_IT_CIRCLED.md): one-pass mixer read (hcmix2), 32-row expert gate/up blocks, split-K mixer
  products summed in order by the reader, the convolution in the in-products' epilogue, the gated norm by each head's
  last block, PLE history in registers, PDL on sm_90+, the shared expert on a side stream, per-block L2 hints of the
  block's own row. Dropped: the `TIERLM_ENGINE_FUSE=0` comparison paths (k_hcmix with counters, k_dnconv/k_dngate).
  Not repeated: router picks inside wide kernels, prefetch of other layers, atomic split-K, norms fused into consumers.

## Tests here (no GPU)

`make test` (needs numpy + gguf): `tests/make_tiny.py` writes a tiny qwen4exp model (8 layers: 6 DeltaNet, 2 attention
with QSA past an 8-cell budget, NVFP4 experts with per-expert scales, gated shared expert, joined down/inject and
qkv+gate tensors, n-gram embedding on layer 1) at the smallest shapes the kernels take (tests/tiny_flashnext.py's
shapes are below them: width 64, DeltaNet heads 8 wide), and two numpy references: *model* (the arithmetic) and
*engine-shaped* (product inputs rounded to 8-bit blocks where the engine rounds them). With `LOGITS=tierlm-logits` it
first checks the *model* reference against tierlm's ggml path (CPU): within the spread 8-bit rounding alone makes
(0.8-6e-2 relative on logits, top token equal, 1-30 tokens). Then `tests/emu_test` runs the family on a fake core whose
"GPU" is the SIMT emulator (tests/simt_emu.h: one fiber a thread, real barriers and shuffles), through the registry,
over 31 steps / 66 tokens: width 1, plain windows of 2 and 4, checks of 5, 6, 8 and 16 with 0-16 kept.

Results (Dec 19, this tree):
- Per point, engine's stream and conversation state fed into the engine-shaped reference before each step: first
  column of each window median 1.5-2.7e-7, worst 3.9e-3 (1 of 527 points over 1e-4: an 8-bit rounding flip); logits
  worst 2.5e-7 everywhere. Later columns of a window carry an earlier column's flip through the window's own state
  (worst 1.1e-2).
- Widths 2-16 vs one token at a time, kept tokens through checks and accepts: 57/57 logits bit-identical.
- Free running against the references (flips compound): logits worst 1.8e-2 (engine-shaped), 7.2e-2 (model).
- Why "flips": every token has some value within ~1e-7 relative of an 8-bit rounding boundary (measured in the
  reference), so float32 order differences flip a code now and then; each flip is a ~1/127 step on one number.

Compile checks (`make check-cuda check-host check-hip`): clang 18 + CUDA 12.8 ptxas for sm_75, sm_86, sm_89, sm_120 (from
sm_90 PTX), 91 kernels each; host side against the CUDA 12.8 runtime headers; HIP gfx1100/1101/1102/1200/1201 with
engine/kernels' shim plus tests/hip_extra.h (v_dot4 used). Not built with nvcc or hipcc here (neither is installed).

## The DFlash 2 drafter on the engine (Dec 21)

With TIERLM_ENGINE=2 and a drafter found (TIERLM_Q4X_DFLASH=0: its ggml graphs instead), q4x_dflash.cuh + the
Impl's dfl_* run src/dflash.cpp's drafter on the card: fc over the taps into each layer's ring (f16, ring positions on
the card), the block's layers with their per-token convolutions and attention over ring + block, the target's head (or
the draft-vocabulary shortlist, TIERLM_Q4X_DRAFT_VOCAB) with the top sel_k of each mask place, the selector's
projection and walk (its sums in DflashSelector::walk's order). A check's kept rows are not written at once: the next
guess's graph writes them first (one graph per count of pending rows, 0-16), so a round costs one launch and one sync.
Only the guesses (and the candidates' probabilities when sampling) come back. The large matrices are the Q8_0 copies
dflash_runtime makes; the selector's codebooks are copied to the card (2 x vocab x rank x 2 bytes: 254 MB for 248K x
256). Without the embedding table on the card, the anchor's and the mask's rows come from the host.

Tests: `make dfl-test` (the drafter alone, F32 / BF16 / Q8_0 weights; tests/dflash_ref.py --a8 within 5e-3: ring
3e-4, block 2-4e-4; exact activations cost 1.1-1.4e-2 on the ring keys, 1e-3 on the block: 8-bit rounding, as ggml's
with Q8_0 weights; candidates = the head's top K; the walk = the host's in 9/9; rows from the host = table on the card;
context folded a row a guess vs. all at once: 7/7 bit-identical), and e2e_tierlm.sh's DFlash modes (random drafters
from tests/make_tiny_dflash.py, windows 64 and 16, accept on the card, draft vocabulary, drafter on ggml: guessing ==
plain, 0 fallbacks, walks 23/23 the host's).

Not yet: the shortlist is "lowest 3/4 of ids + conversation tokens" (a frequency-based one wants real text); the
attention reads the ring with a warp a row (fine at 2K, to measure on the card); HIP walk uses float exp.

## Experts in RAM, prompts at once, the MTP catch-up (Dec 21, later)

- Experts in RAM (Layer::slot_of, MAILBOX_INTEGRATION.md): a split layer posts its RAM picks (k_mbx_post) right after
  the router, runs its VRAM picks with sel_v, and k_mbx_combine adds every pick in router order; the CPU worker
  (engine/cpu, one per-pick job per split layer) is armed around each step / check (Options::ram_begin / ram_end).
  model_engine.cpp maps tierlm's split layers (gate_xh / down_xc, map_hot / map_cold / hot_mask; live layers follow
  their moves before each engine call). Not with per-expert scales (NVFP4) yet; not in prompts read at once.
  emu_test part 5 (make_tiny --q8x: one nonzero number a row, so both sides round once): split == all on the card bit
  for bit over the whole scenario (66/66 rows, windows 1-16, checks), the CPU at scalar and best levels; e2e
  TIERLM_Q4X_RAMX_TEST (the host emulator only: every layer split as a placement would) == plain, 0 fallbacks.
- Prompts at once (TIERLM_Q4X_PREFILL=1, Engine::prefill): products, experts, DeltaNet and attention over all columns
  (gemm.cuh tier P, prefill_moe/gdn/attn.cuh); mixers, router and n-gram embedding 16 columns at a time on rebased
  buffers. Up to QSA's budget; pieces of TIERLM_Q4X_PREFILL_MAX (512). Not captured (launch-bound until the mixers
  take N columns). emu_test part 6: 40 and 100 tokens at once vs windows of 16, last logits 1e-2 apart, next steps
  1.5e-2, top tokens equal (the 8-bit roundings' spread); e2e: replies equal, with drafters and in pieces.
- The MTP catch-up (mtp_step with nothing wanted) waits and runs at the start of the next chain's graph
  (TIERLM_Q4X_MTP_FOLD=0: at once); a catch-up needs only the block's layer (no mixer, no head). 23/23 chains' guesses
  and probabilities identical with and without (TIERLM_Q4X_GUESS_LOG).

## Still ggml-shaped or old-engine-shaped

- TIERLM_ENGINE=2 (src/model_engine.cpp) takes the weights and caches today's ggml loader placed, through the fork's
  `ggml_tlm_model` struct, and the embedding / n-gram rows made on the host with ggml's type traits; only the compute is
  new. Windows can't be reached from tierlm yet (CMAKE_CHANGES.md section 4).
- Logits: standalone mode copies every row back (1 MB a token, 16 MB a 16-token check) until the GPU sampler (line k).
- (Dec 21) `TIERLM_Q4X_EXP2=1`: NVFP4 experts on the f16 tensor cores through a producer / consumer pipeline
  (engine/kernels/wexp_pipe.cuh), the shared expert's work in the same two launches. Off until timed on a card; sm_90+,
  shapes in multiples of 256. Activations are 16-bit, so its numbers aren't tier P's (whole-step check: make_tiny.py
  with TINY_F=256, and TINY_X16=1 for --forced). `make test-xp`, `xp-mutants`, `check-xp` in engine/kernels.
- Experts per token (not grouped by expert), P tier only; no int8 MMA (T) or sm_120a (B) paths.
- Weight types instantiated: Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q2_K-Q6_K, IQ4_NL, IQ4_XS, MXFP4, NVFP4 (+ F32/F16/BF16 where
  the token engine took floats). IQ1/IQ2/IQ3 and Q2_0: the routed experts only (off: `TIERLM_Q4X_IQ=0`), on another
  tensor they refuse at create, and so do TQ and Q1_0
  (DeltaNet, attention and mixer matrices kept as floats get the input as floats, `TIERLM_Q4X_FLOAT_IN=0`: rounded to 8 bits) (the old path runs those files).
- Shapes as the token engine: width a multiple of 256, DeltaNet heads 128 wide, attention heads 128/256, one n-gram layer,
  experts all in VRAM, one conversation, no scaled rotary positions.

## Contract gaps noticed (for compartment 1)

1. `FamilyNeeds::scratch_decode` is per width; this family wants one decode scratch for every width (it asks the full
   size at 16 and a token amount elsewhere). The undo journal lives there, so the core must not reuse decode scratch
   between a check and its accept (say so in core.h).
2. `CacheSpec::undo` assumes undo copies of Fixed caches; this family needs none (journal + commit). Fine as is with
   undo = 0, but `accept()`'s comment ("puts back its Fixed caches from their undo copies") should allow "or advances".
3. StepArgs mixes int32 and int64 fields: the family copies them into its own Step with one tiny kernel a step.
4. accept_on_device: the family can't learn n_keep on the host for its n-gram history; it relies on the next
   before_step's pos0 (authoritative), which works but isn't stated in family.h.
5. Experts: the family reads expert tensors from the TensorTable and requires them on the card; binding through
   `ExpertTable` (slot_of, mailbox) is the next step.
6. Check G in family mode: the engine hashes its own launches (TIERLM_GRAPH_HASH) with allocation numbers in its own
   registration order (arena, then the model's buffers in Model order); the core's GraphCache should print the real ones.

## Kernels for line m (engine/kernels) to take over

K4 `k_wprod` (window product: up to 4 matrices, split-K parts, epilogues STORE/PART/INJECT/DNCONV, in-block quantized
float input) and `k_fprod` (float weights x float input); K3 `k_hcnorm` + `k_hcmix`; K5 `k_dnrec` (window recurrence +
gated norm), K6 `k_dncommit`/`k_convcommit`; K7 `k_attprep` (window, indexer in order); K8 `k_qsa_score`/`k_qsa_select`
(deterministic); K9 `k_attn`/`k_attcomb`; K10 `k_topk`; K11 `k_expgu`; K12 `k_expdown`; K1 `k_embed` (device row
dequantize); K2 `k_ple`. Primitives for gpu.h: an L2-prefetch hint (inline asm here today), and a SIMT host-emulation
mode (tests/simt_emu.h) so block-level kernels get host parity, not only warp-level ones. hip_shim.h additions:
tests/hip_extra.h.
