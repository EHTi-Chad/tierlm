# engine/families/gptoss: gpt-oss on the ggml-free engine

**Status (Dec 20).** The decode step for GGUF architecture `gpt-oss` (gpt-oss-20b, gpt-oss-120b, HyperNova-60B) runs as
a recipe of engine/kernels' shared blocks plus eight small local kernels for what the library lacks
(KERNELS_NEEDED.md). It covers:
- attention with sinks;
- sliding-window layers alternating with full ones (rings or one row a position);
- YaRN without rounding;
- Q/K/V/out biases;
- the router: bias, top k, then softmax over the k;
- MXFP4 experts with per-expert biases and the clamped SwiGLU-OAI.

It runs windows of 1-16 tokens with one graph per width. It has the tlm::Family interface: describe, role_of, bind,
record_decode[_traced], accept, accept_on_device, reset, and trace points ending with `final`. It also has a standalone
mode for `TIERLM_ENGINE=2` (gpo_hook.patch). Nothing in engine/kernels, src/, CMakeLists.txt or other families was
changed.

Verified on the host emulator only. There is no GPU here, no real gpt-oss file was opened, and nvcc / hipcc were not
run. The kernels compile with clang for sm_75/86/89/120 (ptxas 12.8) and gfx1100-1201 (HIP shim), and the host side
compiles against the CUDA 12.8 headers. The hook patch passes `g++ -fsyntax-only` against this tree's src/ and ggml
headers; it was not run end to end.

| File | What |
|---|---|
| gpo.h | plain C++ API: `Model` (weights, biases, caches, settings as device addresses and GGUF type numbers), `Options`, `Engine` (standalone and family modes) |
| gpo_engine.cu | host side: the recipe (below), arena, one graph per width (standalone), check G hashing |
| gpo_kernels.cuh | the local kernels: step args + window cell lists, embedding rows, attention prep (biases, YaRN rotation, cache store), combine with sinks, router pick, experts gate/up and down with biases and SwiGLU-OAI, bias add |
| family.cpp | `tlm::Family` registered for `gpt-oss` |
| KERNELS_NEEDED.md | what the kernel library lacks for gpt-oss, and what it already has (MXFP4, the block list used for the window) |
| CMAKE_CHANGES.md | the CMake lines for the integrator |
| gpo_hook.patch | the src/model_engine.cpp change that routes `TIERLM_ENGINE=2` to this step (not applied) |
| tests/ | make_tiny.py (2 tiny models + numpy references + the ggml comparison), emu_test.cpp (fake core on the emulator), compile_check.cu |

## The recipe (one window of W tokens; every launch reads W from device memory)

| Block | Launches | Kernel |
|---|---|---|
| step numbers; each token's sliding-window cells (positions pos - n_swa + 1 .. pos, as cells) | 1 | `k_gpo_args` (here) |
| embedding row from the token id | 1 | `k_gpo_embed` (here) |
| per layer: RMS norm | 1 | library `k_hc_norm` (one copy) |
| q, k, v products (one launch a weight type) | 1 | library `k_wgemv_epi` WE_STORE |
| biases; NeoX rotation with YaRN per-pair frequencies, cos/sin x 0.1 ln(f) + 1; keys/values into the cache (f16 or q8_0; cell = position, or position mod ring) | 1 | `k_gpo_prep` (here) |
| attention in 32 parts: full layers over 0..pos; sliding layers over their cell list | 1 | library `k_attn<64>`. The list goes in as one-cell "selected blocks" (R = 1), see KERNELS_NEEDED.md |
| parts combined with the head's sink score, to 8-bit | 1 | `k_gpo_comb` (here) |
| out product stored; + out bias, added to the stream | 2 | library WE_STORE, `k_gpo_add` (here) |
| RMS norm (post_attention_norm) | 1 | library `k_hc_norm` |
| router product (float input for float routers) | 1 | library `k_router` with topk 0 |
| router bias, top k (ties to the lower id), softmax over the k | 1 | `k_gpo_pick` (here) |
| experts grouped by expert: gate/up + biases + clamped SwiGLU-OAI to 8-bit; down + bias, weighted sum added to the stream | 2 | `k_gpo_gate_up<T>`, `k_gpo_down<T>` (here, on the library's grouping and finish) |
| final norm, head product into the logits | 2 | library `k_hc_norm`, WE_STORE |

That is 12 launches a layer (q, k, v of one type) and 4 a window: 292 for gpt-oss-20b's 24 layers, all in one captured graph. Tier P only. The
local experts kernels have no tier T variant yet.

There is no recurrent state, so a check needs no undo copies. Rejected tokens leave key/value rows that the next tokens
overwrite before anyone reads them. Rings hold n_swa + 32 rows (the family asks for that; at least n_swa + 15 is
required), so a 16-token window never writes over a cell that one of its own tokens, or a later kept token, still reads.
accept() and accept_on_device() therefore do nothing. accept_on_device records no launches: an empty accept graph.

Family interface details:
- caches: per layer keys and values (parts 0, 1). Full layers: Rows (ctx). Sliding layers: Ring of n_swa + 32 rows when
  that is smaller than ctx. `TIERLM_SWA_RING=0` gives Rows, the same switch as the ggml path. f16 by default; q8_0 with
  `TIERLM_GPO_KV=q8_0`, an opt-in until the core passes the user's cache type.
- scratch: one decode scratch at width 16 (about 11 MB for gpt-oss-20b; 8.4 MB of it is the attention parts).
- `tap_width = E`: StepIo::taps gets each row's hidden state after the final norm when the core gives taps.
- trace points: `attn_out-L` (after the out bias), `ffn_out-L` (the weighted expert sum, biases included) for every
  layer, then `final`.
- role_of (placement priority, check P): `ffn_{gate,up,down}_exps.bias` are Router, so the bias tables stay on the card
  with the router whatever happens to the expert weights. Everything else follows the core's name rules (sinks:
  Attention, router bias: Router).
- refused, so the old path runs the file: weights, experts or caches off the card; more than one conversation; NVFP4
  per-expert scales; a joined `ffn_gate_up_exps.bias` (no converter writes one); rope scaling other than YaRN; head sizes
  other than 64/128/256.

## Tests (host emulator, `make test`; `LOGITS=<tierlm-logits>` adds the ggml comparison)

`tests/make_tiny.py` writes tests/tiny_models.py's gpt-oss case at the smallest shapes the kernels take: width 256, 8
query heads of 64 on 2 KV heads, 8 experts of width 128 with 4 picked, 4 layers, window 8. It uses YaRN factor 32 on 256
original positions, so the per-pair factors span the ramp. Expert biases are big enough to reach the clamp at 7 (about
6,000 times over the scenario). Two variants:
- `base`: MXFP4 experts with gate and up apart (as released), Q8_0 / Q4_1 attention, F32 router, f16 cache, one row a
  position.
- `ring`: gate_up joined Q8_0 experts, F16 / BF16 attention, BF16 router, F16 head, q8_0 cache, sliding layers in a ring
  of 40 rows. The scenario reaches position 72, so it goes round the ring.

Each model gets two numpy references: *model* (float32) and *engine-shaped* (each product's input rounded to 8-bit
blocks where the engine rounds it, and the engine's cache). emu_test runs each through the registry on a fake core: 23
steps, 86 tokens (width 1, plain windows of 4 and 16, checks of 3, 5, 6, 8, 12 and 16 with 0-16 kept; accepts alternate
host / device).

Results (Dec 20, this tree):

| Check | base | ring |
|---|---|---|
| numpy *model* vs tierlm's ggml CPU path (`/tmp/rb-build/tierlm-logits`, f32 cache), last-token logits, prompts of 1-17 tokens, batch and `--step` | 1.5-5.0e-2, under each bar, top equal (10/10) | 1.1-2.7e-2, top equal (6/6; 2 prompts skipped: router near-ties) |
| per point with the engine's stream and caches fed in (`--forced`): logits worst | 2.7e-7 | 2.4e-7 |
| same, block outputs: median / worst / points over 1e-4 | 2.6e-7 / 2.2e-3 / 1 of 688 | 2.6e-7 / 9.4e-4 / 2 of 688 |
| cache rows the engine wrote vs the reference's | all within 0.06 of a 1/127 step (f16 rounding) | 678/680 identical, 2 one q8_0 step apart (a rounding flip) |
| windows 2-16 vs one token at a time, tier P (kept tokens, caches through checks and accepts) | 68/68 bit-identical | 68/68 |
| standalone mode vs family mode: logits rows, hidden rows (= `final`) | 86/86, 86/86 bit-identical | 86/86, 86/86 |
| guessing on == off: greedy 40 tokens after an 18-token prompt, prompt-lookup guesses (up to 7) checked in windows | identical (15 checks, 3 guesses kept) | identical (11 checks, 1 kept) |
| free running vs engine-shaped reference, logits worst | 3.0e-2 (gated at 1e-1) | 2.1e-1 (reported only: with a q8_0 cache the flips compound) |

How to read these:
- The ggml comparison is about the size of 8-bit rounding itself. ggml rounds activations to 8 bits too; the model
  reference doesn't. The bar is 1.5 x the spread between the two numpy references, with a floor of 3e-2. A prompt is
  skipped when a router score sits within 0.02 of the next expert's, since 8-bit rounding can swap them.
- The forced check's few points over 1e-4 are single 8-bit rounding flips: one 1/127 step on one number. In forced mode
  the engine's own new cache rows are counted against the reference's, then used, so a cache flip is reported once at
  the row instead of in every later score.
- gpt-oss has no MTP block. "Guessing" here is prompt lookup, the other guesser tierlm has for it.

`make check-cuda check-hip check-host`: 33 kernels (the local ones for MXFP4, Q8_0, Q4_K, Q5_K, Q6_K, IQ4_XS, NVFP4,
F16, BF16 and F32, plus `k_attn<64>`) compile for sm_75, sm_86, sm_89, sm_120 and gfx1100-1201. gpo_engine.cu's host
side compiles against the CUDA 12.8 runtime headers. Not run: `make graph-lines` (two more 7-minute emulator runs).

## Routing TIERLM_ENGINE=2 to it (the hook plan, for the integrator)

1. CMake: CMAKE_CHANGES.md section 1 adds `tlm_gptoss` and `TIERLM_GPO_ENGINE=1` on tierlm_core (CUDA or ROCm builds).
2. src/model_engine.cpp: `git apply engine/families/gptoss/gpo_hook.patch`. It touches only that file and does nothing
   without `TIERLM_GPO_ENGINE`. Checked with `g++ -fsyntax-only` against this tree's src/ and ggml headers with no
   define, with TIERLM_GPO_ENGINE, with it plus TIERLM_GPO_EMU, and with it plus TIERLM_Q4X_ENGINE. The pieces:
   - includes `families/gptoss/gpo.h`, and adds wrappers `gpo_step` / `gpo_window` / `gpo_accept` / `gpo_error` /
     `gpo_free` with the token engine's signatures. Embedding rows come from the host, as engine_step / engine_window
     already make them.
   - `engine_make`: with `TIERLM_ENGINE=2` and arch `gpt-oss`, a branch before the qwen4exp checks builds a
     `tlm::gpo::Model` straight from `layers_`, `out_norm_`, `output_`:
     - each layer's tensors and biases (`bq/bk/bv/bo`, `sinks`, `router_b`, `gate_xb/up_xb/down_xb`);
     - `hp.rope_ff` / `hp.rope_attn_factor` (the YaRN load.cpp computed);
     - `k_cache` / `v_cache` with `nb[2]` as the cell;
     - `ring = swa_R_` on ringed layers (cell = position mod swa_R_, as step.cpp writes them);
     - f16 or q8_0 from `kv_t_`.
     It refuses with the reason, so ggml runs, for: more than one GPU, experts in RAM or split hot/cold, expert scales,
     another cache type, streamed caches, several conversations, rope_freqs or linear scaling, anything off the card.
   - `engine_takes_windows` and `engine_step`: make the engine on the first step or window; steps that want DFlash taps go
     to ggml.
   - `engine_window` points `gpo_hidden_out` at `res.hidden`.
   Prompts longer than 16 tokens, several conversations and anything refused stay on ggml's graph. Both paths read and
   write the same caches, so they mix within one conversation, as for qwen4exp and qwen35.
3. With the qwen35 hook also applied, the two patches touch the same places. Apply one with git and the other by hand;
   their `#if` blocks are independent.

On a card, the first things to check:
- tierlm-logits with `TIERLM_ENGINE=2` against the ggml path on gpt-oss-20b (MXFP4), with `TIERLM_ENGINE_TRACE=1` for
  check L;
- `TIERLM_GRAPH_HASH=1` twice for check G;
- a long reply past 128 tokens, so the sliding layers go round their rings.

## Not yet

- tier T (int8 tiles) for the local experts kernels; tier B; a hand-tuned fused step (PLAN.md lists gpt-oss among the
  most-used families).
- experts in RAM (the CPU worker's recipe would be `CpuExpertRecipe::SwiGluOai`, clamp 7, alpha 1.702, the three bias
  tables), RAM layers, several conversations, prompt chunks (the prefill kernels have no sinks, window or biases).
- the 8 local kernels moving into the library (KERNELS_NEEDED.md has the proposed arguments); router bias + top-k-softmax
  as a `k_router` mode saves a launch a layer, and an inject-with-bias epilogue saves another.
- HyperNova-60B is believed to share gpt-oss-120b's layer geometry; not checked against a real file.
