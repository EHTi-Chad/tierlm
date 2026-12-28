# engine/families/gemma4: Gemma 4 on the ggml-free engine (phase 8)

**Status (Dec 20).** The decode step for GGUF architecture `gemma4` runs as a recipe of engine/kernels' shared blocks
plus the few kernels the library has no block for (g4_kernels.cuh, listed in KERNELS_NEEDED.md). It covers the E2B / E4B
form (per-layer inputs, later layers reading earlier layers' caches, twice-as-wide MLPs there) and the 26B-A4B form (a
dense MLP beside the routed experts, each expert's output scale), and so the 31B (dense, keys as values). Windows of
1-16 tokens, one graph per width. It has the tlm::Family interface (describe, role_of, bind, record_decode[_traced],
accept, accept_on_device, reset, trace points with `final`) and a standalone mode for `TIERLM_ENGINE=2`
(g4_hook.patch). Nothing in engine/kernels, src/ or the other families was changed.

Verified on the host emulator only: no GPU here, real model files not tried, nvcc / hipcc not run. The kernels compile
with clang for sm_75/86/89/120 (ptxas 12.8) and gfx1100-1201 (HIP shim); the host side compiles against the CUDA 12.8
headers; the hook compiles (g++ -fsyntax-only) against this tree's src/ and ggml headers.

| File | What |
|---|---|
| g4.h | plain C++ API: `Model` (weights, caches, settings as device addresses and GGUF type numbers), `Options`, `Engine` (standalone and family modes) |
| g4_engine.cu | host side: the recipe (below), arena, one graph per width (standalone), check G hashing |
| g4_kernels.cuh | the family's own kernels: step args + sliding lists, embedding, per-layer inputs, 3-way norm, sandwich add, GeGLU experts, attention prep, 512-wide attention, softcap |
| family.cpp | `tlm::Family` registered for `gemma4` |
| KERNELS_NEEDED.md | what the kernel library lacks for Gemma 4 (GeGLU in the experts kernel, logit softcap, 512-wide heads, ...) |
| CMAKE_CHANGES.md | the CMake lines for the integrator |
| g4_hook.patch | the src/model_engine.cpp change that routes `TIERLM_ENGINE=2` to this step (not applied) |
| tests/ | make_tiny.py (2 tiny models + numpy references + ggml checks), emu_test.cpp (fake core on the emulator), compile_check.cu |

## The recipe (one window of W tokens, every launch reads W from device memory)

| Block | Launches | Kernels (library unless g4) |
|---|---|---|
| step args, sliding layers' cell lists | 1 | g4 `k_g4_args` |
| embedding row x sqrt(E) (+ 8-bit copy for E2B/E4B) | 1 | g4 `k_g4_embed` |
| E2B/E4B per-layer inputs: projection (x 1/sqrt E), per layer norm + table row x sqrt(P), x 1/sqrt 2 | 2 | `k_wgemv_epi` STORE, g4 `k_g4_ple_in` |
| per layer: attn_norm | 1 | `k_hc_norm` (one copy) |
| q, k, v products (no k/v on layers reading an earlier cache; k as v on full layers without attn_v) | 1 (one type) | `k_wgemv_epi` STORE |
| q/k norms with weights, v norm without, NeoX rotation (full layers: rope_freqs factors), f16 cache at `pos % ring` | 1 | g4 `k_g4_attn_prep` |
| attention, scale 1, 32 parts; sliding layers through a pick list of their window | 1 | `k_attn<128/256>` or g4 `k_g4_attn<512>` |
| combine (512-wide heads as two 256-wide halves) | 1 | `k_attn_comb` |
| out product; post_attention_norm and add | 2 | `k_wgemv_epi` STORE, g4 `k_g4_post` |
| dense layer: ffn_norm, GeGLU gate/up (shared slot alone), down, post_ffw_norm + add + output scale | 4 | `k_hc_norm`, g4 `k_g4_exp_gate_up`, `k_exp_down`, g4 `k_g4_post` |
| 26B layer: 3 norms in one, MLP (2), router (softmax, top k, renorm), experts gate/up, down (x each expert's scale), both paths normed + summed + normed + add + scale | 7 | g4 `k_g4_norm3`, g4 `k_g4_exp_gate_up` x2, `k_exp_down` x2, `k_router`, g4 `k_g4_post` |
| E2B/E4B per-layer input: gate product, gelu x row -> 8-bit, proj product, post_norm + add + output scale | 4 | `k_wgemv_epi` x2, g4 `k_g4_gelu_mul_q`, g4 `k_g4_post` |
| final norm, head, softcap | 3 | `k_hc_norm`, `k_wgemv_epi` STORE, g4 `k_g4_softcap` |

About 10 launches a dense layer, 13 a 26B layer, 14 an E2B/E4B layer, all in one captured graph. Tier P only.

No running state: caches are rows by position, so a check needs no undo. A guess's row is written at its own position
and the next window writes that position again. Sliding layers keep a ring of `n_swa + 16` cells (when shorter than the
context). A window's later tokens can then never overwrite a cell an earlier token of the same window still reads. A
rejected guess only overwrites positions no kept token will read again. One graph per width serves plain windows and
checks alike.

Family interface details:
- caches: per layer with its own cache, keys (part 0) and values (part 1), f16 rows of `kv_heads x head` for that layer.
  Sliding layers: `CacheSpec::Ring` of n_swa + 16 rows when that is shorter than the context, else Rows. Layers from
  `kv_from` (E2B/E4B) ask for none and read the last earlier layer of their kind (sliding or full).
- scratch: one decode scratch at width 16 (the engine's buffers have 16 columns).
- `reset()` and `accept()` do nothing; `accept_on_device()` records nothing (Status good), so a check runs without the host.
- trace points: `attn_out-L`, `ffn_out-L` for every layer (after the sandwich norm, as ggml's TIERLM_TRACE names them),
  then `final`.
- role_of (placement priority, check P): `per_layer_model_proj` and each layer's `inp_gate` / `proj` are dense products
  (DenseFfn); `per_layer_proj_norm`, `rope_freqs`, `layer_output_scale` are Norm; `ffn_down_exps.scale` is Router, so it
  is never split with the expert matrices (the crash fixed in fc0c735). `per_layer_token_embd` stays SideTable (core rule).
- refused (the old path runs the model): weights or caches off the card (including the per-layer table, see below),
  more than one conversation, YaRN rotary scaling, attention biases or sinks, router biases, heads other than 128 / 256 /
  512 wide, widths not multiples of 256 / 32 (see KERNELS_NEEDED.md).

## Tests (host emulator, `make test LOGITS=<tierlm-logits>`)

`tests/make_tiny.py` writes two tiny models at the smallest shapes the kernels take (tests/tiny_gemma4.py's are below
them): **e4b** (6 layers, per-layer inputs 32 wide, the last 2 layers reading layers 2 and 3's caches with a 2x MLP,
sliding heads 128 / full heads 256 with a quarter rotated through rope_freqs, tied embeddings, softcap 30) and **moe**
(5 layers, 8 MXFP4 experts with gate_up joined, F32 router with its scale, per-expert scales, keys as values on full
layers, sliding heads 256 / full heads 512). Both: width 256, window 8 (rings of 24 wrap within the 58 tokens), mixed
weight types (Q8_0, Q4_0, Q4_1, Q5_0, Q5_1, MXFP4, F16, F32). Two numpy references each: *model* (float32) and
*engine-shaped* (every product's input rounded to 8-bit blocks where the engine rounds it). `emu_test` runs each through
the registry on a fake core: 21 steps, 58 tokens (width 1, plain windows of 2 and 4, checks of 3, 5, 6, 8 and 16 with
0-16 kept).

Results (Dec 20, this tree; tierlm-logits = /tmp/rb-build, a CPU build of src/ at this tree's base):

| Check | e4b | moe |
|---|---|---|
| numpy *model* vs tierlm's ggml CPU path on an all-F32 copy (no 8-bit inputs, f32 cache, ggml's GELU table): last-token logits, 1-30 tokens, batch and `--step` | 5e-5 - 4.4e-4 (limit 1e-3), top equal | 7e-6 - 3.1e-4, top equal |
| same model with its quantized weights vs ggml (both round inputs to 8 bits, differently): bar = max(3e-2, 1.5 x the two numpy references' spread) | 1.6-2.7e-2, top equal | 1.4-2.1e-2 (1-6 tokens), top equal; 12 and 20 tokens skipped (router near-ties of 2-3%) |
| per point with the engine's stream and caches fed in (`--forced`): logits worst | 3.2e-7 | 2.5e-7 |
| same, block outputs: median / worst / points over 1e-4 | 2.5e-7 / 1.6e-3 / 7 of 754 | 3.2e-7 / 8.5e-4 / 7 of 638 |
| windows 2-16 vs one token at a time, tier P (kept tokens, caches through checks and accepts) | 47/47 bit-identical | 47/47 bit-identical |
| standalone mode vs family mode, token ids read on the card: logits rows, hidden rows (= `final`) | 58/58, 58/58 bit-identical | 58/58, 58/58 bit-identical |
| standalone mode with embedding and per-layer rows made on the host (the hook's way) | 58/58, 58/58 bit-identical | 58/58, 58/58 bit-identical |
| guessing on == off: greedy 32 tokens, prompt-lookup guesses (up to 8 a check) vs one token at a time | identical, 17 checks, 16 of 20 guesses kept | identical, 31 checks, 1 of 103 guesses kept (this model rarely repeats itself: checks mostly rejected) |
| free running vs engine-shaped reference, logits worst (8-bit flips compound) | 3.5e-2 | 4.2e-2 |
| role_of over the core's name rules (12 names) | 12/12 | 12/12 |

How to read these:
- The all-F32 check is the structure check: every block of the model reference (per-layer inputs, shared caches,
  sliding window past 8 tokens, proportional RoPE, k as v, 512-wide heads, router scale, per-expert scale, softcap)
  agrees with ggml's graph to float rounding. The quantized check is about 8-bit rounding's own size. Prompts with a
  router pick within 5% of the next expert anywhere in the prompt are skipped (8-bit rounding can swap them).
- The forced check's few points over 1e-4 are single 8-bit rounding flips (one 1/127 step on one number).
- The tiny models' q / k norm weights are about hd^-1/4. With weights near 1, attention at scale 1 is nearly hard: the
  first version's free-running drift grew to 0.7 from single flips, while the forced check was 2.6e-7 at the median.
  Trained Gemma 4 models have small q / k norm weights.

`make check-cuda check-hip check-host`: the family's kernels (27 instances incl. GeGLU experts for Q8_0 / Q4_K / Q6_K /
MXFP4 / IQ4_XS / F32 / F16 / BF16 and the 512-wide attention) compile for sm_75, sm_86, sm_89, sm_120 and
gfx1100-1201. The HIP shim lacks `tanhf`; compile_check.cu gives it a stand-in (ROCm's headers have it).

## Routing TIERLM_ENGINE=2 to it (the hook plan, for the integrator)

1. CMake: CMAKE_CHANGES.md section 1 adds `tlm_gemma4` and `TIERLM_G4_ENGINE=1` on tierlm_core (CUDA or ROCm builds).
2. src/model_engine.cpp: `git apply engine/families/gemma4/g4_hook.patch`. It touches only that file and does nothing
   without `TIERLM_G4_ENGINE`. Checked with `g++ -fsyntax-only` against this tree's src/ and ggml headers: with
   TIERLM_G4_ENGINE alone, with TIERLM_G4_EMU, with TIERLM_Q4X_ENGINE too, and with none. The pieces:
   - includes `families/gemma4/g4.h`. Adds wrappers `g4_step` / `g4_window` / `g4_accept` / `g4_error` / `g4_free` with
     the token engine's signatures. The engine takes the host's embedding rows (times sqrt(E)), as engine_step /
     engine_window already make them. For E2B / E4B, `g4_fill_rows` reads the step's tokens' per-layer rows from
     `g4_ple_tok_` wherever the loader put it (ggml_backend_tensor_get + to_float), so the 2-3 GB table can stay in RAM.
   - `engine_make`: with `TIERLM_ENGINE=2` and arch `gemma4`, it passes the qwen4exp-only arch check. Then (one card, no
     RAM experts, f16 cache, one conversation, no split context memory) it builds a `tlm::g4::Model` straight from
     `layers_` (`hd_at` / `kvh_at` / `rot_at` / `kv_src`, the sandwich norms, the MoE norms, `router_scale`, `exp_scale`,
     per-layer input tensors, `out_scale`), `rope_freqs_`, `g4_ple_proj_` / `g4_ple_norm_`, `out_norm_`, `output_`.
     The caches are ggml's own: `k_cache` / `v_cache` with `nb[2]` as the row; sliding layers with rings (`swa_R_`) keep
     their ring, since ggml puts position q in slot `q % swa_R_` and so does the engine (swa_R_ = n_swa + 5120 >= n_swa
     + 15). This branch comes before the existing "this context memory layout" / "scaled rotary positions" refusals,
     which would refuse rings and rope_freqs. It refuses, with the reason (ggml runs), for: attention biases / sinks,
     router biases, hot/cold expert splits, anything off the card, weights repacked for the CPU.
   - `engine_takes_windows` and `engine_step`: in a build without the qwen4exp step, they make the gemma4 engine on the
     first step or window. `engine_step` and `engine_window` fill the per-layer rows before the call, and
     `engine_window` passes `res.hidden` (hidden states after the final norm).
   Prompts longer than 16 tokens, images, several conversations and anything refused stay on ggml's graph. Both paths
   read and write the same caches (and rings, slot for slot), so they mix within one conversation.
3. Not done here: the end-to-end run of a patched tierlm on the emulator (as qwen35's build_emu_tierlm.sh does). The
   family-level checks above (standalone mode with host rows, guessing on == off) cover the engine side; the hook's
   own glue (ring size from swa_R_, the rows from the ggml table) is compiled, not run.

## Not yet

- The per-layer token table in RAM in family mode. The family reads it on the card (refused if not); the core would
  need to hand rows over (a host-side `before_step` copy of the window's rows into the scratch, as the hook does) or keep
  it in VRAM. At Q4 it is ~2.3 GB (E2B) / ~2.8 GB (E4B).
- tier T (int8 tiles) and tier B; a hand-tuned fused step (PLAN.md lists gemma4 among the most-used families).
- experts in RAM (ExpertTable slots, mailbox; `CpuExpertRecipe::GeGlu` exists), RAM layers, several conversations,
  8-bit context memory, prompt chunks (library prefill kernels exist), images (mmproj).
- The library items in KERNELS_NEEDED.md: a GeGLU experts kernel (with tier T), a softcap epilogue on the head, 512-wide
  heads and a sliding window in k_attn (no pick list), a normed-add kernel.
