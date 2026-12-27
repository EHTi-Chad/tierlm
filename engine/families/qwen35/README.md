# engine/families/qwen35: Qwen3.5 / 3.6 / 3.8 and Qwen3-Next on the ggml-free engine (phase 8)

**Status (Dec 20).** The decode step for GGUF architectures `qwen35` (dense), `qwen35moe` and `qwen3next` runs as a
recipe of engine/kernels' shared blocks. It runs windows of 1-16 tokens with one graph per width. It has the tlm::Family
interface (describe, role_of, bind, record_decode[_traced], accept, accept_on_device, reset, trace points with `final`)
and a standalone mode for `TIERLM_ENGINE=2`. Each row's hidden state after the final norm is written out for the MTP
block. Nothing in engine/kernels, src/ or the qwen4exp folder was changed.

Verified on the host emulator only: no GPU here, real model files not tried, nvcc / hipcc not run. The kernels compile
with clang for sm_75/86/89/120 (ptxas 12.8) and gfx1100-1201 (HIP shim), and the host side compiles against the CUDA 12.8
headers. The TIERLM_ENGINE=2 hook (q35_hook.patch, not applied to src/) ran end to end through a tierlm-logits built on
the emulator from a copy of src/:
- logits within 2e-6 of the numpy reference;
- greedy output with guessing identical to without on all four tiny models;
- no fallbacks to ggml's graph.

| File | What |
|---|---|
| q35.h | plain C++ API: `Model` (weights, caches, settings as device addresses and GGUF type numbers), `Options`, `Engine` (standalone and family modes) |
| q35_engine.cu | host side: the recipe (below), arena, one graph per width and undo setting (standalone), commit, check G hashing |
| q35_kernels.cuh | the four small kernels the library has no shared version of: step args, embedding rows, SwiGLU to 8-bit, FFN add (KERNELS_NEEDED.md) |
| family.cpp | `tlm::Family` registered for `qwen35`, `qwen35moe`, `qwen3next` |
| KERNELS_NEEDED.md | what the kernel library lacks for these families, flagged for it |
| CMAKE_CHANGES.md | the CMake lines for the integrator |
| q35_hook.patch | the src/model_engine.cpp change that routes `TIERLM_ENGINE=2` to this step (not applied) |
| tests/ | make_tiny.py (4 tiny models + numpy references), emu_test.cpp (fake core on the emulator), compile_check.cu, build_emu_tierlm.sh + e2e_tierlm.sh (tierlm with the hook on the emulator) |

## The recipe (one window of W tokens, every launch reads W from device memory)

| Block | Launches | Library kernel |
|---|---|---|
| embedding row from the token id | 1 | `k_q35_embed` (here) |
| per layer: RMS norm (N1, the per-copy norm with one copy) | 1 | `k_hc_norm` |
| DeltaNet (3 of 4 layers) | q\|k\|v (+z) and beta/alpha products, causal conv + SiLU in the epilogue: 1-2 launches; the memory + gated norm (silu(z)): 1; conv commit (plain windows): 1; out product added back: 1 | `k_wgemv_epi` WE_CONV/STORE, `k_gdn`, `k_gdn_conv_commit`, WE_INJECT |
| gated attention (every 4th) | q\|gate, k, v products: 1-2; q/k norms, partial NeoX rope, f16 cache: 1; attention in 32 parts: 1; combine x sigmoid(gate): 1; out added back: 1 | `k_attn_prep`, `k_attn<128/256>`, `k_attn_comb` |
| RMS norm (post_attention_norm) | 1 | `k_hc_norm` |
| dense SwiGLU (qwen35) | 2: the experts kernels with the shared slot alone (topk 0) | `k_exp_gate_up`, `k_exp_down` |
| MoE (qwen35moe, qwen3next) | router + top-k + shared-gate row: 1; grouped gate/up (shared expert as the extra slot): 1; down + combine + add: 1. A shared expert of another type or width: +4 (products, `k_q35_swiglu_q`, down, `k_q35_ffn_add`) | `k_router` (softmax, renormalised), `k_exp_gate_up`, `k_exp_down` |
| final norm, head product into the logits | 2 | `k_hc_norm`, WE_STORE |

That is about 8 launches a DeltaNet layer and 9 an attention layer with MoE, all in one captured graph. Tier P only by
default. `TIERLM_Q35_TIER_T=<width>` turns on the T products and experts from that width; it is untested here (as for
qwen4exp, T isn't bit-identical to P by design).

Undo works as in qwen4exp, but with no undo copies. An undoable window leaves the DeltaNet memories and convolution
inputs alone. Its inputs (raw q|k|v|z, post-convolution q|k|v, beta/alpha) stay in its own per-layer scratch. The commit
replays the kept tokens with `k_gdn<false,true>` + `k_gdn_conv_commit`, in the same order, so the state equals
one-token steps bit for bit. In family mode every window of 2+ tokens is recorded undo-style, with the commit by
`n_keep` in the same graph (n for a plain window, 0 for a check, whose accept commits later). So one graph a width serves
both. A 1-token window writes the state directly.

Family interface details:
- caches: per DeltaNet layer the memory (part 0, [Hv][128][128] f32) and the conv inputs (part 1). Per attention layer
  keys and values (parts 0, 1, f16 rows).
- scratch: one decode scratch at width 16. A check's DeltaNet inputs live there until its accept.
- `tap_width = E`: StepIo::taps gets each row's hidden state after the final norm when the core gives taps.
- trace points: `attn_out-L`, `ffn_out-L` for every layer, then `final` (ggml's TIERLM_TRACE names).
- role_of (placement priority, check P): DeltaNet layers' `attn_qkv` / `attn_gate` / `attn_qkv_gate` are Recurrent,
  `ffn_gate_inp_shexp` is SharedExpert, and the MTP block's layer (`blk.<n_layer>.*`) is Draft.
- refused (the old path runs the model): weights or caches off the card, more than one conversation, scaled rotary
  positions, older Qwen3-Next files (`ssm_in`), convolution bias, attention biases or sinks, NVFP4 per-expert scales.

## Tests (host emulator, `make test`)

`tests/make_tiny.py` writes the four variants of tests/tiny_qwen35.py (dense; MoE with experts apart and a shared
expert; MoE with gate_up joined; Qwen3-Next with grouped heads and `ssm_ba`). Its shapes are below what the kernels take,
so these are at the smallest shapes the kernels take: width 256, DeltaNet heads 128, attention heads 128 with a rotated
size of 32. The files use the converter's layouts plus an MTP block that must be ignored, and mixed weight types (Q8_0,
Q5_0, Q5_1, Q4_0, Q4_1, MXFP4, F16, F32). Each model gets two numpy references: *model* (float32 arithmetic) and
*engine-shaped* (every product's input rounded to 8-bit blocks where the engine rounds it). `emu_test` runs each through
the registry on a fake core: 21 steps, 58 tokens (width 1, plain windows of 2 and 4, checks of 3, 5, 6, 8 and 16 with 0-16
kept).

Results (Dec 20, this tree):

| Check | dense | moe | moe_fused | next |
|---|---|---|---|---|
| numpy *model* vs tierlm's ggml CPU path (`/tmp/rb-build/tierlm-logits`, f32 cache), last-token logits, 1-17 tokens, batch and `--step` | 1.2-2.7e-2, top equal | 1.5-2.8e-2 | 1.3-2.5e-2 | 2.1-2.9e-2 |
| per point with the engine's stream and state fed in (`--forced`): logits worst | 2.6e-7 | 2.6e-7 | 2.0e-7 | 2.3e-7 |
| same, block outputs: median / worst / points over 1e-4 | 3e-7 / 7.8e-4 / 3 of 522 | 3e-7 / 5.7e-4 / 1 | 3e-7 / 8.9e-4 / 2 | 3e-7 / 1.5e-5 / 0 |
| windows 2-16 vs one token at a time, tier P (kept tokens, state through checks and accepts) | 47/47 bit-identical | 47/47 | 47/47 | 47/47 |
| standalone mode vs family mode: logits rows, hidden rows (= `final`) | 58/58, 58/58 bit-identical | 58/58 | 58/58 | 58/58 |
| free running vs engine-shaped reference, logits worst (8-bit flips compound) | 9.4e-3 | 1.2e-2 | 1.7e-2 | 1.5e-2 |

How to read these:
- The ggml comparison is about 8-bit rounding's own size. ggml rounds activations to 8 bits too; the model reference
  doesn't. The bar is 1.5 x the spread between the two numpy references, floor 3e-2. Two prompts were skipped because a
  router pick sat within 1% of the next expert, which 8-bit rounding can swap.
- The forced check's few points over 1e-4 are single 8-bit rounding flips. A value lands within float rounding of a .5
  boundary; each flip is one 1/127 step on one number.
- Free running against the *model* reference drifts further (2.75e-1 on the MoE models). Without 8-bit rounding the
  reference picks other experts after a few tokens. That number is reported, not gated.
- emu_test also checks role_of on 8 names (8/8).

`make check-cuda check-hip check-host`: the family's kernels plus the experts kernels with float weights (new usage, for
F16/BF16/F32 dense FFNs) compile for sm_75, sm_86, sm_89, sm_120 and gfx1100-1201. q35_engine.cu's host side compiles
against the CUDA 12.8 runtime headers.

## Routing TIERLM_ENGINE=2 to it (for the integrator)

1. CMake: CMAKE_CHANGES.md section 1 adds `tlm_qwen35` and `TIERLM_Q35_ENGINE=1` on tierlm_core (CUDA or ROCm builds).
2. src/model_engine.cpp: `git apply engine/families/qwen35/q35_hook.patch`. It touches only that file and is inert
   without `TIERLM_Q35_ENGINE`. Checked with `g++ -fsyntax-only` against this tree's src/ and ggml headers, with
   TIERLM_Q35_ENGINE alone, with it plus TIERLM_Q4X_ENGINE, with TIERLM_Q35_EMU, and with none. The pieces:
   - includes `families/qwen35/q35.h`. Adds wrappers `q35_step` / `q35_window` / `q35_accept` / `q35_error` / `q35_free`
     with the token engine's signatures. The engine takes the host's embedding rows, as engine_step / engine_window
     already make them.
   - `engine_make`: with `TIERLM_ENGINE=2` and arch `qwen35` / `qwen35moe` / `qwen3next`, it passes the qwen4exp-only
     arch check. Then, after the shared checks (one card, no RAM experts, f16 cache, one conversation, no scaled rope),
     it builds a `tlm::q35::Model` straight from `layers_`, `out_norm_`, `output_`:
     - each layer's tensors;
     - `conv_states[0]` / `ssm_states[0]`, the same memories ggml's graph uses;
     - `k_cache` / `v_cache` with `nb[2]` as the row.
     It makes the engine, sets `tlm_step_` / `tlm_window_` / `tlm_accept_` / `tlm_err_` / `tlm_free_`, and leaves the
     MTP, check-on-card and DFlash handles null. It refuses with the reason (ggml runs) for: `ssm_in`, conv bias,
     attention bias / sinks / QSA, hot/cold expert splits, router biases, expert scales, anything off the card.
   - `engine_takes_windows` and `engine_step`: in a build without the qwen4exp step, they make the qwen35 engine on the
     first step or window.
   - `engine_window` passes `res.hidden` to the engine (the hidden states after the final norm, which `mtp_eval`
     reads). Steps that want DFlash taps go to ggml.
   - `engine_step`: a 1-token step at position 0 zeroes the running states first, as `engine_window` already does.
     This also fixes the qwen4exp path, which can start a conversation with a 1-token step on stale state.
   Prompts longer than 16 tokens, images (M-RoPE positions), several conversations and anything refused stay on ggml's
   graph. Both paths read and write the same caches and memories, so they mix within one conversation, as for qwen4exp.
3. Checked end to end on the host emulator. `tests/build_emu_tierlm.sh`:
   - copies src/, applies the patch, and compiles model_engine.cpp with `-DTIERLM_Q35_ENGINE=1 -DTIERLM_Q35_EMU=1`;
   - compiles q35_engine.cu as C++ with `TLM_HOST_EMU`;
   - relinks tierlm-logits from a default CPU build of this tree (`build-q35`).
   Runs need `TIERLM_NO_REPACK=1`. Otherwise ggml repacks Q4_0-type weights for the CPU and the hook refuses them, saying
   so. A first run without that check gave NaNs; the check was added after it. On a card nothing is repacked. Results
   (Dec 20):
   - Logits for a 7-token prompt match the engine-shaped numpy reference within 1.6-2.0e-6 on the four tiny models, both
     as one window and one token at a time (`--step`).
   - `tests/e2e_tierlm.sh` (24 tokens, prompt 5 9 13): greedy output with guessing equals the output without, for every
     model. It was tried with scripted guesses wrong at depths 2-6 (3, 8 and 15 a check), prompt lookup, and the file's
     MTP block. The MTP block runs on ggml's `mtp_eval`, reading the engine's hidden states. 0 fallbacks to ggml's graph.
   - Against ggml's plain output the tokens part after 14, 4, 19 and 24 (all) of 24. Checked on moe at the parting token:
     the top two logits are 1.0e-2 (ggml) and 3.8e-3 (engine) of the logit range apart. The two paths round
     activations to 8 bits differently, so a near-tie can go either way.
   - With random weights the MTP block's guesses are never kept, on ggml's path too (accepted 0 of 69 both ways).
   Not run: tests/tiny_qwen35.py itself (its models are below the kernels' shapes), GPU builds of the patched tierlm.

## MTP status for these models

The files carry one MTP draft block (X4) after the real layers: `blk.<n_layer>` with a gated-attention layer, its FFN
(dense or MoE with a shared expert), `nextn.eh_proj`, `nextn.enorm`, `nextn.hnorm`, `nextn.shared_head_norm`, and the
model's head.
- The family ignores it. `n_layer = block_count - nextn_predict_layers`, its tensors are Draft for placement, and
  `drafter()` returns null.
- On the engine today: the hidden state the block reads (after the final norm) is written every step: standalone
  `step(..., hidden)`, family StepIo::taps. Tested equal, bit for bit, to the `final` trace point. With the patch, checks
  of MTP guesses can run on the engine while the block's own draft step stays on ggml's `mtp_eval`.
- The draft step on the engine is not done. It needs no new kernel:
  - two `k_hc_norm` launches (embedding row with enorm, hidden with hnorm) write the two halves of one 8-bit [2E] input;
  - `eh_proj` product;
  - the layer body above, with its own KV cache (a Rows cache at layer n_layer);
  - `shared_head_norm` and the head, the pick on the card (sampler.cuh's pick, as qwen4exp's `mtp_step`).
  Then a chained version (k guesses a graph) as qwen4exp's `mtp_chain`. The ggml path's numpy reference for it is
  `mtp_reference` in tests/tiny_qwen35.py.
- DFlash drafters for these models: none known; taps are not written.

## Not yet

- tier T (int8 tiles) parity and tier B; hand-tuned fused step (PLAN.md lists qwen35/qwen35moe among the most-used).
- experts in RAM (ExpertTable slots, mailbox), RAM layers, several conversations, 8-bit context memory, prompt chunks
  (library prefill kernels exist), M-RoPE image positions, Qwen3-Next `ssm_in` files.
- Qwen3-Next's `ssm_ba` runs as 2 x Hk row segments (8 small launches a layer at Hk = 16): a load-time repack would make
  it one (KERNELS_NEEDED.md item 7).
- sensenova_loop (qwen35 + loop + mHC): engine/families/sensenova, in the shared step (q4x).
