# MAP: today's engine code, by layer and compartment

Agent B, compartment 1. Read from the code on branch `rebuild` (origin/engine 5bc8ae0) and the ggml fork it pins
(EHTi-Chad/ggml 16cc67d8, cloned read-only to read `tlm-engine.cu`, `ggml-tlm.h` and the fork's diff; the submodule is
not checked out in this repo). Line ranges come from `tools/cxx_index.py` (a brace counter, not a parser: ranges are
right for tierlm's style, re-run it when lines move).


**After S0/S1 (wave 2):** line numbers below are src/model.cpp and src/model.h **at c9dff09**. src/model.cpp is now
src/model/*.cpp: load.cpp (35, 41-3825), state.cpp (3826-4403), attn.cpp (4404-4923), ffn.cpp (4924-5490),
build.cpp (5491-6337), dsv4.cpp (6343-6377, 6692-7002), ink.cpp (6378-6691), mtp.cpp (6338-6342, 7003-7242),
stream.cpp (7243-7535), kv.cpp (7556-7977), step.cpp (7536-7555, 7978-8720), live.cpp (8721-8974), internal.h
(36-40, 51 and declarations). src/model.h: Hparams (51-240) is src/model/hparams.h; LoadOptions, EvalStats,
Placement (242-318, 323-364) are src/model_api.h; Model's private section is src/model/{build 583-666, experts
667-746, room 752-776, layer 777-896, load 897-962, qsa 976-989, homes 990-1018, step 1019-1048, drafting
1049-1102, engine 1103-1139, state 1140-1198}.inc. Contract names renamed in v2: WeightRef -> MatView, GgufModel ->
GgufIndex, kMaxWindow -> kWidestWindow, ExpertLayer -> ExpertBank. Today's CPU paths (split mode "layers",
TIERLM_KV_RAM) map to cpu.h's LayerHome::Cpu and LayerHome::GpuCpuAttn; the `device=cpu` mode has no new-engine
counterpart (dropped).

## Legend

**Layer** (PLAN.md architecture):
- **C** core: model-agnostic loading, placement, context memory, experts and their tiers, RAM-expert worker, graph
  cache, conversation state, platform.
- **R** repack: load-time changes of a tensor's in-memory layout.
- **K** kernel library: GPU/CPU kernels and backend capability tests.
- **F** model family: block recipes and per-family maths, tensor naming, family-specific host inputs.
- **A** app-facing API: what tools/server.cpp and tools/run.cpp call (`Model`'s public surface, the speculator, the
  tokenizer, images), plus profiling/printing.

**Compartment** (PLAN.md): 0 referee/measurement (assumed: PLAN.md names 1-9 only), 1 core and contracts,
2 loader/placement, 2b repack, 3 kernels, 4 Qwen4 decode step, 5 prompt reading, 6 drafting, 7 RAM experts, 8 AMD,
9 other families. `-` = ggml glue that is deleted with ggml, not moved.

## Summary

| File | Lines | What it is | Mostly |
|---|---|---|---|
| src/model.cpp | 8,975 | everything: load, placement, every family's graph, state, step | C 4,600 / F 3,570 / R 330 / A 105 / K 25 (by function ranges; load_once by section) |
| src/model.h | 1,202 | `Hparams` (all families' switches), `LoadOptions`, `Placement`, `Model` (public API + 600 lines of private state) | see the model.h table |
| src/model_engine.cpp | 287 | binds Model's tensors to the fork's token engine (`ggml_tlm_*`) | F/4 |
| src/model_lend.cpp | 229 | VRAM lent to experts | C/7 |
| src/model_dflash.cpp, dflash.* | 530 | DFlash 2 drafter | C/6, F/6 |
| src/moe_worker.h | 270 | RAM-expert CPU worker + fused CPU expert kernels | C/7, K/7 |
| src/speculate.* | 737 | speculative decoding policy | A/6 |
| src/backends.*, gpumem.cpp | 757 | ggml backend loading, CPU threads, system facts | C/2, C/8, A/0 (platform) |
| src/mapped_file.*, ssd_keep.* | 687 | SSD tier, RAM locking | C/2, C/7 (platform) |
| src/tokenizer.*, vec_scan.h | 862 | tokenizer, host argmax | A/1 |
| src/vision.*, image.cpp, encoder.* | 1,015 | mmproj vision encoder, BERT/nomic embeddings | C/9, F/9, A/9 |
| src/planner.cpp, model_map.cpp, gguf_read.h, gguf_split.cpp, linktest.cpp | 398 | dry-run plan, tensor roles, GGUF helpers, link test | C/2 |
| engine/quant.h, wdot.cuh, gpu.h | 594 | the new engine's seed: formats, dot products, CUDA/HIP names | K/3 |
| fork: src/ggml-cuda/tlm-engine.cu + include/ggml-tlm.h | 1,844 | **the existing Qwen4 fused decode step** (CUDA+HIP, one CUDA graph a token, PDL), on ggml's vecdotq.cuh | F/4 + K/3 (see below) |

## src/model.cpp: `Model::load_once` (lines 735-3824) by section

It is one function with ~40 lambdas sharing locals (`m`, `g`, `hp`, `opt`, `on_dev`, `hot_layers`, `skip_load`,
`mla_derive`, `ink_packs` ...). Splitting it needs a `LoadState` struct first (SPLIT_PLAN step S2).

| Lines | Section | Layer | Comp. | Splits into |
|---|---|---|---|---|
| 735-800 | pick the device(s), CPU backend, cold-offload threshold | C | 2 | device discovery (Backend) + placement options |
| 801-838 | read GGUF headers of every part (ggml contexts, no data) | C | 2 | `open_gguf` (gguf.h) |
| 839-892 | `bf16_q8` setup and `bf16_to_q8` row converter | R | 2b | repack rule "Q8FromBf16" |
| 893-920 | metadata helpers (`str`, `per_layer`, `u32`, `f32`) | C | 2 | `ModelInfo` (core.h) |
| 921-992 | common hparams, sanity limits, RoPE scaling incl. YaRN factors | F | 9 | shared `describe()` helper for all families |
| 993-1218 | variations: llama/qwen/olmoe switches, gpt-oss, gemma3, gemma4, inkling2(_loop), flint | F | 9 | each family's `describe()` |
| 1211-1261 | MLA derive plan; Inkling packs (several tensors packed into one at load) | R | 2b | family-requested repacks |
| 1262-1379 | deepseek2 (MLA sizes from tensors, grouped routing), deepseek4 (CSA/HCA, hc, hash, clamps, YaRN) | F | 9 | `describe()` |
| 1380-1417 | qwen4exp: hc, PLE n-grams, QSA | F | 4 | qwen4exp `describe()` |
| 1418-1505 | nemotron_h_moe, nemochonk (block kinds from shapes) | F | 9 | `describe()` |
| 1506-1588 | qwen35 / qwen35moe / qwen3next / qwen4exp / sensenova_loop: DeltaNet, loop folding + tensor renames, mHC, M-RoPE | F | 9 (4) | `describe()` (the qwen35 base is shared by 4 and 9) |
| 1589-1732 | MTP companion file merged in; DFlash drafter tensors added | C | 6 | drafter loading |
| 1733-1953 | tier loader: KV precision, rings, per-layer memory, split context memory decision, integrated GPU, priority groups, layer-mode order | C | 2 | placement (pure function of sizes + FamilyNeeds) |
| 1954-2055 | hot experts: usage counts, `choose_hot`, VMM lend region setup (CUDA proc addresses) | C | 7 | ExpertTable placement |
| 2056-2250 | split-context-memory reasoning text, multi-GPU layer assignment | C | 2 | placement |
| 2251-2417 | SSD tier: what goes to the drive | C | 2 | placement |
| 2418-2470 | buffer allocation; CPU repack choice | C / R | 2 / 2b | Backend alloc + repack rule "CpuRepack" |
| 2471-2767 | pinned RAM, SSD file mapping/copy, multi-GPU buffers, cold experts mapped in place | C | 2 | placement execution |
| 2768-2895 | read every tensor's bytes from the file(s) into place (hot/cold split assembly) | C | 2 | load pass (one streamed read plan) |
| 2896-2961 | MLA rearrangement executed | R | 2b | repack |
| 2962-3006 | global tensors: embedding, output (tied), final norms, hc/d4/ink/gemma4 extras | F | 9 | each family's `bind()` |
| 3007-3062 | `bind_hot`: a layer's expert tensors as VRAM part + RAM part | C | 7 | ExpertTable |
| 3063-3390 | `bind_layer`: every family's tensor names per layer | F | 9 | each family's `bind()` |
| 3391-3456 | Inkling: conv weights folded, pack views bound | R | 2b | family-requested repack |
| 3457-3479 | per-layer bind loop, SSD prefetch records | F / C | 9 / 2 | |
| 3480-3508 | SSD keep set start | C | 7 | |
| 3509-3530 | MTP block bind | F | 6 | family drafter `bind()` |
| 3531-3582 | hc norm prescale, shared-expert gate/up join (Vulkan-only paths) | R | 2b | dropped with Vulkan (rule 2) |
| 3583-3598 | looped models: per-pass layer slots | F | 9 | CacheSpec::pass |
| 3599-3624 | KV cache made (`make_kv`) | C | 2 | ContextPool |
| 3625-3691 | graph size, flash-attention switch, scheduler setup | C | - | deleted with ggml |
| 3692-3722 | prompt batch sizing, batch span | C | 5 | FamilyNeeds::prompt_rows + core policy |
| 3723-3824 | DFlash weights by name; `reserve_worst`; draft plans (own schedulers) | C | 6 / 2 | drafter bind; Scratch |

## src/model.h by part

| Lines | Part | Layer | Comp. | Note |
|---|---|---|---|---|
| 19-26 | ggml forward declarations | - | - | go with ggml |
| 51-239 | `Hparams`: one struct with every family's switches (gemma, ink, mla, hc, mhc, qsa, mamba, nemochonk, dsv4 ...) | F | 9 | MIXED: splits into a small shared `Geometry` (layers, width, heads, vocab, eps) + one private struct per family |
| 243-318 | `LoadOptions` | A | 1 | app-facing options; placement ones become core options |
| 321 | `SsdPrefetch` | C | 2 | |
| 324-328 | `EvalStats` | A | 0 | |
| 331-364 | `Placement` | C | 2 | the page's placement report |
| 368-581 | `Model` public API (load, eval, eval_ex, accept, mtp_eval, dflash_*, truncate, checkpoints, save/restore, live stats, drafting modes, resize/remake, info getters, several conversations) | A | 1 | the frozen facade (INTERFACES.md "App-facing API") |
| 584-637 | `Graph`: a built ggml graph's inputs/outputs, rollback views, routing, CPU/GPU op lists | C | - | replaced by StepIo + GraphCache |
| 639-666 | build/attn/ffn/ink/mtp declarations | F | 9 | |
| 668-689 | `LivePart`, `LiveLayer` (expert slots, maps) | C | 7 | ExpertBank |
| 690-745 | lending (`LendPart`, `LendLayer`), `KvGrow`, stream parking | C | 7 / 2 | Backend::Region |
| 752-776 | VRAM room watch state | C | 2 | |
| 777-896 | `Layer`: every family's tensor pointers in one struct (~170 fields) | F | 9 | MIXED: per-family layer structs; the hot/cold/mailbox fields (`*_xh`, `*_xc`, `map_hot`, `mb`) are core 7 |
| 897-964 | devices, scheduler, contexts, buffers, KV, graph memory, global tensors, rings | C / F | 2 / 9 | |
| 965-989 | QSA host structures | F | 4 | |
| 990-1051 | KV streaming/pieces constants, reuse key, plans | C | 2 / 1 | |
| 1052-1094 | `Dflash` runtime | C | 6 | |
| 1100-1135 | mailbox, token engine handles | C / F | 7 / 4 | |
| 1136-1199 | engine_step, step_done, cells/images, stream | C | 1 / 7 | |

## Code that mixes layers, and how it splits

1. **`Model::build` (5667-6336) + `Model::Layer` + `Hparams`**: one interpreter for all families, steered by ~80
   switches. Split: each family gets its own recipe file that calls shared block functions (attention variants,
   DeltaNet, Mamba-2, FFN/MoE, stream mixers); the switches become per-family private structs. Shared blocks go to a
   block library in the family layer (owned by 9, with 4 owning hc/PLE/QSA). The scheduler tags (`tag`, `g.owner`)
   are ggml-only and go.
2. **`Model::ffn_block` (5024-5489)**: the router and expert maths (family) are woven with five tier mechanisms (hot/cold
   split with id remaps, mailbox post/wait, prompt streaming slots, cold skip, SSD prefetch). Split: the family calls
   one block `moe(x, layer)`; the tier mechanics live behind `ExpertBank` (slot_of map, mailbox) and the kernel
   library's expert kernels read the map. The family never sees hot/cold.
3. **`Model::attn_block` (4723-4922)**: shared GQA attention + split context memory (KV in pinned RAM, attention in
   pieces combined by log-sum-exp) + CPU attention over RAM KV + QSA hooks. Split: block = attention over a `CacheView`;
   pieces/streaming become a core-chosen attention variant in the kernel library (`CacheView::in_vram`); QSA becomes the
   qwen4exp family's mask input.
4. **`Model::step` (8122-8718)**: core positions/cells/rings + qwen4exp host inputs (QSA block lists, n-gram rows) +
   engine hand-off + lend + routing feedback + tracing. Split: core step driver (StepArgs, GraphCache, sampler,
   routing feedback to ExpertTable) + `Family::before_step` for host inputs.
5. **`Model::accept`, `checkpoint`, `save`, `restore`, `draft_mark`**: KV cuts are core; DeltaNet/Mamba/PLE/Inkling undo
   copies and QSA/n-gram host state are family. Split: all conversation memory comes from the ContextPool (so the core
   can copy it); the family does `accept` (undo copies) and `save_host`/`load_host`.
6. **`load_once`**: see the section table; the split is by section into loader (2), placement (2), repack (2b),
   family describe/bind (9/4), drafters (6), experts (7).
7. **`model_engine.cpp`**: engine binding (family 4) + host embedding lookup + full logit copy. Split: becomes the
   qwen4exp Family; embedding lookup moves on the GPU; logits stay on the card for the sampler.
8. **`moe_worker.h`**: worker thread (core 7) + CPU kernels borrowed from ggml-cpu (kernel 7). Split: the kernel
   library gains CPU expert kernels; the worker calls them.
9. **`backends.cpp`, `mapped_file.*`, `gpumem.cpp`, `ssd_keep.cpp`, `moe_worker.h`, `model.cpp`** (and tools server.cpp,
   devices.cpp): OS calls (`_WIN32`, mmap, DXGI, affinity, `_mm_pause`) sit in seven source files. PLAN's fence wants them in `src/platform/` only.
10. **Vendor names**: `cuda_like` (model.cpp, model_engine.cpp), `strided_views_ok` / `joined_one_mm` (backend name
    tests), `hide_unsupported_cuda`, CUDA VMM proc addresses in load_once and make_kv. PLAN's fence: only backend
    headers may name CUDA/HIP: these become `DeviceInfo` flags.

## The fork's token engine (not in this repo, but it is compartment 4's starting point)

`src/ggml-cuda/tlm-engine.cu` (1,700 lines) + `include/ggml-tlm.h` (144) at fork commit 16cc67d8:

| Lines | What | Layer | Comp. | ggml dependency |
|---|---|---|---|---|
| 32-72 | warp/block sums and maxima, q8_1 activation store | K | 3 | `block_q8_1` layout |
| 74-121 | per-type dot product table (Q4_0, Q5_0, Q8_0, Q2_K-Q6_K, IQ4_XS, IQ4_NL, MXFP4, NVFP4) | K | 3 | **vecdotq.cuh `vec_dot_*_q8_1`, `ggml_cuda_type_traits`** |
| 124-369 | GEMV kernels (quantized and float) with fused epilogues, top-k | K | 3 | common.cuh |
| 378-551 | embedding, hc norm, hc mixer, DeltaNet conv | F/K | 4 | |
| 556-640 | DeltaNet recurrence, gate | F/K | 4 | |
| 644-947 | attention prep (q/k norm, partial NeoX RoPE), QSA score/select, attention, combine | F/K | 4 | |
| 957-1050 | experts gate/up (SwiGLU) and down, per-expert scales | F/K | 4 | |
| 1056-1126 | PLE n-gram block | F/K | 4 | |
| 1134-1675 | `Engine`: buffers, record (all launches), create, step (capture once, replay) | F | 4 | none beyond the above |
| ggml-tlm.h | the binding structs (`ggml_tlm_model`, `_layer`, `_mat`, `_exp`) | F | 4 | none (C types) |

Porting it off ggml means: replace `vecdotq.cuh` with `engine/wdot.cuh` (different activation block: ggml's q8_1 is
32 int8 + half2, wdot's A8g is 48 bytes with two half sums), and replace `common.cuh` helpers.

## How tools call the engine (the app-facing surface to freeze)

`tools/server.cpp` uses `Model` through: `load`, `eval`, `eval_seqs`, `eval_ex`, `reset`, `seq_reset`, `seq_truncate`,
`seq_past`, `truncate`, `checkpoint`, `checkpoint_pos`, `checkpoint_before`, `save`, `restore`, `resize_ctx`,
`remake_kv`, `add_image`, `has_positions3`, `set_live_frozen`, `live_stats`, `reset_live_stats`, `take_extra_counts`,
`movement`, `stats`, `reset_stats`, and ~25 read-only getters (`placement`, `max_ctx`, `n_past`, `kv_type`,
`kv_stream`, `kv_bytes*`, `device_*`, `on_gpu`, `has_mtp`, `has_dflash`, `dflash_*`, `flash_attn`, `batch`,
`experts_default`, `vram_short_mb`, `limit_hide_mb`, `ssd_keep_stats`, `ctx_in_use`, `weights_bytes`,
`ram_table_bytes`, `arch`, `integrated_gpu`). It samples on the host (tools/server.cpp ~396-500) and drives
`Speculator`. It also reads GGUF headers itself (`gguf_*`, ~50 calls: setup screen, model list) and lists devices
(`ggml_backend_dev_*`, ~40 calls). `tools/run.cpp` uses `Tokenizer::from_gguf`, `Model::load`, `Model::eval` only.
Other tools that use ggml directly: attn_check, kbench, dflash_check, kv, inspect, devices, logits, measure_text.h.

## Every function, by file

### src/model.cpp (8975 lines)

| Lines | Kind | Name | Layer | Comp. | Note |
|---|---|---|---|---|---|
| 38-40 | fn | `cuda_like` | K | 3/8 | vendor test by device name; becomes DeviceInfo::vendor (backend only) |
| 45-48 | fn | `arch_supported` | C | 1 | becomes the family registry (make_family) |
| 49-49 | fn | `supported_archs` | C | 1 | becomes the family registry (make_family) |
| 59-68 | fn | `link_gbs` | C | 2 | PCIe speed: a placement input |
| 69-106 | fn | `link_gbs_measure` | C | 2 | PCIe speed: a placement input |
| 108-112 | fn | `Model::ink_fa` | F | 9 |  |
| 114-116 | fn | `Model::ram_table_bytes` | C | 2 |  |
| 118-163 | fn | `Model::~Model` | C | 2 | frees ggml buffers/contexts: rewritten, not moved |
| 168-228 | fn | `Model::mb_setup` | C | 7 | mailbox + CPU worker setup; takes CPU kernels from ggml-cpu by proc address today |
| 234-255 | fn | `dflash_companion` | C | 6 | companion-file discovery (drafters) |
| 262-330 | fn | `mtp_companion` | C | 6 | companion-file discovery (drafters) |
| 343-346 | fn | `limit_like_card` | C | 2 | load-with-measured-VRAM-reserve retry loop |
| 347-523 | fn | `Model::load` | C | 2 | load-with-measured-VRAM-reserve retry loop |
| 536-546 | fn | `Model::room_others` | C | 2 | VRAM watch; uses gpumem.cpp (platform) |
| 548-567 | fn | `Model::room_start` | C | 2 | VRAM watch; uses gpumem.cpp (platform) |
| 569-697 | fn | `Model::check_room` | C | 2 | VRAM watch; uses gpumem.cpp (platform) |
| 701-722 | fn | `auto_gpu` | C | 2 | device choice; names vendors by device name: split device facts into DeviceInfo |
| 726-733 | fn | `engine_for` | C | 2 | device choice; names vendors by device name: split device facts into DeviceInfo |
| 735-3824 | fn | `Model::load_once` | C | 2 | MIXED, 3,090 lines: see the section table below |
| 3830-3880 | fn | `Model::pin_cpu_layers` | C | - | ggml scheduler glue: deleted with ggml |
| 3883-3901 | fn | `Model::alloc_cells` | C | 1 | conversation cells (several conversations share the cache) |
| 3903-3917 | fn | `Model::free_cells_from` | C | 1 | conversation cells (several conversations share the cache) |
| 3921-3935 | fn | `Model::rope_truncate` | C | 1 | MIXED: image words are core; 3-part positions are the qwen35/qwen4exp family's (9) |
| 3937-3941 | fn | `Model::image_of` | C | 1 | MIXED: image words are core; 3-part positions are the qwen35/qwen4exp family's (9) |
| 3943-3947 | fn | `Model::find_image` | C | 1 | MIXED: image words are core; 3-part positions are the qwen35/qwen4exp family's (9) |
| 3949-3969 | fn | `Model::add_image` | C | 1 | MIXED: image words are core; 3-part positions are the qwen35/qwen4exp family's (9) |
| 3971-3971 | fn | `Model::cells_end` | C | 1 | conversation cells (several conversations share the cache) |
| 3973-3986 | fn | `Model::clear_state` | C | 1 | conversation cells (several conversations share the cache) |
| 3988-3996 | fn | `Model::loop_states_of` | F | 9 | looped/Inkling inputs |
| 4000-4065 | fn | `Model::fill_masks` | C | 1 | host-built masks: in the new engine kernels mask from positions (StepArgs); goes away |
| 4070-4108 | fn | `Model::fill_ink_inputs` | F | 9 | looped/Inkling inputs |
| 4110-4115 | fn | `Model::seq_reset` | C | 1 | conversation state over the context pool; MIXED: recurrent undo and QSA/n-gram host state are family's (Family::accept/save_host) |
| 4117-4123 | fn | `Model::seq_truncate` | C | 1 | conversation state over the context pool; MIXED: recurrent undo and QSA/n-gram host state are family's (Family::accept/save_host) |
| 4125-4132 | fn | `Model::reset` | C | 1 | conversation state over the context pool; MIXED: recurrent undo and QSA/n-gram host state are family's (Family::accept/save_host) |
| 4134-4167 | fn | `Model::checkpoint` | C | 1 | conversation state over the context pool; MIXED: recurrent undo and QSA/n-gram host state are family's (Family::accept/save_host) |
| 4169-4198 | fn | `Model::truncate` | C | 1 | conversation state over the context pool; MIXED: recurrent undo and QSA/n-gram host state are family's (Family::accept/save_host) |
| 4203-4210 | fn | `runs_of` | C | 1 | conversation state over the context pool; MIXED: recurrent undo and QSA/n-gram host state are family's (Family::accept/save_host) |
| 4212-4252 | fn | `Model::save` | C | 1 | conversation state over the context pool; MIXED: recurrent undo and QSA/n-gram host state are family's (Family::accept/save_host) |
| 4254-4310 | fn | `Model::restore` | C | 1 | conversation state over the context pool; MIXED: recurrent undo and QSA/n-gram host state are family's (Family::accept/save_host) |
| 4312-4312 | fn | `Model::kv_type` | C | 2 |  |
| 4314-4318 | fn | `Model::draft_ok` | C | 6 | self-draft mark/rewind of the model's own memory |
| 4320-4366 | fn | `Model::draft_mark` | C | 6 | self-draft mark/rewind of the model's own memory |
| 4368-4382 | fn | `Model::draft_rewind` | C | 6 | self-draft mark/rewind of the model's own memory |
| 4384-4393 | fn | `Model::has_split_experts` | C | 7 |  |
| 4395-4397 | fn | `Model::integrated_gpu` | C | 2 |  |
| 4399-4402 | fn | `Model::device_memory` | C | 2 |  |
| 4413-4460 | fn | `Model::attn_mla` | F | 9 | block: MLA (deepseek2) |
| 4468-4471 | fn | `qsa_op` | F | 4 | QSA indexer on the CPU (ggml custom op): becomes a GPU kernel (K/3) driven by the qwen4exp family |
| 4474-4487 | fn | `qsa_rotate` | F | 4 | QSA indexer on the CPU (ggml custom op): becomes a GPU kernel (K/3) driven by the qwen4exp family |
| 4488-4493 | fn | `qsa_rms` | F | 4 | QSA indexer on the CPU (ggml custom op): becomes a GPU kernel (K/3) driven by the qwen4exp family |
| 4494-4501 | fn | `Model::qsa_block_key` | F | 4 | QSA indexer on the CPU (ggml custom op): becomes a GPU kernel (K/3) driven by the qwen4exp family |
| 4503-4564 | fn | `Model::qsa_mask` | F | 4 | QSA indexer on the CPU (ggml custom op): becomes a GPU kernel (K/3) driven by the qwen4exp family |
| 4574-4622 | fn | `Model::qsa_mask_gpu` | F | 4 | QSA masks from ggml ops on the GPU |
| 4629-4666 | fn | `Model::attn_gemma4` | F | 9 | block: Gemma 4 attention (per-layer head sizes, shared KV, V norm) |
| 4673-4721 | fn | `Model::attn_nc` | F | 9 | block: sparse MQA with indexer (nemochonk) |
| 4723-4922 | fn | `Model::attn_block` | F | 9 | MIXED: the shared GQA attention block (families 4, 9) + split context memory streaming/pieces (core 2) + QSA hooks (4) + CPU-attention-over-RAM-KV (2) |
| 4929-4951 | fn | `distinct_ids` | C | 7 | expert-tier bookkeeping as ggml custom ops (ids remap, SSD prefetch) |
| 4957-4966 | fn | `drop_unweighted_ids` | C | 7 | expert-tier bookkeeping as ggml custom ops (ids remap, SSD prefetch) |
| 4968-4978 | fn | `skip_zero_ids` | C | 7 | expert-tier bookkeeping as ggml custom ops (ids remap, SSD prefetch) |
| 4984-5017 | fn | `prefetch_experts` | C | 7 | expert-tier bookkeeping as ggml custom ops (ids remap, SSD prefetch) |
| 5020-5023 | fn | `routing_fused` | K | 3 | is the fused router kernel available |
| 5024-5489 | fn | `Model::ffn_block` | F | 9 | MIXED, 466 lines: routing maths + expert FFN + shared expert (family blocks, 9/4) interleaved with hot/cold split, mailbox, prompt streaming, cold skip, SSD prefetch (core 7) |
| 5500-5503 | fn | `hc_fused` | F | 4 | block: hyper-connection stream mixer (qwen4exp) |
| 5506-5516 | fn | `hc_mean` | F | 4 | block: hyper-connection stream mixer (qwen4exp) |
| 5519-5523 | fn | `hc_parts` | F | 4 | block: hyper-connection stream mixer (qwen4exp) |
| 5524-5531 | fn | `hc_inject` | F | 4 | block: hyper-connection stream mixer (qwen4exp) |
| 5533-5533 | fn | `whole` | F | 4 | block: hyper-connection stream mixer (qwen4exp) |
| 5544-5555 | fn | `hc_norm` | F | 4 | block: hyper-connection stream mixer (qwen4exp) |
| 5559-5562 | fn | `joined_one_mm` | K | 3 | backend capability tests by name (CUDA vs Vulkan) |
| 5563-5566 | fn | `Model::strided_views_ok` | K | 3 | backend capability tests by name (CUDA vs Vulkan) |
| 5574-5597 | fn | `hc_read` | F | 4 | block: hyper-connection stream mixer (qwen4exp) |
| 5601-5621 | fn | `Model::read_out` | C | 1 | device->host output copy |
| 5623-5665 | fn | `Model::profile_step` | A | 0 | TIERLM_PROFILE printing |
| 5667-6336 | fn | `Model::build` | F | 9 | MIXED, 670 lines: the one recipe interpreter for every family (embedding, PLE, mHC, NemoChonk streams, GDP, Mamba-2, DeltaNet, attention, FFN, Gemma 4 PLE, final norm, logits); also scheduler tags (ggml) and DFlash taps (6) |
| 6350-6376 | fn | `d4_hc_weights` | F | 9 | deepseek4 recipe (own builder) |
| 6380-6690 | fn | `Model::ink_layers` | F | 9 | inkling2 recipe (own builder) |
| 6692-7001 | fn | `Model::build_dsv4` | F | 9 | deepseek4 recipe (own builder) |
| 7006-7006 | fn | `mtp_gpu_pick` | K | 6 | argmax on the GPU: becomes the sampler (sampler.h) |
| 7007-7015 | fn | `Model::mtp_pick_nodes` | K | 6 | argmax on the GPU: becomes the sampler (sampler.h) |
| 7017-7102 | fn | `Model::build_mtp` | F | 6 | MTP draft block recipe (qwen35*/qwen4exp/sensenova) |
| 7104-7241 | fn | `Model::mtp_eval` | C | 6 | MIXED: drafter step driver + ggml plans |
| 7250-7351 | fn | `Model::setup_stream` | C | 7 | prompt batches stream RAM experts into two VRAM slots (used by 5) |
| 7353-7357 | fn | `Model::stream_ready` | C | 7 | prompt batches stream RAM experts into two VRAM slots (used by 5) |
| 7359-7370 | fn | `Model::stream_send` | C | 7 | prompt batches stream RAM experts into two VRAM slots (used by 5) |
| 7380-7477 | fn | `Model::reserve_worst` | C | 2 | worst-case compute memory: becomes Scratch sizing from FamilyNeeds |
| 7479-7489 | fn | `Model::kv_staging_bytes` | C | 2 | split context memory (KV in pinned RAM streamed) |
| 7490-7490 | fn | `Model::kv_chunk_any` | C | 2 | split context memory (KV in pinned RAM streamed) |
| 7491-7515 | fn | `Model::kv_chunk_rows` | C | 2 | split context memory (KV in pinned RAM streamed) |
| 7519-7523 | fn | `Model::kv_stream_batch_cap` | C | 2 | split context memory (KV in pinned RAM streamed) |
| 7525-7534 | fn | `Model::batch_at` | C | 5 | prompt step size by context span |
| 7537-7550 | fn | `Model::eval` | A | 1 | the app-facing API (frozen facade) |
| 7552-7554 | fn | `Model::eval_batch` | A | 1 | the app-facing API (frozen facade) |
| 7559-7713 | fn | `Model::make_kv` | C | 2 | context-memory pool (grow, rings, resize, remake) |
| 7718-7749 | fn | `Model::kv_ensure` | C | 2 | context-memory pool (grow, rings, resize, remake) |
| 7751-7755 | fn | `Model::kv_unmapped` | C | 2 | context-memory pool (grow, rings, resize, remake) |
| 7757-7759 | fn | `Model::ringed` | C | 2 | context-memory pool (grow, rings, resize, remake) |
| 7761-7783 | fn | `Model::kv_bytes_per_token` | C | 2 | context-memory pool (grow, rings, resize, remake) |
| 7785-7790 | fn | `Model::free_kv` | C | 2 | context-memory pool (grow, rings, resize, remake) |
| 7796-7880 | fn | `Model::resize_ctx` | C | 2 | context-memory pool (grow, rings, resize, remake) |
| 7882-7921 | fn | `Model::remake_kv` | C | 2 | context-memory pool (grow, rings, resize, remake) |
| 7924-7937 | fn | `Model::qsa_make_blocks` | F | 4 | QSA host key store <-> GPU |
| 7941-7959 | fn | `Model::qsa_upload_blocks` | F | 4 | QSA host key store <-> GPU |
| 7961-7976 | fn | `Model::qsa_upload` | F | 4 | QSA host key store <-> GPU |
| 7978-7980 | fn | `Model::release_pending` | C | 1 |  |
| 7988-8007 | fn | `Model::copy_many` | C | 1 |  |
| 8009-8032 | fn | `Model::accept` | C | 1 | MIXED: KV cut (core) + DeltaNet/PLE/Inkling undo copies (family: Family::accept) |
| 8034-8039 | fn | `Model::eval_ex` | A | 1 | the app-facing API (frozen facade) |
| 8041-8079 | fn | `Model::eval_seqs` | A | 1 | the app-facing API (frozen facade) |
| 8083-8087 | fn | `Model::drop_reuse` | C | 1 | graph reuse cache (ggml): becomes GraphCache |
| 8089-8094 | fn | `Model::drop_plan` | C | 1 | graph reuse cache (ggml): becomes GraphCache |
| 8096-8096 | fn | `Model::drop_plans` | C | 1 | graph reuse cache (ggml): becomes GraphCache |
| 8100-8120 | fn | `Model::step_done` | C | 1 |  |
| 8122-8718 | fn | `Model::step` | C | 1 | MIXED, 597 lines: positions/cells/rings (core), QSA and n-gram host inputs (family 4), engine hand-off, lend, routing feedback (7), tracing (0) |
| 8729-8973 | fn | `Model::adapt_hot` | C | 7 | live expert moves between steps |

### src/model_engine.cpp (287 lines)

| Lines | Kind | Name | Layer | Comp. | Note |
|---|---|---|---|---|---|
| 22-24 | fn | `cuda_like` | K | 8 | duplicate of model.cpp's |
| 28-33 | fn | `Model::engine_free` | F | 4 | binds Model tensors to ggml_tlm_model: becomes the qwen4exp Family::bind |
| 36-40 | fn | `on_card` | F | 4 | binds Model tensors to ggml_tlm_model: becomes the qwen4exp Family::bind |
| 41-46 | fn | `mat` | F | 4 | binds Model tensors to ggml_tlm_model: becomes the qwen4exp Family::bind |
| 47-52 | fn | `exps` | F | 4 | binds Model tensors to ggml_tlm_model: becomes the qwen4exp Family::bind |
| 53-53 | fn | `f32p` | F | 4 | binds Model tensors to ggml_tlm_model: becomes the qwen4exp Family::bind |
| 57-196 | fn | `Model::engine_make` | F | 4 | binds Model tensors to ggml_tlm_model: becomes the qwen4exp Family::bind |
| 199-285 | fn | `Model::engine_step` | F | 4 | MIXED: host embedding/n-gram lookup (family) + full-logit copy (goes: sampler on GPU) |

### src/model_lend.cpp (229 lines)

| Lines | Kind | Name | Layer | Comp. | Note |
|---|---|---|---|---|---|
| 13-17 | fn | `Model::lent_experts` | C | 7 | VRAM lent to experts (needs Backend::reserve/map) |
| 19-24 | fn | `Model::lent_bytes` | C | 7 |  |
| 28-47 | fn | `Model::lend_maps` | C | 7 |  |
| 51-74 | fn | `Model::lend_drop` | C | 7 |  |
| 79-158 | fn | `Model::lend_fill` | C | 7 |  |
| 163-193 | fn | `Model::lend_before_step` | C | 7 |  |
| 197-201 | fn | `Model::lend_after_alloc` | C | 7 |  |
| 204-215 | fn | `Model::stream_park` | C | 7 |  |
| 218-227 | fn | `Model::stream_unpark` | C | 7 |  |

### src/model_dflash.cpp (224 lines)

| Lines | Kind | Name | Layer | Comp. | Note |
|---|---|---|---|---|---|
| 19-19 | fn | `Model::dflash_config` | C | 6 | DFlash drafter runtime (ggml graphs) |
| 20-20 | fn | `Model::dflash_path` | C | 6 |  |
| 21-21 | fn | `Model::dflash_tap_width` | C | 6 |  |
| 23-26 | fn | `Model::dflash_forget` | C | 6 |  |
| 28-130 | fn | `Model::dflash_runtime` | C | 6 |  |
| 132-168 | fn | `Model::dflash_context` | C | 6 |  |
| 170-222 | fn | `Model::dflash_guess` | C | 6 |  |

### src/moe_worker.h (270 lines)

| Lines | Kind | Name | Layer | Comp. | Note |
|---|---|---|---|---|---|
| 35-38 | type | `MoeCpuFns` | K | 7 | CPU expert kernels; borrow ggml-cpu vec_dot/from_float/swiglu through proc address |
| 40-47 | type | `MoeFused` | K | 7 | CPU expert kernels; borrow ggml-cpu vec_dot/from_float/swiglu through proc address |
| 49-53 | fn | `moe_row_gu` | K | 7 | CPU expert kernels; borrow ggml-cpu vec_dot/from_float/swiglu through proc address |
| 57-94 | fn | `moe_fused_a` | K | 7 | CPU expert kernels; borrow ggml-cpu vec_dot/from_float/swiglu through proc address |
| 98-135 | fn | `moe_fused_b` | K | 7 | CPU expert kernels; borrow ggml-cpu vec_dot/from_float/swiglu through proc address |
| 137-149 | type | `MoeJob` | C | 7 | the CPU worker thread; MoeJob holds a ggml CPU graph (fallback path) |
| 151-159 | type | `MoeJobs` | C | 7 | the CPU worker thread; MoeJob holds a ggml CPU graph (fallback path) |
| 153-158 | fn | `MoeJobs::~MoeJobs` | C | 7 | the CPU worker thread; MoeJob holds a ggml CPU graph (fallback path) |
| 161-165 | fn | `moe_pause` | C | 7 | the CPU worker thread; MoeJob holds a ggml CPU graph (fallback path) |
| 167-268 | type | `MoeWorker` | C | 7 | the CPU worker thread; MoeJob holds a ggml CPU graph (fallback path) |
| 168-169 | fn | `MoeWorker::MoeWorker` | C | 7 | the CPU worker thread; MoeJob holds a ggml CPU graph (fallback path) |
| 170-173 | fn | `MoeWorker::~MoeWorker` | C | 7 | the CPU worker thread; MoeJob holds a ggml CPU graph (fallback path) |
| 174-174 | fn | `MoeWorker::backend` | C | 7 | the CPU worker thread; MoeJob holds a ggml CPU graph (fallback path) |
| 177-182 | fn | `MoeWorker::take_stats` | C | 7 | the CPU worker thread; MoeJob holds a ggml CPU graph (fallback path) |
| 184-188 | fn | `MoeWorker::begin` | C | 7 | the CPU worker thread; MoeJob holds a ggml CPU graph (fallback path) |
| 191-203 | fn | `MoeWorker::end` | C | 7 | the CPU worker thread; MoeJob holds a ggml CPU graph (fallback path) |
| 205-228 | fn | `MoeWorker::process` | C | 7 | the CPU worker thread; MoeJob holds a ggml CPU graph (fallback path) |
| 229-261 | fn | `MoeWorker::loop` | C | 7 | the CPU worker thread; MoeJob holds a ggml CPU graph (fallback path) |

### src/speculate.h (183 lines)

| Lines | Kind | Name | Layer | Comp. | Note |
|---|---|---|---|---|---|
| 26-33 | type | `SpecStats` | A | 6 |  |
| 35-181 | type | `Speculator` | A | 6 |  |
| 67-67 | fn | `Speculator::set_sampling` | A | 6 |  |
| 68-68 | fn | `Speculator::clear_sampling` | A | 6 |  |
| 79-79 | fn | `Speculator::set_adaptive` | A | 6 |  |
| 80-80 | fn | `Speculator::adaptive` | A | 6 |  |
| 81-81 | fn | `Speculator::adaptive_most` | A | 6 |  |
| 87-87 | fn | `Speculator::set_self_draft` | A | 6 |  |
| 88-88 | fn | `Speculator::self_draft` | A | 6 |  |
| 92-92 | fn | `Speculator::set_draft_source` | A | 6 |  |
| 96-96 | fn | `Speculator::set_lookup` | A | 6 |  |
| 97-97 | fn | `Speculator::lookup` | A | 6 |  |
| 103-103 | fn | `Speculator::state` | A | 6 |  |
| 104-104 | fn | `Speculator::set_state` | A | 6 |  |
| 107-111 | fn | `Speculator::mark` | A | 6 |  |
| 113-113 | fn | `Speculator::stats` | A | 6 |  |
| 116-121 | fn | `Speculator::forget_after` | A | 6 |  |
| 122-122 | fn | `Speculator::reset_stats` | A | 6 |  |
| 144-144 | fn | `Speculator::mtp_pend_drop` | A | 6 |  |

### src/speculate.cpp (554 lines)

| Lines | Kind | Name | Layer | Comp. | Note |
|---|---|---|---|---|---|
| 13-16 | fn | `Speculator::Speculator` | A | 6 | the speculator: policy over Model API (guess count, sampling, lookup) |
| 17-17 | fn | `Speculator::~Speculator` | A | 6 |  |
| 19-104 | fn | `Speculator::prompt` | A | 6 |  |
| 108-123 | fn | `Speculator::lookup_guesses` | A | 6 |  |
| 126-133 | fn | `Speculator::draw` | A | 6 |  |
| 135-138 | fn | `Speculator::prob_of` | A | 6 |  |
| 140-142 | fn | `Speculator::self_draft_ok` | A | 6 |  |
| 147-153 | fn | `self_cut` | A | 6 |  |
| 155-160 | fn | `Speculator::dfl_flush` | A | 6 |  |
| 162-542 | fn | `Speculator::step` | A | 6 |  |
| 545-552 | fn | `Speculator::mtp_flush` | A | 6 |  |

### src/dflash.h (75 lines)

| Lines | Kind | Name | Layer | Comp. | Note |
|---|---|---|---|---|---|
| 26-35 | type | `DflashConfig` | C | 6 |  |
| 41-47 | type | `DflashLayer` | C | 6 |  |
| 48-51 | type | `DflashWeights` | C | 6 |  |
| 63-73 | type | `DflashSelector` | C | 6 |  |

### src/dflash.cpp (231 lines)

| Lines | Kind | Name | Layer | Comp. | Note |
|---|---|---|---|---|---|
| 16-20 | fn | `read_text` | C | 6 | drafter files (JSON, safetensors header) |
| 22-61 | fn | `DflashConfig::from_json_file` | C | 6 | drafter files (JSON, safetensors header) |
| 63-95 | fn | `read_safetensors_header` | C | 6 | drafter files (JSON, safetensors header) |
| 98-100 | fn | `rnorm` | F | 6 | DFlash drafter recipe (ggml ops) |
| 102-114 | fn | `dflash_ctx_nodes` | F | 6 | DFlash drafter recipe (ggml ops) |
| 118-139 | fn | `block_conv` | F | 6 | DFlash drafter recipe (ggml ops) |
| 141-191 | fn | `dflash_block_nodes` | F | 6 | DFlash drafter recipe (ggml ops) |
| 193-193 | fn | `bf16f` | C | 6 | candidate selector walk (host) |
| 195-229 | fn | `DflashSelector::walk` | C | 6 | candidate selector walk (host) |

### src/backends.cpp (620 lines)

| Lines | Kind | Name | Layer | Comp. | Note |
|---|---|---|---|---|---|
| 45-45 | fn | `set_detailed_log` | A | 0 |  |
| 46-46 | fn | `detailed_log` | A | 0 |  |
| 50-54 | fn | `log_filter` | A | 0 |  |
| 66-93 | fn | `cpu_feats` | C | 8 | picking ggml engine DLLs and hiding unsupported NVIDIA cards: replaced by Backend discovery (device_count/open_backend) |
| 95-121 | fn | `cpu_engine_order` | C | 8 | picking ggml engine DLLs and hiding unsupported NVIDIA cards: replaced by Backend discovery (device_count/open_backend) |
| 122-126 | fn | `exe_dir` | C | 8 | picking ggml engine DLLs and hiding unsupported NVIDIA cards: replaced by Backend discovery (device_count/open_backend) |
| 128-147 | fn | `load_backends_selectively` | C | 8 | picking ggml engine DLLs and hiding unsupported NVIDIA cards: replaced by Backend discovery (device_count/open_backend) |
| 162-185 | fn | `built_archs` | C | 8 | picking ggml engine DLLs and hiding unsupported NVIDIA cards: replaced by Backend discovery (device_count/open_backend) |
| 188-196 | fn | `covered` | C | 8 | picking ggml engine DLLs and hiding unsupported NVIDIA cards: replaced by Backend discovery (device_count/open_backend) |
| 203-218 | fn | `open_nvml` | C | 8 | picking ggml engine DLLs and hiding unsupported NVIDIA cards: replaced by Backend discovery (device_count/open_backend) |
| 219-225 | fn | `sym` | C | 8 | picking ggml engine DLLs and hiding unsupported NVIDIA cards: replaced by Backend discovery (device_count/open_backend) |
| 226-233 | fn | `set_env` | C | 8 | picking ggml engine DLLs and hiding unsupported NVIDIA cards: replaced by Backend discovery (device_count/open_backend) |
| 234-273 | fn | `hide_unsupported_cuda` | C | 8 | picking ggml engine DLLs and hiding unsupported NVIDIA cards: replaced by Backend discovery (device_count/open_backend) |
| 275-275 | fn | `set_process_env` | C | 8 | picking ggml engine DLLs and hiding unsupported NVIDIA cards: replaced by Backend discovery (device_count/open_backend) |
| 278-278 | fn | `skipped_cuda_gpus` | C | 8 | picking ggml engine DLLs and hiding unsupported NVIDIA cards: replaced by Backend discovery (device_count/open_backend) |
| 280-289 | fn | `cuda_built_for` | C | 8 | picking ggml engine DLLs and hiding unsupported NVIDIA cards: replaced by Backend discovery (device_count/open_backend) |
| 291-303 | fn | `load_backends` | C | 8 | picking ggml engine DLLs and hiding unsupported NVIDIA cards: replaced by Backend discovery (device_count/open_backend) |
| 305-310 | fn | `cpu_dev` | C | 7 | CPU threads for the RAM-expert worker; platform calls (affinity) go to src/platform |
| 312-312 | fn | `cpu_backend_init` | C | 7 | CPU threads for the RAM-expert worker; platform calls (affinity) go to src/platform |
| 314-314 | fn | `cpu_buffer_type` | C | 7 | CPU threads for the RAM-expert worker; platform calls (affinity) go to src/platform |
| 323-323 | fn | `cpu_pools` | C | 7 | CPU threads for the RAM-expert worker; platform calls (affinity) go to src/platform |
| 324-324 | fn | `cpu_pools_mu` | C | 7 | CPU threads for the RAM-expert worker; platform calls (affinity) go to src/platform |
| 325-331 | fn | `cpu_has_openmp` | C | 7 | CPU threads for the RAM-expert worker; platform calls (affinity) go to src/platform |
| 334-386 | fn | `fast_cpus` | C | 7 | CPU threads for the RAM-expert worker; platform calls (affinity) go to src/platform |
| 389-392 | fn | `fast_flag` | C | 7 | CPU threads for the RAM-expert worker; platform calls (affinity) go to src/platform |
| 394-394 | fn | `set_fast_cores` | C | 7 | CPU threads for the RAM-expert worker; platform calls (affinity) go to src/platform |
| 395-395 | fn | `fast_cores_on` | C | 7 | CPU threads for the RAM-expert worker; platform calls (affinity) go to src/platform |
| 397-451 | fn | `set_n_threads` | C | 7 | CPU threads for the RAM-expert worker; platform calls (affinity) go to src/platform |
| 453-462 | fn | `forget_cpu_backend` | C | 7 | CPU threads for the RAM-expert worker; platform calls (affinity) go to src/platform |
| 464-476 | fn | `cpu_features` | A | 0 | Copy specs; platform |
| 480-518 | fn | `cpu_name` | A | 0 | Copy specs; platform |
| 520-548 | fn | `os_name` | A | 0 | Copy specs; platform |
| 551-551 | fn | `cuda_ver` | A | 0 | Copy specs; platform |
| 554-571 | fn | `cuda_runtime_version` | A | 0 | Copy specs; platform |
| 574-595 | fn | `system_specs` | A | 0 | Copy specs; platform |
| 597-616 | fn | `add_rpc_server` | C | 2 | RPC devices (tests); the two-model lock |
| 618-618 | fn | `device_mutex` | C | 2 | RPC devices (tests); the two-model lock |

### src/gpumem.cpp (70 lines)

| Lines | Kind | Name | Layer | Comp. | Note |
|---|---|---|---|---|---|
| 21-68 | fn | `process_vram_bytes` | C | 2 | platform (DXGI): this process's VRAM; moves to src/platform |

### src/mapped_file.h (70 lines)

| Lines | Kind | Name | Layer | Comp. | Note |
|---|---|---|---|---|---|
| 10-35 | type | `MappedFile` | C | 2 |  |
| 18-18 | fn | `MappedFile::data` | C | 2 |  |
| 19-19 | fn | `MappedFile::size` | C | 2 |  |
| 20-20 | fn | `MappedFile::path` | C | 2 |  |

### src/mapped_file.cpp (321 lines)

| Lines | Kind | Name | Layer | Comp. | Note |
|---|---|---|---|---|---|
| 30-35 | fn | `widen` | C | 2 | platform (mmap, prefetch, RAM locking): SSD tier; moves to src/platform |
| 38-84 | fn | `MappedFile::open` | C | 2 |  |
| 86-95 | fn | `MappedFile::~MappedFile` | C | 2 |  |
| 97-107 | fn | `MappedFile::prefetch` | C | 2 |  |
| 109-119 | fn | `MappedFile::prefetch_many` | C | 2 |  |
| 121-158 | fn | `list_drives` | C | 2 |  |
| 160-166 | fn | `drive_space` | C | 2 |  |
| 168-183 | fn | `flush_to_disk` | C | 2 |  |
| 189-195 | fn | `set_kept` | C | 2 |  |
| 198-233 | fn | `keep_in_ram` | C | 2 |  |
| 235-243 | fn | `release_kept_ram` | C | 2 |  |
| 245-262 | fn | `reserve_ram` | C | 2 |  |
| 264-301 | fn | `ram_room` | C | 2 |  |
| 303-321 | fn | `ram_now` | C | 2 |  |

### src/ssd_keep.h (63 lines)

| Lines | Kind | Name | Layer | Comp. | Note |
|---|---|---|---|---|---|
| 23-61 | type | `SsdKeep` | C | 7 |  |
| 43-43 | fn | `SsdKeep::active` | C | 7 |  |

### src/ssd_keep.cpp (233 lines)

| Lines | Kind | Name | Layer | Comp. | Note |
|---|---|---|---|---|---|
| 22-29 | fn | `page_size` | C | 7 | SSD tier keep set (busiest SSD experts locked in RAM) |
| 31-34 | fn | `SsdKeep::enabled` | C | 7 |  |
| 36-47 | fn | `SsdKeep::~SsdKeep` | C | 7 |  |
| 49-63 | fn | `SsdKeep::add_layer` | C | 7 |  |
| 65-81 | fn | `SsdKeep::start` | C | 7 |  |
| 83-101 | fn | `SsdKeep::picked` | C | 7 |  |
| 103-107 | fn | `SsdKeep::is_kept` | C | 7 |  |
| 109-119 | fn | `SsdKeep::stats` | C | 7 |  |
| 123-135 | fn | `SsdKeep::lock_expert` | C | 7 |  |
| 137-149 | fn | `SsdKeep::unlock_expert` | C | 7 |  |
| 151-166 | fn | `SsdKeep::run` | C | 7 |  |
| 168-231 | fn | `SsdKeep::rebalance` | C | 7 |  |

### src/planner.cpp (61 lines)

| Lines | Kind | Name | Layer | Comp. | Note |
|---|---|---|---|---|---|
| 7-9 | fn | `tier_name` | C | 2 | dry-run tier plan (tierlm-plan); the real placement is in load_once |
| 12-21 | fn | `priority` | C | 2 |  |
| 23-59 | fn | `make_plan` | C | 2 |  |

### src/model_map.cpp (101 lines)

| Lines | Kind | Name | Layer | Comp. | Note |
|---|---|---|---|---|---|
| 11-23 | fn | `role_name` | C | 2 | tensor roles from names (tierlm-inspect/plan); seed of Role assignment |
| 25-36 | fn | `classify` | C | 2 |  |
| 38-49 | fn | `get_u32` | C | 2 |  |
| 51-99 | fn | `load_model_map` | C | 2 |  |

### src/gguf_read.h (98 lines)

| Lines | Kind | Name | Layer | Comp. | Note |
|---|---|---|---|---|---|
| 16-16 | fn | `key_name` | C | 2 | typed reads over gguf_context: folds into GgufIndex |
| 18-25 | fn | `whole_type` | C | 2 |  |
| 26-26 | fn | `number_type` | C | 2 |  |
| 27-27 | fn | `is_array` | C | 2 |  |
| 30-45 | fn | `element` | C | 2 |  |
| 47-51 | fn | `element_int` | C | 2 |  |
| 54-58 | fn | `int_val` | C | 2 |  |
| 59-63 | fn | `num_val` | C | 2 |  |
| 64-64 | fn | `bool_val` | C | 2 |  |
| 65-68 | fn | `str_val` | C | 2 |  |
| 71-71 | fn | `arr_n` | C | 2 |  |
| 72-72 | fn | `num_array` | C | 2 |  |
| 73-73 | fn | `str_array` | C | 2 |  |
| 74-76 | fn | `need_num_array` | C | 2 |  |
| 77-83 | fn | `arr_int` | C | 2 |  |
| 84-88 | fn | `arr_num` | C | 2 |  |
| 89-93 | fn | `arr_str` | C | 2 |  |
| 96-96 | fn | `clamp_int` | C | 2 |  |

### src/gguf_split.cpp (54 lines)

| Lines | Kind | Name | Layer | Comp. | Note |
|---|---|---|---|---|---|
| 13-16 | fn | `gguf_is_later_part` | C | 2 | split-GGUF part discovery (gguf_*) |
| 18-52 | fn | `gguf_split_info` | C | 2 |  |

### src/tokenizer.h (87 lines)

| Lines | Kind | Name | Layer | Comp. | Note |
|---|---|---|---|---|---|
| 12-85 | type | `Tokenizer` | A | 1 |  |
| 26-26 | fn | `Tokenizer::added_max_len` | A | 1 |  |
| 34-36 | fn | `Tokenizer::strip_len` | A | 1 |  |
| 37-37 | fn | `Tokenizer::add_bos` | A | 1 |  |
| 41-41 | fn | `Tokenizer::added_tokens` | A | 1 |  |
| 42-42 | fn | `Tokenizer::token_type` | A | 1 |  |
| 48-48 | fn | `Tokenizer::is_control` | A | 1 |  |
| 49-49 | fn | `Tokenizer::find` | A | 1 |  |
| 51-51 | fn | `Tokenizer::bos` | A | 1 |  |
| 52-52 | fn | `Tokenizer::eos` | A | 1 |  |
| 53-53 | fn | `Tokenizer::eot` | A | 1 |  |
| 54-54 | fn | `Tokenizer::chat_template` | A | 1 |  |
| 55-55 | fn | `Tokenizer::spm` | A | 1 |  |
| 56-56 | fn | `Tokenizer::wordpiece` | A | 1 |  |
| 57-57 | fn | `Tokenizer::cls` | A | 1 |  |
| 58-58 | fn | `Tokenizer::sep` | A | 1 |  |
| 59-59 | fn | `Tokenizer::vocab_size` | A | 1 |  |

### src/tokenizer.cpp (740 lines)

| Lines | Kind | Name | Layer | Comp. | Note |
|---|---|---|---|---|---|
| 20-30 | fn | `in` | A | 1 | tokenizer (reads vocab via gguf_*: needs GgufIndex) |
| 31-31 | fn | `is_letter` | A | 1 |  |
| 32-32 | fn | `is_number` | A | 1 |  |
| 33-33 | fn | `is_space` | A | 1 |  |
| 34-34 | fn | `is_mark` | A | 1 |  |
| 35-35 | fn | `is_punct` | A | 1 |  |
| 36-36 | fn | `is_ctrl_char` | A | 1 |  |
| 37-37 | fn | `is_zspace` | A | 1 |  |
| 38-38 | fn | `is_other` | A | 1 |  |
| 42-58 | fn | `utf8_decode` | A | 1 |  |
| 60-68 | fn | `utf8_encode` | A | 1 |  |
| 72-103 | fn | `pretokenize_gpt2` | A | 1 |  |
| 109-167 | fn | `pretokenize_llama3` | A | 1 |  |
| 184-275 | fn | `pretokenize_o200k` | A | 1 |  |
| 283-350 | fn | `pretokenize_deepseek_v3` | A | 1 |  |
| 354-483 | fn | `Tokenizer::from_gguf` | A | 1 |  |
| 485-516 | fn | `Tokenizer::bpe` | A | 1 |  |
| 518-537 | fn | `Tokenizer::encode_plain` | A | 1 |  |
| 541-607 | fn | `Tokenizer::spm` | A | 1 |  |
| 617-674 | fn | `Tokenizer::wpm` | A | 1 |  |
| 676-678 | fn | `Tokenizer::encode` | A | 1 |  |
| 680-704 | fn | `Tokenizer::encode_from` | A | 1 |  |
| 706-730 | fn | `Tokenizer::decode_append` | A | 1 |  |
| 732-738 | fn | `Tokenizer::decode` | A | 1 |  |

### src/vision.h (108 lines)

| Lines | Kind | Name | Layer | Comp. | Note |
|---|---|---|---|---|---|
| 31-34 | type | `Image` | A | 9 |  |
| 45-106 | type | `Vision` | A | 9 |  |
| 55-60 | type | `Prepared` | A | 9 |  |
| 59-59 | fn | `Vision::Prepared::tokens` | A | 9 |  |
| 67-67 | fn | `Vision::out_dim` | A | 9 |  |
| 68-68 | fn | `Vision::merge` | A | 9 |  |
| 69-69 | fn | `Vision::patch` | A | 9 |  |
| 70-70 | fn | `Vision::min_tokens` | A | 9 |  |
| 71-71 | fn | `Vision::max_tokens` | A | 9 |  |
| 72-72 | fn | `Vision::device_name` | A | 9 |  |
| 73-73 | fn | `Vision::weight_bytes` | A | 9 |  |
| 74-74 | fn | `Vision::on_gpu` | A | 9 |  |
| 76-76 | fn | `Vision::gpu_helps` | A | 9 |  |
| 77-77 | fn | `Vision::last_helped` | A | 9 |  |
| 82-85 | type | `Block` | A | 9 |  |

### src/vision.cpp (551 lines)

| Lines | Kind | Name | Layer | Comp. | Note |
|---|---|---|---|---|---|
| 19-52 | type | `Keys` | C | 9 | mmproj loading (own ggml backend/scheduler) |
| 21-24 | fn | `Keys::str` | C | 9 | mmproj loading (own ggml backend/scheduler) |
| 25-39 | fn | `Keys::num` | C | 9 | mmproj loading (own ggml backend/scheduler) |
| 41-44 | fn | `Keys::inum` | C | 9 | mmproj loading (own ggml backend/scheduler) |
| 45-51 | fn | `Keys::floats` | C | 9 | mmproj loading (own ggml backend/scheduler) |
| 54-57 | fn | `projector_of` | C | 9 | mmproj loading (own ggml backend/scheduler) |
| 61-109 | fn | `resize_bicubic` | A | 9 | image preprocessing (host) |
| 112-125 | fn | `read_floats` | C | 9 | mmproj loading (own ggml backend/scheduler) |
| 129-140 | fn | `is_vision_file` | C | 9 | mmproj loading (own ggml backend/scheduler) |
| 142-153 | fn | `Vision::~Vision` | C | 9 | mmproj loading (own ggml backend/scheduler) |
| 155-326 | fn | `Vision::load` | C | 9 | mmproj loading (own ggml backend/scheduler) |
| 328-332 | fn | `Vision::release_gpu` | C | 9 | mmproj loading (own ggml backend/scheduler) |
| 334-350 | fn | `Vision::resized` | A | 9 | image preprocessing (host) |
| 352-357 | fn | `Vision::tokens_for` | A | 9 | image preprocessing (host) |
| 359-387 | fn | `Vision::prepare` | A | 9 | image preprocessing (host) |
| 389-549 | fn | `Vision::encode` | F | 9 | ViT recipe (ggml graph) |

### src/encoder.h (70 lines)

| Lines | Kind | Name | Layer | Comp. | Note |
|---|---|---|---|---|---|
| 25-68 | type | `Encoder` | A | 9 |  |
| 37-37 | fn | `Encoder::arch` | A | 9 |  |
| 38-38 | fn | `Encoder::device_name` | A | 9 |  |
| 39-39 | fn | `Encoder::n_embd` | A | 9 |  |
| 40-40 | fn | `Encoder::max_tokens` | A | 9 |  |
| 41-41 | fn | `Encoder::pooling` | A | 9 |  |
| 42-42 | fn | `Encoder::weight_bytes` | A | 9 |  |
| 43-43 | fn | `Encoder::on_gpu` | A | 9 |  |
| 47-53 | type | `Layer` | A | 9 |  |

### src/encoder.cpp (246 lines)

| Lines | Kind | Name | Layer | Comp. | Note |
|---|---|---|---|---|---|
| 14-14 | fn | `is_encoder_arch` | C | 9 | embedding model loading (own ggml backend) |
| 16-23 | fn | `Encoder::~Encoder` | C | 9 | embedding model loading (own ggml backend) |
| 25-163 | fn | `Encoder::load` | C | 9 | embedding model loading (own ggml backend) |
| 165-244 | fn | `Encoder::embed` | F | 9 | BERT / nomic-bert recipe (ggml graph) |

### src/ngram.h (76 lines)

| Lines | Kind | Name | Layer | Comp. | Note |
|---|---|---|---|---|---|
| 13-74 | type | `NgramHash` | F | 4 | Flash-Next/Qwen4 n-gram hashing (host) |
| 19-24 | fn | `NgramHash::splitmix64` | F | 4 |  |
| 25-30 | fn | `NgramHash::prime` | F | 4 |  |
| 32-46 | fn | `NgramHash::init` | F | 4 |  |
| 48-50 | fn | `NgramHash::set` | F | 4 |  |
| 51-51 | fn | `NgramHash::heads` | F | 4 |  |
| 53-73 | fn | `NgramHash::rows` | F | 4 |  |

### src/vec_scan.h (35 lines)

| Lines | Kind | Name | Layer | Comp. | Note |
|---|---|---|---|---|---|
| 11-21 | fn | `vec_max` | A | 1 | host max/argmax of a logit row |
| 25-33 | fn | `vec_argmax` | A | 1 |  |

### src/linktest.cpp (84 lines)

| Lines | Kind | Name | Layer | Comp. | Note |
|---|---|---|---|---|---|
| 13-82 | fn | `link_test` | C | 2 | PCIe link test (ggml buffers) |

### src/image.cpp (40 lines)

| Lines | Kind | Name | Layer | Comp. | Note |
|---|---|---|---|---|---|
| 14-17 | fn | `image_size` | A | 9 | image decoding (stb) |
| 19-38 | fn | `decode_image` | A | 9 |  |

### engine/quant.h (228 lines)

| Lines | Kind | Name | Layer | Comp. | Note |
|---|---|---|---|---|---|
| 30-34 | type | `Type` | K | 3 | GGUF block formats, host decode (no ggml) |
| 37-59 | fn | `type_info` | K | 3 |  |
| 60-60 | fn | `is_float_type` | K | 3 |  |
| 61-61 | fn | `is_block_type` | K | 3 |  |
| 62-62 | fn | `row_bytes` | K | 3 |  |
| 65-81 | fn | `h2f` | K | 3 |  |
| 82-82 | fn | `bf2f` | K | 3 |  |
| 83-88 | fn | `e8m0_half` | K | 3 |  |
| 89-94 | fn | `ue4m3_half` | K | 3 |  |
| 95-100 | fn | `f8e4m3` | K | 3 |  |
| 109-115 | fn | `iq4nl` | K | 3 |  |
| 116-122 | fn | `fp4` | K | 3 |  |
| 124-124 | fn | `rd16` | K | 3 |  |
| 125-128 | fn | `k4_scale_min` | K | 3 |  |
| 131-219 | fn | `deq` | K | 3 |  |
| 222-226 | type | `A8` | K | 3 |  |

### engine/wdot.cuh (273 lines)

| Lines | Kind | Name | Layer | Comp. | Note |
|---|---|---|---|---|---|
| 23-23 | fn | `h2f_d` | K | 3 | per-format dot products with A8 activations (tier P) |
| 25-25 | fn | `h2f_d` | K | 3 |  |
| 27-27 | fn | `ld16` | K | 3 |  |
| 28-30 | fn | `ld32a2` | K | 3 |  |
| 31-33 | fn | `ld32b` | K | 3 |  |
| 35-35 | fn | `a_q` | K | 3 |  |
| 36-36 | fn | `a_s` | K | 3 |  |
| 37-37 | fn | `a_i` | K | 3 |  |
| 40-40 | fn | `nib` | K | 3 |  |
| 42-46 | fn | `tab4` | K | 3 |  |
| 50-62 | type | `W` | K | 3 |  |
| 52-61 | fn | `W::half` | K | 3 |  |
| 63-72 | type | `W` | K | 3 |  |
| 65-71 | fn | `W::half` | K | 3 |  |
| 73-82 | type | `W` | K | 3 |  |
| 75-81 | fn | `W::half` | K | 3 |  |
| 84-86 | fn | `hi5` | K | 3 |  |
| 87-97 | type | `W` | K | 3 |  |
| 89-96 | fn | `W::half` | K | 3 |  |
| 98-108 | type | `W` | K | 3 |  |
| 100-107 | fn | `W::half` | K | 3 |  |
| 109-118 | type | `W` | K | 3 |  |
| 111-117 | fn | `W::half` | K | 3 |  |
| 119-128 | type | `W` | K | 3 |  |
| 121-127 | fn | `W::half` | K | 3 |  |
| 129-141 | type | `W` | K | 3 |  |
| 131-140 | fn | `W::half` | K | 3 |  |
| 142-154 | type | `W` | K | 3 |  |
| 144-153 | fn | `W::half` | K | 3 |  |
| 155-171 | type | `W` | K | 3 |  |
| 157-170 | fn | `W::half` | K | 3 |  |
| 172-191 | type | `W` | K | 3 |  |
| 174-190 | fn | `W::half` | K | 3 |  |
| 192-203 | type | `W` | K | 3 |  |
| 194-202 | fn | `W::half` | K | 3 |  |
| 204-216 | type | `W` | K | 3 |  |
| 206-215 | fn | `W::half` | K | 3 |  |
| 217-241 | type | `W` | K | 3 |  |
| 219-240 | fn | `W::half` | K | 3 |  |
| 245-252 | fn | `row_half` | K | 3 |  |
| 256-269 | fn | `a8_store` | K | 3 |  |

### engine/gpu.h (93 lines)

| Lines | Kind | Name | Layer | Comp. | Note |
|---|---|---|---|---|---|
| 78-93 | fn | `tlm_dp4a` | K | 3/8 | CUDA/HIP names from one source |
