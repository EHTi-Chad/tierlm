# What tierlm takes from ggml today, and what replaces it

Agent B, compartment 1. The inventory for removing ggml (PLAN rule 3). Read from `src/`, `tools/` and the pinned fork
(EHTi-Chad/ggml at 16cc67d8; base ggml da8e2a54). Counts are call sites (`grep`), not unique lines.

## Size of it

- **345 distinct ggml/gguf names** used across src/ and tools/; **~4,500 call sites**, of which model.cpp has 3,537.
- **~75 distinct graph operations** (the maths), listed in section F.
- Files that include ggml: model.cpp, model.h, model_engine.cpp, model_lend.cpp, model_dflash.cpp, dflash.*, moe_worker.h,
  backends.*, vision.*, encoder.*, tokenizer.cpp, model_map.cpp, gguf_read.h, gguf_split.*, linktest.cpp, and tools
  server.cpp, attn_check, kbench, dflash_check, kv, inspect, devices, logits, measure_text.h, rpc_server.
- What ggml does for tierlm that is not a call: the CUDA, HIP, Vulkan and CPU kernels of every op (including the
  tensor-core matrix kernels prompts use), op fusion inside ggml-cuda, CUDA graph capture, the CPU/GPU scheduler that
  splits a graph between devices, per-ISA CPU engine DLLs, and the GGUF reader.
- **The fork is bigger than docs/GGML_CHANGES.md says.** That doc and `docs/ggml-tierlm.patch` list changes 1-17
  (about 1,100 lines, 28 files). The pinned fork differs from its base in **46 files, +4,083 / -135 lines**: also the
  MoE mailbox ops, a VMM region for lending and growing memory, a q8_1 activation cache, tq8, CPU kernel exports by
  proc address, and the 1,700-line token engine (`tlm-engine.cu`). This inventory uses the fork.

## The inventory

Compartments: 1 core/contracts, 2 loader/placement, 2b repack, 3 kernels, 4 Qwen4 step, 5 prompt, 6 drafting,
7 RAM experts, 8 AMD, 9 other families, 0 referee/tools.

### A. GGUF reading

| ggml today | Used by | Replacement | Comp. |
|---|---|---|---|
| `gguf_init_from_file`, `gguf_free`, `gguf_find_key`, `gguf_get_kv_type`, `gguf_get_val_{u8,u16,u32,i32,u64,i64,f32,f64,bool,str,data}`, `gguf_get_arr_{n,type,data,str}`, `gguf_get_n_kv`, `gguf_get_key`, `gguf_type_name` (~250 sites) | model.cpp (hparams 893-1588), gguf_read.h, tokenizer.cpp, vision.cpp, encoder.cpp, model_map.cpp, server.cpp (setup screen, model list), tools kv/inspect | `tlm::GgufModel` (include/tlm/gguf.h) and `ModelInfo` (core.h) | 2 |
| `gguf_get_n_tensors`, `gguf_get_tensor_{name,offset,size,type}`, `gguf_find_tensor`, `gguf_get_data_offset`, `no_alloc` ggml contexts of tensor descriptors | model.cpp 801-838, vision, encoder, model_map | `GgufModel::tensors()` -> `TensorDesc` | 2 |
| `gguf_split` / `gguf_split_info`, `gguf_is_later_part` (tierlm's own over gguf_*) | gguf_split.cpp, server.cpp | part discovery inside `open_gguf` | 2 |
| Fork change 5 (type numbers checked before use), `GGML_TYPE_F8_E4M3` = 43 (picked from upstream) | every load | `open_gguf` refuses unknown type numbers; engine/quant.h has T_F8_E4M3 | 2 |
| safetensors header (DFlash drafter, tierlm's own `read_safetensors_header`) | dflash.cpp | stays tierlm's own (not ggml) | 6 |

### B. Tensor descriptors and contexts

| ggml today | Replacement | Comp. |
|---|---|---|
| `ggml_context`, `ggml_init`, `ggml_free`, `ggml_tensor` (1,281 sites), `ggml_new_tensor_{1d,2d,3d}`, `ggml_get_tensor`, `ggml_get_first/next_tensor`, `ggml_set_name`, `ggml_get_name`, `ggml_dup_tensor` | `TensorDesc` + `TensorTable` (tensor.h); per-family layer structs of `WeightRef` | 1, 2 |
| `ggml_nbytes`, `ggml_nelements`, `ggml_element_size`, `ggml_row_size`, `ggml_type_size`, `ggml_type_name`, `ggml_is_quantized`, `ggml_n_dims`, `ggml_is_contiguous` | `tlm::type_info`, `row_bytes` (engine/quant.h); TensorDesc fields | 3 |
| views over packed/joined tensors (`pack_views_`, `join_ctx_`, `lend_ctx_`), `ggml_backend_tensor_alloc` | WeightRef offsets into the same memory | 2b |

### C. Devices

| ggml today | Replacement | Comp. |
|---|---|---|
| `ggml_backend_load_all`, `ggml_backend_load`, `ggml_backend_reg_*`, `ggml_backend_dev_{count,get,by_name,by_type,name,description,type,memory,init,backend_reg,supports_op,host_buffer_type,get_extra_bufts}` (~170 sites in model.cpp, backends.cpp, vision, encoder, server.cpp, devices.cpp) | `tlm::device_count`, `open_backend`, `DeviceInfo` (backend.h) | 3, 8 |
| `GGML_BACKEND_DEVICE_TYPE_{CPU,GPU,IGPU}`; device-name tests (`cuda_like`, "Vulkan", "ROCm") | `DeviceInfo::vendor`, `arch`, tier flags | 3, 8 |
| `hide_unsupported_cuda` (NVML + CUDA_VISIBLE_DEVICES before ggml-cuda starts), `cuda_built_for` | Backend discovery skips cards without a build for their arch | 8 |
| `ggml_backend_vk_*` (Vulkan device list) | none: no Vulkan (rule 2) | - |
| RPC devices (`ggml_backend_rpc_*`, tools/rpc_server.cpp) | none planned (tests only today) | - |

### D. Memory and copies

| ggml today | Replacement | Comp. |
|---|---|---|
| `ggml_backend_buft_alloc_buffer(_n)`, `ggml_backend_alloc_ctx_tensors(_from_buft)`, `buffer_{free,clear,get_base,get_size,get_type,set_usage,is_host,name}`, `buft_{name,get_alignment,get_alloc_size,get_device}` | `Backend::alloc/free` (MemKind Device/Pinned/Mapped); placement lays tensors into big allocations itself | 2, 3 |
| `ggml_backend_dev_host_buffer_type` (pinned host memory for RAM weights and the CPU's working memory) | `MemKind::Pinned` | 3 |
| `ggml_backend_cpu_buffer_from_ptr` over tierlm's own `MappedFile` (SSD tier, cold experts mapped in place) | `TensorDesc::host` pointing into the mapping | 2 |
| Fork: `ggml_backend_cuda_vmm_{granularity,buffer_alloc,commit,decommit}`, `ggml_backend_cuda_trim_pools`, `ggml_cuda_vmm_region` (lending, growing KV), `ggml_backend_sched_release_buffers` | `Backend::reserve/map/unmap/release` (`Region`) | 3, 8 |
| Fork: `ggml_backend_moe_mailbox_alloc/free` (mapped pinned memory) | `MemKind::Mapped` + `device_alias` | 7 |
| `ggml_backend_tensor_{set,get,set_async,get_async,memset,copy,copy_async}`, `ggml_backend_event_{new,record,wait,free}`, `ggml_backend_synchronize` (~180 sites) | `Backend::copy/zero/event/record/wait/sync` | 3 |

### E. Graphs, scheduling and execution

| ggml today | Replacement | Comp. |
|---|---|---|
| `ggml_new_graph_custom`, `ggml_build_forward_expand`, `ggml_graph_{node,n_nodes,overhead}`, `ggml_set_input/output`, graph scratch memory per kind (`graph_mem_`) | families enqueue kernels directly (`record_decode`, `record_prompt`) | 4, 5, 9 |
| `ggml_backend_sched_{new,free,reserve,reserve_size,alloc_graph,graph_compute,reset,synchronize,set_tensor_backend,get_tensor_backend,set_eval_callback,get_buffer_size,get_n_splits,get_n_copies,get_backend,get_n_backends}` (~80 sites) | no scheduler: placement is explicit; working memory is `Scratch` sized from `FamilyNeeds`; one queue per card | 1, 2 |
| Fork: `ggml_backend_sched_set_overlap` (change 3: CPU and GPU halves of a split layer at once), `ggml_backend_sched_profile` (change 2) | RAM experts through the mailbox (CPU and GPU at once by design); timing in the referee's tools | 7, 0 |
| `ggml_gallocr_*` (the worker's per-layer CPU graphs) | direct calls into CPU expert kernels | 7 |
| `ggml_backend_graph_compute` (worker, vision, encoder) | direct kernel calls | 7, 9 |
| CUDA graphs inside ggml-cuda (`GGML_CUDA_GRAPHS`; Finding 1: needs a byte-identical graph; change 9 zeroes tensor gaps for it) | `Backend::capture/replay` + `GraphCache`, one graph per (kind, width), positions read from `StepArgs` | 1, 3 |
| `GGML_OP_OFFLOAD_MIN_BATCH` (ggml copies RAM weights to the GPU for big batches) | core 7: prompt steps stream RAM experts into VRAM slots (today's `setup_stream`) | 5, 7 |
| `pin_cpu_layers` / layer tags (keep a RAM layer's ops on the CPU) | see section H: whole layers on the CPU need a CPU forward pass | 7, 9 |

### F. The maths (graph operations) and who replaces them

Kernel library = compartment 3 (P tier first, T/B where it pays); family-specific fused kernels = 4 or 9.

| Group | ggml ops (call sites) | Families using them | New engine |
|---|---|---|---|
| Matrix products | `mul_mat` (164), `mul_mat_id` (6), `mul_mat_set_prec`, `add_id` (3, per-expert biases) | all | GEMV per quant type (decode, 1-16 columns: wdot.cuh is the start); GEMM per quant type for prompts (tensor cores: mma.sync / WMMA / FP4 MMA); grouped expert GEMV/GEMM reading `slot_of`; per-expert bias add | 3 |
| Elementwise | `add` (86), `mul` (122), `sub`, `div`, `scale` (45), `scale_bias` (18), `clamp`, `abs`, `sgn`, `neg`, `sqr`, `sqrt`, `exp`, `log`, `tanh`, `sigmoid` (20), `softplus`, `silu`, `gelu`, `gelu_erf`, `relu`, `step`, `cast` (19), `fill`, `arange` | all | fused into the kernels that produce or consume them (the 1,800 small kernels of ENGINE_PLAN.md "Why" 2) | 3, 4, 9 |
| Gated units | `swiglu`, `swiglu_split`, `geglu_split`, `swiglu_oai` | all FFN/experts | epilogues of the gate/up product | 3 |
| Norms | `rms_norm` (63), `norm` (LayerNorm: bert, nomic, nemochonk indexer, vision), `l2_norm` | all | fused norm kernels (norm + scale + residual) | 3 |
| Positions | `rope_ext` (NeoX/adjacent, freq factors for Llama 3.1, YaRN via factors, attn factor), `rope_multi` (IMROPE for M-RoPE; VISION for the ViT), `rope_set_offset` | all but inkling/nemotron/nemochonk | rope inside the q/k prep kernel | 3 |
| Attention | `flash_attn_ext` (+`add_sinks`, `set_prec`, `set_n_kv_max`, softcap), quantized KV q8_0/q5_0/q4_0 read in place, mask per head (fork change 7), sparse gather from a quantized cache (change 10), CPU FA for few queries over a long quantized cache (change 8), `soft_max(_ext)`, `soft_max_add_sinks`, `diag_mask_inf` | all attention families | decode attention (split-K over the cache, sinks, softcap, sliding window/ring, per-head bias, sparse block lists, quantized KV), prefill flash attention (tensor cores), MLA latent attention, CPU attention over RAM KV (split context memory) | 3, 4, 9 |
| Data movement | `get_rows` (28: embeddings, picks), `set_rows` (20: cache writes), `cpy`, `cont` (118), `concat` (48), `view_*`, `reshape_*`, `permute`, `transpose`, `repeat(_4d)`, `pad(_ext)` | all | mostly disappear (kernels index directly); cache writes inside the k/v prep kernel | 3 |
| Reductions / selection | `sum_rows`, `mean`, `argsort`, `top_k`, `argmax` | MoE routers, indexers, MTP pick | router kernels (softmax/sigmoid/sqrt-softplus, bias, groups, top-k, renorm, scale) in one launch; indexer top-k; GPU sampler | 3 |
| Recurrent | `ssm_conv` (DeltaNet, Mamba-2, GDP), `ssm_scan` (Mamba-2, with undo states), `gated_delta_net` (with K undo states) | qwen35*, qwen3next, qwen4exp, sensenova, nemotron, nemochonk | decode: one-token recurrence kernels with undo slots; prefill: chunked (parallel-scan) DeltaNet and SSD kernels | 3, 4, 9 |
| Stream mixers | `dsv4_hc_pre`, `dsv4_hc_post`, `dsv4_hc_comb` (Sinkhorn), `dsv4_hc_pre_gated` (fork change 6: 2 streams) | deepseek4, sensenova (mHC) | hc kernels (fused with the norm) | 9 |
| Fork MoE ops | `moe_post`, `moe_wait` | MoE with experts in RAM | post/wait kernels on `tlm::Mailbox` | 7 |
| Custom CPU ops | `map_custom1/2/3`, `custom_4d`: QSA mask on the CPU, expert-id remaps (`distinct_ids`, `skip_zero_ids`, `drop_unweighted_ids`), SSD prefetch, DeepSeek V4 hc weights, fused CPU experts | qwen4exp, MoE tiers, deepseek4 | GPU kernels (QSA select, remaps vanish with `slot_of`), host prefetch thread (SSD), CPU kernels (experts) | 4, 7, 9 |

### G. Number formats

| ggml today | Replacement | Comp. |
|---|---|---|
| Weight types read by ggml kernels: every GGUF type, including IQ1_S/M, IQ2_XXS/XS/S, IQ3_XXS/S, TQ1_0/TQ2_0, Q8_K | engine/quant.h has F32, F16, BF16, Q4_0/1, Q5_0/1, Q8_0, Q2_K-Q6_K, IQ4_NL, IQ4_XS, MXFP4, NVFP4, F8_E4M3. **Missing: IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, TQ1_0, TQ2_0** (README's tested files include UD-IQ3_XXS for DeepSeek V4 Flash and Flash-Next; Unsloth's low-bit UD files mix IQ2/IQ3 types) | 3 |
| KV cache types `f16`, `f32`, `q8_0`, `q5_0`, `q4_0` (`LoadOptions::kv_type`) | attention kernels reading each; quantize-on-write kernels | 3 |
| `ggml_fp16_t`, `ggml_fp32_to_fp16(_row)`, `ggml_fp16_to_fp32(_row)`, `ggml_bf16_to_fp32(_row)` | engine/quant.h `h2f`, `bf2f` (+ f2h to add) | 3 |
| `ggml_quantize_chunk` (bf16_q8 at load, DFlash drafter), `ggml_get_type_traits()->to_float` (embedding rows in engine_step, MLA rearrange) | quantize functions in quant.h (Q8_0 at least); `deq` for rows | 2b, 3 |
| Fork: q8_1 activation cache per graph (mmvq) | the kernel library's own activation quantize, fused into the preceding norm | 3 |

### H. CPU kernels (RAM experts, RAM layers)

| ggml today | Replacement | Comp. |
|---|---|---|
| Fork exports `ggml_backend_cpu_type_traits` (per-type `vec_dot`, `vec_dot_type`, `from_float`) and `ggml_backend_cpu_vec_swiglu_f32`, used by moe_worker.h's fused path | CPU expert kernels in the kernel library: quantized row dot products for every expert type, SwiGLU/relu2/clamped variants, x86 SIMD (AVX2, AVX-512, AVX-512 VNNI, AVX-VNNI) with scalar fallback, runtime CPU dispatch | 3, 7 |
| The whole ggml-cpu backend when the worker falls back to ggml CPU graphs, and for every op of layers placed in RAM (split mode "layers", dense models bigger than VRAM; `pin_cpu_layers`) | **open**: either CPU versions of every block of every family, or no whole layers on the CPU (see PLAN_NOTES.md item 3) | 7, 9 |
| ggml-cpu repacked layouts (Q4_0, Q4_K, IQ4_NL, Q2_K interleaved for AVX2/AVX-512) | `Layout::CpuRepack` (2b) for the CPU expert kernels | 2b, 7 |
| Fork changes 1 (negative expert ids skipped), 4 (CPU op times), 8 (CPU FA for few queries over a quantized cache) | worker skips VRAM picks itself; timing in referee tools; CPU attention kernel for split context memory | 7, 0, 3 |
| `ggml_threadpool_{new,free,params}`, `ggml_backend_cpu_set_threadpool`, `ggml_backend_set_n_threads`, OpenMP | the worker's own thread pool; affinity through src/platform | 7 |
| Per-ISA CPU engine DLLs (`GGML_BACKEND_DL`, `load_backends_selectively`) | one binary with runtime dispatch in the CPU kernels | 3 |

### I. Kernels inside ggml-cuda that tierlm's speed depends on (must be matched before removal, rule 6)

`mmvq` (quantized GEMV, 1.3-1.5 TB/s measured on the 5090), `mmq` (tensor-core GEMM per quant type for prompts),
`fattn-*` (vector and tile/mma flash attention, quantized KV), topk-moe and the fused router (changes 13, 11),
hc gates (change 14), `gated_delta_net` / `ssm_scan` / `ssm_conv` CUDA kernels, `dsv4-hc.cu`, `moe-mailbox.cu`,
`moe-weighted-reduction.cu`, `convert.cu` (sparse gather, change 10), and ggml-cuda's own op fusion (rms_norm+mul,
add chains). ROCm builds of all of these come from the same ggml-cuda source through `vendors/hip.h`.

### J. The fork's token engine

`tlm-engine.cu` includes `common.cuh` and `vecdotq.cuh` and calls `vec_dot_{q4_0,q5_0,q8_0,q2_K,q3_K,q4_K,q5_K,q6_K,
iq4_xs,iq4_nl,mxfp4,nvfp4}_q8_1` with ggml's `block_q8_1` activations; tierlm reaches it through
`ggml_backend_reg_get_proc_address(...,"ggml_tlm_create" / "_step" / "_error" / "_free")`. Replacement: the same
kernels on `engine/wdot.cuh` (A8g activations), linked into tierlm directly, bound through `Family::bind`.

### K. Logging, misc

`ggml_log_set` / log callback, `ggml_set_abort_callback`, `ggml_op_desc`/`ggml_op_name` (tracing),
`GGML_STATUS_SUCCESS` -> tierlm's own log (0) and `tlm::Status`.

## What the replacement amounts to (estimate, not measured)

| Part | Today (ggml provides) | New engine (to write) | Comp. |
|---|---|---|---|
| GGUF reader, tensor table, device/memory/graph wrapper | ggml.c, ggml-backend.cpp, ggml-alloc.c, gguf.cpp: ~14k lines (tierlm uses a fraction) | 1.5-2.5k lines | 1, 2, 3 |
| GPU kernels: GEMV/GEMM for 22+ types, attention (decode/prefill, quantized KV, sinks, windows, sparse, MLA), recurrences (decode/chunked prefill), routers, norms/rope/glu epilogues, hc mixers, sampler | ggml-cuda ~50k lines without template instances (mmq, fattn, mmvq, vecdotq alone ~10k) | 20-35k lines, CUDA+HIP one source, P tier first | 3, 4, 8 |
| CPU kernels (experts: dot products x types x ISAs, activations) | ggml-cpu ~95k lines (all ISAs) | 4-8k lines | 3, 7 |
| Family recipes (20 archs + bert/nomic + ViT + MTP + DFlash) | model.cpp ~3.6k lines of graph building | 8-14k lines of block calls and fused steps | 4, 6, 9 |
| CPU forward for whole RAM layers (if kept) | ggml-cpu | +10k lines or a decision not to | 7, 9 |

The biggest single pieces: tensor-core GEMM for every quant type (prompts: 12K tok/s target), flash attention with
every variant tierlm uses, chunked DeltaNet/Mamba prefill, and the CPU expert kernels.
