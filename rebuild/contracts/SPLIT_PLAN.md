# SPLIT_PLAN: from today's code to the four layers, in small checked steps

Agent B, compartment 1; v2 by wave 2 line a (contracts v2, S0 and S1 done: see "Status"). Every step is behaviour-preserving and has an owner and a set of files nobody else edits while
it runs. The referee checks each step before the next one that depends on it starts.

## Two tracks, and why

- **Track S (split today's code, still on ggml).** Only the splits whose result the new engine reuses: file ownership,
  the placement plan as a pure function, hparams per family (seeds of `describe()`), the core/family split of
  conversation state (seeds of `accept`/`save_host`), the expert-tier mechanics apart from the routing maths (seed of
  `ExpertTable`), the host sampler as a reference, the platform fence, a ggml-free GGUF reader. Rewriting the ggml graph
  builder itself (`build`) only helps code that is deleted at the end, so that step (S8) is optional.
- **Track N (the new engine beside the old one).** The contracts implemented under `engine/`, one family at a time,
  behind today's `Model` facade with a setting and the old path as fallback (rule 6). The first families borrow
  today's loader (as `model_engine.cpp` does now) so placement is not written twice early.

## The referee's checks

| Check | What | Used for |
|---|---|---|
| **T** tokens | Same tokens at temperature 0 for 256 tokens (the referee's number) on fixed prompts; with a fixed seed at temperature 0.7 for the sampler steps. Models: Y1/Y3 Qwen4 (5090), plus the tiny test models of tests/tiny_*.py on the CPU device for every family (runs here too) | every step |
| **V** speed | prompt and reply tok/s within 2% of before on Y2 (NVFP4, guessing off) and Y3 (UD-Q4_K_XL), and Y6 settings (experts in RAM) | every step that touches a step's code |
| **P** placement | Per-tensor homes byte-identical: under `TIERLM_PLACEMENT=1` one line per tensor in file order, `place <name> home=<vram/ram/ssd/split> dev=<n> file_type=<t> type=<t> layout=<l> bytes=<n> pinned=<0/1>` (`placement_line`, tensor.h), then the `Placement` report and the `TIERLM_SHOW_PLACEMENT` lines. No addresses, no times. Load time is reported beside it (never compared byte for byte; a slowdown over 5% is flagged). The ggml path needs the same dump: a small hook in load (compartment 2, S2's first commit) | load-time steps |
| **G** graph | `TIERLM_GRAPH_HASH=1` prints `graph <kind> <n_tok> <hash>` once per step kind: on the ggml path a hash of the node sequence (op, type, shape, strides, source indices, op params) per built graph (hook in step(), owner 1, before S5); on the new engine `GraphCache::fingerprint` (core.h). Identical before/after (CUDA graphs are only replayed when the graph is byte-identical: GGML_CHANGES Finding 1). S0/S1 changed no function body, so G holds for them by construction | steps that touch graph building |
| **B** builds | Windows MSVC + CUDA 12.8 (sm_75;80;86;89;120), Linux + ROCm (gfx1100-1102;1200;1201) all compile. Linux CPU-only also compiles while the ggml releases ship (it is how S-steps are tested on a box without a GPU); the new engine has no CPU-only build (Chad, Dec 19) | every step |
| **L** layers (Track N) | each layer's hidden state against the ggml path (`TIERLM_TRACE` / `TIERLM_ENGINE_TRACE`), max relative error within the kernel's tolerance (rule 7), then T on 512 tokens or, where bit-exact tokens are not expected, the same tokens until the first near-tie and logit KL below the agreed bound | new-engine steps |

## Track S

| Step | What (behaviour-preserving) | Owner (comp.) | Files owned | Needs | Check |
|---|---|---|---|---|---|
| **S0** *(done, 9efb678)* | Cut src/model.cpp (c9dff09 lines) into files along function boundaries, no edits inside functions: `src/model/load.cpp` (35, 41-3825), `state.cpp` (3826-4403), `attn.cpp` (4404-4923), `ffn.cpp` (4924-5490), `build.cpp` (5491-6337), `dsv4.cpp` (6343-6377, 6692-7002), `ink.cpp` (6378-6691), `mtp.cpp` (6338-6342: the MTP comment, 7003-7242), `stream.cpp` (7243-7535), `kv.cpp` (7556-7977), `step.cpp` (7536-7555, 7978-8720), `live.cpp` (8721-8974). `src/model/internal.h`: `cuda_like` (36-40) and `kGraphSize` (51) moved there; `distinct_ids`, `skip_zero_ids`, `hc_inject`, `whole`, `hc_norm`, `hc_read` lose `static` and are declared there (hc_read's defaults move to the declaration). Script: tools/split_s0.py | 1 | src/model.cpp, src/model/*, CMakeLists.txt | - | T, V, G, B |
| **S1** *(done)* | Cut src/model.h: `Hparams` to `src/model/hparams.h`; `LoadOptions`, `EvalStats`, `Placement` to `src/model_api.h` (included by model.h, so tools don't change); Model's private section into `.inc` files included inside the class as **contiguous slices in the original order** (reordering members would change layout and construction/destruction order): build, experts, room, layer, load, qsa, homes, step, drafting, engine, state (`.inc`); access labels and the public QSA helpers stay in model.h. Owners add members only at the end of their own `.inc`. Script: tools/split_s1.py | 1 | src/model.h, src/model/*.inc, src/model/hparams.h, src/model_api.h | S0 | T, B; preprocessed token stream of tools identical apart from a namespace close/reopen and SsdPrefetch's place |
| **S2** | `load_once` into a `LoadState` struct and one member function per section (MAP.md section table), one commit per section: headers, hparams, drafter files, placement, SSD tier, allocation, reading, rearranging, binding, KV, scheduler, reserve | 2 | src/model/load*.cpp, load.inc | S1 | P, T, B each |
| **S3** | Placement as a pure function: `plan_placement(sizes, devices, options) -> PlacementPlan` (no allocation, no ggml types: tensor names, bytes, roles, priorities in; homes, devices, hot-expert lists, SSD set out). load_once executes the plan. Unit tests on recorded inputs from real models (written here, no GPU) | 2 | src/core/placement.{h,cpp}, src/model/load_place.cpp | S2 | P (identical plan for Y1-Y8 inputs), T |
| **S4** | Hparams per family: the per-arch blocks of 921-1588 into `src/families/<group>/hparams.cpp` functions (`read_hparams_<group>(const ModelInfo-like, Hparams&)`), dispatch by arch; `Hparams` unchanged | 9 (4 for qwen4exp) | src/families/*/hparams.cpp, src/model/load_hparams.cpp | S2 (hparams section done) | T on every arch's tiny model, P |
| **S5** | Conversation state: `step()`'s family inputs (QSA block lists, n-gram rows, Inkling inputs) behind `before_step()`; `accept()` into core KV cut + `family_accept()` (DeltaNet/PLE/Inkling undo); `save/restore` host state of QSA/n-grams behind `save_host/load_host`. Same graphs. | 1 | src/model/step.cpp, state.cpp, state.inc, step.inc | S1 | T with guessing on and off (accept paths), V, G |
| **S6** | Expert tiers apart from the routing maths: `ffn_block` -> `moe_route()` (router maths: score, bias, groups, top-k, renorm, scale) + `moe_experts()` (hot/cold split, mailbox, prompt streaming, cold skip, SSD prefetch); `bind_hot`, `adapt_hot`, lending, keep set read one `ExpertBank`-shaped struct per layer | 7 | src/model/ffn.cpp, live.cpp, src/model_lend.cpp, src/moe_worker.h, experts.inc | S1 | T, V (Y3 all in VRAM, Y6 experts in RAM, a live-hot run), G |
| **S7** | Host sampler out of tools/server.cpp (~396-500) into `src/sampler.{h,cpp}` implementing `tlm::Sampler` on the host: the reference the GPU sampler must match | 1 | tools/server.cpp (sampler section only), src/sampler.* | - | T (seeded) |
| **S8** *(optional)* | `build` into per-group recipes (`build_plain`, `build_qwen_hybrid`, `build_nemotron`, `build_nemochonk`) over shared block functions in `src/model/blocks.cpp`; `attn_block`'s split-KV pieces into `attn_pieces()` | 9 | src/model/build.cpp, attn.cpp, blocks.cpp, build.inc | S5, S6 | G (node-for-node), T, V |
| **S9** | Platform fence: OS calls (`_WIN32`, mmap, VirtualLock, DXGI, affinity, `_mm_pause`) into `src/platform/*` with Linux and Windows bodies, for today's code and engine/ alike (no engine/platform/: Chad, Dec 19); fences.py allows only src/platform/. After S0 the `<windows.h>` block sits in every src/model/*.cpp preamble (copied from model.cpp); only load.cpp uses it (2 `_WIN32` blocks), S9 removes it from the rest | 2 | src/platform/*, src/backends.cpp, src/mapped_file.*, src/gpumem.cpp, src/ssd_keep.cpp (OS parts), scripts/check_fences.* | S0 | B, T |
| **S10** | ggml-free GGUF reader implementing `tlm::GgufIndex` (engine/core/gguf.cpp), not used by the engine yet; a tool that compares every key and tensor record with ggml's reader | 2 | engine/core/gguf.*, tools/gguf_diff.cpp | - | every GGUF in G:\Models identical between readers |

S6 and S5 both feed Track N; S3 and S10 feed N6.

## Track N

| Step | What | Owner | Files owned | Needs | Check |
|---|---|---|---|---|---|
| **N0** | Contracts implemented for real: `Backend` (CUDA and HIP from one source), `ContextPool` (VMM regions; reserve-whole fallback), `Scratch`, `GraphCache`, `StepIo`, a `TensorTable` adapter over today's placed ggml tensors (device pointers, as model_engine.cpp reads them), family registry; `Model::step` asks `make_family(arch)` first, falls back to ggml (setting `LoadOptions::engine`, `TIERLM_ENGINE=0`) | 1 | engine/core/*, src/model/step.cpp (hook only, after S5) | S5 | B, T (falls back for every arch: no change) |
| **N1** | qwen4exp decode family: tlm-engine.cu ported off ggml (vecdotq.cuh -> engine/wdot.cuh, q8_1 -> A8g), as a `Family` (`record_decode` widths 1..W, StepArgs on the device, QSA from device block lists), MTP block as its `Drafter` | 4 | engine/families/qwen4exp/*, src/model_engine.cpp (retired) | N0, N2 (GEMV) | L, T, V (Y2 >= 176 tok/s first, then toward 313 and 500+) |
| **N2** | Kernel library tier P: GEMV for every type in quant.h (1-16 columns), router (M1 variants), fused norms, rope, decode attention (f16 and q8_0 KV, sinks, ring, sparse lists), DeltaNet step, sampler; parity tests against host references (quant.h `deq`), microbench lines | 3 | engine/kernels/* | N0 (backend.h) | parity per kernel; kbench |
| **N3** | GPU sampler matching S7's host sampler; the accept step on the card (`Sampler::keep_on_device`, `KeepReport`); drafting hooks: MTP via `Family::drafter` and DFlash over `StepIo::taps`, both device drafters (`guess_into`), prompt lookup on the host; the draft vocabulary built at load (`DraftVocab`) | 6 | engine/core/sampler.*, engine/draft/* | N0, S7 | T (seeded), V with guessing on (Y1) |
| **N4** | CPU work on the new engine (cpu.h): experts in RAM (`ExpertTable` from today's live/hot structures (S6), `tlm::Mailbox`, CPU expert kernels off ggml-cpu, AVX2/AVX-512 runtime dispatch, live moves and lending through `Backend::Region`); attention over RAM keys/values (`RELAY_ATTN`, `CpuAttnRecipe`, f16/q8_0 rows); whole RAM layers (`RELAY_LAYERS`, families' `CpuLayers` from shared CPU blocks in engine/cpu) | 7 (families' CpuLayers: 4, 9) | engine/core/experts.*, engine/core/cpu_work.*, engine/cpu/* | N0, S6 | T, L per CPU layer, V (Y4, Y6, Y7; a TIERLM_KV_RAM run; a dense model split by layers) |
| **N5** | Prompt path for qwen4exp: `record_prompt` with tensor-core GEMM (T tier; B tier FP4 on sm_120), chunked DeltaNet, prefill attention, QSA indexer for long prompts | 5 (kernels with 3) | engine/families/qwen4exp/prompt*, engine/kernels/gemm_*, attn_prefill* | N1, N2 | L, T, V (Y1 prompt: 4.4K -> 9K (75%) -> 12K tok/s) |
| **N6** | ggml-free loader: S10's reader + S3's placement + one streamed read pass into `Backend` memory; repack rules (2b) at load; new-engine families switch to it, ggml loader stays for the rest | 2 (2b) | engine/core/load*, engine/repack/* | S3, S10, N0 | P (same homes as today), T, V, load time |
| **N7** | AMD: the N1-N5 kernels built and tuned for gfx1100-1102/1200-1201 (WMMA for tier T), VMM/mapped-memory fallbacks where ROCm lacks them | 8 | engine/kernels/*_amd*, engine/core/backend_hip.* | N1-N5 | B, L, T on an AMD card, Y8 |
| **N8+** | Other families in FAMILY_BLOCKS.md order: plain transformers (one recipe, 7 archs), Qwen hybrids reusing N1's blocks, gpt-oss, gemma3/4, nemotron, deepseek2, flint, nemochonk, deepseek4, inkling2; bert/nomic; ViT | 9 | engine/families/<group>/* | N0-N6 | L, T, V per family |
| **N-end** | Remove ggml: only when every family and feature runs on the new engine on NVIDIA and AMD (rule 3, rule 4) | 1 | third_party/ggml, src/model/* | all | the full yardstick table |

## What can run at the same time

- **Serial first:** S0, then S1 (one owner, both touch every file of the model).
- **Then in parallel** (disjoint files): S2 (2), S5 (1), S6 (7), S7 (1), S9 (2, after S0), S10 (2), N2 (3, needs only
  backend.h). S2 and S9/S10 share an owner, so they serialize inside compartment 2 or split between two agents by
  file (S2: src/model/load*; S9: src/platform; S10: engine/core/gguf*).
- **After S2:** S3 (2) and S4 (9) in parallel (placement files vs hparams files).
- **After S5:** N0 (1). **After N0:** N1 (4), N3 (6), N4 (7, after S6) in parallel; N5 after N1; N6 after S3/S10;
  N7 follows N1-N5 per kernel; N8 per family once N6 is in.
- **Rule for shared headers:** contracts (`rebuild/contracts/include/tlm/*.h`, later `engine/include/tlm/*.h`) change
  only through compartment 1; a compartment that needs a change asks for it with the reason. model.h changes only in
  S1; afterwards each owner edits only its own `.inc`.

## Two agents never edit the same file: the ownership table after S1

| Files | Owner |
|---|---|
| src/model.h, src/model_api.h, src/model/internal.h, engine/include/tlm/* (incl. cpu.h, relay.h), engine/core/{backend,pool,scratch,graphs,registry}* | 1 |
| src/model/load*.cpp, load.inc, room.inc, homes.inc, kv.cpp, src/core/placement*, src/platform/*, src/backends.cpp, src/mapped_file.*, src/gpumem.cpp, engine/core/{gguf,load}*, engine/repack/* | 2 (2b: repack) |
| engine/kernels/* (except *_amd* tuning files), engine/quant.h, engine/wdot.cuh, engine/gpu.h | 3 |
| engine/families/qwen4exp/*, src/model_engine.cpp, src/ngram.h | 4 |
| engine/families/qwen4exp/prompt*, src/model/stream.cpp (prompt batching) | 5 |
| src/speculate.*, src/model/mtp.cpp, src/model_dflash.cpp, src/dflash.*, engine/core/sampler*, engine/draft/*, drafting.inc | 6 |
| src/model/ffn.cpp, live.cpp, src/model_lend.cpp, src/moe_worker.h, src/ssd_keep.*, experts.inc, engine.inc (mailbox part), engine/core/experts*, engine/core/cpu_work*, engine/cpu/* | 7 |
| engine/core/backend_hip*, engine/kernels/*_amd* | 8 |
| src/model/attn.cpp, build.cpp, dsv4.cpp, ink.cpp, blocks.cpp, build.inc, layer.inc, src/model/hparams.h, src/families/*, engine/families/<other>/*, src/vision.*, src/encoder.* | 9 |
| src/model/step.cpp, state.cpp, state.inc, step.inc, qsa.inc and engine.inc (engine part) until compartment 4 takes them, tools/server.cpp sampler section, src/sampler.* | 1 |
| rebuild/referee/*, tools/*bench*, tools/*check* | 0 |

## Risks in the split (what is likely to break a step)

1. **S0/S2 are big mechanical moves** in code full of file-static helpers and lambdas capturing locals. A missed
   `static` duplicate or an initialization-order change (e.g. `static const bool trace = getenv(...)` locals) can change
   behaviour silently. Mitigation: S0 moves whole functions only; S2 one section per commit with P and T.
2. **CUDA graph reuse is fragile**: any change in the ggml graph's bytes (node order, tensor gaps) stops replay and
   costs ~3 ms a token, which shows as a V failure, not a T failure. Check G on every graph-touching step.
3. **model.h is included by every tool**; S1 must keep the public API byte-compatible (the server is 6,955 lines).
4. **Bit-exact tokens across a kernel change are not guaranteed** (summation order). The referee needs the L rule
   (per-layer error, then tokens to the first near-tie + KL), agreed before N1 starts.
5. **Track N borrows ggml-placed tensors until N6**: the adapter must not keep ggml pointers past a resize/reload, and
   N6 must reproduce today's placement decisions exactly (P) or speed moves.

## Status (wave 2, line a)

- Contracts v2 in include/tlm/ (INTERFACES.md lists the changes); check.sh passes with g++ and clang++.
- S0 and S1 done on branch w2-a. Each checked on Linux (CPU build with the fork 16cc67d8): the numpy-only tiny tests
  (tiny_models, tiny_qwen35, tiny_deepseek4, tiny_sensenova, tiny_nemotron, tiny_nemochonk: 14 of the 23 families)
  pass, and all 938 tierlm-logits calls they make print byte-identical output before and after (two baseline runs were
  identical too, so the comparison is meaningful). Not run here: the torch-based tiny tests (qwen4exp, deepseek2, gemma3/4,
  inkling2, encoders, vision; download.pytorch.org is blocked), V (no GPU), B on Windows/CUDA/ROCm.
- Not done: the P and G hooks in today's code (P: compartment 2 with S2; G: compartment 1 before S5).
