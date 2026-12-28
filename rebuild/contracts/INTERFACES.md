# INTERFACES: the contracts between core, families, kernels and the app

**v2 (wave 2, line a), against Chad's Dec 19 decisions and the wave 1 review.** Changes from v1: CPU workers for whole
layers in RAM and attention over RAM context memory (`cpu.h`, `relay.h`; own CPU kernels, no ggml-cpu); CPU-only mode
dropped; device-side drafting and an on-device accept step (only a `KeepReport` comes back); a per-layer trace hook in
`Family` (check L); check P as a per-tensor placement report and a graph fingerprint for check G; OS code only in
src/platform/; renames `WeightRef` -> `MatView`, `GgufModel` -> `GgufIndex`, `kMaxWindow` -> `kWidestWindow`,
`ExpertLayer` -> `ExpertBank` (rule 8 hygiene); backend.h's Turing note fixed (int8 `mma.sync` exists on sm_75).

Agent B, compartment 1. Headers in `engine/include/tlm/` (moved there in wave 3), compile-checked with `engine/include/check.sh` (g++ and clang++,
`-std=c++17 -Wall -Wextra -Werror -fsyntax-only`, each header alone; `mailbox.h` also as C11) plus a host-only smoke test
(`engine/include/tests/contract_smoke.cpp`: a fake core on CPU memory, a toy family, capture-once/replay per width, greedy sampler).
No GPU, CUDA or ROCm toolkit here: nothing was compiled with nvcc or hipcc.

## The headers

| Header | Contract | Direction | Today's code it replaces |
|---|---|---|---|
| `status.h` | `Status` {code, plain-words reason} | all | exceptions + `tlm_why_` strings |
| `tensor.h` | `TensorDesc` (name, shape, file type, memory type, layout, strides, role, layer, home VRAM/RAM/SSD/Split, device, pinned, device ptr, host ptr, file part/offset), `MatView` (what kernels take), `TensorTable`, `placement_line` (check P's per-tensor line) | core -> family | `ggml_tensor` + `Layer`'s 170 pointers + `ggml_tlm_mat` |
| `gguf.h` | `GgufIndex` (typed keys, arrays, tensor records over all split parts), `open_gguf` | loader -> core | `gguf_*`, gguf_read.h, gguf_split.cpp |
| `backend.h` | `DeviceInfo` (vendor, arch, tier, vmm, mapped-poll, PDL, BF16, FP4), opaque `StreamH`/`EventH`/`GraphH`, `MemKind`, `Region` (reserve/map/unmap), abstract `Backend` (alloc, copy, events, capture/replay) | kernels -> core, families | ggml backends, devices, buffers, sched, the fork's VMM and mailbox allocators |
| `mailbox.h` | `Mailbox` POD + array offsets, shared by GPU post/wait kernels and the CPU worker (C and C++) | 7 | `ggml_moe_mailbox` (fork) |
| `relay.h` | `RelayBox` POD + array offsets: the same post/wait protocol for the other two CPU jobs (`RELAY_LAYERS`, `RELAY_ATTN`), C and C++ | 1 (layout), 3 (kernels), 7 (worker) | split mode "layers" on ggml-cpu; `TIERLM_KV_RAM=1` attention on ggml-cpu |
| `cpu.h` | `LayerHome` (Gpu / GpuCpuAttn / Cpu), `CpuAttnRecipe`, `HostCache`, `CpuLayers` (a family's CPU blocks), `CpuWork` (homes, relay boxes, recipes) | family <-> core, 7 | the CPU half of today's split models and RAM context memory |
| `core.h` | `ModelInfo` (metadata with the arch prefix), `CacheSpec`/`CacheHome`/`CacheView`/`ContextPool` (per-conversation memory, VRAM / streamed / RAM), `ExpertPart`/`ExpertBank`/`ExpertTable` (homes, slot map, mailbox, CPU recipe), `Scratch`, `StepArgs`/`StepIo` (device-resident step inputs/outputs, guesses, `KeepReport`, `DraftCand`), `GraphCache` (+ `fingerprint` for check G), `kWidestWindow`, `Core` (+ `cpu()`) | core -> family | make_kv, kv_grow_, live_/lend_, reserve_worst, graph_mem_/reuse_/plans, Graph inputs |
| `family.h` | `FamilyNeeds` (caches, widths, scratch, taps, routing feedback size, vocab, rewindable, which layers may use the CPU), `StepInfo`, `TracePoint`, `Family` (describe, role_of, bind, before_step, record_decode, capturable, record_prompt, reset, accept, accept_on_device, save_host/load_host, drafter, cpu_layers, trace_points/record_decode_traced), registry | family -> core | Hparams parsing, build/build_dsv4/ink_layers, engine_make/engine_step, accept's rollback, QSA/n-gram host state |
| `draft.h` | `Drafter` (observe taps, guess on the host, guess_into on the device, forget), `DraftOut`, `DraftVocab` (load-time draft vocabulary) | 6 | mtp_eval, dflash_guess/context/forget |
| `sampler.h` | `SamplerParams`, `Draw`, `Candidates`, `Sampler::draw` on device logits, `Sampler::keep_on_device` (the accept step) | 1/3 -> app | tools/server.cpp sample(), mtp_pick_nodes, speculate.cpp's compare loop |

## The rules the headers encode

1. **Nothing that changes per step is baked into a recorded graph.** Position, token count, KV span, undo flag,
   drafting modes live in `StepArgs` in device memory; tokens, cells, logits, picks, taps are at fixed `StepIo`
   addresses. The core writes them, then replays `(kind, width)`. This is what lets one graph per window width serve
   every step (PLAN architecture 4) and what the fork's token engine already does ("every number a step needs that
   changes ... is read by the kernels from the card's memory").
2. **All per-conversation memory comes from the core's pool** (`CacheSpec` kinds Rows / Ring / Fixed, with undo copies
   for Fixed). So the core alone can grow context memory with the chat, checkpoint, save, restore, park conversations
   and lend unused VRAM, without knowing what a row means. The family only says what it needs and, for forward-only
   state, does `accept` (put back from undo copies) and `reset` (clear at position 0). Host-only family state (n-gram
   history, QSA host keys) goes through `save_host`/`load_host`.
3. **Addresses are stable for a load.** Regions are reserved at full size and mapped as needed (`Backend::reserve/map`);
   where a card has no VMM (expected on ROCm under Windows, to check), the fallback maps everything at once (today's
   behaviour without `kv_grow_`/lending), never moves an address.
4. **Experts move by data, never by graph.** `ExpertBank::slot_of` (device) says where each expert is; kernels read
   it; live moves, loans and SSD keeps change it between steps. Experts not in VRAM go through the mailbox. The family
   writes the maths (router variant, activation) and a `CpuExpertRecipe` for the worker; it never sees tiers.
5. **Families never allocate, sample, move experts or call vendor APIs.** They enqueue kernels on `Core::compute()`.
6. **The core never names a model or a vendor.** Vendor facts are `DeviceInfo` flags; model facts are `FamilyNeeds`.
7. **Refusal is normal.** `describe` or `bind` may return `NotSupported` with a reason; the facade then runs the old
   engine (rule 6), as `engine_make` does today ("engine: not used for this model (...)").
8. **Sampling happens on the card.** Logits stay in `StepIo::logits`; the sampler returns one `Draw` per row (and the
   kept candidates for speculative sampling). Only a few bytes cross the link per token instead of 1 MB.
9. **A check runs on the card end to end.** A device drafter (`Drafter::guess_into`) writes its guesses into
   `StepIo::tokens[1..]` and `StepArgs::n_guess`; the window runs; `Sampler::keep_on_device` picks, compares, counts,
   writes the `KeepReport` into mapped memory and the next anchor and position into `StepIo`/`StepArgs`;
   `Family::accept_on_device` puts back forward-only state by `n_keep` read on the card. All four record into graphs
   per width. The host reads 16 + 4 bytes a token (the report) and nothing else; it runs `Drafter::forget`,
   `ContextPool` row cuts and the speculator's policy from the report. Host drafters (prompt lookup) and host accept
   stay as the fallback (NotSupported).
10. **CPU work is three workers with one protocol** (`cpu.h`): RAM experts (mailbox), attention over RAM keys/values and
    whole RAM layers (relay boxes). The card posts, the CPU answers, the card waits with a bound and reports `failed`
    instead of using stale numbers. Per-step numbers are written by the post kernel from `StepArgs`, so the pair records
    into a graph. Where a layer runs (`LayerHome`) is fixed for a load. The CPU kernels are tierlm's own (engine/cpu,
    compartment 7). For attention and experts the family states the maths in a recipe and the core runs it; for whole
    layers the family supplies `CpuLayers` (its blocks built from engine/cpu's shared CPU blocks), checked against its
    GPU recipe per layer through the trace hook. There is no CPU-only mode: every load has a card.
11. **Debug hooks never change what is recorded.** The trace (`record_decode_traced`) runs uncaptured beside the normal
    graphs; the graph fingerprint (`GraphCache::fingerprint`) and the placement lines (`placement_line`) are read-only.

## The app-facing API

Not a new header: today's `tierlm::Model` public surface (model.h 368-581) stays the facade the server, run, bench and
the speculator call, frozen by S1 (SPLIT_PLAN). Behind it, `Model` picks the new engine per family (`make_family`) or
the ggml path. MAP.md "How tools call the engine" lists the ~55 members in use. Two changes come later and are
additive: `eval_*` gain a variant that returns `Draw`s instead of logits (GPU sampler), and `LoadOptions` gains the
new engine's switches.

## How a load and a step go (sequence)

```
open_gguf -> ModelInfo -> make_family(arch) -> family.describe(info, needs)      [refuse -> old engine]
placement(tensors, needs, devices, options) -> homes; read pass; repack            [compartment 2 / 2b]
core makes ContextPool (needs.caches), Scratch, StepIo, ExpertTable, mailboxes
family.bind(core)                                                                  [MatViews, cache views, uploads]

per step (decode, width w):
  core: cells/positions, grow pool rows to pos+w, apply queued expert moves, write StepArgs + tokens
  family.before_step(info)                                                         [host inputs, optional]
  core.graphs.run(kDecode, w, compute, [&]{ return family.record_decode(w, compute); }, family.capturable(w))
     (inside: relay posts/waits for GpuCpuAttn layers and Cpu layer runs; mailbox posts/waits for RAM experts)
  core: sampler.draw(logits), routing feedback (picks) -> ExpertTable learning, taps -> drafter.observe
  speculator: accepted n_keep -> core cuts KV rows -> family.accept(seq, w, n_keep)

per check with a device drafter (one graph per width, or four recorded pieces):
  drafter.guess_into(io, w - 1)  ->  family.record_decode(w)  ->  sampler.keep_on_device(io, w)
     ->  family.accept_on_device(w)  ->  [host] read keep_host (serial bumped): emit tokens, cut rows, drafter.forget

check L (referee asks):
  family.trace_points(points); core gives a device buffer and offsets; family.record_decode_traced(w, s, buf, off)
  uncaptured; core prints each point as the ggml path's TIERLM_TRACE names, whole vectors for the per-element error
```

## Ideas taken from Basalt (in our own words, no code)

- A model session has two entry points, a decode window and a prompt chunk, and the shared engine owns everything
  between steps (the window's draw, state transfer for checkpoints); tierlm adds that the core also owns placement and
  per-conversation memory, which Basalt leaves to each model.
- A model with forward-only state must clear it when a read starts at position 0 (`Family::reset`).
- Plan everything first, then read the file in one pass to its destinations (N6).
- Shared code must not name a model or an OS; scripts check it (PLAN fences).

## What the contracts leave out on purpose

- Several cards in one model (today's multi-GPU VRAM tiers): a later phase (Chad, Dec 19). `Core::gpu()` is one card;
  `TensorDesc::device` keeps the door open.
- CPU-only runs (no card): dropped from the new engine (Chad, Dec 19). The ggml releases keep them until ggml goes.
- Whole layers on the CPU for blocks that have no CPU version yet: `CpuLayers::can_run` says no and placement keeps
  that layer on the card (or, if it can't fit, the facade runs the old engine for that model: rule 6).
- Several conversations in one window (today's `eval_seqs`): `StepIo::cells` and `ContextPool::n_seq` leave room for
  it; the batch entry point is a later addition (`record_decode` over several sequences).
- Images: `StepIo::image_rows` carries image words; M-RoPE's 3-part positions are the family's (a device input it
  writes in `before_step`).

## Platform code

OS calls (`_WIN32`, mmap / MapViewOfFile, VirtualLock / mlock, DXGI, thread affinity, `_mm_pause`, page-locking) live
in **src/platform/** only, for today's code and for engine/ alike (Chad, Dec 19: no engine/platform/). The contracts
contain no OS code; the CPU workers' thread pool and spin-wait come from src/platform/. fences.py must allow only
src/platform/ (line b's change; SPLIT_PLAN S9 moves today's OS code there).

## Open questions for Chad / the other compartments

1. `kWidestWindow` = 16 (today's checks reach 9 by memory, `check_width`): enough?
2. Routing feedback as int16 picks per token, layer, slot: fine for 512 experts; a family with more needs int32.
3. `DraftCand` holds 16 candidates a guess for speculative sampling on the card (the host `Candidates` holds 64): the
   referee's seeded T must show the same draws before 16 is fixed.
4. CPU layers in a prompt: relay boxes hold `max_tok` rows, so a prompt chunk crosses to the CPU in pieces of
   `max_tok` (today ggml-cpu takes the whole chunk). Size `max_tok` from measured link speed, not a constant.
5. Should prompt chunks be captured per size bucket (256/512/1024/4096) or always run eagerly? The contract allows
   both (`capturable` is per width; prompts use `record_prompt` under the same GraphCache).

## v3 (wave 3, line g: review R2, R3 contract side, R4)

- Headers moved to `engine/include/tlm/` (include as `"tlm/<name>.h"` with `-I engine/include -I engine`).
- sampler.h rewritten from src/sampler.h: rules in the host's order (min-p before top-p), top_k <= 0 = 1024, candidate
  list of `kMaxKeep` = 1024 (top_k above it: host fallback), one generator state (`Mt19937State`) that runs on across
  tokens and checks instead of a per-call seed (`StepArgs::seed` removed), `DrawFormula` (libstdc++ everywhere is a
  new setting), bans instead of `logit_bias`, the accept step defined as accept_by_match / accept_by_ratio.
  Renamed: SamplerParams -> PickRules (fields as tierlm::Sampling), draw -> pick, Draw -> Picked, Candidates -> Kept,
  history/history_len -> PickInput. `DraftCand` holds kMaxKeep; `Drafter::guess` takes the generator state.
- Check lines: one format each for P (`home tensor ...`, `home experts ...`), G (`graph: KIND tokens N nodes M hash H`)
  and L (incl. `final`) in engine/include/tlm/CHECK_LINES.md. `placement_line` now prints the P format;
  `GraphCache::fingerprint` also returns the node count; `GraphKind` + `graph_kind_name`.
- `ExpertPart::scale_host`: host copy of the per-expert scales for the CPU worker.
