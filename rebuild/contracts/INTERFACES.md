# INTERFACES: the contracts between core, families, kernels and the app

Agent B, compartment 1. Draft headers in `include/tlm/`, compile-checked here with `./check.sh` (g++ and clang++,
`-std=c++17 -Wall -Wextra -Werror -fsyntax-only`, each header alone; `mailbox.h` also as C11) plus a host-only smoke test
(`tests/contract_smoke.cpp`: a fake core on CPU memory, a toy family, capture-once/replay per width, greedy sampler).
No GPU, CUDA or ROCm toolkit here: nothing was compiled with nvcc or hipcc.

## The headers

| Header | Contract | Direction | Today's code it replaces |
|---|---|---|---|
| `status.h` | `Status` {code, plain-words reason} | all | exceptions + `tlm_why_` strings |
| `tensor.h` | `TensorDesc` (name, shape, file type, memory type, layout, strides, role, layer, home VRAM/RAM/SSD/Split, device, pinned, device ptr, host ptr, file part/offset), `WeightRef` (what kernels take), `TensorTable` | core -> family | `ggml_tensor` + `Layer`'s 170 pointers + `ggml_tlm_mat` |
| `gguf.h` | `GgufModel` (typed keys, arrays, tensor records over all split parts), `open_gguf` | loader -> core | `gguf_*`, gguf_read.h, gguf_split.cpp |
| `backend.h` | `DeviceInfo` (vendor, arch, tier, vmm, mapped-poll, PDL, BF16, FP4), opaque `StreamH`/`EventH`/`GraphH`, `MemKind`, `Region` (reserve/map/unmap), abstract `Backend` (alloc, copy, events, capture/replay) | kernels -> core, families | ggml backends, devices, buffers, sched, the fork's VMM and mailbox allocators |
| `mailbox.h` | `Mailbox` POD + array offsets, shared by GPU post/wait kernels and the CPU worker (C and C++) | 7 | `ggml_moe_mailbox` (fork) |
| `core.h` | `ModelInfo` (metadata with the arch prefix), `CacheSpec`/`CacheView`/`ContextPool` (per-conversation memory), `ExpertPart`/`ExpertLayer`/`ExpertTable` (homes, slot map, mailbox, CPU recipe), `Scratch`, `StepArgs`/`StepIo` (device-resident step inputs/outputs), `GraphCache`, `Core` | core -> family | make_kv, kv_grow_, live_/lend_, reserve_worst, graph_mem_/reuse_/plans, Graph inputs |
| `family.h` | `FamilyNeeds` (caches, widths, scratch, taps, routing feedback size, vocab, rewindable), `StepInfo`, `Family` (describe, role_of, bind, before_step, record_decode, capturable, record_prompt, reset, accept, save_host/load_host, drafter), registry | family -> core | Hparams parsing, build/build_dsv4/ink_layers, engine_make/engine_step, accept's rollback, QSA/n-gram host state |
| `draft.h` | `Drafter` (observe taps, guess, forget), `DraftOut` | 6 | mtp_eval, dflash_guess/context/forget |
| `sampler.h` | `SamplerParams`, `Draw`, `Candidates`, `Sampler::draw` on device logits | 1/3 -> app | tools/server.cpp sample(), mtp_pick_nodes |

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
4. **Experts move by data, never by graph.** `ExpertLayer::slot_of` (device) says where each expert is; kernels read
   it; live moves, loans and SSD keeps change it between steps. Experts not in VRAM go through the mailbox. The family
   writes the maths (router variant, activation) and a `CpuExpertRecipe` for the worker; it never sees tiers.
5. **Families never allocate, sample, move experts or call vendor APIs.** They enqueue kernels on `Core::compute()`.
6. **The core never names a model or a vendor.** Vendor facts are `DeviceInfo` flags; model facts are `FamilyNeeds`.
7. **Refusal is normal.** `describe` or `bind` may return `NotSupported` with a reason; the facade then runs the old
   engine (rule 6), as `engine_make` does today ("engine: not used for this model (...)").
8. **Sampling happens on the card.** Logits stay in `StepIo::logits`; the sampler returns one `Draw` per row (and the
   kept candidates for speculative sampling). Only a few bytes cross the link per token instead of 1 MB.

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
family.bind(core)                                                                  [WeightRefs, cache views, uploads]

per step (decode, width w):
  core: cells/positions, grow pool rows to pos+w, apply queued expert moves, write StepArgs + tokens
  family.before_step(info)                                                         [host inputs, optional]
  core.graphs.run(kDecode, w, compute, [&]{ return family.record_decode(w, compute); }, family.capturable(w))
  core: sampler.draw(logits), routing feedback (picks) -> ExpertTable learning, taps -> drafter.observe
  speculator: accepted n_keep -> core cuts KV rows -> family.accept(seq, w, n_keep)
```

## Ideas taken from Basalt (in our own words, no code)

- A model session has two entry points, a decode window and a prompt chunk, and the shared engine owns everything
  between steps (the window's draw, state transfer for checkpoints); tierlm adds that the core also owns placement and
  per-conversation memory, which Basalt leaves to each model.
- A model with forward-only state must clear it when a read starts at position 0 (`Family::reset`).
- Plan everything first, then read the file in one pass to its destinations (N6).
- Shared code must not name a model or an OS; scripts check it (PLAN fences).

## What the contracts leave out on purpose

- Several cards in one model (today's multi-GPU VRAM tiers), CPU-only runs, whole layers on the CPU: not in v1 of the
  contracts; see PLAN_NOTES.md items 3-4. `Core::gpu()` is one card.
- Several conversations in one window (today's `eval_seqs`): `StepIo::cells` and `ContextPool::n_seq` leave room for
  it; the batch entry point is a later addition (`record_decode` over several sequences).
- Images: `StepIo::image_rows` carries image words; M-RoPE's 3-part positions are the family's (a device input it
  writes in `before_step`).

## Open questions for Chad / the other compartments

1. `kMaxWindow` = 16 (today's checks reach 9 by memory, `check_width`): enough?
2. Routing feedback as int16 picks per token, layer, slot: fine for 512 experts; a family with more needs int32.
3. Should prompt chunks be captured per size bucket (256/512/1024/4096) or always run eagerly? The contract allows
   both (`capturable` is per width; prompts use `record_prompt` under the same GraphCache).
