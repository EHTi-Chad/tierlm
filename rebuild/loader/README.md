# rebuild/loader: compartment 2 (loader and placement), wave 3 line j

## S2: load_once in sections

`Model::load_once` (3,090 lines, one function) is now `Model::LoadState` (src/model/load.cpp) plus one member function per
section, called in order by `load_once`:

| Function | Was (d1ed5db lines) | What |
|---|---|---|
| `sec_devices` | 736-797 | device(s), CPU backend, cold-offload threshold |
| `sec_headers` | 798-888 | GGUF headers of every part; bf16_q8 setup |
| `sec_hparams` | 889-1585 | metadata helpers, every family's hyperparameters, MLA / Inkling load-time plans |
| `sec_drafters` | 1586-1729 | MTP companion file, DFlash drafter tensors, shape checks |
| `sec_placement` | 1730-2247 | tier loader: KV precision, rings, per-layer memory, budgets, groups, hot experts, split KV, GPUs |
| `sec_ssd` | 2248-2414 | the SSD tier |
| `sec_alloc` | 2415-2764 | buffers: VRAM, pinned RAM, CPU repack, SSD files, cold experts mapped in place |
| `sec_read` | 2765-2892 | read every tensor into place |
| `sec_rearrange` | 2893-2949 | MLA rearrangement |
| `sec_bind` | 2950-3594 | global tensors, every layer, MTP block, loops |
| `sec_kv` | 3595-3621 | KV cache |
| `sec_sched` | 3622-3719 | graph size, flash attention, scheduler, streaming, batch sizes |
| `sec_reserve` | 3720-3819 | DFlash weights, compute reserve, draft plans |

How it was made, so it can be checked:

1. `clang++ -fsyntax-only -Xclang -ast-dump=json -Xclang -ast-dump-filter=load_once src/model/load.cpp` (same flags as
   the build). `tools/ast.py` lists every declaration directly in load_once's body and every reference to it (exact, from
   the AST: no text matching). `tools/cross.py` marks the ones used in more than one section, plus whatever a shared
   lambda uses (its captures must outlive its section). Result: 54 shared locals and 6 shared local types.
2. `tools/shadow.py`: none of those names is used anywhere in load_once before its declaration, so making them members
   (visible in every section) cannot change what any name refers to.
3. `split_s2.py base.cpp N`: N = 0 moves the shared locals into `LoadState` (declaration order kept, so destruction order
   is the same; an initialised declaration becomes an assignment; `hp`, `usage`, `device`, `max_ctx` are bound in the
   constructor to the same objects), N = 1..13 cut the first N sections out as functions. One commit per N. Section
   bodies are otherwise byte-for-byte the old text. The one `[=]` lambda in load_once captures only its own parameters,
   and the shared lambdas (`ring_il`, `layer_mem`, `kv_part`) capture `this`, which lives for the whole load.

Checked: each N compiles; N = 0 and the end state run all twelve tiny tests (2,305 tierlm-logits calls) byte-identical
to /tmp/rb-build (stdout, exit codes, environment; stderr apart from temp paths). See `tools/run_tiny.sh`,
`tools/cmp_calls.py`.
