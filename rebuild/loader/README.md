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

## Check P on the ggml path

`TIERLM_SHOW_HOMES=1`: `LoadState::sec_homes` (end of load_once) builds one `tlm::TensorDesc` per weight and writes it
with `tlm::placement_line` / `placement_experts_line`; `Model::load` prints the final load's lines (a reload prints
once). Order: the weight context's (file parts in order, then tensors the load added). Not printed: tensors not loaded
(rearranged/packed) and the two parts of a split expert tensor, which is one `split` line plus `home experts` runs.
Two gaps against CHECK_LINES.md, both outside line j's files: tools/logits.cpp prints its `home weights:` summary
after `Model::load` returns, so the tensor lines come first (CHECK_LINES says after); and `bytes` is the buffer's
allocation size for the tensor (CUDA pads quantized rows), the parts' sum for a split tensor.

## S3: placement as a pure function

`tierlm::place::plan_placement(Input, Io) -> Plan` (src/core/placement.*): hardware, settings and every weight's
sizes in; every weight's home, the hot-expert split, context-memory homes, split context memory, the SSD tier and
cold-mapped layers out. No ggml, no OS calls, no getenv: sec_placement gathers the input (and the VRAM-lending
setup, which needs device procedure addresses) and carries the plan out, making the split's tensors in the plan's
order so allocation order is unchanged. The link speed is asked through `Io::measure_link` only when the old code
measured it; messages go through `Io::say` in the old order. Two hardware reads moved earlier (microseconds): the free
RAM is read once (before: once for integrated graphics' budget and again before the SSD tier), and Windows' commit
limit once (before: in the SSD loop).

Recorded inputs: `TIERLM_PLACEMENT_RECORD=<file>` appends `write_input` + the measured link + the messages +
`write_plan`; `tests/placement_replay <file>` plans each record again and compares plan and messages (and checks the
text round trip). It builds with g++ alone (no ggml).

## S9 and R7

- src/platform/: `file_map.h` + `file_map_posix.cpp` / `file_map_win.cpp` (was engine/core/os_map.*, used by
  engine/core/gguf*), `mapped_file.h` + `mapped_file_posix.cpp` / `mapped_file_win.cpp` (was src/mapped_file.*,
  split by its `#ifdef _WIN32` branches with a script, bodies unchanged), plus `commit_now` (Windows' commit limit,
  was load.cpp's `GlobalMemoryStatusEx` block). src/mapped_file.h only includes the new header. load.cpp has no OS
  code and no `<windows.h>` now. The two `_win.cpp` halves were first compiled (mingw-w64) in the wave 6 merge; MSVC still to come: MERGE_NOTES.md.
- R7: engine/core/gguf_types.cpp fills `in_quant_h` from `tlm::type_info` (engine/quant.h) instead of a column of its
  own (was stale: 18 types, now 29). `tests/gguf_types_test.cpp` checks name, block size and bytes agree for all 29.
