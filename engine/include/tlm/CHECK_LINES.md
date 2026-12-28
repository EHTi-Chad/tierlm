# Check lines: what the engines print for the referee (P, G, L)

One format each, shared by the contracts (tensor.h, core.h, family.h), every producer (the ggml path and the new
engine) and the referee (rebuild/referee, which parses them). Lines go to stderr unless stated, one per line, ASCII,
fields separated by one space, no addresses, no times. Off unless the variable is set; nothing is printed or computed
when it is off. This replaces the contract v2 formats (`place NAME home=...`, `graph <kind> <width> <hex>`): they are
gone. Line i owns the referee side; changes to this file go through compartment 1.

## P: placement (`TIERLM_SHOW_HOMES=1`)

After today's `home weights:` / `home layers:` / `home layer L:` / `home gpu` / `home context:` lines (unchanged), one
line per tensor in file order (split GGUF: part 1's tensors first, each part in its own order):

```
home tensor NAME HOME device D pinned P layout LAYOUT file_type F type T bytes B
```

| Field | Value |
|---|---|
| NAME | the GGUF tensor name, or a repack's own name (no spaces) |
| HOME | `vram`, `ram`, `ssd` or `split` (an expert stack whose experts have different homes) |
| D | card index for `vram` (0-based, the core's device order); `-1` otherwise. `split`: the card holding the VRAM slots |
| P | `1` if page-locked host memory, else `0` (always `0` for `vram` and `ssd`) |
| LAYOUT | `file`, `q8_from_bf16`, `f16_from_bf16`, `interleave`, `fp4_swizzled`, `cpu_repack` |
| F, T | GGUF type numbers in decimal (engine/quant.h `tlm::Type`): F as stored in the file, T as held in memory |
| B | bytes in memory, decimal |

For a `split` tensor, straight after its line, one line per run of consecutive experts with the same home, experts in
id order, FIRST and LAST inclusive, decimal; HOME is `vram`, `ram` or `ssd`; the runs cover every expert exactly once:

```
home experts NAME FIRST-LAST HOME
```

Example:
```
home tensor blk.3.ffn_up_exps.weight split device 0 pinned 0 layout file file_type 12 type 12 bytes 150994944
home experts blk.3.ffn_up_exps.weight 0-95 vram
home experts blk.3.ffn_up_exps.weight 96-127 ram
```

Write them with `tlm::placement_line` and `tlm::placement_experts_line` (tensor.h); the ggml path builds a
`TensorDesc` per tensor for it (type = the ggml tensor's type, layout `q8_from_bf16` where bf16_q8 turned it, else
`file`). Homes at load time are printed (the experts' starting homes), not later live moves.

Referee: P passes when the full list of `home ` lines equals the baseline's, byte for byte, in order.

## G: graph structure (`TIERLM_GRAPH_HASH=1`)

Once per distinct graph a run records or captures (key: kind and width), when it is first recorded:

```
graph: KIND tokens N nodes M hash H
```

| Field | Value |
|---|---|
| KIND | new engine: `graph_kind_name(kind)` (core.h): `decode`, `prompt`, `draft`, `accept`. ggml path: `prompt`, `decode`, `check`, `mtp`, `engine` as it names its graphs. No spaces |
| N | decimal: the width (tokens a step; prompt: rows of the chunk) |
| M | decimal: nodes (new engine: kernel launches and copies recorded, in order; ggml: graph nodes) |
| H | exactly 16 lowercase hex digits, zero-padded: the hash below |

H is 64-bit FNV-1a (offset basis 0xcbf29ce484222325, prime 0x100000001b3) over the nodes in recorded order. Per node,
the bytes fed are, in this order, each integer as 8 little-endian bytes:

- new engine: a kernel's name as text (its mangled name, then one 0 byte), grid x/y/z, block x/y/z, dynamic shared
  bytes, the argument byte count, then each argument: a value that is a device address is replaced by two integers
  (allocation number, offset in it), anything else as its raw bytes padded to 8. Allocation numbers count the core's
  device allocations in the order made during the load, from 0; that order is fixed for a given model file, settings
  and card, so the numbering is deterministic. A memory copy node: the text `copy`, then the byte count and source and
  destination as (allocation, offset) or `host` (the integer 2^64-1, no offset).
- ggml path: the op number, the type number, ne[0..3], nb[0..3], the op_params bytes (padded to 8), then each source's
  node index in the graph (leaf: 2^64-1 followed by its type and ne[0..3]).

Never fed: addresses as such, times, tensor names, data. Referee: G passes when the sorted set of `graph:` lines equals
the baseline's.

## L: per-layer trace (`TIERLM_TRACE=1` ggml path, `TIERLM_ENGINE_TRACE=1` engine)

Unchanged from today (src/model/step.cpp's eval callback; the fork's tlm-engine.cu), plus an optional position:

```
trace NAME [n0,n1,n2] sum S rms R pos P | last: a b c d
```

NAME is `<result>-<layer>` (layer from 0 in file order) or a name with no layer; producers may pad it with spaces after
it (today's `%-16s`). Numbers: `%.6g` for S and R, `%.5g` for the four last-column numbers. ` pos P` (decimal, the
position of the step's last token) is new; the new engine prints it, the ggml path may. Every family's minimum names:
`attn_out-L` and `ffn_out-L` at each layer (block outputs before they are added back) and `final` (hidden state after
the final norm). Whole vectors under `TIERLM_TRACE_DIR` / `TIERLM_TRACE_POS`: `<dir>/p<P>/<NAME>.f32`, raw
little-endian float32, n0 numbers, the last token's column, written after the result is complete (rebuild/referee/
TRACE_FORMAT.md section 1 has the rest). In the new engine the core prints and writes them (family.h `TracePoint`); a
family never prints.
