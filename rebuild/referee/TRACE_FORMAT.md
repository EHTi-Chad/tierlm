# What the referee reads from the engines: traces (check L), placement (P), graphs (G)

For line a (the `Family` trace hook in rebuild/contracts), the owners of src/model.cpp and the fork's tlm-engine.cu, and
compartment 4 (the ported Qwen4 step). The referee side is written and self-tested against stand-ins
(`gate/layers.py`, `gate/structure.py`, `selftest/fake_tierlm.py`); the producer side below is what each engine must
print. Everything here is off unless its variable is set, and costs nothing when off.

## 1. Check L: per-layer traces on decode steps

### How the referee runs it

`tierlm-logits MODEL --step @ids` (one token a call, so every vector belongs to one position), twice:

| Side | Variables | Producer |
|---|---|---|
| ggml (reference, captured once with the baseline) | `TIERLM_TRACE=1 TIERLM_ENGINE=0` | src/model.cpp's eval callback |
| engine (every candidate) | `TIERLM_ENGINE_TRACE=1` | today: the fork's tlm-engine.cu; next: the new engine through the `Family` hook |

Both also get `TIERLM_STEP_MARK=1` (tierlm-logits prints `step-pos T` before position T's step), and
`TIERLM_TRACE_DIR=<folder>` + `TIERLM_TRACE_POS=<p1,p2,...>` for whole vectors. The ids are the Y1 prompt plus the first
`LAYER_STEPS` (64) tokens of the reference reply; whole vectors are asked for at the prompt's last position and reply
tokens 1, 2, 16 and 64.

### Line format (exists today in both producers; keep it)

```
trace NAME [n0,n1,n2] sum S rms R | last: a b c d
```
- NAME: `<result>-<layer>` (layer counted from 0 in file order) or a name with no layer (`final`). No spaces.
- `[n0,n1,n2]`: the result's shape; for a one-token step n0 is the vector's length.
- sum, rms: over the whole result; `last:` the first four numbers of the last token's column.
- Optional, new: ` pos P` anywhere before `|` (the position of the step's last token). A producer that prints it doesn't
  depend on `step-pos` marks (the new engine should; the referee prefers it when present).

### Whole vectors (new; neither producer has it yet)

When `TIERLM_TRACE_DIR` is set and the step's position P is in `TIERLM_TRACE_POS` (comma list; unset or empty: none):
for every trace line at that step, also write `<TIERLM_TRACE_DIR>/p<P>/<NAME>.f32`:
- raw little-endian float32, exactly n0 numbers: the last token's column (a decode step has one token);
- written after the result is complete (synchronise first), named exactly as the line;
- the folder `p<P>` made by the producer; files overwritten if they exist.

Until a build writes them the referee compares the trace lines (summary level) and says so ("summary only").

### Names both sides must use

Compared: every name both sides printed at the same position. For qwen4exp the minimum, at every layer:

| Name | What |
|---|---|
| `attn_out-L` | the attention (or recurrent / Gated DeltaNet) block's output, before it is added back (injected) |
| `ffn_out-L` | the expert block's output including the shared expert (gated), before it is added back |
| `final` | the hidden state after the final norm, the head's input (new: neither prints it yet) |

Others (`inj_attn-L`, `inj_ffn-L`, `res-L`, `dn_*`...) are compared when both print them; a name on one side only is
listed, not failed. Other families: the same rule (block outputs before the residual, then `final`).

### Tolerance (gate.bat / environment: `ACC_LAYER_REL`, `ACC_LAYER_COS`, `ACC_TRACE_RMS_REL`, `ACC_KL_MAX`)

| Level | Measure | Passes when |
|---|---|---|
| whole vector | rel = max_i \|e_i - g_i\| / max_i \|g_i\|; cosine(e, g) | rel <= 0.03 and cosine >= 0.999 |
| summary (lines only) | rms: \|rms_e - rms_g\| / rms_g; first four: max \|e_k - g_k\| / max(rms_g, max \|g_k\|) | rms <= 0.05 and first four <= 0.03 |
| final logits after the last step (stdout of `--step`) | KL(ggml \|\| engine) | <= 0.005 nats and the same top token (unless the top two are within 0.25 nats) |

Also a failure: a position where ggml traced and the engine didn't (the step went to ggml's graph). The first vector
out of tolerance, in step then layer order, is named in the results: that is where the error enters. The engine
printing no trace at all is reported as skipped (with its "engine: not used ..." line), not failed.
These numbers are first guesses: after the first PC run, set them to at least 3 times the baseline engine's worst.

### The `Family` hook (what line a's contract needs to give)

- The family calls one core-owned sink at each traced point: name (result + layer, as above), position, a device
  pointer to n0 float32 numbers, n0. The sink does the rest (synchronise, copy, print the line, write the file).
- Tracing on means graph capture off for that run (today's engine does the same); the hook must not change results.
- When tracing is off the hook is not called (one branch per step, outside captured graphs).

## 2. Check P: placement

tierlm-logits with `TIERLM_SHOW_PLACEMENT=1 TIERLM_SHOW_HOMES=1` (added Dec 19) prints, today, from `Model::placement()`:
```
home weights: vram B ram B pinned B ssd B bytes, mode M
home layers: N, attention in vram A, ffn in vram F, kv in vram K, ssd S, cold-mapped C, repacked R
home layer L: ffn vram|ram|split, hot experts H
home gpu NAME: weights B kv B bytes, N layers
home context: N tokens, kv TYPE, B bytes
```
P passes when these lines and the placement summary lines are identical to the baseline's (exact bytes; no times).
The new engine should add one line per tensor from `TensorDesc` (contracts tensor.h), in file order:
```
home tensor NAME HOME device D pinned 0|1 layout LAYOUT type T bytes B
```
(HOME: vram, ram, ssd, split; for split, one more line per expert range: `home experts NAME FIRST-LAST HOME`.)

## 3. Check G: identical graphs

`TIERLM_GRAPH_HASH=1`: once per distinct graph a run records or captures (ggml graph or CUDA/HIP graph), one line:
```
graph: KIND tokens N nodes M hash H
```
- KIND: what the graph is for, no spaces (`prompt`, `decode`, `check`, `mtp`, `engine`, ...); N: tokens a step; M: nodes
  (kernels for a captured CUDA/HIP graph); H: 16 hex digits.
- H must depend only on the graph's structure: each node's op, type, shape, strides, parameters and its inputs' node
  indices (or kernel name, launch shape and argument layout), in order; never on addresses, times or data.
G passes when the set of lines equals the baseline's. No build prints them yet (src/model.cpp and the engine need it);
until then G reports "no hook", and a candidate that declares G fails for that.
