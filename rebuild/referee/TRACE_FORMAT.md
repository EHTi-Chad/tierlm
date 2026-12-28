# How the referee runs checks L, P and G

**The line formats are engine/include/tlm/CHECK_LINES.md's, and only those.** This file used to define them; it now
says only how the referee runs and judges the checks. If this file and CHECK_LINES.md disagree, CHECK_LINES.md wins and
this file is wrong. The referee reads the lines in one place, `gate/check_lines.py`; the selftest feeds it
CHECK_LINES.md's own templates and example, the output of the contract helpers (`tlm::placement_line`,
`tlm::placement_experts_line`, compiled from tensor.h), and the stand-in's lines, so a change on either side fails the
selftest. A line that starts like a check line but is not in the format is a **format error**: the check says
"bad format" (P, G) or fails (L), never drops it silently. The contract v2 lines (`place NAME home=...`,
`graph <kind> <width> <hex>`) are refused by name.

What src/ still has to print for the ggml path, and the header that prints it: NEEDS_FROM_SRC.md.

## 1. Check L: per-layer traces on decode steps

`tierlm-logits MODEL --step @ids` (one token a call, so every vector belongs to one position), twice:

| Side | Variables | Producer |
|---|---|---|
| ggml (reference, captured once with the baseline) | `TIERLM_TRACE=1 TIERLM_ENGINE=0` | src/model/step.cpp's eval callback |
| engine (every candidate) | `TIERLM_ENGINE_TRACE=1` | today the fork's tlm-engine.cu; next the new engine's `TracePoint` sink (family.h) |

Both also get `TIERLM_STEP_MARK=1` (tierlm-logits prints `step-pos T` before position T's step; a line's own ` pos P`
wins when present), and `TIERLM_TRACE_DIR=<folder>` + `TIERLM_TRACE_POS=<p1,p2,...>` for whole vectors
(`<dir>/p<P>/<NAME>.f32`, CHECK_LINES "L"). The ids are the Y1 prompt plus the first `LAYER_STEPS` (64) tokens of the
reference reply; whole vectors are asked for at the prompt's last position and reply tokens 1, 2, 16 and 64.

Names: CHECK_LINES "L" (`attn_out-L`, `ffn_out-L` at every layer, `final`). Today both producers spell the final norm
`final--1` (a layer of -1); the referee reads that as `final`, for lines and files alike, until NEEDS_FROM_SRC.md 2 is
done. Compared: every name both sides printed at the same position; a name on one side only is listed, not failed.
Missing minimum names are listed per side in the results (`missing_min_names`), not judged.

### Tolerance (`ACC_LAYER_REL`, `ACC_LAYER_COS`, `ACC_TRACE_RMS_REL`, `ACC_KL_MAX`)

| Level | Measure | Passes when |
|---|---|---|
| whole vector | rel = max_i \|e_i - g_i\| / max_i \|g_i\|; cosine(e, g) | rel <= 0.03 and cosine >= 0.999 |
| summary (lines only) | rms: \|rms_e - rms_g\| / rms_g; first four: max \|e_k - g_k\| / max(rms_g, max \|g_k\|) | rms <= 0.05 and first four <= 0.03 |
| final logits after the last step (stdout of `--step`) | KL(ggml \|\| engine) | <= 0.005 nats and the same top token (unless the top two are within 0.25 nats) |

Also a failure: a position where ggml traced and the engine didn't (the step went to ggml's graph), and any trace line
not in the L format. The first vector out of tolerance, in step then layer order, is named in the results. The engine
printing no trace at all is reported as skipped (with its "engine: not used ..." line). These numbers are first
guesses: after the first PC run, set them to at least 3 times the baseline engine's worst.

## 2. Check P: placement

tierlm-logits with `TIERLM_SHOW_PLACEMENT=1 TIERLM_SHOW_HOMES=1`, one short guessing run per candidate. Compared with the
baseline's, byte for byte and in order: the placement summary lines and every `home ` line (today's per-layer
`home weights:` / `home layers:` / `home layer L:` / `home gpu` / `home context:` lines, then CHECK_LINES "P"'s
`home tensor ...` and `home experts ...` lines). Also checked on each side: every `home tensor` / `home experts` line
in the format, a `split` tensor followed by runs from expert 0 in order without gaps or overlaps, `device -1` for
ram/ssd, `pinned 0` for vram/ssd. Today's ggml path prints no per-tensor lines yet (NEEDS_FROM_SRC.md 3).

## 3. Check G: identical graphs

`TIERLM_GRAPH_HASH=1`, the same run as P. G passes when the sorted set of `graph:` lines equals the baseline's. No build
prints them yet: G reports "no hook" until src/ calls the header (NEEDS_FROM_SRC.md 1), and a candidate that declares G
fails for that.

P and G are judged only for a candidate declaring `expect: P G` (4th field in candidates.txt); for the others the result
is reported.
