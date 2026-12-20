# What src/ must expose for checks G and L (and P per tensor) on the ggml path

For the integrator (and line j, who owns src/model/load*.cpp). Line i (the referee) may edit only rebuild/referee/ and
tools/logits.cpp. tools/logits.cpp cannot produce these lines: the trace callback, the graphs and the placed tensors are
private to `Model` (src/model.h: no accessor for the scheduler, a `ggml_cgraph` or the tensor list). So the producers are
written and tested here, as one header, and src/ only has to call them.

- Header: `rebuild/referee/producers/ggml_check_lines.h` (namespace `tlm_check`, needs only `ggml.h`).
- Test: `rebuild/referee/producers/test_ggml_check_lines.cpp` on a CPU-only ggml-base (the comment at its top has the
  commands). Dec 19, on this box: **CHECK LINES PASS**, 9 checks (same hash with other addresses, data, names and custom-op
  pointers; a different hash for another width, op parameter or source order; the header's hash equals an independent
  byte-by-byte FNV-1a of CHECK_LINES "G"; the L line and the `.f32` file read back), and the lines it prints parse with the
  referee's `gate/check_lines.py`.
- Include path: add `rebuild/referee/producers` for src/model/step.cpp and src/model/mtp.cpp only (or copy the header
  into src/ when the integrator prefers; it is self-contained).

Nothing below changes anything when its variable is unset: one `getenv` per process (cached in a static), one branch per
step.

## 1. G: `graph:` lines (TIERLM_GRAPH_HASH=1)

src/model/step.cpp, `Model::step`, right after `g.n_tok = n_tok;` (today line 405: after the graph is built or reused,
before `ggml_backend_sched_alloc_graph`, so the scheduler's splits and copies are not part of it):

```cpp
tlm_check::graph_once(plan ? "check" : n_tok == 1 && !groups ? "decode" : "prompt", n_tok, g.gf);
```

src/model/mtp.cpp, before its `ggml_backend_sched_graph_compute(sc, g.gf)` (today line 241):

```cpp
tlm_check::graph_once("mtp", n_tok, g.gf);
```

The DeepSeek V4 builder (`build_dsv4`) goes through the same `step` call, so it is covered. The fork's token engine
(tlm-engine.cu, kind `engine`) is not ggml-graph based; it would need its own fingerprint (CHECK_LINES "G", new-engine
rules) and is out of scope here: the new engine (line h) prints its own.

Once per (kind, width) per run, when first recorded. Two runs that take the same steps in the same order print the same
lines.

## 2. L: whole vectors, ` pos P`, and the name `final` (TIERLM_TRACE=1 with TIERLM_TRACE_DIR / TIERLM_TRACE_POS)

src/model/step.cpp, the TIERLM_TRACE eval callback (today lines 602-620). Today it prints the line itself and passes
no user data. Change it to pass the step's last position and use the header:

```cpp
struct TraceCb { int pos; };
TraceCb tcb{tok_pos.empty() ? -1 : tok_pos.back()};
ggml_backend_sched_set_eval_callback(sc, [](ggml_tensor* t, bool ask, void* ud) -> bool {
    const char* n = ggml_get_name(t);
    const bool mine = std::strncmp(n, "tr:", 3) == 0 && !std::strchr(n, ' ');
    if (ask) return mine;
    if (!mine || t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t)) return true;
    std::vector<float> v((size_t)ggml_nelements(t));
    ggml_backend_tensor_get(t, v.data(), 0, ggml_nbytes(t));
    const char* name = std::strcmp(n + 3, "final--1") ? n + 3 : "final";      // CHECK_LINES "L": `final`, no layer
    const int pos = ((TraceCb*)ud)->pos;
    tlm_check::trace_line(name, t, v.data(), pos);
    tlm_check::trace_dump(name, t, v.data(), pos);
    return true;
}, &tcb);
```

Notes:
- `tcb` must live until `ggml_backend_sched_graph_compute` returns (it does: same scope as `op_state` today).
- The position is the step's last token's (`tok_pos.back()`); for the referee's `--step` runs that is the token's index,
  which is what `TIERLM_TRACE_POS` names. With several conversations in one step it is the last group's last token.
- Cleaner than the `strcmp`: in src/model/build.cpp the final norm's name, `tr(x, "final", -1)`, gives `tr:final--1`;
  make `tr` print no layer for -1 (`ggml_format_name(t, layer < 0 ? "tr:%s" : "tr:%s-%d", ...)`), then pass `n + 3`.
  The referee reads `final--1` as `final` meanwhile (gate/check_lines.py `L_ALIASES`), so either order works.
- The fork's tlm-engine.cu (`Engine::tr`, today `snprintf(name, ..., "%s-%d", what, li)`) has the same `final--1` and
  prints no ` pos`; it needs the same two changes and a whole-vector write (it already copies the vector to the host).
  That is a ggml-fork change: compartment 4 / line h's port prints them through the `TracePoint` sink instead.
- Today's line format is unchanged apart from the optional ` pos P`; the summary fields are computed the same way.

## 3. P: one `home tensor` line per tensor (TIERLM_SHOW_HOMES=1)

CHECK_LINES "P" asks the ggml path to print one line per tensor, in file order, with `tlm::placement_line` /
`tlm::placement_experts_line` (engine/include/tlm/tensor.h), after today's `home ...` lines. tools/logits.cpp prints the
`home` lines but sees only `Model::placement()` (per-layer counts), so it needs one of:

- a `Model` method, e.g. `std::vector<tlm::TensorDesc> placed_tensors() const;` (name, file_type, type, layout
  `q8_from_bf16` where bf16_q8 turned it, home, device, pinned, bytes in memory; split expert stacks with their runs,
  as the experts' homes at load time), filled by the loader (line j's S3 makes placement a pure function: the natural
  place); or
- the loader printing the lines itself under TIERLM_SHOW_HOMES, straight after the load.

With the first, tools/logits.cpp (line i's) adds after its `home context:` line:

```cpp
for (const auto& t : m->placed_tensors()) {
    std::fprintf(stderr, "%s\n", tlm::placement_line(t).c_str());
    for (const auto& r : m->expert_runs(t.name)) std::fprintf(stderr, "%s\n", tlm::placement_experts_line(t, r.first, r.last, r.home).c_str());
}
```

Until then P compares the per-layer lines only (they are still exact bytes), and the gate says how many per-tensor
lines it compared (`0 per tensor`).

## 4. For CHECK_LINES.md (compartment 1): one clarification for G, ggml path

ggml stores pointers inside `op_params` for some ops, and they change from run to run, so feeding "the op_params bytes"
as written would make every hash differ. The header does not feed them:
- `GGML_OP_MAP_CUSTOM1/2/3`, `GGML_OP_CUSTOM` (src/model/ffn.cpp, attn.cpp, dsv4.cpp use them): only `n_tasks` (bytes
  8-11) is kept; the function and user-data pointers and the struct padding are fed as zeros;
- the fork's `GGML_OP_MOE_POST`, `GGML_OP_MOE_WAIT`: words 0-1 (the mailbox address) as zeros.

Also, a source is fed as a node index only if it is an earlier node of the same graph, else as a leaf (2^64-1, type,
ne[0..3]); null sources are skipped. Suggested sentence for CHECK_LINES "G", ggml path: "op_params bytes, with pointers
ggml keeps there (custom ops' function and user data, MoE mailbox) as zeros".
