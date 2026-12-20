# RAM experts on the new engine: wiring the Qwen4 family (compartment 7, w5-ramx)

Goal: Y3 (Q4_K_XL at 256K) and Y4 (16 GB) run on the engine instead of ggml's graph. Today the engine refuses when any
expert is off the card. With this, a split layer runs its VRAM picks on the card and its RAM picks on the CPU worker,
in the same step and the same captured graph, the way src/moe_worker.h does on the ggml path.

| Piece | File |
|---|---|
| card end: `k_mbx_post`, `k_mbx_combine`, `mbx_bind_arrays`, `mbx_size`, `mbx_ticks`, launch helpers | engine/kernels/mailbox.cuh |
| expert homes: ExpertBank per layer, slot_of, slot scales, mailboxes, worker jobs, live moves, hot counts | engine/core/expert_home.{h,cpp} (`tlm::ExpertHome`, an `ExpertTable`) |
| CPU worker: per-pick answers (`add_experts(..., per_pick = true)`, `cpu::expert_picks`, `Kernels::rows_same`) | engine/cpu/worker.*, cpu.*, kern.inc |
| tests | engine/kernels/tests/mailbox_emu.cpp, mailbox_compile.cu, mailbox_test.mk |

## 1. Core, at load (whoever builds the ExpertTable: compartment 2's placement)

```cpp
ExpertHome home;                                       // the Core's experts(): it is an ExpertTable
std::vector<ExpertHomeLayer> L;                         // per MoE layer: sizes, parts (vram slot array + ram copy),
                                                        // slots_own/cap, vram_experts (slot order), recipe
home.init(gpu, copy_stream, n_layer, L, kWidestWindow); // allocates slot_of, slot scales, mailboxes (Mapped), state
home.attach(worker);                                    // one per-pick job per split layer on the cpu::Worker
```
Rules `init` enforces: a split layer needs a RAM copy of every expert (`ExpertPart::ram`, file layout, a type the CPU
kernels read); a layer with every expert in VRAM must hold expert e in slot e (no remap pass is recorded for it).
The mailbox is allocated `MemKind::Mapped`; on HIP the backend must make it coherent (`hipHostMallocMapped |
hipHostMallocCoherent`) or the card's writes sit in L2 until the kernel ends and the worker never sees them.

Each step: `worker.begin()` before replaying the graph, `worker.end()` after the stream sync. `end()` false = the step's
numbers can't be trusted (a wait timed out, a job was refused or cancelled): drop the step and rerun it on the old path
(rule 6). To abandon a step in flight (user stop): `home.cancel()` (every waiting combine returns at once), then
`worker.end(true)`.

Between replies (no step in flight, worker idle): `home.count_picks(picks_host, n_tok, n_moe, n_used)` after steps
(StepIo::picks copied back, optional), then `home.plan(il, home.hottest(il, slots_own), moves)` and `home.apply(moves)`.
Graphs stay valid: moves change slot bytes, slot_of and slot scales, never addresses.

## 2. The family's bind (engine/families/qwen4exp, family.cpp / q4x_engine.cu)

Per MoE layer `il`: `const ExpertBank* b = core.experts().layer(il)`.
- Expert weights from the bank, not the TensorTable: `b->gate_up.vram` (or `gate` + `up`) and `b->down.vram`:
  data = slot 0, `nb1` row bytes, `nb2` slot stride. Per-expert scales: `b->down.scale` etc. They are in **slot
  order** (identical to id order on an all-VRAM layer).
- `b->all_vram`: record exactly today's experts block (router ids are slots). Nothing else changes.
- otherwise (split) also keep: `b->slot_of`, `b->mailbox` (host header, for `mbx_bind_arrays`), `b->mailbox_dev`, and
  allocate once:
  - `st`: 4 ints per split layer, **zero** at bind (`core.upload(zeros, 16 * n_split, &st)`); the kernels keep the
    counter zero and carry the posted number from post to combine;
  - `sel_v`, `where`: `int[16 * n_used]` each, scratch, any content, shared by all layers;
  - `ydummy`: `float[16 * E]`, scratch (experts.cuh's own combine writes there and nobody reads it).

## 3. The family's step: the experts block of a split layer (q4x_engine.cu, after `k_router`, ~line 435)

Order in the stream (all from device memory, so it records into the window graphs like any kernel; all four take PDL):

1. `k_router` as today -> `sel`, `wsel`, `sgraw`.
2. **post** (new):
   ```cpp
   MbxPostArgs pa = {}; MbxCombArgs ca = {};
   pa.sel = sel; pa.wsel = wsel; pa.topk = NU; pa.nmax = W; pa.n_expert = m.n_expert;
   pa.slot_of = b->slot_of; pa.hot_only = &core.io().args->hot_only;      // or null
   pa.x = h; pa.x_stride = E; pa.x_dim = E;                               // the floats hq was rounded from
   pa.sel_v = sel_v; pa.where = where; pa.st = st + 4 * split_index; pa.n_dev = &cur->n;
   mbx_bind_arrays(*b->mailbox, b->mailbox_dev, &pa, &ca);
   mbx_post_launch(pa, stream, cc_major, pdl);
   ```
3. `k_exp_gate_up(_t)` exactly as today except: `ep.g/u` and strides from the bank's `vram` views, `ep.sc_g/sc_u` from
   the bank (slot order), **`ep.sel = sel_v`**. Shared-expert slot unchanged.
   (The shared expert on its side stream, the "apart" path: unchanged.)
4. `k_exp_down(_t)` as today except: bank views and scales, **`dp.sel = sel_v`**, and **`dp.X = nullptr; dp.y = ydummy;
   dp.y_stride = E`** (its own combine goes to the dummy).
5. **combine** (new), replacing the adds experts.cuh did:
   ```cpp
   ca.where = where; ca.st = pa.st; ca.timeout = mbx_ticks(2000.0, clock_khz);  // HIP: hipDeviceAttributeWallClockRate
   ca.wsel = wsel; ca.has_shared = sh_slot; ca.sg = L.gate_inp_s.data ? sgraw : nullptr; ca.yd = yd;
   ca.E = E; ca.topk = NU; ca.nmax = W; ca.n_dev = &cur->n;
   // plain: add into the copies                    // traced or "apart" shared expert: store, then k_add_inject as today
   ca.X = X; ca.X_stride = HC * E; ca.inj = injf; ca.inj_stride = HC; ca.HC = HC;   // or ca.y = ty / yex; ca.y_stride = E;
   mbx_combine_launch(ca, stream, cc_major, pdl);
   ```
   ("apart" path: `has_shared = 0`, `ca.y = yex`, then the existing `k_add_inject(X, yex, ysh, injf)`.)

Both tiers (P and T expert kernels) take `sel_v` the same way: the grouping in `exp_group` only compares ids.

### What the numbers do

The combine adds the picks in router order, each with its own weight, then the shared expert, then `X += s * inj`:
experts.cuh's arithmetic exactly. With every pick in VRAM the result is bit-identical to today's path (tested). A pick
answered by the CPU differs from the card's only by the two sides' expert numbers (8-bit input rounding, dot order:
measured 2e-7 relative on the test layer); a token's numbers never depend on the window width (the CPU's per-pick jobs
use `rows_same`), so checks of guesses still equal plain steps. On a model built so both sides are exact, split ==
all-on-card == float reference bit for bit.

### Overlap

Post right after the router; the card then does every VRAM pick (and the shared expert) while the CPU works; only the
combine waits. Qwen4's next layer (DeltaNet or attention) reads this layer's output through the copies, so nothing from
the next layer can move ahead of the combine inside one conversation's step. A window with no RAM pick posts nothing
and the combine doesn't wait (hot experts in VRAM make that common).

## 4. Known costs and follow-ups

- experts.cuh treats `sel = -1` as "the shared expert": RAM picks become one extra shared-expert group (its weights read
  once more) in windows that have RAM picks. Proposed 2-line change for the kernel owner: in `exp_group`, a slot whose
  `sel < -1` does nothing; `k_mbx_post` then writes -2. A flag in ExpDownArgs to skip `exp_down_finish`'s combine would
  drop the dummy store too.
- Mapped-memory traffic per split layer and window: post writes `n * E * 4` bytes plus `8 n * topk` bytes; the combine
  reads `RAM picks * E * 4` bytes (8 KB a RAM pick at E = 2048). Polling: one thread per 32-row block reads `done` with a
  200 ns sleep (CUDA) / `s_sleep 2` (HIP).
- Mailbox size per split layer: `mbx_size(n_used, 16, E, E)` (per-pick out array; ~1.2 MB at E = 2048, 8 picks).
- CPU side, AVX-512 CPUs: per-pick jobs use the 256-bit core for 2-4 token groups too (the 512-bit pair core changes a
  token's sums with the group size). Decode (one token a group) is unchanged; multi-token groups give up the 512-bit
  core's gain. Measure on the 9950X3D.
- Contract notes for compartment 1: core.h's `ExpertPart::scale` should say "by VRAM slot" (ExpertHome fills it so);
  ExpertBank could carry the mailbox state (`st`) so families don't allocate it.
- Not done: lending slots past `slots_own` during prompts; moves for parts whose RAM copy is a CPU repack (refused);
  RAM experts for prompt chunks wider than 16 (`max_tok_mailbox`).
- Not run on a GPU: everything above is host emulation plus compile checks (sm_75/86/89/120 via clang + CUDA 12.8 ptxas,
  gfx1100-1201 via clang -x hip). First card run: `mailbox_emu`'s cases as a GPU test, then Y4.
