# Tiny-model families on the GPU: triage of the first run

Run: RTX 5090, Windows, CUDA 12.9, MSVC, ggml fork 16cc67d8, results `2026-12-19_234613` (families.json). On Linux CPU
the same tests pass, byte-identical across builds (rebuild/review/REVIEW_WAVE2.md). Here only tiny_deepseek4 and
tiny_nemotron passed. Triage done on Linux CPU (no GPU), worktree w4-fam: every test below was re-run against a CPU
build of the same commit through the changed families.py, with torch 2.16 / transformers 5.27 from a local venv.

## Per test

| Test | Verdict on the 5090 | Cause | Kind |
|---|---|---|---|
| tiny_gemma3 | FAIL, exit 0, every pass `ok` | families.py wanted a last stdout line "PASS"; this test doesn't print one | **harness** (fixed) |
| tiny_gemma4 | FAIL, exit 0, every pass `ok` | same | **harness** (fixed) |
| tiny_dflash | FileNotFoundError | gate.bat builds only tierlm-logits/run/chat-check/tok-test/devices: no tierlm-dflash-check | **harness** (fixed) |
| tiny_encoders | FileNotFoundError on tierlm-embed | same: not built (the WordPiece part, which uses tierlm-tok-test, passed) | **harness** (fixed) |
| tiny_vision | FileNotFoundError on tierlm-vision | same: not built | **harness** (fixed) |
| tiny_flashnext_vision | FileNotFoundError on tierlm-vision | same: not built | **harness** (fixed) |
| tiny_flashnext | abort, gated_delta_net.cu:238 | GPU bug 1 below (head size 8) | **GPU bug** (ggml fork) |
| tiny_flashnext_mtp | abort, gated_delta_net.cu:238 | GPU bug 1 (head size 8) | **GPU bug** (ggml fork) |
| tiny_nemochonk | abort, gated_delta_net.cu:238 | GPU bug 1 (GDP: keys 8 wide, values padded to 8) | **GPU bug** (ggml fork) |
| tiny_qwen35 | `normal` FAIL on all 4 variants run; then 0 logits | GPU bug 2 below; then problem 3 (the 0 logits were a CPU `kv 8-bit` run) | **GPU bug** + unknown |
| tiny_sensenova | `normal` FAIL (3 at once 9.4e-02, limit 6e-02); then 0 logits | probably GPU bug 2's milder form; then problem 3 (in its MTP pass, CPU) | **GPU bug?** + unknown |
| tiny_models | 0 logits after qwen2 | problem 3 (qwen3's first `exact` run: CPU device) | unknown, needs the PC |
| tiny_deepseek | 0 logits at the first run | problem 3 (`exact`, CPU device, ids [5]) | unknown, needs the PC |
| tiny_inkling2 | "loop3: 0 logits, want 290" | problem 3 (loop3's `steps` pass: CPU device, TIERLM_BATCH_SPAN=64) | unknown, needs the PC |
| tiny_deepseek4, tiny_nemotron | PASS | | |

Also, tiny_inkling2 fails on the CPU too, apart from the GPU: its `earlier-q` variants (typical difference 8.5e-02,
limit 6e-02), known since REVIEW_WAVE2.md. The PC run stopped at loop3 before reaching them; expect that FAIL
next time whatever the GPU does.

Nothing found is Windows-only for sure. Problem 3 might be (see there). The not-built tools are the gate's build
step, which gate.sh had too. Windows hardening done anyway: the tests' children run with PYTHONUTF8=1 (Python's
default text encoding on Windows is the ANSI code page), and the tests that take the build folder add `.exe`.

## GPU bug 1: GATED_DELTA_NET with a head size other than 16/32/64/128 aborts on CUDA

`gated_delta_net.cu:238` is `GGML_ABORT("fatal error")`, the `default:` of `launch_gated_delta_net`'s `switch (S_v)`,
which has kernels only for S_v = 16, 32, 64, 128. `ggml_backend_cuda_device_supports_op` says yes to
`GGML_OP_GATED_DELTA_NET` unconditionally (ggml-cuda.cu:6198, `case GGML_OP_GATED_DELTA_NET: return true;`), so the
scheduler puts the op on the card and the launch aborts instead of the op running on the CPU.

The "engine: not used for this model (a width that isn't a multiple of 256)" line just before it is the token engine
declining the model (its widths are 64); not the cause. ggml's graph is what crashes.

- tiny_flashnext / _mtp: `linear_key_head_dim=8, linear_value_head_dim=8` (BASE in tests/tiny_flashnext.py), S_v = 8.
- tiny_nemochonk: GDP with `GK=8, GV=4`; build.cpp pads the values to the keys' width, S_v = 8.
- Real models: 128 (never hits this). The tiny Qwen3.5 tests use 16 on purpose (tests/tiny_qwen35.py's comment).

Smallest repro (any CUDA build): `python tests/tiny_flashnext.py <build>/tierlm-logits` (first `normal` run), or
`TIERLM_DEVICE=CUDA0 tierlm-logits <the tiny gguf> 5`.

Proposed fix, two parts:
1. ggml fork, `ggml-cuda.cu` supports_op (tiny; can't be tested on CPU, so not made here):
   ```c
   case GGML_OP_GATED_DELTA_NET: {
       const int64_t S_v = op->src[2]->ne[0];
       return (S_v == 16 || S_v == 32 || S_v == 64 || S_v == 128) && op->src[0]->ne[0] == S_v;
   }
   ```
   The second clause guards the kernel's reads of q/k rows (it reads S_v of each) when keys and values differ in width.
   Then the op runs on the CPU for these shapes and the tests can pass. Check upstream llama.cpp for the same hole.
2. Tests: with only (1), the GPU leg of these three tests never runs the CUDA delta-net kernel. Widen the tiny
   models' linear-attention head to 16 (flashnext: `linear_key_head_dim=linear_value_head_dim=16`; nemochonk:
   `GK=16`), check the CPU references still pass, so the kernel is covered. Not done here: it changes the models
   every earlier byte-identical comparison used; do it together with (1).

## GPU bug 2: Qwen3.5-family graphs wrong for multi-token steps on CUDA

tiny_qwen35, `normal` (default device = CUDA0, f16 KV), qwen3next:
`whole prompt 7.5e-01, one token at a time 1.1e-02, saved and restored 7.5e-01, 3 at once 3.5e-02`, top token wrong.
families.json counts 4 `normal` lines, 4 FAIL: qwen35, qwen35moe, qwen35moe fused and qwen3next all failed (their
lines were cut from the 1,200-character tail). `exact` (CPU, f32 KV) is 4e-06 on the same models. 75% of the logit
range is a real bug, not rounding.

What it narrows to:
- One token a step is fine, so the weights, the f16 KV cache and the single-token kernels are fine.
- Whole prompt and save/restore are the paths with long single-conversation batches (the 300-token prompt: 256 + 44;
  the restore finishes with a 150-token step). "3 at once" (several conversations' tokens per step, through
  `run(sq, t0, n)` with column views) is under the limit, though 3x worse than one at a time.
- tiny_sensenova is the same architecture with the same delta-net head size (16) and channel count (128). Its
  whole prompt is 2.0e-02 (fine) and only "3 at once" is high (9.4e-02). So the delta-net kernel at S_v=16 is not
  simply broken for n_tokens > 1. sensenova joins q/k/v+gate and beta+alpha in single tensors; tiny_qwen35's
  qwen35 variant keeps them separate (`ssm_beta`, `ssm_alpha`, 4-row matrices) and qwen3next uses `ssm_ba`.
- Real Qwen3.5/3.6 GGUFs (head 128) pass the gate's accuracy checks on this card, so it's tied to tiny shapes.
  Suspects in order: the delta-net kernel's S_v=16 configuration (a 16-thread block: two "warps" share one
  hardware warp, `warp_reduce_sum<4>` with a full mask) together with how many tokens a launch covers; ssm_conv's
  long-token kernel (n_t > 32: 32-token tiles; 300 isn't a multiple of 32); F32 mul_mat with 4 output rows and
  n > 1 (mmf/cuBLAS) for the separate beta/alpha.

Smallest repro: tiny_qwen35's `next` variant, `normal` pass, ids = the test's `long_ids` (300 tokens), no mode
flags (`tierlm-logits model.gguf <300 ids>`), against `TIERLM_DEVICE=cpu TIERLM_KV_F32=1`.

Next GPU run, to bisect (each one a single command, logs in the folder given):
```
python rebuild\referee\families\families.py run --bin <build> --only tiny_qwen35 --env TIERLM_VERBOSE=1 --logs <dir>
```
TIERLM_VERBOSE=1 makes tiny_qwen35 print each run's difference by prompt length (1, 3, 10, 300 tokens): failing at
10 tokens rules out the 256-token batch split and ssm_conv's long kernel (n_t > 32); failing only at 300 points at
them. Then `--env TIERLM_VERBOSE=1 TIERLM_BATCH=32` (prompt steps of 32 tokens, never the long conv kernel) and
`--env TIERLM_VERBOSE=1 TIERLM_NO_FA=1` (flash attention off). If 10 tokens fail too: make supports_op refuse
GATED_DELTA_NET when `v->ne[2] > 1` (a local experiment build) and see whether the error goes; that pins the kernel.

Proposed fix: none yet, root cause needs the card. Once pinned, the tiny_qwen35 `normal` pass is the regression test.

## Problem 3: tierlm-logits exits 0 with nothing on stdout (needs the PC)

Five tests died the same way: a run printed no logits and exited 0, and the test crashed computing a difference on a
0-length array. Every one of those runs was on the **CPU device** (TIERLM_DEVICE=cpu) of the CUDA build, the
`exact`/`kv 8-bit`/`steps`/MTP passes:

| Test | The run that printed nothing |
|---|---|
| tiny_models | qwen3, `exact`, its first run (ids [5]); llama, llama3, mixtral, qwen2 had passed `exact` and `normal` |
| tiny_deepseek | the very first run: `exact`, ids [5] |
| tiny_qwen35 | qwen3next, `kv 8-bit` (q8_0 KV, CPU), `--parallel 3` |
| tiny_sensenova | its MTP pass (`--mtp`, CPU, f32 KV) |
| tiny_inkling2 | loop3, `steps` pass (CPU, TIERLM_BATCH_SPAN=64) |

Not reproducible on Linux CPU: all five pass here through families.py. Many CPU runs on the PC did print logits,
so it isn't simply "the CPU device on a CUDA build". tools/logits.cpp has only two ways to print nothing and exit 0:
the logits vector came back empty (`Model::eval` returns {} only for no ids; `eval_seqs` leaves a conversation empty
if its last batch never came) or the process ended without flushing stdout (stdout to a pipe is fully buffered; a
teardown that ends the process early, e.g. a DLL's exit path calling ExitProcess, would lose it with exit 0, and
that would be Windows-only).

Done here (tools/logits.cpp, tiny): the logits are printed by one function that returns 1 with
"error: no logits for ..." when a vector is empty, and `fflush(stdout)` right after printing. So the next run tells
the two apart: an error line means the step returned nothing (a src/ bug, see its stderr); logits appearing means
the flush was it (Windows teardown; then find what ends the process). The tests now stop with the command, its exit
code and its stderr (tests/tinyrun.py) instead of the NumPy error, and families.py keeps each test's whole output.

## Changes in this branch

- families.py: PASS = exit 0 and no line saying FAIL (no last "PASS" line needed); each test's whole output, stdout
  and stderr in order, in `<logs>/<test>.log` (default `families-logs` beside --json); `--show` prints it live;
  `--env K=V ...` adds environment; `--only` takes names with or without `.py`; a test whose tools aren't built
  is "FAIL (not built in ...: tierlm-embed)" instead of a traceback; the tests run with PYTHONUTF8=1 and unbuffered.
  One test on the PC:
  `python rebuild\referee\families\families.py run --bin C:\dev\tierlm-rebuild\build-gate-cu12.9 --only tiny_qwen35 --show --logs C:\dev\referee\results\fam`
- gate.bat / gate.sh: with FAMILIES=1, also build tierlm-embed, tierlm-vision, tierlm-dflash-check (a failure there
  fails only those tests).
- tests/tinyrun.py `logits_of()`: used by every tiny test that reads tierlm-logits' logits (32 places).
- tiny_qwen35: the speculation summary is the "steps ..." line only (a GPU build's stderr has ggml_cuda_init lines).
- tiny_dflash, tiny_vision, tiny_flashnext_vision, tiny_encoders: `.exe` on Windows, "not built" message.
- report.py: a test's detail (e.g. "not built") shown next to its result.

## Needs a GPU run to confirm

1. Problem 3: rerun the families with this branch; read the logs of the five tests.
2. GPU bug 1: the supports_op patch, then the three tests (and the 16-wide test models).
3. GPU bug 2: the bisect above.
4. tiny_dflash, tiny_encoders, tiny_vision, tiny_flashnext_vision, tiny_gemma3/4 should pass once built/judged
   correctly (they pass on CPU here); their GPU legs haven't run yet.

## Follow-up (w5-gpufix, Dec 20; Linux CPU only, nothing here ran on a GPU)

### Bug 1: fixed as a fork patch, test models widened
- docs/ggml-patches/0001-gdn-supports-op.patch (format-patch against 16cc67d8, applies cleanly; README there says how it
  gets into the fork). supports_op: GATED_DELTA_NET only for S_v in {16, 32, 64, 128} with q/k rows S_v wide.
- tests: tiny_flashnext `linear_key/value_head_dim` 8 -> 16 (its DeltaNet conv is then 128 channels, so SSM_CONV is
  on the card too); tiny_nemochonk `GK` 8 -> 16 (conv 152 channels: SSM_CONV stays on the CPU, the delta-net kernel runs
  on the card); tiny_flashnext_mtp follows tiny_flashnext's BASE. All three pass on a CPU build (with the patch in the
  tree). The new weights put tiny_flashnext's qsa-16 case on an exact tie in the QSA indexer (2 heads: relu'd scores
  are often exactly 0, and tierlm's one-conversation and `--parallel` paths then kept different blocks from token 20,
  0.10 off; HF agreed with the parallel one): that case now has 16 indexer heads (worst 1.4e-05 exact). Worth knowing:
  tierlm's own paths break QSA ties differently.

### Bug 2: candidates from the code, and one run that pins it
What a whole prompt does that one token at a time doesn't, on this model (tiny_qwen35: S = 16, 2 key / 4 value heads,
conv 128 channels, F32 weights, FF 48):
1. F32 products with 4..16 columns go to ggml-cuda's MMF kernel (TF32 mma) when rows are a multiple of 32 (qkv 128,
   z 64, attention q/k/v/o, DeltaNet out); 1..3 columns use MMVF, > 16 cuBLAS. Whole prompts of 10 tokens and the
   restore's 5-token steps hit MMF; --step never does; --parallel 3's steps are 27+ columns (cuBLAS). This fits the
   pattern best, but sensenova has the same shapes and its whole prompt passes (2e-2, though 40x its --step error).
2. The delta-net kernel at S_v = 16: a 16-thread block (num_warps shrinks to 1 for 4 heads), so its
   `warp_reduce_sum<4>` uses a full 0xffffffff mask with lanes 16-31 absent (undefined behaviour in CUDA); and the
   kernel's in-place state write when the gdn+cpy cache fusion fires (it fires for both paths here).
3. ssm_conv's long-token kernel (n > 32, 32-token tiles), only on the 256/44/150-token steps.
4. Flash attention over many query rows with the f16 cache, the gated-q views (q is a strided view of [q | gate] going
   into rms_norm and rope); these are the same code for sensenova, which argues against them.
5. CUDA graphs / ggml-cuda fusions that only match multi-token shapes (unary+mul fusion with broadcast operands is
   refused for n > 1, so the unfused paths run there).
Nothing in tierlm's graph code (build.cpp / attn.cpp) differs between the two paths beyond shapes (`all` only skips
a ggml_cont of a column view), so no fix was made there.

The next run, one command (adds `gdn_diag` to the logs, result INFO):
```
python rebuild\referee\families\families.py run --bin <build> --only tiny_qwen35 --env TIERLM_FAM_DIAG=1 TIERLM_TIMING=1 --logs <dir>
```
gdn_diag.py (this folder) prints, for qwen3next and qwen35: the error at 1, 2, 3, 4, 5, 8, 10, 16, 17, 33, 64, 256, 257
and 300 tokens on the CPU and the GPU; then at the failing lengths the error with each switch (f32 KV, flash attention
off, GGML_CUDA_DISABLE_FUSION, GGML_CUDA_DISABLE_GRAPHS, CUDA_LAUNCH_BLOCKING, 32-token steps, cuBLAS f32, and each op
type moved to the CPU with TIERLM_CPU_OPS) and which ones clear it; then TIERLM_TRACE=1 on both devices at the shortest
failing length, every traced tensor's RMS and last numbers side by side, and the first tensor (and layer) more than 3%
off. Reading it: "MUL_MAT on cpu" clearing it with failures only at 4..16 tokens = candidate 1; "GATED_DELTA_NET on
cpu" = candidate 2; failing only from 33 tokens and cleared by "SSM_CONV on cpu" = 3; "no fusion"/"no CUDA graphs" =
5. If the trace run itself comes out right, the trace's graph splits hide it (fusion or graph capture across nodes).

### Problem 3: what can make tierlm-logits exit 0 with nothing on stdout (device=cpu, CUDA build, Windows)
From the code (tools/logits.cpp, Model::eval) the possibilities are:
1. The step returned an empty vector (`eval` returns {} only for no ids; `eval_ex` with no logits read back) and the
   old code printed nothing. Since w4-fam this is "error: no logits ..." and exit 1.
2. Output lost on the way out: stdout to a pipe is fully buffered; with the UCRT as a DLL, stdio is flushed late in
   process exit, after other DLLs' detach code runs. A fault or a TerminateProcess(…, 0) in a DLL's teardown (CUDA
   runtime, the OpenMP runtime with ggml-cpu's worker threads still parked, a backend DLL freed while its threads
   run) ends the process with main's exit code 0 and the buffer unflushed. Intermittent, CPU-device runs only (they
   are the ones with a busy CPU thread pool), not on Linux: fits all of it. w4-fam's fflush in print_logits removes
   the symptom; it doesn't remove the teardown fault.
3. Something calling exit(0)/ExitProcess(0) during load or the step: no such call in src/ or tools/logits.cpp (grep),
   so it would be inside ggml or a driver.
exit_probe.py (this folder, also run by TIERLM_FAM_DIAG=1) repeats the five kinds of failing run 25 times each, plus
one-thread, CUDA_VISIBLE_DEVICES=-1 and GPU controls, all with TIERLM_TIMING=1, and sorts each outcome: ok /
no-logits (1) / lost-output, i.e. exit 0 after "time: prompt" (2) / died-step or died-load, i.e. exit 0 before it (3) /
crash with its code. Run it once against the new build and once against the Dec 19 build (before the fflush):
`python rebuild\referee\families\exit_probe.py <old build>\tierlm-logits.exe`. With TIERLM_TIMING=1 in --env, every
test's "printed no logits" message now carries those time lines too.
