# tierlm's changes to ggml, and what we learned about it

tierlm runs on [ggml](https://github.com/ggml-org/ggml) (MIT license), the tensor library behind llama.cpp. We change
very little of it: **about 1,100 lines in 28 files**, listed here in full so anyone can review them, reuse them, or offer them
upstream. This page also records three things about ggml that took us a while to find and that matter to anyone
building on ggml directly rather than through llama.cpp.

- Base: ggml-org/ggml commit `da8e2a54` ("ci : upload API/ABI reports as artifacts (#1666)")
- Plus one newer ggml commit, taken as it is: `cd93ab15` ("Quant: OCP FP8 E4M3 support", by Oliver Simons of NVIDIA),
  which adds the 8-bit float type `GGML_TYPE_F8_E4M3`. NVIDIA's own NVFP4 files of Qwen4-35B-A3B store their n-gram
  table in it, and a GGUF reader without the type refuses the whole file (0.9.12). It is not counted in the lines above.
- The changes: [`ggml-tierlm.patch`](ggml-tierlm.patch) in this folder (apply with `git apply` in a ggml checkout of that commit
  with `cd93ab15` picked onto it),
  also on the `tierlm` branch of [EHTi-Chad/ggml](https://github.com/EHTi-Chad/ggml), which tierlm uses as its submodule
- License: the changes are MIT, like ggml itself

| # | Change | Files | Lines | Why |
|---|---|---|---|---|
| 1 | The CPU expert multiply skips negative expert ids | `src/ggml-cpu/ggml-cpu.c`, `src/ggml-cpu/repack.cpp` | +12 −2 | Lets a MoE layer be split between VRAM and RAM by expert, without the CPU doing work for experts that are on the GPU |
| 2 | Optional per-split timing in the scheduler | `src/ggml-backend.cpp`, `include/ggml-backend.h` | +38 | Shows where each token's time goes (GPU work, CPU work, copies between them) |
| 3 | CPU and GPU at once, and fewer waits between them (opt-in) | `src/ggml-backend.cpp`, `include/ggml-backend.h` | +80 | A layer split between VRAM and RAM used to run its CPU half, then its GPU half; now both run together |
| 4 | Optional time per op kind on the CPU | `src/ggml-cpu/ggml-cpu.c` | +27 | Shows which CPU ops a token's time goes to (`TIERLM_CPU_OP_TIMES=1`) |
| 5 | The GGUF reader checks type numbers before treating them as types | `src/gguf.cpp` | +2 −2 | A damaged or hostile GGUF file no longer causes undefined behaviour while it is being refused |
| 6 | The hyper-connection stream mixer takes 2 streams too | `src/ggml.c`, `src/ggml-cpu/ops.cpp`, `src/ggml-cuda/dsv4-hc.cu`, `src/ggml-vulkan/ggml-vulkan.cpp`, `src/ggml-sycl/ggml-sycl.cpp` | +34 −16 | SenseNova-Loop mixes 2 residual streams with the same Sinkhorn normalisation as DeepSeek V4's 4 |
| 7 | CUDA flash attention's vector kernel reads a mask per head | `src/ggml-cuda/fattn-vec.cuh`, `src/ggml-cuda/fattn.cu` | +7 −5 | Inkling 2's attention bias by distance, per head, as the mask: its replies take the fast attention kernel like other models' |
| 8 | CPU flash attention for a few queries over a long quantized cache | `src/ggml-cpu/ops.cpp`, `src/ggml-cpu/ops.h`, `src/ggml-cpu/ggml-cpu.c`, `src/ggml-cpu/common.h` | +155 −1 | Attention over an 8-bit cache in RAM while writing (1 token, or a speculative check of up to 16): each block of the cache is turned back into numbers once for all the heads that share it, not once per head and query |
| 9 | A new tensor's bytes are all set, the gap in it too | `src/ggml.c` | +13 −16 | A graph built again is, byte for byte, the graph the CUDA engine recorded, so the recording is used again instead of made anew |
| 10 | Sparse CUDA attention converts only the rows it gathers from a quantized cache | `src/ggml-cuda/fattn-common.cuh`, `src/ggml-cuda/convert.cu`, `src/ggml-cuda/convert.cuh` | +110 −15 | Qwen4 and Qwen3.8 Flash-Next deep in a long conversation with an 8-bit context memory: the whole cache was turned into 16-bit numbers for every step and attention layer, though the attention reads only about 2,000 positions of it |

Nothing else in ggml is changed. tierlm also turns on one existing ggml build option (CUDA graphs, see Finding 1).

**Status.** These changes are made for tierlm and are not offered to ggml as they stand. Change 1 is small and
self-contained, but gives negative ids a meaning only on the CPU; a change for ggml itself would likely need every
backend to agree. Change 2 keeps one set of totals for the whole program (fine for tierlm, which runs one scheduler)
and is switched on by a tierlm-named variable; for ggml it would need per-scheduler counters and a neutral name. Changes 5,
9 and 10 are plain fixes that could go to ggml as they are. The findings below need no changes to ggml at all.

---

## Change 1: the CPU expert multiply skips negative expert ids

**What.** `GGML_OP_MUL_MAT_ID` (the "multiply each token by the experts it picked" op of mixture-of-experts models)
takes an `ids` tensor with each token's chosen experts. On the CPU, an id below 0 now means *no expert here*: that
token's output row is set to zero and nothing is computed for it. Ids from 0 up work exactly as before.

```c
// src/ggml-cpu/ggml-cpu.c, ggml_compute_forward_mul_mat_id (the same 5 lines in repack.cpp's forward_mul_mat_id)
const int32_t i02 = *(const int32_t *) ((const char *) ids->data + iid1*ids->nb[1] + id*ids->nb[0]);

// tierlm: a negative id means "no expert here" (a pick computed elsewhere): its output row is zero
if (i02 < 0) {
    memset((char *) dst->data + id*dst->nb[1] + iid1*dst->nb[2], 0, dst->ne[0]*sizeof(float));
    continue;
}
assert(i02 < n_as);
```

**Compatibility.** A negative id used to be invalid (an assert in debug builds, out-of-bounds reads in release
builds), so no working graph changes behaviour. The zeroing is done by thread 0 while it groups the rows, before the
barrier, so no other thread writes those rows. The tiled and repacked paths only ever see the grouped rows, so they
need no change. Only the CPU backend understands negative ids: the GPU backends still need valid ids (see Finding 2).

**Why.** tierlm can keep a model's most-used experts in VRAM and the rest in RAM ("hot experts"). Each such layer is
then two expert tensors: the experts in VRAM, computed by the GPU, and the experts in RAM, computed by the CPU. Every
token's picks are looked up in both: a pick that lives in the other part has to go *somewhere*. Before this change it
went to an all-zero stand-in expert with weight 0, which gives the right sum, but the CPU still multiplied the zero
expert out in full for every such pick. With 72% of the picks in VRAM, the CPU did as many expert multiplies as
without the split.

**Measured** (RTX 3070 laptop, Qwen3.6-35B-A3B UD-Q3_K_XL, CPU work per token with ggml's timing from Change 2):

| | CPU work per token |
|---|---|
| Experts in RAM, no split | 17.9 ms |
| Hot experts, picks of VRAM experts sent to the zero expert | about as much (the split was 18.2 against 23.3 tok/s) |
| Hot experts, picks of VRAM experts skipped (this change) | 13.6 ms |

**Exactness.** tierlm's tests compare every model type against a NumPy reference, with the model split over a
stand-in GPU and RAM at several VRAM sizes; split layers match to ~1e-6.

---

## Change 2: optional per-split timing in the scheduler

**What.** With the environment variable `TIERLM_PROFILE` set, `ggml_backend_sched_compute_splits` waits for each
split and adds up, per backend, the time spent copying the split's inputs in and the time spent computing it. A new
function reads (and optionally resets) the totals:

```c
// include/ggml-backend.h
// arrays have GGML_SCHED_MAX_BACKENDS (16) entries, indexed like the backends given to ggml_backend_sched_new
GGML_API void ggml_backend_sched_profile(double * copy_us, double * compute_us, int64_t * splits,
                                         int64_t * inputs, int64_t * graphs, bool reset);
```

When the variable is not set, the only cost is one `if` per split. When it is set, every split is waited for, so the
times add up correctly but everything runs a little slower than normal.

**How tierlm uses it.** Every 64 reply steps (graphs of up to 8 tokens) tierlm prints, for example:

```
profile: 64 graphs, 1.0 tokens each: 45.99 ms each = prepare 2.50 + compute 43.18 + read out 0.32
profile:   CUDA0       30.0 splits,   32.0 inputs: copy in   1.28 ms, work  22.57 ms per graph
profile:   CPU         30.0 splits,   58.0 inputs: copy in   1.46 ms, work  17.86 ms per graph
```

**What it found.** The GPU line above: 22.6 ms of GPU work per token for a part of the model that an RTX 3070 can
read in 2–3 ms. The GPU was spending its time launching thousands of small kernels, not computing. That led to
Finding 1, which made generation about 50% faster (21.7 → 33.3 tok/s on that laptop).

---

## Finding 1: CUDA graphs are off unless you turn them on, and they need a stable graph

ggml's `GGML_CUDA_GRAPHS` CMake option defaults to **OFF** (its description says "llama.cpp only"); llama.cpp turns it
on for itself. Without it, every op of every token is a separate kernel launch, and on Windows (WDDM) launches are
slow. With it, ggml records a split's kernels once and replays them with one launch.

Turning it on is not enough: ggml re-records (and, after a change, stops replaying until two identical calls in a
row) whenever a node's shape or data pointer changes. A plain decoding loop changes them every token. What tierlm
does so the replay holds (all outside ggml, in `src/model.cpp`):

1. **Write the KV cache by index, not into a view at the current position.** A `ggml_cpy` into
   `ggml_view(cache, offset = n_past)` has a new data pointer every token. `ggml_set_rows(cache, k, pos)`, with the
   positions as an input tensor, has the same graph every token.
2. **Let attention cover the cache in steps of 256 positions.** The K/V views and the mask are padded up to the
   next multiple of 256 (the extra positions are masked with -inf, so the result is exactly the same), so their
   shapes change once every 256 tokens instead of every token. The cache buffer is cleared at allocation, so the
   padded part never holds NaNs.
3. **Build each kind of graph in its own memory.** ggml-cuda keys its recorded graphs by the address of a split's
   first node. tierlm builds its graphs into a reused buffer; one-token steps, several-token steps (speculative
   decoding's check) and the MTP draft head now each get their own buffer, so they don't overwrite each other's
   recording.

**Measured** (same laptop and model, tierlm's "Find the fastest settings", tok/s):

| | before | after |
|---|---|---|
| Experts in RAM | 21.7 | 33.3 |
| Whole layers | 13.2 | 13.0–14.4 |
| Best setting (with speculative decoding) | 31.6 | 35.3 |

Results are identical: only how the work is launched changes.

## Finding 2: CUDA's expert multiply assumes a token never picks the same expert twice

`ggml_cuda_mul_mat_id` sorts the picks by expert (`mm_ids_helper` in `mmid.cu`) before the batched multiply (mmq).
Within a token, each lane that matches the current expert writes its slot to the same compacted index, so if one
token lists the same expert twice, one slot is lost; for gate/up the inverse map entry for it is then never written,
and the quantize step reads an uninitialised index and writes out of bounds. The result is
`CUDA error: an illegal memory access was encountered`, reported later at a synchronize or in `ggml_cuda_mul_mat_q`.

A router never picks an expert twice, so this does not happen in normal use. It does happen as soon as ids are
remapped, for example several picks pointing at one stand-in expert, as tierlm's hot-expert split first did. The CPU
backend handles repeats correctly, so a test on the CPU (or on ggml's RPC backend, which computes on the CPU) does
not show it. With `CUDA_LAUNCH_BLOCKING=1` the error is reported at the failing kernel.

tierlm's fix (outside ggml): before ids go to a GPU, a small CPU op moves any repeated id in a token to a distinct
unused expert of that part, whose weight is 0 there.

## Finding 3: ggml moves big batches of RAM weights to the GPU by itself

With `op_offload` on in `ggml_backend_sched_new` (tierlm turns it on when weights are split), ops with weights in RAM
and a batch of at least 32 tokens (`GGML_OP_OFFLOAD_MIN_BATCH`) run on the GPU: the weights are copied over for that
op. That is why reading a long prompt is fast even with experts in RAM. It also means a graph's RAM part is not always
computed by the CPU, so anything that only the CPU accepts (like Change 1's negative ids) must not reach those ops
for big batches. tierlm uses negative ids only for batches below that size, and distinct ids otherwise.

## Finding 4: CUDA attention beside a quantized cache, and when telling it what a query sees pays (0.9.4)

No change to ggml: what its CUDA attention does with a q8_0 KV cache, measured with `tierlm-attn-check` (head size
256, 2 key/value heads, 24 heads) on an RTX 5090.

- One or two queries go to the vector kernel, which reads the quantized cache as it is. From three, the tensor-core
  kernel first makes f16 copies of the whole K and V it was handed (its working memory holds them: 518 MB for 256K
  positions), and that copy is most of a small step's cost deep in a long cache: 4 queries over 72K positions take
  0.28 ms a layer beside q8_0 and 0.17 beside f16, and 0.82 ms over 256K of q8_0. The vector kernel slows with length
  too, so two queries can cost more than three (1.79 ms against 0.80 at 256K); a step that must stay small in memory
  is still best kept to two.
- `ggml_flash_attn_ext_set_n_kv_max(op, n)` says no mask row has more than n finite entries; the kernel then gathers
  those columns (it needs the cache to be at least 4,096 positions and twice the gather). With a key/value sharing
  above 4, up to 4 queries each gather their own; more share one gather a tile of 8 queries (the union of what they
  see). That is faster than the mask for up to 4 queries and from about 24, and slower in between (7 queries over 72K
  positions: 0.53 ms against 0.34). The table is in ARCHITECTURE.md ("Flash-Next deep in a long conversation").
- Both ways the result is parts in ten thousand of its largest value from the exact one (half precision).

## Finding 5: the hyper-connection ops fit Flash-Next's stream mixers (0.9.4)

`ggml_dsv4_hc_pre_gated` (the mean over the copies of sigmoid(gate) x copy) and `ggml_dsv4_hc_post` without a
combining matrix (copy + output x weight) are Qwen3.8 Flash-Next's two stream operations exactly, on the CPU, CUDA and
Vulkan (Vulkan: 4 copies only). tierlm built them from plain ops until 0.9.4; the fused ops give the same numbers bit
for bit on the CPU and take 16 GPU kernels a layer fewer. With CUDA graphs replaying, that is worth about 1%.

---

## Change 3: CPU and GPU at once, and fewer waits between them

**What.** One new switch, off unless a program turns it on:

```c
// include/ggml-backend.h
GGML_API void ggml_backend_sched_set_overlap(ggml_backend_sched_t sched, bool overlap);
```

With it on, `ggml_backend_sched_compute_splits` changes in three ways:

1. **A CPU split right after a GPU split, with nothing to copy in, starts at once.** Normally such a split first
   waits for the GPU to finish everything queued ("the allocator may have reused buffer regions across splits").
   Between a GPU split and a CPU split that wait protects nothing: the CPU never reads or writes GPU memory, so
   whatever the CPU needs from the GPU reaches it as an input copy, which waits; and whatever the CPU makes goes back
   to the GPU as an input copy of a later split, which waits for the GPU first. So the GPU keeps working on its queue
   while the CPU computes.
2. **A CPU split's inputs from a GPU are fetched together.** Each one used to wait for the GPU and then copy
   (`cudaMemcpy` plus a stream wait, tens of microseconds on Windows). Now all of them are queued as asynchronous
   reads (`ggml_backend_tensor_get_async`) and waited for once.
3. **A GPU split's inputs from the CPU are sent together** (`ggml_backend_tensor_set_async`), then waited for once,
   so the CPU may reuse that memory as soon as the next split starts.

Inputs set by the program (`GGML_TENSOR_FLAG_INPUT`) and weights still go through the normal path.

**How tierlm uses it.** A mixture-of-experts layer whose busiest experts are in VRAM and the rest in RAM ("hot
experts") is built in this order: the GPU runs attention and the router; the CPU does the bookkeeping (which picks
are in VRAM and which in RAM) and takes its own copy of the layer's input; the GPU is given the VRAM experts and the
shared expert; the CPU then computes the RAM experts *while the GPU computes its part*; the GPU adds both. Before, the
graph ran the RAM experts first and the VRAM experts after, so one device always waited for the other.
`TIERLM_OVERLAP=0` turns all of this off; `TIERLM_OVERLAP=2` keeps the new order but waits at every step (a test: the
output must be the same as with overlap on, and it is).

**Measured** (RTX 3070 laptop, Qwen3.6-35B-A3B UD-Q3_K_XL, 6.1 GiB in VRAM and 9.7 GiB in RAM with hot experts,
greedy, 200 tokens, 6 CPU threads; tierlm 0.8.3-dev):

| | Generation |
|---|---|
| Before (one device after the other) | 22.0–23.0 tok/s |
| This change | 32.2 tok/s |
| This change, plus reusing the reply graph (a tierlm change, not ggml's) | 36.2–36.7 tok/s |

It helps most where the CPU and the GPU each have real work per layer. On an RTX 5080 with a fast 9800X3D (little
CPU work), "busiest experts in VRAM" went from 93.6 to 105.3 tok/s with this and the graph reuse together. On an
RTX 5090 with Qwen3.8 Flash-Next (most of its time is attention and DeltaNet work that has to finish before the
experts can start) it made no clear difference either way: about 50 tok/s with or without it.

**Safety.** The output with overlap on is identical, token for token, to the same graph run with every wait in place
(`TIERLM_OVERLAP=2`), across 200- and 300-token replies.

---

## Change 4: optional time per op kind on the CPU

**What.** With `TIERLM_CPU_OP_TIMES=1`, the CPU backend's first thread notes how long each op takes, including the wait
for the other threads after it, adds it up per op kind, and prints the totals every 4000 CPU graphs. Off, it costs
one test per graph.

```
cpu op times over 4000 graphs (850.9 ms): ... MUL_MAT_ID 825.3ms/5925 CONT 4.6ms/7900 GET_ROWS 9.6ms/7950 ...
```

**What it found.** On a laptop with an RTX 3070, Qwen3.6-35B-A3B with its RAM experts on the CPU: 97% of the CPU's
time is the expert multiplies, and the dozens of small bookkeeping ops per layer cost under 3%. So merging those
small ops would gain nothing; the multiply itself is what to speed up.

---

## Change 5: the GGUF reader checks type numbers before treating them as types

**What.** A GGUF file stores each tensor's type and each key's value type as a 32-bit number. ggml's reader cast that
number straight to `ggml_type` or `gguf_type` and checked the range afterwards. In C++ that cast is undefined
behaviour when the number is outside the enum's range, so a damaged or hostile file could, in principle, let the
compiler skip the check that follows. Now a number out of range becomes `GGML_TYPE_COUNT` or `GGUF_TYPE_COUNT`,
which the existing checks refuse with the same errors as before.

```cpp
// src/gguf.cpp, gguf_reader::read(enum ggml_type &)   (the same for gguf_type, with GGUF_TYPE_COUNT)
dst = (tmp >= 0 && tmp < GGML_TYPE_COUNT) ? ggml_type(tmp) : GGML_TYPE_COUNT;
```

**How it was found.** Fuzzing tierlm-inspect and tierlm-logits with 400 damaged copies of small GGUF files, built with
AddressSanitizer and UndefinedBehaviorSanitizer: 16 files tripped this, at the tensor type and at the key type. None
caused a crash or a memory error with the GCC and Clang defaults (which don't rely on enum ranges), and every one was
refused as invalid; with the change, the sanitizers report nothing for any of them. The one visible difference: the
error for a bad tensor type now names the type as 43 (`GGML_TYPE_COUNT`) rather than the number in the file.

---

## Change 6: the hyper-connection stream mixer takes 2 streams too

**What.** `ggml_dsv4_hc_comb` makes DeepSeek V4's stream-mixing matrix: a softmax, then alternating row and column
normalisation (Sinkhorn), for each token. It asserted 4 streams, and its CPU and CUDA kernels had 4 built in. Now the
stream count can be 2 or 4: both kernels take it as a template parameter, chosen from the input's width ((2 + hc) hc
numbers a token: 8 or 24). The Vulkan and SYCL kernels are written for 4, so those backends now say they don't support
2 streams, and the scheduler runs that op on the CPU there.

```cpp
// src/ggml.c, ggml_dsv4_hc_comb
GGML_ASSERT(hc == 2 || hc == 4); // tierlm: 2 streams too (SenseNova-Loop's mHC)

// src/ggml-cpu/ops.cpp (the CUDA launcher in dsv4-hc.cu does the same)
if (src0->ne[0] == (2 + 2)*2) {
    ggml_compute_forward_dsv4_hc_comb_f32<2>(params, dst);
} else {
    ggml_compute_forward_dsv4_hc_comb_f32<4>(params, dst);
}
```

**Why.** SenseNova-Loop-9B keeps its residual stream as 2 copies in its looped layers (manifold-constrained
hyper-connections) and mixes them, twice a layer and twice a pass, with a 2 x 2 matrix made by 20 Sinkhorn steps. Done
with ordinary ggml operations that is about a hundred tiny steps for each matrix; done on the CPU, a trip from the GPU
and back for each of the 96 per token. The existing op does exactly SenseNova's normalisation (with its eps at 0, its
scales at 1 and SenseNova's bias as its base: its "destination" axis is the column SenseNova normalises first), so it
only needed to take 2 streams. `ggml_dsv4_hc_pre` and `ggml_dsv4_hc_post`, which read and write the streams, already
took any count on the CPU and CUDA.

## Change 7: CUDA flash attention's vector kernel reads a mask per head (0.9.7)

**What.** `ggml_flash_attn_ext` takes a mask of `[n_kv, n_batch, ne32, ne33]`, with `ne32` dividing the head count,
and the CPU kernel reads head h's mask from slice `h % ne32`. CUDA's kernels took only `ne32 == 1` and said they
didn't support the op otherwise. Now the vector kernel (one or two queries, as when writing a reply) reads the head's
own slice the CPU's way; the other kernels still decline, so a prompt batch with such a mask isn't sent there.

```cpp
// src/ggml-cuda/fattn-vec.cuh
const half * maskh = (const half *) (mask + nb33*(sequence % ne33) + nb32*(head % ne32) + nb31*ic0);

// src/ggml-cuda/fattn.cu, ggml_cuda_get_best_fattn_kernel
if (mask && mask->ne[2] != 1) {
    return can_use_vector_kernel && Q->ne[1] <= 2 && mask->ne[2] == Q->ne[2] ? BEST_FATTN_KERNEL_VEC : BEST_FATTN_KERNEL_NONE;
}
```

**Why.** Inkling 2's attention adds a learned bias by distance, per head and per query, so it can't be one mask for
all heads, and until now tierlm worked its attention out in the open: the scores, their softmax and the values (turned
back into numbers from an 8-bit cache and transposed) were each as long as the conversation, 48 times a word. Inkling 2
Mini, all in VRAM on an RTX 5090, wrote at 84 tok/s after a short question and 49 after a 2,800-token prompt. With the
bias and the mask as one mask per head, writing takes the vector kernel like any other model's attention.

## Change 8: CPU flash attention for a few queries over a long quantized cache (0.9.8)

**What.** A new CPU path for `ggml_flash_attn_ext` when there are 1 to 16 queries (writing a reply, or a speculative
check), at least 512 cached positions and a quantized cache (q8_0, q5_0, q4_0). Each thread takes a slice of one
key/value head's cache. It turns a block of 32 keys and values into f32 once, then works out every (query, head) row
that reads that key/value head from the block, keeping a running maximum and sum per row. The slices' partial results
are joined the way flash attention joins its blocks. `TIERLM_CPU_FA_GROUPED=0` turns it off.

**Why.** ggml's paths give each (query, head) row its own pass over the cache and turn every key and value back into
numbers again on each pass. With 4 queries and 6 query heads per key/value head that is 24 conversions of the same
cache. tierlm's test of keeping the whole context memory in RAM (Qwen3.8-27B Q6_K on an RTX 5090, a q8_0 cache of
44K tokens) took 843 ms a check in attention. On a 2-thread test machine, a q8_0 cache of 4,096 positions and 4
queries: 7.1 ms against 22.3 before, 35 against 72 at 16,384, and closer to an f32 reference (largest difference
3.7e-7 against 6.5e-4). For f16 and f32 caches ggml's own paths measured faster, so they keep them.

## Change 9: a new tensor's bytes are all set, the gap in it too (0.9.8)

**What.** `ggml_new_tensor_impl` filled a new tensor from a struct literal. `struct ggml_tensor` has a 4-byte gap
after `type` (the next field is a pointer), and a struct literal leaves a gap as whatever was on the stack. Now the
tensor is cleared and its fields set one by one, so every byte is the same each time the same tensor is made.

```c
// src/ggml.c, ggml_new_tensor_impl
memset(result, 0, sizeof(*result));
result->type      = type;
result->ne[0]     = 1;  /* ... ne[1..3] */
result->op        = GGML_OP_NONE;
result->view_src  = view_src;
result->view_offs = view_offs;
result->data      = obj_alloc_size > 0 ? (void *)(result + 1) : data;
```

**Why.** ggml-cuda decides whether a graph is the one it recorded by comparing each node's whole `ggml_tensor`,
gap included (`ggml_cuda_graph_update_required`). tierlm builds each kind of graph again in the same memory (Finding
1), so a graph built again should compare equal and its recording be replayed. With stray bytes in the gap it
sometimes didn't, and the engine went back to warming up and recording anew, a few milliseconds each time. How often
depended on what the stack happened to hold, which changed with the layout of tierlm's own code: a change to a part
of `src/model.cpp` that gpt-oss never runs made gpt-oss-20b 2% slower on an RTX 5090 (4% after a 2,500-token
prompt), with the same graphs, the same engine files and the same words written. `GGML_CUDA_GRAPH_DEBUG=1` with
`--detailed-log` showed it: 153 recordings thrown away over ten replies against 84 with the build before. With this
change: 84 again, and the speed of 0.9.7 (gpt-oss-20b MXFP4, 500-token replies, both programs loaded and taking
turns: a new chat's text reply at 328 tok/s on 0.9.7, 324 with the slow build, 330 with this change; the reply after
a 2,500-token prompt at 305, 294 and 306).

## Change 10: sparse CUDA attention converts only the rows it gathers from a quantized cache (0.9.8.2)

**What.** When the CUDA tensor-core attention kernel is told a query sees at most n positions
(`ggml_flash_attn_ext_set_n_kv_max`, Finding 4) and the cache is quantized (q8_0, q5_0, q4_0, q5_1, q4_1), it now
makes its lists of the positions to gather first, then turns only those rows of K and V into f16, into the same
place in its working memory they had before. Row 0 is always converted too: the gather reads it for its padded
slots and masks it out, and a row never written could hold NaNs, which the mask doesn't remove (`0 × NaN`). Without
a gather, or with an f16 cache, nothing changes.

```c
// src/ggml-cuda/fattn-common.cuh, launch_fattn: the index lists first ...
if (use_sparse) { /* ... */ ggml_cuda_flash_attn_ext_compact_mask(mask, KV_max.ptr, /* counts */, ...); }
// ... then only the listed rows (and row 0) of a quantized K and V, for every head
to_fp16_rows(K_data, K_f16, K->ne[0], K->ne[1], K->ne[2], K->ne[3], nb11/ts, nb12/ts, nb13/ts, KV_max.ptr, n_rows, stream);
```

`ggml_get_to_fp16_rows_cuda(type)` (`src/ggml-cuda/convert.cu`) is the new conversion: ggml's own block
dequantizers, called for the listed rows only.

**Why.** Finding 4 found the whole-cache conversion; it costs more the longer the conversation, while the gathered
attention itself doesn't. Qwen4-35B-A3B UD-Q4_K_M on an RTX 5080 16 GB (Ryzen 7 9800X3D, 32 GB DDR5-6000), 256K
context, q8_0 cache, experts in RAM with the VRAM experts following the conversation, a 512-token essay after a
prompt of each length:

| Prompt | Before | With this change | f16 cache (nothing to convert) |
|---|---|---|---|
| 2,115 tokens | 57.2 tok/s | 57.4 | 54.1 |
| 35,386 | 56.8 | 59.2 | |
| 71,822 | 50.5 | 54.3 | |
| 144,751 | 43.6 | **48.7** | 49.7 |

Asked to quote four lines from across the 144,751-token prompt, word for word, the model quotes all four. The first
build of this change, without row 0, wrote "!!!!" after the first.

---

## Change 11: a sigmoid and the scale after it run as one CUDA kernel (0.9.9)

**What.** `UNARY(SIGMOID)` followed by a `SCALE` of its result (same shape, f32, contiguous) runs as one kernel,
`sigmoid_scale_f32` in `src/ggml-cuda/unary.cu`, with the same arithmetic. `TIERLM_CUDA_SIGMOID_SCALE=0` runs them
as two.

**Why.** Qwen4's stream mixers end in exactly this pair, 80 times a token on Qwen4-35B-A3B; SenseNova Loop's 96.

---

## Change 12: `TIERLM_CUDA_FUSE_STATS`, what a CUDA graph launched (0.9.9)

**What.** With `TIERLM_CUDA_FUSE_STATS=1`, the first time a graph of a given node count and batch runs, ggml prints
how many kernels it launched, which runs of steps were fused (and how often), which steps ran alone, and whether
it ran as a recorded CUDA graph; every 1,000 graphs it prints how many were replayed. Off, it costs nothing.

**Why.** It is the quickest way to see what a model's step still pays for. One lesson from it: a prompt graph and
a one-token graph often have the same node count, and the fusions that matter for writing a reply (a matrix
product with its bias, gate and up with their GLU) only happen at one token. The first version keyed on node count
alone, so it printed the prompt's graph and hid them; it now keys on the batch as well.

---

## Change 13: the router as one CUDA kernel for more models (0.9.9)

**What.** Two things kept ggml's fused router kernel (`topk-moe`: softmax or sigmoid, bias, top-k, the picks'
weights, their normalization and scale) from running:

- **Expert counts.** The kernel was built for powers of 2 up to 512, 288 and 576. It now takes the row's count at
  run time and runs in the smallest built size that holds it (320, 384 and 448 added), the unused slots left
  empty. Nemotron 3.5 Bolt's layers have 240, 304, 368, 432 and 496 experts. `TIERLM_CUDA_ROUTER_WIDE=0`: the
  old counts only.
- **gpt-oss.** Its router ranks the raw scores and takes the softmax of the picks only. The graph reads the scores
  for the picks through a reshape made before the ranking, and the fusion's memory check, which lets the kernel's
  outputs share memory with the scores (it reads all of a row before it writes), didn't let them share it with a
  view of the scores. Now it does. `TIERLM_CUDA_ROUTER_VIEWS=0`: as before.

```c
// src/ggml-cuda/topk-moe.cu
template <int n_experts_max, bool has_bias>
__global__ void topk_moe_cuda(const int n_experts, const float * logits, ...)   // rows of n_experts, n_experts <= n_experts_max
```

**Why.** One token on an RTX 5090, all on the card:

| Model | Kernels a token, before → after | tok/s, off → on |
|---|---|---|
| gpt-oss-20b MXFP4 | 482 → 434 | 325 → 338 |
| Nemotron 3.5 Bolt 74B-A9B (24 GB) | 1,546 → 1,266 | 138.7 → 148.8 |

gpt-oss writes the same reply either way. Nemotron's diverges after about 200 words, at a near tie (a
2-bit model; the order of float sums differs), and both replies are sound.

---

## Change 14: Qwen4's stream-mixer gates as one CUDA kernel (0.9.10)

**What.** In `src/ggml-cuda/ggml-cuda.cu` (`ggml_cuda_try_fuse`) and `src/ggml-cuda/mmvq.cu`: for one token, the run
MUL_MAT, SCALE, VIEW, SIGMOID, SCALE, VIEW, SILU (z = (W x) s; silu of z's first rows; m sigmoid of the rest) is one
`mul_mat_vec_q` launch. Its last step writes each row through the silu or the scaled sigmoid into the two results
(new `gate_lo`, `gate_hi`, `gate_split`, `out_scale`, `hi_mul` in the fusion arguments); the product itself isn't
written. tierlm lays the nodes out in that order (`hc_read` in `src/model.cpp`). `TIERLM_CUDA_MIX_GATES=0` runs them
as separate kernels.

**Why.** Qwen4-35B-A3B UD-Q4_K_XL on an RTX 5090, all on the card: 1,637 → 1,402 kernels a token; 800-token code
replies, two runs each, off → on: 201 and 207 → 214 tok/s, and with 2 guesses a check 219 and 224 → 233 and 237 (with
the change in `TIERLM_DRAFT_EARLY_STOP`). The replies are the same, word for word, either way.

---

## Change 15: `TIERLM_CUDA_OP_TIMES` and `TIERLM_CUDA_SKIP_OPS`, for finding where a token's time goes (0.9.10)

**What.** Two developer switches in `src/ggml-cuda/ggml-cuda.cu`, both off by default and costing nothing then:

- `TIERLM_CUDA_OP_TIMES=1` runs graphs without CUDA graphs, puts a pair of CUDA events around each launched step,
  and every 128 graphs of a batch size prints the total time per kind of step. For steps of up to 4 tokens a small
  kernel (`tierlm_hold_until`) holds the card while each run of 64 steps is queued, so the events time the kernels
  and not the CPU queuing them; it lets go after 5 ms at most, so a step that waits on the CPU can't hang the card.
  `TIERLM_CUDA_OP_HOLD=0`: no hold.
- `TIERLM_CUDA_SKIP_OPS=a,b` leaves out every step whose name starts with one of these (`!mm`: all but the matrix
  products, attention and the router; `mm`: the products). For timing only: the replies are wrong and it may crash.

**Why.** To see what a token pays for, step by step. One lesson: on Windows (WDDM) the event times still run high,
and Nsight Systems' kernel summary gave the real split (for Qwen4-35B-A3B on an RTX 5090: `mul_mat_vec_q` 54% of
the card's busy time, `quantize_q8_1` about 18%), which is what the next changes work from.

---

## Change 16: fewer Vulkan dispatches a token for hyper-connection models (0.9.12)

**What.** In `src/ggml-vulkan/ggml-vulkan.cpp`, more pairs of steps run as one dispatch: two scales in a row, a
hyper-connection gate whose sigmoid comes first, an RMS norm followed by a scale, and chains of adds kept together.
`graph_optimize` also pulls a fusable pair's one-input consumer in right after it, so the pair stays fusable.

**Why.** Qwen4-35B-A3B's stream mixers are many small steps, and on Vulkan each dispatch costs time of its own. With
tierlm's matching changes (the mixers' 1/HC folded into their norm weights at load, the shared expert's gate and up
as one product), a Qwen4-shaped test model went from 1,922 to 1,581 GPU dispatches a token, with identical logits.
Other models and CUDA are unchanged.

---

## Change 17: the CUDA op-times hold kernel builds with HIP (0.9.12)

**What.** `TIERLM_CUDA_OP_TIMES`'s hold kernel (Change 15) uses NVIDIA's timer and `__nanosleep`, which HIP and MUSA
don't have, so there the hold stays off and the kernel compiles to nothing; `vendors/hip.h` maps `cudaEventCreate`
and `cudaEventElapsedTime` to HIP's.

**Why.** tierlm's ROCm build compiles ggml's CUDA engine with HIP for AMD cards, and without this it didn't build.
NVIDIA is unchanged.

---

## Using these changes in your own project

```
git clone https://github.com/ggml-org/ggml && cd ggml
git checkout da8e2a54
git cherry-pick cd93ab15          # ggml's own FP8 E4M3 type (newer than the base)
git apply path/to/tierlm/docs/ggml-tierlm.patch
```

The patch is small and touches code that changes rarely, so it usually applies to newer ggml versions as well. If
you only want the CUDA graphs speed-up, you need no patch at all: build with `-DGGML_CUDA_GRAPHS=ON` and keep your
graphs stable as described in Finding 1.
