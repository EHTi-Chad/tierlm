# Patches for tierlm's ggml fork

tierlm builds ggml from a pinned commit of its fork (third_party/ggml, a submodule: github.com/EHTi-Chad/ggml,
branch `tierlm`, pinned at 16cc67d8 when these were written). Agents can't push to the fork, so fixes to ggml are
kept here as `git format-patch` files until Chad applies them.

| Patch | What | Tested |
|---|---|---|
| 0001-gdn-supports-op.patch | CUDA: `supports_op` says no to GATED_DELTA_NET for head sizes without a kernel (anything but 16/32/64/128) and when q/k rows aren't the value head's width, so the op runs on the CPU instead of aborting in gated_delta_net.cu (`GGML_ABORT` in `launch_gated_delta_net`'s `switch (S_v)`). GPU bug 1 in rebuild/referee/families/GPU_TRIAGE.md. | Applies cleanly to 16cc67d8. A CPU build with it passes tiny_nemochonk, tiny_flashnext and tiny_flashnext_mtp (the patch only touches ggml-cuda, so this checks it builds into the tree, not its effect). Not compiled with nvcc here (no CUDA toolkit). |

## Getting a patch into the fork

```
cd third_party/ggml                       (or a separate clone of the fork)
git checkout tierlm
git am ../../docs/ggml-patches/0001-gdn-supports-op.patch
# build the CUDA tree, run: python rebuild/referee/families/families.py run --bin <build> --only tiny_flashnext tiny_flashnext_mtp tiny_nemochonk
git push origin tierlm
cd ../.. && git add third_party/ggml && git commit -m "ggml: gated_delta_net supports_op fix"   (moves the pin)
```

Until then, a local build can use it without moving the pin: `git -C third_party/ggml apply ../../docs/ggml-patches/0001-gdn-supports-op.patch`
before configuring (and `git -C third_party/ggml checkout .` to undo).

What to expect after it: models whose DeltaNet head size isn't 16/32/64/128 run that op on the CPU (correct, slower);
every released model uses 128, so nothing changes for them. The tiny tests were widened to head size 16 at the same
time (tests/tiny_flashnext.py, tiny_nemochonk.py), so the CUDA kernel itself is what they test on a GPU now.
Whether upstream llama.cpp has the same hole was not checked here (no network lookups for this).
