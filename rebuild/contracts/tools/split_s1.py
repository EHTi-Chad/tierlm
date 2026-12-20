#!/usr/bin/env python3
"""S1: cut src/model.h. Hparams -> src/model/hparams.h; LoadOptions, EvalStats, Placement -> src/model_api.h (model.h
includes both, so tools don't change); Model's private section -> src/model/*.inc included inside the class, as
contiguous slices in the original order (member order, so layout, initialisation and destruction order, is unchanged).
Lines move whole. usage: split_s1.py <repo>"""
import sys, os
repo = sys.argv[1]
src = open(os.path.join(repo, "src/model.h")).read().split("\n")
if src[-1] == "": src = src[:-1]
assert len(src) == 1202, len(src)
L = lambda a, b: src[a - 1:b]
assert src[50] == "struct Hparams {" and src[239] == "using OlmoeHparams = Hparams;"
assert src[242] == "struct LoadOptions {" and src[317] == "};" and src[322].startswith("// Where the time goes")
assert src[363] == "};" and src[367] == "class Model {" and src[581] == "private:" and src[1198] == "};"
assert src[746] == "public:" and src[750] == "private:" and src[964] == "public:" and src[974] == "private:"

incs = [  # (file, first, last, what) - contiguous, in order, covering 583-1198 except the lines kept in model.h
    ("build.inc",    583,  666, "a built graph (Graph), the block builders' and step's declarations (owners 9 and 1)"),
    ("experts.inc",  667,  746, "live hot experts, lending, growing context memory (KvGrow), stream parking, extra picks (owner 7; KvGrow 2)"),
    ("room.inc",     752,  776, "the VRAM room watch, and adapt_hot's staging buffers (owner 2; staging 7)"),
    ("layer.inc",    777,  896, "struct Layer: every family's tensors of one layer (owner 9; *_xh/_xc/map_hot/mb fields 7)"),
    ("load.inc",     897,  962, "devices, scheduler, contexts, buffers, context memory, rings, global tensors (owner 2)"),
    ("qsa.inc",      976,  989, "QSA host state (owner 4)"),
    ("homes.inc",    990, 1018, "layers, the MTP block, where each layer's context memory lives (owner 2)"),
    ("step.inc",    1019, 1048, "profiling, kv_span, the reused graph and kept plans (owner 1)"),
    ("drafting.inc",1049, 1102, "the DFlash drafter; step output, check widths, drafting modes (owner 6; read_out/plans 1)"),
    ("engine.inc",  1103, 1139, "the MoE mailbox and the token engine's handles (owners 7 and 4)"),
    ("state.inc",   1140, 1198, "step_done, conversation cells, images, streamed prompt batches (owner 1; stream 7)"),
]
kept = {747, 748, 749, 750, 751} | set(range(963, 976))
cover = sorted([l for _, a, b, _ in incs for l in range(a, b + 1)] + list(kept))
assert cover == list(range(583, 1199)), "583-1198 exactly once"

def write(rel, lines):
    open(os.path.join(repo, rel), "w").write("\n".join(lines) + "\n")

write("src/model/hparams.h", [
    "// src/model/hparams.h: Hparams, every family's switches (S1, rebuild/contracts/SPLIT_PLAN.md). Included by model.h.",
    "#pragma once", "#include <algorithm>", "#include <cstdint>", "#include <string>", "#include <vector>", "",
    "namespace tierlm {", ""] + L(51, 240) + ["", "} // namespace tierlm"])
write("src/model_api.h", [
    "// src/model_api.h: the load options and reports the tools use (S1, rebuild/contracts/SPLIT_PLAN.md). Included by model.h.",
    "#pragma once", "#include <cstdint>", "#include <functional>", "#include <string>", "#include <vector>", "",
    "namespace tierlm {", ""] + L(242, 318) + [""] + L(323, 364) + ["", "} // namespace tierlm"])
for f, a, b, what in incs:
    write("src/model/" + f, [f"    // src/model/{f} (inside class Model, S1): {what}"] + L(a, b))

out = L(1, 49) + ["", "} // namespace tierlm", "", '#include "model/hparams.h"', '#include "model_api.h"', "", "namespace tierlm {"]
out += L(319, 321) + L(365, 582)
cur = 583
for f, a, b, _ in incs:
    while cur < a: out.append(src[cur - 1]); cur += 1        # lines kept in model.h (access labels, public QSA bits)
    out.append(f'#include "model/{f}"'); cur = b + 1
out += L(1199, 1202)
write("src/model.h", out)
print("ok")
