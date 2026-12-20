#!/usr/bin/env python3
"""S0: cut src/model.cpp into src/model/*.cpp along function edges. Lines move whole; nothing inside a function changes.
usage: split_s0.py <repo>"""
import sys, os
repo = sys.argv[1]
src = open(os.path.join(repo, "src/model.cpp")).read().split("\n")
if src[-1] == "": src = src[:-1]
assert len(src) == 8975, len(src)
L = lambda a, b: src[a - 1:b]                       # 1-based inclusive
pre = L(1, 34)                                      # the includes, as model.cpp has them
assert pre[9] == '#include "model.h"' and src[41] == "namespace tierlm {" and src[8974] == "}"
# file -> ranges (1-based, inclusive). load.cpp keeps model.cpp's own `namespace tierlm {` (line 42).
plan = {
    "load.cpp":   [(35, 35), (41, 3825)],
    "state.cpp":  [(3826, 4403)],
    "attn.cpp":   [(4404, 4923)],
    "ffn.cpp":    [(4924, 5490)],
    "build.cpp":  [(5491, 6337)],
    "dsv4.cpp":   [(6343, 6377), (6692, 7002)],
    "ink.cpp":    [(6378, 6691)],
    "mtp.cpp":    [(6338, 6342), (7003, 7242)],
    "stream.cpp": [(7243, 7535)],
    "kv.cpp":     [(7556, 7977)],
    "step.cpp":   [(7536, 7555), (7978, 8720)],
    "live.cpp":   [(8721, 8974)],
}
used = sorted(l for rs in plan.values() for a, b in rs for l in range(a, b + 1))
assert sorted(used + list(range(36, 41))) == list(range(35, 8975)), "every line 35-8974 exactly once (36-40: internal.h)"

# ---- internal.h: what more than one file uses. Moved: cuda_like (35-39, a static inline function, stays static
# inline), kGraphSize (51, constexpr). Declared: file-static functions now used from two files lose `static` (one
# definition, where it was) and are declared here; hc_read's default arguments move to its declaration.
edits = {   # line -> (old, new): the only edits inside lines, each checked
    51:   ("static constexpr int kGraphSize = 16384;", ""),
    4929: ("static void distinct_ids(", "void distinct_ids("),
    4968: ("static void skip_zero_ids(", "void skip_zero_ids("),
    5524: ("static ggml_tensor* hc_inject(", "ggml_tensor* hc_inject("),
    5533: ("static ggml_tensor* whole(", "ggml_tensor* whole("),
    5544: ("static ggml_tensor* hc_norm(", "ggml_tensor* hc_norm("),
    5574: ("static ggml_tensor* hc_read(", "ggml_tensor* hc_read("),
    5575: ("int64_t n_tok, bool strided_ok, ggml_cgraph* gf = nullptr,", "int64_t n_tok, bool strided_ok, ggml_cgraph* gf,"),
    5576: ("                            bool pre = false) {", "                            bool pre) {"),
}
for ln, (old, new) in edits.items():
    assert old in src[ln - 1], (ln, src[ln - 1])
    src[ln - 1] = src[ln - 1].replace(old, new)
internal = [
    "// src/model/internal.h: helpers shared by more than one of src/model/*.cpp (S0, rebuild/contracts/SPLIT_PLAN.md).",
    "// Only those files include it.",
    "#pragma once",
    '#include "model.h"',
    '#include "ggml.h"',
    "#include <cstdint>",
    "#include <cstring>",
    "",
] + L(36, 40) + [
    "",
    "namespace tierlm {",
    "",
    "static constexpr int kGraphSize = 16384;",
    "",
    "// expert ids as ggml custom ops (ffn.cpp; also used by load.cpp)",
    "void distinct_ids(ggml_tensor* dst, const ggml_tensor* a, int ith, int nth, void* userdata);",
    "void skip_zero_ids(ggml_tensor* dst, const ggml_tensor* a, int ith, int nth, void* userdata);",
    "// stream mixers and helpers (build.cpp; also used by load.cpp and mtp.cpp)",
    "ggml_tensor* hc_inject(ggml_context* c, ggml_tensor* X, ggml_tensor* y, ggml_tensor* inj, int HC, int E, int64_t n_tok);",
    "ggml_tensor* whole(ggml_context* c, ggml_tensor* t);",
    "ggml_tensor* hc_norm(ggml_context* c, ggml_cgraph* gf, ggml_tensor* t, ggml_tensor* w, int E, int HC, int64_t T, float eps);",
    "ggml_tensor* hc_read(ggml_context* c, ggml_tensor* xn, ggml_tensor* down, ggml_tensor* up, ggml_tensor* injw,",
    "                     ggml_tensor** inj, ggml_tensor* di, int HC, int E, int64_t n_tok, bool strided_ok, ggml_cgraph* gf = nullptr,",
    "                     bool pre = false);",
    "",
    "} // namespace tierlm",
    "",
]
os.makedirs(os.path.join(repo, "src/model"), exist_ok=True)
for name, rs in plan.items():
    body = []
    for a, b in rs: body += L(a, b)
    out = [f"// src/model/{name}: part of tierlm::Model, cut from src/model.cpp (S0, rebuild/contracts/SPLIT_PLAN.md)."] + pre
    out += ['#include "model/internal.h"']
    if name != "load.cpp": out += ["", "namespace tierlm {", ""]
    out += body
    while out and out[-1] == "": out.pop()
    out += ["", "} // namespace tierlm", ""]
    open(os.path.join(repo, "src/model", name), "w").write("\n".join(out))
open(os.path.join(repo, "src/model", "internal.h"), "w").write("\n".join(internal))
os.remove(os.path.join(repo, "src/model.cpp"))
print("ok", len(plan), "files")
