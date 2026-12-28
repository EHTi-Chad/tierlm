# rebuild/contracts (compartment 1: core and contracts)

| File | What |
|---|---|
| MAP.md | every function/class of the engine sources with line ranges, layer and compartment; mixed code and how it splits |
| GGML_DEPENDENCIES.md | everything taken from ggml (and the fork), what replaces it, which compartment |
| INTERFACES.md | the contracts: rules, sequence, what is left out; headers in engine/include/tlm/ |
| SPLIT_PLAN.md | ordered steps (Track S: split today's code; Track N: new engine), file ownership, checks, parallelism |
| FAMILY_BLOCKS.md | the blocks each architecture needs, read from model.cpp; the minimal block set |
| PLAN_NOTES.md | where the code says the plan is wrong or harder than it looks |
| engine/include/tlm/*.h | the headers (moved out of here in wave 3, review R4; C++17, no GPU headers, no ggml); engine/quant.h supplies the type numbers. CHECK_LINES.md beside them: the P/G/L line formats |
| engine/include/tests/contract_smoke.cpp | host-only test of the headers working together |
| tools/cxx_index.py | the line-range indexer MAP.md was made with |
| engine/include/check.sh | compile-checks every header alone (g++/clang++, -Werror) and runs the smoke test (check.sh here forwards to it) |

Run `engine/include/check.sh` (set `CXX=clang++` for clang).
