# CMake change for the integrator (line f, S7)

One line in CMakeLists.txt: add `src/sampler.cpp` to `tierlm_core` (next to src/speculate.cpp), so tierlm-server
and, later, src/speculate.cpp can call it.

```cmake
add_library(tierlm_core STATIC src/model_map.cpp src/planner.cpp src/tokenizer.cpp src/model.cpp src/mapped_file.cpp
  src/gguf_split.cpp src/speculate.cpp src/sampler.cpp src/backends.cpp ...)   # the rest unchanged
```

Without it tierlm-server fails to link (undefined `tierlm::sample` / `tierlm::distribution`).

src/sampler.cpp needs only the C++17 standard library (no ggml, no OS calls), so it also satisfies the fences and
can move into the new engine's core unchanged.

Tested on Linux (GCC 13, Release, CPU only) with exactly this edit in a scratch copy of the tree.

The equivalence test is built by rebuild/sampler-tests/build.sh with g++ directly; it needs no CMake target. If the
referee wants it in CMake:

```cmake
add_executable(tierlm-sampler-equiv rebuild/sampler-tests/sampler_equiv.cpp rebuild/sampler-tests/old_server_sampler.cpp
  rebuild/sampler-tests/old_speculate_accept.cpp src/sampler.cpp)
target_include_directories(tierlm-sampler-equiv PRIVATE src)
```
