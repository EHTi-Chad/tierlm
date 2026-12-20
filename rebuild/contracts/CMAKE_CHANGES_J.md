# CMake changes from wave 3 line j (loader and placement)

## Made (the build needs them: moved files, and the P-line producer's include)

| File | Change | Why |
|---|---|---|
| CMakeLists.txt | `tierlm_core`: `+ src/core/placement.cpp` | S3: the placement decisions moved out of src/model/load.cpp |
| CMakeLists.txt | `tierlm_core`: `src/mapped_file.cpp` → `src/platform/mapped_file_posix.cpp src/platform/mapped_file_win.cpp` | S9: the file moved and split into its Linux and Windows halves (each compiles to nothing on the other OS) |
| CMakeLists.txt | `target_include_directories(tierlm_core PRIVATE engine/include engine)` | check P lines: src/model/load.cpp writes them with `tlm/tensor.h` (which includes `quant.h`), as CHECK_LINES.md asks |
| engine/CMakeLists.txt | `tlm_engine`: `core/os_map.cpp` → `../src/platform/file_map_posix.cpp ../src/platform/file_map_win.cpp`; `PUBLIC ../src` include | S9: os_map.* moved to src/platform/file_map.*; engine/core/gguf.h includes `platform/file_map.h` |
| engine/core/CMakeLists.txt | `tlm_gguf`: same two files instead of os_map.cpp; `PUBLIC ${TLM_ROOT}/src ${TLM_ROOT}/engine` | S9, and R7 (gguf_types.cpp reads `quant.h`) |

## Suggested (not made)

- Tests, ggml-free, seconds each:
  ```cmake
  add_executable(placement_replay rebuild/loader/tests/placement_replay.cpp src/core/placement.cpp)
  target_include_directories(placement_replay PRIVATE src)
  add_executable(gguf_types_test rebuild/loader/tests/gguf_types_test.cpp engine/core/gguf_types.cpp)
  target_include_directories(gguf_types_test PRIVATE engine)
  ```
  `placement_replay <file>` takes files written with `TIERLM_PLACEMENT_RECORD=<file>`.
- The other src/model/*.cpp files still carry the `<windows.h>` preamble copied by S0; none of them uses it (load.cpp,
  the only user, no longer has one). Their owners can delete the 9 lines.
- Fences (line i): OS calls are now only in src/platform/ for the files line j owns (mapped_file, os_map, load.cpp).
  Still outside: src/backends.cpp, src/gpumem.cpp, src/ssd_keep.cpp (S9's other files, not in line j's brief).
