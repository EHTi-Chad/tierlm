# rebuild/loader: merging w3-j into rebuild (wave 6, line loader)

w3-j (3b926fb: S2 load_once in sections, S3 placement as a pure function, S9 src/platform/, R7 gguf_types) merged
into rebuild at 59d8171 on branch w6-loader. See README.md for what w3-j itself did.

## What the merge changed

- **No textual conflicts.** rebuild never touched src/model/load.cpp, load.inc, src/mapped_file.*, engine/core/os_map.*
  or gguf_types.*; line h's hooks live in src/model/engine.inc, step.cpp, mtp.cpp, model.h and src/model_engine.cpp,
  which w3-j didn't touch. They come through unchanged (byte for byte: `git diff rebuild -- <those files>` is empty).
- **CMakeLists.txt** auto-merged: w3-j's `tierlm_core` source list (src/core/placement.cpp, src/platform/mapped_file_*.cpp
  in place of src/mapped_file.cpp) and its `engine/include engine` include sit beside rebuild's TIERLM_Q4X_ENGINE
  block (CUDA, with the cudart fix `CUDA_RUNTIME_LIBRARY Shared/Static`, and the HIP side) and TIERLM_NEW_ENGINE,
  all kept as they were. engine/CMakeLists.txt and engine/core/CMakeLists.txt as w3-j left them.
- **Semantic fix found by grep, not by git:** engine/families/qwen4exp/Makefile (rebuild, line h) still listed
  `core/os_map.cpp`. Now `../src/platform/file_map_posix.cpp`, plus `-I src` for the core objects (engine/core/gguf.h
  includes `platform/file_map.h`). Nothing else in the tree names os_map or src/mapped_file.cpp (docs and old reviews
  aside).
- **Windows halves (src/platform/*_win.cpp), small fixes after review** (Windows only; the Linux build is unaffected):
  - file_map_win.cpp: `MultiByteToWideChar(..., MB_ERR_INVALID_CHARS, ...)`. Without the flag the "path is not valid
    UTF-8" branch could never fire: bad bytes became U+FFFD and the open failed later as "file not found".
  - file_map_win.cpp: the OS's reason comes from `FormatMessageW` converted to UTF-8 (FormatMessageA gave
    ANSI-code-page bytes, which come out garbled inside UTF-8 messages on non-English Windows).
  - mapped_file_win.cpp: `widen` uses MB_ERR_INVALID_CHARS too (invalid → empty → the open fails with the path in
    the message); the "cannot open" error now carries the Windows error number; `GetFileSizeEx` is checked (before:
    ignored, size 0); `GetLogicalDriveStringsW` result above the buffer size is treated as no drives (the buffer
    is left unfilled in that case; can't happen with 26 letters, but the old loop would then read garbage).
  - both: `static_assert(sizeof(void*) == 8)` (whole-file views of models above 4 GB need 64-bit).
- load.cpp: the `TIERLM_PLACEMENT_RECORD` file writes the measured link speed with 17 digits (it was 6, so a replay
  planned with a rounded speed). Record files only; nothing tierlm prints changes.

## Proof (Linux, CPU, this box)

- Default CPU build (Release, GGML_NATIVE, the /tmp/ggml-ro copy) of tierlm-logits, merged tree vs a fresh build of
  rebuild 59d8171 (`git archive` into a scratch folder, same ggml copy): the twelve tiny tests (run_tiny.sh's set),
  every tierlm-logits call compared (stdout, exit code, TIERLM_* environment; stderr apart from temp paths):
  **2,267 calls, 0 differences.** Eleven tests ran to the end in both (all rc=0); tiny_inkling2 was killed by the
  3,600 s timeout in both runs (load ~16 on this 2-core box from other agents), so only the calls both runs reached
  were compared. Not run: tiny_dflash, tiny_encoders, tiny_vision, tiny_flashnext_vision (need other programs built),
  tiny_deepseek4_hf (fails in transformers, known).
- Check P (`TIERLM_SHOW_HOMES=1`), six numpy tiny tests, w3-j's own build (/tmp/w3j-build) vs the merged build, both
  run with rebuild's tests: 938 calls, 108,638 `home ` lines, all identical. (Stdout differs in 160 of those calls
  between w3-j's old binary and the merged one, ~1e-5 relative; the merged build's stdout equals rebuild's in all
  938, so that comes from rebuild's side of the merge or w3-j's ggml copy, not from this merge.)
- Placement on every model in /tmp/w3j/models (22 files) x three CPU settings (plain, SSD tier, SSD tier with low
  RAM): home lines identical w3-j vs merged, stdout and stderr (P lines aside) identical rebuild vs merged.
- placement_replay: w3-j's RPC matrix records (/tmp/w3j/M-head/record.txt, 462 records) and the merged build's own
  new records (66): 0 differ. gguf_types_test: 29 types, 0 problems.
- engine/core/tests/run_tests.sh (plain + ASan/UBSan, gguf-py and ggml comparisons, corruption sweep): ALL PASSED.
- engine ctest (TIERLM_NEW_ENGINE=ON): 10 of 11 pass. tlm_cpu_parity fails 45 checks (NaN on Q4_K/Q5_K gemv and
  expert rows at every level, scalar included), **the same 45 on a build of plain rebuild 59d8171**: not from this
  merge (nothing in engine/cpu or engine/quant.h changed); for engine/cpu's owner.
- engine/families/qwen4exp `make test` (the Makefile fixed above): builds and passes (logits 0 of 31 / 0 of 66 over).

## Windows: what was checked here, what still needs the first MSVC build

Checked here:
- mingw-w64 13 (x86_64-w64-mingw32-g++, real windows.h/psapi.h from mingw-w64): file_map_win.cpp and
  mapped_file_win.cpp compile cleanly with -Wall -Wextra (only -Wconversion's u64→double notes in log lines); every
  function mapped_file.h and file_map.h declare is defined (nm); the posix halves compile to nothing on Windows.
- mingw -fsyntax-only on everything the split touched, as a Windows target: src/model/load.cpp, src/core/placement.cpp,
  engine/core/gguf*.cpp, src/model/step.cpp, src/model_engine.cpp, both loader tests: clean. clang -std=c++17
  -pedantic: no extensions MSVC would reject (no designated initializers, VLAs, structured-binding captures).
- A Windows test program for the platform halves (UTF-8 names with é, CJK and an emoji surrogate pair, invalid
  UTF-8, empty file, missing file's message, MappedFile, prefetch, drives, RAM/commit queries) builds with mingw.
  It could not be run: Wine 9.0 crashes at start-up in this sandbox (even for hello world). Source:
  rebuild/loader/tests/win_platform_test.cpp (writes a few small files under %TEMP%\w6-é模型); run it once on the PC
  (any compiler; build line at its top).

Still needs the first MSVC build (and a run) on the PC:
1. MSVC itself: the halves were never seen by cl.exe. Expect it to pass (same headers' API, nothing compiler-
   specific), but warnings C4244/C4267 are possible in the log lines.
2. **Non-ASCII model paths from the command line.** The loader treats every path as UTF-8 (u8path, CP_UTF8 widen,
   and ggml's own ggml_fopen too), but tierlm's programs use plain `main(argc, argv)` with no manifest, so on Windows
   argv arrives in the ANSI code page: `tierlm-run C:\Modèles\x.gguf` passes CP-1252 bytes that aren't UTF-8 (now a
   clear "not valid UTF-8" in FileMap; before, "can't open"). Paths from the server's web page (JSON, UTF-8) are fine.
   Fix (not done here, it touches every program): an application manifest with `<activeCodePage>UTF-8</activeCodePage>`
   (Windows 10 1903+; makes argv, fopen and narrow std::filesystem UTF-8), or `wmain`/`GetCommandLineW` converting
   to UTF-8. Test with a model under a folder named e.g. `C:\模型\é`.
3. **Long paths (> 260 characters).** CreateFileW, ggml_fopen and MSVC's std::filesystem all fail past MAX_PATH unless
   the program's manifest says `<longPathAware>true</longPathAware>` (and the LongPathsEnabled policy is on). The SSD
   tier's files are named after the model and longer than its path, so they cross the limit first. Same manifest as
   item 2; prefixing `\\?\` only in src/platform would not help ggml's or std::filesystem's opens.
4. FileMap opens with FILE_SHARE_READ only (as before): a model still being written by another program (a download)
   is refused with a sharing violation, where ggml's own reader (_wfopen) would open it. Probably right; decide.
5. MappedFile::open on an object that's already open leaks the old view (both halves; callers always use a fresh
   object today).
6. Error text goes to stderr as UTF-8; the Windows console shows it garbled unless the console code page is UTF-8
   (cosmetic; the same manifest or SetConsoleOutputCP(CP_UTF8) fixes it).
7. Recorded placement inputs are text files written in text mode: a record made on Windows has CRLF line ends.
   Replaying it on Windows is fine; replaying it on Linux works for the inputs (>> skips \r) but should be checked.
8. src/backends.cpp, src/gpumem.cpp, src/ssd_keep.cpp still carry OS code outside src/platform/ (not line j's; see
   rebuild/contracts/CMAKE_CHANGES_J.md).

## For the integrator: rebuild moved on while this ran

w6-loader is rebuild 59d8171 + w3-j. rebuild has since gained 10 commits (to dbea19f). `git merge-tree` of w6-loader
with dbea19f is clean, but two things need doing in that merge:
- **engine/families/qwen35/Makefile** (new in rebuild, w6-qwen35) lists `$(CORE)/os_map.cpp` like qwen4exp's did:
  same fix, `CORE_SRC` takes `$(ENG)/../src/platform/file_map_posix.cpp` instead, and the core objects' compile line
  gets `-I$(ENG)/../src`. Without it its `make test` fails (no os_map.cpp; gguf.h needs platform/file_map.h).
- CMakeLists.txt: rebuild's 2cd824f (CMAKE_CUDA_RUNTIME_LIBRARY set before enable_language, for every target) merges
  in cleanly beside w3-j's lines; keep rebuild's version of that block.
