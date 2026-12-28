# Starting a model: Basalt against tierlm (Dec 27, 2026, read from code; nothing timed)

Basalt `4e57c77` (source in `C:\dev\referee\basalt-src\src` on the 5080 PC), tierlm `5631098`. By a helper of Claude's; not checked line by line. Case: Qwen4 NVFP4, 5090, 64 GB RAM.
**Not like for like:** Basalt's 17.0 s reads its own converted pack, and leaves out process start and planning. Ours on the 5090: 44 to 46 s when it loads once (`5090-2026-12-27-small-card`).

| # | Basalt | Ours | Expected (estimate) | To write |
|---|---|---|---|---|
| 1 | The n-gram table (20.5 GB) stays on the SSD, rows read by a worker with a row cache (`load/vision.cpp:64`, `kernels/ngram.cpp:396`) | Read into pinned RAM before ready (`placement.cpp:492-503`, `load.cpp:2270`) | 20 s less on the 5090 | Ready first; the table copied to RAM in the background, read from the SSD until then |
| 2 | 8 threads, 16 MB pieces, unbuffered, async copies, card first (`loader.cpp:618-905`) | One thread, one tensor at a time through Windows' cache (`load.cpp:2554-2672`, `tmem.cpp:77`) | 10 s less on the 5090; 0 to 10 on the 5080 PC | A load plan on `DirectFile` (exists, the loader doesn't use it) |
| 3 | Pinned RAM in 2 GB pieces (`vmm.cpp:86`) | One `cudaMallocHost` for all, before any read (`backend_gpu.cu:179`) | not known | 1 to 2 GB pieces on a helper thread while the card's part is read |
| 4 | Dense weights stored converted | BF16 to Q8_0 at every load (`load.cpp:941-950`) | 1 to 4 s | Convert inside #2's workers |
| 5 | Graphs recorded and prompts warmed before ready (`serve/serve.cpp:84-262`) | On first use (`q4x_engine.cu:1429`) | a faster first reply | Warm in the background after ready |
| 6 | Tokenizer built when first needed | Tokenizer first; the header opened 4 times or more | under 1 s | Its own thread; one parsed header |

**Time first:** `TIERLM_LOAD_TRACE=1`, cold and warm, on both PCs; `DirectFile` at 1, 4, 8 and 32 reads in flight against `ifstream`; pinning 14 and 21 GB in one piece and in 2 GB pieces; #1 without new code: `TIERLM_TEST_PC_RAM_MB=64000,20000`.
**Risk of #1:** about 800,000 small reads for a 50K prompt while the table is on the SSD: check prompts of 8K and 50K, and reply speed during the copy. Keep Windows' file cache working for second starts (a cached 9B loads in 5 s).
**If it all holds:** the 5090 about 15 s, the 5080 PC 47 to 50 (its drive is the floor).
