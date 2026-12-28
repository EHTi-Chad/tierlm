# RTX 5080 PC, Dec 25: our own processor engine, one file (`tierlm-cpu.dll`), instead of ggml's nine

Ryzen 7 9800X3D (8 threads used), RTX 5080, 31 GB RAM. Claude's measurements, one start each, not confirmed by Chad.

**What changed:** `src/cpu_engine.cpp` (every operation tierlm asks of the processor) with the kernels in `engine/cpu` (`fkern.inc`, `skern.inc`, `kern.inc`), in one library. It picks its code when it starts:
plain x86-64, AVX2, AVX-VNNI, AVX-512, AVX-512 VNNI (`TLM_CPU_LEVEL=0` to `4` forces one). ggml's CPU engines are no longer built or zipped (`-DTIERLM_GGML_CPU=ON` builds them to compare with;
`TIERLM_OWN_CPU=0` then uses them). ggml still describes the graphs and hands the work out; `ggml.dll`, `ggml-base.dll` and `ggml-cuda.dll` are still there.

## Operation by operation (`tierlm-cpu-check`, 298 of them, 8 threads; `level0.txt` to `level4.txt`)
Products and attention are judged by each engine's error against the exact answer. All levels ran on this one processor, each against ggml's engine of the same kind.

| Level | Against ggml's | Wrong | Slower than ggml | Middle one, times as fast |
|---|---|---|---|---|
| 4, AVX-512 VNNI | icelake | 0 | 23 | 1.80 |
| 3, AVX-512 | skylakex | 0 | 28 | 1.79 |
| 2, AVX-VNNI | alderlake | 0 | 40 | 1.45 |
| 1, AVX2 | haswell | 0 | 61 | 1.29 |
| 0, plain | x64 | 0 | 50 | 1.60 |

Error of K-type and IQ products: ours 5.3e-3, ggml's about 6.8e-3. **Slower at level 4:** swiglu 0.68, copies of short rows 0.44 to 0.82, attention without a mask 0.69 (pictures use it), hyper-connection mixing 0.67 to 0.75,
IQ and Q2_K products with 1 or 32 inputs 0.68 to 0.88. Small ones move from run to run.

## Whole models
| What | Ours | ggml's |
|---|---|---|
| Qwen3.8-9B Q8_0, processor only, 817-token prompt read | 3.05 s | 18.6 s |
| Qwen4 UD-Q4_K_M, processor only, the same prompt | 2.76 s | 10.6 s |
| the same, 32-token reply | 1.95 s | 2.06 s |
| Its chances after that prompt against the graphics card's (KL), Qwen3.8-9B | 0.00066 | 0.00089 |
| Qwen4 UD-Q4_K_M on ggml's graphs (the unmoved models' way), experts in RAM, 128K, f16, 14.5 GB limit, no guessing: sum / summary / essay | 86.4 / 90.3 / 127.3 tok/s | 91.4 / 91.6 / 124.7 |
| the same, 2,676-token prompt read | 358 tok/s | 375 |

So: much faster where the processor does all the work, **level where the card does most of it.** Texts part ways after some words (they round differently); the sum's text was the same, the others read right.

- **Moved engine**, Qwen4 UD-Q4_K_M, DFlash 4, 128K, f16, greedy, 400 tokens, experts held: code 167.8, essay 105.5 tok/s; the program of Dec 24, 10 PM: 156.4 and 114.6. A check: 21.10 and 12.81 ms against 21.68 and 14.25.
  Another text, and not the same number of experts in VRAM (3,373 and 3,246), so this shows no loss, not a gain.
- **From a folder without any `ggml-cpu` file:** pictures right with Qwen3.5-9B on the card and on the processor alone (all eight colours); the context changed in the middle of a chat, right; nomic-embed runs.
  Its embedding is 0.9998 the same as ggml's (cosine).
- Picture words on the processor: the first run of ours was slower with an F32 file (5.7 s against 3.9), but it read the file cold: not timed again. Q8_0 file: 2.6 against 3.2 s.

## Found on the way
The server stopped with experts split between VRAM and RAM: tierlm's ggml takes a negative expert number as "worked out elsewhere, write zeros", ours refused it, and no check had tried one. Fixed; two cases added.

## A user's PC, preview 7 (before this change), sent by Chad
RTX 4060 Ti 8 GB, Ryzen 7 5800XT, 32 GB RAM, Qwen4 UD-Q4_K_M, 128K, **q4_0**, DFlash 4 (up to 7) and lookup 4: **58.4 tok/s**, 2.8 words a check, 512-token prompt at 98.7 tok/s (the page's benchmark).
VRAM 4.6, RAM 0.3, SSD 11.5 GB. First RTX 40 card known to run the new engine. Why so little was in RAM: not known, its log would say.
