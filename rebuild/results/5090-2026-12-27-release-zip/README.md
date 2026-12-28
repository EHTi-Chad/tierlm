# The 0.9.13 zip, built and tried on the 5090 PC, Dec 27, 2026

Claude's measurements, not confirmed by Chad. RTX 5090, Ryzen 9 9950X3D, 64 GB RAM. Built with `rebuild/referee/release-zip.bat 0.9.13` (`scripts\package-windows.bat`: sm_75, 86, 89, 120) from the
engine code of `cba72f63` and the start files of `1a7f340b`. 274,069,981 bytes, sha256 13ae1fcc3d8137e675f2a7f474d0aaf50c8f8502c522e4a2aea862ed3533b66e. The start-up check (no AVX while loading) passed.

`rebuild/referee/every-model.py` with the program from the unpacked zip (its page from the repo): 128K, f16, thinking off, sampling on for the replies (temperature 1, top-k 20, top-p .95, min-p .05), 800 tokens
each, guessing with what the model brings. **One start each: samples, not results.** All: 4 of 4 known answers, the hidden code found in both long texts.

| Model | Where | Code, tok/s | Essay | Code after the long texts | Prompt: tokens, tok/s | The longer one |
|---|---|---|---|---|---|---|
| inkling2 (UD-Q8_K_XL, earlier layout) | all on the GPU | 111.4 | 111.2 | 111.3 | 10440: 3610 | 36732: 2426 |
| sn-q8 (SenseNova-Loop Q8_0), 3 guesses | all on the GPU | 161.7 | 97.9 | 146.4 | 9866: 5371 | 35615: 4919 |
| nvfp4 (Qwen4), 4 guesses | all on the GPU | 388.9 | 275.0 | 478.3 | 9877: 6384 | 35626: 6216 |
| q38-q8 (Qwen3.8-27B UD-Q8_K_L), 3 guesses | 1.4 GB in RAM | 137.9 | 92.1 | 144.4 | 9866: 2398 | 35615: 2263 |
| nemochonk (UD-Q8_K_XL), 2 guesses, experts following | 28.6 GB in RAM | 95.9 | 102.2 | 118.6 | 9513: 2253 | 33628: 2182 |
| q8-xl (Qwen4 UD-Q8_K_XL), 4 guesses, experts following | 33.0 GB in RAM | 215.0 | 182.5 | 256.2 | 9877: 4596 | 35626: 4595 |

- The first model ran while the zip was being made again. The last had `TLM_CPU_LEVEL=avx2` set; its log doesn't show the level used, and says the processor worker answered 0 windows, so this is no test of AVX2.
- Only the starts and ends of the replies were read. NemoChonk's three replies were still thinking at 800 tokens.
- **The start files**, from the unpacked final zip, without the lines that open the browser and the logs folder: `start-tierlm.bat` on 8040, with `8050` given, with 8051 written in the file, with the detailed log; `start-tierlm-console.bat`
  with gpt-oss-20b MXFP4 (32K, port 8052): 17 x 23 = 391; unedited, it says what to edit.
- The first zip's start files didn't find `tierlm-server.exe` in a console with `NoDefaultCurrentDirectoryInExePath=1` (set by Claude Code): they give the full path now.
- NVIDIA's CUDA license text isn't in the zip: this CUDA 12.9 install has no `EULA.txt`, and the script skips it silently.
