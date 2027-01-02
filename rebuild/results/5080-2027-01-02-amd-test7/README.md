# AMD test 7: built, tried on the built-in Radeon, zipped (Jan 2, 2027, 5080 PC)

Claude's work, not confirmed by Chad. Commit `2b31c96`. **Nothing here ran on an RX 9070: the zip's gfx1201 code is compiled only.** Not published.

## What was done
1. `C:\dev\referee\amd-igpu-build.bat`: the AMD app for gfx1036 compiled, no errors.
2. Qwen4-35B-A3B UD-Q4_K_M (32.7 GB) on the built-in Radeon through `rebuild/referee/ab.py`, 128K, f16, DFlash 2, greedy, 150-token replies, three new chats each:
   `sum` (42 tokens), `long` (2,963), `longer` (12,507). Once with the switches of the start file's choice 1, once with choice 2's (`raw/out.txt`, logs and replies beside it).
3. `scripts\check-cards.bat amd`: the engine for all 11 AMD targets and the app for gfx1201 compile (`raw/check-cards-amd.txt`).
4. `scripts\package-preview-amd.bat 0.9.17-amd-test7`: `dist\tierlm-0.9.17-amd-test7-windows-rx9070.zip`, 273 MB, sha256 in `raw/zip-sha256.txt`.

## Measured (built-in Radeon, model in VRAM, RAM and on the SSD; one start each)
| | Choice 1 (`TC=0`, `ROUTER2=1`) | Choice 2 |
|---|---|---|
| Replies, tok/s (sum, long, longer) | 3.4, 3.0, 3.1 | 2.6, 3.9, 3.0 |
| ms a check | 596, 585, 711 | 575, 633, 562 |
| Prompts read, tok/s (2,963 and 12,507 tokens) | 15 and 14 | 14 and 13 |
| Experts outside VRAM held in RAM | 17.4 GB | less: the load took 11.1 GB of RAM in all |

- **All six replies read right**: 42, two sentences about the sea, and true summaries of the README and of `docs/ARCHITECTURE.md`.
- **The log line is there in both**: `card: AMD's driver keeps at most 64 MB of the memory given back`.
- The two choices can't be compared for speed from this: one start each, and the second start got a different split (less RAM free after the first).

## What this does not show
- **The cure itself.** Both starts read long prompts 16 tokens at a time, the first prompt too ("its working memory needs 944 MB, the card has 0"; choice 2: "a prompt isn't read at once"). That is the built-in
  Radeon, whose memory is the PC's RAM, as the 5090 PC found (`5090-2027-01-02-amd-speed-hunt`, "What could not be shown here"). Whether later prompts stay fast on an RX 9070 only that card can say.
- **Which router and which Q8_0 kernel ran.** Nothing in the log says it; only the log's file name (`amd-test-1.txt`, `-2.txt`) tells the choice.
- The start file's menu was not clicked through: its switches were given to the program by `ab.py`. The zip's copy of it is the same file as `scripts/start-amd-test.bat`.
- Choices 3, 4 and 5, pictures, sampling, 256K q8_0.

## The zip, looked through
Three programs, `tierlm-cpu.dll`, AMD's runtime for gfx1201 only, Microsoft's runtime, the page, licenses, `START-AMD-TEST.bat`, `README-FIRST.txt` (says 0.9.17-amd-test7), `BUILD.txt`, an empty `models` folder.
No settings, chats, logs or models; no user folder name in any file. "ggml" appears only in the GGUF key names the reader looks up (`tokenizer.ggml.*`), 14 times, as in test 6.
Its own `tierlm-server.exe` starts here and says `tierlm 0.9.17-amd-test7` (`raw/zip-start.txt`).
