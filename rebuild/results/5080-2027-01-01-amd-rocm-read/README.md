# Why a Radeon was slow, read in AMD's own driver code, and the cures (Jan 1, 2027, 5080 PC)

Claude's work, not confirmed by Chad. **Nothing here has run on an AMD card**: there is none to run it on (the tester has left, the `test5` logs do not exist).
What is said about the Radeon is read from ROCm's source (`C:\dev\rocm-read`, `ROCm/rocm-systems` at `7caeb95`, folder `projects/clr`; that tree is newer than
the installed SDK 10.0.0, so a line may differ) and from Keyhole's notes. What is measured is measured on the RTX 5080 making AMD's choices (`TIERLM_Q4X_TEST_AMD=1`).

## What the source says (file and line in ROCm's tree)

| | Where | What it means for us |
|---|---|---|
| **The card's free memory is the card less what THIS program holds.** The driver asks Windows for the program's usage, never for its budget | `rocclr/device/pal/paldevice.cpp` 2038-2118 | tierlm could not see other programs' memory or Windows' limit, and filled the card to 512 MB short of all of it |
| **Memory past the card is given without a word**: the card's own memory, then ordinary RAM | `palresource.cpp` 475-481, `hip_memory.cpp` 420-427 | a load past the edge does not fail, it runs over the bus |
| A recorded list is not replayed from ready-made commands on Windows: every launch of it is built anew each time, handed to a worker thread, written into a command list with a barrier before each kernel, and sent every 256 commands | `hip_graph.cpp` 1874-1903, `hip_graph_internal.cpp` 3676-3909, `palvirtual.hpp` 278-287, `hip_context.cpp` 34 | thought to make launches dear; measured below: it doesn't (0.9 us each) |
| Asking a stream whether it is done puts a marker in the queue that the worker **waits at** until the card has finished | `hip_stream.cpp` 683-727, `command.cpp` 305-336, `palvirtual.cpp` 2989-3011 | our "kick" after a check held back the guess launched right after it |
| A copy between the card and page-locked memory of 1 KB and up goes to a second engine: everything queued is sent and **waited for**, and the next kernels wait for the copy | `palresource.cpp` 1603-1617, `palsettings.cpp` 115 | two stops for each such copy inside a check |
| A copy to the card from ordinary memory is not queued: the call waits for the card | `hip_memory.cpp` 774-777 | the draft vocabulary's new words stopped the host between a check and the next guess |
| Windows has a second way to the card (ROCr, Linux's), off by default, which plays a recorded list from ready-made packets | `rocclr/device/device.cpp` 940-985 | `GPU_ENABLE_PAL=0`; whether it starts on an RX 9070 XT nobody knows |

**The memory is the likely main cause.** `test5` held 15.4 of 15.9 GB; Keyhole's notes put Windows' budget on its 16 GB Radeon at 15.38 to 15.55 GB and it stays 0.5 to 0.6 GB under it.
Our own note from the 5090 (`src/model/load.cpp`, `room_others`): a card past its edge reads prompts at 60 to 220 tok/s instead of 2,000. The Radeon read 512 tokens at 138 to 177 tok/s.

## The cures (all with a switch)

| What | Switch | Default |
|---|---|---|
| The card's free memory is never read above Windows' budget for this program less what it holds | `TIERLM_FREE_WINDOWS=0` or `1` | **on for AMD**, off for NVIDIA (its driver counts every program) |
| Left free for other programs on AMD: 640 MB to 1.1 GB by the card's size (1.1 GB from 16 GB up), and lent experts keep the same distance | `TIERLM_APPS_MB`, `TIERLM_LEND_MARGIN_MB` | AMD only; NVIDIA as before (512 to 640 MB) |
| The kick is a recorded event, which hands over what is queued and waits for nothing | `TIERLM_AMD_KICK=0`: the question, as before | on (AMD build only) |
| Copies under 1 MB ride in the kernels' own list (the driver's `GPU_CP_DMA_COPY_SIZE`, set before its first call) | `TIERLM_AMD_COPY_KB=n`; `0`: the driver's own | on (AMD build on Windows only) |
| Small copies from ordinary memory go through 4 MB of page-locked memory and are queued | `TIERLM_AMD_STAGE=0` | on (AMD build only) |

The start file of test 6 (`scripts/start-amd-test.bat`): 1 the cures with 444 launches a check, 2 the same on ROCr, 3 the cures with 713 launches, 4 as 3 with every stage timed, 5 all of it off, as test 5 was.

## Measured on the RTX 5080 (Qwen4 UD-Q4_K_M, 256K, q8_0, 6 threads, DFlash, lookup 4, greedy, 400 tokens, experts moving; `raw/`)

The memory cure by its switches, before it became AMD's default (two starts each, in turns; `raw/room.txt`):
| | Code, ms a check | Essay, ms a check |
|---|---|---|
| 512 MB left free, the driver's figure | 24.39, 23.27 | 17.50, 17.20 |
| 1.1 GB left free under Windows' budget | 24.48, 24.42 | 16.15, 17.56 |

The start file's choices after the changes (one start each; `raw/choices.txt`):
| | Launches a check | Code, ms a check (tokens a check) | Essay |
|---|---|---|---|
| Choice 3's steps (`HC_ST`) | 713 | 23.16 (3.60) | 15.54 (1.80) |
| Choice 1's steps | 444 | 24.12 (4.04) | 16.47 (1.88) |
| Choice 1's steps with the memory switches | 444 | 23.90 (4.00) | 15.14 (1.69) |

- **Leaving 1.1 GB costs nothing measurable here**, and fewer launches gain nothing here: both are for the Radeon.
- Windows' budget read right on this card: 15,209 MB of 16,275 with other programs holding 1,066 MB.
- The 444-launch steps ran with experts moving and 8-bit context memory for the first time; the code reply's start and the essay's end were read and read as text.
- Compiled: `check-cards.bat amd` (11 targets and the app for gfx1201) and `nvidia` (sm_75, 86, 89, 120), both ok.

## Measured on a real AMD device: the 5080 PC's built-in Radeon (later the same evening)

Chad's idea to use it. Ryzen 7 9800X3D's graphics (gfx1036, 2 compute units, its memory is the PC's RAM), driver 32.0.11034.2, switched on in Windows; ROCm 10.0.0 found it as it was.
It says what AMD's driver costs and whether our AMD code is right. **It says nothing about an RX 9070's speed.** `rebuild/referee/amd-probe` (`probe.cu`, `mem.cu`); `raw/igpu-*`.

| What (713 empty launches a list, best of 30) | AMD's usual path | with `GPU_CP_DMA_COPY_SIZE=1024` | ROCr (`GPU_ENABLE_PAL=0`) |
|---|---|---|---|
| A recorded list and a wait | 0.64 ms: **0.9 us a launch** | 0.65 | 0.80 (the call itself returns in 0.003 ms) |
| The same launches one by one | 0.66 ms | | 1.23 |
| The list with 8 copies of 4 KB to page-locked memory | **1.54 ms** | **0.66** | see `raw/` |
| List, kick, a list of 89, a wait: no kick / `hipStreamQuery` / a recorded event | 0.72 / 0.79 / 0.73 | | |
| A 1 KB copy from ordinary memory after a list: the call | **0.34 ms** (it waits); through page-locked memory 0.001 | | |
| One launch and a wait; with a word to the processor and back | 30 us; 30 us | | |

- **The count of launches is not the Radeon's trouble**: under a microsecond each, as on NVIDIA. What the source reading suggested here was wrong; test 6's 444-launch steps are now choice 3, not 1.
- Copies cost about 0.11 ms each in a list and the driver's switch takes that away; the copy from ordinary memory waits as read; the old kick costs 0.07 ms. Together about 1 ms of a check: real, small.
- **The driver's free memory does not see other programs**: while one program held 2,048 MB, a second read 12,154 MB free of 12,437, as with nothing held. **Windows' figure counts ROCm's memory**
  (2,276 MB held after taking 2,048; budget 15,618 MB), so `TIERLM_FREE_WINDOWS` reads the right number on AMD. Memory given back with `hipFree` stays with the program by Windows' count (the runtime keeps it).
- ROCr starts on this device and reports 16,386 MB where the usual path reports 12,437.

So of the four guesses the memory past the card's edge is the one left standing for the RX 9070 XT's 69 ms; a kernel made slow by AMD's compiler for gfx1201 can't be ruled out here (this device is gfx1036, without matrix units).

**Our AMD build on it** (`build-amd-igpu`, commit `aa0ddad`, the cures on; one chat each, greedy, 8,192 tokens of context, f16: this device can't hold 128K):

| Family | File | Reads right | tok/s here |
|---|---|---|---|
| Llama | Llama 3.2 1B, 3B Q8_0 | yes (1B: the same text with `TIERLM_AMD_KICK=0`, `AMD_STAGE=0`, `AMD_COPY_KB=0`) | 7.7, 3.4 |
| Qwen2 | Qwen2.5 3B Q8_0 | yes | 3.3 |
| Qwen3 | Qwen3 4B Q8_0 | yes | not kept |
| Gemma 3 | 1B, 4B Q8_0 | yes | 8.4, 2.8 |
| OLMoE | 1B-7B Q4_K_M, every expert on the card | yes | 8.9 |
| OLMoE | the same held to 2,500 MB: 43 of 1,024 experts on the card, the processor did 89% of the expert work | yes | |
| Llama 3B, OLMoE in RAM | a 2,600-token prompt, summarised | yes (read at 56 and 19 tok/s) | 2.6, 4.3 |
| **Qwen4-35B-A3B** | UD-Q4_K_M, DFlash, lookup 4: 2,324 of 10,240 experts on the card, the rest from RAM and 9 to 26 a word from the drive | **yes**: the sum and the start of the todo app | 3.2, 4.1 |

The first runs of any family on AMD hardware by us. One short chat each is not the family's test (`MODELS.md` stays as it is), and gfx1036 runs the plain products, not the matrix units an RX 7000 or 9000 uses.
The engine's own probe there (`TIERLM_Q4X_PROBE=1`): 0.9 us a launch in a recorded list, 37 us for a launch waited for, the same with a word to the processor.

## The RTX 5080 with the built-in Radeon switched on (`raw/5080-radeon-on.txt`)
The same run as "the start file's choices" above (Qwen4 UD-Q4_K_M, 256K, q8_0, 6 threads, 400 tokens, experts moving), two starts each, in turns:
| | Code, ms a check | Essay, ms a check |
|---|---|---|
| AMD's choices, `HC_ST`, Radeon off (one start, earlier) | 23.16 | 15.54 |
| AMD's choices, `HC_ST`, Radeon on | 24.13, 24.32 | 16.73, 16.07 |
| NVIDIA's own choices, Radeon on | 21.68, 21.53 | 13.78, 14.11 |

Within what one start moves from another (23.27 to 24.39 for the same settings earlier that evening): having the Radeon on costs the 5080 nothing seen here. Windows' budget for the program on the 5080 read 15,209 MB as before.

A run of every model on this PC on the Radeon at 128K was started and stopped at Chad's word (the work moves to the 5090 PC): only Llama 3.2 1B's load at 131,072 tokens, f16, was seen (4.29 GB of context memory when full, it loaded).

## Not tested
An AMD graphics card of its own (RX 5000 to 9000): the cures ran only on the built-in Radeon, which has no edge to its memory, so the memory cure itself has not been seen to cure anything. Whether `GPU_ENABLE_PAL=0` starts on an RX 9070. 8 and 12 GB Radeons' margins. More than one connection.
