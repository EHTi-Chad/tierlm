# Why a Radeon was slow, read in AMD's own driver code, and the cures (Jan 1, 2027, 5080 PC)

Claude's work, not confirmed by Chad. **Nothing here has run on an AMD card**: there is none to run it on (the tester has left, the `test5` logs do not exist).
What is said about the Radeon is read from ROCm's source (`C:\dev\rocm-read`, `ROCm/rocm-systems` at `7caeb95`, folder `projects/clr`; that tree is newer than
the installed SDK 10.0.0, so a line may differ) and from Keyhole's notes. What is measured is measured on the RTX 5080 making AMD's choices (`TIERLM_Q4X_TEST_AMD=1`).

## What the source says (file and line in ROCm's tree)

| | Where | What it means for us |
|---|---|---|
| **The card's free memory is the card less what THIS program holds.** The driver asks Windows for the program's usage, never for its budget | `rocclr/device/pal/paldevice.cpp` 2038-2118 | tierlm could not see other programs' memory or Windows' limit, and filled the card to 512 MB short of all of it |
| **Memory past the card is given without a word**: the card's own memory, then ordinary RAM | `palresource.cpp` 475-481, `hip_memory.cpp` 420-427 | a load past the edge does not fail, it runs over the bus |
| A recorded list is not replayed from ready-made commands on Windows: every launch of it is built anew each time, handed to a worker thread, written into a command list with a barrier before each kernel, and sent every 256 commands | `hip_graph.cpp` 1874-1903, `hip_graph_internal.cpp` 3676-3909, `palvirtual.hpp` 278-287, `hip_context.cpp` 34 | the count of launches in a check matters on a Radeon as it does not on NVIDIA (0.7 us each there) |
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

## Not tested
Any AMD card: every line of the cures' AMD-only code (the kick, the page-locked ring, the driver's copy switch) has only been compiled. Whether `GPU_ENABLE_PAL=0` starts. Whether Windows counts
ROCm's memory in the program's budget figure as it does CUDA's (if it reads nothing, the free figure is the driver's, as before). 8 and 12 GB Radeons' margins. More than one connection.

## A real AMD device on this PC
The 5080 PC's processor (Ryzen 7 9800X3D) has built-in Radeon graphics, which ROCm's Windows code lists (gfx1036, `paldevice.cpp` 80). It is switched off in Windows and its driver is from 2024.
Switched on, with a current driver, it may run ROCm: far too small for speed, but the driver path is the same, so what a launch, a copy and a kick cost could be measured here. Chad's decision.
