# Lent experts given back when another program needs card memory (`TIERLM_LEND_GIVE=1`, off), Dec 31, 2026, 5080 PC

Claude's work, not confirmed by Chad. RTX 5080 (16 GB), Ryzen 7 9800X3D, 31 GB RAM, Windows 11. Qwen4 UD-Q4_K_M, 128K, f16, lookup 4, greedy, VRAM experts following, NVIDIA's own choices, 8 threads. One start a run.

## What it does (`lend_give_back` in `src/model_lend.cpp`)
Before a reply step, ten times a second at most, it asks the card how much memory is free (0.002 ms). Under the amount kept for others by more than 64 MB: the least busy lent experts are given back until that much is free again.
When 192 MB more than that has stayed free for 3 seconds, experts are lent again. Log: `VRAM lent: another program needs card memory ...`, the first three times (`TIERLM_LEND_LOG=1`: always).

## Another program takes 704 MB for about 8 s, 6 s into a 3,000-token reply (`give.sh`, `eater.py`)
| Kept for others | Give-back | That reply, tok/s | ms a check | The next reply, nothing beside it, tok/s |
|---|---|---|---|---|
| 512 MB (now) | off | 132.4, 139.1 | 31.6, 35.7 | 284.5, 300.8 |
| 512 MB | **on** | **222.2, 218.3** | 15.8, 24.1 | 299.9, 298.7 |
| 300 MB (`TIERLM_APPS_MB=300`) | off | 126.8 | 29.5 | 303.5 |
| 300 MB | **on** | **233.6** | 20.9 | 312.9 |

- 475 to 520 of about 2,500 lent experts went back, in 2 or 3 goes of 20 to 40 ms (one took 204 ms, while the other program was still taking memory). They were lent again 3 to 4 s after it was gone.
- Without it the reply is about 40% slower. Likely Windows moves part of tierlm's memory off the card; not proven.
- It never gave anything back in the replies with nothing beside them (three starts).
- 300 instead of 512 with nothing beside it: 303.5 and 312.9 against 284.5 to 300.8, one start each: direction only.

## With a RAM pool (9.4 GB; the case that once lost an expert, `5080-2026-12-27-lost-expert`)
Two interruptions in one 9,000-token reply, 704 MB and then 2,048 MB: six give-backs, lent again both times, no expert without a place, no error.

## Is the text right?
The C++ replies (three with the switch, two with the pool) have one compiler error each: the file ends inside its include guard, because the reply was cut at the test's length. The one checked with the switch off has the same. The Python replies parse, or are cut off.
Greedy texts can't be compared word for word here: when an expert moves changes the rounding.

## Didn't test what it was for
- `small8`, held to 7,600 MB with q8_0: nothing was given back. The card had room, so Windows reported no shortage. **An 8 GB card can't be imitated here.**
- `pool` (first try): the other program came while experts were still being lent.

## The laptop's test zip (`0.9.17-room-test1`, code of `1fdeac5`, 206,503,619 bytes, SHA-256 `1bab3be4...f13cd`)
Compiled for sm_75, 86, 89 and 120. Here: it unpacks, both choices set the right switches and folders, the page opens, nothing private in it (`raw/room-zip-check.sh`). Its own program on the 5080, 300 MB and give-back,
704 MB taken during the reply: 210.3 tok/s, 517 experts given back and lent again; the next reply 300.7.

## Before 300 MB becomes the default
A load notes how much memory to keep for the next one (`+app` in the note's name, `src/model/load.cpp`), without the amount kept for others: old notes would keep 512. The name must change with the default. The test zip gives each choice a folder of its own.
Published: `v0.9.17-room-test1`, pre-release, Dec 31.

## Not tested
A real 8 GB card; the 5090; a real program (a game, a browser) instead of the test's; other models; AMD (not compiled for it, and whether lending runs there is not known); several chats; Linux.
