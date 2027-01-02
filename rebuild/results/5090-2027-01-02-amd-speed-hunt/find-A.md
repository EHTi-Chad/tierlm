# Finder A: one round of a Qwen4 reply on the AMD build (Jan 2, 2027)

Read and reasoned only; nothing built or run. No log of a round exists from a Radeon RX card, so every "5080" number below is an RTX 5080 making AMD's choices
(`TIERLM_Q4X_TEST_AMD=1`, Qwen4 UD-Q4_K_M, results/5080-2027-01-01-amd-pass/raw = "P", results/5080-2026-12-31-amd-experts/raw/prof.txt = "E"). Ours: `q4x_engine.cu` = "Q". AMD's source: projects/clr = "CLR" (newer than
the installed SDK 10.0.0). Keyhole's numbers are its own notes (RX 7900 GRE, 576 GB/s), not checked by us.

## The round, test 6 choice 1, in order
| Step | Where | 5080 measured, ms (P p256-lines, a steady 64 checks, 4.6 wide) |
|---|---|---|
| check: one recorded list of 713, then `hipStreamSynchronize` | Q 1813, 1841 | 13.14 (card waits for the processor inside it: 1.1 to 1.7) |
| host: report, commit on the side stream, taps and context (14 launches, a kick), guess launched ahead | Q 1857, 2566-2596, 2682 | card idle 0.34 (host 0.16 to 0.23 of it) |
| guess: a list (89 launches with context rows, 75 without), a kick, a wait | Q 2720, 2780 | 1.50 |
| host: choose guesses, n-gram rows from the SSD, inputs, launch | model_engine.cpp 2178-2197, Q 1724-1813 | card idle 0.82 (1.04 to 1.36 in other steady windows) |
| **together** | | **15.8** |
Everything is one after the other. Only the processor's experts, the drafter's context rows and the commit overlap anything. Keyhole sends run, catch-up and next guesses as ONE submission whose
waits are events inside it (reels.rs 9-26, 201-287), its list recorded on a thread during the pass before; our list is written by ROCm's worker thread while the card already runs (measured 0.9 us a launch), so recording is not where we lose.

## Does 300 tok/s add up on paper? Not with this section's savings alone
| ms | 5080, ours | RX 9070 XT if our kernels ran as on the 5080 | if they follow memory speed (640 for 960 GB/s: x1.5) | Keyhole, 7900 GRE, pass of 4 |
|---|---|---|---|---|
| layers up to the picks | 6.5 | 6.5 | 9.8 | 7.19 |
| VRAM and shared experts, sums | 4.1 to 4.7 | 4.4 | 6.6 | 4.08 |
| head, sampler, copies | 0.8 | 0.8 | 1.2 | 0.92 |
| guess | 1.5 | 1.5 | 2.2 | 1.42 |
| waiting for the processor | 1.1 to 1.7 | 1.4 | 1.4 | 0.47 |
| card idle, host's turn | 1.15 | 1.15 | 1.15 | one submission: about 0.05 |
| rests between submissions (A4, a guess) | not seen | 0.4 | 0.4 | 0 |
| **a round** | **15.8** | **about 16.2** | **about 22.8** | **14.9**; RX 9070 XT: 11.8 at 32K, about 10 at 128K |
| tok/s at 3.4 / 4.3 tokens a check | 215 / 272 | 210 / 265 | 149 / 189 | 372.7 measured (4.38) |
Worked out, not measured; the two middle columns are brackets, not forecasts. 300 tok/s needs 11.3 ms at 3.4 tokens, 14.3 at 4.3.
- With A1 to A5 (about 1.1 to 2 ms less; they overlap, so not their plain sum) the better column gives 14.2 to 15.1 ms: 225 to 239 tok/s at 3.4, 285 to 303 at 4.3. The worse one 21 to 22: about 160 and 200.
- To reach 11.3 ms with idle at 0.3 and waiting at 0.5, all kernels and the guess together have 10.5 ms. Ours have 13.2 on a 5080. **So 20% (better column) to 47% (worse) must come out of the kernels (finder B).** Keyhole shows the card can do it.
- Tokens a check matter as much: 2.4 and 3.3 in the two RX 9070 XT lines against 3.4 and 4.38.
- Not known: what the tester's 27 ms at 128K was made of. The 5080 says at most about 1.2 ms of it was the host's turns. Kernel time on gfx1201 is the big unknown.

## Findings, most time first

**A1. The card stands still while the processor reads the n-gram rows from the SSD; the cure exists and is compiled out for AMD.**
- Where: `ple_late = false` under `TLM_HIP` (Q 751-756), the kernel's launch `#if !TLM_HIP` (Q 1242-1244); so the rows are read before the check (model_engine.cpp 2180-2191), and not even the anchor's rows are read during
  the guess (2906-2907 asks `takes_late_ple`). Keyhole starts those reads while it waits for a draft step (results/writing.md 324, 629; rows.rs `RowReads::extend`).
- Who: all AMD, test 6 and defaults, Qwen4 files whose n-gram table lies on the SSD (the RX 9070 XT's did: 10.7 GB on SSD). Replies.
- Now: 0.73 to 1.17 ms a check (measured, 5080, E "[host gaps] window: n-gram rows"). Saved: **0.6 to 0.9 ms a round**. Basis: on the 5080 the idle before a check went 0.68 to 0.07 with it, +3% tok/s together with the early guess (results/5080-2026-12-24-gaps).
- How: two steps. (a) read the anchor's rows during the guess on AMD too (processor only, no kernel; about 1/W of the rows, so little). (b) build `k_ple_late` for HIP with the mailbox's memory and clock.
- Risk: text none (same rows). A hang if ported as it is: its limit is 20,000,000,000 `clock64` ticks (q4x_kernels.cuh 77); on a 100 MHz counter that is 200 s, and Windows resets the card first. Use the mailbox's `mbx_clock` and timeout, and coherent memory (Q `r_alloc_mapped`).
- Against it: 5080-2026-12-31-amd-experts says "no gain from it shows" (NVIDIA's choices waited 2.9 ms inside the check, in a start-up window). If the drive is slow the wait only moves to layer 1.
- Prove: built-in Radeon shows it works and the text is the same; the time shows on any card with `TIERLM_Q4X_GAPS=1` ("guess to check").

**A2. The next guess can already be queued behind the check (`TIERLM_Q4X_DFL_BESIDE=1`), but on AMD's path our own commit would block it.**
- Where: Q 1820-1829, 2644-2671. Off everywhere, not in test 6. The commit goes first: `hipEventRecord(ev_fork, stream)`, then the side stream waits for it (Q 1687-1696). On Windows such a wait is done by the processor: the side queue's worker calls
  `awaitCompletion` (CLR commandqueue.cpp 308-318), which puts a marker into the MAIN queue (command.cpp 323-333) at which the main worker stands until that event has finished (palvirtual.cpp 2989-3011). Anything queued after it (the guess) is not written for the card until the check is over.
  The same fault as the old `hipStreamQuery` kick, by another door.
- Who: all AMD with `COMMIT_ASYNC=1` (test 6 choices 1 to 4). Replies with DFlash.
- Saved: up to **0.25 to 0.35 ms a round** (the 5080's idle between check and guess, 0.34 to 0.38, measured). Without BESIDE the commit's two cross-queue waits still cost about 0.03 to 0.1 ms (guess: one or two of the probe's 32 us round trips).
- How: on AMD put the commit on the main stream right behind the guess, no side stream, no events between queues; then turn BESIDE on. The guess must then be waited for by an event, not by the whole stream, or the host waits for the commit too.
- Risk: the guess reads none of the state the commit writes (Q 489-492 says so); order on one stream is simpler than today's. BESIDE gave the same greedy text on NVIDIA (5080-2026-12-29-replies-engine).
- Against it: **on a 5090 BESIDE added nothing** (5090-2026-12-29-replies, line 38) and on the 5080 no clear difference. Alone it may only move the idle.
- Prove: built-in Radeon: `probe.cu` with list, event, side-stream wait, second list; time when the second list's first kernel writes a host word. Then `[q4x gaps]` with the switch.

**A3. Each wait for the card goes through a Windows wake-up and a second thread; the probe measured only the short case.**
- Where: the worker spins on the fence for 200 us, then sleeps in `WaitForFences` (palvirtual.hpp 77, 147-162); our thread sleeps on a condition variable behind it (command.cpp 280-291). Our check lasts 10 ms and more, so it always takes the sleeping way; the probe's "one launch and a wait: 32 us" never does.
- Keyhole has its guess 13 us after the scores (writing.md, "A pass in one submission") by watching an event.
- Who: all AMD on Windows, every model and family, replies; twice a round with DFlash. Saved: not measured. **Guess: 0.05 to 0.15 ms a wait, 0.1 to 0.3 a round.**
- How: the list's last kernel writes the report and then a counter into coherent host memory (as the mailbox does), the host looks at the counter. The stream itself is waited for only where memory is reused.
- Risk: the results' order in memory (fence before the counter, as `k_mbx_post`); a failed step must still be found (a time limit, then the normal wait).
- Prove on the built-in Radeon: a 10 ms kernel that writes a host word at its end; host time from the word to `hipStreamSynchronize` returning, 200 rounds.

**A4. ROCm cuts a round into about 9 submissions, Keyhole sends 1.**
- Where: a list is sent once its count passes 256 (palvirtual.hpp 73, 754-765), and **the barrier before each kernel counts too** (`addBarrier` calls `submit<true>`, 516-517), so it is cut every 129 kernels, not 256: 713 launches = 6 submissions; then the commit's fork event, the context
  (its kick), the guess (its kick). The first 129 kernels (about 0.1 ms) are also written before the card gets anything.
- Keyhole measured 49 us (kbench gaps) and 54 to 77 us (in replies) of rest between two submissions "however early the second one comes", and won 0.18 ms a pass by going from 4 to 1.
- Who: all AMD on the usual Windows path, all families in proportion to their launches. Lost: 7 rests x 49 to 77 us = **0.35 to 0.55 ms, if ROCm's rest like Vulkan's: a guess.** Saved: 0.1 to 0.3.
- How: the 444-launch steps (choice 3) make 4 submissions of 6; A5 removes barriers, which count; drop the context's own kick where the guess follows at once; A2 removes the fork's.
- Against it: on the built-in Radeon 269 launches more cost 0.197 ms, 2 submissions included (igpu-probe.txt): at most 94 us for 129 launches and a cut together, so the rest may be well under 49 us.
- Prove on the built-in Radeon: a list of 400 kernels of 20 us, each writing the card's clock at start and end; look for a longer gap after every 129th.

**A5. ROCm puts a full barrier before every kernel, but has a flag that leaves it out, and it can be recorded.**
- Where: with memory tracking off for HIP (hip_context.cpp 34) every launch gets a barrier over all memory (palvirtual.hpp 278-286, 489-517), unless it was launched with `hipExtAnyOrderLaunch` (`hipExtLaunchKernel`'s last argument; hip_module.cpp 643-645; kept in recorded lists:
  hip_graph_internal.hpp 2179). It is in our SDK's header (hip_runtime_api.h 1031). We use it nowhere.
- What is independent in our check: the launches inside one `products()` call (same input, separate outputs: Q 936-1003; DeltaNet in, attention in, n-gram), and in a split layer the shared expert's two-matrix product beside the experts' gate/up, its activation beside their down, its down beside the wait (Q 1493-1626).
- Who: all AMD; every family with several products in a row. Replies and prompts.
- Saved: Keyhole got 0.94% for the shared expert beside (negative-results.md 400): 0.1 ms. Ours has about 160 such launches (worked out) at about 1.1 us each for a dependent launch (ornith.md, kbench gaps): 0.18 ms, and a small kernel no longer leaves the card empty. **0.1 to 0.4 ms**, upper end a guess.
  Keyhole also saw AMD's Vulkan driver empty the second-level cache at barriers over all memory: 0.088 ms a pass. Whether ROCm's do is not visible in this source.
- How: an "independent" mark in `go()`, behind a new switch, AMD only.
- Risk: **real**: a wrong mark gives wrong text now and then. The next unmarked launch waits for everything, so mark only launches after the first of a group. Two that share scratch (`actq`, `ecnt`, `r_*`) must never be marked.
- Prove first on the built-in Radeon that the INSTALLED runtime keeps the flag in a recorded list (the source is newer): two kernels of 1 ms, marked and not, in a list.

**A6. A release's plain defaults leave out about 2 to 2.7 ms a check that test 6 has.** `reply_switches()` returns at once on AMD (Q 4643-4657), `HC_ST` is asked for only. 5080 measured: GDN_ONE 0.57 to 0.67, TAPS_ONE 0.2 to 0.3, COMMIT_ASYNC 0.15 to 0.5
  (5080-2026-12-29-replies-engine), HC_ST about 1.1 to 1.2 (794 to 713 launches, amd-pass). Who: AMD users of a release, not test 6 choice 1. How: on by default once an RX 9070's choice 1 reads right. TAPS_ONE and GDN_ONE are the same bits; HC_ST changes rounding.

## Looked at and found fine
- Recording the list: 0.19 to 0.26 ms of our thread, 0.63 in all for 713 (probe), mostly while the card works. Keyhole's second thread would win at most the first 0.1 ms.
- The new kick (`hipEventRecord`) does hand work over without waiting: an event's marker is of the kind the worker sends at once (hip_event.hpp 80, command.hpp 1815, commandqueue.cpp 344). A recorded list ALONE does not send its tail: each later list needs its kick.
- The shared expert already runs during the processor's work (post, experts, shared, then the wait). Sampling on the card: 0.03 ms. The report's copies: 0.01.
- Counts of kernels: 820 a round against Keyhole's 825 to 900.
- Long idle stretches in P and E (check to guess 4.5 ms, guess waits of 7) are 64-check averages that hold a new prompt or the first graph captures, not a steady round.

## Not settled
- Any kernel time on gfx1201, and so which column of the budget is true. Choice 4's stage times from an RX 9070 would settle it: compare with P's table stage by stage.
- Length of ROCm's rest between submissions (A4), the sleeping wait (A3), whether the flag survives recording in SDK 10.0.0 (A5), whether the two mapped-memory paths cost more over a real PCIe bus. All but the last can be measured on the built-in Radeon.
- A check queued behind the guess with no host at all (the card makes its own token list) would remove both idles; it needs a fixed width or widths chosen on the card. Not sized.
