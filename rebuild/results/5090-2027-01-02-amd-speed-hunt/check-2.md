# Check 2: the round and the runtime (Jan 2, 2027). Independent: no find-*.md read. Read only, no card used.
ours = C:/dev/tierlm-rebuild; clr = C:/dev/rocm-read/projects/clr (newer than the installed HIP 7.15.26333; the switches named below are all in the installed amdhip64_7.dll by name, their behaviour there is not proven).
q4x = ours/engine/families/qwen4exp/q4x_engine.cu. "5080-AMD" = RTX 5080 making AMD's choices. All ms are for a whole round (guess + check + between) unless said.
**No sizes below were measured on an RX 9070.** The state of tonight's probes is at the end.

**MISSED, most important. N1: after the first long prompt, later prompts are probably read 16 tokens at a time (test 6 choices 1 to 4, and AMD's defaults).**
Same cause as C1, worse effect. `prompt_mem_give` frees the reader's 1,490 MB in one piece; ROCm keeps it (cache limit = card/8, about 2 GB on 16 GB: palsettings.cpp 327-329; palresource.cpp 2353-2371).
`dev_memory` on a discrete AMD card now uses Windows' budget less what we hold (src/tmem.cpp 388-394), which still counts it. At the next prompt of over 64 tokens `prompt_mem_step` asks `room()` first
(src/model_lend.cpp 143-162): about 0.1 to 0.3 GB, needs 1,490 (its smallest step is 2,048 tokens wide, q4x 2910, 3063-3067), and never reaches the allocation that would reuse the kept piece. Result: the log line
"a prompt is read 16 tokens at a time". Test 5 did not have this (the driver's figure leaves the kept memory out, paldevice.cpp 2045-2053); there the lent experts were put ON TOP of the kept 1.5 GB instead: a real overfill.
Confidence: high from code, not seen run. The built-in Radeon can't show it by default: it is an `Igpu`, and tmem.cpp 390 uses Windows' figure only for `Gpu`. Proof: there, `TIERLM_FREE_WINDOWS=1 TIERLM_LEND_LOG=1`,
a VRAM limit so experts spill, prompts long, long; then the same with the cache capped. Any fix for C1 cures this too; without one test 6 may look worse than test 5 on prompts.

**A1 PARTLY.** Compiled out for AMD: true (q4x 757-761). Idle of 0.6 to 0.9 ms: the whole guess-to-check gap is 0.8 to 1.4 ms on 5080-AMD (results/5080-2027-01-01-amd-pass/raw, `[q4x gaps]`), host part "to check()" 0.8 to 1.3; the rows
alone were 0.47 to 0.6 (results/5080-2026-12-24-gaps). But our own test contradicts the full saving: results/5080-2026-12-31-amd-experts says NVIDIA's late rows "move that wait into the check; no gain from it shows here"
(2.9 ms waited inside against 1.05 to 1.35 before; only 32 checks). Dec 24 did show 0.4 to 0.9 ms a check less, with a second switch (early guess) mixed in. Mine: **0.3 to 0.6 ms**, medium. Risk to text: low if the
wait's bound and failure path are kept; the card spins on host memory, as k_mbx_combine already does on AMD. Cheapest proof: compile it in, switch on/off on the built-in Radeon, same text, `[q4x gaps]`.

**A2 TRUE in the source, size small.** `commit_async` runs before `bs_launch` (q4x 1822-1827). Its hipStreamWaitEvent calls `ready()` and `notifyCmdQueue()` on the main stream's event (hip_event.cpp 22-30, 174-194); that marker makes the
main stream's worker wait for the check (palvirtual.cpp 2989-3011, forceWait_), so the guess's launches are not written until the check has ended and the worker woke. BESIDE then gains only the host's part. Saving if both are
solved: check-to-guess idle is 0.33 to 0.38 ms on 5080-AMD: **0.1 to 0.35 ms**, low to medium; NVIDIA measured no clear gain from BESIDE (5080 and 5090 tables). Overlaps A3. Simplest: with BESIDE on, AMD puts the commit in the guess's list, no side stream.

**A3/E6 TRUE mechanism, size unproven.** The worker polls 200 us with yields, then sleeps in WaitForFences (palvirtual.hpp PollIntervalInNsec = 200000, waitForFence); it then wakes the host through a second lock (command.cpp awaitCompletion).
Checks (over 10 ms) and guesses (about 1.5 ms) both pass 200 us. One short launch and wait is 30 to 37 us on the built-in Radeon; the sleep comes on top. Two waits a round, one partly hidden by the early guess: **0.1 to 0.25 ms**, medium-low.
Found beside it: `hipSetDeviceFlags(hipDeviceScheduleSpin)` removes the second of the two wake-ups (hip_device_runtime.cpp 883-887); ours never sets it. The first needs our own look at a word the last kernel writes.

**A4 TRUE, size small.** Each kernel counts twice: the barrier (palvirtual.hpp addBarrier -> submit<true>) and the launch (eventEnd -> submit), cut when the count is over 256, only at a launch: the 129th kernel. 713 launches: 5 cuts.
Upper bound from our own probe: 713 empty launches in 0.63 to 0.66 ms in all, cuts included, and 444 (3 cuts) in 0.43: the same 0.9 us each, so no visible cost a cut there. Keyhole's notes say some 50 us between two submissions
on its cards (docs/architecture.md, "the card stands still"). So **0 to 0.25 ms**. No switch exists (MaxCommands is a constant); only fewer launches help: 444 for 713 saves 2 cuts. A cut also starts the card early, which helps.

**A5 TRUE in the source.** The flag skips the barrier (palvirtual.hpp sync(), anyOrder) and a recorded list keeps it (hip_graph_internal.hpp 1779, 2179). Needs hipExtLaunchKernel in `tlm_launch`. Only the barrier BEFORE the marked
kernel goes, so the gain is the overlap of truly independent neighbours. **0.1 to 0.3 ms**, a guess: nobody has listed the independent pairs. Risk to text: real (a wrong mark is a race that shows now and then). Do it last, with a switch.

**A6 PARTLY.** True that defaults lack them: `q4_rtx50()` is false under HIP (q4x 4646-4666) and HC_ST must be asked for. Size on UD-Q4_K_M (5080): GDN_ONE 0.57 to 0.67, TAPS_ONE 0.2 to 0.3, COMMIT_ASYNC 0.15 to 0.5 (see E5), HC_ST 1 to 3
(amd-pass: 22.2/21.1 -> 21.1/20, essay 19.3/17.5 -> 16.3/16). But HC_ST needs Q8_0 mixers (q4x 1062-1064) and the target file has none by claim B6, and PLAN_FAST does nothing with experts in RAM. For UD-IQ4_XS: **0.8 to 1.2 ms**, medium;
Q4_K_M: 2 to 3. It adds NOTHING to test 6 choice 1, so it must not be in the TOTAL.

**E5 CAN'T BE TOLD; likely a wash.** The commit is 0.15 ms of card work (results/5080-2026-12-29-replies-kernels). On AMD the side stream costs a forced empty hand-over and wait on the main stream right before the guess, and a cross-thread wait before
the next check (commandqueue.cpp loop: flush, then awaitCompletion). Each is about one launch-and-wait, 30 us or more. Net **-0.15 to +0.15 ms**. Proof: `TIERLM_Q4X_COMMIT_ASYNC=0/1` on a 9070, two turns.

**C1/E1 TRUE for a discrete card; the size is fair, the effect is understated (N1).** Measured before: after hipFree Windows still counted 2,276 MB as ours (raw/igpu-mem-first-program.txt). Lent room lost: about 1.5 GB, about 900 of 1.6 MB experts, 9% of all.
Keyhole's share is 94 to 95%, ours 90%: a few points of picks move to the processor: **0.5 to 1.5 ms**, medium. Both cures are right in the source: an explicit GPU_RESOURCE_CACHE_SIZE replaces the card/8 rule
(palsettings.cpp 380-382; "default" means not set, flags.cpp 165-170, so 64 works although 64 is the default), and GPU_MAX_RESOURCE_CACHE_SIZE caps it (335-341). "Never again" holds until something frees the cache (over 4,096 entries,
or pushed out by other frees). The 2 MB pieces of lent experts are cut from 64 MB chunks (palresource.cpp 2265-2292) that go back only when empty, which the switch does not change. Risk to text: none.

**E3 TRUE, no gain in the normal case.** On only with TIERLM_LEND_GIVE=1 (model_lend.cpp 274), test 6 does not set it; true of every maker, not only AMD. Only a growing context or a prompt takes lent room back. 0 ms with 1.1 GB spare; insurance
against a 2 to 3 times slower reply when a game or browser opens. But switched on WITHOUT C1's cure: pieces of a partly used chunk stay counted, so it may give back more than needed. Cure C1 first.

**E4/D3 PARTLY.** Parts of about 0.6 MB now go on the compute queue with a barrier before and after (palresource.cpp 1603-1610, 1724-1727): true. The switching cost is true in kind: a copy by the second engine first waits for the compute queue
(releaseGpuMemoryFence) and the next submission waits for the copy (Queue::flush, WaitForIdleSdma). But a lower limit makes MORE copies change engine, not fewer; whether it wins depends only on how fast the command processor copies
against the copy engine, which nobody has measured on a 9070. **80 to 170 ms: can't be told** (my range -50 to +150 ms a prompt). 256 KB also gives replies' expert moves back to the copy engine: a stop each. Keep as a switch to try, not a change.

**E7 PARTLY: can explain, "alone" is not supported.** Arithmetic fits: 42 ms more at 25 to 50 GB/s is 1 to 2 GB read over the link a check, and N1's kept 1.5 GB is that size. Against it: the SAME build and card took 27 ms at 128K f16 and 76 ms at
256K q8_0 (amd-2026-12-30-rx9070xt-user), though both fill the card to the same 512 MB and context memory is about equal (3.0 and 3.2 GB); only the model file and the context setting differ. So either luck in what Windows moved, or 8-bit attention
on gfx1201 is slow. The 5080 shows no q8_0 penalty, but that is another compiler. Proof: one 9070 run at 256K q8_0 and 128K q8_0 with test 6.

**D5 TRUE in the source.** Every hipMemUnmap waits for all streams, then for both engines, submits and waits again (hip_vm.cpp 621-625; paldevice.cpp 2702-2711). Ours unmaps piece by piece (backend_gpu.cu decommit). Lent experts are in 2 MB pieces; the reader's
own memory is ONE piece, so "prompt memory in 2 MB pieces" is the lent experts given back for a prompt: up to 745 pieces. At 30 to 100 us each: **20 to 75 ms at a prompt's start**, none in a reply. Low confidence until mD is in.

**TOTAL: 11 ms is not shown.** Start point, memory cured, test 6 choice 1: 5080-AMD takes 15.8 to 18.5 ms a round at 4.4 to 6.7 tokens wide; the 9070 XT has about two thirds of its memory speed, so 17 to 24 ms is my start (a guess, and the largest error here).
| Group (overlaps taken out) | ms | |
|---|---|---|
| A1 | 0.3 to 0.6 | |
| A2 + A3 + E5 (one gap, counted once) | 0.15 to 0.4 | A2's and A3's sizes are the same idle time |
| A4 + A5 | 0.1 to 0.45 | |
| C1/E1 | 0.5 to 1.5 | shares its gain with C2, C6 and any "more experts in VRAM" claim |
| A6, E3, E4, E7, D5 | 0 | already in choice 1, or not a reply's normal round, or the start point itself |
| **This section** | **1.0 to 3.0, middle 1.9** | |
The kernel and expert sections claim 3 to 11 ms; at half of it, C2 merged with C1, 2 to 5. Together 3 to 8, so **12 to 19 ms a round, about 180 to 280 tok/s at 3.4 tokens; middle 15 to 16 ms, about 220**. 300 needs the best end of everything.
Keyhole's 10 to 12 ms shows the card can do it, but the rest must come from the kernels' own time, which this section does not hold.

**Tonight's probes: NOT READ. At 03:56, after about 12 minutes of waiting, mD, mC, mA and mE were still empty (mF was still running). Verdicts above rest on source and past results. What each probe can and can't say, from its source:**
- memvmm.cu (mC): its `hipMalloc 2048` line tests C1. Its second half does NOT: 1,024 pieces of 2 MB come from 64 MB chunks and all are freed, so the chunks go back with or without the switch. The prompt reader's memory is one mapped piece of 1,490 MB:
  add that case (one hipMemCreate of 1,490 MB, map, unmap, release). A "comes back" there must not be read as "C1 false".
- mC's tierlm runs: this device is integrated, so tierlm uses the driver's figure, not Windows'. They can't show C1 or N1 as an RX 9070 would have them, unless TIERLM_FREE_WINDOWS=1 is set. The driver's figure also behaves oddly on it
  (2,048 MB taken lowered it by 4,114, 2,048 given back raised it by 2,048: raw/igpu-mem-first-program.txt).
- vmm.cu (mD): right test for D5's driver cost. In the "a kernel queued" rows the first unmap waits out the whole kernel, which is then shared over all pieces: use the idle rows for the cost a piece.
- mD's COPY_KB runs: no PCIe link and RAM on both sides, so neither copy engine's speed carries over to a 9070. They can show the cost of changing engine, not which limit wins.
- round.cu (mA): A4, A5, A2 and A3 are tested rightly (the second list's start, the barrier, the cuts at every 129th, the host's wake by a second thread that watches the card's word). Rests and wake-ups are this PC's and this small card's; A5's gain in tierlm
  still needs the list of independent pairs.
- measure-E (mE): 8-bit against 16-bit with plain kernels on gfx1036. If 8-bit is much slower there, E7 falls; if equal, gfx1201's kernels are still open.
