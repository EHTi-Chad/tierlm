# AMD as fast as Keyhole

Chad, Jan 1, 2027: make AMD fly like that. Target, on an RX 9070 XT with 32 GB of RAM and Qwen4-35B-A3B UD-IQ4_XS: 330 to 370 tok/s writing, 3,950 reading 16,384 tokens.
Ours today: 47.5 and 166. Numbers and settings: `rebuild/results/amd-2027-01-01-rx9070xt-test5`.

**Keyhole:** https://github.com/iTroy0/Keyhole, Apache 2.0, Rust, its kernels in Vulkan. We learn from it and write our own, as with Basalt: its code is never copied, and we stay on ROCm
(no Vulkan, `CLAUDE.md`). Its README, not checked by us:
- VRAM holds the most used experts, page-locked RAM the rest, so no token waits for the drive. The card and the processor compute at the same time.
- Up to 7 guesses from the drafter, more from the context. Long prompts: each expert once for every position that picked it, in 16-bit on the RX 7000 and 9000.

**Where to read:** `docs/architecture.md` (a token through the code), `docs/negative-results.md` (what did not pay), `docs/prior-art.md`, `engine/src/qwen4/` (`batch.rs`, `draft.rs`, `moves.rs`), `engine/src/mma.rs`
(matrix units), `results/cards.md`. For Muse Glimmer: `docs/muse-glimmer.md`.

**Our own yardstick:** the same context (256K, q8_0) on an RTX 5080 with experts spilling takes about 14.5 ms a check, against about 69 on the RX 9070 XT. The gap is in what AMD runs, not in the plan as such.

## Where we are (Jan 1, 2027)
One pass of ours and of Keyhole's is about the same work: 820 launches and copies against 825 to 900, about 90% of the expert work from VRAM against 94 to 95%
(`rebuild/results/5080-2027-01-01-amd-pass`). With AMD's choices a check takes 17 to 23 ms on an RTX 5080, at 128K f16 and at 256K q8_0 alike. So the Radeon's 69 ms is not in the plan.
Guesses, most likely first: what a launch costs through ROCm on Windows; the card's memory over its edge (15.4 of 15.9 GB taken); the wait for the processor's experts; a kernel AMD's compiler made slow.

Test 6 measures all four and tries a cure for the first three (its start choices 2 and 3). Keyhole's source is in `C:\dev\keyhole-read`, to read only.

## Order of work
1. The tester's test 6 log. The probe's line says what a launch costs; `[q4x gaps]` and `[ram experts]` split a check; the memory lines and Task Manager say whether the card is over its edge.
2. By what it says. Launches dear: join more of them (the router with the post to the processor, the wait with the experts' last launch: 80 more of the 444), and the guess into the check's list.
   Memory: the 1.1 GB and Windows' budget by default on AMD. The wait: Keyhole's way is an event in the submission, which ROCm doesn't give us; a shorter loop or the card fetching the answers itself (`TIERLM_RAMX_SHARE`).
   A slow kernel: choice 4's stage times name it.
3. Share of expert work from VRAM: theirs is 94 to 95%, ours about 90% on the 5080.
4. Each cure timed on the tester's card against our plain way. Only his PC can say how fast it is: neither of ours has an AMD card.
