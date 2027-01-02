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

## Order of work
1. Where do our 69 ms a check go? From the tester's log first. Without one: our own AMD choices on the 5080 (`TIERLM_Q4X_TEST_AMD=1`), which shows the logic, not a Radeon's times.
2. Compare each step with Keyhole's: how many launches a layer, what runs on the matrix units, what the processor does meanwhile, how experts cross to the card.
3. Share of expert work done from VRAM: theirs is 94 to 95%. Ours is not known.
4. Write the largest difference first, switched, and time it against our plain way.
5. A new test zip for the 9070 tester (Chad says when to publish). Only his PC can say how fast it is: neither of ours has an AMD card.
