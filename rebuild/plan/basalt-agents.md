# Basalt against tierlm, a second reading by two agents (Dec 28, 2026)

Read from code (`2045efc`; Basalt's copy in `C:\dev\referee\basalt-read`), ideas in our own words, nothing timed by them. It corrects `basalt-prefill.md` and `basalt-replies.md`; where they differ, this file wins. **Estimates unless a source is named.**

## Prompts: 69 us a token now (measured, 65,300 tokens); theirs 48 at about 50K, 35 at 8K
- **The experts are only about 15 of the 69** (worked out from the Dec 23 and 24 timers), not 21: at no cost at all we would read about 18,500 tok/s, still under Basalt's 20,813. Every stage has to come down.
- **Our expert kernel is near the tensor cores' f16 speed** (floor about 9.6 us with f32 sums; 4.8 with short f16 sums; 1.2 in FP4). About 8 of the 12 us between us is their 4-bit inputs, the other 4 tile sizes, fusing, half-size intermediates, bigger pieces (theirs up to 16,384).
- **Two ways on:** A, short f16 sums (2 to 4 products, then into an f32 total): about as exact as now, 8 to 9.5 us. B, inputs as two 4-bit terms (about 8 bits): 4.5 to 6 us; needs our own exactness test. One 4-bit term: little faster than B, and less exact (0.041 against 0.022, `5080-2026-12-25-nv4`).
- **The rest, by likely saving:** dense products 6 to 8 us, mixers 5 to 7, DeltaNet's other steps 3 to 5, pieces of 8,192 2 to 4 (a switch), shared expert and sum 2 to 2.5, router 1. All of it: 32 to 41 us, 24,000 to 31,000 tok/s.
- **Wrong in the old table:** "scale per 8, theirs per 16" (both 16); their DeltaNet is several launches; sparse attention is done.

## Replies: 8.76 ms a check now (measured); theirs 6.5 (one reply)
- **Fewer launches isn't their advantage.** About half the gap is fixed cost, half the cost of each further word (0.64 ms ours, 0.41 theirs).
- **Wrong in the old table:** row 2 for a model all in VRAM; row 6 (theirs rests too). Rows 4 and 5 are worth 0.1 ms at most.
- **To try, in this order (all exact):** first a stage table (`TIERLM_Q4X_PROF=32`; none on the 5090 since Dec 21). No build needed: `TIERLM_Q4X_GDN=1` or `2`; `TIERLM_Q4X_COMMIT_ASYNC=1` (off since a crash whose likely cause was fixed 35 minutes later). Small: the drafter's
  taps in one copy a layer and not copied to the host; attention's five products in one launch; experts in half-size items. Together 0.3 to 0.6 ms: 565 to 585 tok/s through the API. Then guesses drawn at 0.4 of the temperature (2 to 3% more words in code). Large: DeltaNet's middle in one kernel, 0.4 to 0.8 ms.
- **Don't copy, it bends the output:** also their default choice of how many guesses to check after the words are drawn, and lookup swapped in when its first word equals the drawn guess (read, not tested).
