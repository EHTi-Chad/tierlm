# Finder F: guessing ahead on AMD, all kinds, all families (read only, Jan 2, 2027)

**Short answer.** For Qwen4 on the RX 9070 XT the number of guesses kept is not the trouble: ours 3.3 tokens a check, Keyhole 3.4 in its chat. The time of a check is. What guessing can still give is 1 to 3 ms a round,
and nearly all of it sits behind one function that answers "no" on every AMD card (F1). The odd lead is real: on AMD "guess with the experts in VRAM" runs RAM and SSD experts too, and always loses (F2).

Paths are under C:/dev/tierlm-rebuild unless said. Logs: C:/dev/referee/igpu/MODEL/amd-1.log, second reply (2,600 to 3,000 tokens in).

## F1. AMD's card is never asked whether it can read RAM: every MTP guess goes one at a time, and two other savings are locked with it
- **Where:** engine/families/qwen4exp/q4x_engine.cu:6040, `card_reads`: in the HIP build `return nullptr` ("AMD: not tried yet"). So `mtp_words` (src/model_engine.cpp:202-216) fails whenever the word table is in RAM,
  and :1811 sets `tlm_mtpk_ = nullptr`. The table is in RAM by plan whenever the model has an output matrix of its own (src/core/placement.cpp:163, priority 9), even with room to spare: SenseNova had 21.4 GB free after its load, Qwen3.8 27B Q8 11.3 GB.
- **What is lost with it:** (a) the guesses in one job, greedy (speculate.cpp:377) and sampled (model_engine.cpp:2681); (b) the block's catching up folded into the next guess (q4x_engine.cu:2120 wants `mtp.embd.data`);
  (c) the cost rule for greedy MTP guesses, which only applies to chained ones (speculate.cpp:514); (d) `TIERLM_Q4X_DFL_BESIDE=1` for **Qwen4 with DFlash**, refused with "the word table isn't where the card can read it" (q4x_engine.cu `bs_ready`, 2614-2620) once the table is in RAM, as it is when experts spill.
- **Who:** all AMD; defaults and test 6 choice 1. MTP: SenseNova, Qwen3.8 27B, Nemotron Super, Flash-Next, NemoChonk (all five print the line tonight); NemoChonk already folds its catching up (0.1 ms). (d): only if BESIDE is switched on; it is off by default and not in test 6.
- **Time, measured on NVIDIA (5080, Qwen3.8-9B, `5080-2026-12-24-mtp-drawn`), the same two things off and on:** 21.26 to 19.64 ms a check on code, 20.47 to 18.59 on the essay: **1.6 to 1.9 ms, 8 to 9%.**
  **Measured tonight, catching up as a pass of its own:** SenseNova Q8 54.8 of 1,267 ms a round (4.3%), Qwen3.8 Q8 212 of 3,280 (6.5%), Nemotron Super 73 of 1,760 (4.2%). The share on an RX 9070 is not known.
  **(d)** The card stood idle 1.2 to 1.5 ms between check and guess on the 5080 with AMD's choices (`5080-2027-01-01-amd-pass`); an older estimate of the gain is 0.15 to 0.25 ms. So 0.15 to at most 1.5 ms of an 11 ms round. Finder A has the round; this is only the lock on it.
- **Change:** ask HIP (`hipHostGetDevicePointer`; backend_gpu.cu `device_alias` already makes that call in the AMD build) instead of returning null. It works only for page-locked memory, and a PC with 32 GB and a big spill may not lock the weights:
  then give the table alone a small page-locked copy, or put it on the card when there is room. Switch: `TIERLM_Q4X_WORDS_RAM=0` is there already.
- **Risk to text:** low: the same rows. But `card_reads` also decides `cache_ok` (model_engine.cpp:221) and `kv_host` (q4x_engine.cu:4672): changing it opens context memory in RAM on AMD, never run there. Open it for the table only, first.
- **Proof, no build needed:** the built-in Radeon, SenseNova Q8 and Qwen3.8 27B, `TIERLM_EMBD_VRAM=1` against not set, greedy, in turns. That switch puts the table on the card (load.cpp:2052). The "one at a time" line must go, catching up must fall to about 0, the text must be the same.
  (The built-in Radeon never locks the weights, load.cpp:2470, so the HIP question itself needs an RX 9070 or a test table.)
- **Could be wrong:** the host's round trip is small on AMD (30 to 37 us measured), so most of the gain is the folding, not the one job.

## F2. "Guesses from the experts in VRAM" is not honoured on AMD for Qwen3.6, nor anywhere for gpt-oss and DeepSeek V4: each guess is a whole step
- **Traced:** speculate.cpp `self_cut` -> model.h:197 -> model_engine.cpp:2781 -> q4x_engine.cu:1742 and 5872 (`h_step->hot`). The flag reaches the card. The only kernel that looks at it is `router_pick<.., HOT=true>` (router.cuh:82, 109), launched only through `k_router_x<..,HOT>`.
  - **Qwen3.6, AMD only:** q4x_engine.cu:1453 also asks `router2_on()`, and :733-748 makes that false on AMD unless `TIERLM_Q4X_ROUTER2=1`. It falls to plain `k_router` (router.cuh:249, `router_pick(p, c)`, HOT false). `ra.hot` is filled in and nobody reads it. NVIDIA honours it.
  - **DeepSeek V4, both makers:** :1442 `hot_b = ... && !m.d4`. **gpt-oss, both:** `k_gpo_pick` (gptoss/gpo_kernels.cuh:185) has no such input. Gemma 4 and NemoChonk the same. Known since Dec 27 (`5080-2026-12-27-zip-and-guesses`); the Qwen3.6 hole on AMD is new.
  - **Inkling 2:** honoured on AMD (ink_recipe.inc:114, no ROUTER2 question).
- **The logs agree:** greedy guesses by the same whole model are kept nearly always: gpt-oss 200 of 200, V4 143 of 144, Qwen3.6 125 of 127. Inkling 2, really cut, 143 of 159.
- **What it costs (worked out).** A whole-step guess is the price of a plain word, so guessing can only pay if checking 5 costs less than 1 word; it cost 2.5 to 3.1 words:

| Long prompt | A guess = a plain word, ms | A round: 4 guesses + check | ms a word with guessing | Without (worked out) | Lost |
|---|---|---|---|---|---|
| gpt-oss 120B | 1,688 / 4 = 422 | 1,688 + 1,328, 5.0 words | 603 | 422 | 43% longer |
| DeepSeek V4 | 2,741 / 4 = 685 | 2,741 + 1,708, 5.0 | 890 | 685 | 30% |
| Qwen3.6 | 1,142 / 3.97 = 288 | 1,142 + 786, 4.9 | 393 | 288 | 37% |
| Inkling 2 (cut) | 1,990 / 3.98 = 500 | 1,990 + 1,447, 4.6 | 747 | not known, over 500 | not settled |

- **Who is hit:** nobody by default: the page leaves it off for models without a drafter (web/index.html:3762), and it must be chosen or won in "Find the fastest settings". Tonight's test asked for it (`ab.py:42`, `speculative=True, draft_max=4`).
  **So tonight's speeds for these four are too low by the table's last column and must not be read as the models' AMD speed.**
- **On NVIDIA:** no fair comparison in the two folders named: both ran these models without guessing (`every-model.py`, guesses 0; gpt-oss 120B 73 to 84 tok/s, V4 13 to 16). Where it was timed, no guesses won, even with the cut working: Qwen3.6 Q6_K 108.6 against 105.3 and 89.5, GLM 107.1 against 90.5, Coder-Next 21.3 against 20.7 (5080, Dec 27).
- **And it never stops itself:** the cost rule and the rests ask for an MTP block or DFlash (speculate.cpp:230, 789). A self-guesser goes on losing for the whole reply.
- **Change, in this order:** (1) measure these four with guessing off. (2) Don't offer it where the cut isn't honoured. (3) Give it the rest rule MTP has. (4) Only then a HOT build for gpt-oss: the old engine, where the cut worked, gained there (84.7 to 94.5 and 100.4 tok/s, comment at tools/server.cpp:5033).
  For Qwen3.6 on AMD: `hot_b` should not ask `router2_on()`; `k_router_x` did run on AMD tonight (Inkling 2 and V4 always use it) and wrote right text.
- **Risk to text:** none for 1 to 3; guesses are always checked.
- **Proof on the built-in Radeon:** each of the four, `speculative=false` against tonight's; Qwen3.6 also with `TIERLM_Q4X_ROUTER2=1` (the cut then works: kept guesses should fall, a guess should get cheaper).
- **Could be wrong:** "a guess = a plain word" assumes a plain word has no other cost; expert moves between checks would add some. Direct timing settles it.

## F3. MTP models are held to 4 guesses, DFlash to 7; copied text to 4 when experts spill. Keyhole: 7 and 15
- **Where:** load.cpp:3862 `check_width_`: 5 without DFlash, so at most 4 guesses, though the page says "adaptive up to 8". Lookup: tools/server.cpp:857 gives 4 for a split MoE. And with guesses from a drafter lookup only steps in when it is **longer than all of them** (speculate.cpp:526): with up to 7 from DFlash and 4 from lookup it almost never can.
  Logs: lookup checked 0, 5 and 7 guesses in whole replies of split Qwen4 files. Keyhole: engine/src/lookup.rs `reach` and `PAST`: up to 15 when the match is 32 tokens or longer, and the copy drafts alone.
- **Who:** every maker, split MoE, text that repeats the context (edits, code sent back). Not a benchmark of fresh text.
- **Size (Keyhole's measurements, not ours):** a file written again 457 to 566 tok/s going from 7 to 15, and 125 to 240 when copying was first built. On fresh text 0.5 to 2%. Ours not measured.
- **Change:** when the match is long (32 tokens), let lookup go first, up to 7 at the present width. Risk to text: none (checked). `TIERLM_PLAN_WIDTH` exists, but wider was slower for MTP (9 wide, 5080: 90 tok/s against 126, the comment there), so leave MTP's width alone.
- **Proof:** the built-in Radeon or any NVIDIA card, "write this file again with one change", lookup 4 against 12 through `/api/spec`.

## F4. Qwen4's other drafter may keep more: the MTP block against DFlash 2
- **Keyhole's measurement (in llama.cpp, UD-IQ4_XS, greedy, one run each; results/archive/drafting-history.md:974-979):** tokens a pass DFlash 2 / MTP head: code 3.21 / 4.15, code with thinking 3.78 / 4.90, prose 1.65 / 2.13, a tool call 2.32 / 4.40. Keyhole drafts with the head; its three steps cost 1.42 ms of a 14.9 ms pass.
- **Worked out, if it held for us:** the head at +2 ms a round: 11 ms: 3.21 / 11 = 292 tok/s against 4.15 / 13 = 319. 27 ms: 119 against 143.
- **Against it:** ours with DFlash on greedy code kept 4.85 and 4.32 a check on the 5080, far over their 3.21, so their DFlash numbers may not be ours. The head needs VRAM for its own experts. On AMD it also runs into F1 first. I found no run of ours that compares the two on Qwen4.
- **Proof (words a check don't depend on the card):** the 5090, which Chad has lent: UD-IQ4_XS or NVFP4, `dflash` true against false, 3 and 4 guesses, 12 sampled replies each way and the greedy ones. Half an hour; it decides whether F1 matters for Qwen4's MTP too.

## What one more kept token is worth (worked out)
| Round | Tokens now | tok/s | One more, free | It may cost at most |
|---|---|---|---|---|
| 11 ms | 3.4 | 309 | 400 | 3.2 ms |
| 27 ms | 2.4 | 89 | 126 | 11 ms |
| 69 ms | 3.3 | 48 | 62 | 21 ms |

Guessing alone can't reach 300 from 27 ms: it would take 8.1 tokens a check, more than the 8 a full check can give. **The check must come down to about 11 ms first.**

## Comparing tokens a pass: be careful
Keyhole's 4.38 is its own 3,000-token Python program; ours are other texts. Sampled replies keep fewer everywhere: Keyhole's own chats 2.22 a pass (results/benchmarks.md:102). On like text I see no gap in guess quality, only F4's question.

## Looked at and found fine
- **Does the rule use AMD's timings? Yes.** Every check is timed by the clock on the PC it runs on, by width, the first two of a width left out (speculate.cpp:676-690). Nothing from NVIDIA is built in. DFlash and MTP rest when they lose to plain steps.
- Keyhole tried a floor set by its own pass timings and gained nothing (docs/negative-results.md:120); ours by the whole reply's speed gave about 1%, within luck. Not worth more work.
- DFlash's guess is one job of 89 launches on AMD too, started while the words are handed out (`engine_dflash_ahead`); catching up is 0.1 ms in tonight's Qwen4 logs. Lookup's search runs while the card makes that guess.

## Could not settle
- What a DFlash guess costs on an RX 9070. The built-in Radeon's 24 to 106 ms says nothing about it. Test 6's `TIERLM_Q4X_GAPS=1` lines will.
- Whether the word table is page-locked on a 32 GB PC with Qwen4 spilling (decides which cure F1 needs). Not printed: worth a log line.
- Whether Inkling 2's honoured cut pays. Only a run without guessing says.
