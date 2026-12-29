# The six switches of Dec 28 and 29, merged: the independent check (Qwen4 only)

Dec 29, 2026, 10:00 to about 13:40, the 5080 PC (RTX 5080 16 GB, 31 GB RAM). An independent tester's run: Claude's
measurements, not Chad's. Nothing here ran on the 5090, on an older card or on an AMD card.

The program is the merged quick build of `7c5983b` (`C:\dev\referee\final\bin`, copied to `C:\dev\referee\check2\bin`;
not rebuilt by me). Qwen4-35B-A3B NVFP4, 128K, f16 context memory, everywhere. Everything is measured unless it says
otherwise. The card was shared with one other agent through `C:\dev\referee\card.lock`; every run here held it.

The switches: `P4` = `TIERLM_Q4X_PREFILL_BF16=1 TIERLM_Q4X_PREFILL_ATTN2=2 TIERLM_Q4X_PREFILL_GDN2=1 TIERLM_Q4X_PREFILL_I8=2`
(the four prompt switches); `SM` = `TIERLM_PIN_PARTS=1 TIERLM_Q4X_PREFILL_STAGE=4` (the two small-card switches).
The four prompt switches were only run together, the two small-card switches only together: no switch was run alone here.

The scope was cut twice by the coordinator while this ran (first to two models, then to Qwen4 alone). What was dropped is
under "Not run".

## In short

| Claim | Result |
|---|---|
| The merged build, all switches off: the 118 lengths are the builders' `l-off.txt` | **Confirmed**, byte for byte (`l-m-off.txt`) |
| The four prompt switches on: the builders' `l-all.txt` | **Confirmed**, byte for byte (`l-m-all.txt`) |
| Prompts 7,492 to 9,173 tok/s at 4,096 tokens, 7,226 to 8,880 at 16,384 (the builder's settings) | **Confirmed**: 7,475 to 9,222 (+23.4%) and 7,217 to 8,884 (+23.1%) |
| 6,890 to 8,373 at 65,536 tokens | not run |
| No accuracy loss with the four prompt switches, 118 lengths | **Confirmed** at 8 GB, 12 GB and the whole card: 0.0110 off, 0.0081 on from word by word |
| The card held to 8 GB: about 3,300 to about 5,700 tok/s at 4,096 tokens with `SM`, the same output | **Confirmed**: 3,122 to 5,746; the 118 lengths byte for byte the same |
| No change at 12 GB and on the whole card with `SM` | Speed: **confirmed**. Output: **the same at 117 of 118 lengths; one length (4,106 tokens) reads differently** (below). Not explained |
| Replies not slower | not run (the reply jobs were dropped); the three replies a chat in the 8 GB server runs show no difference |
| RAM stays safe | **Confirmed** in `tierlm-logits`: free RAM the same with and without, nothing written to the page file. In the server at 8 GB free RAM falls to 0.85 GB **with and without the switches** (below) |

**The combination nobody had run (all six) works**: right at the 118 lengths at 8 GB, 12 GB and the whole card, right when a
page-lock request is refused midway, no memory lost over three loads, 8 of 8 continued chats and 4 of 4 prompts of 67,000
tokens right in the 8 GB server.

## The table for small cards: all six together (`c8-*`, `c12-*`, `c16-*`; `times.py`)

`tierlm-logits`, no guessing, `TIERLM_HOT=live`, the card held with `TIERLM_VRAM_MB` (8000, 12000, or not set). Two starts
each in the order nothing, P4, SM, all six, all six, SM, P4, nothing; three repeat reads a start; the mean of the six
reads, tok/s. Prompts are read 4,096 tokens at once in all three.

| | nothing on | P4 | SM | **all six** | all six against nothing |
|---|---|---|---|---|---|
| **8 GB**, 1,024 tokens | 1,184 | 1,238 | 2,301 | **2,471** | 2.09 times |
| 8 GB, 4,096 | 3,122 | 3,576 | 5,746 | **6,732** | 2.16 times |
| 8 GB, 16,384 | 3,143 | 3,458 | 5,189 | **5,987** | 1.90 times |
| **12 GB**, 1,024 | 3,187 | 3,406 | 3,193 | **3,438** | +7.9% |
| 12 GB, 4,096 | 7,337 | 8,967 | 7,346 | **8,942** | +21.9% |
| 12 GB, 16,384 | 6,033 | 7,004 | 6,037 | **7,078** | +17.3% |
| **Whole card**, 1,024 | 3,835 | 4,189 | 3,872 | **4,230** | +10.3% |
| Whole card, 4,096 | 7,996 | 9,953 | 8,000 | **9,953** | +24.5% |
| Whole card, 16,384 | 7,749 | 9,628 | 7,742 | **9,627** | +24.2% |

- The single reads: 8 GB, 4,096 tokens, nothing on 3064 3170 3440 and 2963 3077 3018; all six 6683 6714 6687 and 6749 6778 6779.
  At 1,024 tokens the first of the three repeat reads is always the slow one (whole card: 2659 4423 4422), so those means are
  low for every column alike.
- At 8 GB the two sets add up: P4 alone gives +14.5% at 4,096 tokens (the experts' copies still take most of the piece),
  SM alone +84%, both +116%.
- At 12 GB and on the whole card SM does nothing, as its builder said: all the weights in RAM are page-locked in one
  request there (`RAM: 15.1 GB of weights pinned`, `11.9 GB`).
- At 8 GB with SM: `RAM: 14.3 of 17.4 GB of the experts in RAM page-locked (33 of 40 layers; this PC locks no more beside
  the engine's own); the rest are copied through locked buffers`.

**Free RAM** (sampled twice a second through each run; `free RAM:` at the end of each `.err`): 26.4 to 26.5 GB before a load.
Least during a run: 8 GB 6.5 to 6.7 GB in all four columns; 12 GB 9.7 to 9.9; whole card 12.8 to 12.9. Pages written to
the page file: none in any run.

**The builder's settings** (`b-*`; no `TIERLM_HOT`, as `gdn2-i8o-engine/base.sh`; off, on, on, off):

| tok/s | off | P4 | P4 | off | off to on |
|---|---|---|---|---|---|
| 4,096 tokens | 7494 7486 7495 | 9243 9218 9222 | 9237 9226 9187 | 7479 7475 7417 | 7,475 to 9,222, +23.4% |
| 16,384 | 7232 7202 7189 | 8899 8877 8860 | 8894 8890 8880 | 7234 7218 7228 | 7,217 to 8,884, +23.1% |

## Right: 118 lengths against word by word (`l-d8-*`, `l-d12-*`, `l-d16-*`; `pair.py`, `C:\dev\referee\qsa\step.txt`)

n = nothing on, p = P4, s = SM, ps = all six. One load each.

| | n: mean, median, max, same first word | ps: mean, median, max, same first word | p and ps the same bytes? | n and s the same bytes? |
|---|---|---|---|---|
| 8 GB | 0.0110, 0.0015, 0.219, 112 of 118 | 0.0081, 0.0018, 0.114, 115 | **yes** | **yes** |
| 12 GB | 0.0110, 0.0015, 0.219, 112 | 0.0081, 0.0018, 0.114, 115 | no: 1 length of 118 | no: 1 length of 118 |
| Whole card | 0.0109, 0.0015, 0.219, 112 | 0.0082, 0.0018, 0.114, 115 | no: 1 length | no: 1 length |

All six minus nothing: -0.0028 (standard error 0.0018). No loss shown, no gain shown.

**The one length is 4,106 tokens** (one piece of 4,096 and a tail of 10 tokens, which the reply step reads). With SM on and
off the answers there are 0.0016 apart (nothing on) and 0.0008 apart (P4 on) at 12 GB, the same first word; their distances
from word by word are 0.022 and 0.017, 0.011 and 0.012. The same length is also the only one that differs between card
sizes with nothing on (8 GB against 12 GB 0.0037; the builders' settings against 12 GB 0.0055). So this length depends on
where the experts lie or on timing, and SM changes it on cards where SM is said to do nothing. Whether two starts with the
same settings differ there too was queued (three starts each) and **not run**. It is small and no first word changes, but
"byte-identical at 12 GB and on the whole card" does not hold at this length. The builder's 40 lengths did not include one
with a tail of 16 tokens or fewer.

**Lengths at the edges** (`l-edge*`; 31 lengths: 17 to 6,999, around 192, 256, 512, 1,024, 2,048, 4,096 and the last partial
piece; 8 GB and whole card, nothing on and all six): no error. Mean distance from word by word 0.026 with nothing on and
0.028 with all six. Another first word than word by word at 191 and 511 tokens, with and without the switches alike. The
largest with the switches: 0.2045 at 1,023 tokens (0.0608 without; the same first word). The largest without: 0.1406 at 100
tokens (0.0610 with).

## A page-lock request refused midway, all six on (`x8-fail10`, `x16-fail1`; the builder's `TIERLM_TEST_PIN_FAIL_AT`)

- 8 GB, the 10th request refused: `RAM: 1.7 of 17.4 GB of the experts in RAM page-locked (4 of 40 layers; Windows refused
  more)`; a piece then sends 1.6 GB from locked RAM and 13.7 GB through the buffers. **The 118 lengths are the same bytes**
  as without the refusal.
- Whole card, the one request refused: `11.9 GB of weights can't be page-locked in one request: the experts are asked for a
  layer at a time`, then `10.9 of 10.9 GB ... (40 of 40 layers)`. 117 of 118 lengths the same bytes; 4,106 differs (above).

A real refusal by Windows at an unexpected point was not made.

## Memory after three loads and unloads (`leak.py`; `srv-leak*.txt`)

One server, the model loaded, a short prompt, unloaded, three times.

| | card memory used after each unload, MiB (before any load) | the PC's free RAM after each unload, MB (before) | the server's own memory |
|---|---|---|---|
| 8 GB, all six | 714 714 714 (709) | 26069 26065 26083 (26275) | 382, 383, 384 MB |
| 8 GB, nothing | 717 717 717 (706) | 26059 26029 26043 (26301) | 379, 383, 383 MB |
| Whole card, all six | 717 714 714 (706) | 25991 25993 26014 (26283) | 404, 409, 411 MB |
| Whole card, nothing | 714 717 717 (706) | 26030 26015 26024 (26276) | 404, 406, 409 MB |

**Nothing is lost**, on the card or in RAM, with all six on. The server's own memory grows by 1 to 5 MB a load with and
without the switches. Each load with the switches printed its lines (BF16, DeltaNet second version, tiles, page-locked,
locked buffers).

## The real server, the card held to 8 GB (`chat.py`, `VLIM=8000`; `srv-chat8-*.txt`)

Loaded as the earlier checker loaded it (128K, f16, DFlash 4, lookup 4, busiest experts in VRAM and following, thinking
off, greedy, one connection), `vram_limit_mb` 8000. Order: off, all six, all six, off. Here the server reads prompts 2,048
tokens at once (`prompts are read 2048 tokens at once at most, not 4096`), not 4,096 as `tierlm-logits` does at 8 GB.
The log of the starts with the switches has all six lines (33 of 40 layers page-locked).

| | off, start 1 | all six, start 1 | all six, start 2 | off, start 2 |
|---|---|---|---|---|
| Continued chats right (first code; both codes after a second text; the second code repeated) | 4 of 4 | 4 of 4 | 4 of 4 | 4 of 4 |
| Their second prompts, tok/s (2,581 / 4,062 / 6,752 / 7,776 new tokens on 3,480 to 5,996 reused) | 1143 1640 1587 1698 | 1962 2658 2790 3100 | 1958 2711 2807 3128 | 1127 1591 1570 1755 |
| A 67,000-token prompt with a hidden code, twice: found | 2 of 2 | 2 of 2 | 2 of 2 | 2 of 2 |
| Those prompts, tok/s | 1710 1833 | 3167 3704 | 3203 3739 | 1766 1761 |
| The PC's least free RAM during the start, MB | 843 | 854 | 993 | 1273 |

- 16 of 16 continued chats and 8 of 8 long prompts right, with and without. The one-sentence summaries of the second text and
  the three-sentence summaries of the long text were read: all say what the text is about (speculative decoding; the
  changelog of VRAM and RAM work; tierlm's documentation), with and without the switches.
- The second prompts reused the first ones' memory, so DeltaNet's state carried over on the new path.
- Prompts in the server at 8 GB: 1.7 to 2.1 times as fast with all six (67,000 tokens: 1,768 to 3,453 tok/s).
- **Free RAM fell to about 0.85 to 1.3 GB in every start, with and without the switches.** Not from these changes, but it is
  the layout most users have: the server at 8 GB leaves the PC under 1.3 GB of free RAM during a 67,000-token prompt on a
  31 GB PC. Whether Windows paged was not measured in the server runs. `tierlm-logits` at 8 GB kept 6.5 GB free: the two
  programs lay the model out differently (the server: DFlash drafter, VRAM lent, n-gram table read from the file).
- Replies: only the short ones these chats contain (129 to 172 tokens after the long prompt: off 79.2 and 95.6, on 81.1 and
  81.8 tok/s in the first two starts). The reply comparison proper was not run.
- The whole card's server chats with all six: **not run**.

## Two conversations at once (`srv-conn*.txt`)

- **Whole card, all six: 8 of 8 codes** with short texts (both prompts read in one pass: the log says so) and 8 of 8 with
  long ones. Off was not rerun here (the earlier check had it).
- **An older fault, not from these changes.** With 2 connections and the card held to 8 GB (`vram_limit_mb` 8000, 128K, f16,
  DFlash 4) the model does not load: `engine: this model can't run (several connections, their memories not laid out evenly)`,
  HTTP 500 from `/api/load`. It fails the same way with nothing on, with P4 alone, with SM alone and with all six
  (`srv-conn8s-off`, `-p`, `-s`, `-on`). Not looked into further.
- **Seen beside it, also older:** with 2 connections on the whole card the first load fails with `engine: this model can't
  run (couldn't map host memory for the RAM experts' mailbox)` after `RAM: 15.8 GB of weights pinned`, and the app loads
  again with more VRAM kept free, about a minute lost. The earlier checker's logs have the same line with nothing on
  (`check-mixers/logs/server-log-conn2-off.txt`). With SM the second load page-locks 14.3 of 15.0 GB by layers where
  the old code ends with `16.1 GB of weights in ordinary memory (pinning failed)`.

## The default reader's other first word at 77,200 tokens

No new run (the six lengths and their references were queued and dropped). From the earlier checker's files
(`check-mixers/logs/l-docs-*.txt`): at 77,200 tokens the reference (the prompt reader off) gives its two likeliest words
chances of 0.546 and 0.442; the default reader gives them 0.414 and 0.570, so the other one comes first. Distance 0.036.
With BF16 on: 0.596 and 0.388; with the old whole-number kernel: 0.556 and 0.430. It is a near tie tipped the other way, at
one length of three, by a distance that is ordinary below 7,000 tokens too (the 118 lengths have 6 of 118 other first
words with nothing on, mean 0.011, 90% under 0.034). **Not shown to be a fault of the default path; not shown not to be.**
Three lengths cannot say whether the reader drifts with length (0.030, 0.071, 0.036 at 33,200, 55,200, 77,200 against
0.011 below 7,000 is a hint that it does).

## Reading the code (`git diff 601e507..HEAD -- engine src`; a second agent read it too, its findings checked against the code)

No fault found that gives wrong text, a crash, a hang or a leak. What was found, most serious first; line numbers are
`7c5983b`'s:

1. **`engine/kernels/attn_u2.cuh` is not used.** Nothing includes it and `k_attn_p` is never launched.
   `TIERLM_Q4X_PREFILL_ATTN2` only picks `k_attn_u`'s thread count, `k_pf_row1` and, with `=2`, `pf_idx16`. The commit
   message of `2a8ae87` reads as if the file's kernel ran. Not a fault of behaviour.
2. **`pf_idx16` writes into the experts' buffer during attention with no check that the two do not overlap**
   (`q4x_engine.cu:3394` to `3398`, `act16p` declared at `2640`). With pieces over 2,048 tokens the experts' buffers and
   attention's start at the same address (`pf_share`). For Qwen4-35B it misses: `act16p` starts about 79,600 bytes a
   token into the place and attention's buffers end at about 60,000 to 66,000 (worked out by hand from the model's
   sizes; an estimate), and the 118 lengths agree. No failing case; a model of another shape with the indexer could
   have one. The only guard is `M * E <= pf_pairs * n_ff_exp`.
3. **Switches that say nothing when they cannot be used.** `TIERLM_Q4X_PREFILL_ATTN2` in an AMD or emulator build
   (`q4x_engine.cu:4365` names the other three only). `TIERLM_PIN_PARTS=1` with `TIERLM_PIN_WEIGHTS=0`, an integrated
   card, or no experts in RAM (`src/model/load.cpp:2452`, `2804`). `TIERLM_Q4X_PREFILL_STAGE` when no expert is in RAM, for
   a dense model, or for a pool not read at once (`nc_prefill.inc:332`). `TIERLM_Q4X_PREFILL_I8` with a value other than
   1, 2, 3 (`q4x_engine.cu:4225`). Read only, except: at 12 GB and on the whole card `STAGE=4` takes its 128 MB of
   page-locked buffers and prints its line (in the logs) although every expert in RAM is page-locked there (with the
   whole card's experts locked by layers the timer says `0.00 GB staged`).
4. **The staging buffers are freed without waiting for the copy queue** (`nc_prefill.inc:351` to `358`, called before
   `cudaStreamDestroy(ncp_copy)` at `445`). The threads are joined first. Only reachable when a prompt fails midway and
   the model is unloaded at once; the old `h_fetch` has the same exposure. Read only.
5. **A RAM pool's locked pieces stay locked when the pool does not start** (`load.cpp`, the pieces are pushed to `wbufs_`
   before `pool->start`): held until unload, no loss after. Read only.
6. **When the prompt reader's memory is refused, the BF16 rows and the tiles stay on the card** until unload
   (`q4x_engine.cu:4525` to `4531`), about 6 and 52 MB. Read only.

Checked and sound: `bf_wi` is freed in `~Impl` (`q4x_engine.cu:5082`) and the BF16 switch now says why it is not used
(`3072` to `3092`); a refused page-lock falls to plain RAM without being counted as locked (`tmem.cpp`, `kind_alloc`); a
staging thread never waits for a buffer (never more threads than buffers) and each buffer waits for its own last copy
before it is refilled; threads are joined at unload; the default path differs only by a counter and a registry of
page-locked pieces.

## Would I turn each on by default, from this evidence?

| Switch | Passed here | On by default? |
|---|---|---|
| `TIERLM_Q4X_PREFILL_BF16=1` | with the other three: right at 118 + 31 lengths, three card sizes; no leak; server at 8 GB | **Yes, for RTX 50 with Qwen4**, with the other three, after Chad's own test. It has its own earlier check too (`check-mixers`) |
| `TIERLM_Q4X_PREFILL_ATTN2=2` | the same, never alone here | **Yes, with the others, Qwen4 on RTX 50**; fix or guard item 2 above before any other model shape takes it |
| `TIERLM_Q4X_PREFILL_GDN2=1` | the same, never alone here | **Yes, with the others, Qwen4 on RTX 50.** Not for Qwen3.6, Flash-Next or Qwen3-Next yet: never run there |
| `TIERLM_Q4X_PREFILL_I8=2` | the same, never alone here | **Yes, with the others, Qwen4 on RTX 50.** Other models: by the integrator's own runs, not mine |
| `TIERLM_PIN_PARTS=1` | 8 GB: same bytes, 1.84 times as fast alone, RAM the same, refusal handled, no leak | **Yes for NVIDIA cards whose experts spill to RAM**, fixed experts. Not for a RAM pool from this check: no pool was run here |
| `TIERLM_Q4X_PREFILL_STAGE=4` | only together with `PIN_PARTS` | **Only together with `PIN_PARTS`, and only where something is left unlocked**: as built it takes 128 MB of page-locked RAM on every card with experts in RAM, used or not. Its own worth was not measured here (the builder: 2 to 3% at 8 GB) |

For all six: the evidence is one model, one card, a quick build, the test tools and the API. RTX 20 to 40, the 5090, AMD,
the release build and the chat page have none. The one open question that touches the defaults is the 4,106-token length.

## Not run, and why

- **Dropped when the scope was cut:** Qwen3.6-35B-A3B, Llama 3.2 3B, Qwen3.8-9B (no other model ran at all); replies after
  a prompt, off against on (8 GB and whole card); the whole-card server chats and 67,000-token prompts with all six (8 GB
  only); more lengths around 77,200 and their references; three starts each for the 4,106-token length; pictures in a
  chat (the test is written, part P of `chat.py`, never run); 65,536-token speed.
- Each switch alone. A RAM pool or the SSD tier for experts. q8_0 context memory. 256K. More than two connections.
- A rebuild: forbidden (another agent owned `build-dev`), so whether `final\bin` is exactly `7c5983b` rests on the
  coordinator's word, and the kernels' own tests were not run.
- The 5090, RTX 20 to 40, AMD, the release build, the chat page.

## Slips of mine

- One of my turns on the card (the 118 lengths four times at 8 GB) took 19 minutes, over the quarter of an hour agreed.
- A job bundled from two (`J1`) ran the second in the first one's settings: four more timing runs at 12 GB instead of the
  accuracy files (`d12x-*.err`; their speeds agree with the table). Run again properly in the next turn.
- I stopped and restarted my own waiting queue four times to reorder it; a job in progress was always left to finish, and
  one job at a time held the card throughout.

## Files

Scripts: `lock.sh NAME CMD...` (the card's lock, asked once a second), `q.sh NAME JOB...`, `chain.sh`, `after.sh` (queues),
`jobs.sh` (every job as it ran, and those written and not run), `run.sh TAG [ENV=V...]` (one load of `tierlm-logits`),
`srv.sh TAG leak|chat [ENV=V...]`, `chat.py` and `leak.py` (the earlier checker's, with a VRAM limit, free RAM and a picture
part added), `times.py`, `pair.py`, `worst.py`, `kl.py`, `ram.py`, `ramsum.py`.
Logs in `logs/`: `q-*.log` (when each job ran), `j-*.out` (each job's summary), `*.err` (the programs' own logs, with the
free-RAM line at the end; the stage-timer lines are cut from the two refusal runs), `l-*.txt` (the next word's chances),
`srv-*.txt` (the server tests' output) and `server-log-*.txt` (the servers' own logs).
