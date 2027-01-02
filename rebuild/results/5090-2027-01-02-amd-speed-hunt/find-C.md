# Finder C: models bigger than the card, while replies are written (AMD)

Read and reasoned only; nothing built, run on a card or changed (one existing `.obj` was copied to a scratch folder and disassembled). Paths are in `C:/dev/tierlm-rebuild` unless named. "ROCm" = `C:/dev/rocm-read/projects/clr` (newer than the installed SDK).

**Two yardsticks used below**
- *What a RAM pick costs.* **Measured** (RTX 5080, AMD's choices, normal use, experts moving): straight-line fits over the `[ram experts]` lines of 4 logs give 0.016 to 0.018 ms of card wait a RAM pick, near 0 at none
  (`rebuild/results/5080-2026-12-31-amd-experts/raw/prof.txt`, `real.txt`; `5080-2027-01-01-amd-pass/raw/p128-lines.txt`, `p256-lines.txt`). **Worked out:** a check of 5 tokens makes 5 x 8 x 40 = 1,600 picks, so **1 point of VRAM share = 16 picks = about 0.26 ms a check**.
  90% to 94.5%: about 1.2 ms. A faster card hides less of the wait, a 7800X3D on 6 threads is a little slower than the 9800X3D on 8: if anything more on the RX 9070.
- *What room buys.* Keyhole, measured by them on one kept text: 5,410 experts in VRAM, 7.1% of picks from RAM; 3,955: 12.4% (`C:/dev/keyhole-read/results/writing.md:130-135`). So about 0.36 points per 100 experts. An IQ4_XS expert is 1.59 MiB (worked out: 3 x 2048 x 512 x 4.25 bits).

**So this part cannot explain 27 or 69 ms a check.** All of it together is about 1.5 to 3 ms of an 11 ms target. It matters for the last stretch to 300 tok/s, not for the first.

## C1. After a longer prompt the prompt reader's VRAM probably never looks free again on AMD, so it isn't lent back to experts
- **Where:** `src/model_lend.cpp` `prompt_mem_give` (unmaps, then `lend_full_ = false`), `lend_fill` (room = `dev_memory` free less the margin); `src/tmem.cpp:393` (free = Windows' budget less what we hold).
  ROCm `rocclr/device/pal/palresource.cpp:2326-2381`: freed memory is **kept** in a cache, up to an eighth of the card (`palsettings.cpp:316-334`; 2 GB on 16 GB); pieces under 4 MB come out of 64 MB chunks given back only when a whole chunk is empty (`2285-2316`).
  Windows goes on counting all of that as ours.
- **Measured:** built-in Radeon (`results/5080-2027-01-01-amd-rocm-read/raw/igpu-mem-first-program.txt`): 2,048 MB taken and given back with `hipFree`; Windows still says 2,276 MB held, and the driver's own figure says 10,088 MB free against 12,154 at the start. Neither figure shows it as free.
  **Fits with it:** tonight `q4-xl`: "this prompt is read 2048 tokens at once, not 4096 (the card has no room for more now)". That line is in no NVIDIA log in `rebuild/results`. VRAM share from the first reply to the one after the long prompt: q4-xl 79 to 66%, qwen36 87 to 74% (other text too, so weak).
- **Who:** AMD, spilling MoE files with a lent prompt reader (`prompt_lend_`: Qwen4, Qwen3.6, not NemoChonk, Nemotron, DeepSeek V4 or Inkling), replies after any prompt over 64 tokens. Test 6 choices 1 to 4 and defaults. Choice 5 goes by the driver's figure, which was wrong too in the measurement.
- **Size, worked out:** 944 to 1,490 MB not lent = 590 to 930 experts = 2 to 3.3 points = **0.5 to 0.9 ms a check**. Long prompts can also fall to smaller pieces.
- **Change:** set `GPU_MAX_RESOURCE_CACHE_SIZE` (MB; the name is in the installed `amdhip64_7.dll`) to something small before main, beside `GPU_CP_DMA_COPY_SIZE` in `engine/core/backend_gpu.cu:46-60`, with a `TIERLM_` switch. Second half: lend in pieces of 4 MB or more, so they don't share chunks; or keep the unmapped pieces ourselves and count them as room.
- **Risk to text:** none (where memory lies). Risk: slower give and take at each prompt.
- **Prove on the built-in Radeon:** (a) `mem.exe 1024` with and without `GPU_MAX_RESOURCE_CACHE_SIZE=16`: what Windows says is held after giving back. (b) the same for mapped memory (`hipMemCreate`/`Unmap`): **not measured by anyone, this is the weak link.** (c) Qwen4 Q4_K_XL, short, long, short prompt, `TIERLM_LEND_LOG=1`: lent experts before and after the long prompt.

## C2. VRAM experts change too slowly: our time limit for moves binds already on NVIDIA, and a move costs AMD a fixed 0.57 ms on top of its bytes
- **Where:** `src/model/live.cpp:70` (moves may take 8% of a step, `TIERLM_LIVE_SHARE`), `:274-287`. Each move writes 4 to 6 single numbers to the card from `map_stage_`, a plain `std::vector`, with `tmem::write_async`. That goes to `backend_gpu.cu`'s `copy`, **not** through the page-locked ring of test 6
  (`r_copy_staged` lives only in `q4x_engine.cu:150`). On Windows such a copy waits for the card (ROCm `hipamd/src/hip_memory.cpp:774-777`, `flags.hpp:176`).
  These three card maps (`map_hot_g`, `hot_bias_g`, `hot_mask_g`) are **read by no kernel any more**: outside load, moves and lending they appear only in a null test, `src/model/state.cpp:458`. The engine has its own `slot_of`.
- **Measured tonight, all 12 spilling models that moved experts** (the "moved into VRAM" lines): cost = **0.57 ms a move + 0.105 ms a MB** (23 replies, weighted by moves; 3.4 MB: 0.89 to 0.97 ms, 25 MB: 3.0 to 3.3). Part of the 0.57 is copying experts back to RAM that isn't page-locked (built-in graphics never lock it, `load.cpp:2470`); a 9070 PC with locked RAM has less.
  **Measured on the 5080** (`5080-2026-12-31-give-back/raw/runs.txt:4,79`): 3,373 moves in 800 ms over about 720 checks = 4.7 a check at 0.24 ms = 7.6% of a 14.65 ms check. The limit is what stops it.
- **Worked out for an 11 ms round, IQ4_XS (3.2 MB both ways):** 0.88 ms allowed / 0.91 ms a move = **about 1 move a check**; with locked RAM and PCIe 5, a guess of 1.2 to 2.4. The faster the round gets, the fewer moves it gets.
- **Keyhole:** up to 8 a pass, arriving late, by the card's copy engine, packed in the processor's gaps (`docs/architecture.md:203-231`, `engine/src/qwen4/moves.rs`). Its own test, 2 a step at once against 8 late: RAM's share 11.9 to 8.0% with 5,388 experts, 20.1 to 13.4% with 3,955 (`results/writing.md:144-148`); 16 gave nothing more.
- **Size, worked out:** 2 to 4 points = **0.5 to 1 ms a check** on the RX 9070, all spilling MoE files. This is also the likeliest reason for 90 against 94 to 95%.
- **Change, in order:** (1) don't write the three dead maps (all cards; saves 4 to 6 waits a move); (2) a floor for the allowance (say 4 moves a check while they fit in the guess) under a switch; (3) moves that land a check later, so the next check never waits.
- **Risk to text:** (1) none if they are truly unread, check with a build that leaves them out. (2), (3) move where an expert is computed: same as today's moves. (3) needs care: an expert's RAM copy must stay valid until the VRAM one is used (the lost-expert fault of Dec 27).
- **Prove on the built-in Radeon:** the "moved into VRAM" line before and after (1): ms a move should fall by 0.2 ms or more. Share against moves: 5080, `TIERLM_LIVE_SHARE=0.08/0.16/0.30`, same learned experts, in turns (runs today, no code).
- **Against it:** Keyhole's gain in tok/s from 2 to 8 was 5 to 11% in some texts, nothing in one drawn text. Moves run beside the guess; more of them may outlast it and lengthen the round (Keyhole read about 0.09 ms of pass a move).

## C3. Lending after a prompt: up to 120 waited-for map writes a step
- **Where:** `src/model_lend.cpp:30-48` `lend_maps`, called for every layer touched (`:260`): three whole maps to the card, each `card_copy` = copy **and** wait (`src/tmem.cpp:86`). 48 experts a step touch up to 40 layers.
- **Size, worked out:** one launch and a wait is 33 us on the built-in Radeon (measured, `igpu-probe.txt` F). 120 x 0.033 = **at least 4 ms a step**; 590 to 930 experts lent again take 12 to 19 steps: **50 to 75 ms after every longer prompt**, about 50 steps (0.2 s) after a load. A 1,000-token reply at 300 tok/s is 3.3 s, so 2 to 6% of it.
- **Who:** AMD most; all cards a little. Choice 1 and defaults. **Change:** the same dead maps as C2 (1): don't write them. **Risk to text:** as C2 (1). **Prove:** built-in Radeon, time `lend_fill` for the first 50 checks with `TIERLM_LEND_LOG=1`.
- Hidden today by C1: if memory isn't lent again, this cost doesn't occur. Fix both together.

## C4. The kernel that adds the processor's answers waits for each read on AMD: the "eight reads at once" doesn't happen there
- **Where:** `engine/kernels/mailbox.cuh:321-352`: `const volatile float * at ... v[q] = *at`. AMD's compiler waits after every volatile read.
- **Seen in the gfx1201 machine code** (from `build-check-amd-app/.../q4x_engine.cu.obj`, `k_mbx_combine<128>`): eight times `flat_load_b32 ... scope:SCOPE_SYS` followed at once by `s_wait_loadcnt 0x0`, each behind another wait for `where`. It hits VRAM picks as well as RAM ones.
- **Who:** all AMD, all spilling MoE files that use this kernel, choice 1 and defaults. With 5 tokens a block does 2 rounds of 8: 16 trips one after another instead of 2.
- **Size:** at a **guessed** 0.3 to 0.8 us a trip, 4 to 11 us a layer, 35 layers: **0.1 to 0.4 ms a check**. (On the 5080 reading ahead gained 0 to 0.2 ms, measured.)
- **Change:** on AMD read with a relaxed atomic at system scope (`__scoped_atomic_load_n`, `__MEMORY_SCOPE_SYSTEM`): past the caches, without the wait. Read `where` and the weights of all eight first. In the wait loop each look reads `done`, then `failed`, then asks the clock:
  default `TIERLM_MBX_CLOCK=32` on AMD (only choice 3 has it) saves about one trip a look, a few hundredths of a ms a check.
- **Risk to text:** low; the sum's order stays. **Prove:** machine code first (no wait between the eight); right text with experts in RAM on the built-in Radeon; the time only on an RX 9070 (`reads and adds` in `[ram experts]`, `TIERLM_Q4X_GAPS=1`).
- **For finder B:** the same `volatile` pattern is in `experts.cuh:150`, `gdn.cuh:182,291`, `router.cuh:85,173`, `router_plan.cuh:52`, `wexp_pipe.cuh:595`.

## C5. After moves, the host waits for the card once for every layer that changed, between guess and check
- **Where:** `engine_ramx_sync` (`src/model_engine.cpp:2778`) calls `set_slot_of` a layer at a time; each ends in `r_sync` (`engine/families/qwen4exp/q4x_engine.cu:5362-5376`).
- **Size, worked out:** 2 to 5 layers x 33 us (built-in Radeon, one wait) = **0.07 to 0.17 ms a check**, on the critical path; up to 40 x 33 us = 1.3 ms in the steps that lend.
- **Who:** AMD; NVIDIA 9 to 16 us each. **Change:** one call for all layers, no wait at all where the copies go through the staged ring (same stream as the check, so in order). **Risk to text:** a check must not start before its map: the same stream guarantees it; `so_host` and `ram_index` must change before the worker is armed, as now.
- **Prove:** built-in Radeon, `gap_tick("window: moved experts")`.

## C6. 1.1 GB kept free where Keyhole keeps 0.5 to 0.6
- **Where:** `src/model/load.cpp:333-337`, `:3769`. Keyhole: 0.5 GB by itself, 0.6 GB from its app (`docs/architecture.md:52-58`, `docs/app.md:615`). About 500 MB = 310 experts = 1.1 points = **about 0.3 ms a check**.
- **Against it:** the 5080 showed no measurable cost for 1.1 GB against 512 MB, and going over the edge costs far more. Don't touch before an RX 9070 has shown that the cure works; then try `TIERLM_APPS_MB=700` with `TIERLM_LEND_MARGIN_MB=700` (no code). Provable only on an RX 9070.

## C7. The n-gram rows are read from the SSD before the check, with nothing beside them (can't be sized)
- `q4x_engine.cu:757` turns `LATE_PLE` off on AMD; then the anchor's rows aren't read during the guess either (`src/model_engine.cpp:2906`), though that needs nothing from the card. **Measured** on the 5080 with AMD's choices: 1.05 to 1.35 ms a check.
- But NVIDIA's late rows showed no gain there (the wait moved into the check, 2.9 ms). So at most part of that 1 ms. First step without any kernel: read the anchor's rows during the guess on AMD too, and use them in the early path. Keyhole's drive part is 0.2 ms a token, about the same as ours a check.

## Looked at and found fine
- **Mailbox memory:** `hipHostMalloc` gives ordinary memory the processor caches (`GartCacheable`, ROCm `paldevice.cpp:1582`, `palresource.cpp:466`), not the slow write-combined kind. The card reads it past its caches, as it must.
- **Post's order:** data, system fence, then `posted` (machine code read). The worker spins on `posted`; nothing AMD-specific on its side. The sleep between looks is 128 clocks, about 0.05 us.
- **Moves' queue:** a stream of their own (`gpus_[0]`), beside the guess. With test 6's `GPU_CP_DMA_COPY_SIZE=1024` an IQ4_XS expert's parts (0.53 MiB) no longer use the second copy engine but that stream's own list. Tonight's fit shows no step between parts under and over 1 MB, so no loss seen; on a PCIe card it is open.
- **`TIERLM_RAMX_SHARE`** (the card fetches RAM experts itself): already tried, no gain in normal use.
- **Which experts are kept:** our rule (fading use, half in 23 tokens, lead 1.3x + 0.5) is close to Keyhole's (half in 32, lead 2). Keyhole's own replays found cleverer rules worth little; its foresight idea is a recorder, not a speed-up. The number of moves and the room are what differ.
- **SSD reads:** with IQ4_XS and 32 GB nothing but the n-gram table should come from the drive.

## Could not settle
- Whether the system fences in `k_mbx_post` and `k_mbx_combine` (one in every block, `global_inv scope:SCOPE_SYS`) empty the card's second-level cache of the next layer's data. If so it costs every split layer something. Only an RX 9070 can tell.
- The RX 9070 PC's real share of VRAM work, moves a check and card waits: no log exists. First thing to read from a test 6 log: `[ram experts]`, "VRAM experts did", "VRAM lent".
- Whether that PC's RAM experts are page-locked (needs 8 GB to spare, `load.cpp:2469`). If not, every move also waits for its copies back to RAM.
- Tonight q4-xl's guesses took 77 to 106 ms against 40 to 42 for a Qwen4 file all in VRAM; its moves account for about 7 ms of that. C3 may be some of the rest. Not explained.
