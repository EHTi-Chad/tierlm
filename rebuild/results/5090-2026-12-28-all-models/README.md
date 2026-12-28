# Faster prompts and replies for every family, RTX 5090, Dec 28, 2026, night

Claude's measurements, not confirmed by Chad. RTX 5090, Ryzen 9 9950X3D, 64 GB RAM. Chad: "core changes to the engine so overall all the models are faster". Found by four reading agents (`rebuild/plan/basalt-agents.md`), each change reviewed by another.
Quick build unless said. The independent test of every model on `G:` is in section "Every model" below; it was made with a full build.

## 1. Dense weights unpacked once a prompt piece (`engine/kernels/gemm_u8.cuh`; `TIERLM_Q4X_PREFILL_UNPACK=0`: off)
Only Q8_0 had the streamed prompt kernel; every other type was unpacked again for every 64 tokens. Now a slice is unpacked once (up to 65 MB on the card) and streamed the same way. From 192 tokens on (`TIERLM_Q4X_UNPACK_MIN`).
**The same bits:** the likeliest 100 words at 8 prompt lengths (130 to 6,000) equal to the last digit, off and on, in all four. tok/s, 16K context, f16, the second repeat (`u8.sh`), before that lower limit:
| | 128 tokens | 256 | 512 | 2,048 | 8,192 |
|---|---|---|---|---|---|
| Qwen3.8-27B Q6_K, off / on | 838 / 895 | 991 / 1,681 | 1,029 / 2,443 | 1,020 / **3,282** | 1,010 / 3,185 |
| Qwen2.5-Coder-14B Q6_K | 1,617 / 1,492 | 1,884 / 2,834 | 1,940 / 4,688 | 1,886 / **6,145** | 1,830 / 5,546 |
| Gemma 3 12B Q4_K_M | 2,180 / 1,915 | 2,973 / 3,370 | 3,378 / 5,904 | 3,375 / **8,510** | 3,329 / 8,213 |
| Qwen3.6-35B-A3B Q4_K_M | 2,384 / 2,534 | 3,814 / 4,250 | 5,474 / 6,384 | 9,671 / **13,142** | 9,379 / 12,606 |

## 2. NVFP4 experts of a prompt: each input as two 4-bit numbers (`gemm_nv4.cu`; `TIERLM_Q4X_PREFILL_NV4=0`: off; RTX 50; not Inkling 2)
One 4-bit number was too coarse (Dec 25). The second holds what the first one's rounding left. The kernel alone (`nv4-kernel.txt`): all 36 sums right; inputs' error 9%, 0.9%, 0.08% with 1, 2, 3 numbers.
Qwen4 NVFP4, 256K, f16, all in VRAM, no drafter, 4,096 / 16,384 tokens (`terms.sh`): f16 kernel 16,160 / 15,650; two 17,290 / 16,725 (**+7%**); three 16,500 / 15,970; one 17,725 / 17,125.
49 prompt lengths against word by word, mean KL: f16 0.0146, one 0.0304, **two 0.0090** (nearer at 27 of 49), three 0.0105.

## 3. The norm before every step of a reply, one-stream families (`k_norm_wide`; `TIERLM_Q4X_NORM_WIDE=0`: off)
1,024 threads that read each number once, not 256 that read it twice. The square sum adds up in another order, so the text differs. 128K, f16, greedy, no guessing, 700 tokens, two starts each in turns (`rep.py`), tok/s:
Qwen3.6-35B-A3B Q4_K_M 279.4 / 310.5 (**+11%**), gpt-oss-20b 278.0 / 304.1 (**+9%**), Qwen2.5-Coder-14B Q6_K 102.3 / 112.7 (**+10%**).

## 4. An 8 GB card: every layer shares its experts again (`src/core/placement.cpp`, `load.cpp`; `TIERLM_HOT_EVEN=0`: off)
Why: `5090-2026-12-27-full-build`. The 5090 held to 7,600 MB, Qwen4 UD-IQ3_XXS, 128K, q8_0, experts following (`lap2.sh`; full build), two C++ replies a start, tok/s: learned experts 221 223 / 235 230 (0.9.14: 204 224 / 226 236; before the fix 165 to 181); none learned 234 241 / 220 242.
All 40 layers share experts; a 9,253-token prompt 3,780 to 4,561 tok/s (0.9.14: 3,088, 3,094), its code found. At f16: 220 235 (0.9.14 refused that load on this made-up card). The page's share now counts every layer: 66 to 73%.

## Where a long prompt's time goes now (Qwen4 NVFP4, a piece of 4,096 deep in the prompt, timer on, before 1 and 2): about 250 ms
Experts 64, mixers 54, dense products 48, DeltaNet's other steps 34, sparse attention 28, shared expert and sum 13, the rest 14. Fused experts (`PREFILL_FUSE=1`) 2% slower, tiles of 64 5% slower, pieces of 8,192 3% faster (not tried in a chat here).

## Every model, the four changes off against on (another agent, 1:29 to 7:52 AM; scripts in `tester/`)
Full build, 128K, f16, no guessing, 800-token replies; off = all four switches 0. x2: two pairs in turns, averaged; the others one pair. Answers 4 of 4 and both hidden codes in every model both ways, but Moonlight (17 x 23 wrong both ways; 8K, no long prompts).
| Model | Code | Prompt of 9,900 | Prompt of 35,700 |
|---|---|---|---|
| Qwen3.6-35B Q4_K_M x2 | 279 to 310 | 8,963 to 11,891 | 7,968 to 10,213 |
| Qwen4 NVFP4 x2 | 245 to 246 | 14,490 to 15,423 | 14,412 to 15,336 |
| Qwen4 UD-IQ3_XXS | 233 to 233 | 8,422 to 10,454 | 8,438 to 10,491 |
| Qwen4 IQ3_S | 251 to 252 | 8,097 to 10,495 | 8,140 to 10,562 |
| Qwen4 UD-Q4_K_XL | 214 to 214 | 10,071 to 10,060 | 10,159 to 10,157 |
| Qwen4 UD-Q8_K_XL x2 | 178 to 177 | 7,898 to 7,926 | 10,543 to 10,566 |
| Qwen3.8-27B Q6_K x2 | 60.2 to 65.1 | 999 to 3,062 | 975 to 2,827 |
| Qwen3.8-27B Q3_K_S | 73.1 to 80.2 | 984 to 2,819 | 961 to 2,628 |
| Qwen3.8-27B UD-Q8_K_L | 50.0 to 53.1 | 2,813 to 3,779 | 2,600 to 3,404 |
| Qwen2.5-Coder-14B Q6_K x2 | 102 to 113 | 1,805 to 5,307 | 1,744 to 4,109 |
| Gemma 3 12B x2 | 144 to 144 | 3,306 to 8,138 | 3,185 to 7,429 |
| gpt-oss-20b x2 | 277 to 303 | 1,387 to 1,423 | 789 to 800 |
| gpt-oss-120b x2 | 72.9 to 75.9 | 227 to 223 | 274 to 275 |
| Moonlight, 8K | 309 to 333 | 512 tokens: 8,475 to 9,607 | |
| Bolt | 151 to 151 | 4,000 to 4,693 | 3,909 to 4,557 |
| Gemma 4 26B, E4B | 217 to 218, 234 to 233 | 1,139 to 1,140, 1,352 to 1,354 | 773 to 774, 832 to 832 |
| Inkling 2 | 111 to 112 | 3,700 to 3,697 | 2,451 to 2,452 |
| SenseNova Q8_0 | 84.1 to 85.1 | 6,991 to 6,990 | 6,180 to 6,182 |
| NemoChonk x2 | 93.5 to 92.8 | 2,466 to 2,457 | 2,333 to 2,328 |
| Flash-Next Q4_K_M x2 | 47.8 to 47.3 | 550 to 578 | 706 to 763 |
| DeepSeek V4 | 14.4 to 14.5 | 82 to 82 | 93 to 93 |

With guessing on (sampled, so a few per cent either way is luck): Nemotron Super 50.5 to 52.2, its prompts 1,608 to 1,873 and 1,694 to 1,993. Slower only with guessing: UD-Q4_K_XL code 437 to 383, Q3_K_S essay 99 to 91, NemoChonk code 107 to 101; without guessing the same files are within about 1% or faster.
**Exactness:** against saved exact answers, on is a little nearer in some models and a little further in others (mean KL within 0.004 of off, but Gemma 4 26B's short text, 0.384 to 0.329). The unpacking alone: the same bytes in all nine models tried. NVFP4 prompts, 49 lengths against word by word: 0.0144 to 0.0088, nearer at 27 of 49: no worse; better isn't shown.

## Three faults found, and what was done
**1. Nemotron Super didn't load in 7 of 18 starts, whatever the switches.** Windows promises programs RAM and page file together. The card's memory counts (77 GB promised to a server with 48 GB in RAM and 29 on the card). A refused request for pinned RAM stays counted until the program ends (about 42 GB), so the retries failed too. Windows takes a grown page file back about 20 s after it is free (`shrink.py`).
Now: room is asked for first, nothing is pinned that can't be promised, and a page file that can't grow means less in RAM and more from the drive. `TIERLM_COMMIT_AHEAD=0`: as before.
With 6 GB held by another program (`hold.py`, `pin.py`; one run each): before, refused after 191 s; now 70 s, a 9,855-token prompt at 1,981 tok/s; page file not allowed to grow: 89 s, 1,001 tok/s, part of it from the drive.

**2. Qwen3.8-Flash-Next UD-IQ3_XXS loaded and never replied, in the released 0.9.14 too** (seen with its own program). Its mixers' inject rows are F32 beside Q8_0 down rows; the prompt reader, on for IQ3 files since `932bde44`, had only been tried with Qwen4, whose rows are joined. The error was thrown away at load. Now the inject rows are worked out whole, and such an error stops the load and says why.
4 of 4 questions, both codes, code 90 tok/s, prompts of 9,866 and 35,689 tokens at 2,231 and 2,796 tok/s (176 and 192 at 16 tokens at a time). Against word by word, 47 lengths of 50 to 1,200 tokens (`iq3-cmp.py`), mean KL / worst / same first word: 0.042 / 0.47 / 44; 16 at a time 0.011 / 0.13 / 43; the Q4_K_M file, which never had the fault, 0.117 / 1.15 / 39. **Open:** reading at once is further from word by word than 16 at a time in this model, and there is no exact answer for it.

**3. The 8 GB rule (`TIERLM_HOT_EVEN`) made two files slower:** held to 8,000 MB, DFlash 4, code: NVFP4 164 to 116, UD-Q4_K_XL 156 to 109, UD-IQ3_XXS 129 to 192. It kept so much for the prompt reader that 3 (NVFP4) and 12 of 40 layers had an expert in VRAM. New rule: as much is kept as leaves at most a quarter of the layers without. **Timed below: still slower with two of the three.**

A reviewing agent read the three fixes: no way to wrong text; four gaps in rare cases (almost no room in the promise, layers already on the drive, a last retry that changed nothing, the off switch), closed. Known and left: a practice prompt that runs out of memory at load gets no second try. Both compile checks pass on the final code.

## The last build, Dec 28, 10:20 to 10:40 AM (`final.sh`, `final.txt`; full build of `73991d3c`)
**The 8 GB rule:** the 5090 held to 8,000 MB, 128K, f16, DFlash 4, experts following, sampled 800-token replies; off, on, on, off, the average of two each, tok/s off / on:
| Qwen4 file | Code | Essay | Code after two long prompts | Prompt of 9,877 | Layers with an expert in VRAM at load |
|---|---|---|---|---|---|
| NVFP4 | 164.6 / 144.5 (**-12%**) | 116.3 / 103.0 (-11%) | 175.8 / 150.6 (-14%) | 4,454 / 4,517 | 40 / 30 |
| UD-Q4_K_XL | 144.3 / 137.8 (**-5%**) | 107.2 / 96.4 (-10%) | 148.1 / 140.2 (-5%) | 3,842 / 3,883 | 40 / 34 |
| UD-IQ3_XXS | 129.9 / 198.1 (**+53%**) | 99.9 / 127.8 (+28%) | 139.5 / 191.7 (+37%) | 5,219 / 4,919 (-6%) | 4 / 36 |

**Read from the logs:** with the rule on, NVFP4 and Q4_K_XL keep 1,688 MB for the prompt reader (off: 1,356), which costs 10 and 6 layers their experts and doesn't make prompts faster. **Next try (done, below):** let the rule keep no more than leaves every layer its experts (`most_bare = least` in `load.cpp`, no quarter); it should give those two files their speed back. Answers 4 of 4 and both codes in all 12 loads.

**Nemotron Super, 6 GB held by another program, one run each:** loads in 70 s, a 9,855-token prompt at 1,977 tok/s; page file not asked for more (`TIERLM_COMMIT_AHEAD=2`): 93 s, 923 tok/s. The sum right both times. **Flash-Next UD-IQ3_XXS:** 4 of 4, both codes, code 93.8, essay 63.0, code after the long prompts 87.1 tok/s, prompts 2,243 and 2,803.

## The 8 GB rule, third version: no layer loses its experts for the prompt reader (`most_bare = least`), Dec 28, 10:45 to 11:30 AM
Full build, the same settings (5090 held to 8,000 MB, 128K, f16, DFlash 4, experts following, sampled). Answers 4 of 4 and both codes in all 24 loads.
**Off, on, on, off (`new.txt`; `ev8n.sh` is `ev8f.sh` with another folder), averages of two, off / on:** UD-IQ3_XXS code 134.6 / 212.6, essay 99.5 / 138.2, after two long prompts 137.1 / 221.2; its prompts of 9,877 and 35,700 tokens 6% and 2% slower. NVFP4 159.5 / 167.9, 111.8 / 107.8, 161.2 / 177.4 and UD-Q4_K_XL 145.9 / 144.1, 102.9 / 101.2, 149.4 / 151.4: both load the same split with the rule on as off (403 and 394 experts, 40 layers), so those differences are luck.
**0.9.14 against this build (`v14.sh`, `v14.txt`), old new new old, averages of two:**
| Qwen4 file | Code | Essay | Code after two long prompts | Prompt of 9,877 | Prompt of 35,700 |
|---|---|---|---|---|---|
| UD-IQ3_XXS | 126.0 / 211.2 (**+68%**) | 97.9 / 136.0 (+39%) | 131.0 / 203.9 (+56%) | 3,447 / 4,862 | 3,444 / 5,297 |
| NVFP4 | 166.3 / 170.6 | 115.7 / 111.9 | 165.6 / 168.6 | 3,296 / 4,461 | 3,433 / 4,849 |
| UD-Q4_K_XL | 144.3 / 149.9 | 103.2 / 98.3 | 151.5 / 149.9 | 2,956 / 3,844 | 3,074 / 4,145 |

**The two lower essays repeated (`ess.py`, `ess.txt`; 12 replies of 600 tokens a build, old new new old):** NVFP4 essay 150.1 / 152.6 (+1.7%, standard error 1.4), code 161.1 / 163.8 (+1.7%, 1.5); UD-Q4_K_XL essay 138.9 / 140.5 (+1.1%, 1.4), code 141.6 / 146.0 (+3.1%, 2.1). Not slower.
Not tested: chats past 36,000 tokens at 8 GB (more fixed experts may send long chats to the slow reader sooner), a real 8 GB card, q8_0 and q4_0 with this version, 12 and 16 GB cards.
