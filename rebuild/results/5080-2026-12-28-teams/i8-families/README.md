# Part 5: the whole-number prompt kernel (`gemm_i8.cuh`) with the other families. RTX 5080 PC, Dec 28 to 29, 2026 (night)

A tester's run; no engine code changed. RTX 5080 (16 GB), Ryzen 7 9800X3D, 31 GB RAM. Claude's measurements, not confirmed by Chad. Nothing here ran on the 5090, on an older card, on AMD, or in the server.
Settings everywhere: 128K context (Qwen3-4B: its own 40,960), f16 context memory, no guessing (`TIERLM_MTP=0 TIERLM_DFLASH=0 TIERLM_SPEC_OFF=1`), `tierlm-logits` only, greedy.
Off is `TIERLM_Q4X_PREFILL_I8=0`, on is `=1`. Three other agents shared the card through `C:\dev\referee\card.lock`; every timing here was taken while this test held it.

## In short
| Model (file) | Kernel used? | Whole prompts, tok/s, off to on (2,048 / 8,192 / 16,384 tokens) | Distance from the exact answer, off to on (mean; 0 is exact) | First word as exact, off / on | Hidden codes, off / on | 800-token reply after a 16,384-token prompt, off / on |
|---|---|---|---|---|---|---|
| Llama 3.2 3B Q8_0 | yes | 17,183 to 23,662 (+38%) / 14,491 to 18,855 (+30%) / 11,923 to 14,750 (+24%) | 0.00018 to 0.00054 (3 times as far), 224 lengths | 221 / 221 of 224 | 6 / 6 of 6 | 96.2 / 96.2 tok/s |
| Qwen3-4B Q8_0 (40K) | yes | 13,151 to 17,687 (+35%) / 10,626 to 13,424 (+26%) / 8,400 to 10,081 (+20%) | 0.00039 to 0.00126 (3 times), 224 lengths | 224 / 222 of 224 | 6 / 6 of 6 | 74.0 / 73.9 |
| Gemma 3 4B Q8_0 | yes | 15,927 to 22,060 (+39%) / 15,329 to 20,767 (+36%) / 14,727 to 19,537 (+33%) | 0.00100 to 0.00222 (2.2 times), 224 lengths | 218 / 218 of 224 | 6 / 6 of 6 | 132.1 / 132.3 |
| Qwen3.8-9B Q8_0 | yes | 7,661 to 10,704 (+40%) / 7,377 to 10,181 (+38%) / 7,025 to 9,526 (+36%) | 0.00088 to 0.00240 (2.7 times), 170 lengths | 169 / 168 of 170 | 6 / 6 of 6 | 77.9 / 77.8 |
| Qwen3.6-35B-A3B Q6_K (28.5 GB: 17.6 GB of it in RAM) | yes, for the dense parts | 1,910 to 1,939 (+1.5%) / 1,863 to 1,952 (+5%) / 1,832 to 1,881 (+3%): inside the spread of single reads | 0.0033 to 0.0069 (2 times; +0.0036, standard error 0.0022; one length at 0.195; medians 0.0018 to 0.0026), 86 lengths | 85 / 84 of 86 | 4 / 4 of 4 | 59.5 / 59.4 |
| GLM-4.7-Flash Q4_K_M | **not run** | the quick build refuses the file: "shared gate: weight type Q5_K isn't read by the engine" (it has Q8_0, MXFP4, NVFP4, Q4_K, Q5_1, Q6_K only) | | | | |

**What it means.** The kernel runs in every family tried and none gave a wrong hidden code or broken text. Dense models that are all on the card read prompts 20 to 40% faster, the same in every one of two starts and three reads
(spread under 1%). A model whose experts come from RAM gains 2 to 5%, which these runs can't tell from nothing: the experts' copies are 960 of its 1,080 ms a piece. Replies afterwards are as fast as before in all five.
**But it is less exact, and that is measured, not a guess:** with it the answer lies 2 to 3 times as far from the exact one as without, in all five models, nearer at only 24, 39, 30, 20 and 33 of 224, 224, 224, 170 and 86 lengths.
The distances stay small (0.0005 to 0.0024 for the dense models; this engine's other readers were accepted at 0.002 to 0.004 by `plain_ref`'s score), and the likeliest next word changed at about 1 length in 100
(2 more misses with Qwen3-4B, 1 more with Qwen3.8 and Qwen3.6, none more with Llama and Gemma 3), each time between two words the exact answer itself puts within a few points of each other.
As a yardstick: switching Llama's context memory from f16 to q8_0 moves it from 0.00018 to 0.00032; this kernel moves it to 0.00054. With Qwen3.8 q8_0 made no difference (0.00066) and the kernel 0.0024 to 0.0025.
With Qwen4 NVFP4 the first test (`5080-2026-12-28-prefill`) showed no loss: there the reader's own distance is 0.010, twenty times these, so the kernel's share disappears in it. Its files scored again with the measure used here: the same result (below).

## Things the owner of the code should know
1. **The program tested is `build-dev\tierlm-logits.exe` of Dec 28, 22:52, copied to `C:\dev\referee\i8-families\bin`. In it the kernel is ON when the switch isn't set, and off only with `=0`.** A load with no switch at all
   printed `engine: prompts: dense products in whole numbers` (Llama, Qwen3.6). The committed source (`ie && ie[0] == '1'`, file time 22:57) says off unless `=1`, so the source changed after this program was built. Every "off" here set `=0` and has no such line in its log.
   The kernel file itself (22:39) is older than the program. Whether anything else changed in those 5 minutes I can't see: one accuracy pair with a program built from the committed code would close that.
2. **`tierlm-server.exe` in `build-dev` (16:10) and every other server on this PC predate the kernel** (no `TIERLM_Q4X_PREFILL_I8` in them). So nothing ran in the server: no `long-chat.py`, no chat page, no pictures.
   Known answers were asked through `tierlm-logits` instead (`needle.py`).
3. **`plain_ref`'s score can go below 0** (it sums over the exact answer's 50 likeliest words and leaves the rest out), so over many lengths its mean partly cancels: for Llama it reads 0.00024 off and 0.00009 on, as if the kernel were nearer,
   while at 200 of 224 lengths the kernel is further. `kl.py` here adds "every other word" as a 51st bucket; that distance is never negative. Both are printed.
4. Proof that the kernel ran, for each family: the log line above, and the stage timer (`TIERLM_Q4X_PREFILL_PROF=2`): the dense stages drop, the others don't (tables below).
5. With the kernel 42 to 61 MB more of the card is taken at load (Llama 52, Qwen3-4B 55, Gemma 3 57, Qwen3.8 61, Qwen3.6 42). With Qwen3.6 it came out of the free memory left after the load (764 to 722 MB), and replies were the same speed.

## Right or not: each side against the exact answer
`plain_ref` (built from this commit's `rebuild/referee/plain_ref.cpp` into `bin`) worked the exact answer out on the processor for the first 3,100 tokens (Llama, Qwen3-4B, Gemma 3), 2,400 (Qwen3.8) and 1,300 (Qwen3.6) of
`w/text.txt`: this repo's own notes (`rebuild/MODELS.md` and others, real English; decoded from `C:\dev\referee\qsa\case.txt`), in each model's own tokenizer. Exact perplexity: 9.00, 7.52, 9.26, 5.11, 7.94: sane.
Each engine output: every 13th prompt length from 193 tokens (the kernel takes prompts from 192) in one load, `TIERLM_STEP_TOP=100`; the lengths past 2,048 are read as two pieces. Distance: `kl.py`.

| Model | Lengths | Off: mean / median / 9 in 10 under / worst | On: mean / median / 9 in 10 under / worst | On minus off (standard error) | On nearer at | `plain_ref`'s own mean, off / on |
|---|---|---|---|---|---|---|
| Llama 3.2 3B | 224, 193 to 3,092 | 0.00018 / 0.00012 / 0.00040 / 0.0018 | 0.00054 / 0.00035 / 0.00119 / 0.0076 | +0.00036 (0.00005) | 24 of 224 | 0.00024 / 0.00009 |
| Qwen3-4B | 224, 193 to 3,092 | 0.00039 / 0.00010 / 0.00104 / 0.0047 | 0.00126 / 0.00026 / 0.00355 / 0.0332 | +0.00087 (0.00018) | 39 of 224 | 0.00061 / 0.00099 |
| Gemma 3 4B | 224, 193 to 3,092 | 0.00100 / 0.00010 / 0.00182 / 0.0607 | 0.00222 / 0.00042 / 0.00529 / 0.0560 | +0.00122 (0.00035) | 30 of 224 | 0.00124 / 0.00260 |
| Qwen3.8-9B | 170, 193 to 2,390 | 0.00088 / 0.00020 / 0.00178 / 0.0406 | 0.00240 / 0.00060 / 0.00480 / 0.0786 | +0.00152 (0.00049) | 20 of 170 | 0.00098 / 0.00275 |
| Qwen3.6-35B-A3B | 86, 193 to 1,298 | 0.00332 / 0.00177 / 0.00842 / 0.0209 | 0.00688 / 0.00260 / 0.01343 / 0.1947 | +0.00356 (0.00216) | 33 of 86 | 0.00441 / 0.00720 |

A first, coarser run (48 lengths, every 61st) gave the same picture: Llama 0.00028 to 0.00088, Qwen3-4B 0.00051 to 0.00103, Gemma 3 0.00049 to 0.00157.
First words that differ from the exact answer's (exact chances of the exact word and of the engine's): Llama on 0.091/0.089, 0.427/0.383, 0.080/0.079, off 0.080/0.079, 0.090/0.088, 0.070/0.066; Qwen3-4B on 0.153/0.144, 0.518/0.420;
Qwen3.8 both 0.384/0.345, on 0.196/0.138; Qwen3.6 both 0.111/0.109, on 0.062/0.059; Gemma 3: six each, all within 0.04. Qwen3.6's worst length with the kernel, 674 tokens: 0.195 (off 0.014), the first word still right.

**Yardstick, 8-bit context memory (`TIERLM_KV_TYPE=q8_0`), the same lengths:** Llama off 0.00032, on 0.00073 (first word 221 and 223 of 224); Qwen3.8 off 0.00066, on 0.00251 (170 and 169 of 170). So the kernel also runs right with q8_0.

**Hidden codes (`needle.py`):** a 5-digit code in a line of its own at 25% or 70% of the notes, the question at the end in the model's own chat format, 24 greedy tokens. Prompts of about 3,700, 11,200 and 24,500 tokens (two each):
Llama 6 of 6 off and 6 of 6 on, Qwen3-4B 6 and 6, Gemma 3 6 and 6, Qwen3.8 6 and 6. Qwen3.6: 4 of 4 off and 4 of 4 on (about 3,700 and 11,200 tokens; no 24,500).

**Qwen4 NVFP4, the first test's files scored again (`pair2.py`; against word by word, not exact; no new run):** as `pair.py` 0.0109 off, 0.0095 on, 3 lengths of 118 below 0 on each side; with the rest as a bucket 0.0103 and 0.0089,
on minus off -0.0013 (standard error 0.0021), nearer at 56 of 118. No loss shown there either way.

## Used or not: the stage timer, one piece of 2,048 tokens, ms (timer on, so slower than the speeds below)
| Model | q, k, v | products out | feed-forward | DeltaNet in | shared expert | everything else | total |
|---|---|---|---|---|---|---|---|
| Llama 3.2 3B | 15.4 to 9.9 | 8.6 to 5.2 | 75.6 to 52.1 | | | 19.9 to 19.6 | 119.5 to 86.8 |
| Qwen3-4B | 20.1 to 12.7 | 12.0 to 7.4 | 95.4 to 66.9 | | | 29.5 to 29.0 | 157.0 to 116.0 |
| Gemma 3 4B | 13.9 to 9.1 | 5.9 to 3.8 | 87.2 to 59.6 | | | 21.8 to 21.6 | 128.8 to 94.1 |
| Qwen3.8-9B | 10.6 to 6.8 | 17.2 to 10.2 | 157.1 to 106.9 | 37.8 to 24.3 | | 38.9 to 40.3 | 261.6 to 188.5 |
| Qwen3.6-35B-A3B | 7.6 to 4.0 | 15.6 to 7.7 | (experts: 427.5 and 430.5, their plan 530.2 and 528.6) | 33.3 to 16.7 | 8.4 to 5.7 | 59.0 to 58.6 | 1,081.6 to 1,051.9 |

## Speed: whole prompts, tok/s, every read (`time: again` lines: three reads after a first one, two starts each, in the order off, on, off, on)
| Model | Tokens | Off | On | Off mean | On mean | Change |
|---|---|---|---|---|---|---|
| Llama 3.2 3B  2048 | start 1: 17178 17219 17171; start 2: 17190 17151 17191 | start 1: 23673 23661 23737; start 2: 23622 23667 23612 | 17183 | 23662 | +37.7% |
| Llama 3.2 3B  8192 | start 1: 14490 14491 14489; start 2: 14490 14495 14489 | start 1: 18879 18875 18885; start 2: 18846 18785 18860 | 14491 | 18855 | +30.1% |
| Llama 3.2 3B  16384 | start 1: 11921 11922 11921; start 2: 11926 11922 11924 | start 1: 14732 14785 14715; start 2: 14749 14773 14749 | 11923 | 14750 | +23.7% |
| Qwen3-4B  2048 | start 1: 13133 13136 13158; start 2: 13214 13114 13151 | start 1: 17715 17704 17661; start 2: 17679 17708 17656 | 13151 | 17687 | +34.5% |
| Qwen3-4B  8192 | start 1: 10626 10628 10632; start 2: 10624 10622 10624 | start 1: 13399 13437 13466; start 2: 13419 13427 13396 | 10626 | 13424 | +26.3% |
| Qwen3-4B  16384 | start 1: 8417 8411 8410; start 2: 8403 8388 8369 | start 1: 10058 10069 10088; start 2: 10068 10100 10101 | 8400 | 10081 | +20.0% |
| Gemma 3 4B  2048 | start 1: 16030 16009 16000; start 2: 15824 16049 15648 | start 1: 22085 22045 22042; start 2: 22196 22197 21798 | 15927 | 22060 | +38.5% |
| Gemma 3 4B  8192 | start 1: 15277 15311 15287; start 2: 15379 15347 15375 | start 1: 20705 20726 20729; start 2: 20866 20755 20819 | 15329 | 20767 | +35.5% |
| Gemma 3 4B  16384 | start 1: 14693 14689 14684; start 2: 14762 14792 14740 | start 1: 19638 18952 19460; start 2: 19721 19698 19755 | 14727 | 19537 | +32.7% |
| Qwen3.8-9B  2048 | start 1: 7667 7663 7677; start 2: 7628 7649 7681 | start 1: 10740 10705 10674; start 2: 10701 10673 10734 | 7661 | 10704 | +39.7% |
| Qwen3.8-9B  8192 | start 1: 7380 7376 7378; start 2: 7386 7373 7369 | start 1: 10167 10179 10182; start 2: 10202 10192 10166 | 7377 | 10181 | +38.0% |
| Qwen3.8-9B  16384 | start 1: 7033 7020 7022; start 2: 7025 7026 7023 | start 1: 9539 9529 9525; start 2: 9529 9515 9516 | 7025 | 9526 | +35.6% |
| Qwen3.6-35B-A3B  2048 | start 1: 1911 1934 1889; start 2: 1913 1981 1835 | start 1: 1946 1942 1914; start 2: 1979 1949 1902 | 1910 | 1939 | +1.5% |
| Qwen3.6-35B-A3B  8192 | start 1: 1842 1892 1823; start 2: 1886 1889 1844 | start 1: 2012 1973 1964; start 2: 1979 1851 1934 | 1863 | 1952 | +4.8% |
| Qwen3.6-35B-A3B  16384 | start 1: 1838 1830 1805; start 2: 1849 1860 1812 | start 1: 1853 1883 1881; start 2: 1885 1937 1847 | 1832 | 1881 | +2.7% |

## An 800-token greedy reply after a 16,384-token prompt (`--gen 800`), two starts each
- Llama 3.2 3B, off, start 1: prompt 16384 tokens 11756 tok/s, then 800 tokens at 96.2 tok/s
- Llama 3.2 3B, off, start 2: prompt 16384 tokens 11745 tok/s, then 800 tokens at 96.2 tok/s
- Llama 3.2 3B, on, start 1: prompt 16384 tokens 14496 tok/s, then 800 tokens at 96.2 tok/s
- Llama 3.2 3B, on, start 2: prompt 16384 tokens 14473 tok/s, then 800 tokens at 96.3 tok/s
- Qwen3-4B, off, start 1: prompt 16384 tokens 8415 tok/s, then 800 tokens at 74.0 tok/s
- Qwen3-4B, off, start 2: prompt 16384 tokens 8419 tok/s, then 800 tokens at 73.9 tok/s
- Qwen3-4B, on, start 1: prompt 16384 tokens 10084 tok/s, then 800 tokens at 73.9 tok/s
- Qwen3-4B, on, start 2: prompt 16384 tokens 10063 tok/s, then 800 tokens at 73.9 tok/s
- Gemma 3 4B, off, start 1: prompt 16384 tokens 14762 tok/s, then 800 tokens at 132.0 tok/s
- Gemma 3 4B, off, start 2: prompt 16384 tokens 14747 tok/s, then 800 tokens at 132.2 tok/s
- Gemma 3 4B, on, start 1: prompt 16384 tokens 19728 tok/s, then 800 tokens at 132.2 tok/s
- Gemma 3 4B, on, start 2: prompt 16384 tokens 19735 tok/s, then 800 tokens at 132.3 tok/s
- Qwen3.8-9B, off, start 1: prompt 16384 tokens 7010 tok/s, then 800 tokens at 77.9 tok/s
- Qwen3.8-9B, off, start 2: prompt 16384 tokens 7007 tok/s, then 800 tokens at 77.8 tok/s
- Qwen3.8-9B, on, start 1: prompt 16384 tokens 9485 tok/s, then 800 tokens at 77.8 tok/s
- Qwen3.8-9B, on, start 2: prompt 16384 tokens 9493 tok/s, then 800 tokens at 77.8 tok/s
- Qwen3.6-35B-A3B, off, start 1: prompt 16384 tokens 1666 tok/s, then 800 tokens at 59.5 tok/s
- Qwen3.6-35B-A3B, off, start 2: prompt 16384 tokens 1631 tok/s, then 800 tokens at 59.5 tok/s
- Qwen3.6-35B-A3B, on, start 1: prompt 16384 tokens 1700 tok/s, then 800 tokens at 59.5 tok/s
- Qwen3.6-35B-A3B, on, start 2: prompt 16384 tokens 1665 tok/s, then 800 tokens at 59.2 tok/s
The texts: each side wrote the same text in both its starts. Off and on wrote the same 800 tokens with Qwen3-4B, and the same first 218 (Llama), 166 (Gemma 3) and 35 (Qwen3.8) before they part, as any change in rounding does.

## Qwen3.8-9B with the card held to 7,000 MB, so layers spill to RAM (`TIERLM_VRAM_MB=7000`)
23 of its feed-forward parts are then outside VRAM and copied over layer by layer for a prompt, and 8 layers' context memory is in RAM (its log says so; 4.8 GB of weights pinned). The kernel runs there too
(61 MB; stage timer, 2,048 tokens: feed-forward 160.1 to 106.0 ms, DeltaNet in 38.5 to 25.6, products out 17.3 to 10.6, q k v 10.7 to 7.2, total 281.2 to 205.7).
Whole prompts, two reads after a first, two starts each: 2,048 tokens off 7,219 7,208 / 7,248 7,230, on 9,795 9,741 / 9,808 9,722 (**+35%**); 8,192 tokens off 6,885 6,875 / 6,947 6,928, on 9,219 9,199 / 9,227 9,235 (**+33%**).
Against the exact answer, 170 lengths: off 0.00088, on 0.00240, first word 169 and 168 of 170: the same figures as with the whole card to every digit shown (the outputs differ only from line 144 on, in late digits: the same sums, the weights only come from elsewhere). No reply timed, no 16,384 tokens, no hidden codes this way.

## Recommendation
- **Not on by default for every family yet.** It is clearly faster for dense models (20 to 40% on whole prompts here) and it is clearly less exact (2 to 3 times the distance). Both are real; which matters more is the owner's call under "correct output before speed".
  Nothing wrong came out of it: every hidden code found, the first word as often right as before in three of five models.
- **If it goes on, the case is strongest for dense Q8_0 models all on the card** (Llama, Qwen2/3, Gemma 3, Qwen3.5 to 3.8 dense): +20 to +40% for +0.0004 to +0.0015 of distance.
  **For a model whose experts come from RAM (Qwen3.6 here) there is no case yet:** 2 to 5% faster at most, twice the distance, and one length ten times further off.
- Worth trying before the decision, by the kernel's builder: the kernel rounds the weights a second time (one scale for 128 numbers). Keeping the weights' own scales and rounding only once might keep most of the speed and give the accuracy back. That is a guess from the kernel's own note ("about twice as far from exact"), not measured.

## Not tested (so nothing above speaks for it)
- GLM-4.7-Flash and every DeepSeek-family file; any Q5_K, Q5_0, Q4_0, Q4_1, Q3_K, IQ4 weights (not in the quick build). The only non-Q8_0 dense weights that ran: Qwen3.6's Q6_K.
- The server, the chat page, `long-chat.py`, pictures, several connections, guessing (MTP, DFlash, lookup), sampling, thinking: no server on this PC has the kernel.
- A program built from the committed source (point 1 above); the full build; `check-cards.bat` (no code changed here).
- The 5090, RTX 20 to 40 (the kernel's other build, without bulk copies, never ran here), AMD (the kernel is NVIDIA only).
- Exactness past 3,092 tokens (2,390 Qwen3.8, 1,298 Qwen3.6): beyond that only the hidden codes, to 24,700 tokens. Speeds past 16,384 tokens.
- Gemma 3 1B and 27B, Llama 1B, Qwen2.5, Qwen3 MoE, OLMoE, Qwen3-Next, NemoChonk, Nemotron, Inkling 2, SenseNova, gpt-oss, Gemma 4, DeepSeek V4, Flash-Next: not run. Qwen3.6 from the SSD or with a RAM pool: not run.
- Replies: one prompt, greedy, 800 tokens, two starts. Reply speed with experts following (`TIERLM_HOT=live`): not run.
- Speeds were taken with three other agents waiting for the card; none ran on it at the same time (the lock), but their compiles may have used the processor during Qwen3.6's runs, where experts are copied from RAM.

## Files
`run.sh` (accuracy, stage times, speed, reply; takes the card lock), `kl.py` (distance from the exact answer), `needle.py` (hidden codes), `pair2.py`, `summary.py`, `exact.bat`. Logs and outputs: `C:\dev\referee\i8-families\w` on the 5080 PC
(`NAME.many0/1.txt`, `.sp0/1.START.err`, `.rp0/1.START.err`, `.prof0/1.err`, `exact-NAME.bin`); the programs in `C:\dev\referee\i8-families\bin`.
