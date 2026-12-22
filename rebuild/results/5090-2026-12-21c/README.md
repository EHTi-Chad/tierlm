# RTX 5090, Dec 21 evening: build 09b0fee (HC_READ, EXP2, ROUTER2, DENSE2 on; card sampling on)

Through the app's API, Qwen4-35B-A3B NVFP4 with DFlash 2, f16 KV, guesses 4 adaptive to 7. "human" is the chat's code
prompt, "whale" the 2,000-word essay. S1: T 1, top-k 20, top-p .95, min-p .05. S2: T .7, top-k 40, top-p .9, min-p .05,
repeat penalty 1.1.

| Context / batch | Prompt | tok/s | Tokens a check | Guessing, checking (ms) |
|---|---|---|---|---|
| 256K / 2048 (0 MB of the card free) | human S1 | 209.9 | 2.1 | 3.4, 6.4 (autotune: guessing 9.6) |
| 64K / 2048 | human S1, first after load | 313.5 | 3.0 | 2.8, 6.7 |
| 64K / 2048 | human S1 / S2 / greedy | 548.5 / 510.6 / 582.0 | 4.5 / 4.1 / 4.7 | 1.4, 6.6-6.7 |
| 64K / 2048 | human S1, whole reply, 5,372 tokens | 571.0 | 4.8 | 1.4, 6.9 |
| 64K / 2048 | whale S1, whole reply | 243.0 | 1.2 | 0.4, 4.7 |
| 128K / 1024 (1.5 GB free) | human S1, S1, S2 | 558.9, 595.8, 586.5 | 4.6-4.9 | 1.4, 6.8-6.9 |
| 128K / 1024 | whale S1 | 245.3 | 1.3 | 0.4, 4.8 |
| 128K / 1024 | 12,196-token prompt, then human | 420.5 (prompt 7,466) | 3.4 | 1.3, 6.6 |

Timing tool, greedy, ms a check with its guess: as before 11.74; +mixer 10.40; +experts 9.24; +router 8.92; +dense 8.60.

- 256K: the model holds 33.7 GB on a 32.6 GB card, Windows moves part of it to system RAM and the drafter is hit. Fix:
  context memory that grows (kv_grow_, today only with lent experts), with an answer for a chat that fills the card.
- 256K / batch 512: 38 of 40 layers' experts fit.
- Find the fastest settings: its "no speculative decoding" line ran with DFlash guesses (2.3-4.0 tokens a check).
