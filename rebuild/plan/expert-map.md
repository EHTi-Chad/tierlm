# The expert map stays empty when the whole model is in VRAM

**The fault** (Chad, 0.9.16, Qwen4 NVFP4 on his 5090): the map is dark, every expert says "picked 0x", beside "153,277,120 picks". The server skips the
picks when everything is in VRAM (from 0.9.8.3, for about 4% of writing speed on the old engine), and the new engine keeps them only with experts in RAM.
The number was the page's own sum of words, not picks.

**What is written, switched off** (`TIERLM_Q4X_PICKS=1` turns it on; it builds, no model has run with it):
- `q4x_engine.cu`: the router writes its picks straight into the table that goes back to the host, so no copy a layer; one copy of 20 KB a check is left.
  With the switch on this also holds for models with experts in RAM (40 copies less a check for Qwen4).
- `model_engine.cpp`, `server.cpp`: the picks are kept and sent with every expert in VRAM too.
- `web/index.html`: the number under the map counts only picks that came. Not behind the switch; not looked at on a page yet.

**Steps 1 to 4 done, Dec 30: right, no cost (`rebuild/results/5090-2026-12-29-replies`). Left: Chad looks at the map on his page.**

**To test on the 5090, after the night's reply timing** (one job on the card at a time), with `rebuild/referee/map-check.py`, 256K, f16,
started from `C:\dev\referee` (it makes its folders where it is started):
1. Qwen4 NVFP4 all in VRAM, `FIXED=1`, the switch off and on: the same text, picks not 0 and none missing with it on.
2. The same as users have it (`FIXED=0`), off and on in turns, at least 6 replies a side: what it costs in ms a check. Keep it on only if the cost is under about 0.5%.
3. A model with experts in RAM (NemoChonk), `FIXED=1`, off and on: the same text, the experts still follow the conversation.
4. `scripts\check-cards.bat nvidia` and `amd`. Then Chad looks at the map on his page; on by default only after that.
Not covered by it: a long prompt's picks (the prompt reader doesn't send them back with everything in VRAM), so the map fills from the reply on.
