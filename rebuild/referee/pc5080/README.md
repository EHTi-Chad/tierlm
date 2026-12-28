# Scripts from the 5080 PC

Copied from `C:\dev\referee` there on Dec 26, 2026, so the work can go on from another PC. They hold that PC's paths (`C:\dev\referee\ds4`, `C:\dev\models`, `C:\tierlm\models`, Visual Studio's
Build Tools): change them before the first use. One model at a time.

| File | What |
|---|---|
| `dev.bat TARGETS` | quick build: RTX 50 only, few weight types, in `build-dev`. Never for a zip |
| `quick.bat`, `rel.bat` | the server only; the full build (server and `tierlm-logits`) in `build-release` |
| `old.bat 75`, `86`, `89` | a build with one older card's code (as `../old-card-test.bat`, fewer jobs at once). Run it with `TIERLM_Q4X_TEST_CC` 7, 8, 8 |
| `oldtest.sh SM CC` | that code on DeepSeek V4's made-up files (`../make_deepseek4.cpp`), against the exact answer |
| `sweep.sh FILE NAME` | RTX 20 and 30 code against the release build, any model; `W=300`, `X="ENV=V ..."` for both sides (`TIERLM_VRAM_MB`, `TLM_CPU_LEVEL=avx2`) |
| `t.sh NAME MODEL IDS EXACT TAG` | word by word and whole prompts against the exact answer (`../plain_ref.cpp`, saved with `EXACT=file`) |
| `kl.py A B ...` | how far apart two outputs of `tierlm-logits` are |
| `ab.py` | two servers in turns on OLMoE: the speed check after any change to a shared kernel |
| `long2.py` | a model through the real server at 128K: two long replies, long prompts |
| `i300`, `i1100` | the test texts as token numbers |
| `commit.sh MESSAGE FILES...` | commits as Chad |
