# The AMD (ROCm) test zip of 0.9.15: how to make it, on the 5090 PC

Chad asked for it on Dec 28, 2026: "can we make an AMD ROCm version available for a user to try?" It is a test for one user, not a release.
Made on the 5090 PC because ROCm is there (`C:\rocm-sdk`); a search of the 5080 PC's drive that day found none. The new engine has never run on an AMD card.

## Before starting
- Chad uses that PC. The build needs its processor, not its graphics card: tell him it is starting, and run it at low priority. Don't load a model on the card without his go that day.
- `git status` in `C:\dev\tierlm-rebuild`, then `git pull --ff-only` on `rebuild`. Uncommitted changes there, or a pull that refuses: stop and tell him.
- Which card does the user have? This plan is for the RX 9070 XT, 9070 and 9070 GRE (gfx1201). Another card: `TIERLM_ROCM_TARGETS` and `TIERLM_AMD_NAME`, its
  kernel package (`scripts\install-rocm.bat`: a download, so ask first), and the card's name in `scripts\amd-test-readme.txt`.

## Steps
1. `scripts\check-cards.bat amd`. Expected: `AMD engine ok` (11 targets) and `AMD app ok`. It passed with `9914e0be`'s code on this PC; no engine or app code has changed since.
2. `scripts\package-preview-amd.bat 0.9.15-amd-test1`. It makes `dist\tierlm-0.9.15-amd-test1-windows-rx9070.zip` and its `.sha256`. **The script has not been run since ggml was cut (Dec 25)**: a fault in it
   is likely enough to look for. It refuses when its folder in `dist` is already there: look inside before moving that.
3. Check the zip without an AMD card: unpack it into a new folder, start `START-AMD-TEST.bat`, see that the page opens and the log names no missing DLL. `BUILD.txt` names the right commit. `README-FIRST.txt` reads right.
   No settings, chats, models or private paths in it.
4. Tell Chad: size, checksum, what was checked. **Publish only at his word**: a pre-release `v0.9.15-amd-test1` on GitHub, `--prerelease` and never `--latest`, so 0.9.15 stays "Latest" for NVIDIA.

## What its page must say
- For the RX 9070 family. The first run of this engine on an AMD card: it may write wrong text, stop, or be slow. 0.9.12's ROCm zip stays the version to use.
- No NVFP4 files (RTX 50 only). Test files: Gemma 4 E4B Q4_K_M, then Qwen4-35B-A3B UD-IQ3_XXS. Text chats first; pictures have never been tried on AMD.
- What to send back: do the replies read right, each reply's specs line, the files in `logs`.

## What to know when results come
- Off on AMD, so slower than NVIDIA: `TIERLM_Q4X_HC_READ`, `EXP2`, `ROUTER2`, `DENSE2`, context memory in RAM, the lent and growing card memory. Compiled for AMD but never run there: the prompt readers and everything of Dec 27 and 28.
- Wrong text: start file's choice 2 first (no matrix units), then the new prompt steps off (`TIERLM_Q4X_PREFILL_UNPACK=0`, `TIERLM_Q4X_NORM_WIDE=0`, `TIERLM_Q4X_PF_SPARSE=0`, `TIERLM_Q4X_GDN_TC=0`), one at a time.
- Speeds to compare on an RX 9070 XT with 0.9.12: 54.9 tok/s (Qwen4 UD-IQ4_XS), 55.9 (Swift IQ3_XXS, 128K, f16, MTP guesses). Old Windows question: does AMD's driver count the card's memory against what Windows can promise (`TIERLM_COMMIT_AHEAD=0`: don't ask)?
