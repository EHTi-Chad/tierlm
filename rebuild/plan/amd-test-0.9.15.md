# The AMD (ROCm) test zip of 0.9.15: how to make it, on the 5080 PC

Chad asked for it on Dec 28, 2026: "can we make an AMD ROCm version available for a user to try?" It is a test for one user, not a release.
Made on the 5080 PC (Chad, Dec 28: he uses the 5090 PC himself). ROCm 10 goes into `C:\rocm-sdk` there that day, with the RX 9070 family's kernels only. The new engine has never run on an AMD card.

**Published Dec 28, 4 PM, as `v0.9.15-amd-review` (Chad asked): https://github.com/EHTi-Chad/tierlm/releases/tag/v0.9.15-amd-review. Step 1 still not run on this PC. Before that:**

**State, Dec 28, 2:45 PM:** steps 2 and most of 3 done (`rebuild/results/5080-2026-12-28-amd-zip`), step 1 not run on this PC. The user's card: RX 9070 XT. Qwen4 comes first (Chad).

## Before starting
- The build needs the processor, not the graphics card, and room on C:.
- Which card does the user have? This plan is for the RX 9070 XT, 9070 and 9070 GRE (gfx1201). Another card: `TIERLM_ROCM_TARGETS` and `TIERLM_AMD_NAME`, its
  kernel package (`scripts\install-rocm.bat`: a download, so ask first), and the card's name in `scripts\amd-test-readme.txt`.

## Steps
1. `scripts\check-cards.bat amd`. Expected: `AMD engine ok` (11 targets) and `AMD app ok`. It passed with `9914e0be`'s code on the 5090 PC; no engine or app code has changed since.
2. `scripts\package-preview-amd.bat 0.9.15-amd-test1`. It makes `dist\tierlm-0.9.15-amd-test1-windows-rx9070.zip` and its `.sha256`. **The script has not been run since ggml was cut (Dec 25)**: a fault in it
   is likely enough to look for. It refuses when its folder in `dist` is already there: look inside before moving that.
3. Check the zip without an AMD card: unpack it into a new folder, start `START-AMD-TEST.bat`, see that the page opens and the log names no missing DLL. `BUILD.txt` names the right commit. `README-FIRST.txt` reads right.
   No settings, chats, models or private paths in it.
4. Tell Chad: size, checksum, what was checked. **Publish only at his word**: a pre-release `v0.9.15-amd-test1` on GitHub, `--prerelease` and never `--latest`, so 0.9.15 stays "Latest" for NVIDIA.

## What its page must say
- For the RX 9070 family. The first run of this engine on an AMD card: it may write wrong text, stop, or be slow. 0.9.12's ROCm zip stays the version to use.
- No NVFP4 files (RTX 50 only). Test file: Qwen4-35B-A3B UD-IQ3_XXS first (Chad: Qwen4 first). Text chats first; pictures have never been tried on AMD.
- What to send back: do the replies read right, each reply's specs line, the files in `logs`.

## What to know when results come
- The second zip, `0.9.17-amd-test1`, with the faster steps as start choice 1: `rebuild/results/5080-2026-12-30-amd-steps`.
- Off on AMD, so slower than NVIDIA: `TIERLM_Q4X_HC_READ`, `EXP2`, `ROUTER2`, `DENSE2`, context memory in RAM. The lent and growing card memory is on only if the driver passes `map_check` (`engine/core/backend_gpu.cu`): the log says "taken whole, it doesn't grow" when it does not. Compiled for AMD but never run there: the prompt readers and everything of Dec 27 and 28.
- Wrong text: start file's choice 2 first (no matrix units), then the new prompt steps off (`TIERLM_Q4X_PREFILL_UNPACK=0`, `TIERLM_Q4X_NORM_WIDE=0`, `TIERLM_Q4X_PF_SPARSE=0`, `TIERLM_Q4X_GDN_TC=0`), one at a time.
- Speeds to compare on an RX 9070 XT with 0.9.12: 54.9 tok/s (Qwen4 UD-IQ4_XS), 55.9 (Swift IQ3_XXS, 128K, f16, MTP guesses). Old Windows question: does AMD's driver count the card's memory against what Windows can promise (`TIERLM_COMMIT_AHEAD=0`: don't ask)?
