# The full build with the six switches on by default (Dec 29, 5080 PC)

Full build (`rebuild\referee\pc5080\rel.bat`), Qwen4-35B-A3B NVFP4, 128K, f16, `tierlm-logits`, no switch set unless said. Measured.

- 118 prompt lengths, defaults: the same bytes as the checker's run with the four prompt switches on (`logs/l-m-all.txt`).
- 118 lengths with BF16, ATTN2, GDN2, I8 and PIN_PARTS set to 0: the same bytes as its run with everything off (`logs/l-m-off.txt`).
- Defaults, `TIERLM_HOT=live`, whole card: 4,096 tokens 9,824 and 9,785 tok/s (first repeat 7,657); 16,384 tokens 9,391 to 9,447.
- Defaults, `TIERLM_VRAM_MB=8000 TIERLM_HOT=live`: 4,096 tokens 6,693 and 6,683 (first repeat 5,919); 16,384 tokens 5,941 to 6,024;
  33 of 40 layers page-locked; no pages written. A compile check ran on the processor at the same time.
- The 4,106-token question (job T12, card held to 12 GB, three starts each): three starts with nothing on gave three different
  readings at 4,106 and 4,110 tokens; one start with the small-card switches on matched one without, byte for byte. It is
  variation between starts, not the switches. 4,049 and 4,163 tokens: the same in all six.
- On by default: the four prompt paths for Qwen4 on RTX 50 only; page-locking by parts and the staging buffers for fixed RAM
  experts. A RAM pool keeps its old path unless a switch asks. `TIERLM_Q4X_PREFILL_AHEAD` is off: not independently checked.
