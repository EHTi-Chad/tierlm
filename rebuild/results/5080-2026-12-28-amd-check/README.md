# Qwen4's AMD path: read through, checked, and its choices run on the 5080 (Dec 28, 2026, evening)
Claude's measurements, not confirmed by Chad. **Nothing ran on an AMD card.** Code of `52fdeba`, ROCm 10.0.0.

## Found and changed
- **Fault: RX 5000 and 6000 picked the tensor-core kernels, which are empty there** (`tc_on` said yes on every AMD card): nonsense text. Now they run the plain products. The RX 7000 and 9000 were not affected.
- When a model loads, the card works out one int8 tile and one 8-bit dot product (`k_tile_check`); a wrong tile: plain products; a wrong dot product: the load stops and says so. The log: `engine: the card's matrix units: ...`.
- Mapped card memory is tried on two pieces when the card is opened (`map_check`; `TIERLM_OWN_MAP=0`: never mapped); if it fails, memory is taken whole.
- An error left by an earlier call to AMD's driver is no longer taken for the next launch's; it is said once in the log.

## Read and found right (gfx1201, in the source and the compiled code)
Mailbox: flags and answers read and written at system scope, write-back before `posted`, the 100 MHz clock by message, coherent host memory. The tile's result order agrees with rocWMMA's for RDNA4 (8 rows a lane, a column a lane).
779 kernels, all wave32; fixed shared memory under 64 KB in every one but `k_mbx_fetch` (65,536, not used on AMD); one kernel spills. Each prompt step that needs `cc_major` has a plain way.

## Run on the 5080: Qwen4 UD-Q4_K_M, DFlash 3, 128K, f16, VRAM experts following, one start each (`run.sh`, `runs.jsonl`)
A build with every weight type for the RTX 50 only. `TIERLM_Q4X_TEST_AMD=1`: AMD's choices, `=2`: with a tile that fails its check.
| | Prompts of 381 / 1,349 / 2,893 / 11,291 tokens, tok/s | Codes found | Code | Essay |
|---|---|---|---|---|
| AMD's choices | 728 / 1,378 / 1,892 / 1,981 | 4 of 4 | 170.3 | 116.1 |
| The same, tile check failed | 761 / 1,494 / 1,899 / 1,995 | 4 of 4 | 182.3 | 112.9 |
| As NVIDIA | 872 / 1,822 / 3,161 / 3,873 | 4 of 4 | 177.9 | 136.1 |

This time sparse attention in prompts ran AMD's way too (16 at a time). Starts and ends of the replies were read: right. The first try was refused: the quick build has no kernels for one of the file's weight types.
`check-cards.bat amd`: ok (11 targets, and the app for gfx1201), 827 s. `check-cards.bat nvidia`: ok. The zip `0.9.15-amd-review2` starts with its own start file and its page opens (no AMD card here).
**Not shown:** AMD's driver, its graphs, its tiles' real answers, `map_check` on any card, speeds on an AMD card, RX 5000 and 6000 with the fix.
