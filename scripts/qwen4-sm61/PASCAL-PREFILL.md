# Getting Qwen4 prefill past ~535 tok/s on the GTX 1080 (sm_61)

Status: measured ceiling of the paths that exist in this tree. Written 2026-12-13 from the numbers in
this directory's README and the engine logs; nothing here is speculative without being labelled.

## Where it stands

| config | prefill | decode | output |
|---|---|---|---|
| default (kFewRows 12, no fewrows) | 481 | 39 | tokens |
| kFewRows 32, STRATA_PF_FEWROWS=1 (committed) | **519-535** | **65-74** | verified tokens |
| + IQ1_S gate/up dp4a tile (STRATA_IQ1S_TILE=1) | 520-550 | 57 | shifted tokens |
| + tile, CPU share 0 | 535 | 57.5 | shifted tokens |
| kFewRows 64/128/256 | 609/654/670 | 80 | **all zeros - invalid** |

Target was ~1000 prefill / 50 decode. Decode is met; prefill is 52%.

## Why the per-expert tile cannot close the gap

- Engine: 0.52-0.67 TMAC/s. Agent B's tile in isolation: 1.03 TMAC/s at the real shape. 1.97x headroom.
- But MoE routing gives ~72 tokens per expert (2300 x top-8 / 256). The tile's best J is 64, which fills
  2 blocks = 128 slots for 72 useful tokens (56% efficiency).
- Grouping experts into one persistent launch removes only the launch overhead: ~10,240 launches x ~5 us
  = ~51 ms of a 4,300 ms chunk (1.2%). It does not change the J=64 fill ratio, because each expert owns
  its own weights - there is no weight reuse to amortise across experts.
- Smaller J fills better but runs slower per slot (J=32: 90k, J=16: ~45k vs J=64: 149k on the synthetic
  shape), so the effective rate is worse: J=64 -> 83k, J=32 -> 67k, J=16 -> 40k.

## What would actually change the number

A tile whose token extent matches the routing: **J = 96** (or a rectangular 72-token block), so a 72-token
expert runs one block at ~75% fill instead of two at 56%, plus a shared-memory budget that still fits
sm_61's 48 KiB. That is new tiling, not a flag on the existing kernel:

1. `iq1s.cu` prefill_kernel<T> gains J in {48, 72, 96} (shared: weight tile 64 rows x 256 values int8 =
   16 KiB, plus the activation strip; the 512-thread variant used 47 KiB at J=64, so J=96 needs the
   activation strip split or a 256-thread block).
2. Down projection needs the same treatment for IQ2_XXS (type 16): block is 66 B/256 (`d`, `qs[32] u16`),
   256-entry grid, 7-bit sign indices, no delta term - a separate decode path from IQ1_S.
3. Verify each against ggml (`dequantize_row_iq2_xxs`, `vec_dot_iq2_xxs_q8_1`) the way
   `tests/qwen4/` does for IQ1_S (bit-exact dequant, dot within 1e-5), then A/B at 2300 tokens /
   chunk 8192 against 519-535 tok/s, requiring non-zero output.

Expected from the numbers above: 72/96 fill (~75%) at J=96 keeps most of the per-slot rate, so 0.52 ->
~0.9-1.0 TMAC/s is plausible; that is the only route to ~1000 seen in these measurements. It is a kernel
project on a card with no profiler (`ncu` refuses sm_61), so each step is a timing experiment.

## How to reproduce any row above

```sh
cd ~ && TOKENS=/home/shogo/ids2301.txt N=64 CHUNK=8192 CTX=8192 ./run-qwen4.sh
# env: STRATA_PF_FEWROWS=1 always; STRATA_IQ1S_TILE=1 for the tile; kFewRows in
# engine/include/strata/prefill/fewrows.hpp (32 = highest verified value)
```

Always read the `output :` line: rows that report 609+ produced all-zero tokens.
