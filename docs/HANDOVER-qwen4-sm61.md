# Qwen4-35B-A3B on a GTX 1080 (sm_61): what was achieved, what was rejected, what is left

Branch `qwen4-gguf`, fork `okada-shogo/Strata`, based on upstream `Niko1221/Strata` `68d642db5`.
Every number below was measured on the GTX 1080 testbench with `STRATA_PREFILL_TIMING=1`, and every accepted change was
gated on the model's output ids being identical to the baseline (`653 357 22 22 15 16401 24460 24332 …`).

## Result

| | result | target |
|---|---|---|
| prefill, 2300 tokens | **853-863 tok/s** (852.8 / 863.1 / 849.2 / 858.0) | ~1000 (**86 %**) |
| decode, 32-64 tokens | 68-78 tok/s | 50 (**137-156 %**) |
| model, quant | Qwen4-35B-A3B UD-IQ1_S, GGUF → native IQ pack | — |
| card | GTX 1080, 8 GiB, sm_61, **no tensor cores, no profiler** (ncu refuses sm_61) | — |

Trajectory: **514.7-535** (start) → **658** (expert MMQ) → **818.6** (dense MMQ) → **839** (fp16 prompt attention)
→ **846** (HC inject kernel) → **857** (HC down kernel) → **858** (MMQ tier sort).

## The configuration (all in `scripts/qwen4-sm61/run.sh`)

| switch | what it does | gain |
|---|---|---|
| `STRATA_DENSE_MMQ=1 STRATA_MMQ_KQ=1` | llama.cpp's dp4a MMQ on the **dense** projections (Q4_K) | 658 → 818 |
| `STRATA_PATTN_SM60=1` | fp16 prompt attention on the sm_6x score/value kernels | 818 → 839 |
| `STRATA_HC_INJECT_KERNEL=1` | `Gemm::hc_inject`, bf16 GEMV for the HC inject | 90 → 44 ms |
| `STRATA_HC_DOWN_KERNEL=1` | `Gemm::hc_down`, tiled NT GEMM for the HC down | 184 → 157 ms |
| `STRATA_MMQ_TIER_SORT=1` | MMQ expert groups in readiness-tier/row-count order | gate/up 531 → 489, down 260 → 237 |
| `STRATA_PF_FEWROWS=1`, `kFewRows 32` | grouped quantised expert kernels on sm_61 | (decode lever, earlier work) |

Build: `cmake -S engine -B build-mmq -DSTRATA_ENABLE_CUDA=ON -DSTRATA_NATIVE_EXPERTS=ON -DSTRATA_BUILD_TESTS=OFF
-DSTRATA_EXPERIMENTAL_SM60=ON -DCMAKE_CUDA_ARCHITECTURES=61 -DSTRATA_GEOMETRY=q4_lite
-DCMAKE_CXX_COMPILER=/usr/bin/g++-13 -DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-13` (GCC 15 + nvcc 12.4 fails at link).

## The two findings that made the MMQ work possible

1. **MMQ and Pascal never coexisted in this project by accident of history**: llama.cpp's `ggml-cuda` (the MMQ prompt
   kernels) left the tree in 0.2.16; the last tag that has it, v0.2.15, predates sm_60/61 support. No release ever had
   both.
2. **No version merge was needed.** v0.2.15's vendored ggml is pinned to the *same* llama.cpp commit as the current
   tree's (`3cf03257f219`), so its `ggml-cuda/` is the missing half of the ggml already vendored and v0.2.15's MMQ
   launcher compiles against the current `moe_mmq.hpp` unchanged. Check `<tag>:path/VERSION.txt` before calling two
   trees different versions — that one command is what turned "weeks of merge" into a copy plus a 2.4 KB shim.

## Rejected, with the numbers (do not retry these)

| attempt | result |
|---|---|
| `STRATA_MMQ_DIRECT=1` (pointer-table, no gather) | 813.8 vs 817.6 tok/s — slower |
| `STRATA_PREFILL_CPU_SHARE=0` | 791.9 vs 817 — the CPU share pays |
| `STRATA_HC_SPLIT=0/1`, `STRATA_QSA_SPLIT_ATTN`, `STRATA_QSA_ATTN_BATCH64` | all ≤ baseline |
| `STRATA_PREFILL_GROUP_GATHER=1` | gate/up 535 vs 518, prefill 849.4 vs 860.1 |
| folding the HC inject rows onto the down projection (N=260/288) | down 184 → 261/270 ms, net −10 ms |
| 4 token rows a block in `hc_inject` | inject 44 → 64 ms |
| the tiled NT kernel on the **up** projection | 117 → 160 ms (cuBLAS is at 38 % of peak there) |
| raising experts per MMQ launch to 32 | impossible: the group bounds row is a fixed 80-byte format (`4*(kGroupMax+1) <= 80`) |
| `STRATA_PF_HCDOWN=1` (the fused HC path) | gfx11-only HIP WMMA kernel — not a shape gate, it is AMD hardware |

## Two methodological lessons that decided outcomes

- **A GPU-side comparison can lie.** A parity check reported `max |diff| 0` for an fp16 attention kernel that was
  visibly wrong, because the device result was read through a raced non-blocking stream into a buffer nothing had
  written. The decisive comparison is now computed **on the host**, with sample values printed beside it.
- **Diff a duplicate against its original mechanically** (normalise names, compare token streams), not by eye. That is
  what found the actual attention bug: a `G==8` branch transcribed from the `G==12` code, writing two heads a lane
  where the original writes one.

## What is left, and why it is a different kind of work

| block | ms | why it is hard |
|---|---|---|
| expert gate/up + down | 489 + 237 | llama.cpp's IQ1_S/IQ2_XXS dp4a MMQ. Beating it needs a quantised group GEMM: IQ1_S dequant tables, per-expert bounds, q8_1 activation quantisation, the gather layout. Days, and the only block big enough to close the gap alone. |
| expert gather | 129 | the price of 16-expert grouping; the no-gather mode measured slower |
| gdn | 310 | already MMQ on Q4_K |
| hc write / mix | 109 / 60 | elementwise, ~220 GB/s of a ~300 GB/s card — near the memory limit |
| hc up | 117 | cuBLAS at 38 % of fp32 peak; a handmade kernel measured 160 |
| router | 113 | small GEMM |

The gap is ~365 ms (2300 ms wall for 1000 tok/s vs 2665 ms now). The only measured path to it is the IQ1_S group GEMM;
everything else on the board is within ~20 % of its hardware limit.

**The expert GEMMs are compute-bound, so that project is justified by measurement.** Doubling the prompt (2300 -> 4600
tokens) takes gemm gate/up 490 -> 867 ms (1.77x) and gemm down 237 -> 446 ms (1.88x) while the gather only goes
129 -> 163 ms (1.26x): the products scale with the work, the grouping overhead does not. The bar a replacement must beat
at 2300 tokens is gate/up 490 ms and down 237 ms. (A longer prompt already measures 872.3 tok/s, 11 more than at 2300,
because the gather amortises.)

## Reproduction

```sh
# on the testbench (~/strata-src = this branch, build-mmq)
B=~/strata-src/build-mmq/strata PACK=~/pack-iq1s TRUNK=~/qwen4-iq1s-trunk40.gguf \
  PLE=~/bench/models/qwen4-iq1s/Qwen4-35B-A3B-UD-IQ1_S-00002-of-00002.gguf \
  scripts/qwen4-sm61/run.sh --max-new 64
```

## IQ1_S block format (confirmed from the tree, for the expert-GEMM project)

The grid table is **already shared** - `GGML_TABLE_BEGIN(uint32_t, iq1s_grid_gpu, NGRID_IQ1S)` in
`engine/third_party/strata-ggml/ggml/src/ggml-common.h` (2048 entries, a `static const __device__` array under CUDA),
so nothing has to be extracted; the table and the block structs come with that header.

```
block_iq1_s { ggml_half d; uint8_t qs[32]; uint16_t qh[8]; }        // 50 bytes
static_assert(sizeof(block_iq1_s) == sizeof(ggml_half) + QK_K/8 + QK_K/16);

get_int_b2(x, i) = x16[2i] | (x16[2i+1] << 16)                     // 4 bytes: the qs bytes of one sub-block

sub-block iqs (32 values, 8 per 256-value block):
  qs32 = get_int_b2(bq->qs, iqs);  qh = bq->qh[iqs];
  for l0 in {0,2,4,6}:
     grid = iq1s_grid_gpu[ qs32.byte[l0/2] | (((qh >> (3*(l0/2))) & 7) << 8) ]     // 2048-entry index
     low  4 nibbles -> dp4a against y[0..3]
     high 4 nibbles -> dp4a against y[4..7]
  delta = (qh & 0x8000) ? -(1 + IQ1S_DELTA) : -(1 - IQ1S_DELTA)
  sc    = 2*((qh >> 12) & 7) + 1
  val_i = d * sc * (nibble_i + delta)
  dot   = d * sc * (sumi + delta * sumy)      // sumi = sum nibble*y, sumy = sum y
```

That is the whole decode: no scales array, one 3-bit scale and a sign bit per 32 values, the 8-bit grid index in
`qs` with 3 more bits (and the sign) in `qh`.

**VALIDATED** (`tools/iq1s_validator.cu`, build and run: `nvcc -O2 -arch=sm_61 -o iq1s_validator
tools/iq1s_validator.cu && ./iq1s_validator`):

```
iq1s validator: 2000 blocks x 8 sub-blocks, worst ABSOLUTE diff (integer part) = 0.000e+00
PASS: nibble/byte mapping identical to the tree's decoder
```

The tree's `vec_dot_iq1_s_q8_1` and an independently written integer reference agree exactly over 2,000 random blocks x 8
sub-blocks. Two harness bugs had to be fixed first, and both would have produced a silently wrong kernel: comparing a
float reference against an integer decoder (rounding noise, no signal), and passing ONE `block_q8_1` where the decoder
indexes EIGHT (`bq8_1[iqs]`, one per 32-value sub-block) - which read out of bounds and disagreed by ~1e3.

With that gate passing, the IQ1_S group GEMM is licensed to start, and its bar is measured: gemm gate/up below 489 ms
and gemm down below 237 ms at 2300 tokens, ids identical.

## What is left, and why it is a different kind of work

| block | ms | why it is hard |
|---|---|---|
| expert gate/up + down | 489 + 237 | llama.cpp's IQ1_S/IQ2_XXS dp4a MMQ. Beating it needs a quantised group GEMM: IQ1_S dequant tables, per-expert bounds, q8_1 activation quantisation, the gather layout. Days, and the only block big enough to close the gap alone. |
| expert gather | 129 | the price of 16-expert grouping; the no-gather mode measured slower |
| gdn | 310 | already MMQ on Q4_K |
| hc write / mix | 109 / 60 | elementwise, ~220 GB/s of a ~300 GB/s card — near the memory limit |
| hc up | 117 | cuBLAS at 38 % of fp32 peak; a handmade kernel measured 160 |
| router | 113 | small GEMM |

The gap is ~365 ms (2300 ms wall for 1000 tok/s vs 2665 ms now). The only measured path to it is the IQ1_S group GEMM;
everything else on the board is within ~20 % of its hardware limit.

**The expert GEMMs are compute-bound, so that project is justified by measurement.** Doubling the prompt (2300 -> 4600
tokens) takes gemm gate/up 490 -> 867 ms (1.77x) and gemm down 237 -> 446 ms (1.88x) while the gather only goes
129 -> 163 ms (1.26x): the products scale with the work, the grouping overhead does not. The bar a replacement must beat
at 2300 tokens is gate/up 490 ms and down 237 ms. (A longer prompt already measures 872.3 tok/s, 11 more than at 2300,
because the gather amortises.)

## Reproduction

```sh
# on the testbench (~/strata-src = this branch, build-mmq)
B=~/strata-src/build-mmq/strata PACK=~/pack-iq1s TRUNK=~/qwen4-iq1s-trunk40.gguf \
  PLE=~/bench/models/qwen4-iq1s/Qwen4-35B-A3B-UD-IQ1_S-00002-of-00002.gguf \
  scripts/qwen4-sm61/run.sh --max-new 64
```

## IQ1_S block format (confirmed from the tree, for the expert-GEMM project)

The grid table is **already shared** - `GGML_TABLE_BEGIN(uint32_t, iq1s_grid_gpu, NGRID_IQ1S)` in
`engine/third_party/strata-ggml/ggml/src/ggml-common.h` (2048 entries, a `static const __device__` array under CUDA),
so nothing has to be extracted; the table and the block structs come with that header.

```
block_iq1_s { ggml_half d; uint8_t qs[32]; uint16_t qh[8]; }        // 50 bytes
static_assert(sizeof(block_iq1_s) == sizeof(ggml_half) + QK_K/8 + QK_K/16);

get_int_b2(x, i) = x16[2i] | (x16[2i+1] << 16)                     // 4 bytes: the qs bytes of one sub-block

sub-block iqs (32 values, 8 per 256-value block):
  qs32 = get_int_b2(bq->qs, iqs);  qh = bq->qh[iqs];
  for l0 in {0,2,4,6}:
     grid = iq1s_grid_gpu[ qs32.byte[l0/2] | (((qh >> (3*(l0/2))) & 7) << 8) ]     // 2048-entry index
     low  4 nibbles -> dp4a against y[0..3]
     high 4 nibbles -> dp4a against y[4..7]
  delta = (qh & 0x8000) ? -(1 + IQ1S_DELTA) : -(1 - IQ1S_DELTA)
  sc    = 2*((qh >> 12) & 7) + 1
  val_i = d * sc * (nibble_i + delta)
  dot   = d * sc * (sumi + delta * sumy)      // sumi = sum nibble*y, sumy = sum y
```

That is the whole decode: no scales array, one 3-bit scale and a sign bit per 32 values, the 8-bit grid index in
`qs` with 3 more bits (and the sign) in `qh`.

**But it is NOT validated yet**, and the validator has localised why to the harness rather than the format: A standalone validator was written (`nvcc -arch=sm_61`, the table extracted verbatim
from `ggml-common.h`, 2000 random blocks x 8 sub-blocks): the tree's dp4a decoder and a hand-written integer reference
that unpacks the same indices disagree - the integer parts differ by up to ~1e3 on sums of magnitude ~2e3, so it is a
mapping error, not rounding. Do not build the group GEMM on the paragraph above until this compares **exactly**: the
validator is the gate. Its debug print shows the disagreement is in the **q8_1 side**: my reference's `sumy` is
exactly 128 (= 32 x 4) for every sub-block while the tree's varies, so the harness's `block_q8_1` layout does not match
what `get_int_b4(bq8_1[iqs].qs, ...)` reads. Fix the harness struct against `ggml-common.h`'s `block_q8_1` first - the
IQ1_S side may well be correct. A validator only has to compare `dot` against a float reference that
builds `val_i` and multiplies - the same arithmetic, so a nibble-order or byte-order error shows up immediately.

## The IQ1_S expert-GEMM route: measured, and NOT closed

Two tools, both committed and self-contained (`nvcc -arch=sm_61`, no engine build):

- **`tools/iq1s_validator.cu`** - the tree's `vec_dot_iq1_s_q8_1` against an independent integer reference, 2000 random
  blocks x 8 sub-blocks: **max absolute diff 0** (`PASS`). The block decode is understood byte for byte. Two harness bugs
  had to be fixed first, both of the kind that produce a silently wrong kernel: a float reference against an exact-integer
  decoder, and passing one `block_q8_1` where the decoder indexes eight.
- **`tools/iq1s_proto.cu`** - the rate probe, same work (1024 rows x 64 tokens x 8192 = 10.74 GMAC):

| kernel | time | rate |
|---|---|---|
| naive, a thread an output | 55.6-66.8 ms | 179-193 GMAC/s |
| tiled, 32 rows x 8 tokens a block, weights + q8_1 staged in shared memory | 9.5-10.1 ms | **1067-1126 GMAC/s** (5.8-6.0x) |

**The bar - CORRECTED 2026-12-14, the arithmetic above used the wrong dimensions.**

The expert tensors, read from the GGUF itself (`qwen4exp.expert_feed_forward_length = 512`,
`embedding_length = 2048`) and from the pack index (`blk.4.ffn_gate_exps.weight [2048, 512, 256]`,
`ffn_down_exps.weight [512, 2048, 256]`), are **512 x 2048 per expert, not 8192 x 1024**:

```
gate/up:  2300 tok x 40 layers x 8 experts x 2 x (512 x 2048) = 1.543 TMAC in 488 ms -> 3.16 TMAC/s
down:     2300 tok x 40 layers x 8 experts x     (2048 x 512) = 0.772 TMAC in 237 ms -> 3.26 TMAC/s
```

Against the 1080's ~17.7 TMAC/s dp4a peak that is **18 %**, not 71 %. The earlier "12.6 TMAC/s" was 4x too high because
it multiplied by (8192 x 1024) instead of (512 x 2048). So the expert GEMM is NOT at llama.cpp's ceiling, and the
question "is dp4a slow because it has to be" was answered with a wrong number.

**What the same run says the ceiling actually is.** The dense Q4_K projections go through the same MMQ kernels on the
same card, and their shapes are in the pack index too:

| stage | tensors | MAC (prompt) | ms | rate | % of 17.7 dp4a |
|---|---|---|---|---|---|
| gdn (30 layers) | attn_qkv 8192x2048 + attn_gate 4096x2048 | 1.737 TMAC | 311 | 5.58 TMAC/s | **31 %** |
| gdn out proj | ssm_out 2048x4096 | 0.579 TMAC | 109 | 5.31 TMAC/s | **30 %** |
| experts gate/up | IQ1_S 512x2048 x8 | 1.543 TMAC | 488 | 3.16 TMAC/s | **18 %** |
| experts down | IQ2_S 2048x512 x8 | 0.772 TMAC | 237 | 3.26 TMAC/s | **18 %** |

So the dense path reaches 5.5 TMAC/s where the expert path reaches 3.2. The reason is tile fill, not the IQ1_S dot: a
2300-token prompt routes 8 of 256 experts per token, and the run reports 8,972 expert-layer slots over 40 layers
(= 224 distinct experts a layer), i.e. **~82 token-rows per expert**. A 64-row MMQ tile is 82/128 = 64 % full, and
0.64 x 31 % = 20 %, which is the measured 18 %. At 4,600 tokens the same config measured gate/up +13 % per token
(0.607 vs 0.537 ms/token), which is the fill going 82/128 -> 143/192 = 75 % (+17 % predicted).

Consequence: the expert GEMM has no cheap 2x in it (the fill is set by the routing, not the kernel), but the *dense*
31 % is itself low for dp4a - llama.cpp's Q4_K normally reaches 50-70 % on a large shape. That is the open question.

## Second-opinion review, ranked by gain per effort

1. **Router + gather, 242 ms, is staging latency rather than arithmetic** (`kPfRouter` -> `kPfGather`): the router GEMM is
   2.4 GFLOP in 113 ms = 21 GFLOP/s, far too slow for a GEMM, and the `dequant 129` mark sits immediately after
   `wait_copied` - it is the expert-upload wait. Suggested: async D2H of the routing ids with a two-deep ring so layer
   l's grouping overlaps layer l's gate/up. Estimated 60-100 ms, no numerics risk.
2. **A larger quant** (IQ2_S / IQ3_XXS / Q2_K_XL exist in the same HF repo): repack and one ids check, ~180 ms expected if
   the early 25% advantage on the expert path holds. Watch the `experts: N in VRAM` line - a larger quant can raise the
   streamed fraction, which feeds item 1.
3. **gdn 310 ms** (~10 ms a layer): count launches per layer; fusing the qkv and gate calls into one N-doubled launch is
   cheap. Estimated 30-50 ms.
4. Reuse `Gemm::hc_down` on the router GEMM if item 1 shows the GEMM matters after all.

Do not touch: `hc write`/`hc mix` (already ~220 GB/s of a ~300 GB/s card), the expert tiles (widest J everywhere), or
`STRATA_MMQ_DIRECT` (measured slower).

## A larger quant measured: faster expert GEMMs, slower prompt (streaming is the binding cost)

GSQ-RCO-IQ2_S was downloaded, split and packed (`qwen4_split_gguf.py` -> `iq_pack.py --compat-bf16`, trunk 13 GB, pack
1.8 GB) and measured against IQ1_S with the full current configuration. Note: that repo publishes only the first shard, so
the PLE table came from the UD-IQ1_S shard 2 (`per_layer_token_embd.weight`, IQ4_NL) - the same tensor, and the run is
therefore not a pure quant comparison, but the expert-path numbers are like for like.

| quant | prefill | gemm gate/up | gemm down | gather | experts streamed |
|---|---|---|---|---|---|
| UD-IQ1_S | **860.35 tok/s** | 491 ms | 237 ms | 128 ms | 3353 |
| GSQ-RCO-IQ2_S | 846.26 tok/s | **425 ms** | 231 ms | **108 ms** | **4547** |

The larger quant does what was hoped on the arithmetic - gate/up 66 ms faster, gather 20 ms faster - but it streams 1,194
more experts, and that costs more than the GEMM saved. **The binding constraint at this point is expert streaming, not the
expert GEMM.** Any further work should attack the staging path (async routing readback with a ring so a layer's grouping
overlaps its gate/up, and residency), not the product.

## Shotgun sweep: 29 arms, one real winner (855 -> 868 tok/s)

Every arm was run against a `base` measured in the same batch (twice), because this engine's adaptive expert tier settles
differently run to run - `experts streamed` moved between 2,924 and 3,817 across batches with identical flags, which made
one early batch report two "winners" that evaporated under A/B.

**Accepted (in `run.sh`, 2 runs each, ids identical):**

| arm | prefill | vs base |
|---|---|---|
| base | 855.08 / 854.87 | - |
| `STRATA_PF_FUSE_COMBINE_WRITE=1` | 865.77 / 865.25 (+10.5) | combine 36-40 ms -> **5 ms**, hc write 109 -> 100 |
| + `ISSUER=0`, `COPY_EVENT_EVERY=4`, `PF_SG_DOT=1`, `PLE_COMPACT=1` | **868.92 / 867.92** | +13.4 total |

**Rejected:** `COPY_WAIT_DEDUPE` (-10), `GROUP_COPY` (-26), every context/reserve/chunk/KV-residency variant (852.9-856.1,
noise), `STAGED_FO`, `FEWROWS=0`, `HC_REQ8`, `STREAM_MIN`, and the stager/ring/routed-stream/resident-sort knobs (within
noise). Verified prefill is now **865-869 tok/s** at 2300 tokens.

## The router GEMM: closed by measurement (105 ms, at or below both hand-written tilings)

The router projection (`T x 2048 -> 256` experts, 40 layers = 96 GFLOP) is 105 ms at 0.9 TFLOP/s, and the three-way
timing split shows the rest of the stage is free (`route+readback 1 ms`, `shared expert 0 ms` - the shared expert is fully
overlapped by `defer_shared`).

Two hand-written tilings were tried, both beat by cuBLAS:

| kernel | tile | router gemm | prefill |
|---|---|---|---|
| cuBLAS (widened SGEMM) | - | 105 ms | 880.47 / 878.50 |
| `Gemm::hc_down` (K=8192 recipe) | 128x64 | 107 ms | 877.92 / 876.30 |
| `Gemm::hc_router` (this shape) | 64x64 | **115 ms** | 871.54 / 872.05 |

ids identical in all arms. So the shape is **reuse-limited, not occupancy-limited**: doubling the block count (36x4 = 144
against 18x4 = 72) made it worse, and the deeper-reduction kernel that won at K=8192 (2.45 TFLOP/s against cuBLAS's 2.09)
falls to the same 0.9 floor here because a quarter of the K depth leaves a quarter of the reuse per tile. Both kernels were
dropped; this is the fourth expert-shaped optimisation to die on measurement.

## The upload tail is latency, not copy rate (and that closes the last lever)

`STRATA_STAGER_BATCH` sets how many blobs a copy thread claims per request (default 1 = one ~3 MB expert per read). If the
129 ms `dequant` stage were copy-rate-limited, batching would move it. It does not, at any setting:

| arm | prefill | dequant | gate/up |
|---|---|---|---|
| base | 879.34 | 130 | 488 |
| `STAGER_BATCH=4` | 878.58 | 129 | 488 |
| `STAGER_BATCH=8` | 878.38 | 129 | 489 |
| `STAGER_BATCH=16` | 877.19 | 130 | 491 |
| `BATCH=8 RING=32` | 874.94 | 130 | 492 |
| base (again) | 875.36 | 130 | 492 |

ids identical in every arm. So the tail is **per-layer PCIe latency**: the last expert of a layer arrives after the
compute has consumed those before it, and no request size or ring depth changes when that final blob lands. Together with
the router GEMM (105 ms, closed against two hand-written tilings), **every identified remaining item is now measured and
closed**, and their sum (234 ms) was already below the 310 ms the 1000 tok/s target needs.

Conclusion for this card, measured rather than argued: the engine reaches 875-880 tok/s on Qwen4-35B-A3B UD-IQ1_S
(~88 % of 1000). The residual is the expert GEMMs (732 ms at llama.cpp MMQ's own limit) plus PCIe latency for the
streamed experts (129 ms); neither has a lever left that was not measured and rejected.

## CORRECTION: the router's 105 ms is 19 ms of GEMM + 86 ms of the SHARED EXPERT, not a stall

Two sections above say "the router's 106 ms IS the GEMM". That is wrong, and so is a later note in this file that blamed
a CPU-share stall: the phase is deliberately **router + shared expert**, and the source says so at prefill.cpp:6729 -

```c
if (defer_shared) {
    pt.mark(kPfRouter, cs);   // keep the existing router+shared timing attribution
    if (!shared_expert()) return false;
    pt.mark(kPfHostGroup, cs);
}
```

Measured, per layer, with an event pair around the router call alone (drained, on the device): **0.465-0.510 ms**, i.e.
19 ms for 40 layers - and `gemm_bf16_parity --bench` on the same shape (T 2300, N 256, K 2048, model unloaded) reads
525 us, so the product matches. The other 86 ms in the mark is `shared_expert()`: 2.9e11 MAC (gate+up+down at
512 x 2048, 40 layers) in 85 ms, which is ~6.8 TFLOP/s of FP32 - **76 % of the card's fp32 peak**, i.e. that block is
near its floor, not a lever.

The share on/off difference is a *code path* difference, not a stall: with the share off, `stream_all` is true, so
`defer_shared` is false, the shared expert runs in its own phase (85 ms) and the router phase shows only the 19 ms GEMM.
Same work either way. The only real cost of the share is `wait copy` 55 -> 7 ms (the CPU competes with the stager), paid
for by 114 ms of expert work it removes - a genuine **net -72 ms / +38 tok/s**.

The share fraction sweep confirms there is nothing to tune there: router stays 105-106 ms at
`STRATA_PREFILL_CPU_SHARE` 0.15 / 0.25 / 0.35 / 0.45 (871.93 / 875.59 / 878.37 / 875.77 against base 877.78 / 873.17).

**Lesson, for the second time this session:** a phase name is not a measurement. Splitting a mark is only as good as
reading where the code puts the work under that mark.

## Is 875-900 tok/s the hardware limit? Measured, no - but the gap is kernel engineering, not a switch

`tools/dp4a_probe.cu` (new, `nvcc -O3 -arch=sm_61 -o dp4a_probe tools/dp4a_probe.cu`) measures the three numbers that
settle this, on the GTX 1080, `2300 x 2048 -> 8192` (the gdn qkv shape):

| what | TMAC/s | of the card's 17.75 |
|---|---|---|
| register-only `__dp4a` loop (no memory in the loop) | **15.2 - 16.6** | 86 - 93 % |
| llama.cpp MMQ, dense Q4_K, in the engine | **5.58** | 31 % |
| `dp4a_probe` tiled GEMM, first cut (128x64, 4x8, no prefetch) | 1.68 | 9.4 % |
| `dp4a_probe` tiled GEMM, 128x128, 8x8, register double buffer | **3.57** | 20 % |

Both probe kernels are exact (8 sampled outputs bit-equal to a host reference).

So the card does **15-16 TMAC/s** of int8 and the engine's dense path runs at 5.58 = about **a third** of it. That is not a
hardware limit. It is also not a switch: my own best-structured GEMM reaches 3.57 and is still **1.6x slower than the
MMQ it would replace** - which is precisely why every hand-written kernel this session lost (the IQ1_S prototype at
1.07 TMAC/s, the two router tiles at 107 and 115 ms against cuBLAS's 105).

What beating it would need, stated honestly: shared-memory swizzling (the 8-row-per-thread access pattern collides 4
ways on the banks for any row stride that stays 16-byte aligned), higher occupancy than 8x8 blocking allows, and a Q4_K
unpack that costs less than the fp32 widening it replaces. That is a real kernel project with a measured ceiling of
5.58 -> ~10 TMAC/s (dense 544 ms -> ~300, experts 729 -> ~410, i.e. below 2300 ms and over 1000 tok/s), and the two
attempts here are evidence about the difficulty, not about the ceiling.

### The probe beats the engine's kernel: 9.0-10.6 TMAC/s against MMQ's 5.58

The first tiled kernel ran at 1.68 TMAC/s and the second (8x8 a thread, 128x128 tile, register double buffer) at
3.57 - both below the MMQ they were meant to replace. The third change was the one that mattered, and it was structural
rather than arithmetic:

* W was stored as `[row][k]` and each thread owned 8 CONSECUTIVE columns, so `(row*BK + k)/4 mod 32` depended on the
  row group alone and **all 16 threads of a warp read the same bank** - a 16-way conflict on every W load;
* packing W into k-groups in shared memory (`Ws4[k4][n]`, the 4 bytes of group k4 for column n, so the word is indexed
  by the thread's column) and giving each thread STRIDED columns (`tx + j*16`) makes the 16 threads of a warp read 16
  consecutive words - one bank each.

Result, exact against a host reference at every shape:

| shape | ms | TMAC/s | % of the card |
|---|---|---|---|
| 2300 x 8192 x 2048 | 4.26 | **9.05** | 51 |
| 2300 x 4096 x 2048 | 1.88 | **10.28** | 58 |
| 2300 x 2048 x 4096 | 1.82 | **10.60** | 60 |
| 2300 x 256 x 2048 (router) | 0.13 | **9.58** | 54 |
| 4600 x 8192 x 2048 | 8.33 | **9.26** | 52 |

So the engine's dense path (5.58 TMAC/s on Q4_K) is not at the card's limit and not at a well-written int8 kernel's limit
either. What has NOT been shown: that a Q4_K version of this kernel keeps the rate - K-quants carry a per-32 min term
(`w = d*q - dmin*m`) that plain int8 does not, and llama.cpp's MMQ pays for the second accumulator. The measured headroom
is real; carrying it into the engine is the open work.

### The 9 TMAC/s does not survive quantization: 6.84 with one scale per 32 values, and Q4_K needs two

`gemm_kernel_scaled` is the same tiling with the int32 partial reset every 32-value K block and applied with one FMA per
output per block - exactly what any per-32 quantized format costs, and what raw int8 does not pay:

| kernel | ms | TMAC/s |
|---|---|---|
| raw int8, 128x128 x 8x8, bank-conflict-free | 4.09 | **9.43** |
| + one scale per 32-value block (float accumulate) | 5.64 | **6.84** |
| llama.cpp MMQ, Q4_K (one scale AND one min term per 32, 6-bit scale unpack) | ~10.4 | 5.58 |

So the quantization structure itself costs ~27 % of the rate, and Q4_K wants a second term on top. The realistic ceiling
for a hand-written Q4_K kernel here is ~6.0-6.5 TMAC/s against MMQ's 5.58 - **a 7-15 % gain on the dense path, worth
roughly 40-80 ms, not the 200 ms the raw numbers suggested.** The earlier "dense would go 544 -> 336 ms" projection in
this file assumed raw int8 and is withdrawn.

This is what "close to the hardware limit" looks like for this card and this format: not 15 TMAC/s (that is a register
loop with no memory and no scales), but ~6.5 for a per-32-scaled 4-bit GEMM, of which llama.cpp's MMQ already delivers
5.58.

### The expert GEMM, measured: an IQ1_S decode+dot in the probe is SLOWER than the MMQ it would replace

`DP4A_IQ1S=1 ./dp4a_probe 2300 8192 2048` decodes the real block layout (50-byte blocks, four `iq1s_grid_gpu` lookups a
32-value sub-block, `v = d*sc*(nibble + delta)` folded into `d*sc*(sum(nibble*a) + delta*sum(a))`) into the same
bank-conflict-free int8 tile the other kernels use:

| kernel | ms | TMAC/s |
|---|---|---|
| int8, no scales | 4.12 | 9.37 |
| int8 + one scale per 32 values | 5.58 | **6.92** |
| IQ1_S decode + dot + scale/delta per sub-block | 11.30 | **3.42** |
| the engine's MMQ on the expert path, at 100 % tile fill | - | ~4.94 |

So the decode costs as much as the dot, and the probe at *full* fill is below what llama.cpp already achieves at 64 %
fill. Improving the store pattern (one int32 a group instead of eight byte stores) buys maybe 1.3x - parity, not a win -
and the MoE plumbing (16-expert groups, gather bounds, per-expert tiles) is a much larger integration than `hc_i8` was.
**This lead is closed by measurement**, with the same shape of answer the Q4_K question got.

What did work, and is banked: `hc_i8` (the hyper-connection projections as int8 codes + dp4a) took
`hc read: down+silu` 157 -> 100 ms and `hc read: up` 118 -> 75 ms, and the vectorised activation quantiser took
prefill 928.24/927.42 -> **938.65 / 936.46 / 938.85** with identical ids.

### Q4_K measured three ways: decode-inside-the-GEMM is the worst of them

`DP4A_Q4K=1 ./dp4a_probe 2300 8192 2048`, real `block_q4_K` layout (144 bytes / 256 values, 6-bit scale AND min per
sub-block, `v = d*sc*q - dmin*m` folded to `d*sc*sum(q*a) - dmin*m*sum(a)`):

| variant | ms | TMAC/s |
|---|---|---|
| int8 codes, no scales | 4.21 | 9.16 |
| int8 codes + one scale per 32 (pre-decoded) | 5.65 | **6.83** |
| Q4_K decoded inside the GEMM (scale + min + nibble unpack) | 15.33 | 2.52 |
| IQ1_S decoded inside the GEMM | 11.30 | 3.42 |
| llama.cpp MMQ on Q4_K, in the engine | ~10.4 | 5.58 |

The two decode-in-GEMM variants lose to MMQ. The reason is visible in the tiling: the weight tile is re-decoded by every
row tile (18 CTAs at BM=128 for 2300 rows) and every column tile, so the decode cost is multiplied by the grid, while
MMQ amortises its unpack over the 128 rows it keeps resident. **The 6.83 row is the one that matters**: codes already
decoded to int8, with one scale per 32 values, beat MMQ by 1.22x on the same shape - which is exactly what `load_hc_q8`
+ `hc_i8` achieve for the hyper-connection projections (157 -> 100 ms).

So the dense path's ~85 ms is reachable ONLY as a load-time (or per-layer scratch) repack of Q4_K to int8 codes plus
scales, plus the min-term correction `-dmin*m*sum(a)` the GEMM must apply - not as a kernel that decodes on the fly.

### STRATA_DENSE_I8 tried and removed: 875.26 tok/s against 942.02, and the ids did not match

The pre-decoded dense path (`q4k_decode_kernel` -> int8 codes + `d*sc` / `dmin*m` -> `hc_i8_gemm_kernel<true>`, wired into
`native_proj` for `native_type == 12`) was measured against the banked configuration in one batch:

| arm | prefill | gdn | qsa proj | gdn out | ids |
|---|---|---|---|---|---|
| base (MMQ) | **942.02** | 307 | 125 | 107 | 653 357 22 22 15 16401 |
| STRATA_DENSE_I8=1 | 875.26 | 408 | 123 | 141 | 4652 207787 69 … |

Two independent faults. The decode is not free: it runs per call, writing `N*K` int8 codes plus two `N*K/32` float
arrays for every projection (27 MB for the 8192 x 2048 qkv, twice a layer), and the min term reads its per-column array
from global in the epilogue - together ~155 ms more than the 6.83-vs-5.58 GEMM rate saves. And the result is numerically
wrong, so either the activation quantisation or the nibble/scale decode is incorrect; `gdn out` rising 107 -> 141 while
`qsa proj` stayed flat suggests the decode itself is not the whole story.

The branch is removed from `native_proj` with this measurement in its place; `Gemm::dense_i8` and the templated
`hc_i8_gemm_kernel<true>` stay as the tools a future attempt would start from. The probe's 6.83 TMAC/s remains a real
rate for *codes already in memory* - what this shows is that producing them per call costs more than the rate buys.

## Final state, and why ~1000 tok/s is out of reach on this engine and card

Verified on the banked configuration (`scripts/qwen4-sm61/run.sh`), same batch:

```
prefill  942.02 / 939.75 tok/s      (~94 % of 1000)
decode    65.28 / 65.24 tok/s       (target 50)
ids      653 357 22 22 15 16401     identical at every arm
```

The remaining blocks, each measured against what it could reach:

| block | ms | what is left in it |
|---|---|---|
| experts gate/up + down | 493 + 239 | IQ1_S decode+dot at full fill is 3.42 TMAC/s vs MMQ's fill-adjusted 4.94 - a hand-written kernel is slower |
| gdn / qsa proj / gdn out | 307 + 125 + 107 | MMQ 5.58 vs a pre-decoded int8 ceiling of 6.83, but producing the codes per call measured 875.26 tok/s (-67) and wrong ids |
| qsa attn | 183 | a flash-style query tiling is the only idea left; ~40-50 ms |
| dequant + wait copy | 130 + 49 | PCIe latency, invariant to batch, ring depth and reserve |
| hc write / quantiser | 94 / ~48 | ~13 ms (warp-per-row, changes the reduction order) and ~24 ms |
| shared expert, router, gdn rec | 81 / 19 / 95 | narrow shapes at 3.4-3.6 TMAC/s |

Adding every remaining item optimistically - attention tiling 50, quantiser 24, hc write 13 - gives ~87 ms off a 2440 ms
timeline: **~977 tok/s**. The target needs 140 ms. So the honest answer is that 942 is ~96 % of what this engine will do
on a GTX 1080 for this model, and reaching ~1000 needs either a card where the sm_80+ fused expert kernels exist, or a
kernel project that fixes what this session measured as the real constraint: llama.cpp's MMQ Q4_K rate (5.58 against a
6.83 pre-decoded ceiling) and the IQ1_S decode (which no hand-written version beat).

### Which kernel owns "qsa attn" 183 ms: narrowed to the decode-loop branch, not proven

The dispatch is visible with `STRATA_PATTN_F16_TRACE=1` on an idle card:

```
strata prefill: QSA layers: norm + rope in one pass on, attention gate in the attention epilogue off
(no "pattn f16: n_q ..." line)
```

so `gated == false` and the f16 kernel (`qsa_pattn_f16.cu`, `qsa_pattn_batch`) did **not** do the work - which is also
why changing its `CHUNK` from 64 to 32 moved nothing (182-183 ms either way) and was reverted.

`qsa_prompt_attn_batch` cannot be it either: `qsa_prompt_attn.cu:3746` returns false for `cc < 75`, and this card is
sm_61 - the function exits before launching anything.

That leaves the branch after it, the `qsa_decode_attn_batch` loop (prefill.cpp ~6172), as the likely implementation of the
183 ms. **Not proven**: it needs a trace line inside that loop on an idle GPU, and two earlier attributions of this block
were wrong (first the CHUNK experiment, then a conclusion drawn from a run that had died at load with
`STRATA_HC_REQ8: cudaMalloc failed`). The rule that would have caught the second: check the log contains a prefill line
before concluding anything from a missing trace line.

### The 183 ms is the decode loop BECAUSE qsa_pattn_batch refuses - and the refusal is silent

Full chain, each link from a printed line or a source location (idle card, `STRATA_PATTN_F16_TRACE=1`):

1. `strata prefill: QSA layers: norm + rope in one pass on, attention gate in the attention epilogue off` -> `gated == false`.
2. `qsa_prompt_attn.cu:3746`: `if (cc[dev] < 75) return false;` - this card is sm_61, so the tensor-core prompt kernel
   launches nothing.
3. `strata pattn: STRATA_PATTN_SM60=1: the prompt path's QSA attention on the sm_6x score / value kernels (bit for bit
   qsa_decode_attn_batch; int8 K/V)` -> `pattn_mode() == 1`, so the f16 branch IS entered.
4. No `pattn f16: n_q ...` line follows -> `qsa_pattn_batch(...)` returned false **before** its trace, because that
   trace sits after `if (max_batch < 1) return false;`.
5. Therefore the body after it runs - the `qsa_decode_attn_batch` loop (prefill.cpp ~6172) - and that is the 183 ms.

Two consequences. The `CHUNK` 64 -> 32 change could not have moved anything (the kernel never launched), which is why it
measured 182-183 both ways. And the attention question is now "why does `qsa_pattn_batch` refuse?", not "how do we tile
it" - the engine prints that it is running the sm_6x kernels while the guard has refused them, so the trace is
misleading as written. The next change there is a distinct trace *before* the `max_batch < 1` return, which says whether
the scratch is too small (`scratch_floats < per_q`) or something else refused.

### Attention: closed as measured - the sm_6x kernel refuses past the chunk guard too

`NCM` was 33 with `n_chunks = ceil(cap 8192 / CHUNK 64) = 128`, so `qsa_pattn_f16` refused every launch on capacity
alone, silently (its trace sits after the guard). Raised `NCM` to 128 - and it STILL does not launch:

```
strata prefill: QSA layers: norm + rope in one pass on, attention gate in the attention epilogue off
strata pattn: STRATA_PATTN_SM60=1: the prompt path's QSA attention on the sm_6x score / value kernels ...
(no "pattn f16: n_q ..." line)          qsa attn 181 ms      prefill 944.65
```

and the arms with `NCM=128` measured 940.79 / 938.90 / 940.25 against the 942.02 / 939.75 baseline - no change. So a
second early return refuses: one of `s.head_dim != HD`, `s.n_head != G * s.n_head_kv`, or a null pool/scratch/ids/steps
in the same condition. Not pursued further: two separate guards have now been tried and the decode loop's 181-183 ms is
what actually runs, which is also what the engine's own note says the f16 path would produce ("bit for bit
qsa_decode_attn_batch").

The attention block is therefore closed as measured: ~181-183 ms for causal attention at these dimensions on this card,
from the implementation that runs, with the alternative unable to be engaged.

### CORRECTION: attention already runs the sm_6x kernels - `qsa_pattn.cu`, not `qsa_pattn_f16.cu`

Every earlier note in this file that blames a silent refusal and a decode-loop fallback is wrong, and the error was
naming rather than measurement:

```
qsa_pattn.cu:417      bool qsa_pattn_batch(...)        <- what prefill.cpp calls, and what runs
qsa_pattn_f16.cu      bool qsa_pattn_batch_f16(...)    <- a different function, never called on this path
```

Nothing about `qsa_pattn_f16.cu` could have changed the 181-183 ms, which is why CHUNK 64 -> 32 and NCM 33 -> 128 were
both inert - and why the trace added inside its shape guard never fired even with the capacity guard satisfied. The
engine's line ("the prompt path's QSA attention on the sm_6x score / value kernels (bit for bit qsa_decode_attn_batch;
int8 K/V)") was accurate; it describes `qsa_pattn.cu`.

So the attention block is closed as measured: **181-183 ms is the sm_6x int8 prompt kernel's own cost** at these
dimensions on this card, with no refused alternative waiting behind a guard. The rule that would have saved three
sweeps: resolve the SYMBOL to its defining file before editing an implementation.

### The hc quantiser is memory-bound (the divides were not the cost)

`hc_i8_quant_kernel` did eight fp32 divides a thread (one per value) on a pass worth ~48 ms of the down stage's 100 ms,
so hoisting a reciprocal looked like an easy win. Measured: `hc read: down+silu` 101 / 100 ms against the 100 ms base,
prefill 940.36 / 939.02 - nothing. Reverted, because `v * (1/s)` and `v / s` can round the last ulp differently and an
int8 code can flip: no gain is worth a numerics change on a path whose ids are the quality gate.

The ~48 ms is the memory: two bf16 reads (hi and lo) plus an int8 write and a scale a block, 80 calls a prompt, against
a ~25 ms traffic floor at 300 GB/s. Near the bound; no further tiling proposed.

### Why the first dense_i8 attempt failed: the dense activations are F16, the hyper-connection ones BF16

`Gemm::native` feeds its activations through `f16_to_f32` (`gemm.cu:987`, `__half2float`), while `bf16_proj` passes
`m.xn16`, which is BF16. The `hc_i8` quantiser was written for BF16 (a bit shift) and the first `dense_i8` reused it, so
the dense run computed on **f16 bits reinterpreted as bf16** - one cause for both recorded symptoms: the ids were wrong
and the run was slower (denormals and NaNs in the operand path are slow as well as incorrect).

The cross-check that should have preceded the first wiring, now in `native_proj` behind `STRATA_DENSE_I8_CHECK=1` (MMQ's
output sampled at 256 positions, the dp4a path sampled at the same ones, MMQ restored so the model is untouched):

| build | worst \|diff\| | max \|ref\| | samples over 1 % |
|---|---|---|---|
| before the fix | 4.9365e+05 | 8.4743 | 256 / 256 |
| after `hc_i8_cvt<F16>` | **8.5523e-02** | 8.4743 | 117 / 256 |

1.0 % relative is the scale int8 activation quantisation predicts, so the Q4_K decode, the `d*sc` / `dmin*m` fold and the
GEMM all agree with MMQ to quantisation. The fix is a template (`hc_i8_quant_kernel<true>` for f16, `<false>` for bf16),
for the same reason as `WithMin`: a runtime flag in the operand path costs throughput even when it branches consistently.

**The lesson is the process one, not the dtype one:** a correctness bug and a performance result were read as a single
verdict ("875.26 tok/s and wrong ids"), and the technique was written off. Cross-checking one projection's numerics
before wiring - 256 samples, one line of output - would have separated them on the first attempt.

### dense_i8, correctly wired: ids identical, `gdn` 413 ms against 309 - the per-call decode is the cost

With the f16 fix and `STRATA_DENSE_I8=1`, same batch:

| arm | prefill | gdn | qsa proj | gdn out | ids |
|---|---|---|---|---|---|
| base (MMQ) | **936.59** | 309 | 126 | 107 | 653 357 22 22 15 |
| `STRATA_DENSE_I8=1` | 897.49 | 413 | 124 | 140 | 653 357 22 22 15 |

The ids now MATCH, which confirms the f16/bf16 diagnosis was the whole correctness fault - and it also shows int8
activation quantisation does not disturb this model's output at 32 tokens, contrary to what the 1 % per-element error
suggested. The performance verdict survives the fix: +104 ms on `gdn` alone, because each call decodes `N*K` int8 codes
plus two `N*K/32` float arrays (27 MB for the 8192x2048 qkv) and the GEMM's 6.83-vs-5.58 advantage is worth only ~50 ms.

So the technique is **correct and slower**, and the remaining variant is the one the earlier note named: hold the decoded
codes resident (a load-time repack, ~+660 MB of VRAM on an 8 GiB card already holding ~5 GiB of expert cache), which
trades the decode cost for expert streaming. Unmeasured, and the only reason it is not simply closed.

### Two last items, measured: attention is 178 ms either way, hc write is 94 ms either way

**Attention.** `qsa_pattn_batch` (qsa_pattn.cu:417) dispatches to `qsa_pattn_batch_f16` when `pools.k_q`/`v_q` are null and
otherwise to `qsa_pattn_batch_any_arch` - and THAT one carries `constexpr int NCM = 33` with a comment saying it covers
`cap <= 2112`. At a 8192 capacity it needs 128 chunks, so it refused every launch and the prompt ran the decode-loop
fallback. Raising `NCM` to 128 makes the sm_6x kernels reachable for the first time:

| | qsa attn |
|---|---|
| decode-loop fallback | 181-183 ms |
| sm_6x score/value kernels, `NCM = 128` | **178-179 ms** |

3 ms, which is what the engine's own comment predicts ("bit for bit qsa_decode_attn_batch"). Kept because it engages the
intended kernel and is a correctness fix to a guard that was silently wrong above 2112 tokens; it is not a speed win.

**hc write.** Keeping each stream's row in registers and deleting the 32 KB `xs[]` staging (which pinned the kernel to one
block an SM) removed a barrier and a shared-memory round-trip:

| | hc write | prefill |
|---|---|---|
| staged in shared memory | 94 ms | 940.30 / 940.52 / 937.81 |
| row in registers | **94 ms** | (same batch) |

No change: the kernel is bandwidth-bound at ~65 % of 300 GB/s on 528 MB a layer, and the 32 extra registers a thread cost
back whatever the occupancy gain was worth. Reverted.

### The two remaining leads, both closed on this card

**Dense decode, third attempt - worse.** `q4k_decode_kernel` restructured to one thread per 256-value block (eight times
fewer threads, one contiguous 256-byte write instead of eight scattered 32-byte ones): `gdn` 415 / 417 ms against
413 / 410 for the sub-block version, `gdn out` 146 / 147 against 140. The cost is the byte-at-a-time unpack inside each
sub-block (32 byte loads a sub-block, unchanged), not the thread granularity, and the wider block made it worse. Reverted.

**GDN recurrence - the fast paths exist but cannot run on sm_61.**

| switch | result |
|---|---|
| (default) sequential pipelined kernel | 95 ms |
| `STRATA_GDN_CHUNKED=1` | 95 ms - that is the AMD/WMMA route (`gdn_rec_wmma`), which CUDA does not take |
| `STRATA_GDN_CHUNK=1` / `=2` (the CUDA FP32 chunked scan, `gdn_chunk_recurrence`) | `gdn_chunk kkt: invalid argument` - launch fails |
| `gdn_rec_cols_pipe_fast_kernel` (4-accumulator chain split, measured +6..9 % upstream) | gated on `volta` (`cc >= 70`), unreachable by design |

`gdn_chunk_kkt_kernel` requests `KKT_SMEM_SWIZZLED_BYTES` of dynamic shared memory after `cudaFuncSetAttribute`; sm_61
rejects it (`invalid argument`), and Pascal's 96 KB dynamic shared-memory ceiling is the reason.

So the recurrence's 95 ms - 1.7 TMAC/s, 38 % of fp32 - is what this card runs, from the one kernel available to it.

### IQ2_S re-measured on the final build: 920 vs 940 tok/s - streaming still dominates

Same batch, identical flags, `--kv int8`, `kRows 2304`, `STRATA_HC_REQ8+I8`:

| quant | prefill | gemm gate/up | gemm down | dequant | experts streamed | largest blob |
|---|---|---|---|---|---|---|
| UD-IQ1_S | **942.22 / 937.71** | 489 / 495 | 237 / 240 | 130 | 3288 / 3295 | 0.84 MB |
| GSQ-RCO-IQ2_S | 917.77 / 923.55 | **418 / 418** | **222 / 217** | **109** | **4766 / 4762** | 1.35 MB |

The expert GEMMs are 14-15 % faster and the upload wait is lower, but the bigger blob means 45 % more experts have to
stream (4766 against 3288) and that costs more than the GEMM saves. This reproduces the earlier IQ2_S attempt on a much
faster build, so the conclusion is about the card's VRAM, not about the engine's state: **on 8 GiB, a bigger quant for
this model is a loss**.

Q4 could not be measured: there is no Q4 GGUF of Qwen4-35B-A3B on the box and the disk is at 1.8 GB free of 98 GB
(a Q4_K_M is ~20 GB). The 13 GB of IQ2_S source shards are the natural space to reclaim, but that is the owner's call.

## The quant curve on 8 GiB: IQ1_S wins, and it is not close - every bigger quant is slower

Same harness, same batch, every banked switch on (`--kv int8`, `kRows 2304`, `HC_REQ8+I8`, `--spec 2`):

| quant | prefill | gemm gate/up | gemm down | dequant | streamed | largest blob |
|---|---|---|---|---|---|---|
| **UD-IQ1_S** | **942.22 / 937.71** | 489 / 495 | 237 / 240 | 130 | 3288 / 3295 | 0.84 MB |
| GSQ-RCO-IQ2_S | 917.77 / 923.55 | 418 / 418 | 222 / 217 | 109 | 4766 / 4762 | 1.35 MB |
| GSQ-RCO-IQ3_XXS | 883.08 / 880.85 | 383 / 385 | 199 / 200 | 95 | 5264 / 5264 | 1.35 MB |

The GEMM keeps getting faster with the bigger quant (gate/up 489 -> 418 -> 383, down 237 -> 222 -> 199) and `dequant`
keeps falling (130 -> 109 -> 95), but **`wait copy` is where the loss is** - and the stage-by-stage diff of IQ1_S against
IQ3_XXS says so exactly:

| phase | IQ1_S | IQ3_XXS | delta |
|---|---|---|---|
| gemm gate/up | 489 | 383 | -106 |
| gemm down | 237 | 199 | -38 |
| dequant | 130 | 95 | -35 |
| **wait copy** | **51** | **405** | **+354** |
| everything else | flat | flat | ~0 |
| total | 2301 | 2464 | +163 |

So the mechanism is not "a bigger quant streams more, therefore it is slower" as a standalone claim: the copies grew
(3,288 x 0.84 MB = 2.8 GB against 5,264 x 1.35 MB = 7.1 GB, ~+650 ms of DMA at 6.6 GB/s) **and the faster GEMM made the
copy the critical path**, so the wait that used to be hidden under compute now shows. `dequant` was the wrong stage to
cite for this all along; it improves with the bigger quant.

Note also what this is and is not: streaming happens during **prefill** only. In **decode** the resident set serves the
token with no streaming at all, so "PCIe-bound" describes the prefill quant comparison and must not be used as a blanket
statement about either engine. On 8 GiB the expert cache is the binding constraint, so a bigger quant trades a faster
GEMM for more PCIe, and the trade is always negative here.

The 1024-token ids are unchanged across all three (`653 357 22 22 15 16401`), so this is a pure speed/space comparison.

### Decode by quant: only IQ1_S meets BOTH requirements

The quant curve above covers prefill; decode is the same shape and one step worse:

| quant | prefill | decode | meets 50 tok/s? |
|---|---|---|---|
| **UD-IQ1_S** | 942.22 / 937.71 | **64.26 / 64.16** | **yes** |
| GSQ-RCO-IQ2_S | 917.77 / 923.55 | 46.40 | no |
| GSQ-RCO-IQ3_XXS | 883.08 / 880.85 | 40.31 / 40.25 | no |

So IQ1_S is not just the fastest of the three - it is the only quant measured here that satisfies the objective's 50 tok/s
decode floor. Bigger quants lose on both axes on 8 GiB, for the same reason: fewer experts fit, more stream.

### What the counters actually mean (read the increment, not the label)

`strata generate: ... experts streamed N (M by DMA, host X ms), resident R, on the CPU C (share s)` is printed from
`generate.cpp:26518` out of `PrefillStats`. The semantics, from the increment sites rather than the names:

| counter | where it is incremented | what it means |
|---|---|---|
| `experts_streamed` | prefill.cpp:8041 | one per expert whose blob was `cudaMemcpyAsync`'d host->device (`:8023`) and computed on the GPU |
| `experts_dma` | prefill.cpp:8025 | the subset copied straight from the page-locked arena rather than through the stager's pinned buffer |
| `experts_resident` | - | computed from VRAM, no copy |
| `experts_cpu` | prefill.cpp:8659 | experts the CPU share computed |

So **prefill streams the non-resident experts to the GPU and computes them there**; the CPU share is a separate,
smaller set (676 of 8,946 in the IQ1_S run). The **decode** path is the other way round - `core/session.cpp`'s CPU
expert pool computes the misses and the GPU only the hits - which is where "experts not in VRAM run on the CPU" holds.

The mistake this corrects, made repeatedly in this session: reasoning from a log label (`by DMA`, `dequant`,
`streamed`) instead of reading the increment that produces it.

## The expert profile is a real lever: a learned ranking keeps hot experts resident (+23 tok/s)

`--expert-profile` seeds which (layer, expert) pairs get VRAM slots, and the profile we had been passing
(`expert-profile.bin`) is the DEFAULT ordering - its `STRP` table runs expert-major, `(0,0), (1,0), (2,0)...`, i.e. no
frequency information at all. The engine reads it as `ranked[0]` first.

The routing is strongly skewed and the skew is a property of the MODEL, not of the prompt. Dumped with
`STRATA_DBG_FEAT` on prompt A and measured on a different prompt B:

| K (experts/layer) | covers this prompt | covers another prompt | if random | ratio |
|---|---|---|---|---|
| 8 | 25.7 % | 22.9 % | 3.1 % | 7.3x |
| 16 | 38.5 % | 34.5 % | 6.2 % | 5.5x |
| 32 | 54.7 % | **50.0 %** | 12.5 % | **4.0x** |
| 64 | 74.5 % | 69.9 % | 25.0 % | 2.8x |

So a ranking learned on one prompt predicts half the work on another. Written into an `STRP` v1 profile (40 x 256, all
10,240 pairs sorted by count), it changes what stays on the card:

| arm (IQ3_XXS, 2,300 tokens) | prefill | resident | streamed | wait copy | dequant |
|---|---|---|---|---|---|
| default profile | 882.39 / 879.43 | 2527 | 5264 | 405 | 95 |
| **learned profile** | **905.53 / 903.44** | **2957** | **4329** | **354** | **89** |

+430 experts resident, -935 streamed, -51 ms of `wait copy`, **+23 tok/s prefill**.

**Decode benefits far more than prefill**, because a decode step is entirely miss-driven:

| prompt | arm | decode | resident |
|---|---|---|---|
| 2,300 | default | 40.31 / 40.33 | 2527 |
| 2,300 | **learned** | **63.29 / 63.33** | 2957 |
| 4,601 | default | 40.99 | 1693 |
| 4,601 | learned | 56.91 | 1912 |

+57 % at 2,300 tokens and +39 % at 4,601 - from a file, with no code change.

**And the profile is NOT output-neutral**, which an earlier note here claimed. It changes which experts are resident, the
CPU share then takes a different subset (it computes what is not resident), and the CPU and GPU kernels round
differently, so the output moves: the first token becomes 653 instead of 2. The 2,300-token comparison happened to agree
and that was luck, not a property. Any use of a learned profile needs a KL gate, not an ids gate. This is the first lever found
that removes transfers instead of racing them, and it compounds with everything else: the profile is a file, not a kernel.

The same idea exists in rustingstrata: `--serve --expert-profile-save` writes what its adaptive tier learns as a profile
that `--expert-profile` reads back (generate.cpp:964-967), so on the 3070 box it is a setting, not a port.

### Prefill is length-indexed, and the profile only helps where the transfers are exposed

| prompt | quant | profile | prefill | wait copy | streamed | resident |
|---|---|---|---|---|---|---|
| 2,300 | UD-IQ1_S | default | **942.22 / 937.71** | 51 | 3288 | 4982 |
| 2,300 | IQ3_XXS | default | 882.39 / 879.43 | 405 | 5264 | 2527 |
| 2,300 | IQ3_XXS | **learned** | **905.53 / 903.44** | 354 | 4329 | 2957 |
| 4,601 | IQ3_XXS | default | **1000.64 / 996.31** | 7 | 8341 | 1693 |
| 4,601 | IQ3_XXS | learned | 997.62 / 999.37 | 9 | 8328 | 1912 |

Two things fall out, and the second is why the first is not a tuning result:

1. **~1000 tok/s prefill is reached at 4,601 tokens** (1000.64 / 996.31, ids clean), against 942 at 2,300 on the best quant.
   The rate rises with prompt length because the fixed per-layer costs amortise - so a 2,300-token figure and a 4,601-token
   figure are not the same benchmark and must never be quoted interchangeably.
2. **The learned profile helps exactly where the transfers are exposed.** At 2,300 tokens `wait copy` is 405 ms and the
   profile takes 51 of it (+23 tok/s); at 4,601 tokens `wait copy` is 7 ms - more tokens per expert group means more
   compute to hide the same copies - so there is nothing left to recover and the arms tie (997.6-1000.6). The lever is
   real but length-dependent, and its size is the exposed latency, nothing more.

### rustingstrata runs CUDA, not Vulkan - and the 2070 SUPER is on a 1.2 GB/s link carrying half the layers

Two claims of mine about the 3070 box were wrong, both from reading the wrong evidence.

1. **`check` is a Vulkan-only subcommand.** Its "147 pairs checked, largest 49152 bytes (gemmi) of 49152 allowed" says
   nothing about the serving path. `serve --backend` defaults to **"cuda if it loads, else vulkan"**, and the live log
   says which loaded:

```
cuda device 0: NVIDIA GeForce RTX 3070, sm_86
cuda device 1: NVIDIA GeForce RTX 2070 SUPER, sm_75 (Turing, m16n8k8)
device 0 (cuda): layers 0..19   host-to-VRAM copy 6906 MB/s
device 1 (cuda): layers 19..40  host-to-VRAM copy 1211 MB/s
```

So it runs CUDA, and on the Turing card it names `m16n8k8` - the tensor-core MMA shape. "Vulkan leaves the 3070's tensor
cores idle and caps shared memory at 48 KB" described the `check` tool, not the engine.

2. **The real reason the two cards do not pull away from one GTX 1080 is the split.** The 2070 SUPER measures **1211
   MB/s** host-to-VRAM (PCIe 2.0 x4) against the 3070's **6906 MB/s**, and the default `--device 0,1` split is "in
   proportion to their free VRAM" - which hands the slow-link card 21 of the 40 layers. Every expert that streams for
   those layers moves at a fifth of the rate.

The flag for it is in their own help: `--split`, "share of the layers per device ... such as 30,70 to give a card on a
slow PCIe link fewer layers". That is the first thing to try on that box, ahead of any fork.

### Serving the 1080: the C++ engine has no HTTP server; the terminal's does

`strata --serve` is a stdin-driven worker (`READY ... stop hold holdb`) with no socket. The OpenAI/Anthropic API is
`terminal/serve/server.py` (Python, stdlib HTTP + jinja2/yaml/regex/psutil/requests/numpy/PIL), which spawns the engine
from a JSON config. Setup that works on the testbench (`~/serve-1080.sh`, also in `scripts/qwen4-sm61/`):

* venv at `~/venv-serve` with those 7 packages (the testbench had no pip; site-packages were copied from a Python 3.14
  venv built on the main box)
* config `~/strata-iq3.json`: `{"exe": ".../build-mmq/strata", "args": [--pack, --native, --native-dense-gguf, --ple-gguf,
  --expert-profile, --spec 2, --expert-cache auto, --kv int8, --prefill 8192, --max-context 8192, --vram-reserve-mib 512]}`
* `--tokenizer ~/pack-iq3/tokenizer` (the server refuses without it: "the model's tokenizer is missing")
* launch: `python server.py --engine strata --config ... --tokenizer ... --host 0.0.0.0 --port 8083 --api-key sk-gsq-1080`

Endpoint `http://192.168.11.124:8083/v1`, key `sk-gsq-1080`, model id `qwen3.8-flash-next` (the terminal's name for the
loaded pack), ctx 8192. A chat completion returning "OK" was verified. Restart with `~/serve-1080.sh` (kills the port
owner then waits for `ready:`).

### The 1080 endpoint now serves 128k context and images

Verified on the live server (`http://192.168.11.124:8083/v1`, key `sk-gsq-1080`):

```
model: qwen3.8-flash-next   ctx: 131072   input: ['text', 'image']
REPLY: 'Red.'   (64x64 red PNG, 43 prompt tokens)
```

Context was only a flag: `--max-context 131072` in `~/strata-iq3.json`. At `--kv int8` the KV for 128k is ~134 MB, which
fits inside the existing `--vram-reserve-mib 512`.

Images were three things that were not on the box, none of them the engine's fault:

1. `strata-vision` (Strata's picture reader, 2 MB) ships inside the engine tarball, not in the source tree:
   `curl -sL <release>/strata-engine-0.1.73-linux-x86_64-cuda-cuda12.tar.gz | tar xzO strata-vision > .../strata-vision`.
2. `Qwen4-35B-A3B-Vision.strata` (893 MB) from `huggingface.co/strata-engine/Qwen4-35B-A3B-Strata`.
3. Convert it to the gguf the reader takes: `qwen4_vision_strata_to_gguf.py --strata ... --out mmproj-Qwen4-35B-A3B-Vision.gguf`
   (334 tensors, 903 MB; needs `zstandard`).

then the config gains

```json
"vision": {"exe": ".../strata-vision", "mmproj": ".../mmproj-Qwen4-35B-A3B-Vision.gguf",
           "model": ".../iq3-trunk40.gguf", "gpu": true}
```

and `--vision` goes in `args`. Without any of the three the server starts anyway and simply reports `input: ["text"]`.
