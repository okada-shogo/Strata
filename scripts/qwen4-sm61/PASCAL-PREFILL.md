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

## Stage breakdown (STRATA_PREFILL_TIMING=1, 2300 tokens, chunk 8192)

GPU timeline 4354 ms, wall 4354 ms, host staging 19 ms:

| stage | ms | % | class |
|---|---|---|---|
| gemm gate/up | 1037 | 23.8 | expert |
| gdn | 712 | 16.4 | dense |
| dequant | 470 | 10.8 | expert weights to fp16 |
| gemm down | 437 | 10.0 | expert |
| hc reads (down+silu/up/inject/mix) | 454 | 10.4 | dense |
| qsa attn | 317 | 7.3 | dense |
| qsa proj | 249 | 5.7 | dense |
| gdn out proj + recurrence + conv | 302 | 6.9 | dense |
| router + shared | 122 | 2.8 | dense |
| hc write, gather, combine, ple, ... | ~150 | 3.4 | mixed |

Expert work = gemm gate/up + down + dequant = **1944 ms (45%)**. Dense/attention = gdn, qsa, hc,
router = **~2050 ms (47%)**.

## Consequence for the target

- A perfect expert path (tile at 1.97x plus no dequant) removes ~1000 ms: 4354 -> ~3350 ms -> **~690 tok/s**.
- Reaching 1000 tok/s needs 2300 tokens in ~2300 ms, i.e. **~2 s off a 4.35 s timeline**: the dense half
  must come down too (gdn 712, hc 454, qsa 566, out proj 186).
- llama.cpp reaches 998 tok/s on this card with the same model, so the ceiling exists - it does it with a
  fully tuned prompt kernel set, not with this engine's GDN/QSA/hyper-connection prompt path.

So the remaining 2x is two ports, not one: a Pascal expert tile (45% of the timeline) **and** a Pascal
dense/attention prompt path (47%). That is why the per-expert tile measured +0-5.6%: 45% of 4354 ms is
1944 ms, and the tile saved at most ~5% of the whole, i.e. ~200 ms of it.

## GDN on Pascal: the chunked scan never runs (tested)

`gdn_chunk.cu` stages its KKT tile as `2 * CH * (S + 1) * 4` bytes = 66,048 B at CH=64, past Pascal's 48 KiB
per-block opt-in; the q4lite fork's comment records the same refusal ("gdn_chunk kkt: invalid argument").
Halving to `CH = 32` (33,024 B, fits) changes nothing measurable:

```
CH=64: prefill 519-535 tok/s, gdn 712 ms (16.4%)
CH=32: prefill 514.7 tok/s, gdn 712 ms (16.4%)   <- identical, build ok
```

So on sm_61 the GDN stage is the per-token path regardless, and the fast chunk scan is not merely shared-memory
blocked - it is not entered at all. Making GDN fast means porting the q4lite fork's single-warp split recurrence
(engine/src/q4lite/q4_gdn.cu:707: 512 CTAs of 32 threads, state in registers, one launch over all tokens) into
this engine's prefill, which is a separate kernel project from the shared-memory tweak.

## Feasibility bound for ~1000 tok/s (measured stages)

Timeline 4354 ms for 2300 tokens = 528 tok/s. To reach 1000 tok/s the run must fit in 2300 ms, i.e. **2054 ms
must go**. The measured blocks: experts 1944 ms (45%), dense 2050 ms (47%), other 360 ms.

| hypothetical | prefill |
|---|---|
| experts perfect (1944 -> 700) | 740 tok/s |
| GDN free (712 -> 0) | 632 tok/s |
| GDN ported 712 -> 300 | ~600 tok/s |
| **entire dense half free (2050 -> 0)** | **998 tok/s** |

So 1000 tok/s needs the whole dense half to be essentially free. No single kernel - GDN, QSA, hyper-connections or
the expert tile - reaches it; each is 10-25% of the timeline.

The hardware is not the limit: llama.cpp does **998 tok/s** on this same GTX 1080 with this same Qwen4 UD-IQ1_S,
and 14.2 tok/s decode. Strata's decode is 5x better (73.5) and its prefill is 2x worse (528). The prefill gap is
this engine's dense prompt implementation (GDN per-token fallback, QSA projections, hyper-connection reads), not
Pascal's arithmetic throughput.

=> Reaching ~1000 prefill means rewriting the dense prompt path to llama.cpp-class efficiency, not porting one
kernel. That is the decision on the table; the per-block ports each buy 5-10%.

## Correction: the "gdn" 712 ms is projections, not the recurrence

`prefill.cpp` marks the stage names itself:

```
pt.mark(kPfGdn, cs);        // QKV + gate projections
pt.mark(kPfGdnConv, cs);    // "gdn" is the projections in; the rest on their own lines
```

so the timeline's `gdn 712` = **dense projections**, and the recurrence is the separate `gdn recurrence 95 ms`.
Porting q4lite's split recurrence (`q4_gdn.cu:707`, one launch over all tokens, state in registers) can only
replace the 95 ms block: at best ~48 ms of 4354 ms = **1.1%**, not 16%.

The dense half is dominated by GEMM projections: gdn 712 + qsa proj 249 + gdn out proj 186 = **1147 ms (26%)**,
plus attention 317, hyper-connection reads/writes 563, router 122. Closing the 2x therefore means a faster dense
**GEMM** path (this build has no MMQ: `mmq_absent.cpp`; dense weights are dequantised to fp16 and handed to cuBLAS),
not a GDN kernel.

## The root cause: MMQ and Pascal never coexisted in this project

| tree | llama.cpp MMQ | sm_60/61 support | q4lite engine |
|---|---|---|---|
| **v0.2.15** (last with MMQ) | yes - 115 mmq-named files | **no** (0 hits for sm60/compute_61) | **no** |
| **v0.2.16** onward | deleted; CI test `check_no_mmq.py` enforces its absence | yes | yes |
| current `qwen4-gguf` | 15 mmq-named files, all stubs (`mmq_absent.cpp`) | yes | yes |

MMQ left in 0.2.16 ("llama.cpp's MMQ left the tree in 0.2.16", `engine/cmake/backends/cuda.cmake:99`); Pascal
support (`STRATA_EXPERIMENTAL_SM60`, q4lite) arrived later. So **no release, tag or binary ever had both**, which is
exactly why llama.cpp does 998 tok/s prefill on this card while this engine does 528: llama.cpp runs dense GEMMs on
dp4a MMQ, and this engine's dense prompt path is dequantise-to-fp16 + cuBLAS on Pascal.

Reaching ~1000 prefill means backporting MMQ (or an equivalent dp4a grouped GEMM) into the current tree: merge two
diverged lines of history, rewire `moe_mmq.hpp`'s plan, and disable the `no_mmq_symbols` CI test on that branch. It is
a port of llama.cpp's prompt kernel set, not a tuning exercise - and it is the only route the measurements support.

## MMQ backport attempt: it is a ggml version merge, not a file copy (tested)

Sources are recoverable: at v0.2.15 the MMQ stack is header-only templates
(`third_party/strata-ggml/ggml/src/ggml-cuda-tq/{mmq.cuh,mmq-load-tiles.cuh,mmq-vec-dot.cuh,mmq-config-pascal-dp4a.cuh}`,
18 files, 772 KB) plus a 615-line launcher `src/prefill/moe_mmq.cu` and `moe_mmq_tab.{cuh,hpp}`. That launcher has
zero dp4a/Pascal code of its own - it drives llama.cpp's templates.

Copied into the current tree and built for sm_61 (`-DSTRATA_ENABLE_CUDA=ON -DSTRATA_EXPERIMENTAL_SM60=ON
-DCMAKE_CUDA_ARCHITECTURES=61 -DSTRATA_GEOMETRY=q4_lite`, g++-13), the errors walk straight into a ggml version gap:

```
1) moe_mmq.cu:6: fatal error: common.cuh: No such file or directory
   -> common.cuh lives only in v0.2.15's ggml-cuda/ (the current tree deleted that backend)
2) (with -I v0.2.15/ggml-cuda) common.cuh:3: fatal error: ggml.h: No such file or directory
   -> the 0.2.15 ggml headers, from a different ggml (current tree vendors ggml 0.24.0)
```

So the port needs the whole 0.2.15 ggml CUDA backend (`common.cuh`, `ggml.h`, and the host symbols `ggml_cuda_host.cu`
supplied) vendored beside ggml 0.24.0 and reconciled with it. That is a version merge of two ggml trees plus the
`moe_mmq.hpp` contract drift (+229 lines since v0.2.15), not a copy of 18 headers. Nothing was committed from this
attempt; `build-sm61g` (the working engine) is untouched and `build-mmq` is the failed experiment.

### The include chain, step by step (four iterations, each reveals the next removal)

```
1) moe_mmq.cu:6  common.cuh            -> only in v0.2.15's ggml-cuda/ (backend deleted from this tree)
2) common.cuh:3  ggml.h                -> v0.2.15's ggml; this tree vendors ggml 0.24.0
3) common.cuh:4  ggml-impl.h           -> same, added v0.2.15/ggml/src to the include path
4) moe_mmq.cu:13 strata/prefill/moe_iq4_w4a8.hpp -> a header the CURRENT tree removed from the contract
```

Step 4 is the decisive one: after supplying both old ggml trees, the launcher asks for an engine header that this tree
no longer has. v0.2.15's MMQ is written against v0.2.15's engine *and* v0.2.15's ggml; the current tree moved both.
Completing it means merging the two engine contracts (+229 lines on moe_mmq.hpp) and two ggml trees, then making the
result build for sm_61 where the MMQ templates' Pascal configs have never been compiled in this project.

## CORRECTION - the merge is done: the pins are the same, so nothing had to be merged

The section above is wrong, and the way it was wrong is worth keeping. It concluded "a version merge of two ggml
trees" after reading two include errors. It never checked the pins:

```
v0.2.15  third_party/ggml/VERSION.txt           3cf03257f219afbe7334045ff7c6a06ac68c627d  Sun Sep 20 2026
current  engine/third_party/ggml/VERSION.txt    3cf03257f219afbe7334045ff7c6a06ac68c627d  Sun Sep 20 2026
v0.2.15  third_party/strata-ggml/UPSTREAM.md    pin: 3cf03257f219afbe7334045ff7c6a06ac68c627d
```

The "older ggml" whose headers the port kept asking for **is this tree's ggml**, byte for byte: `ggml.h` diffs clean
against v0.2.15's. Only llama.cpp's `ggml-cuda/` subfolder was missing, and it is from that same commit. So the restore
is a copy plus one compile shim, not a merge - and the `moe_mmq.hpp` "contract drift" was never in the way: v0.2.15's
launcher compiles against the current header unchanged.

**Rule this buys:** before calling two trees different versions, compare their pins. `git show <tag>:<path>/VERSION.txt`
is one command, and it decides whether a port is a copy or a merge.

## MMQ restored: prefill 535 -> 656-658 tok/s, decode 73.5-78.1 (measured 2026-12-13)

Four changes, all in the tree:

1. `engine/third_party/strata-ggml/ggml/src/ggml-cuda/` - llama.cpp's MMQ prompt kernels as they were at v0.2.15
   (756 KB: `mmq.cuh`, `mmq-load-tiles.cuh`, `mmq-vec-dot.cuh`, `vecdotq.cuh`, `mma.cuh`, `common.cuh`, `quantize.cu`,
   the per-arch config tables including `mmq-config-pascal-dp4a.cuh`, and `template-instances/`). Same pin as the
   surrounding ggml, so it sits in the tree it belongs to.
2. `engine/src/prefill/{moe_mmq.cu,moe_mmq_tab.cuh,moe_mmq_tab.hpp,moe_iq4_w4a8.cu,ggml_cuda_host.cu}` - v0.2.15's
   launcher and host shims, compiled in place of `mmq_absent.cpp` (which answered "no MMQ" to every query).
3. `engine/src/prefill/mmq_link_shim.cu` - the four ggml type helpers this tree has no ggml library for
   (`ggml_type_name` / `ggml_type_size` / `ggml_blck_size` answer from `strata::quant::type_info`, `ggml_abort` prints
   and aborts) and the NVFP4 entry points, which report **unavailable**: FP4 MMA exists only on sm_120a.
4. **IQ1_S**, the piece that makes this UD-IQ1_S run: llama.cpp's Pascal dp4a config table already carries IQ1_S tiles
   (`mmq-config-pascal-dp4a.cuh` lines 150-153, J = 8/16/32/64), but v0.2.15 never instantiated the case, so
   `mmq::supported()` did not list it and no layer could choose it. `mmq-instance-iq1_s.cu` (one `DECL_MMQ_CASE`) plus
   the type in `supported()` and in the launcher's dispatch switch turns it on.

Measured, GTX 1080, 2300 tokens, chunk/ctx 8192, `STRATA_PF_FEWROWS=1`, `kFewRows=32` (the config of the verified
baseline), `STRATA_PREFILL_TIMING=1`:

| | prefill | decode | expert gate/up | expert down | dequant | experts total | GPU timeline |
|---|---|---|---|---|---|---|---|
| before (dequantize + FP16 GEMM) | 514.7-535 | 73.46 | - | - | - | 1944 ms | 4354 ms |
| **after (MMQ dp4a)** | **656.5-658.3** | **73.5-78.1** | 525-529 | 259-261 | 130-132 | **988 ms** | **3357 ms** |

The expert half is **1.97x faster** and the dense half is untouched, so the remaining budget is unchanged:
`gdn 741, qsa proj 260, qsa attn 317, hyper-connections 570, router 124` = ~2380 ms of the 3357 ms. Output ids are
identical to the pre-MMQ run: `653 357 22 22 15 16401 24460 ...` (the q8_1 activations change the arithmetic, not the
greedy choices here).

A/B arms, each slower than the defaults and byte-identical in output:

| arm | prefill |
|---|---|
| defaults (CPU share on, no MMQ flags) | **656.5-658.3** |
| `STRATA_PREFILL_CPU_SHARE=0` | 642.3 |
| `+ STRATA_MMQ_DIRECT=1` | 636.4 |
| `+ STRATA_MMQ_GROUP_SORT=1` | 636.7 |

Two repo guards are off on this branch by design: `no_mmq_symbols` and `no_ggml_symbols` assert the binaries hold no
llama.cpp MMQ / ggml names, which this build now does. `-DSTRATA_MMQ_SYMBOL_CHECK=ON` restores them for a tree that
removes the MMQ sources again.

### What this does not fix

1000 tok/s needs 2300 ms of prompt work; this is 3357 ms. The expert half that MMQ halved is now 29 % of the timeline,
and the dense half (~2380 ms) is larger than the entire 1000 tok/s budget on its own. The remaining 2x is the dense
prompt path - `gdn` projections, QSA projections/attention, hyper-connections, router - not the experts.

## The dense half, first lever: the projections were Q4_K all along (658 -> 817 tok/s)

`Gemm::native_mmq` (the dense dp4a product) existed but could not run, for three separate reasons, each a leftover of
the 0.2.16 MMQ removal:

1. it was compiled only under `#if defined(STRATA_PREFILL_MMQ) && defined(__HIPCC__)`, and `STRATA_PREFILL_MMQ` was a
   CMake option that 0.2.16 deleted - so on CUDA the code did not exist at all;
2. `mmq::f16_to_f32` / `mmq::set_bounds` (its two helpers in `moe_mmq.cu`) were behind a `#if defined(__HIPCC__)`
   guard of their own, so even compiled it would not link;
3. `mmq::supported()` lists the K-quant tiles (Q4_K, Q5_K, Q5_1, Q6_K) only under `STRATA_MMQ_KQUANTS`, another
   deleted option - and a UD-IQ1_S pack's **dense** projections are Q4_K, while its experts are IQ1_S/IQ2_XXS, so the
   expert work alone could never reach them.

All three are one line each in `engine/cmake/backends/cuda.cmake` (`STRATA_PREFILL_MMQ=1` on `strata_prefill`,
`STRATA_MMQ_KQUANTS=1` on `strata_pf_own`) plus widening the guards in `gemm.cu` and `moe_mmq.cu`. At runtime
`STRATA_DENSE_MMQ=1` asks for it and `STRATA_MMQ_KQ=1` opens the K-quant tiles (`kq_ok()`).

Measured on the 1080, 2300 tokens, chunk/ctx 8192, `STRATA_PF_FEWROWS=1`, `kFewRows=32`:

| | base (experts on MMQ) | + dense MMQ (K-quants) |
|---|---|---|
| prefill | 657.9 tok/s | **816.9 tok/s** |
| decode 64 | 73.4 tok/s | 73.3 tok/s |
| GPU timeline | 3496 ms | **2679 ms** |
| gdn (qkv+gate) | 741 | 311 |
| qsa proj | 260 | 128 |
| gdn out proj | 189 | 109 |

Output ids are identical to the base run (`653 357 22 22 15 16401 24460 ...`), which matters here: MMQ quantises the
activations to q8_1, so an identical greedy continuation is a real check that the new products are sane, not just fast.

What is left in the 2679 ms: experts 938 (gemm gate/up 518, down 256, dequant 129, combine 35), hyper-connections 557
(write 109, read down+silu 184, up 114, inject 90, mix 60), qsa attn 314, gdn 311, router 113, gdn out 109. 1000 tok/s
needs ~2300 ms, so the remaining 2x is now hyper-connections + attention + the expert GEMMs, in that order of size.

Reproduction: `scripts/qwen4-sm61/run.sh` sets both variables; a bare engine run needs
`STRATA_DENSE_MMQ=1 STRATA_MMQ_KQ=1` in the environment.

## fp16 prompt attention: validated, 314 -> 239 ms, prefill 812 -> 841 tok/s

The fast sm_6x prompt kernels (`qsa_pattn.cu`) are int8-only, so an fp16 KV cache fell back to the decode kernel 32
queries at a time: 314 ms of the timeline. `qsa_pattn_f16.cu` is the same score/value pair with the K rows staged as
halves and V read as halves (nothing quantized).

Getting it right took a correction. The first version was wrong (one bug: the G==8 branch had been transcribed with the
G==12 code, writing two heads per lane instead of one, which corrupted half the scores), and the check that should have
caught it was itself broken (device-side reduction, raced against the engine's non-blocking stream, result buffer never
written). The number that decides correctness is now computed **on the host** with the sample values printed beside it:

```
pattn f16 host check: max |diff| 0 at 0 (query 0 head 0 dim 0): mine -0.15222168 decode -0.15222168
```
over 3,137,536 values, 10 of 10 QSA layers. End to end, four arms at 2300 tokens produce the same output ids
(`653 357 22 22 15 16401 24460 24332 ...`):

| arm | attention | prefill |
|---|---|---|
| decode fallback, CPU share off | 315 ms | 792.6 |
| **fp16 kernels, CPU share off** | **241 ms** | **809.4** |
| decode fallback, default | 315 ms | 812.3 |
| **fp16 kernels, default** | **242 ms** | **833.0** |

Three repeats of the default configuration: **841.0 / 840.3 / 836.1 tok/s**, attention 239-240 ms, identical output.
`run.sh` sets `STRATA_PATTN_SM60=1`.

Remaining timeline (2679 -> 2604 ms): experts 938, hyper-connections 557, attention 239, gdn 311, router 113.
## fp16 prompt attention: the kernel is written and 133 ms faster, but the reference is batch-dependent

The fast sm_6x prompt kernels (`qsa_pattn.cu`) are int8-only, so an fp16 KV cache fell back to the decode kernel 32
queries at a time: 314 ms of the 2679 ms timeline. `qsa_pattn_f16.cu` is the same score/value pair with the K rows
staged as halves and V read as halves (nothing quantized).

Measured, 2300 tokens, chunk/ctx 8192, kFewRows 32, dense MMQ on, `STRATA_PATTN_SM60=1`, `--kv fp16`:

| | attention | prefill |
|---|---|---|
| decode fallback | 314 ms | 818.6-791.7 tok/s |
| **fp16 kernels** | **242 ms** | **849.3 / 824.5 / 829.5 / 825.4 tok/s** |

Correctness: NOT correct. The first version of the check compared the two kernels with a device reduction and reported
`max |diff| 0` for every layer; the sample values printed beside it disagreed, and a host-side comparison (no kernel,
no race) gave the real numbers:

```
pattn f16 host check: max |diff| 3.00025439 at 2460669 (query 600 head 11 dim 253): mine -0.1218 decode -3.1221
pattn f16 host check: max |diff| 5.96832848 at 2048686 (query 500 head 2 dim 174):  mine  0.6879 decode  6.6562
pattn f16 host check: max |diff| 9.20916367 at 48560   (query 11 head 13 dim 176):  mine  9.5791 decode  0.3699
pattn f16 host check: max |diff| 12.5416746 at 24723   (query 6  head 0  dim 147):  mine -2.9655 decode -15.5072
```

So the fp16 kernels are wrong in places (large errors, scattered over query/head/dim - a staging or masking bug), the
greedy divergence was real evidence all along, and **849.3 tok/s is withdrawn**: it was measured on wrong attention.
The verified prefill figure stays **818.6 tok/s** (fp16 KV, dense MMQ on, decode fallback for attention).

Two lessons recorded here: a device-side comparison that can race a non-blocking stream reported a clean zero for a
kernel that was visibly wrong, so the number that decides correctness is now computed on the host; and "identical
values" must be checked by printing samples beside the reduction, never by the reduction alone.

The int8 form of the same kernels is bit-exact and measures 181 ms, but needs `--kv int8`, which changes what is
cached.

## Hyper-connection inject: a purpose-built bf16 GEMV (90 -> 44 ms)

The inject (`inj = xn16 · wi`, `[T x 8192] x [8192 x 4]`) is the worst-efficiency block on the card: 6 GFLOP in 89 ms,
re-reading the same 38 MB a layer that the down projection just read, because cuBLAS's N = 4 GEMM gives it almost no
parallelism (17 GB/s of a ~300 GB/s card).

`Gemm::hc_inject` takes it directly: one block a token row, 128 threads striding K in bf16 halves, four fp32
accumulators a thread, a shared-memory tree reduce. Measured at 2300 tokens:

| | inject | prefill |
|---|---|---|
| cuBLAS N=4 | 90 ms | 837.7 tok/s |
| **hc_inject** | **44 ms** | **846.6 / 842.3 / 850.0 / 850.7 tok/s** (four runs, inject 44 ms every time) |

Same output ids (`653 357 22 22 15 16401 ...`). Measured and rejected: taking four token rows a block (to read the weight rows once for four) made it worse -
44 -> 64 ms - because each thread then issues four strided x streams and the sixteen accumulators cost occupancy. One
row a block stays.

Two attempts before this one, both measured and both rejected: folding the inject rows onto the down projection's N
(one 8192x260 GEMM) removed the inject entirely but pushed the down stage 184 -> 261 ms at N=260 and 270 ms at N=288,
because cuBLAS's SGEMM loses its fast tile at those widths - a net 10 ms loss, reverted with the numbers recorded.

## Hyper-connection down: a tiled NT GEMM beats cuBLAS here (184 -> 157 ms)

`Gemm::hc_down` replaces the widened-SGEMM pair for `lo = xn16 . wd` ([T x 8192] x [256 x 8192], both BF16, fp32 out).
It took three measured steps:

| version | down+silu | prefill |
|---|---|---|
| cuBLAS (widened SGEMM, two products) | 184 ms | 842-852 tok/s |
| 64x64 tile, 4x4 a thread, scalar loads, 2 FMAs | 336 ms | 806-790 |
| + uint4 staging | 300 ms | - |
| + BF16x2 hi/lo folded in shared memory (one FMA) | 226 ms | 836-838 |
| **+ 128x64 tile, 8x4 a thread** | **157 ms** | **842-860** |

Five runs of the final version: 859.5 / 854.2 / 855.2 / 842.0 / 854.5, `down+silu` 157 ms in every one, output ids
identical (`653 357 22 22 15 16401 ...`). The stage is 27 ms faster than cuBLAS; the whole-prompt gain is ~6 tok/s
because the stage is 6% of the timeline.

What made the difference: 16-byte staging loads (the row starts are provably 16-byte aligned), folding the BF16x2 low
part into the high part in shared memory so the inner loop is one FMA an element instead of two, and giving each thread
8x4 outputs so each shared-memory read feeds eight FMAs instead of four.

### The same kernel on the up projection: rejected (117 -> 160 ms)

The up is the same product transposed: `gated = lo16 . wu`, `[T x 256] x [8192 x 256]^T` - K = 256 instead of 8192, N =
8192 instead of 256. Routing it through `Gemm::hc_down` (gated on `!m.f16_io`, since `lo16` is BF16 only off the FP16
prompt path - `prompt_f16()` is an AMD rule and false here) is exact (ids identical) but slower:

| up projection | ms |
|---|---|
| cuBLAS | 115-117 |
| same tile kernel | 160-161 |

cuBLAS already runs this shape at 3.3 TFLOP/s (38% of fp32 peak) - the down shape was the one it handled badly (23%).
So the `hc_down` result does not transfer to its transpose, and the up keeps its GEMM.

## Expert grouping order: STRATA_MMQ_TIER_SORT=1 (gate/up 531 -> 489, down 260 -> 237)

The MMQ expert groups take their experts in GPUOS readiness-tier and row-count order instead of id order, which keeps a
group's rows contiguous in the layer's row space. Measured at 2300 tokens, two interleaved pairs, ids identical:

| run | gemm gate/up | gemm down | prefill |
|---|---|---|---|
| base | 531 / 534 ms | 260 / 261 ms | 852.8 / 849.2 |
| **TIER_SORT=1** | **489 / 491 ms** | **237 / 239 ms** | **863.1 / 858.0** |

That is -42 ms and -23 ms in the two expert products, ~+9 tok/s on the prompt. It is set in `run.sh`.

## Is a new expert GEMM worth writing? Yes - it is compute-bound (measured)

The expert products are llama.cpp's IQ1_S/IQ2_XXS dp4a MMQ. Before committing to writing a replacement, the scaling
with prompt length says whether a faster kernel can help at all:

| prompt | gemm gate/up | gemm down | expert gather | prefill |
|---|---|---|---|---|
| 2300 tokens | 490 ms | 237 ms | 129 ms | 860.9 tok/s |
| 4600 tokens | 867 ms (1.77x) | 446 ms (1.88x) | 163 ms (1.26x) | 872.3 tok/s |

Both products scale ~linearly with the token count, so they are **compute-bound**: a kernel that does more per cycle
would show up directly. The gather does not (1.26x) - it is the price of 16-expert grouping and amortises, which is
also why the longer prompt is 11 tok/s faster overall.

So the IQ1_S group GEMM is the right next project, and it has a clear bar to beat: gate/up 490 ms and down 237 ms at
2300 tokens. The levers that worked for `Gemm::hc_down` apply (16-byte staging, one FMA per element after folding, 8x4
a thread); the new work is the IQ1_S block decode (grid tables + high bits + sign, 256 values a block), the q8_1
activation quantisation and the per-expert bounds of the gather layout.
