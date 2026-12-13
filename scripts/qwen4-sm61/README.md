# Qwen4-35B-A3B GGUF on sm_61 (GTX 1080) — working configuration

Measured 2026-12-13 on the GTX 1080 testbench (8 GiB, Pascal sm_61), engine 0.1.78 built from
this branch, UD-IQ1_S GGUF, native IQ pack.

| stage | result |
|---|---|
| prefill 2300 tokens | **865-869 tok/s** (chunk 8192, kFewRows 32, MMQ dp4a on experts and dense, fp16 prompt attention, HC inject + down kernels, MMQ tier sort; verified output) |
| decode (64 tok) | **73.5-78.1 tok/s** |
| reference: llama.cpp same card | 576 tok/s prefill @513, 998 @2045, 14.2 decode |
| expert cache | 8380 resident / 2353 streamed, 0.04 PCIe experts per layer |

These are with llama.cpp's MMQ prompt kernels restored for both halves and the fp16 prompt-attention kernels
(expert-only 658, +dense 817, +attention 836-841, +HC inject 842-851; see `PASCAL-PREFILL.md`): the same binary without them ran 519-521 tok/s.

Sweep (766-token prompt):

| arm | chunk | CPU share | prefill | decode |
|---|---|---|---|---|
| baseline | 512 | default | 276.5 | 41.0 |
| A | 512 | off | 245.9 | 40.5 |
| B | 2048 | off | 337.6 | 41.1 |
| **C** | **2048** | **default** | **362.1** | **40.8** |
| D | 4096 | default | 361.6 | 40.7 |

## Build

```sh
cmake -S engine -B build-sm61g -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_ENABLE_CUDA=ON -DSTRATA_NATIVE_EXPERTS=ON -DSTRATA_BUILD_TESTS=OFF \
  -DSTRATA_EXPERIMENTAL_SM60=ON -DCMAKE_CUDA_ARCHITECTURES=61 -DSTRATA_GEOMETRY=q4_lite \
  -DCMAKE_CXX_COMPILER=/usr/bin/g++-13 -DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-13
cmake --build build-sm61g --target strata -j4
```

`g++-13` is required: GCC 15 + nvcc 12.4 compiles but fails at link (`__cxa_call_terminate`).

## Convert (UD-IQ1_S example)

```sh
python terminal/tools/qwen4_split_gguf.py --gguf <shard1> --out trunk40.gguf
python terminal/tools/iq_pack.py --gguf trunk40.gguf --out pack --compat-bf16
python terminal/tools/make_profile.py --no-base --n-layer 40 --n-expert 256 --out expert-profile.bin
```

`shard2` holds the PLE table (`per_layer_token_embd.weight`, IQ4_NL, 10.73 GiB) and is passed with
`--ple-gguf`, never packed.

## Run

```sh
./run.sh   # see run.sh; needs --spec 2, --expert-profile and --prefill or the native pack is refused
```

Run with `STRATA_PF_FEWROWS=1` and a raised `kFewRows` (this branch: 256).  The grouped quantized expert
kernels beat the per-expert dequantise-to-fp16 path as soon as an expert sees more than a handful of rows:

| kFewRows | prefill (2300 tok) | decode | output |
|---|---|---|---|
| default 12, switch off | 481 | 39 | tokens |
| 12, switch on | 506 | — | tokens |
| **32** | **519-521** | **65-74** | **verified tokens** |
| 64 | 609 | 79.9 | **all zeros - invalid** |
| 128 | 654 | 80.2 | all zeros - invalid |
| 256 | 670 | 80.0 | all zeros - invalid |

The 64+ rows are faster only because the grouped kernel stops producing usable output at those widths;
anything above 32 is a correctness regression, not a speed-up.  Always check the `output :` line.

## Known gaps to the 1000/50 target

- **Prefill**: IQ1_S is not covered by the fused MoE prefill kernels
  (`include/strata/prefill/moe_fused_iq.hpp`: gate/up IQ2_XXS..IQ4_XS, down Q2_0/IQ4_NL, "but the
  IQ1_M ones"), so prefill runs the dequantise-to-fp16 GEMM path. Adding IQ1_S to the fused tile is
  the lever; no flag enables it today (`STRATA_PF_FUSED=1` has nothing to select).
- **Decode**: 41 tok/s with 8380/10240 experts resident. A standalone, oracle-checked IQ1_S GEMV
  measured 67.5 GB/s on this card, with grid-in-shared-memory staging worth 6x over `__constant__`
  on the lookup that bounds it.
